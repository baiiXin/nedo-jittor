from dataclasses import dataclass, replace

import jittor as jt
import numpy as np

from ..backend import use_optimized
from ..ops import as_var, bool_and, safe_any, scatter_count_1d, to_numpy
from ..state import ContactPairs, ContactSnapshot
from .dat import DAT
from .hash import Detector, query_bipartite, query_cross_cloth_body
from .topology import contact_filter_keys, mesh_topology


@dataclass(frozen=True)
class JointBodyConfig:
    refresh_interval: int | None = 1
    self_contact: bool = False
    pair_contact_stiffness: float = 0.0
    pair_contact_radius: float | None = None


@dataclass(frozen=True)
class _JointMesh:
    rest: jt.Var
    faces: jt.Var
    edges: jt.Var
    config: object
    faces_i32: jt.Var | None = None
    edges_i32: jt.Var | None = None
    vertex_triangle_filter: jt.Var | None = None
    edge_edge_filter: jt.Var | None = None


def _primitive_extents_np(positions: np.ndarray, primitives: np.ndarray) -> np.ndarray:
    pts = positions[primitives]
    return (pts.max(axis=1) - pts.min(axis=1)).max(axis=1)


def _remap_keys_np(keys: np.ndarray, old_cols: int, new_cols: int, row_offset=0, col_offset=0) -> np.ndarray:
    return (keys // old_cols + row_offset) * new_cols + (keys % old_cols + col_offset)


def _cat_1d_i32(a: jt.Var, b: jt.Var) -> jt.Var:
    if int(a.numel()) == 0:
        return b
    if int(b.numel()) == 0:
        return a
    return jt.concat((a, b), dim=0)


class BodyDAT:
    """Coupled cloth-and-body Divide and Truncate detector and projector."""

    def __init__(self, cloth, body: jt.Var, body_faces: jt.Var, solver_config, config: JointBodyConfig):
        self.nv = len(cloth.rest)
        self.nf = len(cloth.faces)
        self.ne = len(cloth.edges)
        self.nb = len(body)
        self.config = config

        body_np = to_numpy(body).astype(np.float32)
        body_faces_np = to_numpy(body_faces).astype(np.int64)
        cloth_rest_np = to_numpy(cloth.rest).astype(np.float32)
        cloth_faces_np = to_numpy(cloth.faces).astype(np.int64)
        cloth_edges_np = to_numpy(cloth.edges).astype(np.int64)

        body_surface_np = np.zeros(len(body_np), dtype=np.bool_)
        if len(body_faces_np) > 0:
            body_surface_np[body_faces_np.ravel()] = True
        self.body_surface = as_var(body_surface_np, jt.bool)
        self.has_unused_vertices = not bool(np.all(body_surface_np))
        surface_vertices_np = np.concatenate((np.ones(self.nv, dtype=np.bool_), body_surface_np))
        self.surface_vertices = as_var(surface_vertices_np, jt.bool)

        body_edges_jt, _, _ = mesh_topology(body_faces)
        body_edges_np = to_numpy(body_edges_jt).astype(np.int64)
        faces_np = np.concatenate((cloth_faces_np, body_faces_np + self.nv), axis=0)
        edges_np = np.concatenate((cloth_edges_np, body_edges_np + self.nv), axis=0)
        rest_np = np.concatenate((cloth_rest_np, body_np), axis=0)

        faces = as_var(faces_np, jt.int64)
        edges = as_var(edges_np, jt.int64)
        rest = as_var(rest_np, jt.float32)
        self.model = _JointMesh(
            rest=rest,
            faces=faces,
            edges=edges,
            config=cloth.config,
            faces_i32=as_var(faces_np.astype(np.int32), jt.int32),
            edges_i32=as_var(edges_np.astype(np.int32), jt.int32),
        )
        self.solver_config = replace(solver_config, vt_buffer_size=None, ee_buffer_size=None)
        self._total_edges = int(len(edges_np))
        self.separated_cross = (not bool(config.self_contact)) and use_optimized()

        if self.separated_cross:
            cloth_ext = float(_primitive_extents_np(cloth_rest_np, cloth_faces_np).max()) if self.nf else 0.0
            self._small_thresh = max(2.0 * cloth_ext, 0.04)
            self._cloth_faces_i32 = as_var(cloth_faces_np.astype(np.int32), jt.int32)
            self._cloth_edges_i32 = as_var(cloth_edges_np.astype(np.int32), jt.int32)
            self._body_surface_ids_i32 = as_var(
                (np.flatnonzero(body_surface_np) + self.nv).astype(np.int32), jt.int32,
            )
            self._body_faces_comb_i32 = as_var((body_faces_np + self.nv).astype(np.int32), jt.int32)
            self._body_edges_comb_i32 = as_var((body_edges_np + self.nv).astype(np.int32), jt.int32)
            self.has_large = False
            self.detector = Detector(cloth, self.solver_config, skip_body_body_nv=0)
        else:
            det_model = self._build_detector_mesh(
                cloth, cloth_rest_np, cloth_faces_np, cloth_edges_np,
                body_np, body_faces, body_faces_np, body_edges_jt, body_edges_np,
                solver_config.filter_rings,
            )
            self.detector = Detector(det_model, self.solver_config, skip_body_body_nv=0)
        self.dat = DAT(self.model, query_radius=solver_config.query_radius, gamma=solver_config.dat_gamma)

        self.snapshot = None
        self.cloth_snapshot = None
        self.cross_pairs = None
        self.updates = 0
        self.detections = 0
        self.last_body_moved = False

    def _build_detector_mesh(self, cloth, cloth_rest_np, cloth_faces_np, cloth_edges_np,
                             body_np, body_faces, body_faces_np, body_edges_jt, body_edges_np, filter_rings):
        cloth_ext = float(_primitive_extents_np(cloth_rest_np, cloth_faces_np).max()) if self.nf else 0.0
        large_thresh = max(4.0 * cloth_ext, 0.08)
        bf_large = None
        be_large = None
        if not self.config.self_contact:
            if len(body_faces_np):
                bf_large = _primitive_extents_np(body_np, body_faces_np) > large_thresh
            if len(body_edges_np):
                be_large = _primitive_extents_np(body_np, body_edges_np) > large_thresh
        self.has_large = bf_large is not None and bool(np.any(bf_large) or np.any(be_large))

        cloth_vt_np = to_numpy(cloth.vertex_triangle_filter).astype(np.int64)
        cloth_ee_np = to_numpy(cloth.edge_edge_filter).astype(np.int64)

        if self.has_large:
            small_bf_ids = np.flatnonzero(~bf_large)
            large_bf_ids = np.flatnonzero(bf_large)
            small_be_ids = np.flatnonzero(~be_large)
            large_be_ids = np.flatnonzero(be_large)
            small_faces_np = np.concatenate((cloth_faces_np, body_faces_np[small_bf_ids] + self.nv), axis=0)
            small_edges_np = np.concatenate((cloth_edges_np, body_edges_np[small_be_ids] + self.nv), axis=0)
            self.small_face_map = as_var(
                np.concatenate((np.arange(self.nf, dtype=np.int32), (small_bf_ids + self.nf).astype(np.int32))),
                jt.int32,
            )
            self.small_edge_map = as_var(
                np.concatenate((np.arange(self.ne, dtype=np.int32), (small_be_ids + self.ne).astype(np.int32))),
                jt.int32,
            )
            self.large_faces = as_var((body_faces_np[large_bf_ids] + self.nv).astype(np.int32), jt.int32)
            self.large_edges = as_var((body_edges_np[large_be_ids] + self.nv).astype(np.int32), jt.int32)
            self.large_face_map = as_var((large_bf_ids + self.nf).astype(np.int32), jt.int32)
            self.large_edge_map = as_var((large_be_ids + self.ne).astype(np.int32), jt.int32)
            self.cloth_edges_i32 = as_var(cloth_edges_np.astype(np.int32), jt.int32)
            vt = np.sort(_remap_keys_np(cloth_vt_np, self.nf, len(small_faces_np)))
            ee = np.sort(_remap_keys_np(cloth_ee_np, self.ne, len(small_edges_np)))
            return _JointMesh(
                rest=self.model.rest,
                faces=as_var(small_faces_np, jt.int64),
                edges=as_var(small_edges_np, jt.int64),
                config=cloth.config,
                vertex_triangle_filter=as_var(vt, jt.int64),
                edge_edge_filter=as_var(ee, jt.int64),
            )

        body_vt, body_ee = contact_filter_keys(body_faces, body_edges_jt, len(body_np), filter_rings)
        body_vt_np = to_numpy(body_vt).astype(np.int64)
        body_ee_np = to_numpy(body_ee).astype(np.int64)
        vt = np.sort(np.concatenate((
            _remap_keys_np(cloth_vt_np, self.nf, len(self.model.faces)),
            _remap_keys_np(body_vt_np, len(body_faces_np), len(self.model.faces), row_offset=self.nv, col_offset=self.nf),
        )))
        ee = np.sort(np.concatenate((
            _remap_keys_np(cloth_ee_np, self.ne, len(self.model.edges)),
            _remap_keys_np(body_ee_np, len(body_edges_np), len(self.model.edges), row_offset=self.ne, col_offset=self.ne),
        )))
        return replace(
            self.model,
            vertex_triangle_filter=as_var(vt, jt.int64),
            edge_edge_filter=as_var(ee, jt.int64),
        )

    def pack(self, cloth: jt.Var, body: jt.Var) -> jt.Var:
        return jt.concat((cloth, body), dim=0)

    def detect(self, positions: jt.Var):
        reference = positions.clone()
        if self.separated_cross:
            cloth_pairs = self.detector.detect(reference[:self.nv], self.dat.query_radius, capture=False)
            cross_vt_v, cross_vt_f, cross_ee_a, cross_ee_b = query_cross_cloth_body(
                reference,
                self.nv,
                self.nf,
                self.ne,
                self._cloth_faces_i32,
                self._cloth_edges_i32,
                self._body_surface_ids_i32,
                self._body_faces_comb_i32,
                self._body_edges_comb_i32,
                self.dat.query_radius,
                self.solver_config.edge_eps,
                self._small_thresh,
            )
            vt_v = _cat_1d_i32(cloth_pairs.vertex_ids, cross_vt_v)
            vt_f = _cat_1d_i32(cloth_pairs.face_ids, cross_vt_f)
            ee_a = _cat_1d_i32(cloth_pairs.edge_a, cross_ee_a)
            ee_b = _cat_1d_i32(cloth_pairs.edge_b, cross_ee_b)
            self.detector.buffers["vt"] = (None, scatter_count_1d(vt_v, self.nv + self.nb))
            self.detector.buffers["ee"] = (None, scatter_count_1d(ee_a, self._total_edges))
            self.snapshot = ContactSnapshot(reference, ContactPairs(vt_v, vt_f, ee_a, ee_b))
            self.cloth_snapshot = ContactSnapshot(reference[:self.nv].clone(), cloth_pairs)
            self.cross_pairs = ContactPairs(cross_vt_v, cross_vt_f, cross_ee_a, cross_ee_b)
            self.updates = 0
            self.detections += 1
            return

        pairs = self.detector.detect(reference, self.dat.query_radius, capture=False)

        vt_v, vt_f, ee_a, ee_b = pairs.vertex_ids, pairs.face_ids, pairs.edge_a, pairs.edge_b

        if self.has_unused_vertices and int(vt_v.numel()) > 0:
            keep = jt.where(self.surface_vertices[vt_v])[0]
            if int(keep.numel()) > 0:
                vt_v, vt_f = vt_v[keep], vt_f[keep]
            else:
                vt_v = jt.empty((0,), dtype=jt.int32)
                vt_f = jt.empty((0,), dtype=jt.int32)

        if self.has_large:
            if int(vt_f.numel()) > 0:
                vt_f = self.small_face_map[vt_f]
            if int(ee_a.numel()) > 0:
                ee_a = self.small_edge_map[ee_a]
                ee_b = self.small_edge_map[ee_b]
            lv, lf, lea, leb = query_bipartite(
                reference, self.nv, self.cloth_edges_i32, self.large_faces, self.large_edges,
                self.dat.query_radius, self.solver_config.edge_eps,
            )
            if int(lv.numel()) > 0:
                lf = self.large_face_map[lf]
                vt_v = _cat_1d_i32(vt_v, lv)
                vt_f = _cat_1d_i32(vt_f, lf)
            if int(lea.numel()) > 0:
                leb = self.large_edge_map[leb]
                ee_a = _cat_1d_i32(ee_a, lea)
                ee_b = _cat_1d_i32(ee_b, leb)

        pairs = ContactPairs(vt_v, vt_f, ee_a, ee_b)
        self.snapshot = ContactSnapshot(reference, pairs)

        empty = jt.empty((0,), dtype=jt.int32)
        if int(vt_v.numel()) > 0:
            v_cloth = vt_v < self.nv
            f_cloth = vt_f < self.nf
            both_cloth = jt.where(bool_and(v_cloth, f_cloth))[0]
            cross_vt = jt.where(v_cloth != f_cloth)[0]
            cloth_vt_v, cloth_vt_f = (vt_v[both_cloth], vt_f[both_cloth]) if int(both_cloth.numel()) else (empty, empty)
            cross_vt_v, cross_vt_f = (vt_v[cross_vt], vt_f[cross_vt]) if int(cross_vt.numel()) else (empty, empty)
        else:
            cloth_vt_v = cloth_vt_f = cross_vt_v = cross_vt_f = empty

        if int(ee_a.numel()) > 0:
            a_cloth = ee_a < self.ne
            b_cloth = ee_b < self.ne
            both_cloth = jt.where(bool_and(a_cloth, b_cloth))[0]
            cross_ee = jt.where(a_cloth != b_cloth)[0]
            cloth_ee_a, cloth_ee_b = (ee_a[both_cloth], ee_b[both_cloth]) if int(both_cloth.numel()) else (empty, empty)
            cross_ee_a, cross_ee_b = (ee_a[cross_ee], ee_b[cross_ee]) if int(cross_ee.numel()) else (empty, empty)
        else:
            cloth_ee_a = cloth_ee_b = cross_ee_a = cross_ee_b = empty

        self.cloth_snapshot = ContactSnapshot(
            reference[:self.nv].clone(),
            ContactPairs(cloth_vt_v, cloth_vt_f, cloth_ee_a, cloth_ee_b),
        )
        self.cross_pairs = ContactPairs(cross_vt_v, cross_vt_f, cross_ee_a, cross_ee_b)
        self.updates = 0
        self.detections += 1

    def project(self, cloth: jt.Var, body: jt.Var, cloth_proposal: jt.Var, body_proposal: jt.Var, *, current=None):
        if current is None:
            current = self.pack(cloth, body)
        if self.snapshot is None or (self.config.refresh_interval is not None
                                      and self.updates >= self.config.refresh_interval):
            self.detect(current)
        proposal = self.pack(cloth_proposal, body_proposal)
        track_from = -1 if self.has_unused_vertices else self.nv
        result = self.dat.project(self.snapshot, proposal, current, track_moved_from=track_from)
        positions = result.positions
        self.updates += 1

        cloth_out = positions[:self.nv].clone()
        body_out = positions[self.nv:].clone()

        if self.has_unused_vertices:
            body_out = jt.where(self.body_surface.unsqueeze(-1), body_out, body_proposal)
            positions = self.pack(cloth_out, body_out)
            refresh = int(result.needs_refresh[0].item())
            moved = bool(safe_any(body_out != body).item())
        else:
            arr = to_numpy(result.needs_refresh)
            refresh = int(arr[0])
            moved = bool(int(arr[1]))
        if refresh:
            self.detect(positions)
        self.last_body_moved = moved
        return cloth_out, body_out
