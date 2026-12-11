from dataclasses import dataclass, replace

import jittor as jt
import numpy as np

from ..cuda_ops import (
    PinnedBuffer,
    copy_d2d,
    cub_lib,
    cuda_ptr,
    current_stream_ptr,
    empty_gpu,
    from_numpy_gpu,
    to_numpy_gpu,
)
from ..state import ContactPairs, ContactSnapshot
from ..warp_utils import KernelLauncher, from_jt
from .dat import DAT
from .hash import Detector, query_bipartite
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
    na, nb = int(a.numel()), int(b.numel())
    if na == 0:
        return b
    if nb == 0:
        return a
    stream = current_stream_ptr()
    out = empty_gpu((na + nb,), jt.int32)
    copy_d2d(out, a, nbytes=na * 4, dst_offset_bytes=0, stream=stream)
    copy_d2d(out, b, nbytes=nb * 4, dst_offset_bytes=na * 4, stream=stream)
    return out


def _slice_copy_i32(src: jt.Var, count: int, stream: int) -> jt.Var:
    if count <= 0:
        return empty_gpu((0,), jt.int32)
    out = empty_gpu((count,), jt.int32)
    copy_d2d(out, src, nbytes=count * 4, stream=stream)
    return out


class BodyDAT:
    def __init__(self, cloth, body: jt.Var, body_faces: jt.Var, solver_config, config: JointBodyConfig):
        self.nv = len(cloth.rest)
        self.nf = len(cloth.faces)
        self.ne = len(cloth.edges)
        self.nb = len(body)
        self.config = config

        body_np = to_numpy_gpu(body).astype(np.float32)
        body_faces_np = to_numpy_gpu(body_faces).astype(np.int64)
        cloth_rest_np = to_numpy_gpu(cloth.rest).astype(np.float32)
        cloth_faces_np = to_numpy_gpu(cloth.faces).astype(np.int64)
        cloth_edges_np = to_numpy_gpu(cloth.edges).astype(np.int64)

        body_surface_np = np.zeros(len(body_np), dtype=np.bool_)
        body_surface_np[body_faces_np.ravel()] = True
        self.body_surface = from_numpy_gpu(body_surface_np, jt.bool)
        self._body_surface_u8 = from_numpy_gpu(body_surface_np.astype(np.uint8), jt.uint8)
        self.has_unused_vertices = not bool(np.all(body_surface_np))
        surface_vertices_np = np.concatenate((np.ones(self.nv, dtype=np.bool_), body_surface_np))
        self.surface_vertices = from_numpy_gpu(surface_vertices_np, jt.bool)
        self._surface_u8 = from_numpy_gpu(surface_vertices_np.astype(np.uint8), jt.uint8)

        body_edges_jt, _, _ = mesh_topology(body_faces)
        body_edges_np = to_numpy_gpu(body_edges_jt).astype(np.int64)
        faces_np = np.concatenate((cloth_faces_np, body_faces_np + self.nv), axis=0)
        edges_np = np.concatenate((cloth_edges_np, body_edges_np + self.nv), axis=0)
        rest_np = np.concatenate((cloth_rest_np, body_np), axis=0)

        faces = from_numpy_gpu(faces_np, jt.int64)
        edges = from_numpy_gpu(edges_np, jt.int64)
        rest = from_numpy_gpu(rest_np, jt.float32)
        self.model = _JointMesh(
            rest=rest,
            faces=faces,
            edges=edges,
            config=cloth.config,
            faces_i32=from_numpy_gpu(faces_np.astype(np.int32), jt.int32),
            edges_i32=from_numpy_gpu(edges_np.astype(np.int32), jt.int32),
        )
        self.solver_config = replace(solver_config, vt_buffer_size=None, ee_buffer_size=None)

        det_model = self._build_detector_mesh(
            cloth, cloth_rest_np, cloth_faces_np, cloth_edges_np,
            body_np, body_faces, body_faces_np, body_edges_jt, body_edges_np,
            solver_config.filter_rings,
        )
        skip_nv = 0 if config.self_contact else self.nv
        self.detector = Detector(det_model, self.solver_config, skip_body_body_nv=skip_nv)
        self.dat = DAT(self.model, query_radius=solver_config.query_radius, gamma=solver_config.dat_gamma)
        self.faces_wp = from_jt(self.model.faces_i32)
        self.edges_wp = from_jt(self.model.edges_i32)
        self.pressure_launcher = KernelLauncher()

        # Persistent scratch & ping-pong buffers to avoid per-iteration allocations/syncs.
        self._current_buf = empty_gpu(rest_np.shape, jt.float32)
        self._proposal_buf = empty_gpu(rest_np.shape, jt.float32)
        self._dat_pos_buf = empty_gpu(rest_np.shape, jt.float32)
        self._ref_buf = empty_gpu(rest_np.shape, jt.float32)
        self._cloth_ref_buf = empty_gpu((self.nv, 3), jt.float32)
        self._cloth_out_bufs = (empty_gpu((self.nv, 3), jt.float32), empty_gpu((self.nv, 3), jt.float32))
        self._body_out_bufs = (empty_gpu((self.nb, 3), jt.float32), empty_gpu((self.nb, 3), jt.float32))
        self._out_slot = 0
        self._dat_refresh_buf = empty_gpu((1 if self.has_unused_vertices else 2,), jt.int32)
        self._moved_buf = empty_gpu((1,), jt.int32)
        self._refresh_pin = PinnedBuffer((2,), np.int32)
        self._counts_buf = empty_gpu((2,), jt.int32)
        self._counts_pin = PinnedBuffer((2,), np.int32)
        self._vt_split_cap = 0
        self._vt_split_bufs = None
        self._ee_split_cap = 0
        self._ee_split_bufs = None

        self.snapshot = None
        self.cloth_snapshot = None
        self.updates = 0
        self.detections = 0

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

        cloth_vt_np = to_numpy_gpu(cloth.vertex_triangle_filter).astype(np.int64)
        cloth_ee_np = to_numpy_gpu(cloth.edge_edge_filter).astype(np.int64)

        if self.has_large:
            small_bf_ids = np.flatnonzero(~bf_large)
            large_bf_ids = np.flatnonzero(bf_large)
            small_be_ids = np.flatnonzero(~be_large)
            large_be_ids = np.flatnonzero(be_large)
            small_faces_np = np.concatenate((cloth_faces_np, body_faces_np[small_bf_ids] + self.nv), axis=0)
            small_edges_np = np.concatenate((cloth_edges_np, body_edges_np[small_be_ids] + self.nv), axis=0)
            self.small_face_map = from_numpy_gpu(
                np.concatenate((np.arange(self.nf, dtype=np.int32), (small_bf_ids + self.nf).astype(np.int32))),
                jt.int32,
            )
            self.small_edge_map = from_numpy_gpu(
                np.concatenate((np.arange(self.ne, dtype=np.int32), (small_be_ids + self.ne).astype(np.int32))),
                jt.int32,
            )
            self.large_faces = from_numpy_gpu((body_faces_np[large_bf_ids] + self.nv).astype(np.int32), jt.int32)
            self.large_edges = from_numpy_gpu((body_edges_np[large_be_ids] + self.nv).astype(np.int32), jt.int32)
            self.large_face_map = from_numpy_gpu((large_bf_ids + self.nf).astype(np.int32), jt.int32)
            self.large_edge_map = from_numpy_gpu((large_be_ids + self.ne).astype(np.int32), jt.int32)
            self.cloth_edges_i32 = from_numpy_gpu(cloth_edges_np.astype(np.int32), jt.int32)
            vt = np.sort(_remap_keys_np(cloth_vt_np, self.nf, len(small_faces_np)))
            ee = np.sort(_remap_keys_np(cloth_ee_np, self.ne, len(small_edges_np)))
            return _JointMesh(
                rest=self.model.rest,
                faces=from_numpy_gpu(small_faces_np, jt.int64),
                edges=from_numpy_gpu(small_edges_np, jt.int64),
                config=cloth.config,
                vertex_triangle_filter=from_numpy_gpu(vt, jt.int64),
                edge_edge_filter=from_numpy_gpu(ee, jt.int64),
            )

        body_vt, body_ee = contact_filter_keys(body_faces, body_edges_jt, len(body_np), filter_rings)
        body_vt_np = to_numpy_gpu(body_vt).astype(np.int64)
        body_ee_np = to_numpy_gpu(body_ee).astype(np.int64)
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
            vertex_triangle_filter=from_numpy_gpu(vt, jt.int64),
            edge_edge_filter=from_numpy_gpu(ee, jt.int64),
        )

    def _ensure_vt_split_bufs(self, n: int):
        if n > self._vt_split_cap:
            cap = max(n, self._vt_split_cap * 2, 1024)
            self._vt_split_cap = cap
            self._vt_split_bufs = tuple(empty_gpu((cap,), jt.int32) for _ in range(4))
        return self._vt_split_bufs

    def _ensure_ee_split_bufs(self, n: int):
        if n > self._ee_split_cap:
            cap = max(n, self._ee_split_cap * 2, 1024)
            self._ee_split_cap = cap
            self._ee_split_bufs = tuple(empty_gpu((cap,), jt.int32) for _ in range(4))
        return self._ee_split_bufs

    def pack(self, cloth: jt.Var, body: jt.Var) -> jt.Var:
        stream = current_stream_ptr()
        copy_d2d(self._current_buf, cloth, nbytes=cloth.nbytes, dst_offset_bytes=0, stream=stream)
        copy_d2d(self._current_buf, body, nbytes=body.nbytes, dst_offset_bytes=cloth.nbytes, stream=stream)
        return self._current_buf

    def detect(self, positions: jt.Var):
        lib = cub_lib()
        stream = current_stream_ptr()
        copy_d2d(self._ref_buf, positions, stream=stream)
        reference = self._ref_buf
        pairs = self.detector.detect(reference, self.dat.query_radius, capture=True)

        vt_v = pairs.vertex_ids
        vt_f = pairs.face_ids
        ee_a = pairs.edge_a
        ee_b = pairs.edge_b

        if self.has_unused_vertices and int(vt_v.numel()) > 0:
            n_vt_raw = int(vt_v.numel())
            fv_buf, ff_buf, _, _ = self._ensure_vt_split_bufs(n_vt_raw)
            lib.cu_filter_pairs_by_first_mask(
                cuda_ptr(vt_v), cuda_ptr(vt_f), cuda_ptr(self._surface_u8), n_vt_raw,
                cuda_ptr(fv_buf), cuda_ptr(ff_buf), cuda_ptr(self._counts_buf), stream,
            )
            n_kept = int(self._counts_pin.copy_full_sync(self._counts_buf, stream=stream)[0])
            vt_v = _slice_copy_i32(fv_buf, n_kept, stream)
            vt_f = _slice_copy_i32(ff_buf, n_kept, stream)

        if self.has_large:
            n_vt = int(vt_f.numel())
            if n_vt:
                lib.cu_gather_i32(cuda_ptr(self.small_face_map), cuda_ptr(vt_f), cuda_ptr(vt_f), n_vt, stream)
            n_ee = int(ee_a.numel())
            if n_ee:
                lib.cu_gather_i32(cuda_ptr(self.small_edge_map), cuda_ptr(ee_a), cuda_ptr(ee_a), n_ee, stream)
                lib.cu_gather_i32(cuda_ptr(self.small_edge_map), cuda_ptr(ee_b), cuda_ptr(ee_b), n_ee, stream)
            lv, lf, lea, leb = query_bipartite(
                reference, self.nv, self.cloth_edges_i32, self.large_faces, self.large_edges,
                self.dat.query_radius, self.solver_config.edge_eps,
            )
            n_lv = int(lv.numel())
            if n_lv:
                lib.cu_gather_i32(cuda_ptr(self.large_face_map), cuda_ptr(lf), cuda_ptr(lf), n_lv, stream)
                vt_v = _cat_1d_i32(vt_v, lv)
                vt_f = _cat_1d_i32(vt_f, lf)
            n_le = int(lea.numel())
            if n_le:
                lib.cu_gather_i32(cuda_ptr(self.large_edge_map), cuda_ptr(leb), cuda_ptr(leb), n_le, stream)
                ee_a = _cat_1d_i32(ee_a, lea)
                ee_b = _cat_1d_i32(ee_b, leb)

        pairs = ContactPairs(vt_v, vt_f, ee_a, ee_b)
        self.snapshot = ContactSnapshot(reference, pairs)

        n_vt = int(vt_v.numel())
        if n_vt:
            cv, cf, xv, xf = self._ensure_vt_split_bufs(n_vt)
            lib.cu_split_joint_vt(
                cuda_ptr(vt_v), cuda_ptr(vt_f), n_vt, self.nv, self.nf,
                cuda_ptr(cv), cuda_ptr(cf), cuda_ptr(xv), cuda_ptr(xf),
                cuda_ptr(self._counts_buf), stream,
            )
            n_cv, n_xv = self._counts_pin.copy_full_sync(self._counts_buf, stream=stream).tolist()
            cloth_vt_v = _slice_copy_i32(cv, n_cv, stream)
            cloth_vt_f = _slice_copy_i32(cf, n_cv, stream)
            cross_vt_v = _slice_copy_i32(xv, n_xv, stream)
            cross_vt_f = _slice_copy_i32(xf, n_xv, stream)
        else:
            empty = empty_gpu((0,), jt.int32)
            cloth_vt_v = cloth_vt_f = cross_vt_v = cross_vt_f = empty

        n_ee = int(ee_a.numel())
        if n_ee:
            ca, cb, xa, xb = self._ensure_ee_split_bufs(n_ee)
            lib.cu_split_joint_ee(
                cuda_ptr(ee_a), cuda_ptr(ee_b), n_ee, self.ne,
                cuda_ptr(ca), cuda_ptr(cb), cuda_ptr(xa), cuda_ptr(xb),
                cuda_ptr(self._counts_buf), stream,
            )
            n_ce, n_xe = self._counts_pin.copy_full_sync(self._counts_buf, stream=stream).tolist()
            cloth_ee_a = _slice_copy_i32(ca, n_ce, stream)
            cloth_ee_b = _slice_copy_i32(cb, n_ce, stream)
            cross_ee_a = _slice_copy_i32(xa, n_xe, stream)
            cross_ee_b = _slice_copy_i32(xb, n_xe, stream)
        else:
            empty = empty_gpu((0,), jt.int32)
            cloth_ee_a = cloth_ee_b = cross_ee_a = cross_ee_b = empty

        copy_d2d(self._cloth_ref_buf, reference, nbytes=self.nv * 12, stream=stream)
        self.cloth_snapshot = ContactSnapshot(
            self._cloth_ref_buf, ContactPairs(cloth_vt_v, cloth_vt_f, cloth_ee_a, cloth_ee_b),
        )
        self.cross_pairs = ContactPairs(cross_vt_v, cross_vt_f, cross_ee_a, cross_ee_b)
        self.updates = 0
        self.detections += 1

    def project(self, cloth: jt.Var, body: jt.Var, cloth_proposal: jt.Var, body_proposal: jt.Var, *, current=None):
        stream = current_stream_ptr()
        if current is None:
            current = self.pack(cloth, body)
        if self.snapshot is None or (self.config.refresh_interval is not None
                                      and self.updates >= self.config.refresh_interval):
            self.detect(current)
        copy_d2d(self._proposal_buf, cloth_proposal, nbytes=cloth_proposal.nbytes, dst_offset_bytes=0, stream=stream)
        copy_d2d(self._proposal_buf, body_proposal, nbytes=body_proposal.nbytes,
                 dst_offset_bytes=cloth_proposal.nbytes, stream=stream)
        track_from = -1 if self.has_unused_vertices else self.nv
        result = self.dat.project(
            self.snapshot, self._proposal_buf, current,
            track_moved_from=track_from,
            positions_out=self._dat_pos_buf,
            refresh_out=self._dat_refresh_buf,
        )
        positions = result.positions
        self.updates += 1

        self._out_slot ^= 1
        cloth_out = self._cloth_out_bufs[self._out_slot]
        body_out = self._body_out_bufs[self._out_slot]
        copy_d2d(cloth_out, positions, nbytes=self.nv * 12, src_offset_bytes=0, stream=stream)
        copy_d2d(body_out, positions, nbytes=self.nb * 12, src_offset_bytes=self.nv * 12, stream=stream)

        if self.has_unused_vertices:
            cub_lib().cu_where_body_moved_f32(
                cuda_ptr(self._body_surface_u8), cuda_ptr(body_out),
                cuda_ptr(body_proposal), cuda_ptr(body), self.nb, cuda_ptr(self._moved_buf), stream,
            )
            copy_d2d(positions, body_out, nbytes=self.nb * 12, dst_offset_bytes=self.nv * 12, stream=stream)
            refresh = int(self._refresh_pin.copy_full_sync(result.needs_refresh, stream=stream)[0])
            moved = int(self._counts_pin.copy_full_sync(self._moved_buf, stream=stream)[0])
        else:
            arr = self._refresh_pin.copy_full_sync(result.needs_refresh, stream=stream)
            refresh = int(arr[0])
            moved = int(arr[1])
        if refresh:
            self.detect(positions)
        self.last_body_moved = bool(moved)
        return cloth_out, body_out
