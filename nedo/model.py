from dataclasses import dataclass

import jittor as jt
import numpy as np

from .collision.topology import contact_filter_keys, mesh_topology, stitch_contact_filter_keys
from .config import Material, PhysicsConfig, TetMaterial
from .ops import as_var, to_numpy


@dataclass
class Model:
    rest: jt.Var
    faces: jt.Var
    edges: jt.Var
    bending_indices: jt.Var
    bending_weight: jt.Var
    dm_inverse: jt.Var
    face_area: jt.Var
    vertex_mass: jt.Var
    rest_edge_length: jt.Var
    pinned: jt.Var
    vertex_triangle_filter: jt.Var
    edge_edge_filter: jt.Var
    material: Material
    config: PhysicsConfig
    tets: jt.Var | None = None
    tet_dm_inverse: jt.Var | None = None
    tet_volume: jt.Var | None = None
    tet_stiffness_scale: jt.Var | None = None
    tet_material: TetMaterial | None = None
    face_tet_ids: jt.Var | None = None
    graph_edges: jt.Var | None = None

    def edge_ratios(self, positions: jt.Var) -> jt.Var:
        start = self.edges[:, 0]
        end = self.edges[:, 1]
        if positions.ndim <= 2:
            diff = positions[end] - positions[start]
        else:
            tail = tuple(int(d) for d in positions.shape[-2:])
            lead = int(positions.numel()) // (tail[0] * tail[1])
            flat = positions.reshape((lead,) + tail)
            diff = jt.stack([flat[i][end] - flat[i][start] for i in range(lead)], dim=0)
            diff = diff.reshape(tuple(int(d) for d in positions.shape[:-2]) + (int(end.numel()), tail[1]))
        return jt.sqrt((diff * diff).sum(-1)) / self.rest_edge_length


class ModelBuilder:
    """Precompute cloth rest geometry, topology, and collision filters for reusable Model builds."""

    def __init__(self, rest, faces, *, pinned=None, stitches=None):
        self.rest = rest
        self.faces = faces
        self.pinned = pinned
        has_stitches = stitches is not None and int(stitches[0].numel()) > 0
        self._stitches = tuple(t.clone() for t in stitches) if has_stitches else None
        self._geometry = None
        self._filters = {}

    def build(self, material=None, config=None, *, filter_rings: int = 2) -> Model:
        material = material or Material()
        config = config or PhysicsConfig()
        if self._geometry is None:
            self._geometry = self._build_geometry()
        geometry, vertex_area_np, hinge_length_np = self._geometry
        if filter_rings not in self._filters:
            mesh = (geometry["faces"], geometry["edges"], len(geometry["rest"]), filter_rings)
            if self._stitches is None:
                self._filters[filter_rings] = contact_filter_keys(*mesh)
            else:
                self._filters[filter_rings] = stitch_contact_filter_keys(*mesh, *self._stitches)
        vt_filter, ee_filter = self._filters[filter_rings]
        return Model(
            **geometry,
            vertex_mass=as_var((vertex_area_np * material.density).astype(np.float32), jt.float32),
            bending_weight=as_var((material.edge_ke * hinge_length_np).astype(np.float32), jt.float32),
            vertex_triangle_filter=vt_filter,
            edge_edge_filter=ee_filter,
            material=material,
            config=config,
        )

    def _build_geometry(self):
        rest_np = to_numpy(self.rest).astype(np.float32)
        faces_np = to_numpy(self.faces).astype(np.int64)
        rest = as_var(rest_np, jt.float32)
        faces = as_var(faces_np, jt.int64)

        triangles = rest_np[faces_np]
        first = triangles[:, 1] - triangles[:, 0]
        second = triangles[:, 2] - triangles[:, 0]
        cross = np.cross(first, second)
        area = 0.5 * np.linalg.norm(cross, axis=-1)
        if np.any(area <= 1e-12):
            raise ValueError("rest triangles must have positive area")

        basis0 = first / np.maximum(np.linalg.norm(first, axis=-1, keepdims=True), 1e-12)
        cross_n = cross / np.maximum(np.linalg.norm(cross, axis=-1, keepdims=True), 1e-12)
        b1_raw = np.cross(cross_n, basis0)
        basis1 = b1_raw / np.maximum(np.linalg.norm(b1_raw, axis=-1, keepdims=True), 1e-12)
        dm = np.stack((basis0, basis1), axis=-2) @ np.stack((first, second), axis=-1)
        dm_inv = np.linalg.inv(dm.astype(np.float64)).astype(np.float32)

        vertex_area = np.zeros(len(rest_np), dtype=np.float32)
        for corner in range(3):
            np.add.at(vertex_area, faces_np[:, corner], area / 3.0)

        edges, face_pairs, shared_edges = mesh_topology(faces)
        edges_np = to_numpy(edges).astype(np.int64)
        face_pairs_np = to_numpy(face_pairs).astype(np.int64)
        shared_edges_np = to_numpy(shared_edges).astype(np.int64)
        if len(face_pairs_np):
            hinge_faces = faces_np[face_pairs_np]
            opposite = hinge_faces[
                (hinge_faces != shared_edges_np[:, None, :1]) & (hinge_faces != shared_edges_np[:, None, 1:])
            ].reshape(-1, 2)
            bending_indices_np = np.concatenate((opposite, shared_edges_np), axis=-1)
            hinge_length = np.linalg.norm(
                rest_np[shared_edges_np[:, 1]] - rest_np[shared_edges_np[:, 0]], axis=-1
            ).astype(np.float32)
        else:
            bending_indices_np = np.empty((0, 4), dtype=np.int64)
            hinge_length = np.empty((0,), dtype=np.float32)

        if self.pinned is None:
            pinned_np = np.zeros(len(rest_np), dtype=np.bool_)
        else:
            pinned_np = to_numpy(self.pinned).astype(np.bool_)

        rest_edge_len = np.linalg.norm(rest_np[edges_np[:, 1]] - rest_np[edges_np[:, 0]], axis=-1).astype(np.float32)
        geometry = {
            "rest": rest,
            "faces": faces,
            "edges": edges,
            "bending_indices": as_var(bending_indices_np, jt.int64),
            "dm_inverse": as_var(dm_inv, jt.float32),
            "face_area": as_var(area.astype(np.float32), jt.float32),
            "rest_edge_length": as_var(rest_edge_len, jt.float32),
            "pinned": as_var(pinned_np, jt.bool),
        }
        return geometry, vertex_area, hinge_length


def _unique_edges_np(cells: np.ndarray) -> np.ndarray:
    n = cells.shape[1]
    pairs = np.concatenate([cells[:, [i, j]] for i in range(n) for j in range(i + 1, n)], axis=0)
    pairs = np.sort(pairs, axis=1)
    return np.unique(pairs, axis=0).astype(np.int64)


class TetModelBuilder:
    """Precompute tetrahedral rest geometry, surface topology, and collision filters."""

    def __init__(self, rest, tets, *, pinned=None, tet_density=None, tet_stiffness_scale=None):
        self.rest = rest
        self.tets = tets
        self.pinned = pinned
        self.tet_density = tet_density
        self.tet_stiffness_scale = tet_stiffness_scale
        self._geometry = None
        self._filters = {}

    def build(self, material=None, config=None, *, filter_rings: int = 2) -> Model:
        material = material or TetMaterial()
        config = config or PhysicsConfig()
        if self._geometry is None:
            self._geometry = self._build_geometry()
        geometry, vertex_volume_np, volume_np, tets_np = self._geometry
        if filter_rings not in self._filters:
            self._filters[filter_rings] = contact_filter_keys(
                geometry["faces"], geometry["edges"], len(geometry["rest"]), filter_rings,
            )
        vt_filter, ee_filter = self._filters[filter_rings]
        cloth_material = Material(friction=material.friction, cloth_friction=material.cloth_friction)
        if self.tet_density is not None:
            density_np = to_numpy(self.tet_density).astype(np.float32)
            vertex_mass_np = np.zeros(len(geometry["rest"]), dtype=np.float32)
            tet_mass = volume_np * density_np / 4.0
            for corner in range(4):
                np.add.at(vertex_mass_np, tets_np[:, corner], tet_mass)
            vertex_mass = as_var(vertex_mass_np, jt.float32)
        else:
            vertex_mass = as_var((vertex_volume_np * material.density).astype(np.float32), jt.float32)
        stiffness_scale = None
        if self.tet_stiffness_scale is not None:
            stiffness_scale = as_var(to_numpy(self.tet_stiffness_scale).astype(np.float32), jt.float32)
        return Model(
            **geometry,
            vertex_mass=vertex_mass,
            vertex_triangle_filter=vt_filter,
            edge_edge_filter=ee_filter,
            material=cloth_material,
            config=config,
            tet_stiffness_scale=stiffness_scale,
            tet_material=material,
        )

    def _build_geometry(self):
        rest_np = to_numpy(self.rest).astype(np.float32)
        tets_np = to_numpy(self.tets).astype(np.int64)
        rest = as_var(rest_np, jt.float32)
        tets = as_var(tets_np, jt.int64)

        corners = rest_np[tets_np].astype(np.float64)
        dm = np.transpose(corners[:, 1:] - corners[:, :1], (0, 2, 1))
        volume_np = (np.linalg.det(dm) / 6.0).astype(np.float32)
        if np.any(volume_np <= 0):
            raise ValueError("rest tetrahedra must have positive volume")

        vertex_volume_np = np.zeros(len(rest_np), dtype=np.float32)
        for corner in range(4):
            np.add.at(vertex_volume_np, tets_np[:, corner], volume_np / 4.0)
        if np.any(vertex_volume_np <= 0):
            raise ValueError("every vertex must belong to a tetrahedron")

        faces_all = tets_np[:, [[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]]].reshape(-1, 3)
        sorted_faces = np.sort(faces_all, axis=1)
        _, inverse, counts = np.unique(sorted_faces, axis=0, return_inverse=True, return_counts=True)
        boundary = counts[inverse] == 1
        faces_np = faces_all[boundary].astype(np.int64)
        face_tet_ids_np = np.repeat(np.arange(len(tets_np), dtype=np.int64), 4)[boundary]
        edges_np = _unique_edges_np(faces_np)
        graph_edges_np = _unique_edges_np(tets_np)

        if self.pinned is None:
            pinned_np = np.zeros(len(rest_np), dtype=np.bool_)
        else:
            pinned_np = to_numpy(self.pinned).astype(np.bool_)

        dm_inv_np = np.linalg.inv(dm).astype(np.float32)
        eye2 = np.broadcast_to(np.eye(2, dtype=np.float32), (len(faces_np), 2, 2)).copy()
        rest_edge_len = np.linalg.norm(rest_np[edges_np[:, 1]] - rest_np[edges_np[:, 0]], axis=-1).astype(np.float32)

        geometry = {
            "rest": rest,
            "faces": as_var(faces_np, jt.int64),
            "edges": as_var(edges_np, jt.int64),
            "bending_indices": jt.empty((0, 4), dtype=jt.int64),
            "bending_weight": jt.empty((0,), dtype=jt.float32),
            "dm_inverse": as_var(eye2, jt.float32),
            "face_area": jt.zeros((len(faces_np),), dtype=jt.float32),
            "rest_edge_length": as_var(rest_edge_len, jt.float32),
            "pinned": as_var(pinned_np, jt.bool),
            "tets": tets,
            "tet_dm_inverse": as_var(dm_inv_np, jt.float32),
            "tet_volume": as_var(volume_np, jt.float32),
            "face_tet_ids": as_var(face_tet_ids_np, jt.int64),
            "graph_edges": as_var(graph_edges_np, jt.int64),
        }
        return geometry, vertex_volume_np, volume_np, tets_np
