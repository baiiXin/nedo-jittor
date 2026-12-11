from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import jittor as jt
import numpy as np

from .ops import as_var, vec_cross, vec_normalize


def place_panels(rest, initial, components):
    """Rigidly align each rest panel to its initial 3D placement via Kabsch SVD."""
    result = np.empty_like(rest)
    for component in np.unique(components):
        ids = np.flatnonzero(components == component)
        source = rest[ids]
        target = initial[ids]
        centered = source - source.mean(0)
        left, _, right = np.linalg.svd(centered.T @ (target - target.mean(0)))
        rotation = right.T @ left.T
        if np.linalg.det(rotation) < 0:
            right[-1] *= -1
            rotation = right.T @ left.T
        result[ids] = centered @ rotation.T + target.mean(0)
    return result


def attachment_targets(body: jt.Var, ids: jt.Var, barycentric: jt.Var, offsets: jt.Var) -> jt.Var:
    n = int(ids.shape[0])
    if n == 0:
        return jt.empty((0, 3), dtype=jt.float32)
    t0 = body[ids[:, 0]]
    t1 = body[ids[:, 1]]
    t2 = body[ids[:, 2]]
    e1 = t1 - t0
    e2 = t2 - t0
    first = vec_normalize(e1)
    normal = vec_normalize(vec_cross(first, e2))
    second = vec_cross(normal, first)
    base = barycentric[:, 0:1] * t0 + barycentric[:, 1:2] * t1 + barycentric[:, 2:3] * t2
    return base + first * offsets[:, 0:1] + second * offsets[:, 1:2] + normal * offsets[:, 2:3]


@dataclass
class Scene:
    """Simulation scene containing mesh geometry, collider trajectory, and optional constraints."""

    rest: jt.Var
    faces: jt.Var
    positions: jt.Var
    velocity: jt.Var
    components: np.ndarray
    body_faces: jt.Var
    times: np.ndarray
    stitch_indices: jt.Var
    stitch_ratios: jt.Var
    attachment_ids: jt.Var
    attachment_body_ids: jt.Var
    attachment_barycentric: jt.Var
    attachment_offsets: jt.Var
    bodies: jt.Var | None = None
    body_faces_without_hands: jt.Var | None = None
    pin_mask: jt.Var | None = None
    prescribe_before_step: bool = False
    body_fn: Callable[[float], jt.Var] | None = None
    pins_fn: Callable[[float], jt.Var] | None = None
    tets: jt.Var | None = None
    tet_density: jt.Var | None = None
    tet_stiffness_scale: jt.Var | None = None
    tet_components: np.ndarray | None = None
    skin_tets: jt.Var | None = None
    skin_weights: jt.Var | None = None
    skin_faces: jt.Var | None = None

    @classmethod
    def from_dir(cls, path: str | Path, device="auto") -> "Scene":
        _ = device
        path = Path(path)
        with np.load(path / "garment.npz") as garment, np.load(path / "body.npz") as body:
            positions = garment["cloth_positions"]
            components = garment["component_id"]
            if "stitch_indices" in garment:
                stitches = garment["stitch_indices"]
            else:
                stitches = np.empty((0, 3), dtype=np.int64)
            rest = garment["rest"]
            if stitches.size:
                rest = place_panels(rest, positions, components)
                stitch_ratios = as_var(garment["stitch_ratio"], jt.float32)
            else:
                stitch_ratios = jt.empty((0,), dtype=jt.float32)

            if "body_triangles_without_hands" in body:
                body_faces_without_hands = as_var(body["body_triangles_without_hands"], jt.int64)
            else:
                body_faces_without_hands = None

            if "cloth_vertex_ids" in garment:
                attachment_ids = as_var(garment["cloth_vertex_ids"], jt.int64)
                attachment_body_ids = as_var(garment["body_vertex_ids"], jt.int64)
                attachment_barycentric = as_var(garment["barycentric"], jt.float32)
                attachment_offsets = as_var(garment["local_offset"], jt.float32)
            else:
                attachment_ids = jt.empty((0,), dtype=jt.int64)
                attachment_body_ids = jt.empty((0, 3), dtype=jt.int64)
                attachment_barycentric = jt.empty((0, 3), dtype=jt.float32)
                attachment_offsets = jt.empty((0, 3), dtype=jt.float32)

            return cls(
                rest=as_var(rest, jt.float32),
                faces=as_var(garment["triangles"], jt.int64),
                positions=as_var(positions, jt.float32),
                velocity=as_var(garment["cloth_velocities"], jt.float32),
                components=components,
                body_faces=as_var(body["body_triangles"], jt.int64),
                times=np.array(body["timestamps"], copy=True),
                stitch_indices=as_var(stitches, jt.int64),
                stitch_ratios=stitch_ratios,
                attachment_ids=attachment_ids,
                attachment_body_ids=attachment_body_ids,
                attachment_barycentric=attachment_barycentric,
                attachment_offsets=attachment_offsets,
                bodies=as_var(body["vertices"], jt.float32),
                body_faces_without_hands=body_faces_without_hands,
            )

    @classmethod
    def procedural(cls, *, rest, positions, velocity, components, times, device="auto",
                   faces=None, body_faces=None, body_at=None,
                   pin_mask=None, pins_at=None, prescribe_before_step=False,
                   tets=None, tet_density=None, tet_stiffness_scale=None, tet_components=None,
                   skin_tets=None, skin_weights=None, skin_faces=None) -> "Scene":
        _ = device
        empty_faces = jt.empty((0, 3), dtype=jt.int64)
        if body_at is None:
            empty_body = jt.empty((0, 3), dtype=jt.float32)
            body_at = lambda _t: empty_body
        return cls(
            rest=rest,
            faces=empty_faces if faces is None else faces,
            positions=positions,
            velocity=velocity,
            components=components,
            body_faces=empty_faces if body_faces is None else body_faces,
            times=times,
            stitch_indices=jt.empty((0, 3), dtype=jt.int64),
            stitch_ratios=jt.empty((0,), dtype=jt.float32),
            attachment_ids=jt.empty((0,), dtype=jt.int64),
            attachment_body_ids=jt.empty((0, 3), dtype=jt.int64),
            attachment_barycentric=jt.empty((0, 3), dtype=jt.float32),
            attachment_offsets=jt.empty((0, 3), dtype=jt.float32),
            pin_mask=pin_mask,
            prescribe_before_step=prescribe_before_step,
            body_fn=body_at,
            pins_fn=pins_at,
            tets=tets,
            tet_density=tet_density,
            tet_stiffness_scale=tet_stiffness_scale,
            tet_components=tet_components,
            skin_tets=skin_tets,
            skin_weights=skin_weights,
            skin_faces=skin_faces,
        )

    def body_at(self, time: float) -> jt.Var:
        if self.body_fn is not None:
            return self.body_fn(time)
        n_frames = int(self.bodies.shape[0])
        if n_frames == 1:
            return self.bodies[0].clone()
        t = float(self.times[0]) + float(time)
        index = min(max(int(np.searchsorted(self.times, t, side="right")) - 1, 0), len(self.times) - 2)
        span = float(self.times[index + 1] - self.times[index])
        fraction = 0.0 if span <= 0.0 else min(max((t - float(self.times[index])) / span, 0.0), 1.0)
        b0 = self.bodies[index]
        if fraction == 0.0:
            return b0.clone()
        b1 = self.bodies[index + 1]
        return b0 + float(fraction) * (b1 - b0)

    def pins_at(self, time: float) -> jt.Var | None:
        return None if self.pins_fn is None else self.pins_fn(time)

    def targets(self, body: jt.Var) -> jt.Var:
        return attachment_targets(
            body, self.attachment_body_ids, self.attachment_barycentric, self.attachment_offsets,
        )
