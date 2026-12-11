from dataclasses import dataclass
import math

import jittor as jt
import numpy as np

from .cuda_ops import clone_gpu, empty_gpu, from_numpy_gpu, zeros_like_gpu


def _select_by_mask(tensors: tuple[jt.Var, ...], mask: jt.Var) -> tuple[jt.Var, ...]:
    if mask.numel() == 0:
        return tuple(empty_gpu((0,), t.dtype) for t in tensors)
    idx = jt.where(mask)[0]
    idx.sync(False)
    if idx.numel() == 0:
        return tuple(empty_gpu((0,), t.dtype) for t in tensors)
    out = []
    for t in tensors:
        sel = t[idx]
        sel.sync(False)
        out.append(sel)
    return tuple(out)


@dataclass(frozen=True)
class ContactPlanes:
    collision_points: jt.Var
    collision_displacement: jt.Var
    collision_normals: jt.Var

    def clone(self) -> "ContactPlanes":
        return ContactPlanes(
            clone_gpu(self.collision_points),
            clone_gpu(self.collision_displacement),
            clone_gpu(self.collision_normals),
        )


@dataclass(frozen=True)
class BodyContact:
    points: jt.Var
    displacement: jt.Var
    face_ids: jt.Var
    barycentric: jt.Var
    outward_normals: jt.Var
    clearance: jt.Var
    collision_points: jt.Var
    collision_displacement: jt.Var
    collision_normals: jt.Var

    @classmethod
    def single(cls, points, displacement, face_ids, barycentric, outward_normals, clearance):
        return cls(
            points, displacement, face_ids, barycentric, outward_normals, clearance,
            points.reshape(points.shape[0], 1, 3),
            displacement.reshape(displacement.shape[0], 1, 3),
            outward_normals.reshape(outward_normals.shape[0], 1, 3),
        )

    def planes(self) -> ContactPlanes:
        return ContactPlanes(self.collision_points, self.collision_displacement, self.collision_normals)


@dataclass(frozen=True)
class ContactPairs:
    vertex_ids: jt.Var
    face_ids: jt.Var
    edge_a: jt.Var
    edge_b: jt.Var

    def tensors(self):
        return (self.vertex_ids, self.face_ids, self.edge_a, self.edge_b)

    def select(self, vt_mask: jt.Var, ee_mask: jt.Var) -> "ContactPairs":
        vt_v, vt_f = _select_by_mask((self.vertex_ids, self.face_ids), vt_mask)
        ee_a, ee_b = _select_by_mask((self.edge_a, self.edge_b), ee_mask)
        return ContactPairs(vt_v, vt_f, ee_a, ee_b)


@dataclass(frozen=True)
class Control:
    body_current: jt.Var
    body_next: jt.Var
    pin_targets: jt.Var | None = None
    attachment_targets: jt.Var | None = None


@dataclass
class History:
    last_gradient: jt.Var
    last_update: jt.Var
    log_scale: jt.Var

    @classmethod
    def zeros(cls, like: jt.Var, initial_scale: float = 1e-4) -> "History":
        scale_shape = (*like.shape[:-2], 1, 3)
        log_scale = from_numpy_gpu(np.full(scale_shape, math.log(initial_scale), dtype=np.float32))
        return cls(zeros_like_gpu(like), zeros_like_gpu(like), log_scale)

    def detach(self) -> "History":
        return History(
            self.last_gradient.detach(),
            self.last_update.detach(),
            self.log_scale.detach(),
        )

    def clone(self) -> "History":
        return History(
            clone_gpu(self.last_gradient),
            clone_gpu(self.last_update),
            clone_gpu(self.log_scale),
        )


@dataclass(frozen=True)
class ContactSnapshot:
    reference: jt.Var
    contacts: ContactPairs


@dataclass
class State:
    positions: jt.Var
    velocity: jt.Var
    previous_velocity: jt.Var | None = None
    history: History | None = None
    candidate: jt.Var | None = None
    inertial: jt.Var | None = None
    iteration: int = 0
    frame: int = 0
    collision_snapshot: ContactSnapshot | None = None
    body_contact: BodyContact | ContactPlanes | None = None
