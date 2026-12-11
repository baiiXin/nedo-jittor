from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import jittor as jt
import numpy as np
import warp as wp

from .cuda_ops import cub_lib, cuda_ptr, current_stream_ptr, empty_gpu, from_numpy_gpu, init_cuda
from .warp_utils import KernelLauncher, from_jt

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _attachment_targets_kernel(
    body: wp.array[wp.vec3],
    ids: wp.array2d[wp.int64],
    barycentric: wp.array[wp.vec3],
    offsets: wp.array[wp.vec3],
    out: wp.array[wp.vec3],
):
    i = wp.tid()
    t0 = body[int(ids[i, 0])]
    t1 = body[int(ids[i, 1])]
    t2 = body[int(ids[i, 2])]
    e1 = t1 - t0
    e2 = t2 - t0
    first = wp.normalize(e1)
    normal = wp.normalize(wp.cross(first, e2))
    second = wp.cross(normal, first)
    b = barycentric[i]
    off = offsets[i]
    base = b[0] * t0 + b[1] * t1 + b[2] * t2
    out[i] = base + first * off[0] + second * off[1] + normal * off[2]


_ATTACHMENT_LAUNCHER = KernelLauncher()


def _to_tensor(value, device=None, dtype=jt.float32) -> jt.Var:
    init_cuda()
    return from_numpy_gpu(value, dtype=dtype)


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
    out = empty_gpu((n, 3), jt.float32)
    if n > 0:
        _ATTACHMENT_LAUNCHER.launch(
            _attachment_targets_kernel,
            n,
            [
                (body, wp.vec3),
                ids,
                (barycentric, wp.vec3),
                (offsets, wp.vec3),
                (out, wp.vec3),
            ],
        )
    return out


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
    def from_dir(cls, path: str | Path, device="cuda") -> "Scene":
        init_cuda()
        path = Path(path)
        with np.load(path / "garment.npz") as garment, np.load(path / "body.npz") as body:
            positions = garment["cloth_positions"]
            components = garment["component_id"]
            if "stitch_indices" in garment:
                stitches = garment["stitch_indices"]
            else:
                stitches = np.empty((0, 3))
            rest = garment["rest"]
            if stitches.size:
                rest = place_panels(rest, positions, components)
                stitch_ratios = _to_tensor(garment["stitch_ratio"], device)
            else:
                stitch_ratios = empty_gpu((0,), jt.float32)

            if "body_triangles_without_hands" in body:
                body_faces_without_hands = _to_tensor(body["body_triangles_without_hands"], device, jt.int64)
            else:
                body_faces_without_hands = None

            if "cloth_vertex_ids" in garment:
                attachment_ids = _to_tensor(garment["cloth_vertex_ids"], device, jt.int64)
                attachment_body_ids = _to_tensor(garment["body_vertex_ids"], device, jt.int64)
                attachment_barycentric = _to_tensor(garment["barycentric"], device)
                attachment_offsets = _to_tensor(garment["local_offset"], device)
            else:
                attachment_ids = empty_gpu((0,), jt.int64)
                attachment_body_ids = empty_gpu((0, 3), jt.int64)
                attachment_barycentric = empty_gpu((0, 3), jt.float32)
                attachment_offsets = empty_gpu((0, 3), jt.float32)

            return cls(
                rest=_to_tensor(rest, device),
                faces=_to_tensor(garment["triangles"], device, jt.int64),
                positions=_to_tensor(positions, device),
                velocity=_to_tensor(garment["cloth_velocities"], device),
                components=components,
                body_faces=_to_tensor(body["body_triangles"], device, jt.int64),
                times=np.array(body["timestamps"], copy=True),
                stitch_indices=_to_tensor(stitches, device, jt.int64),
                stitch_ratios=stitch_ratios,
                attachment_ids=attachment_ids,
                attachment_body_ids=attachment_body_ids,
                attachment_barycentric=attachment_barycentric,
                attachment_offsets=attachment_offsets,
                bodies=_to_tensor(body["vertices"], device),
                body_faces_without_hands=body_faces_without_hands,
            )

    @classmethod
    def procedural(cls, *, rest, positions, velocity, components, times, device,
                   faces=None, body_faces=None, body_at=None,
                   pin_mask=None, pins_at=None, prescribe_before_step=False,
                   tets=None, tet_density=None, tet_stiffness_scale=None, tet_components=None,
                   skin_tets=None, skin_weights=None, skin_faces=None) -> "Scene":
        init_cuda()
        empty_faces = empty_gpu((0, 3), jt.int64)
        if body_at is None:
            empty_body = empty_gpu((0, 3), jt.float32)
            body_at = lambda _t: empty_body
        return cls(
            rest=rest,
            faces=empty_faces if faces is None else faces,
            positions=positions,
            velocity=velocity,
            components=components,
            body_faces=empty_faces if body_faces is None else body_faces,
            times=times,
            stitch_indices=empty_gpu((0, 3), jt.int64),
            stitch_ratios=empty_gpu((0,), jt.float32),
            attachment_ids=empty_gpu((0,), jt.int64),
            attachment_body_ids=empty_gpu((0, 3), jt.int64),
            attachment_barycentric=empty_gpu((0, 3), jt.float32),
            attachment_offsets=empty_gpu((0, 3), jt.float32),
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
        n_verts = int(self.bodies.shape[1])
        frame_floats = n_verts * 3
        frame_bytes = frame_floats * 4
        base_ptr = cuda_ptr(self.bodies)
        out = empty_gpu((n_verts, 3), jt.float32)
        if n_frames == 1:
            if frame_bytes > 0:
                from .cuda_ops import copy_d2d
                copy_d2d(out, self.bodies, nbytes=frame_bytes)
            return out
        time = self.times[0] + time
        index = min(max(int(np.searchsorted(self.times, time, side="right")) - 1, 0), len(self.times) - 2)
        span = float(self.times[index + 1] - self.times[index])
        fraction = 0.0 if span <= 0.0 else min(max(float(time - self.times[index]) / span, 0.0), 1.0)
        if frame_floats > 0:
            cub_lib().cu_lerp_f32(
                base_ptr + index * frame_bytes,
                base_ptr + (index + 1) * frame_bytes,
                float(fraction),
                cuda_ptr(out),
                frame_floats,
                current_stream_ptr(),
            )
        return out

    def pins_at(self, time: float) -> jt.Var | None:
        return None if self.pins_fn is None else self.pins_fn(time)

    def targets(self, body: jt.Var) -> jt.Var:
        return attachment_targets(
            body, self.attachment_body_ids, self.attachment_barycentric, self.attachment_offsets,
        )
