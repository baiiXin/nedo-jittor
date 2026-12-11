"""Stable Neo-Hookean tetrahedral elasticity wrapped around the base physical objective."""
import jittor as jt
import numpy as np
import warp as wp

from ..cuda_ops import (
    PinnedBuffer,
    cub_lib,
    cuda_ptr,
    current_stream_ptr,
    empty_gpu,
    from_numpy_gpu,
    init_cuda,
    to_numpy_gpu,
)
from ..warp_utils import KernelLauncher, from_jt

wp.set_module_options({"enable_backward": False})


@wp.func
def _tet_kinematics(x: wp.array[wp.vec3], tets: wp.array2d[wp.int32], dm: wp.mat33, t: int):
    i, j, k, l = tets[t, 0], tets[t, 1], tets[t, 2], tets[t, 3]
    f = wp.matrix_from_cols(x[j] - x[i], x[k] - x[i], x[l] - x[i]) * dm
    f0 = wp.vec3(f[0, 0], f[1, 0], f[2, 0])
    f1 = wp.vec3(f[0, 1], f[1, 1], f[2, 1])
    f2 = wp.vec3(f[0, 2], f[1, 2], f[2, 2])
    c0, c1, c2 = wp.cross(f1, f2), wp.cross(f2, f0), wp.cross(f0, f1)
    return i, j, k, l, f0, f1, f2, c0, c1, c2


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _tet_energy(
    x: wp.array[wp.vec3],
    tets: wp.array2d[wp.int32],
    dm_inverse: wp.array[wp.mat33],
    volume: wp.array[float],
    mu: float,
    lam: float,
    values: wp.array[float],
):
    t = wp.tid()
    _i, _j, _k, _l, f0, f1, f2, c0, _c1, _c2 = _tet_kinematics(x, tets, dm_inverse[t], t)
    stretch = wp.dot(f0, c0) - 1.0 - mu / lam
    invariant = wp.dot(f0, f0) + wp.dot(f1, f1) + wp.dot(f2, f2)
    values[t] = volume[t] * (0.5 * mu * (invariant - 3.0) + 0.5 * lam * stretch * stretch - 0.5 * mu * mu / lam)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _tet_gradient(
    x: wp.array[wp.vec3],
    tets: wp.array2d[wp.int32],
    dm_inverse: wp.array[wp.mat33],
    volume: wp.array[float],
    mu: float,
    lam: float,
    gradient: wp.array[wp.vec3],
):
    t = wp.tid()
    dm = dm_inverse[t]
    i, j, k, l, f0, f1, f2, c0, c1, c2 = _tet_kinematics(x, tets, dm, t)
    pressure = lam * (wp.dot(f0, c0) - 1.0 - mu / lam)
    stress = wp.matrix_from_cols(mu * f0 + pressure * c0, mu * f1 + pressure * c1, mu * f2 + pressure * c2)
    h = volume[t] * stress * wp.transpose(dm)
    gj = wp.vec3(h[0, 0], h[1, 0], h[2, 0])
    gk = wp.vec3(h[0, 1], h[1, 1], h[2, 1])
    gl = wp.vec3(h[0, 2], h[1, 2], h[2, 2])
    wp.atomic_add(gradient, i, -gj - gk - gl)
    wp.atomic_add(gradient, j, gj)
    wp.atomic_add(gradient, k, gk)
    wp.atomic_add(gradient, l, gl)


class TetEnergy:
    """Add Stable Neo-Hookean tetrahedral elasticity to the base physical objective."""

    def __init__(self, base):
        init_cuda()
        model = base.model
        self.base = base
        self.model = model
        self.mu, self.lam = model.tet_material.lame
        self.launcher = KernelLauncher()
        self._tets_i32 = from_numpy_gpu(to_numpy_gpu(model.tets).astype(np.int32), jt.int32)
        self._dm_inv = model.tet_dm_inverse
        if model.tet_stiffness_scale is not None:
            vol_np = to_numpy_gpu(model.tet_volume) * to_numpy_gpu(model.tet_stiffness_scale)
            self._volume = from_numpy_gpu(vol_np.astype(np.float32), jt.float32)
        else:
            self._volume = model.tet_volume
        self._tets_wp = from_jt(self._tets_i32)
        self._dm_inv_wp = from_jt(self._dm_inv, dtype=wp.mat33)
        self._volume_wp = from_jt(self._volume)
        self._eval_values = empty_gpu((len(self._tets_i32),), jt.float32)
        self._eval_sum = empty_gpu((1,), jt.float32)
        self._eval_pin = PinnedBuffer((1,), np.float32)

    def evaluate(self, candidate: jt.Var, *args, **kwargs):
        value, terms = self.base.evaluate(candidate, *args, **kwargs)
        differentiate = (not jt.flags.no_grad) and (not candidate.is_stop_grad())
        values = empty_gpu((len(self._tets_i32),), jt.float32) if differentiate else self._eval_values
        self.launcher.launch(
            _tet_energy,
            len(self._tets_i32),
            inputs=[
                (candidate, wp.vec3), self._tets_wp, self._dm_inv_wp, self._volume_wp,
                float(self.mu), float(self.lam), values,
            ],
        )
        if differentiate:
            elastic = values.sum()
            elastic.sync(False)
            terms["tet_elasticity"] = elastic
            return value + elastic, terms
        cub_lib().cu_sum_f32(cuda_ptr(values), cuda_ptr(self._eval_sum), len(self._tets_i32), current_stream_ptr())
        elastic_f = float(self._eval_pin.copy_full_sync(self._eval_sum)[0])
        terms["tet_elasticity"] = elastic_f
        return value + elastic_f, terms

    def gradient(self, candidate: jt.Var, *args, **kwargs):
        gradient = self.base.gradient(candidate, *args, **kwargs)
        self.launcher.launch(
            _tet_gradient,
            len(self._tets_i32),
            inputs=[
                (candidate, wp.vec3), self._tets_wp, self._dm_inv_wp, self._volume_wp,
                float(self.mu), float(self.lam), (gradient, wp.vec3),
            ],
        )
        return gradient
