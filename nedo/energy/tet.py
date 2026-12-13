"""100% Pure-Jittor Stable Neo-Hookean tetrahedral elasticity (Ascend ACL exact-FP32 optimized)."""

import jittor as jt
import numpy as np

from ..ops import StaticGatherScatter, as_var, to_numpy, vec_cross, vec_dot


class _TetElasticFn(jt.Function):
    def execute(self, candidate: jt.Var, energy: jt.Var, grad: jt.Var):
        self.grad = grad
        return energy

    def grad(self, grad_output: jt.Var):
        return grad_output * self.grad, None, None


class TetEnergy:
    """Add Stable Neo-Hookean tetrahedral elasticity to the base physical objective.

    Uses exact FP32 vector contraction for 3x3 deformation/stress products (avoiding
    Ascend Cube HF32 down-precision in aclnnBatchMatMul) and StaticGatherScatter
    for zero-fallback NPU-native force assembly.
    """

    def __init__(self, base):
        model = base.model
        self.base = base
        self.model = model
        self.mu, self.lam = model.tet_material.lame
        self._tets = model.tets.int32()
        self._dm_inv = model.tet_dm_inverse.float32()
        self._dm_inv_t = self._dm_inv.transpose(0, 2, 1).clone()  # (T, c, k)
        if model.tet_stiffness_scale is not None:
            self._volume = (model.tet_volume * model.tet_stiffness_scale).float32()
        else:
            self._volume = model.tet_volume.float32()
        self._vol_dm_inv = (self._volume.reshape(-1, 1, 1) * self._dm_inv).clone()  # (T, k, c)
        self._cyc1 = as_var(np.array([1, 2, 0], dtype=np.int32), jt.int32).reshape(1, 3, 1)
        self._cyc2 = as_var(np.array([2, 0, 1], dtype=np.int32), jt.int32).reshape(1, 3, 1)
        self._scatter = StaticGatherScatter(to_numpy(model.tets), len(model.rest))

    def _kinematics(self, x: jt.Var):
        # Single gather (T, 4, 3); ds_t[t, k, r] = (x[j/k/l] - x[i])[t, r]
        xt = x[self._tets]
        ds_t = xt[:, 1:, :] - xt[:, 0:1, :]
        # Exact IEEE FP32 3x3 contraction: f_t[t, c, r] = sum_k dm_inv_t[t, c, k] * ds_t[t, k, r]
        f_t = (ds_t.unsqueeze(1) * self._dm_inv_t.unsqueeze(3)).sum(dim=2)  # (T, 3, 3)
        f_cyc1 = jt.gather(f_t, 1, self._cyc1.broadcast(f_t.shape))
        f_cyc2 = jt.gather(f_t, 1, self._cyc2.broadcast(f_t.shape))
        cof_t = vec_cross(f_cyc1, f_cyc2)  # (T, 3, 3)
        return f_t, cof_t

    def _tet_grad(self, x: jt.Var) -> jt.Var:
        n_verts = int(x.shape[0])
        if int(self._tets.shape[0]) == 0:
            return jt.zeros((n_verts, 3), dtype=jt.float32)
        f_t, cof_t = self._kinematics(x)
        mu, lam = float(self.mu), float(self.lam)
        pressure = (lam * (vec_dot(f_t[:, 0], cof_t[:, 0]) - 1.0 - mu / lam)).reshape(-1, 1, 1)
        stress_t = mu * f_t + pressure * cof_t  # (T, c, r)
        # h_t[t, k, r] = sum_c vol_dm_inv[t, k, c] * stress_t[t, c, r]
        h_t = (self._vol_dm_inv.unsqueeze(3) * stress_t.unsqueeze(1)).sum(dim=2)  # (T, 3, 3) = (gj, gk, gl)
        gi = -h_t.sum(dim=1, keepdims=True)  # (T, 1, 3)
        per_tet = jt.concat((gi, h_t), dim=1)  # (T, 4, 3)
        return self._scatter.scatter_add_vec3(per_tet)

    def _tet_val(self, x: jt.Var) -> jt.Var:
        if int(self._tets.shape[0]) == 0:
            return jt.zeros((1,), dtype=jt.float32)[0]
        f_t, cof_t = self._kinematics(x)
        mu, lam = float(self.mu), float(self.lam)
        stretch = vec_dot(f_t[:, 0], cof_t[:, 0]) - 1.0 - mu / lam
        invariant = (f_t * f_t).sum(dims=(1, 2))
        density = 0.5 * mu * (invariant - 3.0) + 0.5 * lam * stretch * stretch - 0.5 * mu * mu / lam
        return (self._volume * density).sum()

    def evaluate(self, candidate: jt.Var, *args, **kwargs):
        value, terms = self.base.evaluate(candidate, *args, **kwargs)
        differentiate = (not jt.flags.no_grad) and (not candidate.is_stop_grad())
        elastic = self._tet_val(candidate)
        if differentiate:
            elastic = _TetElasticFn.apply(candidate, elastic, self._tet_grad(candidate))
            terms["tet_elasticity"] = elastic
            return value + elastic, terms
        elastic_f = float(elastic.item())
        terms["tet_elasticity"] = elastic_f
        return value + elastic_f, terms

    def gradient(self, candidate: jt.Var, *args, **kwargs) -> jt.Var:
        gradient = self.base.gradient(candidate, *args, **kwargs)
        return gradient + self._tet_grad(candidate)
