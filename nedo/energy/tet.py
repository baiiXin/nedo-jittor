"""100% Pure-Jittor Stable Neo-Hookean tetrahedral elasticity (CPU & GPU)."""

import jittor as jt

from ..ops import scatter_add_vec3, vec_cross, vec_dot


class _TetElasticFn(jt.Function):
    def execute(self, candidate: jt.Var, energy: jt.Var, grad: jt.Var):
        self.grad = grad
        return energy

    def grad(self, grad_output: jt.Var):
        return grad_output * self.grad, None, None


class TetEnergy:
    """Add Stable Neo-Hookean tetrahedral elasticity to the base physical objective."""

    def __init__(self, base):
        model = base.model
        self.base = base
        self.model = model
        self.mu, self.lam = model.tet_material.lame
        self._tets = model.tets.int32()
        self._dm_inv = model.tet_dm_inverse
        if model.tet_stiffness_scale is not None:
            self._volume = model.tet_volume * model.tet_stiffness_scale
        else:
            self._volume = model.tet_volume
        self._vol_u = self._volume.unsqueeze(-1)
        # Pre-unpack 3x3 Dm_inv entries so kinematics & stress fuse without batched 3x3 GEMM launches
        dm = self._dm_inv
        self._dm00, self._dm01, self._dm02 = dm[:, 0, 0:1], dm[:, 0, 1:2], dm[:, 0, 2:3]
        self._dm10, self._dm11, self._dm12 = dm[:, 1, 0:1], dm[:, 1, 1:2], dm[:, 1, 2:3]
        self._dm20, self._dm21, self._dm22 = dm[:, 2, 0:1], dm[:, 2, 1:2], dm[:, 2, 2:3]

    def _kinematics(self, x: jt.Var):
        i, j, k, l = self._tets[:, 0], self._tets[:, 1], self._tets[:, 2], self._tets[:, 3]
        xi = x[i]
        d0, d1, d2 = x[j] - xi, x[k] - xi, x[l] - xi
        f0 = d0 * self._dm00 + d1 * self._dm10 + d2 * self._dm20
        f1 = d0 * self._dm01 + d1 * self._dm11 + d2 * self._dm21
        f2 = d0 * self._dm02 + d1 * self._dm12 + d2 * self._dm22
        c0 = vec_cross(f1, f2)
        c1 = vec_cross(f2, f0)
        c2 = vec_cross(f0, f1)
        return i, j, k, l, f0, f1, f2, c0, c1, c2

    def _tet_grad(self, x: jt.Var) -> jt.Var:
        n_verts = int(x.shape[0])
        if int(self._tets.shape[0]) == 0:
            return jt.zeros((n_verts, 3), dtype=jt.float32)
        i, j, k, l, f0, f1, f2, c0, c1, c2 = self._kinematics(x)
        mu, lam = float(self.mu), float(self.lam)
        pressure = (lam * (vec_dot(f0, c0) - 1.0 - mu / lam)).unsqueeze(-1)
        vol = self._vol_u
        p0 = vol * (mu * f0 + pressure * c0)
        p1 = vol * (mu * f1 + pressure * c1)
        p2 = vol * (mu * f2 + pressure * c2)
        gj = p0 * self._dm00 + p1 * self._dm01 + p2 * self._dm02
        gk = p0 * self._dm10 + p1 * self._dm11 + p2 * self._dm12
        gl = p0 * self._dm20 + p1 * self._dm21 + p2 * self._dm22
        return (
            scatter_add_vec3(i, -gj - gk - gl, n_verts)
            + scatter_add_vec3(j, gj, n_verts)
            + scatter_add_vec3(k, gk, n_verts)
            + scatter_add_vec3(l, gl, n_verts)
        )

    def _tet_val(self, x: jt.Var) -> jt.Var:
        if int(self._tets.shape[0]) == 0:
            return jt.zeros((1,), dtype=jt.float32)[0]
        _, _, _, _, f0, f1, f2, c0, _, _ = self._kinematics(x)
        mu, lam = float(self.mu), float(self.lam)
        stretch = vec_dot(f0, c0) - 1.0 - mu / lam
        invariant = vec_dot(f0, f0) + vec_dot(f1, f1) + vec_dot(f2, f2)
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
