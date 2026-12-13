"""100% Pure-Jittor seam stitch and body attachment constraint energies (CPU & GPU)."""

import jittor as jt

from ..ops import StaticGatherScatter, to_numpy, vec_norm_sq


class StitchEnergy:
    def __init__(self, base, indices: jt.Var, ratios: jt.Var, stiffness: float,
                 attachment_ids: jt.Var, attachment_stiffness: float):
        self.base = base
        self.indices = indices.int32().clone()
        self.ratios = ratios.float32().clone()
        self.stiffness = float(stiffness)
        self.attachment_ids = attachment_ids.int32().clone()
        self.attachment_stiffness = float(attachment_stiffness)
        self.targets = None
        self._stitch_scatter: StaticGatherScatter | None = None
        self._attach_scatter: StaticGatherScatter | None = None
        self._scatter_n_verts: int = -1

    def _ensure_scatters(self, n_verts: int):
        if self._scatter_n_verts == n_verts:
            return
        self._scatter_n_verts = n_verts
        self._stitch_scatter = StaticGatherScatter(to_numpy(self.indices), n_verts)
        self._attach_scatter = StaticGatherScatter(to_numpy(self.attachment_ids), n_verts)

    def evaluate(self, candidate: jt.Var, *args, **kwargs):
        value, terms = self.base.evaluate(candidate, *args, **kwargs)
        differentiate = (not jt.flags.no_grad) and (not candidate.is_stop_grad())
        if int(self.attachment_ids.numel()) > 0 and self.targets is None:
            raise ValueError("body attachment targets must be set before evaluation")

        stitch_val = jt.zeros((1,), dtype=jt.float32)[0]
        if int(self.indices.shape[0]) > 0 and self.stiffness != 0.0:
            i, j, k = self.indices[:, 0], self.indices[:, 1], self.indices[:, 2]
            gap = (candidate[i] - candidate[j]) - self.ratios.unsqueeze(-1) * (candidate[k] - candidate[j])
            stitch_val = (0.5 * self.stiffness * vec_norm_sq(gap)).sum()

        att_val = jt.zeros((1,), dtype=jt.float32)[0]
        if int(self.attachment_ids.numel()) > 0 and self.attachment_stiffness != 0.0:
            gap_a = candidate[self.attachment_ids] - self.targets
            att_val = (0.5 * self.attachment_stiffness * vec_norm_sq(gap_a)).sum()

        if differentiate:
            terms["stitch"] = stitch_val
            if int(self.attachment_ids.numel()) > 0:
                terms["attachment"] = att_val
            return value + stitch_val + att_val, terms
        sv = float(stitch_val.item())
        av = float(att_val.item())
        terms["stitch"] = sv
        if int(self.attachment_ids.numel()) > 0:
            terms["attachment"] = av
        return value + sv + av, terms

    def gradient(self, candidate: jt.Var, *args, **kwargs) -> jt.Var:
        gradient = self.base.gradient(candidate, *args, **kwargs)
        n_verts = int(candidate.shape[0])
        if int(self.attachment_ids.numel()) > 0 and self.targets is None:
            raise ValueError("body attachment targets must be set before evaluation")

        self._ensure_scatters(n_verts)
        if int(self.indices.shape[0]) > 0 and self.stiffness != 0.0:
            i, j, k = self.indices[:, 0], self.indices[:, 1], self.indices[:, 2]
            r = self.ratios.unsqueeze(-1)
            gap = (candidate[i] - candidate[j]) - r * (candidate[k] - candidate[j])
            force = self.stiffness * gap
            gradient = gradient + self._stitch_scatter.scatter_add_vec3(
                jt.stack((force, -(1.0 - r) * force, -r * force), dim=1)
            )
        if int(self.attachment_ids.numel()) > 0 and self.attachment_stiffness != 0.0:
            gap_a = candidate[self.attachment_ids] - self.targets
            gradient = gradient + self._attach_scatter.scatter_add_vec3(self.attachment_stiffness * gap_a)
        return gradient
