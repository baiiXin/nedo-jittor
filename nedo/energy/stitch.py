import jittor as jt
import numpy as np
import warp as wp

from ..cuda_ops import PinnedBuffer, clone_gpu, empty_gpu, init_cuda, zero_async, zeros_gpu
from ..warp_utils import KernelLauncher, from_jt

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _stitch_constraints(
    x: wp.array[wp.vec3], indices: wp.array2d[wp.int64], ratios: wp.array[float], stiffness: float,
    ids: wp.array[wp.int64], targets: wp.array[wp.vec3], attachment_stiffness: float,
    values: wp.array[float], gradient: wp.array[wp.vec3],
):
    row = wp.tid()
    if row < indices.shape[0]:
        i, j, k = indices[row, 0], indices[row, 1], indices[row, 2]
        r = ratios[row]
        gap = (x[i] - x[j]) - r * (x[k] - x[j])
        if values.shape[0] > 0:
            wp.atomic_add(values, 0, 0.5 * stiffness * wp.dot(gap, gap))
        if gradient.shape[0] > 0:
            force = stiffness * gap
            wp.atomic_add(gradient, i, force)
            wp.atomic_add(gradient, j, -(1.0 - r) * force)
            wp.atomic_add(gradient, k, -r * force)
    if row < ids.shape[0]:
        gap = x[ids[row]] - targets[row]
        if values.shape[0] > 0:
            wp.atomic_add(values, 1, 0.5 * attachment_stiffness * wp.dot(gap, gap))
        if gradient.shape[0] > 0:
            wp.atomic_add(gradient, ids[row], attachment_stiffness * gap)


class StitchEnergy:
    def __init__(self, base, indices: jt.Var, ratios: jt.Var, stiffness: float,
                 attachment_ids: jt.Var, attachment_stiffness: float):
        init_cuda()
        self.base = base
        self.indices = clone_gpu(indices)
        self.ratios = clone_gpu(ratios)
        self.stiffness = float(stiffness)
        self.attachment_ids = clone_gpu(attachment_ids)
        self.attachment_stiffness = float(attachment_stiffness)
        self.targets = None
        self.launcher = KernelLauncher()
        self.empty_values = empty_gpu((0,), jt.float32)
        self.empty_vectors = empty_gpu((0, 3), jt.float32)
        self._indices_wp = from_jt(self.indices)
        self._ratios_wp = from_jt(self.ratios)
        self._ids_wp = from_jt(self.attachment_ids)
        self._empty_targets_wp = from_jt(self.empty_vectors, dtype=wp.vec3)
        self._eval_values = zeros_gpu((2,), jt.float32)
        self._eval_pin = PinnedBuffer((2,), np.float32)

    def _constraints(self, candidate: jt.Var, values: jt.Var, gradient: jt.Var):
        if len(self.attachment_ids) and self.targets is None:
            raise ValueError("body attachment targets must be set before evaluation")
        count = max(len(self.indices), len(self.attachment_ids))
        if count:
            if self.targets is None:
                targets = self._empty_targets_wp
            else:
                targets = (self.targets, wp.vec3)
            self.launcher.launch(
                _stitch_constraints,
                count,
                inputs=[
                    (candidate, wp.vec3), self._indices_wp, self._ratios_wp,
                    self.stiffness, self._ids_wp, targets, self.attachment_stiffness,
                    values, (gradient, wp.vec3),
                ],
            )

    def evaluate(self, candidate: jt.Var, *args, **kwargs):
        value, terms = self.base.evaluate(candidate, *args, **kwargs)
        differentiate = (not jt.flags.no_grad) and (not candidate.is_stop_grad())
        if differentiate:
            values = zeros_gpu((2,), jt.float32)
            self._constraints(candidate, values, self.empty_vectors)
            terms["stitch"] = values[0]
            if len(self.attachment_ids):
                terms["attachment"] = values[1]
            return value + values.sum(), terms
        zero_async(self._eval_values)
        self._constraints(candidate, self._eval_values, self.empty_vectors)
        arr = self._eval_pin.copy_full_sync(self._eval_values)
        terms["stitch"] = float(arr[0])
        if len(self.attachment_ids):
            terms["attachment"] = float(arr[1])
        return value + float(arr[0] + arr[1]), terms

    def gradient(self, candidate: jt.Var, *args, **kwargs):
        gradient = self.base.gradient(candidate, *args, **kwargs)
        self._constraints(candidate, self.empty_values, gradient)
        return gradient
