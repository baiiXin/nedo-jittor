"""Warp interoperability helpers and cached kernel launcher for Jittor GPU tensors."""
from __future__ import annotations

import jittor as jt
import warp as wp

from .cuda_ops import cuda_ptr, default_warp_stream, init_cuda

_JT_TO_WP_DTYPE = {
    "float32": wp.float32,
    "float64": wp.float64,
    "float16": wp.float16,
    "int32": wp.int32,
    "int64": wp.int64,
    "uint8": wp.uint8,
    "bool": wp.uint8,
}


def warp_stream(device=None):
    init_cuda()
    return wp.get_stream("cuda")


def warp_device(device=None):
    init_cuda()
    return wp.get_device("cuda")


def _infer_wp_shape(var_shape: tuple[int, ...], wp_dtype):
    if wp_dtype is wp.vec3:
        assert len(var_shape) >= 1 and var_shape[-1] == 3, f"expected (..., 3) for wp.vec3, got {var_shape}"
        return var_shape[:-1]
    if wp_dtype is wp.vec4:
        assert len(var_shape) >= 1 and var_shape[-1] == 4, f"expected (..., 4) for wp.vec4, got {var_shape}"
        return var_shape[:-1]
    if wp_dtype is wp.mat33:
        assert len(var_shape) >= 2 and var_shape[-2:] == (3, 3), f"expected (..., 3, 3) for wp.mat33, got {var_shape}"
        return var_shape[:-2]
    return var_shape


def from_jt(var: jt.Var, *, dtype=None, shape=None, byte_offset: int = 0) -> wp.array:
    """Create a zero-copy Warp array view over a GPU Jittor Var."""
    init_cuda()
    wp_dtype = _JT_TO_WP_DTYPE[str(var.dtype)] if dtype is None else dtype
    var_shape = tuple(int(d) for d in var.shape)
    wp_shape = _infer_wp_shape(var_shape, wp_dtype) if shape is None else tuple(int(d) for d in shape)
    ptr = cuda_ptr(var)
    if ptr != 0:
        ptr += byte_offset
    return wp.array(ptr=ptr, dtype=wp_dtype, shape=wp_shape, device="cuda", copy=False)


def _param_key(value):
    if isinstance(value, jt.Var):
        return (jt.Var, cuda_ptr(value), tuple(int(d) for d in value.shape), str(value.dtype), None, None, 0)
    if isinstance(value, tuple):
        if len(value) == 2:
            var, dtype = value
            return (jt.Var, cuda_ptr(var), tuple(int(d) for d in var.shape), str(var.dtype), dtype, None, 0)
        if len(value) == 3:
            var, dtype, shape = value
            return (jt.Var, cuda_ptr(var), tuple(int(d) for d in var.shape), str(var.dtype), dtype, shape, 0)
        var, dtype, shape, offset = value
        return (jt.Var, cuda_ptr(var), tuple(int(d) for d in var.shape), str(var.dtype), dtype, shape, offset)
    if isinstance(value, wp.array):
        return (wp.array, value.ptr, value.shape, value.strides)
    if isinstance(value, wp.uint64):
        return (wp.uint64, value.value)
    return value


def _to_warp_arg(value):
    if isinstance(value, jt.Var):
        return from_jt(value)
    if isinstance(value, tuple):
        if len(value) == 2:
            var, dtype = value
            return from_jt(var, dtype=dtype)
        if len(value) == 3:
            var, dtype, shape = value
            return from_jt(var, dtype=dtype, shape=shape)
        var, dtype, shape, offset = value
        return from_jt(var, dtype=dtype, shape=shape, byte_offset=offset)
    return value


class KernelLauncher:
    """Cache Warp Launch descriptors per (kernel, stream) without pinning temporary GPU tensors.

    Inputs may be Warp arrays/scalars, raw Jittor Vars, or (var, wp_dtype[, shape[, byte_offset]]) tuples.
    Jittor Vars are wrapped with ``from_jt`` only when their pointer, shape, or dtype changes
    relative to the cached launch descriptor.
    """

    def __init__(self, *, max_blocks=0):
        self.commands = {}
        self.max_blocks = max_blocks

    def launch(self, kernel, count, inputs, *, device=None):
        init_cuda()
        dev = wp.get_device("cuda") if device is None else wp.get_device(device)
        stream = wp.get_stream(dev)
        key = (kernel, stream)
        cached = self.commands.get(key)
        keys = [_param_key(value) for value in inputs]
        if cached is None:
            wp_inputs = [_to_warp_arg(value) for value in inputs]
            command = wp.launch(
                kernel,
                count,
                inputs=wp_inputs,
                device=dev,
                stream=stream,
                record_cmd=True,
                max_blocks=self.max_blocks if kernel.grid_stride else 0,
            )
        else:
            command, old_count, old_keys = cached
            if count != old_count:
                command.set_dim(count)
            for index, (value, param_key, old_key) in enumerate(zip(inputs, keys, old_keys)):
                if param_key != old_key:
                    command.set_param_at_index(index, _to_warp_arg(value))
        self.commands[key] = (command, count, keys)
        command.launch()
