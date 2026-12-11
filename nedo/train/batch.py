from dataclasses import dataclass
import math

import jittor as jt
import numpy as np
import warp as wp

from ..collision.body import BodyShape, allocate_contact_outputs, contact_point, query_components
from ..cuda_ops import (
    clone_gpu,
    copy_d2d,
    cub_lib,
    cuda_ptr,
    current_stream_ptr,
    empty_gpu,
    fill_i32,
    from_numpy_gpu,
    to_list_gpu,
    to_numpy_gpu,
    zero_async,
    zeros_gpu,
    zeros_like_gpu,
)
from ..energy.kernels import EnergyTrajectory, trajectory_energy, trajectory_gradient, trajectory_total_energy
from ..energy.physical import EnergyTerms, set_trajectory_state
from ..nn.network import MeshGraph, forward_packed, packed_node_features
from ..solver.solver import StepResult
from ..state import BodyContact, ContactSnapshot, History
from ..warp_utils import from_jt

wp.set_module_options({"enable_backward": False, "fuse_fp": False})

_TOTAL_ENERGY_BINS = 256


@dataclass
class EpisodeCache:
    """Transient per-frame Warp trajectory template and reusable per-step gradient cache."""

    trajectory_ct: object = None
    bins: int = 0
    pair_count: int = 0
    refs: object = None
    grad: jt.Var | None = None
    grad_key: tuple[float, float] | None = None
    pending_grad: tuple[tuple[float, float], jt.Var] | None = None

    def commit_gradient(self):
        if self.pending_grad is not None:
            self.grad_key, self.grad = self.pending_grad
            self.pending_grad = None

    def clear_gradient(self):
        self.grad = None
        self.grad_key = None
        self.pending_grad = None


@wp.kernel
def _physical_energy_batch(trajectories: wp.array[EnergyTrajectory]):
    row, index = wp.tid()
    t = trajectories[row]
    if index < t.count:
        trajectory_energy(index, t, True)


@wp.kernel
def _physical_gradient_batch(trajectories: wp.array[EnergyTrajectory]):
    row, index = wp.tid()
    t = trajectories[row]
    if index < t.count:
        trajectory_gradient(index, t)


@wp.kernel
def _physical_total_energy_batch(trajectories: wp.array[EnergyTrajectory]):
    row, index = wp.tid()
    t = trajectories[row]
    if index < t.count:
        trajectory_total_energy(index, t)


class _TotalEnergy(jt.Function):
    def execute(self, candidate: jt.Var, total: jt.Var, summed_gradient: jt.Var, node_ids: jt.Var):
        self.summed_gradient = summed_gradient
        self.node_ids = node_ids
        return total

    def grad(self, grad_output: jt.Var):
        return grad_output[self.node_ids].unsqueeze(-1) * self.summed_gradient, None, None, None


class _TrajectoryBatchBuffer:
    """Ring buffer of pinned host + device EnergyTrajectory arrays to avoid per-step alloc/ctypes churn."""

    def __init__(self, slots: int = 4):
        self._slots = slots
        self._cursor = 0
        self._capacity = 0
        self._ring = []

    def _ensure(self, count: int):
        if count <= self._capacity:
            return
        self._capacity = max(count, self._capacity * 2, 8)
        c_type = EnergyTrajectory.ctype
        self._ring = []
        for _ in range(self._slots):
            host = wp.empty(self._capacity, dtype=EnergyTrajectory, device="cpu", pinned=True)
            dev = wp.empty(self._capacity, dtype=EnergyTrajectory, device="cuda")
            buf = (c_type * self._capacity).from_address(host.ptr)
            self._ring.append((host, dev, buf))

    def upload(self, ctype_list) -> wp.array:
        n = len(ctype_list)
        self._ensure(n)
        host, dev, buf = self._ring[self._cursor]
        self._cursor = (self._cursor + 1) % self._slots
        for i, ct in enumerate(ctype_list):
            buf[i] = ct
        wp.copy(dev, host, count=n)
        return dev


_TRAJECTORY_BUFFER = _TrajectoryBatchBuffer()


def _patch_vec3_1d(arr, ptr: int, n: int):
    arr.data = ptr
    arr.grad = 0
    arr.shape[0] = n
    arr.strides[0] = 12
    arr.ndim = 1


def _patch_f32_2d(arr, ptr: int, rows: int, cols: int):
    arr.data = ptr
    arr.grad = 0
    arr.shape[0] = rows
    arr.shape[1] = cols
    arr.strides[0] = cols * 4
    arr.strides[1] = 4
    arr.ndim = 2


def cache_episode_trajectory(episode):
    """Build and cache the static per-frame EnergyTrajectory ctypes template on an episode."""
    cache = getattr(episode, "_cache", None)
    if cache is None:
        return
    state = episode.state
    inertial = clone_gpu(state.inertial)
    current = clone_gpu(state.positions)
    trajectory = episode.solver.energy.build_trajectory(
        state.body_contact, state.collision_snapshot.contacts, 0.0, 0.0)
    trajectory.inertial = from_jt(inertial, dtype=wp.vec3)
    trajectory.current = from_jt(current, dtype=wp.vec3)
    cache.trajectory_ct = trajectory.__ctype__()
    cache.bins = episode.solver.energy.bins
    cache.pair_count = len(trajectory.vertices) + len(trajectory.first_edges)
    cache.refs = (state.body_contact, state.collision_snapshot, inertial, current)
    cache.clear_gradient()


@wp.kernel
def _closest_batch(candidate: wp.array2d[wp.vec3], current: wp.array2d[wp.vec3], next: wp.array2d[wp.vec3],
                   faces: wp.array2d[wp.int32], meshes: wp.array[wp.uint64],
                   points: wp.array2d[wp.vec3], motion: wp.array2d[wp.vec3], ids: wp.array2d[wp.int64],
                   bary: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3], clearance: wp.array2d[float]):
    row, i = wp.tid()
    p, d, face, weights, n, gap = contact_point(candidate[row, i], current[row], next[row], faces, meshes[row], 1.0e8)
    points[row, i] = p
    motion[row, i] = d
    ids[row, i] = face
    bary[row, i] = weights
    normals[row, i] = n
    clearance[row, i] = gap


def query_body_batch(queries, candidate: jt.Var, body_next: jt.Var, body_current: jt.Var):
    ids = [query.refit(body_next[row], update_bounds=False) for row, query in enumerate(queries)]
    meshes = from_numpy_gpu(np.asarray(ids, dtype=np.int64), jt.int64)
    tensors, outputs = allocate_contact_outputs(candidate)
    wp.launch(
        _closest_batch,
        tuple(int(d) for d in candidate.shape[:2]),
        inputs=[
            from_jt(candidate, dtype=wp.vec3),
            from_jt(body_current, dtype=wp.vec3),
            from_jt(body_next, dtype=wp.vec3),
            from_jt(queries[0].faces),
            from_jt(meshes, dtype=wp.uint64),
        ],
        outputs=outputs,
    )
    shape_count = len(queries[0].components)
    if shape_count == 1:
        return [BodyContact.single(*(tensor[row] for tensor in tensors)) for row in range(int(candidate.shape[0]))]
    shapes = wp.array([shape for query in queries for shape in query.shapes], dtype=BodyShape, device="cuda")
    collisions = query_components(candidate, body_next, body_current, shapes, shape_count)
    return [BodyContact(*(tensor[row] for tensor in (*tensors, *collisions))) for row in range(int(candidate.shape[0]))]


def detect_batch(detectors, positions, radius):
    if not detectors:
        return []
    if len(set(detectors)) != len(detectors):
        return [detector.detect(x, radius, capture=False) for detector, x in zip(detectors, positions)]
    queries = [detector.get_query(x, radius, detector.config.edge_eps, capture=False)
               for detector, x in zip(detectors, positions)]
    summaries = [to_list_gpu(query.run(x)) for query, x in zip(queries, positions)]
    return [detector.collect_pairs(query, counts) for detector, query, counts in zip(detectors, queries, summaries)]


class BatchedEnergy:
    def __init__(self, episodes, body_stiffness, cloth_stiffness):
        self.episodes = episodes
        self.sizes = [len(e.solver.model.rest) for e in episodes]
        self.bins = max(e.solver.energy.bins for e in episodes)
        self.body_stiffness = float(body_stiffness)
        self.cloth_stiffness = float(cloth_stiffness)
        self.ctypes = []
        self.counts = []
        for episode in episodes:
            cache = getattr(episode, "_cache", None)
            ct = None if cache is None else cache.trajectory_ct
            if ct is None:
                trajectory = episode.solver.energy.build_trajectory(
                    episode.state.body_contact, episode.state.collision_snapshot.contacts,
                    self.body_stiffness, self.cloth_stiffness if episode.cloth_contact else 0.0)
                ct = trajectory.__ctype__()
                bins = episode.solver.energy.bins
                pair_count = len(trajectory.vertices) + len(trajectory.first_edges)
            else:
                bins = cache.bins
                pair_count = cache.pair_count
            cloth_k = self.cloth_stiffness if episode.cloth_contact else 0.0
            count = max(bins, pair_count) if cloth_k else bins
            ct.body_k = self.body_stiffness
            ct.cloth_k = cloth_k
            ct.count = count
            self.ctypes.append(ct)
            self.counts.append(count)
        self.count = max(self.counts)

    def _patch_io(self, candidate, grad, inertial, current, *, rows=None, values=None):
        cand_ptr = cuda_ptr(candidate)
        grad_ptr = cuda_ptr(grad)
        in_ptr = None if inertial is None else cuda_ptr(inertial)
        cur_ptr = None if current is None else cuda_ptr(current)
        val_ptr = None if values is None else cuda_ptr(values)
        val_row_bytes = _TOTAL_ENERGY_BINS * 4
        selected_set = None if rows is None else set(rows)
        active = []
        max_count = 0
        offset = 0
        for row, (ct, size, count) in enumerate(zip(self.ctypes, self.sizes, self.counts)):
            if selected_set is None or row in selected_set:
                byte_off = offset * 12
                _patch_vec3_1d(ct.x, cand_ptr + byte_off, size)
                if in_ptr is not None:
                    _patch_vec3_1d(ct.inertial, in_ptr + byte_off, size)
                if cur_ptr is not None:
                    _patch_vec3_1d(ct.current, cur_ptr + byte_off, size)
                if val_ptr is not None:
                    _patch_f32_2d(ct.values, val_ptr + row * val_row_bytes, 1, _TOTAL_ENERGY_BINS)
                _patch_vec3_1d(ct.summed_gradient, grad_ptr + byte_off, size)
                active.append(ct)
                if count > max_count:
                    max_count = count
            offset += size
        return active, max_count

    def gradient(self, candidate, inertial=None, current=None, rows=None, out=None):
        if out is None:
            grad = zeros_like_gpu(candidate)
        else:
            zero_async(out)
            grad = out
        active, max_count = self._patch_io(candidate, grad, inertial, current, rows=rows)
        if active:
            dev_arr = _TRAJECTORY_BUFFER.upload(active)
            wp.launch(_physical_gradient_batch, (len(active), max_count), inputs=[dev_arr])
        return grad

    def total_and_gradient(self, candidate, inertial=None, current=None):
        values = zeros_gpu((len(self.sizes), _TOTAL_ENERGY_BINS), jt.float32)
        grad = zeros_like_gpu(candidate)
        active, max_count = self._patch_io(candidate, grad, inertial, current, values=values)
        dev_arr = _TRAJECTORY_BUFFER.upload(active)
        wp.launch(_physical_total_energy_batch, (len(active), max_count), inputs=[dev_arr])
        total = values.sum(-1)
        total.sync(False)
        return total, grad

    def total_energy(self, candidate, node_ids, inertial=None, current=None):
        total, grad = self.total_and_gradient(candidate, inertial, current)
        return _TotalEnergy.apply(candidate, total, grad, node_ids), grad

    def raw(self, candidate, inertial, current):
        values = zeros_gpu((len(self.sizes), 8, self.bins), jt.float32)
        gradients = zeros_gpu((8, len(candidate), 3), jt.float32)
        trajectories = [
            e.solver.energy.build_trajectory(
                e.state.body_contact, e.state.collision_snapshot.contacts,
                self.body_stiffness, self.cloth_stiffness if e.cloth_contact else 0.0)
            for e in self.episodes]
        offset = 0
        for row, (trajectory, size) in enumerate(zip(trajectories, self.sizes)):
            nodes = slice(offset, offset + size)
            set_trajectory_state(trajectory, candidate[nodes], inertial[nodes], current[nodes],
                                 values[row], gradients[:, nodes])
            offset += size
        dev_arr = wp.array(trajectories, dtype=EnergyTrajectory, device="cuda")
        wp.launch(_physical_energy_batch, (len(self.sizes), self.count), inputs=[dev_arr])
        return values.sum(-1), gradients

    def terms(self, candidate, inertial, current, node_ids):
        values, gradients = self.raw(candidate, inertial, current)
        return EnergyTerms.apply(candidate, values, gradients, node_ids)


def join_graphs(graphs) -> MeshGraph:
    total_edges = sum(int(g.neighbors.shape[0]) for g in graphs)
    total_verts = sum(g.vertices for g in graphs)
    neighbors = empty_gpu((total_edges,), jt.int64)
    row_ptr = empty_gpu((total_verts + 1,), jt.int64)
    inv_degree = empty_gpu((total_verts, 1), jt.float32)
    lib = cub_lib()
    stream = current_stream_ptr()
    nbr_dst_ptr = cuda_ptr(neighbors)
    rp_dst_ptr = cuda_ptr(row_ptr)
    v_off = 0
    e_off = 0
    all_sym = True
    for graph in graphs:
        _, g_inv = graph._ensure_scatter()
        nv = graph.vertices
        ne = int(graph.neighbors.shape[0])
        all_sym = all_sym and bool(graph.symmetric)
        if ne > 0:
            lib.cu_copy_add_i64(cuda_ptr(graph.neighbors), nbr_dst_ptr + e_off * 8, ne, v_off, stream)
        if nv > 0:
            lib.cu_copy_add_i64(cuda_ptr(graph.row_ptr), rp_dst_ptr + v_off * 8, nv, e_off, stream)
            copy_d2d(inv_degree, g_inv, nbytes=nv * 4, dst_offset_bytes=v_off * 4, stream=stream)
        v_off += nv
        e_off += ne
    lib.cu_set_i64_scalar(rp_dst_ptr + total_verts * 8, total_edges, stream)
    return MeshGraph(
        neighbors=neighbors,
        row_ptr=row_ptr,
        dst_ids=None,
        inv_degree=inv_degree,
        num_vertices=total_verts,
        symmetric=all_sym,
    )


def _build_node_ids_gpu(sizes: list[int]) -> jt.Var:
    total = sum(sizes)
    node_ids = empty_gpu((total,), jt.int32)
    lib = cub_lib()
    stream = current_stream_ptr()
    ptr = cuda_ptr(node_ids)
    offset = 0
    for ep_idx, s in enumerate(sizes):
        if s > 0:
            lib.cu_fill_i32(ptr + offset * 4, s, ep_idx, stream)
        offset += s
    return node_ids


def _check_episodes_ok_gpu(proposal: jt.Var, node_ids: jt.Var, after: jt.Var,
                           log_scales: jt.Var, n_ep: int, buf: jt.Var) -> np.ndarray:
    stream = current_stream_ptr()
    tiny = float(np.finfo(np.float32).tiny)
    cub_lib().cu_check_episodes_ok(
        cuda_ptr(proposal), cuda_ptr(node_ids), int(proposal.shape[0]),
        cuda_ptr(after), cuda_ptr(log_scales), n_ep,
        tiny, cuda_ptr(buf), stream,
    )
    return to_numpy_gpu(buf, stream=stream)[:n_ep] != 0


def _all_grads_finite_gpu(grads: list[jt.Var], bad_flag: jt.Var) -> bool:
    stream = current_stream_ptr()
    zero_async(bad_flag, stream=stream)
    lib = cub_lib()
    flag_ptr = cuda_ptr(bad_flag)
    for g in grads:
        n = int(g.numel())
        if n > 0:
            lib.cu_check_nonfinite_f32(cuda_ptr(g), n, flag_ptr, stream)
    return int(to_numpy_gpu(bad_flag, stream=stream)[0]) == 0


def _pack_episode_inputs(group, sizes):
    states = [e.state for e in group]
    candidate = jt.concat([s.candidate for s in states], dim=0).detach()
    candidate.sync(False)
    all_cached = all(
        (cache := getattr(e, "_cache", None)) is not None and cache.trajectory_ct is not None
        for e in group
    )
    inertial = None if all_cached else jt.concat([s.inertial for s in states], dim=0).detach()
    current = None if all_cached else jt.concat([s.positions for s in states], dim=0).detach()
    if inertial is not None:
        inertial.sync(False)
        current.sync(False)

    offset = 0
    pin_indices = []
    pin_targets = []
    for episode, size in zip(group, sizes):
        if episode.solver.has_pins:
            pin_indices.append(episode.solver.pin_indices + offset)
            pin_targets.append(episode.control.pin_targets)
        offset += size
    pins = jt.concat(pin_indices, dim=0) if pin_indices else None
    targets = jt.concat(pin_targets, dim=0) if pin_targets else None
    if pins is not None:
        candidate[pins] = targets
        candidate.sync(False)
    return states, candidate, inertial, current, pins, targets


def _compute_gradients(group, sizes, energy, candidate, inertial, current, *, out=None):
    keys = [(energy.body_stiffness, energy.cloth_stiffness if e.cloth_contact else 0.0) for e in group]
    missing = []
    for row, (episode, key) in enumerate(zip(group, keys)):
        cache = getattr(episode, "_cache", None)
        if cache is None or cache.grad_key != key or cache.grad is None:
            missing.append(row)

    if not missing:
        cached = [e._cache.grad for e in group]
        grad = jt.concat(cached, dim=0)
        grad.sync(False)
    elif len(missing) == len(group):
        grad = energy.gradient(candidate, inertial, current, out=out)
    else:
        grad = energy.gradient(candidate, inertial, current, rows=missing, out=out)
        missing_set = set(missing)
        offset = 0
        for row, (episode, size) in enumerate(zip(group, sizes)):
            if row not in missing_set:
                copy_d2d(grad, episode._cache.grad, nbytes=size * 12, dst_offset_bytes=offset * 12)
            offset += size
    return grad, keys


def _split_by_sizes(tensor: jt.Var, sizes: list[int]) -> list[jt.Var]:
    stream = current_stream_ptr()
    n0 = int(tensor.shape[0])
    row_bytes = int(tensor.nbytes) // n0 if n0 > 0 else 0
    tail = tuple(int(d) for d in tensor.shape[1:])
    dtype = tensor.dtype
    out = []
    offset = 0
    for s in sizes:
        part = empty_gpu((s, *tail), dtype)
        if s > 0:
            copy_d2d(part, tensor, nbytes=s * row_bytes, src_offset_bytes=offset * row_bytes, stream=stream)
        out.append(part)
        offset += s
    return out


def _finalize_results(selected, group, sizes, keys, proposal, raw_gradients, updates,
                      log_scales, after, proposal_grad):
    jt.sync([raw_gradients, updates, log_scales])
    positions = _split_by_sizes(proposal, sizes)
    grad_slices = _split_by_sizes(raw_gradients, sizes)
    update_slices = _split_by_sizes(updates, sizes)
    next_grads = _split_by_sizes(proposal_grad, sizes)
    log_scale_slices = _split_by_sizes(log_scales, [1] * len(sizes))
    after_slices = _split_by_sizes(after, [1] * len(sizes))
    for row, (episode, key) in enumerate(zip(group, keys)):
        cache = getattr(episode, "_cache", None)
        if cache is not None:
            cache.pending_grad = (key, next_grads[row])
    return [
        (index, StepResult(
            positions[row],
            History(
                grad_slices[row].reshape(1, sizes[row], 3),
                update_slices[row].reshape(1, sizes[row], 3),
                log_scale_slices[row],
            ),
            after_slices[row][0],
        ))
        for row, index in enumerate(selected)
    ]


class TrainingBatch:
    def __init__(self, network):
        self.network = network
        self._bad_flag = zeros_gpu((1,), jt.int32)
        self._ep_ok_buf = zeros_gpu((64,), jt.int32)

    def iterate_and_backward(self, episodes, selected, *, body_stiffness, cloth_stiffness):
        if not selected:
            return [], None, True, []
        completed, losses = self.iterate(
            episodes, selected, body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness,
        )
        if not completed:
            return [], None, True, []
        params = list(self.network.parameters())
        loss = losses.sum()
        grads = jt.grad(loss, params)
        jt.sync(grads)
        finite = _all_grads_finite_gpu(grads, self._bad_flag)
        return completed, losses.detach(), finite, grads

    def iterate(self, episodes, selected, *, body_stiffness, cloth_stiffness):
        if not selected:
            return [], None

        group = [episodes[i] for i in selected]
        sizes = [len(e.state.positions) for e in group]
        states, candidate, inertial, current, pins, targets = _pack_episode_inputs(group, sizes)
        pinned = jt.concat([e.solver.model.pinned for e in group], dim=0)

        energy = BatchedEnergy(group, body_stiffness, cloth_stiffness)
        gradient, keys = _compute_gradients(group, sizes, energy, candidate, inertial, current)
        graph = join_graphs([e.solver.graph for e in group])
        lengths = from_numpy_gpu(np.asarray(sizes, dtype=np.int64), jt.int64)
        node_ids = _build_node_ids_gpu(sizes)
        history = History(
            jt.concat([s.history.last_gradient[0] for s in states], dim=0),
            jt.concat([s.history.last_update[0] for s in states], dim=0),
            jt.concat([s.history.log_scale for s in states], dim=0),
        )

        features, raw_gradient = packed_node_features(
            gradient=gradient, history=history, pinned=pinned,
            lengths=lengths, node_ids=node_ids,
        )
        updates, log_scales = forward_packed(self.network, features, graph, history.log_scale, lengths, node_ids)
        proposal = candidate + updates
        if pins is not None:
            proposal[pins] = targets
        jt.sync([proposal, log_scales])

        after, proposal_grad = energy.total_energy(proposal, node_ids, inertial, current)
        if len(sizes) > int(self._ep_ok_buf.shape[0]):
            self._ep_ok_buf = zeros_gpu((len(sizes),), jt.int32)
        episode_ok = _check_episodes_ok_gpu(proposal, node_ids, after, log_scales, len(sizes), self._ep_ok_buf)
        if not bool(np.all(episode_ok)):
            valid_selected = [index for index, ok in zip(selected, episode_ok.tolist()) if ok]
            return self.iterate(
                episodes, valid_selected,
                body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness,
            )

        completed = _finalize_results(
            selected, group, sizes, keys, proposal, raw_gradient, proposal - candidate,
            log_scales, after, proposal_grad,
        )
        return completed, after


def prepare_batch(episodes):
    with jt.no_grad():
        groups = {}
        for episode in episodes:
            groups.setdefault((episode.sequence.garment, episode.solver.has_pins), []).append(episode)
        for group in groups.values():
            solver = group[0].solver
            positions = jt.stack([e.state.positions for e in group], dim=0)
            velocity = jt.stack([e.state.velocity for e in group], dim=0)
            body_next = jt.stack([e.control.body_next for e in group], dim=0)
            body_current = jt.stack([e.control.body_current for e in group], dim=0)
            positions.sync(False)
            velocity.sync(False)
            body_next.sync(False)
            body_current.sync(False)
            contacts = query_body_batch(
                [e.solver.body_query for e in group], positions, body_next, body_current,
            )
            timesteps = from_numpy_gpu(
                np.asarray([e.solver.model.config.dt for e in group], dtype=np.float32)[:, None, None], jt.float32,
            )
            damping = from_numpy_gpu(
                np.asarray([
                    math.exp(-e.solver.model.config.damping_rate * e.solver.model.config.dt)
                    if e.solver.model.config.damping_rate else 1.0
                    for e in group
                ], dtype=np.float32)[:, None, None],
                jt.float32,
            )
            inertial = positions + timesteps * damping * velocity
            gravity_step_np = np.asarray([
                e.solver.model.config.gravity * (e.solver.model.config.dt ** 2) for e in group
            ], dtype=np.float32)[:, None]
            gravity_step = from_numpy_gpu(gravity_step_np, jt.float32)
            mode = solver.config.initialization
            if mode == "inertial" or not bool(np.any(gravity_step_np != 0)):
                target = inertial
            elif mode == "gravity":
                target = clone_gpu(inertial)
                target[..., 1] = target[..., 1] - gravity_step
            else:
                prev_vel = jt.stack([
                    e.state.velocity if e.state.previous_velocity is None else e.state.previous_velocity
                    for e in group
                ], dim=0)
                dy = jt.minimum(jt.maximum((prev_vel[..., 1] - velocity[..., 1]) * timesteps[..., 0], 0.0), gravity_step)
                target = clone_gpu(inertial)
                target[..., 1] = target[..., 1] - dy
            if solver.has_pins:
                pin_targets = jt.stack([e.control.pin_targets for e in group], dim=0)
                inertial[:, solver.pin_indices] = pin_targets
                if target is not inertial:
                    target[:, solver.pin_indices] = pin_targets
            inertial.sync(False)
            target.sync(False)

            references = [clone_gpu(target[row]) for row in range(len(group))]
            pairs = detect_batch([e.solver.detector for e in group], references, solver.config.query_radius)
            for row, episode in enumerate(group):
                state = episode.state
                state.body_contact = contacts[row]
                state.inertial = clone_gpu(inertial[row])
                state.candidate = clone_gpu(target[row])
                state.collision_snapshot = ContactSnapshot(references[row], pairs[row])
                state.iteration = 0
                if state.history is None:
                    state.history = solver.network.initial_history(state.positions.reshape(1, *state.positions.shape))
                cache_episode_trajectory(episode)
