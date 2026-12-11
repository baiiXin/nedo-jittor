"""100% Pure-Jittor packed training batch execution (CPU & GPU, zero Warp/CUDA)."""

from dataclasses import dataclass
import math

import jittor as jt
import numpy as np

from ..nn.network import MeshGraph, forward_packed, packed_node_features
from ..ops import as_var, safe_isfinite, to_numpy
from ..solver.solver import StepResult
from ..state import ContactSnapshot, History


@dataclass
class EpisodeCache:
    """Reusable per-step gradient cache across consecutive optimizer iterations."""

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


class _TotalEnergy(jt.Function):
    def execute(self, candidate: jt.Var, total: jt.Var, summed_gradient: jt.Var, node_ids: jt.Var):
        self.summed_gradient = summed_gradient
        self.node_ids = node_ids
        return total

    def grad(self, grad_output: jt.Var):
        return grad_output[self.node_ids].unsqueeze(-1) * self.summed_gradient, None, None, None


def join_graphs(graphs) -> MeshGraph:
    nbrs = []
    dsts = []
    inv_degs = []
    v_off = 0
    all_sym = True
    for g in graphs:
        g_dst, g_inv = g._ensure_scatter()
        nbrs.append(g.neighbors + v_off)
        dsts.append(g_dst + v_off)
        inv_degs.append(g_inv)
        v_off += g.vertices
        all_sym = all_sym and bool(g.symmetric)
    return MeshGraph(
        neighbors=jt.concat(nbrs, dim=0) if nbrs else jt.empty((0,), dtype=jt.int32),
        row_ptr=None,
        dst_ids=jt.concat(dsts, dim=0) if dsts else jt.empty((0,), dtype=jt.int32),
        inv_degree=jt.concat(inv_degs, dim=0) if inv_degs else jt.empty((0, 1), dtype=jt.float32),
        num_vertices=v_off,
        symmetric=all_sym,
    )


def _build_node_ids(sizes: list[int]) -> jt.Var:
    arr = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
    return as_var(arr, jt.int32)


def _split_by_sizes(tensor: jt.Var, sizes: list[int]) -> list[jt.Var]:
    out = []
    offset = 0
    for s in sizes:
        out.append(tensor[offset:offset + s].clone())
        offset += s
    return out


class TrainingBatch:
    def __init__(self, network):
        self.network = network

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
        finite = all(bool(safe_isfinite(g).all().item()) for g in grads if int(g.numel()) > 0)
        return completed, losses.detach(), finite, grads

    def iterate(self, episodes, selected, *, body_stiffness, cloth_stiffness):
        if not selected:
            return [], None

        group = [episodes[i] for i in selected]
        sizes = [len(e.state.positions) for e in group]
        states = [e.state for e in group]
        candidate = jt.concat([s.candidate for s in states], dim=0).detach()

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
            candidate = candidate.clone()
            candidate[pins] = targets
        pinned = jt.concat([e.solver.model.pinned for e in group], dim=0)

        # Compute per-episode input gradients (using cache when valid)
        keys = [(float(body_stiffness), float(cloth_stiffness) if e.cloth_contact else 0.0) for e in group]
        grad_parts = []
        with jt.no_grad():
            offset = 0
            for episode, size, key in zip(group, sizes, keys):
                cache = getattr(episode, "_cache", None)
                if cache is not None and cache.grad_key == key and cache.grad is not None:
                    grad_parts.append(cache.grad)
                else:
                    bk, ck = key
                    st = episode.state
                    g = episode.solver.energy.gradient(
                        candidate[offset:offset + size],
                        st.inertial,
                        st.positions,
                        st.body_contact,
                        cloth_pairs=st.collision_snapshot.contacts,
                        body_stiffness=bk,
                        cloth_stiffness=ck,
                    )
                    grad_parts.append(g)
                offset += size
        gradient = jt.concat(grad_parts, dim=0)

        graph = join_graphs([e.solver.graph for e in group])
        lengths = as_var(np.asarray(sizes, dtype=np.int64), jt.int64)
        node_ids = _build_node_ids(sizes)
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
            proposal = proposal.clone()
            proposal[pins] = targets

        # Compute post-step total energy + analytical gradient per episode
        after_list = []
        pgrad_list = []
        with jt.no_grad():
            prop_det = proposal.detach()
            offset = 0
            for episode, size, key in zip(group, sizes, keys):
                bk, ck = key
                st = episode.state
                val, pg = episode.solver.energy.evaluate_with_total_grad(
                    prop_det[offset:offset + size],
                    st.inertial,
                    st.positions,
                    st.body_contact,
                    cloth_pairs=st.collision_snapshot.contacts,
                    body_stiffness=bk,
                    cloth_stiffness=ck,
                )
                after_list.append(val.reshape(1))
                pgrad_list.append(pg)
                offset += size
        after_raw = jt.concat(after_list, dim=0)
        proposal_grad = jt.concat(pgrad_list, dim=0)
        after = _TotalEnergy.apply(proposal, after_raw, proposal_grad, node_ids)

        # Stability check per episode
        tiny = float(np.finfo(np.float32).tiny)
        after_np = to_numpy(after)
        ls_np = to_numpy(log_scales).reshape(len(sizes), -1)
        prop_np = to_numpy(proposal)
        episode_ok = []
        offset = 0
        for row, s in enumerate(sizes):
            p_slice = prop_np[offset:offset + s]
            ok = (
                bool(np.isfinite(after_np[row]))
                and bool(np.all(np.isfinite(ls_np[row])))
                and bool(np.all(np.exp(ls_np[row]) >= tiny))
                and bool(np.all(np.isfinite(p_slice)))
            )
            episode_ok.append(ok)
            offset += s

        if not all(episode_ok):
            valid_selected = [index for index, ok in zip(selected, episode_ok) if ok]
            return self.iterate(
                episodes, valid_selected,
                body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness,
            )

        positions = _split_by_sizes(proposal.detach(), sizes)
        grad_slices = _split_by_sizes(raw_gradient.detach(), sizes)
        update_slices = _split_by_sizes((proposal - candidate).detach(), sizes)
        next_grads = _split_by_sizes(proposal_grad.detach(), sizes)
        log_scale_slices = _split_by_sizes(log_scales.detach(), [1] * len(sizes))
        after_slices = _split_by_sizes(after.detach(), [1] * len(sizes))

        for row, (episode, key) in enumerate(zip(group, keys)):
            cache = getattr(episode, "_cache", None)
            if cache is not None:
                cache.pending_grad = (key, next_grads[row])

        completed = [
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
        return completed, after


def prepare_batch(episodes):
    with jt.no_grad():
        for episode in episodes:
            state = episode.state
            solver = episode.solver
            control = episode.control
            if solver.body_query is not None:
                state.body_contact = solver.body_query.query(state.positions, control.body_next, control.body_current)
            else:
                state.body_contact = None
            if state.previous_velocity is None:
                state.previous_velocity = state.velocity.clone()
            state.inertial, target = solver.predict(state, control)
            state.candidate = target.detach().clone()
            state.collision_snapshot = solver.detect(state.candidate)
            state.iteration = 0
            if state.history is None:
                state.history = solver.network.initial_history(state.positions.reshape(1, *state.positions.shape))
            episode._cache.clear_gradient()
