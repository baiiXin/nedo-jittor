"""CUDA Graph capture for resident multi-step solver inference.

IterationGraph owns private GPU copies of State, Control, body contact planes, and fixed-capacity
contact pair buffers, and captures the full per-step lifecycle (body refit -> conditional prepare ->
while-loop of learned optimizer iterations with in-graph DAT refresh -> conditional finish).

When `reuse_contacts=True`, consecutive calls to `Solver.step` / `Solver.step_many` stay GPU-resident
without host synchronization until an energy query or contact buffer capacity overflow occurs.
"""
from dataclasses import replace
from weakref import proxy

import jittor as jt
import numpy as np
import triton
import warp as wp

from ..collision import GridQuery
from ..cuda_ops import (
    PinnedBuffer,
    clone_gpu,
    copy_d2d,
    cub_lib,
    cuda_ptr,
    current_stream_ptr,
    default_warp_stream,
    empty_gpu,
    fill_i32,
    init_cuda,
    zero_async,
    zeros_gpu,
)
from ..energy import StitchEnergy
from ..nn.fused import FusedOptimizer
from ..state import BodyContact, ContactPairs, ContactPlanes, ContactSnapshot, State
from ..warp_utils import from_jt, warp_device

# Status buffer layout shared between Python and captured Warp kernels.
ITER_INDEX = wp.constant(0)
_REFRESH = wp.constant(1)
_LIMIT = wp.constant(2)
_UPDATED = wp.constant(3)
_VT_COUNT = wp.constant(4)
_EE_COUNT = wp.constant(5)
_OVERFLOW = wp.constant(6)
_STATUS_SIZE = 7


@wp.kernel(enable_backward=False)
def _reset_step_status(status: wp.array[int], prepare_pending: wp.array[int], finish_flag: wp.array[int],
                       condition: wp.array[int], limit: int, do_finish: int, first_step: int):
    if first_step != 0:
        status[_OVERFLOW] = 0
    elif status[_REFRESH] != 0:
        status[_OVERFLOW] = 1
    if status[_OVERFLOW] == 0:
        status[ITER_INDEX] = 0
        status[_REFRESH] = 0
        status[_LIMIT] = limit
        status[_UPDATED] = 0
        prepare_pending[0] = 1
        finish_flag[0] = do_finish
    else:
        prepare_pending[0] = 0
        status[ITER_INDEX] = limit
        condition[0] = 0
        finish_flag[0] = 0


@wp.kernel(enable_backward=False)
def _maybe_finish(candidate: wp.array[wp.vec3], positions: wp.array[wp.vec3],
                  velocity: wp.array[wp.vec3], previous_velocity: wp.array[wp.vec3],
                  status: wp.array[int], finish_flag: wp.array[int], dt: float, total_iters: int):
    if finish_flag[0] == 0 or status[ITER_INDEX] != total_iters or status[_REFRESH] != 0:
        return
    i = wp.tid()
    previous_velocity[i] = velocity[i]
    velocity[i] = (candidate[i] - positions[i]) / dt
    positions[i] = candidate[i]


@wp.kernel
def _accept(previous: wp.array[wp.vec3], proposed: wp.array[wp.vec3], gradient: wp.array[wp.vec3],
            scale: wp.array[wp.vec3], positions: wp.array[wp.vec3], last_gradient: wp.array[wp.vec3],
            last_update: wp.array[wp.vec3], log_scale: wp.array[wp.vec3],
            status: wp.array[int], condition: wp.array[int], refresh: wp.array[int],
            max_log_scale: float):
    i = wp.tid()
    last_update[i] = proposed[i] - previous[i]
    last_gradient[i] = gradient[i]
    positions[i] = proposed[i]
    if i < log_scale.shape[0]:
        s = scale[i]
        log_scale[i] = wp.vec3(
            wp.min(s[0], max_log_scale),
            wp.min(s[1], max_log_scale),
            wp.min(s[2], max_log_scale),
        )
    if i == 0:
        status[ITER_INDEX] += 1
        status[_REFRESH] = refresh[0]
        condition[0] = wp.int32(status[ITER_INDEX] < status[_LIMIT] and status[_REFRESH] == 0)


@wp.kernel
def _check_capacity(summary: wp.array[wp.int64], vertex_capacity: int, edge_capacity: int,
                    vertex_rows: int, edge_rows: int, vertex_unbounded: bool, edge_unbounded: bool,
                    safe: wp.array[int], status: wp.array[int], condition: wp.array[int]):
    vt_total = summary[0]
    vt_max_row = summary[1]
    ee_total = summary[2]
    ee_max_row = summary[3]
    fits = vt_total <= wp.int64(vertex_capacity) and ee_total <= wp.int64(edge_capacity)
    fits = fits and (not vertex_unbounded or vt_max_row <= wp.int64(vertex_rows))
    fits = fits and (not edge_unbounded or ee_max_row <= wp.int64(edge_rows))
    safe[0] = wp.int32(fits)
    status[_REFRESH] = wp.int32(not fits)
    if not fits:
        condition[0] = 0
        return
    status[_UPDATED] = 1
    status[_VT_COUNT] = wp.int32(vt_total)
    status[_EE_COUNT] = wp.int32(ee_total)


@wp.kernel(enable_backward=False)
def _remap_surface_ids(ids: wp.array[wp.int32], surface_ids: wp.array[wp.int32], status: wp.array[int]):
    i = wp.tid()
    if i < status[_VT_COUNT]:
        ids[i] = surface_ids[ids[i]]


@wp.kernel(enable_backward=False)
def _predictor_init(refresh: wp.array[int], remaining: wp.array[int],
                    status: wp.array[int], cond: wp.array[int]):
    remaining[0] = 7
    cond[0] = wp.int32(refresh[0] != 0 and status[_REFRESH] == 0)


@wp.kernel(enable_backward=False)
def _predictor_advance(refresh: wp.array[int], remaining: wp.array[int],
                       status: wp.array[int], cond: wp.array[int]):
    remaining[0] -= 1
    cond[0] = wp.int32(refresh[0] != 0 and remaining[0] > 0 and status[_REFRESH] == 0)


class IterationGraph:
    """Captured CUDA Graph executing solver iterations (and optional resident steps) on GPU."""

    def __init__(self, solver, state, control, *, body_stiffness, cloth_stiffness):
        init_cuda()
        # Release graph pools with the owning solver, not during a later capture's GC.
        self.solver = proxy(solver)
        self.body_stiffness = body_stiffness
        self.cloth_stiffness = cloth_stiffness
        self.key = (body_stiffness, cloth_stiffness)
        self.network = solver.inference_network()
        self.resident = None
        self.last_status = [0] * _STATUS_SIZE
        self._status_pin = PinnedBuffer((_STATUS_SIZE,), np.int32)
        self._last_ctrl_ids = (None, None, None, None)

        self._init_state(solver, state, control)
        self._init_contact_buffers(solver, state)
        self._capture_graph(state, control)

    def _init_state(self, solver, state, control):
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        self.state = State(
            clone_gpu(state.positions),
            clone_gpu(state.velocity),
            previous_velocity=clone_gpu(prev_vel),
            history=state.history.clone(),
            candidate=clone_gpu(state.candidate),
            inertial=clone_gpu(state.inertial),
        )
        self.control = replace(
            control,
            body_current=clone_gpu(control.body_current),
            body_next=clone_gpu(control.body_next),
            pin_targets=None if control.pin_targets is None else clone_gpu(control.pin_targets),
        )
        self.body: ContactPlanes | None = None
        if state.body_contact is not None:
            contact = state.body_contact
            self.body = contact.planes().clone() if isinstance(contact, BodyContact) else contact.clone()

        if isinstance(solver.energy, StitchEnergy):
            base_stitch = solver.energy
            self.energy = StitchEnergy(
                base_stitch.base,
                base_stitch.indices,
                base_stitch.ratios,
                base_stitch.stiffness,
                base_stitch.attachment_ids,
                base_stitch.attachment_stiffness,
            )
            targets = control.attachment_targets
            if targets is None:
                targets = base_stitch.targets
            self.energy.targets = None if targets is None else clone_gpu(targets)
        else:
            self.energy = solver.energy

        # Preallocated scratch buffers so graph capture performs zero dynamic allocations.
        n_verts = len(state.positions)
        self._grad_buf = empty_gpu((n_verts, 3), jt.float32)
        self._raw_buf = empty_gpu((1, n_verts, 3), jt.float32)
        self._update_buf = empty_gpu((1, n_verts, 3), jt.float32)
        self._log_scale_buf = empty_gpu(state.history.log_scale.shape, jt.float32)
        self._proposal_buf = empty_gpu((n_verts, 3), jt.float32)
        self._dat_pos_buf = empty_gpu((n_verts, 3), jt.float32)
        self._dat_refresh_buf = zeros_gpu((1,), jt.int32)
        self._dat_refresh_wp = from_jt(self._dat_refresh_buf)
        self._pred_dat_pos_buf = empty_gpu((n_verts, 3), jt.float32)
        self._pred_dat_refresh_buf = zeros_gpu((1,), jt.int32)
        self._pred_dat_refresh_wp = from_jt(self._pred_dat_refresh_buf)

    def _init_contact_buffers(self, solver, state):
        raw = state.collision_snapshot.contacts
        vt_reserve, ee_reserve = solver.config.graph_pair_reserve or (0, 0)
        vt_cap = max(2 * triton.next_power_of_2(max(len(raw.vertex_ids), 1)), vt_reserve)
        ee_cap = max(2 * triton.next_power_of_2(max(len(raw.edge_a), 1)), ee_reserve)
        self.pairs = ContactPairs(
            empty_gpu((vt_cap,), jt.int32),
            empty_gpu((vt_cap,), jt.int32),
            empty_gpu((ee_cap,), jt.int32),
            empty_gpu((ee_cap,), jt.int32),
        )
        self.snapshot = ContactSnapshot(clone_gpu(state.collision_snapshot.reference), self.pairs)
        self.snapshot_source = None

        self.status = zeros_gpu((_STATUS_SIZE,), jt.int32)
        # Zero-copy Warp view aliasing status[4:6] directly on GPU.
        self.pair_counts_wp = from_jt(self.status, dtype=wp.int32, shape=(2,), byte_offset=int(_VT_COUNT) * 4)
        self.condition = empty_gpu((1,), jt.int32)
        fill_i32(self.condition, 1)
        self.no_refresh = zeros_gpu((1,), jt.int32)
        self.safe = empty_gpu((1,), jt.int32)
        fill_i32(self.safe, 1)
        self.prepare_pending = zeros_gpu((1,), jt.int32)
        self.finish_flag = zeros_gpu((1,), jt.int32)

        self.status_wp = from_jt(self.status)
        self.condition_wp = from_jt(self.condition)
        self.no_refresh_wp = from_jt(self.no_refresh)
        self.safe_wp = from_jt(self.safe)
        self.prepare_pending_wp = from_jt(self.prepare_pending)
        self.finish_flag_wp = from_jt(self.finish_flag)

        if solver.config.initialization != "inertial" and solver.model.config.gravity != 0.0 and solver.dat is not None:
            self.pred_remaining = zeros_gpu((1,), jt.int32)
            self.pred_cond = zeros_gpu((1,), jt.int32)
            self.pred_target = empty_gpu(state.positions.shape, jt.float32)
            self.pred_remaining_wp = from_jt(self.pred_remaining)
            self.pred_cond_wp = from_jt(self.pred_cond)
        else:
            self.pred_target = None

        self.surface_ids = getattr(solver.detector, "surface_ids", None)
        self.surface_ids_wp = None if self.surface_ids is None else from_jt(self.surface_ids)

        num_components = len(solver.body_query.components) if solver.body_query is not None else 1
        if num_components == 1:
            prev_face_shape = (len(state.positions),)
        else:
            prev_face_shape = (len(state.positions), num_components)
        self.body_prev_faces = empty_gpu(prev_face_shape, jt.int32)
        fill_i32(self.body_prev_faces, -1)

        source_query = solver.detector.captured_query if solver.dat is not None else None
        self.query_source = source_query
        if source_query is not None:
            self.query = GridQuery(
                solver.detector,
                source_query.positions,
                source_query.radius,
                source_query.epsilon,
                source_query.capacities,
                capture=False,
            )
            self._query_summary_wp = from_jt(self.query.summary)
        else:
            self.query = None
            self._query_summary_wp = None
        self.no_cloth_contact = solver.dat is None and solver.model.config.cloth_contact_stiffness == 0.0
        self.prepare_in_graph = (self.query is not None and solver.config.reuse_contacts) or self.no_cloth_contact

    def _capture_graph(self, state, control):
        dev = warp_device()
        self.load(state, control)
        stream = wp.Stream(dev)
        self._capture_stream = stream
        stream.wait_stream(default_warp_stream())
        with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
            self._warmup(state, control)
        wp.synchronize_stream(stream)
        with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
            with wp.ScopedCapture(stream=stream, force_module_load=False) as cap:
                self._capture_body(stream)
        self.graph = cap.graph
        self.snapshot_source = None

    def _launch_finish(self):
        state = self.state
        wp.launch(
            _maybe_finish,
            len(state.positions),
            inputs=[
                from_jt(state.candidate, dtype=wp.vec3),
                from_jt(state.positions, dtype=wp.vec3),
                from_jt(state.velocity, dtype=wp.vec3),
                from_jt(state.previous_velocity, dtype=wp.vec3),
                self.status_wp,
                self.finish_flag_wp,
                float(self.solver.model.config.dt),
                int(self.solver.config.iterations),
            ],
        )

    def _warmup(self, state, control):
        if self.prepare_in_graph:
            self.refit_body()
            self.prepare()
            if self.pred_target is not None:
                self._predictor_step()
        self.snapshot_source = None
        self.load(state, control)
        self.iteration()
        if self.query is not None:
            self.refresh()
        zero_async(self.finish_flag)
        self._launch_finish()
        self.snapshot_source = None
        self.load(state, control)

    def _capture_body(self, warp_stream):
        if self.prepare_in_graph:
            # Warp's BVH refit needs scratch storage outside CUDA conditional nodes;
            # the contact query itself runs inside `prepare` only when `prepare_pending == 1`.
            self.refit_body()
            wp.capture_if(self.prepare_pending_wp, self.prepare, stream=warp_stream)
        wp.capture_while(self.condition_wp, self.iteration, stream=warp_stream)
        self._launch_finish()

    def mark_resident(self, state):
        self.resident = (state, state.frame)

    def is_resident(self, state, key):
        return (
            self.prepare_in_graph
            and self.key == key
            and self.resident is not None
            and self.resident[0] is state
            and self.resident[1] == state.frame
            and self.query_source is self.solver.detector.captured_query
        )

    def fits(self, snapshot):
        if self.query is not None and self.query_source is not self.solver.detector.captured_query:
            return False
        return all(
            int(src.numel()) <= int(dst.numel())
            for src, dst in zip(snapshot.contacts.tensors(), self.pairs.tensors())
        )

    def load_snapshot(self, snapshot):
        if snapshot is self.snapshot_source:
            return
        contacts = snapshot.contacts
        copy_d2d(self.snapshot.reference, snapshot.reference)
        for dst, src in zip(self.pairs.tensors(), contacts.tensors()):
            if src.nbytes > 0:
                copy_d2d(dst, src, nbytes=src.nbytes)
        fill_i32(self.status, len(contacts.vertex_ids), index=int(_VT_COUNT))
        fill_i32(self.status, len(contacts.edge_a), index=int(_EE_COUNT))
        self.snapshot_source = snapshot

    def load_controls(self, control):
        last_bc, last_bn, last_pin, last_att = self._last_ctrl_ids
        bc_id = control.body_current
        bn_id = control.body_next
        pin_id = control.pin_targets
        if bc_id is not last_bc:
            copy_d2d(self.control.body_current, bc_id)
        if bn_id is not last_bn:
            copy_d2d(self.control.body_next, bn_id)
        if pin_id is not None and pin_id is not last_pin:
            copy_d2d(self.control.pin_targets, pin_id)
        att_id = None
        if isinstance(self.energy, StitchEnergy) and self.energy.targets is not None:
            att_id = control.attachment_targets
            if att_id is None:
                att_id = self.solver.energy.targets
            if att_id is not last_att:
                copy_d2d(self.energy.targets, att_id)
        self._last_ctrl_ids = (bc_id, bn_id, pin_id, att_id)

    def load(self, state, control):
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        for dst, src in (
            (self.state.positions, state.positions),
            (self.state.velocity, state.velocity),
            (self.state.previous_velocity, prev_vel),
            (self.state.history.last_gradient, state.history.last_gradient),
            (self.state.history.last_update, state.history.last_update),
            (self.state.history.log_scale, state.history.log_scale),
            (self.state.candidate, state.candidate),
            (self.state.inertial, state.inertial),
        ):
            copy_d2d(dst, src)
        if self.body is not None:
            contact = state.body_contact
            copy_d2d(self.body.collision_points, contact.collision_points)
            copy_d2d(self.body.collision_displacement, contact.collision_displacement)
            copy_d2d(self.body.collision_normals, contact.collision_normals)
        self._last_ctrl_ids = (None, None, None, None)
        self.load_controls(control)
        fill_i32(self.status, int(state.iteration), index=int(ITER_INDEX))
        fill_i32(self.status, 0, index=int(_UPDATED))
        zero_async(self.prepare_pending)
        zero_async(self.finish_flag)
        self.load_snapshot(state.collision_snapshot)

    def refit_body(self):
        body_query = self.solver.body_query
        if body_query is not None:
            body_query.refit(self.control.body_next, merged=len(body_query.components) == 1)

    def prepare(self):
        state = self.state
        solver = self.solver
        control = self.control
        stream = current_stream_ptr()
        if solver.prescribe_pins and solver.has_pins:
            cub_lib().cu_scatter_vec3_i64(
                cuda_ptr(state.positions), cuda_ptr(solver.pin_indices),
                cuda_ptr(control.pin_targets), len(solver.pin_indices), stream,
            )
        if solver.body_query is not None:
            cull_radius = max(0.05, solver.model.config.body_contact_radius + solver.config.query_radius)
            solver.body_query.query_into(
                state.positions,
                control.body_next,
                control.body_current,
                self.body,
                max_dist=1.0e8,
                cull_radius=cull_radius,
                prev_faces=self.body_prev_faces,
                refit=False,
            )
        if solver.dat is None:
            solver.predict(state, control, inertial_out=state.inertial, target_out=state.candidate)
            fill_i32(self.status, 0, index=int(_REFRESH), stream=stream)
            fill_i32(self.condition, 1, stream=stream)
            zero_async(self.prepare_pending, stream=stream)
            return
        fill_i32(self.status, 0, index=int(_REFRESH), stream=stream)
        target = state.inertial if self.pred_target is None else self.pred_target
        solver.predict(state, control, inertial_out=state.inertial, target_out=target)
        solver.dat.project(
            self.snapshot, target, state.positions,
            pair_counts=self.pair_counts_wp,
            positions_out=self._pred_dat_pos_buf,
            refresh_out=self._pred_dat_refresh_buf,
        )
        copy_d2d(state.candidate, self._pred_dat_pos_buf, stream=stream)
        wp.capture_if(self._pred_dat_refresh_wp, self.refresh)
        if self.pred_target is not None:
            wp.launch(
                _predictor_init,
                1,
                inputs=[
                    self._pred_dat_refresh_wp,
                    self.pred_remaining_wp,
                    self.status_wp,
                    self.pred_cond_wp,
                ],
            )
            wp.capture_while(self.pred_cond_wp, self._predictor_step)
        cub_lib().cu_invert_i32(cuda_ptr(self.status) + int(_REFRESH) * 4, cuda_ptr(self.condition), stream)
        zero_async(self.prepare_pending, stream=stream)

    def _predictor_step(self):
        stream = current_stream_ptr()
        self.solver.dat.project(
            self.snapshot, self.pred_target, self.state.candidate,
            pair_counts=self.pair_counts_wp,
            positions_out=self._pred_dat_pos_buf,
            refresh_out=self._pred_dat_refresh_buf,
        )
        copy_d2d(self.state.candidate, self._pred_dat_pos_buf, stream=stream)
        wp.capture_if(self._pred_dat_refresh_wp, self.refresh)
        wp.launch(
            _predictor_advance,
            1,
            inputs=[
                self._pred_dat_refresh_wp,
                self.pred_remaining_wp,
                self.status_wp,
                self.pred_cond_wp,
            ],
        )

    def iteration(self):
        state = self.state
        control = self.control
        solver = self.solver
        current = state.candidate
        n_verts = len(current)
        stream = current_stream_ptr()

        gradient = self.energy.gradient(
            current,
            state.inertial,
            state.positions,
            self.body,
            cloth_pairs=self.pairs,
            pair_counts=self.pair_counts_wp,
            body_stiffness=self.body_stiffness,
            cloth_stiffness=self.cloth_stiffness,
            out=self._grad_buf,
        )
        if isinstance(self.network, FusedOptimizer):
            update, history = self.network(
                gradient=gradient,
                history=state.history,
                pinned=solver.model.pinned,
                graph=solver.graph,
                out=(self._raw_buf, self._update_buf, self._log_scale_buf),
            )
        else:
            update, history = self.network(
                gradient=gradient.reshape(1, n_verts, 3),
                history=state.history,
                pinned=solver.model.pinned,
                graph=solver.graph,
            )

        if solver.dat is not None and not solver.has_pins:
            solver.dat.project(
                self.snapshot, None, current,
                pair_counts=self.pair_counts_wp,
                positions_out=self._dat_pos_buf,
                refresh_out=self._dat_refresh_buf,
                delta=update,
            )
            proposal = self._dat_pos_buf
            refresh_wp = self._dat_refresh_wp
        else:
            pin_idx_ptr = cuda_ptr(solver.pin_indices) if solver.has_pins else 0
            pin_vals_ptr = cuda_ptr(control.pin_targets) if solver.has_pins else 0
            n_pins = len(solver.pin_indices) if solver.has_pins else 0
            cub_lib().cu_add_constrain_vec3(
                cuda_ptr(current), cuda_ptr(update), cuda_ptr(self._proposal_buf),
                n_verts, pin_idx_ptr, pin_vals_ptr, n_pins, stream,
            )
            proposal = self._proposal_buf
            refresh_wp = self.no_refresh_wp
            if solver.dat is not None:
                solver.dat.project(
                    self.snapshot, proposal, current,
                    pair_counts=self.pair_counts_wp,
                    positions_out=self._dat_pos_buf,
                    refresh_out=self._dat_refresh_buf,
                )
                proposal = self._dat_pos_buf
                refresh_wp = self._dat_refresh_wp

        n_scale = int(state.history.log_scale.numel()) // 3
        arrays = [
            from_jt(current, dtype=wp.vec3, shape=(n_verts,)),
            from_jt(proposal, dtype=wp.vec3, shape=(n_verts,)),
            from_jt(history.last_gradient, dtype=wp.vec3, shape=(n_verts,)),
            from_jt(history.log_scale, dtype=wp.vec3, shape=(n_scale,)),
            from_jt(state.candidate, dtype=wp.vec3, shape=(n_verts,)),
            from_jt(state.history.last_gradient, dtype=wp.vec3, shape=(n_verts,)),
            from_jt(state.history.last_update, dtype=wp.vec3, shape=(n_verts,)),
            from_jt(state.history.log_scale, dtype=wp.vec3, shape=(n_scale,)),
        ]
        host_refresh_wp = self.no_refresh_wp if self.query is not None else refresh_wp
        max_log_scale = 1.0e30 if solver.max_log_scale is None else solver.max_log_scale
        wp.launch(
            _accept,
            n_verts,
            inputs=[*arrays, self.status_wp, self.condition_wp, host_refresh_wp, float(max_log_scale)],
        )
        if self.query is not None:
            wp.capture_if(refresh_wp, self.refresh)

    def refresh(self):
        stream = current_stream_ptr()
        if self.surface_ids is not None:
            cub_lib().cu_gather_vec3_i32(
                cuda_ptr(self.state.candidate), cuda_ptr(self.surface_ids),
                cuda_ptr(self.query.positions), len(self.surface_ids), stream,
            )
        else:
            copy_d2d(self.query.positions, self.state.candidate, stream=stream)
        self.query.calculate()
        wp.launch(
            _check_capacity,
            1,
            inputs=[
                self._query_summary_wp,
                len(self.pairs.vertex_ids),
                len(self.pairs.edge_a),
                self.query.vt.capacity,
                self.query.ee.capacity,
                self.query.vt.limit is None,
                self.query.ee.limit is None,
                self.safe_wp,
                self.status_wp,
                self.condition_wp,
            ],
        )
        wp.capture_if(self.safe_wp, self.pack_snapshot)

    def _pack_slot(self, slot, sources, targets):
        n_rows = int(slot.counts.numel())
        if n_rows == 0:
            return
        cub_lib().cu_pack_contacts(
            cuda_ptr(slot.kept), cuda_ptr(slot.targets), cuda_ptr(slot.offsets),
            cuda_ptr(sources), cuda_ptr(targets),
            n_rows, slot.capacity, 0 if slot.is_vt else 1, current_stream_ptr(),
        )

    def pack_snapshot(self):
        copy_d2d(self.snapshot.reference, self.state.candidate)
        self._pack_slot(self.query.vt, self.pairs.vertex_ids, self.pairs.face_ids)
        if self.surface_ids_wp is not None:
            wp.launch(
                _remap_surface_ids,
                len(self.pairs.vertex_ids),
                inputs=[from_jt(self.pairs.vertex_ids), self.surface_ids_wp, self.status_wp],
            )
        self._pack_slot(self.query.ee, self.pairs.edge_a, self.pairs.edge_b)

    def _sync_detector_buffers(self):
        if self.query is not None and self.last_status[int(_UPDATED)]:
            self.solver.detector.buffers["vt"] = (self.query.vt.targets, self.query.vt.counts)
            self.solver.detector.buffers["ee"] = (self.query.ee.targets, self.query.ee.counts)

    def run(self):
        fill_i32(self.status, int(self.solver.config.iterations), index=int(_LIMIT))
        fill_i32(self.condition, 1)
        wp.capture_launch(self.graph, stream=default_warp_stream())
        self.last_status = self._status_pin.copy_full_sync(self.status).tolist()
        self._sync_detector_buffers()
        return self.last_status[int(ITER_INDEX)], self.last_status[int(_REFRESH)]

    def run_resident_batch(self, controls, *, do_finish_last):
        stream = default_warp_stream()
        stream_ptr = stream.cuda_stream
        lib = cub_lib()
        status_ptr = cuda_ptr(self.status)
        prep_ptr = cuda_ptr(self.prepare_pending)
        fin_ptr = cuda_ptr(self.finish_flag)
        cond_ptr = cuda_ptr(self.condition)
        n_iters = int(self.solver.config.iterations)
        last_idx = len(controls) - 1
        for idx, control in enumerate(controls):
            self.load_controls(control)
            do_finish = int(do_finish_last) if idx == last_idx else 1
            lib.cu_reset_step_status(
                status_ptr, prep_ptr, fin_ptr, cond_ptr, n_iters, do_finish, int(idx == 0), stream_ptr,
            )
            wp.capture_launch(self.graph, stream=stream)
        self.last_status = self._status_pin.copy_full_sync(self.status, stream=stream_ptr).tolist()
        self._sync_detector_buffers()
        return bool(self.last_status[int(_OVERFLOW)] or self.last_status[int(_REFRESH)])

    def _slice_i32(self, arr: jt.Var, count: int) -> jt.Var:
        out = empty_gpu((count,), jt.int32)
        if count > 0:
            copy_d2d(out, arr, nbytes=count * 4)
        return out

    def active_pairs(self) -> ContactPairs:
        vt_count = int(self.last_status[int(_VT_COUNT)])
        ee_count = int(self.last_status[int(_EE_COUNT)])
        return ContactPairs(
            self._slice_i32(self.pairs.vertex_ids, vt_count),
            self._slice_i32(self.pairs.face_ids, vt_count),
            self._slice_i32(self.pairs.edge_a, ee_count),
            self._slice_i32(self.pairs.edge_b, ee_count),
        )

    def store_snapshot(self, state):
        if self.query is not None and self.last_status[int(_UPDATED)] and not self.last_status[int(_REFRESH)]:
            pairs = self.active_pairs()
            state.collision_snapshot = ContactSnapshot(clone_gpu(self.snapshot.reference), pairs)
            self.snapshot_source = state.collision_snapshot

    def store(self, state, *, materialize_snapshot=True):
        state.candidate = clone_gpu(self.state.candidate)
        state.inertial = clone_gpu(self.state.inertial)
        state.body_contact = self.body
        state.history = self.state.history.clone()
        if materialize_snapshot:
            self.store_snapshot(state)
