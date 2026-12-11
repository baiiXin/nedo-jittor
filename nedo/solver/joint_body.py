import jittor as jt
import numpy as np

from ..collision.joint import BodyDAT
from ..cuda_ops import (
    clone_gpu,
    copy_d2d,
    cub_lib,
    cuda_ptr,
    current_stream_ptr,
    empty_gpu,
    fill_i32,
    to_numpy_gpu,
)
from ..energy import cross_contact, scalar_terms
from ..nn.fused import FusedOptimizer
from ..state import History


class JointBody:
    """Coupled cloth-and-body stepper using joint DAT to keep fast-moving colliders intersection-free."""

    def __init__(self, solver, body: jt.Var, body_faces: jt.Var, config, targets=None):
        self.solver = solver
        self.config = config
        self.positions = clone_gpu(body)
        self.targets = targets
        self.joint = BodyDAT(solver.model, body, body_faces, solver.config, config)
        num_verts = len(solver.model.rest)
        self.body_contact = solver.body_query.allocate_planes(num_verts)
        num_components = len(solver.body_query.components)
        if num_components == 1:
            prev_face_shape = (num_verts,)
        else:
            prev_face_shape = (num_verts, num_components)
        self.prev_faces = empty_gpu(prev_face_shape, jt.int32)
        fill_i32(self.prev_faces, -1)
        self.body_max_dist = max(0.01, 4.0 * solver.model.config.body_contact_radius)
        self.metrics = {}
        self._grad_buf = empty_gpu((num_verts, 3), jt.float32)
        self._proposal_buf = empty_gpu((num_verts, 3), jt.float32)
        self._prev_combined = empty_gpu((num_verts + len(body), 3), jt.float32)
        self._frame_body_buf = empty_gpu(body.shape, jt.float32)
        self._update_buf = empty_gpu((1, num_verts, 3), jt.float32)
        # Ping-pong buffers for History so FusedOptimizer never aliases its inputs and outputs.
        self._raw_bufs = (empty_gpu((1, num_verts, 3), jt.float32), empty_gpu((1, num_verts, 3), jt.float32))
        self._delta_bufs = (empty_gpu((1, num_verts, 3), jt.float32), empty_gpu((1, num_verts, 3), jt.float32))
        self._log_scale_bufs = (empty_gpu((1, 1, 3), jt.float32), empty_gpu((1, 1, 3), jt.float32))
        self._hist_slot = 0

    def _contact(self, state, frame_body, *, refit=True):
        self.solver.body_query.query_into(
            state.candidate,
            self.positions,
            frame_body,
            self.body_contact,
            max_dist=self.body_max_dist,
            cull_radius=self.body_max_dist,
            prev_faces=self.prev_faces,
            refit=refit,
        )
        state.body_contact = self.body_contact
        if self.targets is not None and (refit or self.solver.energy.targets is None):
            self.solver.energy.targets = self.targets(self.positions)

    def _pressure(self, cloth, previous, *, gradient, current=None, out=None):
        config = self.config
        return cross_contact(
            self.joint,
            cloth,
            self.positions,
            config.pair_contact_stiffness,
            gradient=gradient,
            previous=previous,
            radius=config.pair_contact_radius,
            friction=self.solver.model.material.friction,
            current=current,
            out=out,
        )

    def step(self, state, control, *, compute_energy=True):
        with jt.no_grad():
            solver = self.solver
            lib = cub_lib()
            stream = current_stream_ptr()
            copy_d2d(self._frame_body_buf, self.positions, stream=stream)
            frame_body = self._frame_body_buf
            target = control.body_next
            detections = self.joint.detections
            if self.config.pair_contact_stiffness:
                copy_d2d(self._prev_combined, state.positions, nbytes=state.positions.nbytes, dst_offset_bytes=0, stream=stream)
                copy_d2d(self._prev_combined, frame_body, nbytes=frame_body.nbytes,
                         dst_offset_bytes=state.positions.nbytes, stream=stream)
                previous = self._prev_combined
            else:
                previous = None

            if state.previous_velocity is None:
                state.previous_velocity = clone_gpu(state.velocity)
            state.inertial, init_target = solver.predict(state, control)
            state.candidate, self.positions = self.joint.project(state.positions, frame_body, init_target, frame_body)
            state.collision_snapshot = self.joint.cloth_snapshot
            state.iteration = 0
            if state.history is None:
                state.history = solver.network.initial_history(state.positions.reshape(1, *state.positions.shape))

            network = solver.inference_network()
            is_fused = isinstance(network, FusedOptimizer)
            n_verts = len(state.positions)
            n_floats = n_verts * 3
            max_ls = solver.max_log_scale
            body_dirty = True
            for _ in range(solver.config.iterations):
                self._contact(state, frame_body, refit=body_dirty)
                candidate = state.candidate
                gradient = solver.energy.gradient(
                    candidate,
                    state.inertial,
                    state.positions,
                    state.body_contact,
                    cloth_pairs=state.collision_snapshot.contacts,
                    out=self._grad_buf,
                )
                combined = None
                if self.config.pair_contact_stiffness:
                    combined = self.joint.pack(candidate, self.positions)
                    self._pressure(candidate, previous, gradient=True, current=combined, out=gradient)
                self._hist_slot ^= 1
                slot = self._hist_slot
                if is_fused:
                    update, history = network(
                        gradient=gradient,
                        history=state.history,
                        pinned=solver.model.pinned,
                        graph=solver.graph,
                        out=(self._raw_bufs[slot], self._update_buf, self._log_scale_bufs[slot]),
                    )
                else:
                    update, history = network(
                        gradient=gradient.reshape(1, n_verts, 3),
                        history=state.history,
                        pinned=solver.model.pinned,
                        graph=solver.graph,
                    )
                stream = current_stream_ptr()
                lib.cu_add_constrain_vec3(
                    cuda_ptr(candidate), cuda_ptr(update), cuda_ptr(self._proposal_buf),
                    n_verts, 0, 0, 0, stream,
                )
                state.candidate, self.positions = self.joint.project(
                    candidate, self.positions, self._proposal_buf, target, current=combined,
                )
                body_dirty = self.joint.last_body_moved
                state.collision_snapshot = self.joint.cloth_snapshot
                delta = self._delta_bufs[slot]
                lib.cu_sub_div_f32(
                    cuda_ptr(state.candidate), cuda_ptr(candidate), 1.0,
                    cuda_ptr(delta), n_floats, stream,
                )
                ls_out = history.log_scale
                if max_ls is not None:
                    lib.cu_clamp_max_f32(
                        cuda_ptr(ls_out), cuda_ptr(ls_out), int(ls_out.numel()), float(max_ls), stream,
                    )
                state.history = History(history.last_gradient, delta, ls_out)
                state.iteration += 1

            self.metrics = {}
            terms = {}
            if compute_energy:
                self._contact(state, frame_body, refit=body_dirty)
                pos_np = to_numpy_gpu(self.positions)
                tgt_np = to_numpy_gpu(target)
                fb_np = to_numpy_gpu(frame_body)
                error = np.linalg.norm(pos_np - tgt_np, axis=-1)
                motion = np.linalg.norm(tgt_np - fb_np, axis=-1)
                self.metrics = {
                    "iterations": state.iteration,
                    "body_motion_max_mm": float(motion.max()) * 1000,
                    "body_target_rms_mm": float(np.sqrt(np.mean(error * error)) * 1000),
                    "body_target_p99_mm": float(np.quantile(error, 0.99) * 1000),
                    "body_target_max_mm": float(error.max() * 1000),
                    "joint_detections": self.joint.detections - detections,
                }
                _, terms = solver.energy.evaluate(
                    state.candidate, state.inertial, state.positions,
                    state.body_contact, cloth_pairs=state.collision_snapshot.contacts,
                )
                if self.config.pair_contact_stiffness:
                    terms["pair_contact"] = self._pressure(state.candidate, previous, gradient=False)
            state.candidate = clone_gpu(state.candidate)
            solver.finish(state)
            return scalar_terms(terms) if compute_energy else {}
