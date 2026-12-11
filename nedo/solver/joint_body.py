"""100% Pure-Jittor coupled cloth-and-body stepper using JointBody DAT (CPU & GPU)."""

import jittor as jt
import numpy as np

from ..collision.joint import BodyDAT
from ..energy import cross_contact, scalar_terms
from ..ops import to_numpy
from ..state import History


class JointBody:
    """Coupled cloth-and-body stepper using joint DAT to keep fast-moving colliders intersection-free."""

    def __init__(self, solver, body: jt.Var, body_faces: jt.Var, config, targets=None):
        self.solver = solver
        self.config = config
        self.positions = body.clone()
        self.targets = targets
        self.joint = BodyDAT(solver.model, body, body_faces, solver.config, config)
        num_verts = len(solver.model.rest)
        self.body_contact = solver.body_query.allocate_planes(num_verts)
        num_components = len(solver.body_query.components)
        prev_face_shape = (num_verts,) if num_components == 1 else (num_verts, num_components)
        self.prev_faces = jt.full(prev_face_shape, -1, dtype=jt.int32)
        self.body_max_dist = max(0.01, 4.0 * solver.model.config.body_contact_radius)
        self.metrics = {}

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
            frame_body = self.positions.clone()
            target = control.body_next
            detections = self.joint.detections
            previous = jt.concat((state.positions, frame_body), dim=0) if self.config.pair_contact_stiffness else None

            if state.previous_velocity is None:
                state.previous_velocity = state.velocity.clone()
            state.inertial, init_target = solver.predict(state, control)
            state.candidate, self.positions = self.joint.project(state.positions, frame_body, init_target, frame_body)
            state.collision_snapshot = self.joint.cloth_snapshot
            state.iteration = 0
            if state.history is None:
                state.history = solver.network.initial_history(state.positions.reshape(1, *state.positions.shape))

            n_verts = len(state.positions)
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
                )
                combined = None
                if self.config.pair_contact_stiffness:
                    combined = self.joint.pack(candidate, self.positions)
                    gradient = self._pressure(candidate, previous, gradient=True, current=combined, out=gradient)

                update, history = solver.network(
                    gradient=gradient.reshape(1, n_verts, 3),
                    history=state.history,
                    pinned=solver.model.pinned,
                    graph=solver.graph,
                )
                proposal = candidate + update[0]
                state.candidate, self.positions = self.joint.project(
                    candidate, self.positions, proposal, target, current=combined,
                )
                body_dirty = self.joint.last_body_moved
                state.collision_snapshot = self.joint.cloth_snapshot
                delta = (state.candidate - candidate).unsqueeze(0)
                ls_out = solver.clamp_log_scale(history.log_scale)
                state.history = History(history.last_gradient, delta, ls_out)
                state.iteration += 1

            self.metrics = {}
            terms = {}
            if compute_energy:
                self._contact(state, frame_body, refit=body_dirty)
                pos_np = to_numpy(self.positions)
                tgt_np = to_numpy(target)
                fb_np = to_numpy(frame_body)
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
            state.candidate = state.candidate.clone()
            solver.finish(state)
            return scalar_terms(terms) if compute_energy else {}
