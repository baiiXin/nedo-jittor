from dataclasses import dataclass
import math

import jittor as jt
import numpy as np

from ..collision import BodyContactQuery, DAT, Detector, SurfaceDetector
from ..config import SolverConfig
from ..energy import Energy, StitchEnergy, TetEnergy, scalar_terms
from ..nn.network import MeshGraph
from ..backend import is_acl, use_optimized
from ..ops import as_var, to_numpy
from ..state import ContactPairs, ContactSnapshot, Control, History, State


@dataclass(frozen=True)
class StepResult:
    positions: jt.Var
    history: History
    energy: jt.Var | None
    terms: dict[str, jt.Var] | None = None


class Solver:
    """Time-stepper optimizing the incremental potential with a learned graph optimizer."""

    def __init__(self, model, network, body_faces, *, config=None, prescribe_pins=False,
                 body_query=None, detector=None, graph=None, pin_indices=None):
        self.model = model
        self.network = network
        if pin_indices is None:
            pin_np = np.flatnonzero(to_numpy(model.pinned)).astype(np.int64)
            self.pin_indices = as_var(pin_np, jt.int64)
        else:
            self.pin_indices = pin_indices
        self.has_pins = int(self.pin_indices.numel()) > 0
        self.prescribe_pins = prescribe_pins
        self.config = config or SolverConfig()
        volumetric = model.tets is not None
        base_energy = Energy(model, self.config)
        self.energy = TetEnergy(base_energy) if volumetric else base_energy
        if detector is not None:
            detector.model = model
            detector.config = self.config
            self.detector = detector
        else:
            self.detector = SurfaceDetector(model, self.config) if volumetric else Detector(model, self.config)
        if body_query is not None:
            self.body_query = body_query
        else:
            self.body_query = BodyContactQuery(body_faces) if len(body_faces) else None
        self._empty_pairs = ContactPairs(*(jt.empty((0,), dtype=jt.int32) for _ in range(4)))

        if graph is not None:
            self.graph = graph
        else:
            n_verts = len(model.rest)
            ge_np = to_numpy(model.edges if model.graph_edges is None else model.graph_edges).astype(np.int64)
            loops_np = np.arange(n_verts, dtype=np.int64)
            loops = np.stack((loops_np, loops_np), axis=0)
            edges_np = np.concatenate((ge_np.T, ge_np.T[::-1], loops), axis=1)
            self.graph = MeshGraph.build(as_var(edges_np, jt.int64), n_verts, symmetric=True)

        if self.config.dat:
            self.dat = DAT(model, query_radius=self.config.query_radius, gamma=self.config.dat_gamma)
            # Cap learned log_scale to DAT's single-step displacement radius to prevent runaway scale feedback.
            self.max_log_scale = math.log(0.5 * self.dat.gamma * self.dat.query_radius)
        else:
            self.dat = None
            self.max_log_scale = None

    def clamp_log_scale(self, log_scale: jt.Var) -> jt.Var:
        if self.max_log_scale is None:
            return log_scale
        return jt.minimum(log_scale, float(self.max_log_scale))

    def detect(self, reference: jt.Var) -> ContactSnapshot:
        ref = reference.clone()
        contacts = self.detector.detect(ref, self.config.query_radius, capture=False)
        return ContactSnapshot(ref, contacts)

    def constrain(self, positions: jt.Var, control: Control) -> jt.Var:
        if not self.has_pins:
            return positions
        result = positions.clone()
        result[self.pin_indices] = control.pin_targets
        return result

    def _truncate(self, state: State, proposed: jt.Var) -> jt.Var:
        if self.dat is None:
            return proposed
        current = state.positions if state.candidate is None else state.candidate
        projection = self.dat.project(state.collision_snapshot, proposed, current)
        projected = projection.positions
        if int(projection.needs_refresh[0].item()):
            state.collision_snapshot = self.detect(projected)
        return projected

    def predict(self, state: State, control: Control):
        dt = float(self.model.config.dt)
        damping = math.exp(-self.model.config.damping_rate * dt) if self.model.config.damping_rate else 1.0
        gravity_step = float(self.model.config.gravity * (dt * dt))
        inertial = state.positions + float(dt * damping) * state.velocity
        mode = self.config.initialization
        if mode == "inertial" or gravity_step == 0.0:
            target = inertial
        elif mode == "gravity":
            target = jt.stack((inertial[:, 0], inertial[:, 1] - gravity_step, inertial[:, 2]), dim=-1)
        else:
            prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
            dy = jt.clamp((prev_vel[:, 1] - state.velocity[:, 1]) * dt, 0.0, gravity_step)
            target = jt.stack((inertial[:, 0], inertial[:, 1] - dy, inertial[:, 2]), dim=-1)
        if self.has_pins:
            inertial = inertial.clone()
            inertial[self.pin_indices] = control.pin_targets
            if target is inertial:
                target = inertial
            else:
                target = target.clone()
                target[self.pin_indices] = control.pin_targets
        return inertial, target

    def prepare(self, state: State, control: Control):
        with jt.no_grad():
            if control.attachment_targets is not None and isinstance(self.energy, StitchEnergy):
                self.energy.targets = control.attachment_targets
            if self.prescribe_pins and self.has_pins:
                state.positions = self.constrain(state.positions, control)
            if self.body_query is not None:
                cull_r = max(0.10, 10.0 * float(self.model.config.body_contact_radius))
                state.body_contact = self.body_query.query(
                    state.positions, control.body_next, control.body_current, cull_radius=cull_r,
                )
            else:
                state.body_contact = None
            if state.previous_velocity is None:
                state.previous_velocity = state.velocity.clone()
            state.inertial, target = self.predict(state, control)
            if self.dat is None:
                if self.model.config.cloth_contact_stiffness == 0.0:
                    state.collision_snapshot = ContactSnapshot(target.detach(), self._empty_pairs)
                else:
                    state.collision_snapshot = self.detect(target)
                state.candidate = target.detach()
            else:
                if not self.config.reuse_contacts or state.collision_snapshot is None:
                    state.collision_snapshot = self.detect(state.positions)
                if target is not state.inertial:
                    state.candidate = state.positions.clone()
                    for _ in range(8):
                        projection = self.dat.project(state.collision_snapshot, target, state.candidate)
                        state.candidate = projection.positions
                        if not int(projection.needs_refresh[0].item()):
                            break
                        state.collision_snapshot = self.detect(state.candidate)
                else:
                    state.candidate = self._truncate(state, state.inertial)
            state.iteration = 0
            if state.history is None:
                state.history = self.network.initial_history(state.positions.reshape(1, *state.positions.shape))

    def _active_cloth_pairs(self, snapshot: ContactSnapshot, positions: jt.Var) -> ContactPairs:
        if self.dat is None:
            return snapshot.contacts
        return self.dat.active_pairs(
            snapshot, positions, extra_cutoff=float(self.model.config.cloth_contact_radius),
        )

    def network_inputs(self, state: State, candidate: jt.Var, *, body_stiffness=None, cloth_stiffness=None):
        gradient = self.energy.gradient(
            candidate,
            state.inertial,
            state.positions,
            state.body_contact,
            cloth_pairs=self._active_cloth_pairs(state.collision_snapshot, candidate),
            cloth_stiffness=cloth_stiffness,
            body_stiffness=body_stiffness,
        )
        return {
            "gradient": gradient.reshape(1, *gradient.shape),
            "history": state.history,
            "pinned": self.model.pinned,
            "graph": self.graph,
        }

    def evaluate_update(self, state, control, update, history, *, body_stiffness=None,
                        cloth_stiffness=None, compute_energy=True) -> StepResult:
        current = state.candidate.detach()
        upd = update[0] if update.ndim == 3 else update
        proposed = current + upd
        if self.has_pins:
            proposed = proposed.clone()
            proposed[self.pin_indices] = control.pin_targets
        proposal = self._truncate(state, proposed)
        energy = None
        terms = {}
        if compute_energy:
            energy, terms = self.energy.evaluate(
                proposal,
                state.inertial,
                state.positions,
                state.body_contact,
                cloth_pairs=self._active_cloth_pairs(state.collision_snapshot, proposal),
                cloth_stiffness=cloth_stiffness,
                body_stiffness=body_stiffness,
            )
        delta = (proposal - current).unsqueeze(0)
        next_history = History(
            history.last_gradient,
            delta,
            self.clamp_log_scale(history.log_scale),
        )
        return StepResult(proposal, next_history, energy, terms)

    def network_update(self, inputs):
        return self.network(**inputs)

    def iterate(self, state: State, control: Control, *, body_stiffness=None,
                cloth_stiffness=None, compute_energy=True) -> StepResult:
        cand = state.candidate.detach()
        if self.dat is not None and self.dat._sub_verified_pos is state.candidate:
            self.dat._sub_verified_pos = cand
        inputs = self.network_inputs(
            state,
            cand,
            body_stiffness=body_stiffness,
            cloth_stiffness=cloth_stiffness,
        )
        update, history = self.network_update(inputs)
        return self.evaluate_update(
            state,
            control,
            update,
            history,
            body_stiffness=body_stiffness,
            cloth_stiffness=cloth_stiffness,
            compute_energy=compute_energy,
        )

    def accept(self, state: State, result: StepResult):
        cand = result.positions.detach()
        if self.dat is not None and self.dat._sub_verified_pos is result.positions:
            self.dat._sub_verified_pos = cand
        state.candidate = cand
        state.history = result.history.detach()
        state.iteration += 1

    def finish(self, state: State, *, velocity: jt.Var | None = None):
        if velocity is None:
            velocity = (state.candidate - state.positions) / float(self.model.config.dt)
        state.previous_velocity = state.velocity.detach()
        state.velocity = velocity.detach()
        state.positions = state.candidate.detach()
        state.candidate = None
        state.inertial = None
        if not self.config.reuse_contacts:
            state.collision_snapshot = None
        state.body_contact = None
        state.iteration = 0
        state.frame += 1

    def step(self, state: State, control: Control, *, body_stiffness=None, cloth_stiffness=None,
             compute_energy=True):
        with jt.no_grad():
            self.prepare(state, control)
            result = None
            for iteration in range(self.config.iterations):
                is_last = iteration == self.config.iterations - 1
                result = self.iterate(
                    state, control,
                    body_stiffness=body_stiffness,
                    cloth_stiffness=cloth_stiffness,
                    compute_energy=is_last and compute_energy,
                )
                self.accept(state, result)
                if self.dat is None and use_optimized() and not is_acl() and not is_last and (iteration + 1) % 4 == 0:
                    jt.sync([state.candidate, state.history.last_gradient, state.history.last_update, state.history.log_scale])
            self.finish(state)
            return scalar_terms(result.terms) if compute_energy and result is not None else {}

    def step_many(self, state: State, controls, *, body_stiffness=None, cloth_stiffness=None,
                  compute_last_energy=False):
        with jt.no_grad():
            terms = {}
            for index, control in enumerate(controls, 1):
                terms = self.step(
                    state, control,
                    body_stiffness=body_stiffness,
                    cloth_stiffness=cloth_stiffness,
                    compute_energy=compute_last_energy and index == len(controls),
                )
            return terms
