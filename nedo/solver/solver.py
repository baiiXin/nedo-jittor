from dataclasses import dataclass
import math

import jittor as jt
import numpy as np
import warp as wp

from ..collision import BodyContactQuery, DAT, Detector, SurfaceDetector
from ..config import SolverConfig
from ..cuda_ops import (
    clone_gpu,
    copy_d2d,
    cub_lib,
    cuda_ptr,
    current_stream_ptr,
    empty_gpu,
    empty_like_gpu,
    from_numpy_gpu,
    init_cuda,
    item_gpu,
    to_numpy_gpu,
)
from ..energy import Energy, StitchEnergy, TetEnergy, scalar_terms
from ..nn.fused import FusedOptimizer
from ..nn.network import MeshGraph
from ..state import ContactPairs, ContactSnapshot, Control, History, State
from ..warp_utils import KernelLauncher

_INIT_MODES = {"inertial": 0, "adaptive": 1, "gravity": 2}


@wp.kernel(enable_backward=False)
def _predict_step(
    positions: wp.array[wp.vec3],
    velocity: wp.array[wp.vec3],
    previous_velocity: wp.array[wp.vec3],
    vel_scale: float,
    dt: float,
    gravity_step: float,
    mode: int,
    inertial: wp.array[wp.vec3],
    target: wp.array[wp.vec3],
):
    i = wp.tid()
    v = velocity[i]
    inert = positions[i] + vel_scale * v
    inertial[i] = inert
    if mode == 0 or gravity_step == 0.0:
        target[i] = inert
    elif mode == 2:
        target[i] = wp.vec3(inert[0], inert[1] - gravity_step, inert[2])
    else:
        dy = wp.clamp((previous_velocity[i][1] - v[1]) * dt, 0.0, gravity_step)
        target[i] = wp.vec3(inert[0], inert[1] - dy, inert[2])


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
        init_cuda()
        self.model = model
        self.network = network
        if pin_indices is None:
            pin_np = np.flatnonzero(to_numpy_gpu(model.pinned)).astype(np.int64)
            self.pin_indices = from_numpy_gpu(pin_np, jt.int64)
        else:
            self.pin_indices = pin_indices
        self.has_pins = int(self.pin_indices.numel()) > 0
        self.prescribe_pins = prescribe_pins
        self.config = config or SolverConfig()
        self._fused_cache = None
        self.iteration_graph = None
        self._launcher = KernelLauncher()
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
        self._empty_pairs = ContactPairs(*(empty_gpu((0,), jt.int32) for _ in range(4)))

        if graph is not None:
            self.graph = graph
        else:
            n_verts = len(model.rest)
            ge_np = to_numpy_gpu(model.edges if model.graph_edges is None else model.graph_edges).astype(np.int64)
            loops_np = np.arange(n_verts, dtype=np.int64)
            loops = np.stack((loops_np, loops_np), axis=0)
            edges_np = np.concatenate((ge_np.T, ge_np.T[::-1], loops), axis=1)
            self.graph = MeshGraph.build(from_numpy_gpu(edges_np, jt.int64), n_verts, symmetric=True)

        if not network.is_training():
            self.inference_network()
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
        if not jt.flags.no_grad:
            return jt.minimum(log_scale, float(self.max_log_scale))
        out = empty_like_gpu(log_scale)
        cub_lib().cu_clamp_max_f32(
            cuda_ptr(log_scale), cuda_ptr(out), int(log_scale.numel()), float(self.max_log_scale), current_stream_ptr(),
        )
        return out

    def detect(self, reference: jt.Var) -> ContactSnapshot:
        reference = clone_gpu(reference)
        contacts = self.detector.detect(
            reference,
            self.config.query_radius,
            capture=self.config.cuda_graph and not self.network.is_training(),
        )
        return ContactSnapshot(reference, contacts)

    def constrain(self, positions: jt.Var, control: Control) -> jt.Var:
        if not self.has_pins:
            return positions
        result = clone_gpu(positions)
        cub_lib().cu_scatter_vec3_i64(
            cuda_ptr(result), cuda_ptr(self.pin_indices), cuda_ptr(control.pin_targets),
            len(self.pin_indices), current_stream_ptr(),
        )
        return result

    def _truncate(self, state: State, proposed: jt.Var) -> jt.Var:
        if self.dat is None:
            return proposed
        current = state.positions if state.candidate is None else state.candidate
        projection = self.dat.project(state.collision_snapshot, proposed, current)
        projected = projection.positions
        if int(item_gpu(projection.needs_refresh)):
            state.collision_snapshot = self.detect(projected)
        return projected

    def inference_network(self):
        if not FusedOptimizer.supports(self.network):
            return self.network
        version = (id(self.network), tuple(p.id for p in self.network.parameters()))
        if self._fused_cache is None or self._fused_cache[0] != version:
            self._fused_cache = (version, FusedOptimizer(self.network, self.graph, len(self.model.rest)))
            self.iteration_graph = None
        return self._fused_cache[1]

    def predict(self, state: State, control: Control, *, inertial_out=None, target_out=None):
        dt = self.model.config.dt
        damping = math.exp(-self.model.config.damping_rate * dt) if self.model.config.damping_rate else 1.0
        mode = _INIT_MODES[self.config.initialization]
        gravity_step = self.model.config.gravity * (dt * dt)
        if inertial_out is None:
            inertial_out = empty_like_gpu(state.positions)
        if target_out is None:
            target_out = inertial_out if (mode == 0 or gravity_step == 0.0) else empty_like_gpu(state.positions)
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        self._launcher.launch(
            _predict_step,
            len(state.positions),
            [
                (state.positions, wp.vec3),
                (state.velocity, wp.vec3),
                (prev_vel, wp.vec3),
                float(dt * damping),
                float(dt),
                float(gravity_step),
                int(mode),
                (inertial_out, wp.vec3),
                (target_out, wp.vec3),
            ],
        )
        if self.has_pins:
            stream = current_stream_ptr()
            cub_lib().cu_scatter_vec3_i64(
                cuda_ptr(inertial_out), cuda_ptr(self.pin_indices), cuda_ptr(control.pin_targets),
                len(self.pin_indices), stream,
            )
            if target_out is not inertial_out:
                cub_lib().cu_scatter_vec3_i64(
                    cuda_ptr(target_out), cuda_ptr(self.pin_indices), cuda_ptr(control.pin_targets),
                    len(self.pin_indices), stream,
                )
        return inertial_out, target_out

    def prepare(self, state: State, control: Control):
        with jt.no_grad():
            if control.attachment_targets is not None and isinstance(self.energy, StitchEnergy):
                self.energy.targets = control.attachment_targets
            if self.prescribe_pins and self.has_pins:
                state.positions = self.constrain(state.positions, control)
            if self.body_query is not None:
                state.body_contact = self.body_query.query(state.positions, control.body_next, control.body_current)
            else:
                state.body_contact = None
            if state.previous_velocity is None:
                state.previous_velocity = clone_gpu(state.velocity)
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
                    state.candidate = clone_gpu(state.positions)
                    for _ in range(8):
                        projection = self.dat.project(state.collision_snapshot, target, state.candidate)
                        state.candidate = projection.positions
                        if not int(item_gpu(projection.needs_refresh)):
                            break
                        state.collision_snapshot = self.detect(state.candidate)
                else:
                    state.candidate = self._truncate(state, state.inertial)
            state.iteration = 0
            if state.history is None:
                state.history = self.network.initial_history(state.positions.reshape(1, *state.positions.shape))

    def network_inputs(self, state: State, candidate: jt.Var, *, body_stiffness=None, cloth_stiffness=None):
        gradient = self.energy.gradient(
            candidate,
            state.inertial,
            state.positions,
            state.body_contact,
            cloth_pairs=state.collision_snapshot.contacts,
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
        if jt.flags.no_grad:
            proposed = empty_like_gpu(current)
            pin_idx_ptr = cuda_ptr(self.pin_indices) if self.has_pins else 0
            pin_vals_ptr = cuda_ptr(control.pin_targets) if self.has_pins else 0
            n_pins = len(self.pin_indices) if self.has_pins else 0
            cub_lib().cu_add_constrain_vec3(
                cuda_ptr(current), cuda_ptr(update), cuda_ptr(proposed),
                len(current), pin_idx_ptr, pin_vals_ptr, n_pins, current_stream_ptr(),
            )
        else:
            proposed = current + (update[0] if update.ndim == 3 else update)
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
                cloth_pairs=state.collision_snapshot.contacts,
                cloth_stiffness=cloth_stiffness,
                body_stiffness=body_stiffness,
            )
        if jt.flags.no_grad:
            delta = empty_gpu((1, *current.shape), jt.float32)
            cub_lib().cu_sub_div_f32(
                cuda_ptr(proposal), cuda_ptr(current), 1.0, cuda_ptr(delta), int(current.numel()), current_stream_ptr(),
            )
        else:
            delta = (proposal - current).unsqueeze(0)
        next_history = History(
            history.last_gradient,
            delta,
            self.clamp_log_scale(history.log_scale),
        )
        return StepResult(proposal, next_history, energy, terms)

    def network_update(self, inputs):
        network = self.network if self.network.is_training() else self.inference_network()
        return network(**inputs)

    def iterate(self, state: State, control: Control, *, body_stiffness=None,
                cloth_stiffness=None, compute_energy=True) -> StepResult:
        inputs = self.network_inputs(
            state,
            state.candidate.detach(),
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
        state.candidate = result.positions.detach()
        state.history = result.history.detach()
        state.iteration += 1

    def finish(self, state: State, *, velocity: jt.Var | None = None):
        if velocity is None:
            velocity = empty_like_gpu(state.positions)
            cub_lib().cu_sub_div_f32(
                cuda_ptr(state.candidate), cuda_ptr(state.positions),
                1.0 / float(self.model.config.dt), cuda_ptr(velocity),
                int(state.positions.numel()), current_stream_ptr(),
            )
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
            if self.config.cuda_graph and not self.network.is_training():
                from .graph import ITER_INDEX

                self.inference_network()
                graph = self.iteration_graph
                key = (body_stiffness, cloth_stiffness)
                if graph is not None and graph.is_resident(state, key):
                    overflowed = graph.run_resident_batch([control], do_finish_last=not compute_energy)
                    if not overflowed:
                        return self._finalize_resident(
                            graph, state, 1,
                            body_stiffness=body_stiffness,
                            cloth_stiffness=cloth_stiffness,
                            compute_energy=compute_energy,
                        )
                    # Capacity overflowed inside the resident graph: rebuild and finish on host.
                    state.iteration = graph.last_status[int(ITER_INDEX)]
                    state.positions = clone_gpu(graph.state.positions)
                    state.velocity = clone_gpu(graph.state.velocity)
                    state.previous_velocity = clone_gpu(graph.state.previous_velocity)
                    graph.store(state, materialize_snapshot=False)
                    if control.attachment_targets is not None and isinstance(self.energy, StitchEnergy):
                        self.energy.targets = control.attachment_targets
                    state.collision_snapshot = self.detect(state.candidate)
                    return self._step_graph(
                        state, control,
                        body_stiffness=body_stiffness,
                        cloth_stiffness=cloth_stiffness,
                        compute_energy=compute_energy,
                    )
                self.prepare(state, control)
                return self._step_graph(
                    state, control,
                    body_stiffness=body_stiffness,
                    cloth_stiffness=cloth_stiffness,
                    compute_energy=compute_energy,
                )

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
            self.finish(state)
            return scalar_terms(result.terms) if compute_energy and result is not None else {}

    def _finalize_resident(self, graph, state, steps, *, body_stiffness, cloth_stiffness, compute_energy):
        terms = {}
        if compute_energy:
            _, raw_terms = graph.energy.evaluate(
                graph.state.candidate,
                graph.state.inertial,
                graph.state.positions,
                graph.body,
                cloth_pairs=graph.active_pairs(),
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
            )
            terms = scalar_terms(raw_terms)
            dt = self.model.config.dt
            copy_d2d(graph.state.previous_velocity, graph.state.velocity)
            cub_lib().cu_sub_div_f32(
                cuda_ptr(graph.state.candidate), cuda_ptr(graph.state.positions),
                1.0 / float(dt), cuda_ptr(graph.state.velocity),
                int(graph.state.positions.numel()), current_stream_ptr(),
            )
            copy_d2d(graph.state.positions, graph.state.candidate)
            graph.store_snapshot(state)
        else:
            # Latest contact snapshot remains resident inside `graph`; clear host snapshot so it cannot go stale.
            state.collision_snapshot = None
        state.positions = clone_gpu(graph.state.positions)
        state.velocity = clone_gpu(graph.state.velocity)
        state.previous_velocity = clone_gpu(graph.state.previous_velocity)
        state.history = graph.state.history.clone()
        state.candidate = None
        state.inertial = None
        state.body_contact = None
        state.iteration = 0
        state.frame += steps
        graph.mark_resident(state)
        return terms

    def step_many(self, state: State, controls, *, body_stiffness=None, cloth_stiffness=None,
                  compute_last_energy=False):
        with jt.no_grad():
            if not controls:
                return {}
            if len(controls) > 1 and self.config.cuda_graph and not self.network.is_training():
                self.inference_network()
                key = (body_stiffness, cloth_stiffness)
                graph = self.iteration_graph
                if graph is None or not graph.is_resident(state, key):
                    first, *controls = controls
                    self.step(
                        state, first,
                        body_stiffness=body_stiffness,
                        cloth_stiffness=cloth_stiffness,
                        compute_energy=False,
                    )
                    graph = self.iteration_graph
                if graph is not None and graph.is_resident(state, key):
                    overflowed = graph.run_resident_batch(controls, do_finish_last=not compute_last_energy)
                    if not overflowed:
                        return self._finalize_resident(
                            graph, state, len(controls),
                            body_stiffness=body_stiffness,
                            cloth_stiffness=cloth_stiffness,
                            compute_energy=compute_last_energy,
                        )
                    # Overflowed: drop resident state and clear any outdated host snapshot before replaying.
                    graph.resident = None
                    graph.snapshot_source = None
                    state.collision_snapshot = None

            terms = {}
            for index, control in enumerate(controls, 1):
                terms = self.step(
                    state, control,
                    body_stiffness=body_stiffness,
                    cloth_stiffness=cloth_stiffness,
                    compute_energy=compute_last_energy and index == len(controls),
                )
            return terms

    def _step_graph(self, state, control, *, body_stiffness, cloth_stiffness, compute_energy):
        from .graph import IterationGraph

        key = (body_stiffness, cloth_stiffness)
        graph = self.iteration_graph
        loaded = False
        while state.iteration < self.config.iterations:
            if graph is None or graph.key != key or not graph.fits(state.collision_snapshot):
                if loaded:
                    graph.store(state)
                graph = IterationGraph(
                    self, state, control,
                    body_stiffness=body_stiffness,
                    cloth_stiffness=cloth_stiffness,
                )
                self.iteration_graph = graph
                loaded = False
            if not loaded:
                graph.load(state, control)
                loaded = True
            else:
                graph.load_snapshot(state.collision_snapshot)
            state.iteration, refresh = graph.run()
            state.candidate = graph.state.candidate
            if refresh:
                state.collision_snapshot = self.detect(state.candidate)

        materialize = compute_energy or not graph.prepare_in_graph
        graph.store(state, materialize_snapshot=materialize)
        can_reside = graph.prepare_in_graph and graph.fits(state.collision_snapshot)
        terms = {}
        if compute_energy:
            _, terms = self.energy.evaluate(
                state.candidate,
                state.inertial,
                state.positions,
                state.body_contact,
                cloth_pairs=state.collision_snapshot.contacts,
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
            )
        self.finish(state)
        if can_reside:
            if not materialize:
                state.collision_snapshot = None
            copy_d2d(graph.state.positions, state.positions)
            copy_d2d(graph.state.velocity, state.velocity)
            copy_d2d(graph.state.previous_velocity, state.previous_velocity)
            graph.mark_resident(state)
        return scalar_terms(terms) if compute_energy else {}
