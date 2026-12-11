import jittor as jt
import numpy as np
import warp as wp

from ..config import SolverConfig
from ..cuda_ops import (
    PinnedBuffer,
    cub_lib,
    cuda_ptr,
    current_stream_ptr,
    empty_gpu,
    empty_like_gpu,
    from_numpy_gpu,
    init_cuda,
    item_gpu,
    to_list_gpu,
    to_numpy_gpu,
    zeros_gpu,
)
from ..warp_utils import KernelLauncher, from_jt, warp_device
from .kernels import (
    EnergyTrajectory,
    build_primitive_spheres,
    cloth_ee_gradient,
    cloth_vt_gradient,
    elasticity_gradient,
    physical_energy,
    physical_values,
    vertex_gradient,
    weighted_gradients,
)


TERM_NAMES = (
    "inertia",
    "stretching",
    "bending",
    "gravity",
    "body_contact",
    "body_friction",
    "cloth_contact",
    "cloth_friction",
)


def scalar_terms(terms: dict) -> dict[str, float]:
    if not terms:
        return {}
    keys = list(terms.keys())
    vals = [terms[k] for k in keys]
    if all(isinstance(v, (int, float, np.floating, np.integer)) for v in vals):
        return {k: float(v) for k, v in zip(keys, vals)}
    stacked = jt.concat([v.reshape(1).float32() if isinstance(v, jt.Var) else jt.array([float(v)], dtype=jt.float32)
                         for v in vals], dim=0)
    return dict(zip(keys, to_list_gpu(stacked)))


def _stretching_coefficients(material):
    # Derivative d(density)/d(det) evaluated at det = 1e-20 (J = 1e-10) for C^1 extension.
    bulk = material.tri_ka + material.tri_ke
    slope = (bulk * (1e-10 - 1) - material.tri_ke) / 2e-10
    return bulk, slope


def set_trajectory_state(trajectory, candidate, inertial, current, values, gradients, summed_gradient=None):
    trajectory.x = from_jt(candidate, dtype=wp.vec3)
    trajectory.inertial = from_jt(inertial, dtype=wp.vec3)
    trajectory.current = from_jt(current, dtype=wp.vec3)
    trajectory.values = from_jt(values)
    trajectory.gradients = from_jt(gradients, dtype=wp.vec3)
    if summed_gradient is not None:
        trajectory.summed_gradient = from_jt(summed_gradient, dtype=wp.vec3)


class EnergyTerms(jt.Function):
    def execute(self, candidate: jt.Var, values: jt.Var, gradients: jt.Var, node_ids: jt.Var | None):
        self.gradients = gradients
        self.node_ids = node_ids
        return values

    def grad(self, weights: jt.Var):
        gradients = self.gradients
        node_ids = self.node_ids
        result = empty_gpu(gradients.shape[1:], jt.float32)
        if node_ids is None:
            node_ids = empty_gpu((0,), jt.int64)
        weights = weights.reshape(-1, gradients.shape[0]).float32()
        wp.launch(
            weighted_gradients,
            len(result),
            inputs=[
                from_jt(gradients, dtype=wp.vec3),
                from_jt(weights),
                from_jt(node_ids),
                from_jt(result, dtype=wp.vec3),
            ],
        )
        return result, None, None, None


class Energy:
    """Physical incremental potential and analytical gradients."""

    def __init__(self, model, solver_config: SolverConfig | None = None):
        init_cuda()
        self.model = model
        self.solver_config = solver_config or SolverConfig()
        self.launcher = KernelLauncher()
        sm_count = warp_device().sm_count
        self.bins = max(len(model.rest), len(model.faces), len(model.bending_indices))
        self.contact_launch_size = sm_count * 16 * 256
        self.has_cloth_elasticity = model.tets is None

        self._empty_grad_table = empty_gpu((0, 0, 3), jt.float32)
        self._empty_grad_1d = from_jt(empty_gpu((0, 3), jt.float32), dtype=wp.vec3)
        self._empty_planes = from_jt(self._empty_grad_table, dtype=wp.vec3)
        self._empty_indices = from_jt(empty_gpu((0,), jt.int32))
        self._empty_counts = from_jt(empty_gpu((0,), jt.int32))
        self._empty_spheres = from_jt(empty_gpu((0, 4), jt.float32), dtype=wp.vec4)
        self._face_spheres = empty_gpu((len(model.faces), 4), jt.float32)
        self._edge_spheres = empty_gpu((len(model.edges), 4), jt.float32)
        self._face_spheres_wp = from_jt(self._face_spheres, dtype=wp.vec4)
        self._edge_spheres_wp = from_jt(self._edge_spheres, dtype=wp.vec4)
        self._eval_values = empty_gpu((8, self.bins), jt.float32)
        self._eval_summed = empty_gpu((8,), jt.float32)
        self._eval_pin = PinnedBuffer((8,), np.float32)

        # Keep backing int32 tensors alive for static Warp array views.
        self._static_tensors = (
            model.vertex_mass,
            from_numpy_gpu(to_numpy_gpu(model.faces).astype(np.int32), jt.int32),
            model.dm_inverse,
            model.face_area,
            from_numpy_gpu(to_numpy_gpu(model.bending_indices).astype(np.int32), jt.int32),
            model.bending_weight,
            from_numpy_gpu(to_numpy_gpu(model.edges).astype(np.int32), jt.int32),
        )
        self.static = [from_jt(tensor) for tensor in self._static_tensors]

    def _body_arrays(self, contact):
        if contact is None:
            return [self._empty_planes, self._empty_planes, self._empty_planes]
        return [
            from_jt(contact.collision_points, dtype=wp.vec3),
            from_jt(contact.collision_displacement, dtype=wp.vec3),
            from_jt(contact.collision_normals, dtype=wp.vec3),
        ]

    def _pair_arrays(self, pairs):
        if pairs is None:
            return [self._empty_indices] * 4
        return [
            from_jt(pairs.vertex_ids),
            from_jt(pairs.face_ids),
            from_jt(pairs.edge_a),
            from_jt(pairs.edge_b),
        ]

    def build_trajectory(self, contact, pairs, body_stiffness, cloth_stiffness) -> EnergyTrajectory:
        config = self.model.config
        material = self.model.material
        traj = EnergyTrajectory()
        traj.mass, traj.faces, traj.dm, traj.area, traj.hinges, traj.bending_weight, traj.edges = self.static
        traj.points, traj.body_displacement, traj.normals = self._body_arrays(contact)
        traj.vertices, traj.face_ids, traj.first_edges, traj.second_edges = self._pair_arrays(pairs)
        traj.summed_gradient = self._empty_grad_1d
        traj.dt = config.dt
        traj.epsilon = config.friction_eps * config.dt
        traj.gravity = config.gravity
        traj.mu = material.tri_ke
        traj.bulk, traj.slope = _stretching_coefficients(material)
        traj.body_radius = config.body_contact_radius
        traj.cloth_radius = config.cloth_contact_radius
        traj.body_k = config.body_contact_stiffness if body_stiffness is None else body_stiffness
        traj.cloth_k = config.cloth_contact_stiffness if cloth_stiffness is None else cloth_stiffness
        traj.body_friction = material.friction
        traj.cloth_friction = material.friction if material.cloth_friction is None else material.cloth_friction
        traj.edge_epsilon = self.solver_config.edge_eps
        pair_count = len(traj.vertices) + len(traj.first_edges) if traj.cloth_k else 0
        traj.count = max(self.bins, pair_count)
        return traj

    def _evaluate(self, candidate: jt.Var, inertial: jt.Var, current: jt.Var, body_contact=None,
                  *, cloth_pairs, cloth_stiffness=None, body_stiffness=None,
                  compute_gradients=True):
        traj = self.build_trajectory(body_contact, cloth_pairs, body_stiffness, cloth_stiffness)
        if compute_gradients:
            values = zeros_gpu((8, self.bins), jt.float32)
            gradients = zeros_gpu((8, len(candidate), 3), jt.float32)
        else:
            from ..cuda_ops import zero_async
            values = self._eval_values
            zero_async(values)
            gradients = self._empty_grad_table
        set_trajectory_state(traj, candidate, inertial, current, values, gradients)
        kernel = physical_energy if compute_gradients else physical_values
        self.launcher.launch(kernel, traj.count, [traj])
        if compute_gradients:
            summed = values.sum(dim=1)
            summed.sync(False)
            return summed, gradients
        cub_lib().cu_sum_rows_f32(
            cuda_ptr(values), cuda_ptr(self._eval_summed), 8, self.bins, current_stream_ptr(),
        )
        return self._eval_summed, gradients

    def evaluate(self, candidate: jt.Var, *args, **kwargs):
        differentiate = (not jt.flags.no_grad) and (not candidate.is_stop_grad())
        values, gradients = self._evaluate(candidate, *args, compute_gradients=differentiate, **kwargs)
        if differentiate:
            values = EnergyTerms.apply(candidate, values, gradients, None)
            return values.sum(), {name: values[i] for i, name in enumerate(TERM_NAMES)}
        arr = self._eval_pin.copy_full_sync(values)
        return float(arr.sum()), {name: float(arr[i]) for i, name in enumerate(TERM_NAMES)}

    def gradient(self, candidate: jt.Var, inertial: jt.Var, current: jt.Var, body_contact=None,
                 *, cloth_pairs, cloth_stiffness=None, body_stiffness=None,
                 pair_counts=None, out: jt.Var | None = None):
        model = self.model
        config = model.config
        material = model.material
        body_k = config.body_contact_stiffness if body_stiffness is None else body_stiffness
        cloth_k = config.cloth_contact_stiffness if cloth_stiffness is None else cloth_stiffness
        if material.cloth_friction is None:
            cloth_friction = material.friction
        else:
            cloth_friction = material.cloth_friction

        gradient = empty_like_gpu(candidate) if out is None else out
        mass, faces, dm, area, hinges, bending_weight, edges = self.static
        x = (candidate, wp.vec3)
        inertia = (inertial, wp.vec3)
        previous = (current, wp.vec3)
        grad_arg = (gradient, wp.vec3)
        if body_contact is None:
            body = [self._empty_planes, self._empty_planes, self._empty_planes]
        else:
            body = [
                (body_contact.collision_points, wp.vec3),
                (body_contact.collision_displacement, wp.vec3),
                (body_contact.collision_normals, wp.vec3),
            ]
        epsilon = config.friction_eps * config.dt
        bulk, slope = _stretching_coefficients(material)

        self.launcher.launch(
            vertex_gradient,
            len(candidate),
            inputs=[
                x, inertia, previous, mass, float(config.dt), float(config.gravity),
                *body, float(config.body_contact_radius), float(body_k), float(material.friction),
                float(epsilon), grad_arg,
            ],
        )
        elastic_count = max(len(model.faces), len(model.bending_indices)) if self.has_cloth_elasticity else 0
        if elastic_count:
            self.launcher.launch(
                elasticity_gradient,
                elastic_count,
                inputs=[x, faces, dm, area, hinges, bending_weight, float(material.tri_ke),
                        float(bulk), float(slope), grad_arg],
            )
        if cloth_pairs is not None and cloth_k != 0.0:
            counts = self._empty_counts if pair_counts is None else pair_counts
            vt_cap = int(cloth_pairs.vertex_ids.numel())
            ee_cap = int(cloth_pairs.edge_a.numel())
            if vt_cap or ee_cap:
                fs_wp = self._face_spheres_wp if vt_cap else self._empty_spheres
                es_wp = self._edge_spheres_wp if ee_cap else self._empty_spheres
                prim_dim = max(len(model.faces) if vt_cap else 0, len(model.edges) if ee_cap else 0)
                self.launcher.launch(
                    build_primitive_spheres, prim_dim, inputs=[x, faces, edges, fs_wp, es_wp],
                )
            if vt_cap:
                stride = min(vt_cap, self.contact_launch_size)
                self.launcher.launch(
                    cloth_vt_gradient,
                    stride,
                    inputs=[
                        x, previous, faces, fs_wp,
                        cloth_pairs.vertex_ids, cloth_pairs.face_ids,
                        float(config.cloth_contact_radius), float(cloth_k), float(cloth_friction),
                        float(epsilon), counts, stride, grad_arg,
                    ],
                )
            if ee_cap:
                stride = min(ee_cap, self.contact_launch_size)
                self.launcher.launch(
                    cloth_ee_gradient,
                    stride,
                    inputs=[
                        x, previous, edges, es_wp,
                        cloth_pairs.edge_a, cloth_pairs.edge_b,
                        float(config.cloth_contact_radius), float(cloth_k), float(cloth_friction),
                        float(epsilon), float(self.solver_config.edge_eps), counts, stride, grad_arg,
                    ],
                )
        return gradient
