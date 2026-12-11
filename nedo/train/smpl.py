from functools import lru_cache
from pathlib import Path
import pickle

import jittor as jt
import numpy as np
from scipy.spatial import cKDTree
import trimesh

from ..collision.body import BodyContactQuery
from ..config import resolve_device
from ..cuda_ops import from_numpy_gpu, to_numpy_gpu


_SMPL_FILES = {
    "female": "basicmodel_f_lbs_10_207_0_v1.1.0.pkl",
    "male": "basicmodel_m_lbs_10_207_0_v1.1.0.pkl",
    "neutral": "basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl",
}


class _ChumpyArray:
    def __setstate__(self, state):
        self.__dict__.update(state)


class _ModelUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("chumpy.ch", "Ch"):
            return _ChumpyArray
        if (module, name) == ("scipy.sparse.csc", "csc_matrix"):
            from scipy.sparse import csc_matrix
            return csc_matrix
        return super().find_class(module, name)


def resolve_smpl_file(smpl_root: Path, gender: str = "female") -> Path:
    """Locate the SMPL .pkl file inside an unpacked SMPL directory (or accept a direct .pkl path)."""
    path = Path(smpl_root).resolve()
    if path.suffix == ".zip":
        raise ValueError(f"smpl_root must be an unpacked directory (not a .zip archive): {path}")
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"SMPL directory not found: {path}")
    filename = _SMPL_FILES[gender]
    for candidate in (path / filename, path / "smpl" / "models" / filename, path / "models" / filename):
        if candidate.is_file():
            return candidate
    matches = sorted(path.rglob(filename))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Could not find '{filename}' under SMPL directory: {path}")


def blend_shapes(betas: jt.Var, shape_disps: jt.Var) -> jt.Var:
    # betas: (B, L), shape_disps: (V, 3, L) -> (B, V, 3)
    v, c, l = shape_disps.shape
    return (betas @ shape_disps.reshape(v * c, l).transpose(1, 0)).reshape(betas.shape[0], v, c)


def vertices2joints(j_regressor: jt.Var, vertices: jt.Var) -> jt.Var:
    # j_regressor: (J, V), vertices: (B, V, 3) -> (B, J, 3)
    b, v, c = vertices.shape
    j = j_regressor.shape[0]
    reg = j_regressor.unsqueeze(0).broadcast((b, j, v))
    return jt.matmul(reg, vertices)


def batch_rodrigues(rot_vecs: jt.Var, eps: float = 1e-8) -> jt.Var:
    batch_size = rot_vecs.shape[0]
    angle = jt.sqrt((rot_vecs * rot_vecs).sum(dim=1, keepdims=True) + eps)
    rot_dir = rot_vecs / angle
    cos = jt.cos(angle).unsqueeze(1)
    sin = jt.sin(angle).unsqueeze(1)
    rx = rot_dir[:, 0:1]
    ry = rot_dir[:, 1:2]
    rz = rot_dir[:, 2:3]
    zeros = jt.zeros((batch_size, 1), dtype=rot_vecs.dtype)
    k = jt.concat([zeros, -rz, ry, rz, zeros, -rx, -ry, rx, zeros], dim=1).reshape(batch_size, 3, 3)
    ident = jt.init.eye(3, dtype=rot_vecs.dtype).unsqueeze(0)
    return ident + sin * k + (1.0 - cos) * jt.matmul(k, k)


def batch_rigid_transform(rot_mats: jt.Var, joints: jt.Var, parents: np.ndarray):
    # rot_mats: (B, J, 3, 3), joints: (B, J, 3)
    batch_size, num_joints = rot_mats.shape[0], rot_mats.shape[1]
    joints_u = joints.unsqueeze(-1)
    rel_joints = [joints_u[:, 0]]
    for i in range(1, num_joints):
        rel_joints.append(joints_u[:, i] - joints_u[:, int(parents[i])])
    rel_joints = jt.stack(rel_joints, dim=1)

    pad_row = jt.array([0.0, 0.0, 0.0, 1.0], dtype=rot_mats.dtype).reshape(1, 1, 1, 4).broadcast((batch_size, num_joints, 1, 4))
    transforms_mat = jt.concat([jt.concat([rot_mats, rel_joints], dim=-1), pad_row], dim=-2)

    transform_chain = [transforms_mat[:, 0]]
    for i in range(1, num_joints):
        curr_res = jt.matmul(transform_chain[int(parents[i])], transforms_mat[:, i])
        transform_chain.append(curr_res)
    transforms = jt.stack(transform_chain, dim=1)
    posed_joints = transforms[:, :, :3, 3]

    zeros3 = jt.zeros((batch_size, num_joints, 3, 1), dtype=rot_mats.dtype)
    ones1 = jt.ones((batch_size, num_joints, 1, 1), dtype=rot_mats.dtype)
    joints_homogen = jt.concat([joints_u, zeros3[:, :, :1, :]], dim=2)
    init_bone = jt.matmul(transforms, joints_homogen)
    rel_pad = jt.concat([zeros3, zeros3[:, :, :1, :]], dim=2)
    rel_transforms = transforms - jt.concat([jt.zeros((batch_size, num_joints, 4, 3), dtype=rot_mats.dtype), init_bone], dim=-1)
    _ = ones1, rel_pad
    return posed_joints, rel_transforms


@lru_cache(maxsize=4)
def _model(path: Path, gender="female") -> dict:
    model_file = resolve_smpl_file(path, gender)
    with model_file.open("rb") as handle:
        raw = _ModelUnpickler(handle, encoding="latin1").load()
    shape = raw["shapedirs"]
    if isinstance(shape, _ChumpyArray):
        shape = shape.x
    parents = np.asarray(raw["kintree_table"])[0].astype(np.int64).copy()
    parents[0] = -1
    v_template_np = np.asarray(raw["v_template"], dtype=np.float32)
    shapedirs_np = np.asarray(shape, dtype=np.float32)[:, :, :10].copy()
    j_reg_np = raw["J_regressor"].toarray().astype(np.float32)
    # Precompute J_regressor @ v_template and J_regressor @ shapedirs for O(1) joint evaluation!
    j_template_np = j_reg_np @ v_template_np  # (24, 3)
    j_shapedirs_np = np.einsum("jv,vcl->jcl", j_reg_np, shapedirs_np).astype(np.float32)  # (24, 3, 10)
    return {
        "v_template": from_numpy_gpu(v_template_np, jt.float32),
        "shapedirs": from_numpy_gpu(shapedirs_np, jt.float32),
        "posedirs": from_numpy_gpu(np.asarray(raw["posedirs"], dtype=np.float32).reshape(-1, 207).T.copy(), jt.float32),
        "J_regressor": from_numpy_gpu(j_reg_np, jt.float32),
        "parents": parents,
        "j_template_np": j_template_np,
        "j_shapedirs_np": j_shapedirs_np,
        "lbs_weights": from_numpy_gpu(np.asarray(raw["weights"], dtype=np.float32), jt.float32),
        "faces": from_numpy_gpu(np.asarray(raw["f"], dtype=np.int64), jt.int64),
    }


def _rodrigues_np(rot_vecs: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    # rot_vecs: (N, 3) -> (N, 3, 3)
    angle = np.sqrt(np.sum(rot_vecs * rot_vecs, axis=1, keepdims=True) + eps)
    rot_dir = rot_vecs / angle
    cos = np.cos(angle)[:, :, None]
    sin = np.sin(angle)[:, :, None]
    rx, ry, rz = rot_dir[:, 0], rot_dir[:, 1], rot_dir[:, 2]
    n = rot_vecs.shape[0]
    k = np.zeros((n, 3, 3), dtype=np.float32)
    k[:, 0, 1] = -rz
    k[:, 0, 2] = ry
    k[:, 1, 0] = rz
    k[:, 1, 2] = -rx
    k[:, 2, 0] = -ry
    k[:, 2, 1] = rx
    ident = np.eye(3, dtype=np.float32)[None, :, :]
    return ident + sin * k + (1.0 - cos) * (k @ k)


def _rigid_transform_np(rot_mats: np.ndarray, joints0: np.ndarray, parents: np.ndarray) -> np.ndarray:
    # rot_mats: (B, 24, 3, 3), joints0: (24, 3) -> rel_transforms: (B, 24, 4, 4)
    b, j = rot_mats.shape[0], rot_mats.shape[1]
    rel_j = joints0.copy()
    rel_j[1:] -= joints0[parents[1:]]
    mats = np.zeros((b, j, 4, 4), dtype=np.float32)
    mats[:, :, :3, :3] = rot_mats
    mats[:, :, :3, 3] = rel_j[None, :, :]
    mats[:, :, 3, 3] = 1.0
    chain = np.empty_like(mats)
    chain[:, 0] = mats[:, 0]
    for i in range(1, j):
        chain[:, i] = chain[:, int(parents[i])] @ mats[:, i]
    # Subtract initial bone position: transforms @ [joints0, 0]^T
    init_bone = np.einsum("bjrc,jc->bjr", chain[:, :, :, :3], joints0)
    chain[:, :, :, 3] -= init_bone
    return chain


def _skin_mesh_gpu(v_shaped_1: jt.Var, pose_basis: jt.Var, lbs_weights: jt.Var,
                   pose_feature: jt.Var, transforms_flat: jt.Var, trans: jt.Var) -> jt.Var:
    # v_shaped_1: (1, V, 3), pose_basis: (207, V*3), lbs_weights: (V, 24),
    # pose_feature: (B, 207), transforms_flat: (B, 24, 16), trans: (B, 3)
    b = int(pose_feature.shape[0])
    v = int(v_shaped_1.shape[1])
    posed = v_shaped_1 + (pose_feature @ pose_basis).reshape(b, v, 3)
    t = jt.matmul(lbs_weights.unsqueeze(0).broadcast((b, v, 24)), transforms_flat).reshape(b, v, 4, 4)
    # verts = T[..., :3, :3] @ posed + T[..., :3, 3] + trans
    rot = t[:, :, :3, :3]
    shift = t[:, :, :3, 3]
    return jt.matmul(rot, posed.unsqueeze(-1)).squeeze(-1) + shift + trans.unsqueeze(1)


def sample_body_and_garment(
    model_path: Path,
    garment: dict,
    pose_np: np.ndarray,
    betas_1_np: np.ndarray,
    translation_np: np.ndarray,
    pin_indices: jt.Var | None,
    *,
    gender: str = "female",
) -> tuple[jt.Var, jt.Var, jt.Var, jt.Var | None]:
    """Compute body frames, initial garment frame, and optional pinned trajectories sharing one SMPL kinematics pass."""
    with jt.no_grad():
        model = _model(Path(model_path).resolve(), gender)
        b = int(pose_np.shape[0])
        betas_vec = betas_1_np.reshape(10).astype(np.float32)
        joints0 = model["j_template_np"] + np.tensordot(model["j_shapedirs_np"], betas_vec, axes=([2], [0]))
        rot_mats = _rodrigues_np(pose_np.reshape(-1, 3)).reshape(b, 24, 3, 3)
        rel_transforms = _rigid_transform_np(rot_mats, joints0, model["parents"]).reshape(b, 24, 16)
        pose_feat_np = (rot_mats[:, 1:] - np.eye(3, dtype=np.float32)[None, None, :, :]).reshape(b, 207)

        transforms_gpu = from_numpy_gpu(rel_transforms, jt.float32)
        pose_feat_gpu = from_numpy_gpu(pose_feat_np, jt.float32)
        betas_gpu = from_numpy_gpu(betas_1_np.reshape(1, 10), jt.float32)
        trans_gpu = from_numpy_gpu(translation_np, jt.float32)

        body_shaped = model["v_template"].unsqueeze(0) + blend_shapes(betas_gpu, model["shapedirs"])
        body = _skin_mesh_gpu(body_shaped, model["posedirs"], model["lbs_weights"], pose_feat_gpu, transforms_gpu, trans_gpu)

        lbs = garment["lbs"]
        garment_shaped = lbs["v"].unsqueeze(0) + blend_shapes(betas_gpu, lbs["shapedirs"])
        initial = _skin_mesh_gpu(
            garment_shaped, lbs["posedirs"], lbs["lbs_weights"],
            pose_feat_gpu[:1], transforms_gpu[:1], trans_gpu[:1],
        )[0]

        pins = None
        if pin_indices is not None:
            pin_lbs = garment.get("_pin_lbs")
            if pin_lbs is None:
                p_v = lbs["v"][pin_indices]
                p_shape = lbs["shapedirs"][pin_indices]
                p_w = lbs["lbs_weights"][pin_indices]
                p_pose = lbs["posedirs"].reshape(207, -1, 3)[:, pin_indices].reshape(207, -1)
                jt.sync([p_v, p_shape, p_w, p_pose])
                pin_lbs = (p_v, p_shape, p_w, p_pose)
                garment["_pin_lbs"] = pin_lbs
            p_v, p_shape, p_w, p_pose = pin_lbs
            p_shaped = p_v.unsqueeze(0) + blend_shapes(betas_gpu, p_shape)
            pins = _skin_mesh_gpu(p_shaped, p_pose, p_w, pose_feat_gpu, transforms_gpu, trans_gpu)
            pins[0] = initial[pin_indices]
            jt.sync([body, initial, pins])
        else:
            jt.sync([body, initial])
        return body, model["faces"], initial, pins


def body_vertices(model_path: Path, pose, shape, translation, *, gender="female", device=None) -> tuple[jt.Var, jt.Var]:
    with jt.no_grad():
        model = _model(Path(model_path).resolve(), gender)
        betas = shape if isinstance(shape, jt.Var) else from_numpy_gpu(shape, jt.float32)
        pose_v = pose if isinstance(pose, jt.Var) else from_numpy_gpu(pose, jt.float32)
        trans_v = translation if isinstance(translation, jt.Var) else from_numpy_gpu(translation, jt.float32)
        batch_size = int(pose_v.shape[0])

        v_shaped = model["v_template"].unsqueeze(0) + blend_shapes(betas, model["shapedirs"])
        joints = vertices2joints(model["J_regressor"], v_shaped)
        rot_mats = batch_rodrigues(pose_v.reshape(-1, 3)).reshape(batch_size, 24, 3, 3)
        ident = jt.init.eye(3, dtype=jt.float32).reshape(1, 1, 3, 3)
        pose_feature = (rot_mats[:, 1:] - ident).reshape(batch_size, 207)
        pose_offsets = (pose_feature @ model["posedirs"]).reshape(batch_size, -1, 3)
        v_posed = v_shaped + pose_offsets
        _, transforms = batch_rigid_transform(rot_mats, joints, model["parents"])
        w = model["lbs_weights"].unsqueeze(0).broadcast((batch_size, *model["lbs_weights"].shape))
        t = jt.matmul(w, transforms.reshape(batch_size, 24, 16)).reshape(batch_size, -1, 4, 4)
        homogen = jt.concat([v_posed, jt.ones((batch_size, v_posed.shape[1], 1), dtype=jt.float32)], dim=-1)
        verts = jt.matmul(t, homogen.unsqueeze(-1))[:, :, :3, 0] + trans_v.unsqueeze(1)
        verts.sync(False)
        return verts, model["faces"]


def garment_vertices(model_path, garment, pose, betas, indices=None, *, gender="female", device=None) -> jt.Var:
    with jt.no_grad():
        model = _model(Path(model_path).resolve(), gender)
        pose_v = pose if isinstance(pose, jt.Var) else from_numpy_gpu(pose, jt.float32)
        betas_v = betas if isinstance(betas, jt.Var) else from_numpy_gpu(betas, jt.float32)
        batch_size = int(pose_v.shape[0])

        v_body = model["v_template"].unsqueeze(0) + blend_shapes(betas_v, model["shapedirs"])
        joints = vertices2joints(model["J_regressor"], v_body)
        rotations = batch_rodrigues(pose_v.reshape(-1, 3)).reshape(batch_size, 24, 3, 3)
        _, transforms = batch_rigid_transform(rotations, joints, model["parents"])

        v = garment["v"]
        shape = garment["shapedirs"]
        pose_basis = garment["posedirs"]
        weights = garment["lbs_weights"]
        if indices is not None:
            v = v[indices]
            shape = shape[indices]
            weights = weights[indices]
            pose_basis = pose_basis.reshape(207, -1, 3)[:, indices].reshape(207, -1)
        shaped = v.unsqueeze(0) + blend_shapes(betas_v, shape)
        ident = jt.init.eye(3, dtype=jt.float32).reshape(1, 1, 3, 3)
        offsets = ((rotations[:, 1:] - ident).reshape(batch_size, 207) @ pose_basis).reshape(batch_size, -1, 3)
        posed = shaped + offsets
        transform = jt.matmul(
            weights.unsqueeze(0).broadcast((batch_size, *weights.shape)),
            transforms.reshape(batch_size, 24, 16),
        ).reshape(batch_size, -1, 4, 4)
        homogeneous = jt.concat([posed, jt.ones((batch_size, posed.shape[1], 1), dtype=jt.float32)], dim=-1)
        out = jt.matmul(transform, homogeneous.unsqueeze(-1))[:, :, :3, 0]
        out.sync(False)
        return out


def _body_translation(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    shift = (target.min(0) + target.max(0) - source.min(0) - source.max(0)) / 2.0
    tree = cKDTree(target)
    for _ in range(30):
        _, indices = tree.query(source + shift)
        delta = np.median(target[indices] - source - shift, axis=0)
        shift += delta
        if np.linalg.norm(delta) < 1e-7:
            break
    return shift.astype(np.float32)


def smpl_weights(weights: np.ndarray) -> np.ndarray:
    result = np.zeros((len(weights), 24), dtype=np.float32)
    result[:, :22] = weights[:, :22]
    result[:, 15] += weights[:, 22:25].sum(1)
    result[:, 22] = weights[:, 25:40].sum(1)
    result[:, 23] = weights[:, 40:55].sum(1)
    return result / result.sum(1, keepdims=True)


def transfer_smplx(raw, canonical_root, model_path, clearance):
    with jt.no_grad():
        resolve_device()
        model = _model(Path(model_path).resolve(), raw["gender"])
        source = trimesh.load(Path(canonical_root) / f"smplx_{raw['gender']}.obj", process=False)
        source_body = np.asarray(source.vertices, dtype=np.float32)
        source_faces = np.asarray(source.faces, dtype=np.int64)
        target_body = to_numpy_gpu(model["v_template"])
        shift = _body_translation(source_body, target_body)
        template = np.asarray(raw["lbs"]["v"], dtype=np.float32) + shift

        source_query = BodyContactQuery(from_numpy_gpu(source_faces, jt.int64))
        target_query = BodyContactQuery(model["faces"])
        old = source_query.query(from_numpy_gpu(template, jt.float32), from_numpy_gpu(source_body + shift, jt.float32))
        target = target_query.query(from_numpy_gpu(template, jt.float32), model["v_template"])
        old_clear = np.maximum(to_numpy_gpu(old.clearance), clearance)
        fitted = to_numpy_gpu(target.points) + old_clear[:, None] * to_numpy_gpu(target.outward_normals)
        contact = target_query.query(from_numpy_gpu(fitted, jt.float32), model["v_template"])
        faces_np = to_numpy_gpu(model["faces"])
        indices = faces_np[to_numpy_gpu(contact.face_ids)]
        barycentric = to_numpy_gpu(contact.barycentric)[..., None, None]
        shapedirs_np = to_numpy_gpu(model["shapedirs"])
        shape = (shapedirs_np[indices] * barycentric).sum(1)
        body_pose = np.transpose(to_numpy_gpu(model["posedirs"]).reshape(207, -1, 3), (1, 2, 0))
        pose = np.transpose((body_pose[indices] * barycentric).sum(1), (2, 0, 1)).reshape(207, -1)
        weights = smpl_weights(np.asarray(raw["lbs"]["lbs_weights"], dtype=np.float32))
        rest = np.asarray(raw["rest_pos"], dtype=np.float32) + shift + fitted - template
        return {
            **raw,
            "rest_pos": rest,
            "model_type": "smpl",
            "lbs": {"v": fitted, "shapedirs": shape, "posedirs": pose, "lbs_weights": weights},
        }
