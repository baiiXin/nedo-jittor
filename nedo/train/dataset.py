from dataclasses import dataclass
import math
from pathlib import Path

import jittor as jt
import numpy as np

from ..config import load_checkpoint
from ..cuda_ops import from_numpy_gpu
from .smpl import body_vertices, garment_vertices, sample_body_and_garment


def resample(pose: np.ndarray, translation: np.ndarray, factor: int) -> tuple[np.ndarray, np.ndarray]:
    """SLERP-resample SMPL axis-angle poses and linearly interpolate translations."""
    if factor == 1 or len(pose) < 2:
        return pose, translation

    joints = pose.reshape(-1, 24, 3).astype(np.float32)
    half_angle = np.linalg.norm(joints, axis=-1, keepdims=True) / 2.0
    imaginary = 0.5 * np.sinc(half_angle / np.pi) * joints
    rotations = np.concatenate((np.cos(half_angle), imaginary), axis=-1)
    first, second = rotations[:-1], rotations[1:]
    second = np.where(np.sum(first * second, axis=-1, keepdims=True) < 0, -second, second)

    angle = 2.0 * np.arctan2(
        np.linalg.norm(first - second, axis=-1, keepdims=True),
        np.linalg.norm(first + second, axis=-1, keepdims=True),
    )
    offsets = np.arange(factor, dtype=np.float32)
    fraction = (offsets / factor)[:, None, None]
    angle_pi = angle[:, None] / np.pi
    left = (1.0 - fraction) * np.sinc((1.0 - fraction) * angle_pi)
    right = fraction * np.sinc(fraction * angle_pi)
    raw_rot = left * first[:, None] + right * second[:, None]
    rotation = raw_rot / np.maximum(np.linalg.norm(raw_rot, axis=-1, keepdims=True), 1e-12)
    rotation = np.where(rotation[..., :1] < 0, -rotation, rotation)

    imag = rotation[..., 1:]
    half_ang = np.arctan2(np.linalg.norm(imag, axis=-1, keepdims=True), rotation[..., :1])
    blended = (2.0 * imag / np.sinc(half_ang / np.pi)).reshape(-1, 72)
    output = np.concatenate((blended, pose[-1:]), axis=0).astype(np.float32)
    output[::factor] = pose

    weight = (offsets / factor)[:, None]
    positions = translation[:-1, None] + weight * (translation[1:, None] - translation[:-1, None])
    return output, np.concatenate((positions.reshape(-1, 3), translation[-1:]), axis=0).astype(np.float32)


@dataclass(frozen=True)
class Sequence:
    rest: jt.Var
    faces: jt.Var
    initial_positions: jt.Var
    body_frames: jt.Var
    body_faces: jt.Var
    pin_mask: jt.Var
    pin_frames: jt.Var | None
    dt: float
    garment: str = ""

    @property
    def num_steps(self) -> int:
        return int(self.body_frames.shape[0]) - 1

    def body_at(self, step: int) -> jt.Var:
        out = self.body_frames[step]
        out.sync(False)
        return out

    def pins_at(self, step: int) -> jt.Var | None:
        if self.pin_frames is None:
            return None
        out = self.pin_frames[step]
        out.sync(False)
        return out


def _as_np(val):
    if isinstance(val, jt.Var):
        return val.numpy()
    return np.asarray(val)


class GarmentDataset:
    def __init__(self, config, *, device=None):
        self.config = config
        self.device = device
        self.garments = {}
        for name in config.hood_garments:
            self.garments[name] = load_checkpoint(Path(config.hood_root) / "nedo_garments" / f"{name}.pt")
        for name in config.ccraft_garments:
            self.garments["ccraft/" + name] = load_checkpoint(Path(config.ccraft_root) / "nedo_garments" / f"{name}.pt")
        self._pin_info = {}
        for name, garment in self.garments.items():
            node_type = _as_np(garment["node_type"]).reshape(-1)
            pinned_np = node_type == 3
            has_pins = bool(np.any(pinned_np))
            indices_np = np.flatnonzero(pinned_np).astype(np.int64) if has_pins else None
            garment["rest_pos"] = from_numpy_gpu(_as_np(garment["rest_pos"]), jt.float32)
            garment["faces"] = from_numpy_gpu(_as_np(garment["faces"]), jt.int64)
            garment["node_type"] = from_numpy_gpu(node_type, jt.int64)
            garment["lbs"] = {k: from_numpy_gpu(_as_np(v), jt.float32) for k, v in garment["lbs"].items()}
            pinned = from_numpy_gpu(pinned_np, jt.bool)
            indices = from_numpy_gpu(indices_np, jt.int64) if indices_np is not None else None
            self._pin_info[name] = (pinned, has_pins, indices)
        self.names = list(self.garments)
        self.paths = sorted(Path(config.motion_root).glob("*.npz"))
        if not self.paths:
            raise FileNotFoundError("motion cache is empty; run prepare_data.py first")
        self.motions = []
        for path in self.paths:
            with np.load(path, allow_pickle=False) as raw:
                self.motions.append((raw["pose"].astype(np.float32).copy(), raw["translation"].astype(np.float32).copy()))
        self.queue = []

    def __len__(self):
        return len(self.paths)

    def sample(self, rng: np.random.Generator, *, steps: int, factor: int) -> Sequence:
        if not self.queue:
            self.queue = rng.permutation(len(self.paths)).tolist()
        index = self.queue.pop()
        name = self.names[int(rng.integers(len(self.garments)))]
        low, high = self.config.body_shape_range
        betas = rng.uniform(low, high, size=(1, 10)).astype(np.float32)

        pose, translation = self.motions[index]
        steps = min(steps, (len(pose) - 1) * factor)
        intervals = math.ceil(steps / factor)
        maximum = len(pose) - 1 - intervals
        # Skip frame 0 (initial T-pose) when the clip is long enough to sample interior windows.
        start = 0 if maximum == 0 else 1 + int(rng.integers(maximum))
        section = slice(start, start + intervals + 1)
        pose, translation = resample(pose[section], translation[section], factor)
        pose = pose[:steps + 1]
        translation = translation[:steps + 1]

        garment = self.garments[name]
        gender = garment["gender"]
        pinned, has_pins, indices = self._pin_info[name]
        body, body_faces, initial, pins = sample_body_and_garment(
            Path(self.config.smpl_root),
            garment,
            pose,
            betas,
            translation,
            indices if has_pins else None,
            gender=gender,
        )
        return Sequence(garment["rest_pos"], garment["faces"], initial, body, body_faces,
                        pinned, pins, 1 / (30 * factor), name)
