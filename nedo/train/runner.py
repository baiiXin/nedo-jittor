from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import jittor as jt
import numpy as np

from ..config import inference_weights, load_checkpoint, resolve_device, save_checkpoint
from ..nn.network import LearnedOptimizer
from ..ops import as_var, scalar_var, to_numpy
from .batch import TrainingBatch
from .pool import EpisodePool


def learning_rate(config, step: int) -> float:
    nodes = config.lr_schedule
    for left, right in zip(nodes, nodes[1:]):
        if step <= right["step"]:
            span = right["step"] - left["step"]
            fraction = 1.0 if span <= 0 else max(0.0, (step - left["step"]) / span)
            if right["interpolation"] == "cosine":
                fraction = 0.5 * (1 - math.cos(math.pi * fraction))
            return left["rate"] + fraction * (right["rate"] - left["rate"])
    return nodes[-1]["rate"]


def contact_scale(config, step: int) -> float:
    duration = config.train.contact_ramp_steps
    fraction = min(max(step, 0) / duration, 1.0) if duration else 1.0
    return config.train.contact_scale_start + fraction * (1 - config.train.contact_scale_start)


def _newton_schulz5_batched(x: jt.Var, steps: int = 5, eps: float = 1e-7) -> jt.Var:
    a, b, c = 3.4445, -4.7750, 2.0315
    x = x.float32()
    norm = jt.sqrt((x * x).sum(dims=(1, 2), keepdims=True)) + eps
    x = x / norm
    for _ in range(steps):
        ax = jt.matmul(x, x.transpose(0, 2, 1))
        bx = b * ax + c * jt.matmul(ax, ax)
        x = a * x + jt.matmul(bx, x)
    return x


class MuonOptimizer:

    def __init__(self, params: list[jt.Var], lr: float, weight_decay: float = 0.0,
                 momentum: float = 0.95, nesterov: bool = True, ns_steps: int = 5):
        self.params = params
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.momentum = float(momentum)
        self.nesterov = nesterov
        self.ns_steps = ns_steps
        self.buffers = [jt.zeros_like(p) for p in params]
        self._rms_scales = [0.2 * math.sqrt(max(int(p.shape[0]), int(p.shape[1]))) for p in params]
        groups: dict[tuple[int, int], list[tuple[int, bool]]] = {}
        for idx, p in enumerate(params):
            r, c = int(p.shape[0]), int(p.shape[1])
            transposed = r > c
            key = (c, r) if transposed else (r, c)
            groups.setdefault(key, []).append((idx, transposed))
        self._groups = list(groups.values())

    def step_with_grads(self, grads: list[jt.Var], *, grad_scale: float = 1.0):
        with jt.no_grad():
            m = self.momentum
            gs_v = scalar_var(float(grad_scale))
            u_list = []
            for i, g in enumerate(grads):
                gs = g.float32() * gs_v
                buf = m * self.buffers[i] + (1.0 - m) * gs
                self.buffers[i] = buf
                u = (1.0 - m) * gs + m * buf if self.nesterov else buf
                u_list.append(u)

            out_orths: list[jt.Var | None] = [None] * len(self.params)
            for entries in self._groups:
                mats = [
                    u_list[idx].transpose(1, 0) if transposed else u_list[idx]
                    for idx, transposed in entries
                ]
                stacked = jt.stack(mats, dim=0)
                orth = _newton_schulz5_batched(stacked, steps=self.ns_steps)
                for pos, (idx, transposed) in enumerate(entries):
                    mat = orth[pos]
                    out_orths[idx] = mat.transpose(1, 0) if transposed else mat

            new_params = []
            decay_v = scalar_var(1.0 - self.lr * self.weight_decay)
            for p, orth, rms_scale in zip(self.params, out_orths, self._rms_scales):
                step_v = scalar_var(self.lr * float(rms_scale))
                new_params.append((p * decay_v - step_v * orth).detach())
            jt.sync(new_params + self.buffers)
        for p, np_var in zip(self.params, new_params):
            p.update(np_var)
            p.start_grad()

    def state_dict(self):
        return {"buffers": [to_numpy(b) for b in self.buffers]}

    def load_state_dict(self, state):
        for i, arr in enumerate(state["buffers"]):
            self.buffers[i] = as_var(arr, jt.float32)


class AdamWOptimizer:

    def __init__(self, params: list[jt.Var], lr: float, weight_decay: float = 0.0,
                 betas=(0.9, 0.999), eps: float = 1e-8):
        self.params = params
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.step_count = 0
        self.m = [jt.zeros_like(p) for p in params]
        self.v = [jt.zeros_like(p) for p in params]

    def step_with_grads(self, grads: list[jt.Var], *, grad_scale: float = 1.0):
        with jt.no_grad():
            self.step_count += 1
            gs_v = scalar_var(float(grad_scale))
            inv_bc1_v = scalar_var(1.0 / (1.0 - self.beta1 ** self.step_count))
            inv_bc2_v = scalar_var(1.0 / (1.0 - self.beta2 ** self.step_count))
            decay_v = scalar_var(1.0 - self.lr * self.weight_decay)
            lr_v = scalar_var(self.lr)
            new_params = []
            for i, (p, g) in enumerate(zip(self.params, grads)):
                gs = g.float32() * gs_v
                mi = self.beta1 * self.m[i] + (1.0 - self.beta1) * gs
                vi = self.beta2 * self.v[i] + (1.0 - self.beta2) * (gs * gs)
                self.m[i] = mi
                self.v[i] = vi
                m_hat = mi * inv_bc1_v
                v_hat = vi * inv_bc2_v
                new_params.append((p * decay_v - lr_v * m_hat / (jt.sqrt(v_hat) + self.eps)).detach())
            jt.sync(new_params + self.m + self.v)
        for p, np_var in zip(self.params, new_params):
            p.update(np_var)
            p.start_grad()

    def state_dict(self):
        return {
            "step_count": self.step_count,
            "m": [to_numpy(x) for x in self.m],
            "v": [to_numpy(x) for x in self.v],
        }

    def load_state_dict(self, state):
        self.step_count = int(state["step_count"])
        for i, arr in enumerate(state["m"]):
            self.m[i] = as_var(arr, jt.float32)
        for i, arr in enumerate(state["v"]):
            self.v[i] = as_var(arr, jt.float32)


def build_optimizers(network, config):
    rate = learning_rate(config, 0)
    matrix_idx = []
    other_idx = []
    output_ids = {id(p) for head in (network.direction_head, network.scale_head)
                  for p in head[-1].parameters()}
    params = list(network.parameters())
    for i, parameter in enumerate(params):
        if config.optimizer == "muon" and parameter.ndim == 2 and id(parameter) not in output_ids:
            matrix_idx.append(i)
        else:
            other_idx.append(i)
    optimizers = {
        "adamw": (AdamWOptimizer([params[i] for i in other_idx], lr=rate, weight_decay=config.weight_decay), other_idx),
    }
    if matrix_idx:
        optimizers["muon"] = (
            MuonOptimizer([params[i] for i in matrix_idx], lr=rate, weight_decay=config.weight_decay),
            matrix_idx,
        )
    return optimizers


def train(config, output, *, resume=None, steps=None, device=None, backend=None):
    if config.solver.dat:
        raise ValueError("DAT is only supported for inference")
    if not 1 <= config.train.batch_size <= config.train.pool_size:
        raise ValueError(f"batch_size ({config.train.batch_size}) must lie in [1, pool_size={config.train.pool_size}]")

    resolved = resolve_device(device, backend)
    total_steps = config.train.steps if steps is None else steps
    if type(total_steps) is not int or total_steps < 1:
        raise ValueError("training steps must be a positive integer")
    jt.set_global_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    network = LearnedOptimizer(**asdict(config.network))
    network.train()
    optimizers = build_optimizers(network, config.train)

    start = 0
    saved = None
    if resume is not None:
        checkpoint = load_checkpoint(resume)
        network.load_state_dict(checkpoint["network"])
        for name, (optimizer, _) in optimizers.items():
            optimizer.load_state_dict(checkpoint["optimizers"][name])
        start = checkpoint["step"]
        saved = checkpoint["pool"]
        rng.bit_generator.state = checkpoint["sampler_rng"]
    if start >= total_steps:
        raise ValueError(f"requested total steps ({total_steps}) must exceed checkpoint step ({start})")

    pool = EpisodePool(config, network, resolved, rng, saved=saved, step=start)
    batch = TrainingBatch(network)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    start_event = {
        "event": "start",
        "device": str(resolved),
        "sequences": len(pool.dataset),
        "parameters": sum(int(p.numel()) for p in network.parameters()),
        "step": start,
    }
    print(json.dumps(start_event), flush=True)

    for step in range(start + 1, total_steps + 1):
        log_step = step == 1 or step % config.train.log_every == 0 or step == total_steps
        scale = contact_scale(config, step)
        rate = learning_rate(config.train, step)
        for opt, _ in optimizers.values():
            opt.lr = rate

        selected = rng.permutation(len(pool.episodes))[:config.train.batch_size].tolist()
        completed, losses, finite, grads = batch.iterate_and_backward(
            pool.episodes, selected,
            body_stiffness=config.physics.body_contact_stiffness * scale,
            cloth_stiffness=config.physics.cloth_contact_stiffness * scale,
        )
        accepted = {index for index, _ in completed}
        for index in selected:
            if index not in accepted:
                pool.reset(index, step)

        if completed and finite:
            # Average after backward because NormalizeBackward cancels loss scaling; rejected samples contribute zero.
            grad_scale = 1.0 / float(len(selected))
            for opt, idxs in optimizers.values():
                opt.step_with_grads([grads[i] for i in idxs], grad_scale=grad_scale)
            pool.accept_many(completed, step)
        elif not finite:
            for index, _ in completed:
                pool.reset(index, step)
        pool.prepare_pending()

        if log_step:
            values = to_numpy(losses).tolist() if losses is not None else []
            record = {
                "step": step,
                "loss": sum(values) / len(values) if values else None,
                "accepted": len(completed) if finite else 0,
                "learning_rate": rate,
                "contact_scale": scale,
                "resets": pool.resets,
                "seconds": time.monotonic() - started,
            }
            line = json.dumps(record)
            print(line, flush=True)
            with (output / "train.jsonl").open("a") as handle:
                handle.write(line + "\n")

        if step % config.train.save_every == 0 or step == total_steps:
            payload = {
                "config": config.to_dict(),
                "step": step,
                "network": {k: to_numpy(v) for k, v in network.state_dict().items()},
                "optimizers": {name: opt.state_dict() for name, (opt, _) in optimizers.items()},
                "pool": pool.checkpoint(),
                "sampler_rng": rng.bit_generator.state,
            }
            save_checkpoint(output / "checkpoint.pt", payload)
            save_checkpoint(output / f"weights_{step:06d}.pt", inference_weights(payload))
    return output / "checkpoint.pt"
