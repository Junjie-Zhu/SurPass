"""Small runtime helpers; checkpoints contain the complete generative recipe."""

import copy
import os
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_device(requested="auto"):
    world_size, rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0"))
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if world_size > 1:
        if device.type == "cuda":
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            torch.cuda.set_device(device)
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    return device, rank, world_size


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def prepare_output_dir(config, rank=0, world_size=1):
    """One UTC timestamp per fresh trial; all ranks and resumed jobs share a path."""
    result = [None]
    if rank == 0:
        if config.get('resume'):
            output = Path(config.resume).resolve().parent
        else:
            output = Path(config.output_dir).expanduser()
            if config.get('timestamp_output', True):
                stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
                output = output.with_name(f'{output.name}_{stamp}')
        output.mkdir(parents=True, exist_ok=bool(config.get('resume')) or not config.get('timestamp_output', True))
        result[0] = str(output.resolve())
    if world_size > 1:
        dist.broadcast_object_list(result, src=0)
    config.output_dir = result[0]
    return Path(result[0])


class EMA:
    def __init__(self, model, decay):
        if not 0 <= decay < 1:
            raise ValueError("EMA decay must be in [0,1)")
        self.decay = decay
        self.model = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for ema, current in zip(self.model.parameters(), model.parameters()):
            ema.lerp_(current.detach(), 1 - self.decay)
        for ema, current in zip(self.model.buffers(), model.buffers()):
            ema.copy_(current)


def atomic_save(payload, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def rng_state():
    return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "numpy": np.random.get_state(), "python": random.getstate()}


def restore_rng(state):
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
