"""Saving, rotating, averaging and loading checkpoints."""
import glob
import os

import torch

from transformer_nmt.config import Config, config_to_dict
from transformer_nmt.model import Transformer

PATTERN = "checkpoint_step*.pt"


def list_checkpoints(save_dir):
    return sorted(glob.glob(os.path.join(save_dir, PATTERN)))


def checkpoint_path(save_dir, step):
    return os.path.join(save_dir, f"checkpoint_step{step:07d}.pt")


def save_checkpoint(path, model, optimizer, step, epoch, cfg, extra=None):
    raw = getattr(model, "_orig_mod", model)          # unwrap torch.compile
    tmp = path + ".tmp"
    torch.save({"model": raw.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                "epoch": epoch, "config": config_to_dict(cfg), "extra": extra or {}}, tmp)
    os.replace(tmp, path)                             # atomic: never leaves a half-written file


def prune_checkpoints(save_dir, keep):
    for p in list_checkpoints(save_dir)[:-keep]:
        os.remove(p)


def average_checkpoints(paths):
    """Element-wise mean of the model weights (paper sec. 6.1: base = last 5, big = last 20)."""
    avg, first = None, None
    for p in paths:
        sd = torch.load(p, map_location="cpu")
        if first is None:
            first = sd
            avg = {k: v.clone().double() for k, v in sd["model"].items()}
        else:
            for k in avg:
                avg[k] += sd["model"][k].double()
    model = {k: (v / len(paths)).to(first["model"][k].dtype) for k, v in avg.items()}
    return {"model": model, "step": first["step"], "config": first["config"],
            "averaged": [os.path.basename(p) for p in paths]}


def config_from_dict(d) -> Config:
    return Config(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()})


def load_model(path, device="cpu") -> Transformer:
    ck = torch.load(path, map_location="cpu")
    model = Transformer(config_from_dict(ck["config"]))
    model.load_state_dict(ck["model"])
    return model.to(device).eval()
