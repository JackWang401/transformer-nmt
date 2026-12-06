"""Optimisation pieces from the paper: the warmup learning-rate schedule and the label-smoothed loss."""
import torch
import torch.nn.functional as F

from transformer_nmt.config import Config
from transformer_nmt.model import PAD


def lr_at(step: int, cfg: Config) -> float:
    """lrate = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)   (paper eq. 3)"""
    step = max(step, 1)
    return cfg.lr_scale * cfg.d_model ** -0.5 * min(step ** -0.5, step * cfg.warmup_steps ** -1.5)


def label_smoothed_loss(logits, target, smoothing):
    """Summed label-smoothed cross entropy over non-pad tokens, plus the plain NLL sum (for perplexity)."""
    logits = logits.float().view(-1, logits.size(-1))
    target = target.view(-1)
    loss = F.cross_entropy(logits, target, ignore_index=PAD, label_smoothing=smoothing, reduction="sum")
    with torch.no_grad():
        nll = F.cross_entropy(logits, target, ignore_index=PAD, reduction="sum")
    return loss, nll
