import torch

from transformer_nmt.config import get_config
from transformer_nmt.decoding import beam_search
from transformer_nmt.model import EOS, PAD
from transformer_nmt.training import label_smoothed_loss, lr_at


def test_lr_schedule_peaks_at_warmup():
    cfg = get_config("base")
    peak = lr_at(cfg.warmup_steps, cfg)
    assert abs(peak - 512 ** -0.5 * 4000 ** -0.5) < 1e-12
    assert lr_at(cfg.warmup_steps // 2, cfg) < peak > lr_at(cfg.warmup_steps * 2, cfg)


def test_loss_ignores_padding():
    logits = torch.randn(2, 3, 10)
    target = torch.tensor([[5, 6, PAD], [7, PAD, PAD]])
    _, nll = label_smoothed_loss(logits, target, 0.1)
    ref = torch.nn.functional.cross_entropy(logits.view(-1, 10), target.view(-1),
                                            ignore_index=PAD, reduction="sum")
    assert torch.allclose(nll, ref)


def test_beam_search_returns_one_hypothesis_per_sentence(tiny_model):
    src = torch.tensor([[10, 11, 12, EOS], [13, 14, EOS, PAD]])
    out = beam_search(tiny_model, src, beam=4, alpha=0.6, max_extra=5)
    assert len(out) == 2
    assert all(len(h) <= 4 + 5 and EOS not in h for h in out)
