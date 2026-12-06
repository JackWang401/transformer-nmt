import torch

from transformer_nmt.config import get_config
from transformer_nmt.model import PAD, Transformer, causal_mask, count_params


def test_param_counts_match_paper():
    # Paper Table 3: base 65M, big 213M (exact count depends on the BPE vocab size).
    assert 60e6 < count_params(Transformer(get_config("base"))) < 67e6
    assert 205e6 < count_params(Transformer(get_config("big"))) < 220e6


def test_causal_mask_is_lower_triangular():
    m = causal_mask(4)
    assert m.tolist() == [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]]


def test_fused_attention_matches_literal_formula(tiny_model):
    src = torch.randint(4, 1000, (3, 9)); src[0, 6:] = PAD
    tgt = torch.randint(4, 1000, (3, 7))
    fused = tiny_model(src, tgt)
    tiny_model.set_use_sdpa(False)
    literal = tiny_model(src, tgt)
    assert torch.allclose(fused, literal, atol=1e-4)


def test_decoder_cannot_see_the_future(tiny_model):
    src = torch.randint(4, 1000, (2, 8))
    tgt = torch.randint(4, 1000, (2, 6))
    changed = tgt.clone(); changed[:, 4] = 7
    assert torch.allclose(tiny_model(src, tgt)[:, :4], tiny_model(src, changed)[:, :4], atol=1e-5)


def test_source_padding_is_ignored(tiny_model):
    src = torch.randint(4, 1000, (1, 5))
    padded = torch.cat([src, torch.full((1, 3), PAD)], 1)
    tgt = torch.randint(4, 1000, (1, 4))
    assert torch.allclose(tiny_model(src, tgt), tiny_model(padded, tgt), atol=1e-5)
