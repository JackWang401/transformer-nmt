"""Model + training configs from "Attention Is All You Need" (Vaswani et al., 2017), Table 3.

base : 65M params, 100k steps  (paper: 12 h on 8x P100, BLEU 27.3 on newstest2014 En-De)
big  : 213M params, 300k steps (paper: 3.5 days on 8x P100, BLEU 28.4)
tiny : a toy config only for smoke tests on CPU.
"""
from dataclasses import dataclass, asdict


@dataclass
class Config:
    # ---- model ----
    d_model: int = 512
    d_ff: int = 2048
    n_heads: int = 8
    n_enc_layers: int = 6
    n_dec_layers: int = 6
    dropout: float = 0.1            # P_drop: on each sublayer output (before Add & Norm) and on emb + PE
    attn_dropout: float = 0.0       # the paper text only uses residual dropout; t2t later added 0.1 here
    max_len: int = 1024             # longest position the sinusoidal table covers
    vocab_size: int = 37000         # shared source/target BPE vocab (paper: ~37k)

    # ---- optimisation ----
    label_smoothing: float = 0.1
    warmup_steps: int = 4000
    lr_scale: float = 1.0           # lr = lr_scale * d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)
    adam_betas: tuple = (0.9, 0.98)
    adam_eps: float = 1e-9
    max_steps: int = 100_000
    tokens_per_step: int = 25_000   # paper: ~25k source AND ~25k target tokens per step
    max_tokens: int = 12_500        # per micro-batch (padded); accumulate until tokens_per_step is reached

    # ---- checkpoints ----
    # Paper: a checkpoint every 10 min; base averages the last 5, big the last 20.
    # 10 min on their hardware ~ 1400 steps (base) / ~600 steps (big).
    save_every: int = 1400
    avg_last: int = 5
    keep_last: int = 30


def get_config(name: str) -> Config:
    if name == "base":
        return Config()
    if name == "big":
        return Config(d_model=1024, d_ff=4096, n_heads=16, dropout=0.3,
                      max_steps=300_000, max_tokens=8_192, save_every=600, avg_last=20)
    if name == "tiny":
        return Config(d_model=64, d_ff=128, n_heads=4, n_enc_layers=2, n_dec_layers=2,
                      vocab_size=1000, warmup_steps=100, lr_scale=2.0, max_steps=600,
                      tokens_per_step=2000, max_tokens=1000, save_every=100, avg_last=3, keep_last=6)
    raise ValueError(f"unknown config {name!r} (base | big | tiny)")


def config_to_dict(cfg: Config) -> dict:
    return asdict(cfg)
