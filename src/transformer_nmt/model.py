"""Transformer (Vaswani et al., 2017) from scratch in PyTorch.

Naming follows the attention notes (transformer_attention_note.md):
  q_proj / k_proj / v_proj / out_proj  = W_Q, W_K, W_V, W_O  (each d_model x d_model,
  i.e. the 8 heads' 512x64 matrices side by side -- "Route A": one big matmul, then split).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD, UNK, BOS, EOS = 0, 1, 2, 3


def causal_mask(T: int, device=None) -> torch.Tensor:
    """(T, T) bool, True = may attend. Future positions (strict upper triangle) are blocked."""
    fut = torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), 1)
    return ~fut


def attention(q, k, v, mask=None, is_causal=False, dropout_p=0.0, use_sdpa=True):
    """softmax(Q K^T / sqrt(d_k)) V.

    q: (B, h, Tq, d_k)  k, v: (B, h, Tk, d_k)
    mask: bool, broadcastable to (B, h, Tq, Tk), True = may attend.
    use_sdpa=True calls PyTorch's fused kernel (FlashAttention / memory-efficient); it computes
    exactly the formula below, just faster. use_sdpa=False runs the formula literally.
    """
    if use_sdpa:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p,
                                              is_causal=is_causal and mask is None)
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)          # (B, h, Tq, Tk)
    if is_causal:
        cm = causal_mask(q.size(-2), q.device)
        mask = cm if mask is None else (mask & cm)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    attn = scores.softmax(dim=-1)
    if dropout_p > 0:
        attn = F.dropout(attn, p=dropout_p)
    return attn @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, attn_dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.d_k = n_heads, d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = attn_dropout
        self.use_sdpa = True

    def split(self, x):                     # (B, T, d_model) -> (B, h, T, d_k)
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.d_k).transpose(1, 2)

    def merge(self, x):                     # (B, h, T, d_k) -> (B, T, d_model)  (concat heads)
        B, _, T, _ = x.shape
        return x.transpose(1, 2).reshape(B, T, self.h * self.d_k)

    def forward(self, x_q, x_kv, mask=None, is_causal=False):
        q = self.split(self.q_proj(x_q))
        k = self.split(self.k_proj(x_kv))
        v = self.split(self.v_proj(x_kv))
        p = self.attn_dropout if self.training else 0.0
        z = attention(q, k, v, mask=mask, is_causal=is_causal, dropout_p=p, use_sdpa=self.use_sdpa)
        return self.out_proj(self.merge(z))


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(d_model, d_ff), nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))


class EncoderLayer(nn.Module):
    """self-attn -> Add & Norm -> FFN -> Add & Norm   (post-LN, as in the paper)"""

    def __init__(self, cfg):
        super().__init__()
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.attn_dropout)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff)
        self.norm1, self.norm2 = nn.LayerNorm(cfg.d_model), nn.LayerNorm(cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, src_mask):
        x = self.norm1(x + self.drop(self.self_attn(x, x, mask=src_mask)))
        x = self.norm2(x + self.drop(self.ffn(x)))
        return x


class DecoderLayer(nn.Module):
    """masked self-attn -> Add & Norm -> cross-attn -> Add & Norm -> FFN -> Add & Norm"""

    def __init__(self, cfg):
        super().__init__()
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.attn_dropout)
        self.cross_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.attn_dropout)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff)
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(cfg.d_model) for _ in range(3))
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, y, memory, src_mask):
        # Target padding sits only at the END of each row, so the causal mask alone already keeps
        # every real token from seeing a pad; padded positions are ignored by the loss.
        y = self.norm1(y + self.drop(self.self_attn(y, y, is_causal=True)))
        y = self.norm2(y + self.drop(self.cross_attn(y, memory, mask=src_mask)))   # Q: draft, K/V: memory
        y = self.norm3(y + self.drop(self.ffn(y)))
        return y


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):                   # x: (B, T, d)
        return x + self.pe[: x.size(1)]


class Transformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        # One embedding matrix shared by encoder input, decoder input and the pre-softmax linear
        # (paper sec. 3.4, shared BPE vocab), scaled by sqrt(d_model).
        self.embed = nn.Embedding(cfg.vocab_size, d, padding_idx=PAD)
        self.pos = PositionalEncoding(d, cfg.max_len)
        self.drop = nn.Dropout(cfg.dropout)
        self.encoder = nn.ModuleList(EncoderLayer(cfg) for _ in range(cfg.n_enc_layers))
        self.decoder = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.n_dec_layers))
        self._reset_parameters()

    def _reset_parameters(self):
        for name, p in self.named_parameters():
            if p.dim() > 1 and "embed" not in name:
                nn.init.xavier_uniform_(p)
            elif name.endswith(".bias"):
                nn.init.zeros_(p)
        nn.init.normal_(self.embed.weight, mean=0.0, std=self.cfg.d_model ** -0.5)
        with torch.no_grad():
            self.embed.weight[PAD].zero_()

    def set_use_sdpa(self, flag: bool):
        for m in self.modules():
            if isinstance(m, MultiHeadAttention):
                m.use_sdpa = flag

    @staticmethod
    def make_src_mask(src):                 # (B, S) -> (B, 1, 1, S) bool, True = real token
        return (src != PAD)[:, None, None, :]

    def _embed(self, tokens):
        return self.drop(self.pos(self.embed(tokens) * math.sqrt(self.cfg.d_model)))

    def encode(self, src, src_mask):
        x = self._embed(src)
        for layer in self.encoder:
            x = layer(x, src_mask)
        return x                            # memory: (B, S, d)

    def decode(self, tgt_in, memory, src_mask):
        y = self._embed(tgt_in)
        for layer in self.decoder:
            y = layer(y, memory, src_mask)
        return F.linear(y, self.embed.weight)   # logits (B, T, V), tied weights

    def forward(self, src, tgt_in):
        src_mask = self.make_src_mask(src)
        return self.decode(tgt_in, self.encode(src, src_mask), src_mask)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
