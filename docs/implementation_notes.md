# Implementation notes

## Mapping to the paper

| Paper | Code |
|---|---|
| Scaled dot-product attention (eq. 1) | `model.attention(q, k, v, mask)` |
| Multi-head attention, W_Q / W_K / W_V / W_O | `MultiHeadAttention.q_proj / k_proj / v_proj / out_proj`, `split` / `merge` |
| Decoder masking | `model.causal_mask` (`torch.triu(..., 1)`, True = may attend) |
| Add & Norm (post-LN) | `EncoderLayer` / `DecoderLayer`: `x = LayerNorm(x + Dropout(Sublayer(x)))` |
| Position-wise FFN | `FeedForward`: `Linear(512→2048) → ReLU → Linear(2048→512)` |
| Sinusoidal positional encoding | `PositionalEncoding` |
| Shared embeddings + pre-softmax projection, × √d_model | `Transformer.embed`, `F.linear(y, embed.weight)` |
| LR schedule (eq. 3), warmup 4000 | `training.lr_at` |
| Label smoothing 0.1 | `training.label_smoothed_loss` |
| Adam β = (0.9, 0.98), ε = 1e-9 | `scripts/train.py` |
| Residual dropout 0.1 (big En-De: 0.3) | `config.py` |
| Checkpoint averaging (base 5, big 20) | `checkpoint.average_checkpoints` |
| Beam 4, α = 0.6, max length = input + 50 | `decoding.beam_search` |

`attention(..., use_sdpa=True)` calls PyTorch's fused `scaled_dot_product_attention`, which uses
FlashAttention where it can. It computes the same function as the literal formula.
`tests/test_model.py` checks that the two paths agree.

## Differences from the paper

- **Tokenizer:** SentencePiece BPE with a 37k shared vocab, in place of tensor2tensor's subword
  encoder. The method and the vocab size are the same.
- **Hardware:** one GPU in place of 8. Gradient accumulation adds micro-batches together until each
  step has 25k target tokens, then divides by that count. That gives the same gradient as one big batch.
- **Checkpoint interval:** the paper saved every 10 minutes. Here that becomes every 1,400 steps
  (base) or 600 steps (big), which is about 10 minutes of the paper's training.
- **Attention dropout** is 0, because the paper text only describes residual and embedding dropout.
  Later tensor2tensor configs used 0.1. You can change it with `attn_dropout` in `config.py`.
- **Parameter count:** base has 63M parameters here, against 65M in the paper. The difference comes from the vocab size.
- **Precision:** BF16 autocast with FP32 master weights.
- **Data cleaning:** pairs that are empty, longer than 250 words, or have a length ratio above 2.5 are
  dropped (the usual Moses-style `clean-corpus`).

## Data format

`scripts/prepare_data.py` writes `{train,valid,test}.{en,de}.bin` (flat `uint16` token ids) and
`.idx.npy` (int64 offsets). Each sentence is a slice of the flat array. Source sequences get `</s>`
appended. Decoder input is `<s> y` and decoder target is `y </s>`.
Batches group sentences of similar length, and lengths are padded to a multiple of 8 for tensor cores.
