# Training time on one RTX 5090

> **These are estimates, not measurements.** The ETA printed by `scripts/train.py` after a few
> hundred steps is the real number for your machine.

| | Paper hardware | One RTX 5090, BF16 (estimate) |
|---|---|---|
| base, 100k steps | 12 h on 8× P100 | **~4–8 h** (most likely ~5–6 h) |
| big, 300k steps | 3.5 days on 8× P100 | **~1.5–2.5 days** |
| data preparation | – | ~30–60 min, once |
| beam search, newstest2014 | – | a few minutes |

## Compute per step

Each optimizer step covers about 25k source and 25k target tokens. For base:

| Component | Weights | Tokens it sees |
|---|---|---|
| Encoder (6 layers) | ~19M | source |
| Decoder (6 layers) | ~25M | target |
| Output projection (tied to the embeddings) | ~19M | target |

Training costs about 6 FLOP per weight per token (forward plus backward), so one step is about
6 × 25k × 63M ≈ **9.5 TFLOP**, and 100k steps come to about **1e18 FLOP**. Big is about 3.4× larger
per step and runs 3× as many steps, so it needs roughly 10× the compute of base.

## Throughput

- The RTX 5090's dense BF16 tensor-core peak is about 209 TFLOPS.
- A model this small rarely gets near that. Its matrices are only 512 wide, the sentences are short
  (about 30 tokens), the softmax runs over 37k words, and LayerNorm and dropout add overhead.
  Expect **25–45% of peak**, about 50–95 TFLOPS of real throughput.
- 1e18 FLOP ÷ (50–95 TFLOPS) ≈ **3–5.5 h** of pure compute for base. With data loading, validation
  and checkpointing added, that becomes about 4–8 h.

## Cross-check against the paper

8 P100s in FP32 have a combined peak of about 75–85 TFLOPS. Doing 1e18 FLOP in 12 h means about
23 TFLOPS of real throughput, roughly 30% of peak. So one 5090 is about 2–2.5× the paper's whole
8-GPU setup, which again points to about 5–6 h for base.

## Why not FP8?

The paper trained in full precision, and BF16 is the closest stable match. FP8 (for example NVIDIA
Transformer Engine) might save another 20–30%, but it changes the numerics, so this repo leaves it out.
