# transformer-nmt

A from-scratch PyTorch reproduction of **"Attention Is All You Need"** (Vaswani et al., 2017) on
WMT14 English→German. It is sized for a single RTX 5090, using BF16 and gradient accumulation to
match the paper's batch of about 25k tokens.

| Model | Params | Steps | Paper BLEU (newstest2014) | Est. time on one RTX 5090 |
|---|---|---|---|---|
| base | 63M | 100k | 27.3 | ~4–8 h |
| big | 214M | 300k | 28.4 | ~1.5–2.5 days |

The time estimates are explained in [docs/training_time.md](docs/training_time.md).

## Repository layout

```
transformer-nmt/
├── src/transformer_nmt/      # library code (importable package)
│   ├── config.py             #   base / big / tiny hyperparameters (paper Table 3)
│   ├── model.py              #   attention, multi-head attention, encoder, decoder, Transformer
│   ├── data.py               #   binarised parallel corpus + length-bucketed token batching
│   ├── training.py           #   warmup LR schedule (eq. 3), label-smoothed loss
│   ├── decoding.py           #   batched beam search with length penalty
│   ├── checkpoint.py         #   save / rotate / average / load checkpoints
│   ├── hub.py                #   optional backup to a private Hugging Face repo, with upload check
│   └── metrics.py            #   sacreBLEU and paper-style (compound-split) BLEU
├── scripts/                  # command-line entry points
│   ├── prepare_data.py       #   download WMT14, learn 37k shared BPE, binarise
│   ├── train.py              #   training loop (BF16, grad accumulation, resume, ETA logging)
│   ├── average_checkpoints.py
│   ├── translate.py          #   decode newstest2014 and score
│   ├── upload_to_hub.py      #   upload files to Hugging Face and verify them
│   └── run_base.sh           #   whole base pipeline, end to end (+ upload)
├── tests/                    # pytest unit tests (CPU, ~10 s)
├── docs/                     # write-ups: training time, implementation notes
├── pyproject.toml
└── requirements.txt
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # Blackwell needs CUDA ≥ 12.8
pip install -e ".[dev]"
pytest                                                                  # sanity check

python scripts/prepare_data.py --out data/wmt14_en_de                  # ~30–60 min, ~5 GB
python scripts/train.py --config base --data data/wmt14_en_de --save checkpoints/base --compile
python scripts/average_checkpoints.py --dir checkpoints/base --last 5
python scripts/translate.py --ckpt checkpoints/base/averaged.pt --data data/wmt14_en_de --out base.hyp.de
```

Or run all of it with `bash scripts/run_base.sh`. For the big model, use `--config big` and average with `--last 20`.

### Training tips
- Every log line shows tokens/s, peak memory and an **ETA to the last step**.
- If training stops, rerun the same command with `--resume`. It continues from the newest checkpoint.
- `--max-tokens` sets the micro-batch size in padded tokens. Accumulation always fills each step up to
  `tokens_per_step` (25k target tokens), so changing it only affects speed and memory, not the results.
  On 32 GB, base can probably use `--max-tokens 25000`. If you run out of memory, lower it.
- `--compile` turns on `torch.compile`, which is usually 10–30% faster after a short warm-up.

## Back up the model to Hugging Face (recommended on rented GPUs)

A rented instance's disk disappears when you destroy it, and big browser downloads can fail
without warning. If you give the scripts a Hugging Face token, they save your work to a
**private** model repo for you:

- **During training**, every 10,000 steps the newest checkpoint is uploaded to
  `checkpoints/latest.pt` (plus `train.log`). Uploads run in the background and never stop training.
- **At the end**, `run_base.sh` uploads `averaged.pt`, `spm.model`, `vocab_size.txt`, `bleu.txt`,
  `train.log` and the translations to `final/`, then checks that each file on the Hub has the same
  size (and SHA-256) as the local copy. It prints `UPLOAD VERIFIED` when everything matches.
- **If the instance dies**, rent a new one and run the same command again. With `--resume` and no
  local checkpoints, `train.py` downloads `checkpoints/latest.pt` and continues from it.

Without a token nothing changes: the scripts print that uploads are off and run as before.

### One-time setup (about 3 minutes)

1. Make a free account at <https://huggingface.co/join>.
2. Open <https://huggingface.co/settings/tokens>, click **Create new token**, choose the **Write**
   tab, give it any name, click **Create token**, and copy the token (it starts with `hf_`).
   Keep it secret, like a password.

### On the GPU instance (e.g. Vast.ai: open Jupyter, then **New → Terminal**)

```bash
git clone https://github.com/JackWang401/transformer-nmt.git
cd transformer-nmt
pip install -e ".[dev]"
hf auth login --token hf_PASTE_YOUR_TOKEN_HERE     # saved on this machine, also for new terminals
python scripts/upload_to_hub.py --check            # should print "[hub] OK: token works ..."
bash scripts/run_base.sh
```

The repo is `<your username>/transformer-nmt-base` unless you set `export HF_REPO=name` first.
`--hub-every N` on `train.py` changes how often checkpoints are backed up (`0` turns it off).

### Before you destroy the instance

1. Look for the `UPLOAD VERIFIED` box at the end of the output. If you see `UPLOAD FAILED` instead,
   **don't destroy the instance**: run the retry command it prints.
2. Open `https://huggingface.co/<your username>/transformer-nmt-base/tree/main/final` in your
   browser and check that `averaged.pt` is there (about 240 MB).

To upload anything by hand: `python scripts/upload_to_hub.py --prefix final/ path/to/file ...`

### Getting the model back later (on your laptop or a new instance)

```bash
pip install -U huggingface_hub
hf auth login --token hf_PASTE_YOUR_TOKEN_HERE
hf download <your username>/transformer-nmt-base --include "final/*" --local-dir transformer-nmt-base
```

## Evaluation

`translate.py` reports two scores:
- **sacreBLEU**, detokenized: today's standard. Expect about 26–27 for base.
- **Paper-style BLEU**, tokenized with compound splitting: the method behind the paper's 27.3 and 28.4.

## Further reading
- [docs/training_time.md](docs/training_time.md): how the training-time estimate was worked out.
- [docs/implementation_notes.md](docs/implementation_notes.md): how the code maps to the paper, and where it differs.
