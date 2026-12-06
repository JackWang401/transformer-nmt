"""Train the Transformer on WMT14 En-De.

  python scripts/train.py --config base --data data/wmt14_en_de --save checkpoints/base
  python scripts/train.py --config base --data data/wmt14_en_de --save checkpoints/base --resume

One optimizer step = ~25k target tokens (paper: ~25k src + ~25k tgt tokens per batch over 8 GPUs).
On one GPU we reach that with gradient accumulation: micro-batches of --max-tokens are summed until
--tokens-per-step target tokens are collected, then the summed loss is divided by that token count,
which gives the same gradient as one big batch.
"""
import argparse
import json
import math
import os
import time

import torch

from transformer_nmt.checkpoint import (checkpoint_path, list_checkpoints, prune_checkpoints,
                                       save_checkpoint)
from transformer_nmt.config import config_to_dict, get_config
from transformer_nmt.data import ParallelData
from transformer_nmt.hub import (BackgroundUploader, download_file, ensure_repo, hub_status,
                                 resolve_repo)
from transformer_nmt.model import PAD, Transformer, count_params
from transformer_nmt.training import label_smoothed_loss, lr_at


@torch.no_grad()
def evaluate(model, data, args, device, amp_dtype):
    model.eval()
    tot_nll, tot_tok = 0.0, 0
    for idx in data.batches(args.max_tokens, shuffle=False):
        src, tgt_in, tgt_out = (t.to(device, non_blocking=True) for t in data.collate(idx))
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(src, tgt_in)
        _, nll = label_smoothed_loss(logits, tgt_out, 0.0)
        tot_nll += nll.item()
        tot_tok += (tgt_out != PAD).sum().item()
    model.train()
    return tot_nll / max(tot_tok, 1)


def setup_hub(args):
    """Periodic checkpoint backups to Hugging Face, so a crash or a deleted instance loses less.
    Never stops training: without a token, or if the Hub can't be reached, it just warns."""
    if args.hub_every <= 0:
        return None
    api, reason = hub_status()
    if api is None:
        print(f"[hub] checkpoint backups OFF: {reason}", flush=True)
        return None
    try:
        repo = ensure_repo(api, resolve_repo(api, args.hub_repo, args.config))
    except Exception as e:  # noqa: BLE001
        print(f"[hub] WARNING: checkpoint backups OFF, can't use the Hugging Face repo: {e}", flush=True)
        return None
    print(f"[hub] backing up the newest checkpoint every {args.hub_every} steps to "
          f"https://huggingface.co/{repo} (checkpoints/latest.pt)", flush=True)
    return BackgroundUploader(api, repo)


def restore_from_hub(uploader, save_dir):
    """--resume on a fresh machine: fetch checkpoints/latest.pt from the Hub if there's nothing local."""
    print(f"[hub] no local checkpoints; looking for a backup in {uploader.repo} ...", flush=True)
    tmp = os.path.join(save_dir, "hub_latest.pt.download")
    try:
        if download_file(uploader.api, uploader.repo, "checkpoints/latest.pt", tmp) is None:
            print("[hub] no backup found, starting from scratch", flush=True)
            return
        step = torch.load(tmp, map_location="cpu")["step"]
        os.replace(tmp, checkpoint_path(save_dir, step))
        print(f"[hub] restored the step-{step} checkpoint from the Hub", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[hub] WARNING: could not restore from the Hub ({e}); starting from scratch", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="base", choices=["base", "big", "tiny"])
    ap.add_argument("--data", default="data/wmt14_en_de")
    ap.add_argument("--save", default="checkpoints/base")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=None, help="padded tokens per micro-batch")
    ap.add_argument("--tokens-per-step", type=int, default=None, help="target tokens per optimizer step")
    ap.add_argument("--save-every", type=int, default=None)
    ap.add_argument("--valid-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--precision", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--compile", action="store_true", help="torch.compile the model (~10-30%% faster)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default=None)
    ap.add_argument("--hub-repo", default=None,
                    help="Hugging Face repo for checkpoint backups (default: $HF_REPO or <user>/transformer-nmt-<config>)")
    ap.add_argument("--hub-every", type=int, default=10000,
                    help="back up the newest checkpoint to the Hub every N steps (0 = off). Needs HF_TOKEN.")
    args = ap.parse_args()

    cfg = get_config(args.config)
    for k in ("max_steps", "max_tokens", "tokens_per_step", "save_every"):
        if getattr(args, k) is not None:
            setattr(cfg, k, getattr(args, k))
    vs_file = os.path.join(args.data, "vocab_size.txt")
    if os.path.exists(vs_file):
        cfg.vocab_size = int(open(vs_file).read())
    args.max_tokens = cfg.max_tokens

    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    amp_dtype = torch.bfloat16 if args.precision == "bf16" else None
    os.makedirs(args.save, exist_ok=True)
    uploader = setup_hub(args)

    train = ParallelData(args.data, "train")
    valid = ParallelData(args.data, "valid")
    print(f"[data] train {len(train):,} pairs, valid {len(valid):,} pairs")

    model = Transformer(cfg).to(device)
    print(f"[model] {args.config}: {count_params(model) / 1e6:.1f}M params | {json.dumps(config_to_dict(cfg))}")
    opt = torch.optim.Adam(model.parameters(), lr=lr_at(1, cfg), betas=cfg.adam_betas, eps=cfg.adam_eps,
                           fused=device.type == "cuda")

    step, epoch = 0, 0
    if args.resume and uploader and not list_checkpoints(args.save):
        restore_from_hub(uploader, args.save)
    ckpts = list_checkpoints(args.save)
    if args.resume and ckpts:
        ck = torch.load(ckpts[-1], map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        step, epoch = ck["step"], ck["epoch"]
        print(f"[resume] {ckpts[-1]} (step {step})")

    fwd = torch.compile(model, dynamic=True) if args.compile else model
    model.train()

    t0, tok_since, loss_since, nll_since, ntok_since = time.time(), 0, 0.0, 0.0, 0
    start_step, start_time = step, time.time()
    done = step >= cfg.max_steps
    while not done:
        batches = train.batches(cfg.max_tokens, shuffle=True, seed=args.seed + epoch)
        # On resume the interrupted epoch restarts with a fresh shuffle (position is not tracked).
        i = 0
        while i < len(batches):
            # ---- gather micro-batches for one optimizer step ----
            micro, ntok = [], 0
            while i < len(batches) and ntok < cfg.tokens_per_step:
                b = train.collate(batches[i])
                micro.append(b)
                ntok += (b[2] != PAD).sum().item()
                i += 1
            if ntok < cfg.tokens_per_step // 2:      # tail of the epoch: drop the tiny remainder
                break
            step += 1
            lr = lr_at(step, cfg)
            for g in opt.param_groups:
                g["lr"] = lr
            for src, tgt_in, tgt_out in micro:
                src, tgt_in, tgt_out = (t.to(device, non_blocking=True) for t in (src, tgt_in, tgt_out))
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    logits = fwd(src, tgt_in)
                loss, nll = label_smoothed_loss(logits, tgt_out, cfg.label_smoothing)
                (loss / ntok).backward()
                loss_since += loss.item()
                nll_since += nll.item()
            opt.step()
            opt.zero_grad(set_to_none=True)
            ntok_since += ntok
            tok_since += ntok + sum((m[0] != PAD).sum().item() for m in micro)

            if step % args.log_every == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt = time.time() - t0
                sps = (step - start_step) / (time.time() - start_time)
                eta_h = (cfg.max_steps - step) / max(sps, 1e-9) / 3600
                mem = f" | mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G" if device.type == "cuda" else ""
                print(f"step {step:>7} | ep {epoch} | loss {loss_since / ntok_since:.3f} | "
                      f"ppl {math.exp(min(nll_since / ntok_since, 20)):.2f} | lr {lr:.2e} | "
                      f"{tok_since / dt / 1000:.1f}k tok/s (src+tgt) | {sps:.2f} step/s | ETA {eta_h:.1f}h{mem}",
                      flush=True)
                t0, tok_since, loss_since, nll_since, ntok_since = time.time(), 0, 0.0, 0.0, 0

            if step % args.valid_every == 0 or step == cfg.max_steps:
                vl = evaluate(model, valid, args, device, amp_dtype)
                print(f"[valid] step {step} | nll {vl:.3f} | ppl {math.exp(vl):.2f}", flush=True)

            if step % cfg.save_every == 0 or step == cfg.max_steps:
                path = checkpoint_path(args.save, step)
                save_checkpoint(path, model, opt, step, epoch, cfg, extra=vars(args))
                prune_checkpoints(args.save, cfg.keep_last)
                print(f"[save] {path}", flush=True)
                if uploader and (step % args.hub_every < cfg.save_every or step == cfg.max_steps):
                    files = {path: "checkpoints/latest.pt"}
                    log = os.path.join(args.save, "train.log")
                    if os.path.isfile(log):
                        files[log] = "checkpoints/train.log"
                    uploader.submit(files, f"Checkpoint at step {step}")

            if step >= cfg.max_steps:
                done = True
                break
        epoch += 1
    if uploader:
        uploader.wait()
    print(f"[done] {step} steps. Next: python scripts/average_checkpoints.py --dir {args.save} --last {cfg.avg_last}")


if __name__ == "__main__":
    main()
