"""Download WMT14 En-De, learn a shared BPE vocab (SentencePiece, 37k), and binarise.

  python scripts/prepare_data.py --out data/wmt14_en_de            # full WMT14 (~4.5M pairs), from Hugging Face
  python scripts/prepare_data.py --source local --raw-dir my_raw --out data/x   # your own raw text files

Splits (same as the paper): train = WMT14 train, valid = newstest2013, test = newstest2014.
Local raw dir layout: {train,valid,test}.{en,de}, one sentence per line, aligned.
Output: spm.model, {split}.{en,de}.bin (uint16 tokens) + .idx (int64 offsets), raw test text.
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
import sentencepiece as spm

SRC, TGT = "en", "de"
HF_SPLITS = {"train": "train", "valid": "validation", "test": "test"}


def download_hf(raw_dir, max_train_pairs=None):
    from datasets import load_dataset
    os.makedirs(raw_dir, exist_ok=True)
    for split, hf_split in HF_SPLITS.items():
        if all(os.path.exists(f"{raw_dir}/{split}.{l}") for l in (SRC, TGT)):
            print(f"[data] {split}: already downloaded")
            continue
        ds = load_dataset("wmt/wmt14", "de-en", split=hf_split)
        n = len(ds) if (split != "train" or not max_train_pairs) else min(len(ds), max_train_pairs)
        print(f"[data] writing {split}: {n:,} pairs")
        with open(f"{raw_dir}/{split}.{SRC}", "w") as fs, open(f"{raw_dir}/{split}.{TGT}", "w") as ft:
            for i in range(n):
                t = ds[i]["translation"]
                fs.write(t[SRC].replace("\n", " ").strip() + "\n")
                ft.write(t[TGT].replace("\n", " ").strip() + "\n")


def clean_train(raw_dir, max_words=250, max_ratio=2.5):
    """Drop empty / very long / badly length-mismatched pairs (standard Moses-style clean-corpus)."""
    out_s, out_t = f"{raw_dir}/train.clean.{SRC}", f"{raw_dir}/train.clean.{TGT}"
    if os.path.exists(out_s) and os.path.exists(out_t):
        return out_s, out_t
    kept = total = 0
    with open(f"{raw_dir}/train.{SRC}") as fs, open(f"{raw_dir}/train.{TGT}") as ft, \
            open(out_s, "w") as os_, open(out_t, "w") as ot:
        for s, t in zip(fs, ft):
            total += 1
            ns, nt = len(s.split()), len(t.split())
            if ns == 0 or nt == 0 or ns > max_words or nt > max_words:
                continue
            if max(ns, nt) / min(ns, nt) > max_ratio:
                continue
            os_.write(s)
            ot.write(t)
            kept += 1
    print(f"[data] clean: kept {kept:,}/{total:,} training pairs")
    return out_s, out_t


def train_spm(files, out_prefix, vocab_size, sample_size, threads):
    if os.path.exists(out_prefix + ".model"):
        print("[spm] model exists, skipping training")
        return
    print(f"[spm] training joint BPE, vocab {vocab_size} on up to {sample_size:,} sentences")
    spm.SentencePieceTrainer.train(
        input=",".join(files), model_prefix=out_prefix, model_type="bpe", vocab_size=vocab_size,
        character_coverage=1.0, input_sentence_size=sample_size, shuffle_input_sentence=True,
        pad_id=0, unk_id=1, bos_id=2, eos_id=3, num_threads=threads,
        hard_vocab_limit=False)


_sp = None


def _init(model_file):
    global _sp
    _sp = spm.SentencePieceProcessor(model_file=model_file)


def _encode(lines):
    return _sp.encode(lines)


def binarize(text_file, out_prefix, model_file, workers):
    with open(text_file) as f:
        lines = [l.rstrip("\n") for l in f]
    chunks = [lines[i:i + 20000] for i in range(0, len(lines), 20000)]
    with Pool(workers, initializer=_init, initargs=(model_file,)) as pool:
        ids = [seq for chunk in pool.imap(_encode, chunks) for seq in chunk]
    lens = np.array([len(x) for x in ids], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lens)])
    flat = np.fromiter((t for seq in ids for t in seq), dtype=np.uint16, count=int(lens.sum()))
    flat.tofile(out_prefix + ".bin")
    np.save(out_prefix + ".idx.npy", offsets)
    print(f"[bin] {out_prefix}: {len(ids):,} sentences, {lens.sum():,} tokens, mean {lens.mean():.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/wmt14_en_de")
    ap.add_argument("--source", choices=["hf", "local"], default="hf")
    ap.add_argument("--raw-dir", default=None, help="raw text dir (default: <out>/raw)")
    ap.add_argument("--vocab-size", type=int, default=37000)
    ap.add_argument("--spm-sample", type=int, default=4_000_000,
                    help="sentences sampled (from en+de together) to learn BPE")
    ap.add_argument("--max-train-pairs", type=int, default=None, help="debug: truncate train set")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 1))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    raw = args.raw_dir or os.path.join(args.out, "raw")
    if args.source == "hf":
        download_hf(raw, args.max_train_pairs)

    tr_s, tr_t = clean_train(raw)
    prefix = os.path.join(args.out, "spm")
    train_spm([tr_s, tr_t], prefix, args.vocab_size, args.spm_sample, args.workers)
    sp = spm.SentencePieceProcessor(model_file=prefix + ".model")
    print(f"[spm] vocab size = {sp.get_piece_size()}  (use this as --vocab-size if it differs)")

    files = {"train": (tr_s, tr_t), "valid": (f"{raw}/valid.{SRC}", f"{raw}/valid.{TGT}"),
             "test": (f"{raw}/test.{SRC}", f"{raw}/test.{TGT}")}
    for split, (fs, ft) in files.items():
        binarize(fs, os.path.join(args.out, f"{split}.{SRC}"), prefix + ".model", args.workers)
        binarize(ft, os.path.join(args.out, f"{split}.{TGT}"), prefix + ".model", args.workers)
    # keep the raw test source/reference next to the binaries for scripts/translate.py
    for l in (SRC, TGT):
        with open(f"{raw}/test.{l}") as fi, open(os.path.join(args.out, f"test.raw.{l}"), "w") as fo:
            fo.write(fi.read())
    with open(os.path.join(args.out, "vocab_size.txt"), "w") as f:
        f.write(str(sp.get_piece_size()))
    print("[done]", args.out)


if __name__ == "__main__":
    main()
