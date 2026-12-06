"""Beam search (beam 4, length penalty alpha 0.6, max length = src_len + 50) + BLEU on newstest2014.

  python scripts/translate.py --ckpt checkpoints/base/averaged.pt --data data/wmt14_en_de --out hyp.base.de

Prints two scores:
  * sacreBLEU (detokenized, 13a) -- the modern, comparable standard.
  * "paper-style" BLEU: tokenized + compound splitting (a-b -> a ##AT##-##AT## b), like the
    tensor2tensor get_ende_bleu.sh script behind the paper's 27.3. Expect it ~0.5-1 above sacreBLEU.
"""
import argparse
import time

import sentencepiece as spm
import torch

from transformer_nmt.checkpoint import load_model
from transformer_nmt.decoding import beam_search
from transformer_nmt.metrics import paper_bleu, sacre_bleu
from transformer_nmt.model import EOS, PAD


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data/wmt14_en_de")
    ap.add_argument("--src", default=None, help="raw source file (default: <data>/test.raw.en)")
    ap.add_argument("--ref", default=None, help="raw reference file (default: <data>/test.raw.de)")
    ap.add_argument("--out", default="hyp.de")
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--batch-sents", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None, help="translate only the first N lines")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    sp = spm.SentencePieceProcessor(model_file=f"{args.data}/spm.model")
    model = load_model(args.ckpt, device)
    src_lines = [l.rstrip("\n") for l in open(args.src or f"{args.data}/test.raw.en")]
    ref_lines = [l.rstrip("\n") for l in open(args.ref or f"{args.data}/test.raw.de")]
    if args.limit:
        src_lines, ref_lines = src_lines[:args.limit], ref_lines[:args.limit]

    enc = [sp.encode(l) + [EOS] for l in src_lines]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))   # similar lengths per batch
    hyps = [None] * len(enc)
    t0 = time.time()
    use_amp = device.type == "cuda"
    for s in range(0, len(order), args.batch_sents):
        idx = order[s:s + args.batch_sents]
        S = max(len(enc[i]) for i in idx)
        src = torch.full((len(idx), S), PAD, dtype=torch.long)
        for r, i in enumerate(idx):
            src[r, :len(enc[i])] = torch.tensor(enc[i])
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            outs = beam_search(model, src.to(device), args.beam, args.alpha)
        for i, o in zip(idx, outs):
            hyps[i] = sp.decode(o)
        print(f"\r{min(s + args.batch_sents, len(order))}/{len(order)} sentences", end="", flush=True)
    print(f"\ntranslated in {time.time() - t0:.0f}s")

    with open(args.out, "w") as f:
        f.write("\n".join(hyps) + "\n")
    bleu = sacre_bleu(hyps, ref_lines)
    paper = paper_bleu(hyps, ref_lines)
    print(f"sacreBLEU (detok, 13a):            {bleu.score:.2f}   {bleu}")
    print(f"paper-style BLEU (tok + compound): {paper.score:.2f}")
    print("paper reports 27.3 (base) / 28.4 (big) on newstest2014, paper-style")


if __name__ == "__main__":
    main()
