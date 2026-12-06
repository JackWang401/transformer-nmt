"""Average the last N checkpoints (paper sec. 6.1: base = last 5, big = last 20).

  python scripts/average_checkpoints.py --dir checkpoints/base --last 5   # -> checkpoints/base/averaged.pt
"""
import argparse
import os

import torch

from transformer_nmt.checkpoint import average_checkpoints, list_checkpoints


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--last", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    paths = list_checkpoints(args.dir)[-args.last:]
    if not paths:
        raise SystemExit(f"no checkpoints in {args.dir}")
    print("averaging:\n  " + "\n  ".join(paths))
    out = args.out or os.path.join(args.dir, "averaged.pt")
    torch.save(average_checkpoints(paths), out)
    print("wrote", out)


if __name__ == "__main__":
    main()
