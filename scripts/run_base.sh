#!/usr/bin/env bash
# Full Transformer-base reproduction on one GPU: data -> train -> average -> BLEU.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=data/wmt14_en_de
CKPT=checkpoints/base

python scripts/prepare_data.py --out $DATA
mkdir -p $CKPT
python scripts/train.py --config base --data $DATA --save $CKPT --compile --resume 2>&1 | tee -a $CKPT/train.log
python scripts/average_checkpoints.py --dir $CKPT --last 5
python scripts/translate.py --ckpt $CKPT/averaged.pt --data $DATA --out $CKPT/newstest2014.hyp.de | tee $CKPT/bleu.txt
