#!/usr/bin/env bash
# Full Transformer-base reproduction on one GPU: data -> train -> average -> BLEU -> upload.
#
# Optional cloud backup: set HF_TOKEN (a Hugging Face *write* token) before running, and the
# newest checkpoint is backed up during training and the final model is uploaded and verified
# at the end. Without HF_TOKEN everything still runs; results then stay only on this machine.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=data/wmt14_en_de
CKPT=checkpoints/base

# Check the Hugging Face token now, not after 8 hours of training.
python scripts/upload_to_hub.py --config base --check

python scripts/prepare_data.py --out $DATA
mkdir -p $CKPT
python scripts/train.py --config base --data $DATA --save $CKPT --compile --resume 2>&1 | tee -a $CKPT/train.log
python scripts/average_checkpoints.py --dir $CKPT --last 5
python scripts/translate.py --ckpt $CKPT/averaged.pt --data $DATA --out $CKPT/newstest2014.hyp.de | tee $CKPT/bleu.txt

# Upload the final model plus everything needed to use it, then compare sizes with the local files.
python scripts/upload_to_hub.py --config base --prefix final/ \
    $CKPT/averaged.pt $DATA/spm.model $DATA/vocab_size.txt \
    $CKPT/bleu.txt $CKPT/train.log $CKPT/newstest2014.hyp.de
