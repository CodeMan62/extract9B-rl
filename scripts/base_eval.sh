#!/usr/bin/env bash
# Full SOB baseline: text/image/audio in parallel, one GPU each.
# usage: scripts/base_eval.sh MODEL_PATH RUN_NAME
set -e
cd ~/ig; . .venv-vllm/bin/activate
M=$1; R=runs/$2; mkdir -p $R
CUDA_VISIBLE_DEVICES=0 python eval/sob_eval.py infer --model $M --run $R --modality text  > $R/text.log  2>&1 &
CUDA_VISIBLE_DEVICES=1 python eval/sob_eval.py infer --model $M --run $R --modality image > $R/image.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 python eval/sob_eval.py infer --model $M --run $R --modality audio > $R/audio.log 2>&1 &
wait
python eval/sob_eval.py score --run $R > $R/score.log 2>&1
tail -1 $R/score.log
