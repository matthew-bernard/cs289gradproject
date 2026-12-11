#!/bin/bash
# Hint ablation on the full test split: base model and the round-1 filtered adapter, with the hint
# field prepended as "Context: ...". Waits for run_final_experiments.sh to finish first.
set -u
cd "$(dirname "$0")"
P=${PYTHON:-python}
STATUS=../results/final_queue_status.txt
note() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$STATUS"; }
while pgrep -f run_final_experiments.sh > /dev/null; do sleep 60; done
export PYTHONUNBUFFERED=1
note "start hint eval base"
$P 03_softmax_scores.py --split test --no-image-splitting --hint \
    --out ../results/scores/base_hint_testfull.jsonl > ../logs/final/eval_base_hint.log 2>&1
note "end hint eval base rc=$?"
note "start hint eval filtered_tau0.9"
$P 03_softmax_scores.py --split test --no-image-splitting --hint --adapter ../checkpoints/filtered_tau0.9 \
    --out ../results/scores/filtered_tau0.9_hint_testfull.jsonl > ../logs/final/eval_filtered_tau0.9_hint.log 2>&1
note "end hint eval filtered_tau0.9 rc=$?"
