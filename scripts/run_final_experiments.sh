#!/bin/bash
# Experiments added for the final report, in priority order (each job is skipped if already done):
#   A. full test split (2,017 questions) for the base model and the three round-1 adapters
#   B. a second self-training round: relabel train with the round-1 filtered adapter, retrain, evaluate
#   C. extra seeds (1, 2) for filtered tau=0.9 and tau=0
#   D. downstream tau sweep: filtered tau in {0.5, 0.7, 0.95}
# Run from anywhere: PYTHON=~/venvs/cs289/bin/python bash scripts/run_final_experiments.sh
set -u
cd "$(dirname "$0")"
P=${PYTHON:-python}
LOG=../logs/final
STATUS=../results/final_queue_status.txt
mkdir -p "$LOG" ../results/scores
export PYTHONUNBUFFERED=1

note() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$STATUS"; }

# eval NAME [ADAPTER]: score the full test split
eval_full() {
  local name=$1 adapter=${2:-}
  local out=../results/scores/${name}_testfull.jsonl
  if [ -f "$out" ] && [ "$(wc -l < "$out")" -ge 2017 ]; then note "skip eval $name (done)"; return 0; fi
  note "start eval $name"
  if [ -n "$adapter" ]; then
    $P 03_softmax_scores.py --split test --no-image-splitting --adapter "$adapter" --out "$out" > "$LOG/eval_$name.log" 2>&1
  else
    $P 03_softmax_scores.py --split test --no-image-splitting --out "$out" > "$LOG/eval_$name.log" 2>&1
  fi
  local rc=$?; note "end eval $name rc=$rc"; return $rc
}

# train NAME TRAINFILE SEED
train() {
  local name=$1 file=$2 seed=$3
  local out=../checkpoints/$name
  if [ -f "$out/adapter_model.safetensors" ]; then note "skip train $name (done)"; return 0; fi
  note "start train $name ($(wc -l < "$file") examples, seed $seed)"
  $P 05_train_lora.py --train "$file" --out "$out" --seed "$seed" --no-image-splitting > "$LOG/train_$name.log" 2>&1
  local rc=$?; note "end train $name rc=$rc"; return $rc
}

note "=== queue start ==="

# A. full test split
eval_full base
for name in filtered_tau0.9 tau0 oracle_tau0.9; do
  eval_full "$name" "../checkpoints/$name"
done

# B. second round of self-training (fresh LoRA from the base model on round-2 pseudo-labels)
R1=../results/scores/r1_filtered_tau0.9_train.jsonl
if ! { [ -f "$R1" ] && [ "$(wc -l < "$R1")" -ge 6218 ]; }; then
  note "start relabel train with round-1 filtered adapter"
  $P 03_softmax_scores.py --split train --no-image-splitting --adapter ../checkpoints/filtered_tau0.9 \
      --out "$R1" > "$LOG/relabel_round1.log" 2>&1
  note "end relabel rc=$?"
fi
$P 04_build_pseudolabels.py --scores ../results/scores/base_train.jsonl \
    > ../results/round1_pseudolabel_quality.txt 2>&1
if [ -f "$R1" ] && [ "$(wc -l < "$R1")" -ge 6218 ]; then
  $P 04_build_pseudolabels.py --scores "$R1" --tau 0.9 --outdir ../data/pseudolabels/round2 \
      > ../results/round2_pseudolabel_quality.txt 2>&1
  train round2_filtered_tau0.9 ../data/pseudolabels/round2/filtered_tau0.9.jsonl 0 \
    && eval_full round2_filtered_tau0.9 ../checkpoints/round2_filtered_tau0.9
else
  note "skip round 2: relabeled train file incomplete"
fi

# C. extra seeds
for s in 1 2; do
  train filtered_tau0.9_s$s ../data/pseudolabels/filtered_tau0.9.jsonl $s \
    && eval_full filtered_tau0.9_s$s ../checkpoints/filtered_tau0.9_s$s
  train tau0_s$s ../data/pseudolabels/tau0.jsonl $s \
    && eval_full tau0_s$s ../checkpoints/tau0_s$s
done

# D. downstream tau sweep (separate folders so tau0.jsonl in data/pseudolabels is not overwritten)
for t in 0.95 0.7 0.5; do
  d=../data/pseudolabels/sweep_tau$t
  $P 04_build_pseudolabels.py --scores ../results/scores/base_train.jsonl --tau $t --outdir "$d" > /dev/null 2>&1
  train filtered_tau$t "$d/filtered_tau$t.jsonl" 0 \
    && eval_full filtered_tau$t ../checkpoints/filtered_tau$t
done

note "=== queue done ==="
