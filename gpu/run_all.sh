#!/usr/bin/env bash
# Run the full data-mixing comparison.   Usage:  bash run_all.sh [size] [steps] [seeds]
#   e.g.  bash run_all.sh small 5000 "0 1 2"        (~11M params)
#         bash run_all.sh medium 20000 "0 1 2"      (~85M params)
# One GPU: runs go one after another. Several GPUs: set GPUS="0 1 2 3" and runs are spread across them.
set -euo pipefail
SIZE=${1:-small}; STEPS=${2:-5000}; SEEDS=${3:-"0 1 2"}; GPUS=${GPUS:-0}
REF_STEPS=$((STEPS / 4))
mkdir -p results logs

# 1) reference model (needed by the 'excess' arm): a shorter uniform run
CUDA_VISIBLE_DEVICES=${GPUS%% *} python mix_text.py --arm ref --size "$SIZE" --steps "$REF_STEPS" --seed 100 \
    --name "${SIZE}_ref" 2>&1 | tee "logs/${SIZE}_ref.log"

# 2) every arm x seed
jobs=()
for s in $SEEDS; do for arm in uniform loss hybrid gated excess plateau; do jobs+=("$arm $s"); done; done
i=0; read -ra G <<< "$GPUS"
for j in "${jobs[@]}"; do
  set -- $j; arm=$1; s=$2; gpu=${G[$((i % ${#G[@]}))]}
  if [ -f "results/${SIZE}_${arm}_s${s}/final.json" ]; then echo "skip ${SIZE}_${arm}_s${s} (done)"; i=$((i+1)); continue; fi
  CUDA_VISIBLE_DEVICES=$gpu python mix_text.py --arm "$arm" --size "$SIZE" --steps "$STEPS" --seed "$s" \
      --ref "results/${SIZE}_ref/final.json" > "logs/${SIZE}_${arm}_s${s}.log" 2>&1 &
  i=$((i+1))
  if (( i % ${#G[@]} == 0 )); then wait; fi
done
wait
python analyze.py --size "$SIZE"
