#!/usr/bin/env bash
# Kept for old instructions and the Colab notebook: forwards to run_suite.py (which also runs on Windows).
#   bash run_suite.sh [TESTS] [PROFILE]      e.g.  bash run_suite.sh "G2 G9 G10" colab
#   Several GPUs: GPUS="0 1" bash run_suite.sh
cd "$(dirname "$0")"
GPUS=${GPUS:-0}
exec python run_suite.py "${1:-G2 G9 G10 G1 G4 G5 G6 G7 G8 G11 G3}" --profile "${2:-auto}" --gpus "${GPUS// /,}"
