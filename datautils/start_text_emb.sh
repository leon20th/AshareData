#!/usr/bin/env bash
# Run from any directory. Inherit CUDA_VISIBLE_DEVICES if set.
set -eu
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}" OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
export PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv/bin/python}"
dir=AshareData/dataset/built_data/text_emb_v1
mkdir -p "$dir"
tmux new-session -d -s text-emb -e "PYTHON_BIN=$PYTHON_BIN" -e "PYTHONPATH=$PYTHONPATH" \
  -e "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}" -e OMP_NUM_THREADS=4 -e HF_HUB_OFFLINE=1 \
  'exec "$PYTHON_BIN" -u AshareData/datautils/dataloaders/feature_build/build_text_emb.py --history --watch >> AshareData/dataset/built_data/text_emb_v1/run.log 2>&1'
