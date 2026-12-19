#!/usr/bin/env bash
set -euo pipefail

# Phase 8: Multi-Task Learning (Shared IndicBERTv2 + Sentiment & Hate Heads)
# Recommended on Kaggle GPU T4 (or T4 x2) — each run saves ONLY ~1.06 GB best_model (no optimizer checkpoints).

run_mtl() {
  local MODEL_PATH="$1"
  local EXP_NAME="$2"

  if [ -f "results/experiments/${EXP_NAME}.json" ] && [ -d "results/models/${EXP_NAME}/best_model" ]; then
    echo "[SKIP] ${EXP_NAME} already completed."
    return 0
  fi

  python -u src/training/train_multitask.py \
    --model_path "$MODEL_PATH" \
    --exp_name "$EXP_NAME" \
    --sentiment_dataset indicsentiment \
    --hate_dataset hate_combined \
    --epochs 3 \
    --batch_size 16 \
    --grad_accum 1 \
    --lr 2e-5 \
    --max_length 160 \
    --sampling_temp 2.0
}

# Experiment 1: Multi-Task with Base IndicBERTv2
run_mtl "Datasets/Pretraining" "mtl_base"

# Experiment 2: Multi-Task with Leak-Free DAPT IndicBERTv2
run_mtl "Datasets/Pretraining_Adapted" "mtl_dapt"
