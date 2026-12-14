#!/usr/bin/env bash
set -euo pipefail

# Leak-free Phases 4 to 7 runner (recommended on Kaggle T4 x2 or Colab T4)
# Assumes Phases 0-3 have already built Datasets/processed/ and Datasets/corpus_dapt_clean.txt

# Clean up any leftover intermediate checkpoints to conserve Kaggle /kaggle/working disk space
rm -rf results/models/*/checkpoint-* results/models/dapt results/tmp_eval

run_stage() {
  local DS="$1"
  local MODEL_PATH="$2"
  local EXP_NAME="$3"

  if [ -f "results/experiments/${EXP_NAME}.json" ] && [ -d "results/models/${EXP_NAME}/best_model" ]; then
    echo "[SKIP] ${EXP_NAME} already completed."
    return 0
  fi

  # Remove partial failed checkpoint folder if incomplete
  rm -rf "results/models/${EXP_NAME}/checkpoint-"*
  python src/models/train.py --dataset "$DS" --model_path "$MODEL_PATH" --exp_name "$EXP_NAME" --epochs 3 --batch_size 16 --grad_accum 1 --max_length 160
  python src/models/evaluate.py --dataset "$DS" --exp_name "$EXP_NAME"
  rm -rf "results/models/${EXP_NAME}/checkpoint-"* results/tmp_eval
}

# Phase 4: Base IndicBERTv2 Sentiment (S2: IndicSentiment 13 languages, 2-class)
run_stage "indicsentiment" "Datasets/Pretraining" "indicbertv2_indicsentiment"

# Phase 5: Base IndicBERTv2 Hate/Offensive (H1 Dravidian, H2 OLID, H3 THAR, H4 Combined)
run_stage "dravidian" "Datasets/Pretraining" "indicbertv2_dravidian"
run_stage "olid" "Datasets/Pretraining" "indicbertv2_olid"
run_stage "thar" "Datasets/Pretraining" "indicbertv2_thar"
run_stage "hate_combined" "Datasets/Pretraining" "indicbertv2_hate_combined"

# Phase 6: Cross-Dataset & Cross-Language Generalization Matrix (Base IndicBERTv2)
python src/evaluation/cross_dataset.py --prefix indicbertv2
rm -rf results/tmp_eval

# Phase 7: Leak-Free Domain-Adaptive Pretraining (DAPT) & Controlled Ablations
if [ ! -f "results/dapt_metrics.json" ]; then
  python src/models/domain_adaptation.py --epochs 2 --batch_size 8 --grad_accum 4 --max_length 160
fi
rm -rf results/models/dapt

for DS in indicsentiment thar dravidian hate_combined; do
  run_stage "$DS" "Datasets/Pretraining_Adapted" "dapt_${DS}"
done

# Phase 6 re-evaluation after DAPT
python src/evaluation/cross_dataset.py --prefix dapt
rm -rf results/tmp_eval
