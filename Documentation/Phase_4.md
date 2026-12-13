# Phase 4: IndicBERTv2 Sentiment Baseline

## Overview
Phase 4 fine-tunes the base **`ai4bharat/IndicBERTv2-MLM-only`** model (`Datasets/Pretraining`) for Sentiment Analysis on the leak-free `train` / `val` / `held-out test` splits built in Phase 2 (`Datasets/processed/indicsentiment`).

## Corrections Applied
1. **Eliminated Validation/Test Leakage**: `src/models/train.py` now trains on `train`, runs `EarlyStoppingCallback` and `load_best_model_at_end` strictly on `val`, and evaluates only once on the locked `test` split.
2. **Removed Phantom 3rd Class**: Configured `IndicSentiment` as 2-class (`Positive`, `Negative`) across all 13 Indian languages (`10,481` train / `2,246` val / `2,247` test) rather than forcing `num_labels=3` with zero `Neutral` support.
3. **Fixed Precision & Dynamic Padding**: Cast class weights to `logits.dtype` under FP16 in `CustomTrainer.compute_loss` and enabled dynamic batch padding via `DataCollatorWithPadding`.

## Dataset Coverage (`S1`–`S3`)
- **S1 (GLUECoS)**: Blocked locally because only tweet IDs (`ID_Files/`) are present without Twitter API credentials (`load_gluecos_sentiment()` is implemented and ready if `Processed_Data/` is added).
- **S2 (IndicSentiment)**: Pipeline verified end-to-end on CUDA (`RTX 3050` smoke run passed without OOM/type errors; full 3-epoch training requires ~80 min locally on 4GB VRAM or ~5 min on Kaggle T4/Colab via `scripts/run_phases_4_to_7.sh`).
- **S3 (Combined)**: Deferred until GLUECoS or a compatible 3-class Hinglish sentiment corpus is acquired.

## Command to Run Full Training
```bash
python src/models/train.py --dataset indicsentiment --epochs 3 --batch_size 16 --grad_accum 1 --max_length 160
python src/models/evaluate.py --dataset indicsentiment --exp_name indicbertv2_indicsentiment
```
