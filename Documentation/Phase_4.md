# Phase 4: IndicBERTv2 Sentiment Baseline

## Overview
Phase 4 fine-tunes the base **`ai4bharat/IndicBERTv2-MLM-only`** model (`Datasets/Pretraining`) for Sentiment Analysis on the leak-free `train` / `val` / `held-out test` splits built in Phase 2 (`Datasets/processed/indicsentiment`).

## Corrections Applied
1. **Eliminated Validation/Test Leakage**: `src/models/train.py` trains on `train`, runs `EarlyStoppingCallback` and `load_best_model_at_end` strictly on `val`, and evaluates only once on the locked `test` split.
2. **Removed Phantom 3rd Class**: Configured `IndicSentiment` as 2-class (`Positive`, `Negative`) across all 13 Indian languages (`10,481` train / `2,246` val / `2,247` test) rather than forcing `num_labels=3` with zero `Neutral` support.
3. **Fixed Precision, Dynamic Padding & Disk Usage**: Cast class weights to `logits.dtype` under FP16 in `CustomTrainer.compute_loss`, enabled dynamic batch padding via `DataCollatorWithPadding`, and added `save_only_model=True` plus intermediate checkpoint cleanup.

## Dataset Coverage (`S1`–`S3`)
- **S1 (GLUECoS)**: Blocked locally because only tweet IDs (`ID_Files/`) are present without Twitter API credentials (`load_gluecos_sentiment()` is implemented and ready if `Processed_Data/` is added).
- **S2 (IndicSentiment)**: **Completed on Kaggle `GPU T4 x2`** (`results/experiments/indicbertv2_indicsentiment.json`).
- **S3 (Combined)**: Deferred until GLUECoS or a compatible 3-class Hinglish sentiment corpus is acquired.

## Verified Held-Out Test Results (`S2`, `n = 2,247`)
| Model | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|---:|
| Zero-Shot `IndicBERTv2` | 0.4918 | — | — | 0.3634 | 0.3615 |
| BiLSTM | 0.7873 | — | — | 0.7871 | 0.7872 |
| TF-IDF + Logistic Regression | 0.8442 | — | — | 0.8442 | 0.8442 |
| TF-IDF + SVM (`LinearSVC`) | 0.8527 | — | — | 0.8527 | 0.8527 |
| **Base `IndicBERTv2` (Fine-Tuned)** | **0.9889** | **0.9889** | **0.9889** | **0.9889** | **0.9889** |

### Per-Language Macro-F1 (`indicbertv2_indicsentiment`)
| Lang | `n` | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|
| `gu`, `mr`, `or` | 173 each | **1.0000** | **1.0000** | **1.0000** |
| `as`, `ml`, `ta` | 173 each | 0.9942 | 0.9942 | 0.9942 |
| `pa`, `te` | 172 each | 0.9942 | 0.9942 | 0.9942 |
| `kn`, `ur` | 173 each | 0.9884 | 0.9884 | 0.9884 |
| `bn` | 173 | 0.9827 | 0.9827 | 0.9827 |
| `hi` | 173 | 0.9827 | 0.9826 | 0.9827 |
| `bd` (Bodo) | 173 | 0.9422 | 0.9422 | 0.9422 |

Plots saved to `results/plots/cm_indicbertv2_indicsentiment.png` and `results/plots/comparison_indicsentiment.png`.
