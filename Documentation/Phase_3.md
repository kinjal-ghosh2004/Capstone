# Phase 3: Classical, Neural & Zero-Shot Baselines

## Overview
Phase 3 establishes fair, apples-to-apples non-transformer and zero-shot baselines across the **identical leak-free `train` / `val` / `held-out test` splits** defined in Phase 2, reporting Accuracy, Macro Precision, Macro Recall, Macro-F1, Weighted-F1, and Confusion Matrices.

## Tasks Completed
1. **Centralized Evaluation (`src/evaluation/metrics.py`)**
   - Unified metric calculation (`accuracy`, `macro_precision`, `macro_recall`, `macro_f1`, `weighted_f1`, `classification_report`) and JSON experiment logging under `results/experiments/`.

2. **Classical Baselines (`src/models/classical_baselines.py`)**
   - Evaluated `TF-IDF (char_wb 1–4 n-grams) + Logistic Regression` and `TF-IDF + LinearSVC` (`class_weight="balanced"`) on `thar`, `dravidian`, `hate_combined`, `olid`, and `indicsentiment`.

3. **Neural Baseline (`src/models/bilstm_baseline.py`)**
   - Upgraded `BiLSTMClassifier` with dropout (`0.3`), class-weighted CrossEntropyLoss, and validation-split early stopping (`patience=3`) before evaluating on the held-out `test` split.

4. **Zero-Shot IndicBERTv2 Baseline (`src/models/baseline.py`)**
   - Fixed `baseline.py` to load the raw base **`Datasets/Pretraining` (`IndicBERTv2-MLM-only`)** instead of adapted weights and evaluated on the full held-out test splits.

## Held-Out Test Results

| Dataset | Test Samples | Zero-Shot Macro-F1 | BiLSTM Macro-F1 | TF-IDF + LR Macro-F1 | TF-IDF + SVM Macro-F1 |
|---|---:|---:|---:|---:|---:|
| **THAR (Hate)** | 1,155 | 0.3324 | 0.7121 | **0.7362** | 0.7102 |
| **Dravidian (Offensive)** | 5,643 | 0.2375 | 0.7486 | 0.7634 | **0.7734** |
| **Hate Combined** | 6,798 | 0.2618 | 0.7482 | 0.7708 | **0.7768** |
| **OLID (English)** | 841 | 0.2232 | 0.6518 | **0.7232** | 0.7050 |
| **IndicSentiment (13 langs)** | 2,247 | 0.3634 | 0.7871 | 0.8442 | **0.8527** |

- Detailed logs saved to `results/baseline_metrics.txt` and `results/classical_baseline_metrics.txt`.
- Confusion matrices saved in `results/plots/`.
