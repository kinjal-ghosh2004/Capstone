# Phase 6: Cross-Dataset & Cross-Language Evaluation

## Overview
Phase 6 evaluates zero-shot cross-dataset and cross-language generalization (**RQ3**) to verify whether models trained on one code-mixed dataset or language generalize across domain, script, and annotation shifts.

*(Note: Previous `Phase_6_Results.md` recorded fine-tuning results from mismatched subsets; those results were invalidated due to validation/test split leakage and subset mismatches and are superseded by the corrected Phases 4–6 pipeline.)*

## Implemented Pipeline (`src/evaluation/cross_dataset.py`)
Evaluates trained checkpoints across unseen target held-out test sets:
- **Cross-Dataset Hate/Offensive Matrix**:
  - `THAR → Dravidian (All, kn, ml, ta)` and `THAR → OLID`
  - `Dravidian → THAR` and `Dravidian → OLID`
  - `OLID → THAR` and `OLID → Dravidian`
  - `Hate Combined → THAR / Dravidian / OLID`
- **Outputs**:
  - `results/cross_dataset_matrix_<prefix>.csv`
  - `results/plots/cross_dataset_heatmap_<prefix>.png`

## How to Run (After Phase 5 Checkpoints Are Trained)
```bash
python src/evaluation/cross_dataset.py --prefix indicbertv2
python src/evaluation/cross_dataset.py --prefix dapt
```
