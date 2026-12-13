# Phase 5: IndicBERTv2 Hate / Offensive Language Model

## Overview
Phase 5 fine-tunes the base **`ai4bharat/IndicBERTv2-MLM-only`** model individually and jointly across the Hate/Offensive datasets (`H1`–`H4`) using leak-free stratified splits.

## Corrections Applied
1. **Individual vs. Combined Experiment Separation**: Added `--dataset` (`dravidian`, `olid`, `thar`, `hate_combined`) and `--exp_name` flags to `src/models/train.py` and `src/models/evaluate.py` so `H1`, `H2/OLID`, `H3`, and `H4` save isolated checkpoints under `results/models/<exp_name>/best_model` and JSON logs under `results/experiments/`.
2. **Fixed Dravidian Ingestion & Labeling**: Recovered all Kannada, Malayalam, and Tamil rows (`43,259` train / `5,406` val / `5,643` test) after fixing trailing-tab parsing and excluding `not-<language>` rows.
3. **Per-Language & Weighted-F1 Evaluation**: `src/models/evaluate.py` logs Accuracy, Macro Precision/Recall/F1, **Weighted-F1**, per-language breakdowns (`kn`, `ml`, `ta`), and dynamically plots model comparisons from `results/experiments/*.json` (removing earlier hardcoded Phase 6 arrays).

## Dataset Coverage (`H1`–`H4`)
- **H1 (`dravidian`)**: Kannada, Malayalam, and Tamil code-mixed offensive language (`43,259` train / `5,406` val / `5,643` test).
- **H2 (`Hinglish` / `OLID`)**: `Hinglish-Offensive-Text-Classification` contains only `Hinglish_Profanity_List.csv` locally (tweets require author consent); `OLID` (`11,860` train / `1,318` val / `841` test) is wired as an English offensive transfer benchmark.
- **H3 (`thar`)**: Hindi-English religious hate speech (`9,236` train / `1,155` val / `1,155` test).
- **H4 (`hate_combined`)**: Combined `THAR + Dravidian` (`52,493` train / `6,561` val / `6,798` test).

## Commands to Run Full Training
```bash
for DS in dravidian olid thar hate_combined; do
  python src/models/train.py --dataset "$DS" --epochs 3 --batch_size 16 --grad_accum 1 --max_length 160
  python src/models/evaluate.py --dataset "$DS" --exp_name "indicbertv2_${DS}"
done
```
