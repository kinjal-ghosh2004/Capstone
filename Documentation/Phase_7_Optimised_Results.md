# Phase 7: Leak-Free Domain-Adaptive Pretraining (DAPT)

## Overview
Phase 7 investigates whether continued Masked Language Modeling (MLM) adaptation of `IndicBERTv2-MLM-only` improves downstream code-mixed classification (**RQ4**), compared in a controlled ablation against non-adapted `IndicBERTv2` on identical held-out test splits.

## Critical Issues Fixed from Prior Run
1. **Eliminated DAPT Test-Set Leakage**: Previously, `Datasets/corpus.txt` (86,291 lines—misreported as 500k+ code-mixed sentences) concatenated the downstream datasets including validation and test splits. Replaced with `src/data/build_dapt_corpus.py`, which builds **`Datasets/corpus_dapt_clean.txt` (`80,878` lines)** strictly from:
   - Genuinely unlabeled `Dravidian test` comments (`7,171` lines across Kannada, Malayalam, Tamil)
   - `train`-split-only sentences from `THAR`, `Dravidian`, `OLID`, and `IndicSentiment`
   - Verified **0 overlap** against all `20,011` protected `val` and `test` sentences (`216` overlapping lines excluded).
2. **Runtime Leakage Guard**: `src/models/domain_adaptation.py` re-verifies 0% overlap with `val`/`test` splits before starting MLM training and persists MLM train/eval loss and perplexity to `results/dapt_metrics.json`.
3. **Controlled Base vs. DAPT Ablation**: Both `Datasets/Pretraining` (Base) and `Datasets/Pretraining_Adapted` (DAPT) now run through the exact same `train.py` / `evaluate.py` pipeline on identical splits. *(Prior Kaggle Phase 7 numbers—79.5–79.6% Hate / 98.53–98.8% Sentiment—are deprecated until re-run on the leak-free corpus and splits via `scripts/run_phases_4_to_7.sh`.)*

## Commands to Run Full DAPT + Ablations (Recommended on Kaggle `T4 x2` / Colab `T4`)
```bash
python src/models/domain_adaptation.py --epochs 2 --batch_size 8 --grad_accum 4 --max_length 160
for DS in indicsentiment thar dravidian hate_combined; do
  python src/models/train.py --dataset "$DS" --model_path Datasets/Pretraining_Adapted --exp_name "dapt_${DS}" --epochs 3 --batch_size 16 --grad_accum 1 --max_length 160
  python src/models/evaluate.py --dataset "$DS" --exp_name "dapt_${DS}"
done
```
