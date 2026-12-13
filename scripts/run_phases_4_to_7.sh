#!/usr/bin/env bash
set -euo pipefail

# Leak-free Phases 4 to 7 runner (recommended on Kaggle T4 x2 or Colab T4)
# Assumes Phases 0-3 have already built Datasets/processed/ and Datasets/corpus_dapt_clean.txt

# Phase 4: Base IndicBERTv2 Sentiment (S2: IndicSentiment 13 languages, 2-class)
python src/models/train.py --dataset indicsentiment --epochs 3 --batch_size 16 --grad_accum 1 --max_length 160
python src/models/evaluate.py --dataset indicsentiment --exp_name indicbertv2_indicsentiment

# Phase 5: Base IndicBERTv2 Hate/Offensive (H1 Dravidian, H2 OLID, H3 THAR, H4 Combined)
python src/models/train.py --dataset dravidian --epochs 3 --batch_size 16 --grad_accum 1 --max_length 160
python src/models/evaluate.py --dataset dravidian --exp_name indicbertv2_dravidian

python src/models/train.py --dataset olid --epochs 3 --batch_size 16 --grad_accum 1 --max_length 160
python src/models/evaluate.py --dataset olid --exp_name indicbertv2_olid

python src/models/train.py --dataset thar --epochs 3 --batch_size 16 --grad_accum 1 --max_length 160
python src/models/evaluate.py --dataset thar --exp_name indicbertv2_thar

python src/models/train.py --dataset hate_combined --epochs 3 --batch_size 16 --grad_accum 1 --max_length 160
python src/models/evaluate.py --dataset hate_combined --exp_name indicbertv2_hate_combined

# Phase 6: Cross-Dataset & Cross-Language Generalization Matrix (Base IndicBERTv2)
python src/evaluation/cross_dataset.py --prefix indicbertv2

# Phase 7: Leak-Free Domain-Adaptive Pretraining (DAPT) & Controlled Ablations
python src/models/domain_adaptation.py --epochs 2 --batch_size 8 --grad_accum 4 --max_length 160

for DS in indicsentiment thar dravidian hate_combined; do
  python src/models/train.py --dataset "$DS" --model_path Datasets/Pretraining_Adapted --exp_name "dapt_${DS}" --epochs 3 --batch_size 16 --grad_accum 1 --max_length 160
  python src/models/evaluate.py --dataset "$DS" --exp_name "dapt_${DS}"
done

# Phase 6 re-evaluation after DAPT
python src/evaluation/cross_dataset.py --prefix dapt

