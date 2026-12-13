# Phase 0: Project Setup & Dataset Audit

## Overview
Phase 0 establishes the Python/CUDA ML environment, verifies the base pretrained model identity, and conducts a UTF-8–safe dataset audit across all acquired files in `Datasets/`.

## Tasks Completed
1. **Environment & Model Verification**
   - Virtual environment (`.venv`) configured with PyTorch (`2.5.1+cu121`), Transformers (`5.16.1`), Datasets (`5.0.1`), Scikit-learn (`1.9.1`), Pandas, Matplotlib, Seaborn, NLTK, and Gradio (`6.26.0`) in `requirements.txt`.
   - Verified local pretrained base model at `Datasets/Pretraining/`: **`ai4bharat/IndicBERTv2-MLM-only`** (`bert` architecture, 12 layers, 768 hidden, 250k vocabulary, 278M parameters) rather than `ai4bharat/indic-bert` (ALBERT).

2. **Automated Dataset Audit (`src/audit.py`)**
   - Audited **45 dataset files** across `Datasets/Hate Speech Training/` and `Datasets/Sentiment Training/` with UTF-8 decoding and trailing-tab cleanup.
   - Recorded format, sample count, columns, text/label columns, language, script composition, split name, label definitions, class distribution, missing values, duplicates, and average/max character length.
   - Output saved to `results/dataset_audit.csv`.

## Acquired Dataset Status
- **THAR (`THAR-Dataset.csv`)**: 11,549 Hindi-English YouTube comments (`AntiReligion`: 5,454; `Non-AntiReligion`: 6,095; `SubTask2`: Islam/Hinduism/Christianity/None).
- **Dravidian-Offensive-Language-Identification**:
  - Kannada (`train`: 6,217; `dev`: 777; unlabeled `test`: 778)
  - Malayalam (`train`: 16,010; `dev`: 1,999; unlabeled `test`: 2,001)
  - Tamil (`train`: 35,139; `dev`: 4,388; unlabeled `test`: 4,392)
  - **OLID** (English offensive tweets: `train`: 13,240; `test`: 860 with `labels-levela.csv`).
- **Hinglish-Offensive-Text-Classification (HOT)**: Only `Hinglish_Profanity_List.csv` (209 entries) is locally available; tweet text requires author consent per repository policy.
- **IndicSentiment**: 13 Indian languages (`validation`: 2,028 samples across 13 files; `test`: 13,000 samples across 13 files, with 26 missing-label rows in `test`).
- **GLUECoS**: Only tweet ID files and preprocessing scripts are locally present; labeled tweets were not fetched (`download_data.sh` requires Twitter API keys).

## Conclusion
All local datasets are audited with full schema, split, script, and class-distribution visibility in `results/dataset_audit.csv`.
