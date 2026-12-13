# Correction Plan: Phases 0 to 7

This document specifies the exact engineering, data-hygiene, experimental, and documentation corrections required to align **Phases 0–7** of the project with [Capstone_Project_Plan.md](Capstone_Project_Plan.md) and eliminate data leakage, label corruption, and incomparable benchmarks.

---

## 1. Alignment with Master Project Plan

`Documentation/Phase_3.md` through `Documentation/Phase_7_Optimised_Results.md` diverged from the phase numbering in `Capstone_Project_Plan.md` (inserting Tokenization as Phase 3 and Zero-Shot as Phase 4 while skipping Classical/Neural Baselines as a phase doc, Sentiment/Hate individual experiments, and Cross-Dataset Evaluation). All phase records and scripts will be realigned to the canonical phase numbers:

- **Phase 0**: Project Setup & Dataset Audit (`src/audit.py`, `results/dataset_audit.csv`)
- **Phase 1**: Dataset Exploration & Label Standardization (`src/eda.py`, `src/data/label_mapping.py`, `results/hate_eda/`, `results/sentiment_eda/`)
- **Phase 2**: Data Cleaning, Preprocessing & Tokenization (`src/data/preprocessing.py`, `src/data/loaders.py`, `src/data/splits.py`, `src/data/tokenize_utils.py`)
- **Phase 3**: Classical, Neural & Zero-Shot Baselines (`src/models/baseline.py`, `src/models/classical_baselines.py`, `src/models/bilstm_baseline.py`)
- **Phase 4**: IndicBERTv2 Sentiment Baseline (`S1`, `S2`, `S3` via `src/models/train.py` & `src/evaluation/metrics.py`)
- **Phase 5**: IndicBERTv2 Hate/Offensive Model (`H1`, `H2`, `H3`, `H4` via `src/models/train.py`)
- **Phase 6**: Cross-Dataset & Cross-Language Evaluation (`src/evaluation/cross_dataset.py`)
- **Phase 7**: Code-Mixed Domain Adaptation (`src/models/domain_adaptation.py`, leak-free DAPT corpus, controlled Base vs. DAPT ablation)

---

## 2. Detailed Corrections by Phase

### Phase 0 — Setup, Model Identity & Dataset Audit
1. **Correct model identity & dependencies**:
   - Update documentation (`Phase_3.md` / `Phase_2.md`, `README.md`) and log strings (`src/test_tokenizer.py`) to accurately reflect **`ai4bharat/IndicBERTv2-MLM-only`** (`model_type: "bert"`, 250k vocab, 278M params) instead of `ai4bharat/indic-bert` (ALBERT).
   - Add `scikit-learn` (required by baseline and evaluation scripts) to `requirements.txt`.
2. **Document external dataset status explicitly**:
   - **GLUECoS**: Only `ID_Files/` and `Preprocess_Scripts/` exist locally (tweets require Twitter API credentials via `download_data.sh`). Keep a ready-to-use loader in `loaders.py` if processed data is added, and explicitly record its absence in `dataset_audit.csv`.
   - **Hinglish-Offensive-Text-Classification (HOT)**: Only `Hinglish_Profanity_List.csv` (209 entries) exists locally due to Twitter distribution restrictions. Incorporate the profanity lexicon into EDA/audit and error analysis rather than fabricating tweet text.
   - **OLID**: Present on disk (`13,240` train + `860` test tweets); include it in audit, loaders, and cross-dataset/transfer evaluation (`H2/H4` auxiliary English offensive dataset).
3. **Fix `src/audit.py`**:
   - Read CSV/TSV with `encoding='utf-8'` (fallback `latin-1`) so Indic scripts are not corrupted.
   - Record all 14 planned fields: `Directory`, `File`, `Format`, `Samples`, `Columns`, `Text_Column`, `Label_Column`, `Language_or_Script`, `Label_Definitions`, `Class_Distribution`, `Split`, `Missing_Values`, `Duplicate_Samples`, `Avg_Length`, `Max_Length`.
   - Regenerate and persist `results/dataset_audit.csv`.

### Phase 1 — Exploratory Data Analysis & Label Harmonization
1. **Fix `src/data/label_mapping.py`**:
   - **Fix Dravidian non-target-language mislabeling**: `not-Kannada`, `not-malayalam`, and `not-Tamil` mean *"comment is not in the intended language"* (not "Non-Offensive"). Map them to `None` (exclude from offensive/non-offensive training) instead of `0`.
   - **Fix Sentiment class count**: `IndicSentiment` contains only `Positive` (`0`) and `Negative` (`1`) across all 13 languages (`0` `Neutral` samples in `validation` and `test`; `26` malformed `None` rows in `test`). Configure Sentiment tasks dynamically (`num_labels=2` for IndicSentiment; `3` only when a 3-class dataset such as GLUECoS is present) so no phantom 3rd class inflates/deflates Macro-F1.
   - **Preserve original semantics**: Retain `original_label`, `dataset`, `language`, and `subtask2` (for THAR religious targets) alongside harmonized binary labels so incompatible definitions (religious hate vs. general offensive insult) are explicitly tracked and never silently conflated.
2. **Upgrade `src/eda.py`**:
   - Analyze **all** available labeled splits (`THAR`, `Dravidian train+dev` per language, `OLID train+test`, `IndicSentiment validation+test` across all 13 languages).
   - Fix emoji counting by checking Unicode emoji codepoint blocks (`\U0001F300-\U0001FAFF`, `\u2600-\u27BF`, etc.) instead of `[^\w\s,...]`, which falsely matched Indic combining vowel signs (matras).
   - Compute script composition (Latin vs. Indic-Unicode character ratio / code-mixing proxy), repeated-character counts, punctuation patterns, profanity-lexicon hit rate (using `Hinglish_Profanity_List.csv`), and top vocabulary terms.
   - Regenerate and persist all JSON stats and plots under `results/hate_eda/` and `results/sentiment_eda/`.

### Phase 2 — Cleaning, Preprocessing, Splits & Tokenization
1. **Fix `src/data/preprocessing.py`**:
   - Execute `normalize_text` **before** `drop_duplicates(subset=[text_col])` so case/whitespace/elongation duplicates are properly caught.
   - Handle duplicate texts with conflicting labels deterministically (drop ambiguous duplicates and log count).
   - Standardize elongation normalization (`(.)\1{2,} -> \1\1`) and document it accurately.
2. **Upgrade `src/data/loaders.py` & create `src/data/splits.py`**:
   - Add loaders for `OLID` (`load_olid`) and optional `GLUECoS` (`load_gluecos` if `Processed_Data` exists), and log skipped malformed lines in `load_dravidian`.
   - Retain columns: `['text', 'label', 'original_label', 'dataset', 'language', 'split']`.
   - Create **leak-free, deterministic 3-way stratified splits (`train` / `val` / `test`)** saved under `Datasets/processed/` (`hate_thar`, `hate_dravidian`, `hate_olid`, `hate_combined`, `sentiment_indic`):
     - Use official splits where available (`Dravidian train`, `Dravidian dev` split or held-out, `OLID train` -> train/val & `OLID test` -> test, `IndicSentiment validation` -> train/val & `test` -> held-out test, or stratified 80/10/10 on THAR and combined datasets).
     - Ensure **zero overlap** between `train`, `val`, and `test` by normalized text.
3. **Fix `src/data/tokenize_utils.py`**:
   - Default `MODEL_NAME` to `Datasets/Pretraining` (base IndicBERTv2), allow passing `--model_name` cleanly, and remove `use_fast=False` (matches `PreTrainedTokenizerFast`).
   - Support dynamic padding (`padding=False` in `tokenize_dataset` when using `DataCollatorWithPadding`, with an explicit `padding='max_length'` flag only for standalone DataLoader tests).

### Phase 3 — Classical, Neural & Zero-Shot Baselines
1. **Create `src/evaluation/metrics.py`**:
   - Centralize metric computation: `accuracy`, `macro_precision`, `macro_recall`, `macro_f1`, `weighted_f1`, per-class `classification_report`, and confusion matrix plotting.
2. **Fix `src/models/baseline.py` (Zero-Shot)**:
   - Always load raw base IndicBERTv2 (`Datasets/Pretraining`), never `Pretraining_Adapted`.
   - Evaluate on the **exact same held-out `test` splits** used by all fine-tuned models and save to `results/baseline_metrics.txt`.
3. **Fix `src/models/classical_baselines.py` & `src/models/bilstm_baseline.py`**:
   - Run TF-IDF+LR, TF-IDF+SVM, and BiLSTM on the **identical Train / Val / Held-out Test splits** for THAR, Dravidian, THAR+Dravidian, OLID, and IndicSentiment.
   - Upgrade `bilstm_baseline.py` with a proper validation split for early stopping, dropout (`0.3`), character/subword-friendly tokenization or larger epoch budget with best-val checkpointing, and record **Weighted-F1** alongside Macro-F1.
   - Save unified baseline results to `results/classical_baseline_metrics.txt` and `results/plots/`.

### Phases 4 & 5 — Individual & Combined IndicBERTv2 Fine-Tuning
1. **Fix `src/models/train.py` & `src/models/evaluate.py`**:
   - Eliminate test-set leakage: train on `train`, run `EarlyStoppingCallback` and `load_best_model_at_end` on `val`, and evaluate **only** on the unseen held-out `test` split.
   - Add `--dataset` (`thar`, `dravidian`, `olid`, `hate_combined`, `indicsentiment`, `gluecos`) and `--model_path` (base vs. adapted) CLI arguments, plus `--output_dir` so checkpoints from different experiments (`experiments/` or `results/models/<exp_name>/`) never overwrite one another.
   - Fix `CustomTrainer.compute_loss` to cast `class_weights` to `logits.dtype` under FP16.
   - Remove hardcoded baseline arrays and 0-support workarounds in `evaluate.py`; dynamically read actual baseline metrics and compute true `Accuracy`, `Macro-F1`, and `Weighted-F1` on held-out `test`.
2. **Run Phase 4 & 5 experiments (Base IndicBERTv2)**:
   - **Sentiment**: `S2` (IndicSentiment full 13-language train/val/test, 2-class). (`S1`/`S3` executed if GLUECoS tweets are supplied, otherwise explicitly logged as blocked on missing Twitter data.)
   - **Hate/Offensive**: `H1` (Dravidian), `H2` (OLID transfer/auxiliary; HOT logged as profanity-lexicon-only), `H3` (THAR), `H4` (Combined THAR+Dravidian).

### Phase 6 — Cross-Dataset & Cross-Language Evaluation
1. **Implement `src/evaluation/cross_dataset.py`**:
   - Evaluate cross-dataset generalization without re-training on target:
     - `Train THAR → Test Dravidian` and `Train Dravidian → Test THAR`
     - `Train OLID → Test THAR / Dravidian` and `Train Dravidian → Test OLID`
   - Evaluate cross-language generalization:
     - Dravidian per-language breakdown (`kn`, `ml`, `ta`) and leave-one-language-out or cross-language matrix.
     - IndicSentiment per-language breakdown across all 13 languages (and Indo-Aryan vs. Dravidian language-group generalization).
   - Save generalization matrix to `results/cross_dataset_matrix.csv` and `results/plots/cross_dataset_heatmap.png`.

### Phase 7 — Leak-Free Domain Adaptation (DAPT) & Ablation
1. **Build a leak-free DAPT corpus (`src/data/build_dapt_corpus.py`)**:
   - Combine genuinely unlabeled text (`Dravidian test` splits: `7,171` unlabeled comments + `GLUECoS all_roman.txt` filtered sentences if applicable) and **strictly `train`-split-only texts** (guaranteeing **0% overlap** with any `val` or `test` sample via exact normalized-text hash exclusion). Save to `Datasets/corpus_dapt_clean.txt` (do **not** claim 500k+ lines unless an external corpus of that size is actually supplied).
2. **Update `src/models/domain_adaptation.py`**:
   - Point to `Datasets/corpus_dapt_clean.txt`, verify zero overlap with held-out splits at runtime, log MLM train/eval loss and perplexity to `results/dapt_metrics.json`, and save adapted weights to `Datasets/Pretraining_Adapted`.
3. **Controlled Base vs. DAPT Ablation**:
   - Fine-tune `Datasets/Pretraining_Adapted` on the **exact same** `train/val/test` splits used in Phases 4 & 5 (`H1`, `H3`, `H4`, `S2`) and compare directly against non-adapted `IndicBERTv2`.
4. **Reconcile Phase Documentation (`Documentation/Phase_0.md`–`Phase_7.md`) & `README.md`**:
   - Update all numbers, phase titles, corpus sizes, and model architecture descriptions to match actual verified runs.

