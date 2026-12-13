# Phase 2: Data Cleaning, Preprocessing, Splits & Tokenization

## Overview
Phase 2 establishes a leak-free, code-mixed-preserving preprocessing pipeline, deterministic 3-way stratified splits (`train` / `val` / `test`), and dynamic-padding tokenization for `IndicBERTv2`.

## Tasks Completed
1. **Preprocessing (`src/data/preprocessing.py`)**
   - `normalize_text()` lowercases text, strips HTML tags, collapses excessive 3+ repeated characters to 2 (`(.)\1{2,} -> \1\1`), and normalizes whitespace while retaining emojis, hashtags, mentions, slang, and punctuation.
   - Fixed deduplication order in `preprocess_dataframe()`: normalization runs **before** duplicate removal, and duplicate texts with conflicting labels are removed cleanly.
   - Added `detect_script_profile()` covering Latin, Devanagari/Indic blocks (`\u0900-\u0DFF`), Perso-Arabic/Urdu (`\u0600-\u06FF`), and Meitei (`\uABC0-\uABFF`).

2. **Metadata-Preserving Loaders (`src/data/loaders.py`)**
   - Fixed trailing-tab parsing in `load_dravidian()` (`rstrip("\r\n\t")`), recovering all Malayalam (`14,723` train / `1,836` dev) and Tamil (`33,685` train / `4,216` dev) rows while logging `not-<lang>` exclusions.
   - Added `load_olid()` and `load_gluecos_sentiment()` (gracefully optional if processed tweets are absent).
   - Preserved `['text', 'label', 'original_label', 'dataset', 'language', 'split']` across all loaders.

3. **Leak-Free 3-Way Stratified Splits (`src/data/splits.py`)**
   - Built deterministic `train` / `val` / `test` JSONL splits under `Datasets/processed/` with **verified zero normalized-text overlap** across splits:
     - `thar`: 9,236 train / 1,155 val / 1,155 test
     - `dravidian`: 43,259 train / 5,406 val / 5,643 test (official `dev` held out as locked test)
     - `hate_combined` (THAR + Dravidian): 52,493 train / 6,561 val / 6,798 test
     - `olid`: 11,860 train / 1,318 val / 841 test (official `testset-levela` held out as locked test)
     - `indicsentiment`: 10,481 train / 2,246 val / 2,247 test (stratified by language + label across all 13 languages)

4. **Tokenization & Dynamic Padding (`src/data/tokenize_utils.py`)**
   - Defaulted `DEFAULT_BASE_MODEL` to `Datasets/Pretraining` (`ai4bharat/IndicBERTv2-MLM-only`) and used the fast tokenizer (`PreTrainedTokenizerFast`).
   - Enabled true dynamic padding (`padding=False` during `dataset.map`) paired with `DataCollatorWithPadding`, while retaining static-padding option for standalone DataLoader unit checks (`src/test_tokenizer.py`).

## Verification
- Passed `src/test_loaders.py` and `src/test_tokenizer.py`.
