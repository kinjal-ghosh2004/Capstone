# Phase 1: Dataset Exploration & Label Standardization

## Overview
Phase 1 performs Exploratory Data Analysis (EDA) across all available splits and defines semantically sound label harmonizations that avoid silently mislabeling non-target-language comments or phantom classes.

## Tasks Completed
1. **Corrected Label Harmonization (`src/data/label_mapping.py`)**
   - **Sentiment (`IndicSentiment`)**: Verified that `IndicSentiment` contains **only `Positive` (0) and `Negative` (1)** across all 13 languages (`0` `Neutral` samples in `validation` and `test`; 26 malformed `None` rows in `test` filtered out). Sentiment classification on `IndicSentiment` therefore uses `num_labels=2`, while `Neutral: 2` is reserved strictly for 3-class datasets (e.g., GLUECoS if acquired).
   - **Hate / Offensive (`THAR`, `Dravidian`, `OLID`)**:
     - `0 (Non-Offensive / Non-Hate)`: `Not_offensive`, `Non-AntiReligion`, `NOT`
     - `1 (Offensive / Hate)`: `Offensive_Targeted_Insult_{Group,Individual,Other}`, `Offensive_Untargetede`, `AntiReligion`, `OFF`
     - **Critical Correction**: Excluded `not-Kannada`, `not-malayalam`, and `not-Tamil` (`None`) instead of mapping them to `0`, because per the dataset specification they denote *comments not in the target language* rather than non-offensive content.
     - Preserved `original_label`, `dataset`, `language`, and `split` metadata alongside harmonized integer labels.

2. **Exploratory Data Analysis (`src/eda.py`)**
   - Analyzed `THAR` (11,546 cleaned), `Dravidian_Combined` (`train+dev`, 55,205 cleaned across `kn`/`ml`/`ta`), `OLID` (`train+test`, 14,025 cleaned), and `IndicSentiment_Full` (`validation+test`, 14,974 cleaned across 13 languages).
   - Computed Unicode-accurate emoji counts, script profiles (`Roman/Latin`, `Indic-Script`, `Mixed-Script`), punctuation counts, top-20 vocabulary frequencies, and `Hinglish_Profanity_List.csv` hit rates (`528` in THAR, `277` in Dravidian).
   - Saved JSON statistics and class-distribution plots to `results/hate_eda/` and `results/sentiment_eda/`.

## Key Findings from EDA
- **THAR** is predominantly Romanized/mixed Hindi-English (`8,873` Roman/Latin, `2,187` Indic-Script, `483` Mixed-Script) with `6,141` emojis.
- **Dravidian** is heavily Romanized/mixed (`40,921` Roman/Latin, `9,567` Indic-Script, `4,708` Mixed-Script) and strongly class-imbalanced (`44,182` Non-Offensive vs. `11,023` Offensive).
- **IndicSentiment** is overwhelmingly native Indic script (`12,839` Indic-Script, plus Urdu Perso-Arabic and `983` Mixed-Script) and balanced (`7,539` Positive vs. `7,435` Negative).
