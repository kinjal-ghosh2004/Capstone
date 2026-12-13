# Sentiment Analysis and Hate Speech Detection in Code-Mixed Indian Languages

An NLP research and engineering pipeline built around **`ai4bharat/IndicBERTv2-MLM-only`** (278M parameters, 250k vocabulary) for **Sentiment Analysis** and **Hate/Offensive Language Detection** on code-mixed and multilingual Indian-language text.

## 📊 Current Project Status (Post Phases 0–7 Remediation)

- **Phases 0–3 (Completed & Verified Locally)**:
  - Audited 45 dataset files (`results/dataset_audit.csv`), fixed UTF-8/trailing-tab parsing, and corrected Dravidian `not-<lang>` and 2-class `IndicSentiment` label mappings.
  - Built deterministic, leak-free 3-way stratified splits (`train` / `val` / `held-out test`) under `Datasets/processed/` and a leak-free DAPT corpus (`Datasets/corpus_dapt_clean.txt`, 80,878 lines, 0 overlap with `20,011` val/test texts).
  - Evaluated **Zero-Shot IndicBERTv2**, **TF-IDF + Logistic Regression**, **TF-IDF + LinearSVC**, and **BiLSTM** on identical held-out test splits:

| Dataset | Test Split `n` | Zero-Shot Macro-F1 | BiLSTM Macro-F1 | TF-IDF + LR Macro-F1 | TF-IDF + SVM Macro-F1 |
|---|---:|---:|---:|---:|---:|
| **THAR (Hate)** | 1,155 | 0.3324 | 0.7121 | **0.7362** | 0.7102 |
| **Dravidian (Offensive)** | 5,643 | 0.2375 | 0.7486 | 0.7634 | **0.7734** |
| **Hate Combined** | 6,798 | 0.2618 | 0.7482 | 0.7708 | **0.7768** |
| **OLID (English)** | 841 | 0.2232 | 0.6518 | **0.7232** | 0.7050 |
| **IndicSentiment (13 langs)** | 2,247 | 0.3634 | 0.7871 | 0.8442 | **0.8527** |

- **Phases 4–7 (Pipelines Fixed & Verified; Ready for Full GPU Run)**:
  - Leak-free fine-tuning (`src/models/train.py`), evaluation (`src/models/evaluate.py`), cross-dataset evaluation (`src/evaluation/cross_dataset.py`), and DAPT (`src/models/domain_adaptation.py`) are ready to execute end-to-end on Kaggle `T4 x2` / Colab `T4` via `scripts/run_phases_4_to_7.sh`. *(Earlier Phase 6/7 numbers were deprecated after identifying DAPT and validation/test leakage.)*
- **Phases 8–16 (Planned)**:
  - Detailed implementation blueprint available in [Documentation/Plan_Implementation_Phases_8_to_16.md](Documentation/Plan_Implementation_Phases_8_to_16.md).

## 🚀 Reproducing the Pipeline

### 1. Setup Environment
```bash
pip install -r requirements.txt
```

### 2. Phases 0–3 (Audit, EDA, Leak-Free Splits & Baselines)
```bash
python src/audit.py
python src/eda.py
python -m src.data.splits
python -m src.data.build_dapt_corpus
python src/models/classical_baselines.py
python src/models/bilstm_baseline.py
python src/models/baseline.py
```

### 3. Phases 4–7 (Fine-Tuning, Cross-Dataset Evaluation & DAPT)
Run `bash scripts/run_phases_4_to_7.sh` on Kaggle (`GPU T4 x2`) or Colab (`T4`), or run individual stages:
```bash
# Single-task fine-tuning (Base IndicBERTv2)
python src/models/train.py --dataset thar --epochs 3 --batch_size 16 --grad_accum 1
python src/models/evaluate.py --dataset thar --exp_name indicbertv2_thar

# Cross-dataset evaluation (Phase 6)
python src/evaluation/cross_dataset.py --prefix indicbertv2

# Leak-free Domain-Adaptive Pretraining (Phase 7)
python src/models/domain_adaptation.py --epochs 2 --batch_size 8 --grad_accum 4
python src/models/train.py --dataset thar --model_path Datasets/Pretraining_Adapted --exp_name dapt_thar
```

## 📂 Repository Structure
- `src/audit.py`, `src/eda.py`: Dataset audit and code-mixed EDA.
- `src/data/`: Label harmonization (`label_mapping.py`), normalization (`preprocessing.py`), dataset loaders (`loaders.py`), deterministic 3-way splits (`splits.py`), leak-free DAPT corpus builder (`build_dapt_corpus.py`), and tokenization (`tokenize_utils.py`).
- `src/models/`: Zero-shot (`baseline.py`), classical (`classical_baselines.py`), BiLSTM (`bilstm_baseline.py`), IndicBERTv2 trainer (`train.py`), evaluator (`evaluate.py`), and DAPT (`domain_adaptation.py`).
- `src/evaluation/`: Shared metrics (`metrics.py`) and cross-dataset evaluation (`cross_dataset.py`).
- `scripts/run_phases_4_to_7.sh`: End-to-end Phases 4–7 GPU runner.
- `Documentation/`: Master plan, correction/implementation plans, and updated phase logs.
