# Sentiment Analysis and Hate Speech Detection in Code-Mixed Indian Languages

An NLP research and engineering pipeline built around **`ai4bharat/IndicBERTv2-MLM-only`** (278M parameters, 250k vocabulary) for **Sentiment Analysis** and **Hate/Offensive Language Detection** on code-mixed and multilingual Indian-language text.

---

## 📊 Current Project Status

| Phase Range | Status | Summary |
|---|---|---|
| **Phases 0–3** (Audit, EDA, Leak-Free Splits, Baselines) | **Completed & Verified** | Audited 45 files; cleaned label mappings; built zero-overlap stratified `train`/`val`/`test` splits & clean DAPT corpus; ran Zero-Shot, TF-IDF, and BiLSTM baselines |
| **Phases 4–7** (Single-Task Fine-Tuning, Cross-Dataset Eval, DAPT) | **Completed & Verified** | Trained & evaluated Base `IndicBERTv2` (`S2`, `H1`–`H4`, `OLID`), Phase 6 cross-dataset generalization matrices, and Phase 7 leak-free DAPT + ablations on Kaggle `GPU T4 x2` |
| **Phases 8–16** (MTL, Error Analysis, XAI, Robustness, Gradio App, Dissertation) | **Planned / Next** | Full technical blueprint in [Documentation/Plan_Implementation_Phases_8_to_16.md](Documentation/Plan_Implementation_Phases_8_to_16.md) |

---

## 🏆 Held-Out Test Results (Leak-Free Splits)

All models were trained on `train`, tuned/early-stopped strictly on `val`, and evaluated once on locked held-out `test` splits.

### 1. Sentiment Analysis — `IndicSentiment` (13 Indian Languages, Binary, `n = 2,247`)

| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| Zero-Shot `IndicBERTv2` | 0.4918 | 0.3634 | 0.3615 |
| BiLSTM | 0.7873 | 0.7871 | 0.7872 |
| TF-IDF + Logistic Regression | 0.8442 | 0.8442 | 0.8442 |
| TF-IDF + SVM (`LinearSVC`) | 0.8527 | 0.8527 | 0.8527 |
| **Base `IndicBERTv2` (Fine-Tuned)** | **0.9889** | **0.9889** | **0.9889** |
| DAPT + `IndicBERTv2` | 0.9822 | 0.9822 | 0.9822 |

<p align="center">
  <img src="results/plots/comparison_indicsentiment.png" height="300" alt="IndicSentiment Comparison"/>
  <img src="results/plots/cm_indicbertv2_indicsentiment.png" height="300" alt="IndicSentiment Confusion Matrix"/>
</p>

### 2. Hate & Offensive Language Detection

| Dataset (Held-Out `n`) | Zero-Shot Macro-F1 | BiLSTM Macro-F1 | TF-IDF + LR Macro-F1 | TF-IDF + SVM Macro-F1 | Base `IndicBERTv2` Macro-F1 | DAPT + `IndicBERTv2` Macro-F1 | Best Accuracy / Weighted-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **THAR (`hi-en`, `n = 1,155`)** | 0.3324 | 0.7121 | 0.7362 | 0.7102 | 0.7566 | **0.7679** | 0.7680 / 0.7681 |
| **Dravidian (`kn`/`ml`/`ta`, `n = 5,643`)** | 0.2375 | 0.7486 | 0.7634 | 0.7734 | 0.7760 | **0.7770** | 0.8368 / 0.8435 |
| **Hate Combined (`THAR + Dravidian`, `n = 6,798`)** | 0.2618 | 0.7482 | 0.7708 | 0.7768 | 0.7767 | **0.7797** | 0.8167 / 0.8237 |
| **OLID (`en`, `n = 841`)** | 0.2232 | 0.6518 | 0.7232 | 0.7050 | **0.8003** | — | 0.8335 / 0.8362 |

<p align="center">
  <img src="results/plots/comparison_thar.png" height="270" alt="THAR Comparison"/>
  <img src="results/plots/comparison_hate_combined.png" height="270" alt="Hate Combined Comparison"/>
  <img src="results/plots/cm_dapt_hate_combined.png" height="270" alt="DAPT Hate Combined CM"/>
</p>

### 3. Phase 6 — Cross-Dataset & Cross-Language Generalization (Macro-F1)

| Train Source → Test Target | Base `IndicBERTv2` | DAPT + `IndicBERTv2` |
|---|---:|---:|
| `THAR` → `Dravidian (All)` | **0.5014** | 0.4773 |
| `THAR` → `OLID (en)` | **0.5750** | 0.5664 |
| `Dravidian` → `THAR` | **0.4942** | 0.4718 |
| `Dravidian` → `OLID (en)` | **0.6795** | 0.6289 |
| `OLID (en)` → `THAR` / `Dravidian` | 0.5355 / 0.5292 | — |
| `Hate Combined` → `THAR` / `Dravidian` | 0.7213 / 0.7743 | 0.7212 / **0.7769** |

<p align="center">
  <img src="results/plots/cross_dataset_heatmap_indicbertv2.png" height="280" alt="Cross-Dataset Heatmap (Base)"/>
  <img src="results/plots/cross_dataset_heatmap_dapt.png" height="280" alt="Cross-Dataset Heatmap (DAPT)"/>
</p>

### 4. Phase 7 — Leak-Free DAPT Observations
- **Corpus**: `Datasets/corpus_dapt_clean.txt` (`80,878` lines from unlabeled Dravidian competition test files + `train`-split-only texts; verified `0` overlap against `20,011` `val`/`test` sentences).
- **Impact**: DAPT improved all code-mixed Hate/Offensive tasks (`+1.13%` Macro-F1 on THAR, `+0.10%` on Dravidian, `+0.30%` on Hate Combined), whereas native-script `IndicSentiment` remained highest with Base `IndicBERTv2` (`0.9889` vs. `0.9822`).

---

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
Run on Kaggle (`GPU T4 x2`) or Colab (`T4`):
```bash
bash scripts/run_phases_4_to_7.sh
```
*(Or execute `model-train.ipynb` on Kaggle.)*

---

## 📂 Repository Structure
- `src/audit.py`, `src/eda.py`: Dataset audit and code-mixed EDA.
- `src/data/`: Label harmonization (`label_mapping.py`), normalization (`preprocessing.py`), dataset loaders (`loaders.py`), deterministic 3-way splits (`splits.py`), leak-free DAPT corpus builder (`build_dapt_corpus.py`), and tokenization (`tokenize_utils.py`).
- `src/models/`: Zero-shot (`baseline.py`), classical (`classical_baselines.py`), BiLSTM (`bilstm_baseline.py`), IndicBERTv2 trainer (`train.py`), evaluator (`evaluate.py`), and DAPT (`domain_adaptation.py`).
- `src/evaluation/`: Shared metrics (`metrics.py`) and cross-dataset evaluation (`cross_dataset.py`).
- `scripts/run_phases_4_to_7.sh` & `model-train.ipynb`: End-to-end Phases 4–7 GPU runner.
- `results/`: Saved audit CSV, EDA outputs, baseline logs, `experiments/*.json`, `cross_dataset_matrix_*.csv`, and `plots/` (`results/models/` excluded from Git).
- `Documentation/`: [Capstone_Project_Plan.md](Documentation/Capstone_Project_Plan.md), [Plan_Correction_Phases_0_to_7.md](Documentation/Plan_Correction_Phases_0_to_7.md), [Plan_Implementation_Phases_8_to_16.md](Documentation/Plan_Implementation_Phases_8_to_16.md), and phase reports (`Phase_0.md`–`Phase_7_Optimised_Results.md`).
