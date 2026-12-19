# Phase 8: Multi-Task Learning (`MultiTaskIndicBERT`)

## Objective
Evaluate **RQ5**: *Does jointly learning Sentiment Analysis and Hate/Offensive Language Detection with a shared `IndicBERTv2` encoder improve predictive performance or cross-language robustness compared to independently fine-tuned single-task models?*

## Architecture (`src/models/multitask.py`)
```text
Code-Mixed / Indic Text
          │
          ▼
Shared IndicBERTv2 Encoder (AutoModel, hidden_size=768)
          │  [CLS] / Mean Pooling + Dropout(0.1)
          ├───────────────────────────┐
          ▼                           ▼
Sentiment Head (768 → 2)     Hate/Offensive Head (768 → 2)
```
- Saves self-contained `best_model/` containing `model.safetensors`, `config.json`, `multitask_config.json`, and tokenizer files (~1.06 GB total, no `optimizer.pt` bloat).

## Training Pipeline (`src/training/train_multitask.py`)
- **Task Datasets**: `indicsentiment` (`10,481` train / `2,246` val / `2,247` test) and `hate_combined` (`52,493` train / `6,561` val / `6,798` test; also supports `thar` or `dravidian`).
- **Balanced Alternating Batches**: Temperature-scaled proportional sampling ($p_t \propto N_t^{1/T}$, default $T=2.0$) ensures the smaller Sentiment dataset is sampled regularly alongside Hate/Offensive batches.
- **Loss & Regularization**: Inverse-frequency per-task class weights, FP16 mixed precision, `AdamW` (`lr=2e-5`), cosine warmup schedule, gradient clipping (`1.0`).
- **Early Stopping**: Validation-only early stopping on mean Macro-F1: $\frac{1}{2}(\text{F1}_{\text{sent}} + \text{F1}_{\text{hate}})$.
- **Locked Test Logging**: Writes `results/experiments/<exp_name>_sentiment.json`, `<exp_name>_hate.json`, `<exp_name>.json`, and confusion matrices to `results/plots/`.

## Running on Kaggle
```bash
bash scripts/run_phase_8_mtl.sh
```
Experiments executed:
1. **`mtl_base`** — initialized from `Datasets/Pretraining`
2. **`mtl_dapt`** — initialized from `Datasets/Pretraining_Adapted` (attach your Phase 7 `Pretraining_Adapted` Kaggle Dataset if running in a fresh notebook)

*(Populate held-out test comparison table here after Kaggle runs finish.)*
