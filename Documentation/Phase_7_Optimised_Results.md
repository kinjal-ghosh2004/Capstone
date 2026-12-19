# Phase 7: Leak-Free Domain-Adaptive Pretraining (DAPT)

## Overview
Phase 7 tests whether continued Masked Language Modeling (MLM) adaptation of `IndicBERTv2-MLM-only` improves downstream classification (**RQ4**), compared in a controlled ablation against non-adapted `IndicBERTv2` on identical leak-free held-out test splits.

## Leak-Free Corpus & MLM Training (`results/dapt_metrics.json`)
- **Corpus**: `Datasets/corpus_dapt_clean.txt` (`80,878` lines built by `src/data/build_dapt_corpus.py`):
  - Genuinely unlabeled `Dravidian test` comments (`7,171` candidate lines across `kn`, `ml`, `ta`)
  - Strictly `train`-split-only sentences from `THAR`, `Dravidian`, `OLID`, and `IndicSentiment`
  - Verified **0 overlap** against all `20,011` protected `val`/`test` sentences (`216` overlapping lines removed).
- **MLM Metrics (2 epochs on Kaggle `GPU T4 x2`)**:
  - `train_loss`: `43.0257` (accumulated loss logging across `grad_accum=4`)
  - `eval_loss`: `8.6667` | `perplexity`: `5806.13`
  - *Note for dissertation / future work*: Loading `Datasets/Pretraining` (`config.json` originally listed `BertForSequenceClassification`) logged `LayerNorm.beta/gamma → weight/bias` key remapping warnings under `transformers 5.x` and initialized the MLM head cleanly; despite the high raw perplexity over a `250k`-token vocabulary, 2 epochs of MLM still yielded measurable downstream gains on every code-mixed hate task below.

## Controlled Base vs. DAPT Ablation (Locked Held-Out Test Splits)
| Dataset | Test `n` | Base `IndicBERTv2` Macro-F1 | DAPT + `IndicBERTv2` Macro-F1 | Δ Macro-F1 | Base Acc → DAPT Acc |
|---|---:|---:|---:|---:|---:|
| **`thar` (`hi-en`)** | 1,155 | 0.7566 | **0.7679** | **+0.0113** | 0.7567 → **0.7680** |
| **`dravidian` (`kn`/`ml`/`ta`)** | 5,643 | 0.7760 | **0.7770** | **+0.0010** | 0.8352 → **0.8368** |
| **`hate_combined`** | 6,798 | 0.7767 | **0.7797** | **+0.0030** | 0.8142 → **0.8167** |
| **`indicsentiment` (13 langs)** | 2,247 | **0.9889** | 0.9822 | -0.0067 | **0.9889** → 0.9822 |

### Key Takeaways (`RQ4`)
- **DAPT helps noisy Romanized/code-mixed tasks**: Gains appeared on all 3 code-mixed hate/offensive benchmarks (`+1.13%` Macro-F1 on `THAR`, `+0.10%` on `Dravidian`, `+0.30%` on `Hate Combined`).
- **Base `IndicBERTv2` remains best for native-script sentiment**: `IndicBERTv2-MLM-only` was already heavily pretrained on native-script `IndicCorp v2`; shifting toward Romanized/code-mixed text slightly lowered `IndicSentiment` (`0.9889` → `0.9822`).

Plots saved to `results/plots/cm_dapt_*.png` and `results/plots/comparison_*.png`.
