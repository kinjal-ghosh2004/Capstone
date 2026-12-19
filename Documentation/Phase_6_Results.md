# Phase 6: Cross-Dataset & Cross-Language Evaluation

## Overview
Phase 6 evaluates zero-shot cross-dataset and cross-language generalization (**RQ3**) across locked held-out test sets using `src/evaluation/cross_dataset.py`.

## Verified Cross-Dataset Matrix (Macro-F1)
Full CSV logs: `results/cross_dataset_matrix_indicbertv2.csv` and `results/cross_dataset_matrix_dapt.csv`.

| Train Source → Test Target | Samples | Base `IndicBERTv2` Acc / Macro-F1 / W-F1 | DAPT + `IndicBERTv2` Acc / Macro-F1 / W-F1 |
|---|---:|---:|---:|
| `thar` → `THAR` (in-domain) | 1,155 | 0.7567 / **0.7566** / 0.7569 | 0.7680 / **0.7679** / 0.7681 |
| `thar` → `Dravidian (All)` | 5,643 | 0.7765 / **0.5014** / 0.7146 | 0.7836 / 0.4773 / 0.7077 |
| `thar` → `Dravidian (kn)` | 555 | 0.7261 / **0.5005** / 0.6475 | 0.7279 / 0.4830 / 0.6388 |
| `thar` → `Dravidian (ml)` | 944 | 0.9258 / 0.5077 / 0.9345 | 0.9449 / **0.5215** / 0.9449 |
| `thar` → `Dravidian (ta)` | 4,144 | 0.7493 / **0.4920** / 0.6768 | 0.7543 / 0.4640 / 0.6656 |
| `thar` → `OLID (en)` | 841 | 0.7027 / **0.5750** / 0.6778 | 0.6480 / 0.5664 / 0.6494 |
| `dravidian` → `THAR` | 1,155 | 0.5290 / **0.4942** / 0.4867 | 0.5152 / 0.4718 / 0.4632 |
| `dravidian` → `Dravidian (All)` (in-domain) | 5,643 | 0.8352 / 0.7760 / 0.8423 | 0.8368 / **0.7770** / 0.8435 |
| `dravidian` → `OLID (en)` | 841 | 0.7039 / **0.6795** / 0.7185 | 0.6409 / 0.6289 / 0.6583 |
| `olid` → `THAR` | 1,155 | 0.5853 / 0.5355 / 0.5441 | — |
| `olid` → `Dravidian (All)` | 5,643 | 0.7627 / 0.5292 / 0.7201 | — |
| `olid` → `OLID (en)` (in-domain) | 841 | 0.8335 / 0.8003 / 0.8362 | — |
| `hate_combined` → `THAR` | 1,155 | 0.7229 / **0.7213** / 0.7201 | 0.7238 / 0.7212 / 0.7197 |
| `hate_combined` → `Dravidian (All)` | 5,643 | 0.8329 / 0.7743 / 0.8405 | 0.8357 / **0.7769** / 0.8429 |
| `hate_combined` → `OLID (en)` | 841 | 0.6587 / **0.6431** / 0.6761 | 0.5862 / 0.5821 / 0.6003 |

## Key Findings
- **Sharp cross-domain drop**: In-domain Macro-F1 (`0.757–0.800`) drops to `~0.47–0.54` across Indian code-mixed pairs (`THAR ↔ Dravidian`), confirming strong dataset/domain shift and task definition differences.
- **English overlap aids transfer**: `Dravidian → OLID (en)` achieves `0.6795` Macro-F1 (Base), reflecting English lexical overlap in code-mixed comments.
- **DAPT trade-off**: Domain adaptation improved in-domain code-mixed accuracy/F1 (`THAR`, `Dravidian`, `Hate Combined`) while slightly reducing zero-shot cross-dataset transfer to out-of-domain English (`OLID`).

Heatmaps saved to `results/plots/cross_dataset_heatmap_indicbertv2.png` and `results/plots/cross_dataset_heatmap_dapt.png`.
