# Phase 5: IndicBERTv2 Hate / Offensive Language Model

## Overview
Phase 5 fine-tunes the base **`ai4bharat/IndicBERTv2-MLM-only`** model individually and jointly across the Hate/Offensive datasets (`H1`–`H4`) using leak-free stratified splits.

## Corrections Applied
1. **Individual vs. Combined Experiment Separation**: Added `--dataset` (`dravidian`, `olid`, `thar`, `hate_combined`) and `--exp_name` flags to `src/models/train.py` and `src/models/evaluate.py`, saving isolated JSON logs under `results/experiments/`.
2. **Fixed Dravidian Ingestion & Labeling**: Recovered all Kannada, Malayalam, and Tamil rows (`43,259` train / `5,406` val / `5,643` test) after fixing trailing-tab parsing and excluding `not-<language>` rows.
3. **Per-Language & Weighted-F1 Evaluation**: `src/models/evaluate.py` logs Accuracy, Macro Precision/Recall/F1, **Weighted-F1**, per-language breakdowns (`kn`, `ml`, `ta`, `hi-en`), and dynamic comparison plots.

## Dataset Coverage (`H1`–`H4`)
- **H1 (`dravidian`)**: Completed (`results/experiments/indicbertv2_dravidian.json`).
- **H2 (`Hinglish` / `OLID`)**: `Hinglish-Offensive-Text-Classification` contains only `Hinglish_Profanity_List.csv` locally (tweets require author consent); `OLID` (`11,860` train / `1,318` val / `841` test) was trained as an English offensive transfer benchmark (`results/experiments/indicbertv2_olid.json`).
- **H3 (`thar`)**: Completed (`results/experiments/indicbertv2_thar.json`).
- **H4 (`hate_combined`)**: Completed (`results/experiments/indicbertv2_hate_combined.json`).

## Verified Held-Out Test Results (Base `IndicBERTv2`)
| Experiment | Held-Out `n` | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|---:|---:|
| **H1 `indicbertv2_dravidian`** | 5,643 | 0.8352 | 0.7577 | 0.8066 | 0.7760 | 0.8423 |
| **H2 `indicbertv2_olid` (en)** | 841 | 0.8335 | 0.7919 | 0.8115 | **0.8003** | 0.8362 |
| **H3 `indicbertv2_thar`** | 1,155 | 0.7567 | 0.7573 | 0.7580 | 0.7566 | 0.7569 |
| **H4 `indicbertv2_hate_combined`** | 6,798 | 0.8142 | 0.7621 | 0.8059 | 0.7767 | 0.8213 |

### Per-Language Breakdown (`H1` & `H4`)
| Model | Language | `n` | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---:|---:|---:|---:|
| `indicbertv2_dravidian` | `kn` | 555 | 0.7982 | 0.7618 | 0.8026 |
| `indicbertv2_dravidian` | `ml` | 944 | 0.9375 | 0.6282 | 0.9472 |
| `indicbertv2_dravidian` | `ta` | 4,144 | 0.8168 | 0.7729 | 0.8240 |
| `indicbertv2_hate_combined` | `hi-en` (`THAR`) | 1,155 | 0.7229 | 0.7213 | 0.7201 |
| `indicbertv2_hate_combined` | `kn` | 555 | 0.8000 | 0.7627 | 0.8039 |
| `indicbertv2_hate_combined` | `ml` | 944 | 0.9311 | 0.6168 | 0.9433 |
| `indicbertv2_hate_combined` | `ta` | 4,144 | 0.8149 | 0.7718 | 0.8225 |

### Key Finding (`RQ2`)
- Combining `THAR + Dravidian` (`H4`) slightly outperformed `H1` overall (`0.7767` vs. `0.7760` Macro-F1), **but dropped performance on `THAR` itself** (`0.7566` standalone → `0.7213` combined), reflecting the semantic gap between religious hate speech (`THAR`) and general offensive YouTube comments (`Dravidian`).
