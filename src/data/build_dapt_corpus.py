import json
import os
import pandas as pd

from .loaders import load_unlabeled_dravidian_test
from .preprocessing import normalize_text
from .splits import build_all_processed_splits


def build_leak_free_dapt_corpus(base_dir=None):
    """
    Constructs Datasets/corpus_dapt_clean.txt strictly without ANY validation or test overlap:
    - Genuinely unlabeled Dravidian test comments (kn, ml, ta)
    - Train-split texts ONLY from THAR, Dravidian, OLID, and IndicSentiment
    - Verified 0 overlap against all val & test texts across all processed datasets.
    """
    if base_dir is None:
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

    proc_root = os.path.join(base_dir, "Datasets", "processed")
    if not os.path.exists(os.path.join(proc_root, "all_splits_summary.json")):
        build_all_processed_splits(base_dir)

    held_out_texts = set()
    train_texts = []

    for ds_name in ("thar", "dravidian", "olid", "hate_combined", "indicsentiment"):
        ds_dir = os.path.join(proc_root, ds_name)
        for sp in ("val", "test"):
            df_sp = pd.read_json(os.path.join(ds_dir, f"{sp}.jsonl"), lines=True)
            for t in df_sp["text"].astype(str):
                held_out_texts.add(normalize_text(t))
        if ds_name != "hate_combined":
            df_tr = pd.read_json(os.path.join(ds_dir, "train.jsonl"), lines=True)
            train_texts.extend(df_tr["text"].astype(str).tolist())

    drav_base = os.path.join(
        base_dir, "Datasets", "Hate Speech Training", "Dravidian-Offensive-Language-Identification", "Datasets"
    )
    unlabeled_drav = [normalize_text(t) for t in load_unlabeled_dravidian_test(drav_base)]

    seen = set()
    clean_lines = []
    excluded_overlap = 0
    for raw_t in unlabeled_drav + train_texts:
        nt = normalize_text(raw_t)
        if not nt or len(nt) < 3:
            continue
        if nt in held_out_texts:
            excluded_overlap += 1
            continue
        if nt not in seen:
            seen.add(nt)
            clean_lines.append(nt)

    assert len(seen & held_out_texts) == 0, "Data leakage detected in DAPT corpus!"

    out_path = os.path.join(base_dir, "Datasets", "corpus_dapt_clean.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        for line in clean_lines:
            f.write(line + "\n")

    meta = {
        "corpus_path": out_path,
        "total_clean_lines": len(clean_lines),
        "unlabeled_dravidian_candidates": len(unlabeled_drav),
        "excluded_overlap_with_val_test": excluded_overlap,
        "held_out_protected_count": len(held_out_texts),
    }
    print(json.dumps(meta, indent=2))
    return out_path, meta


if __name__ == "__main__":
    build_leak_free_dapt_corpus()

