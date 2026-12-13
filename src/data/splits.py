import json
import os
import pandas as pd
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split

from .loaders import (
    load_thar,
    load_all_dravidian,
    load_olid,
    load_all_indic_sentiment,
)

SEED = 42


def _dedup_against(df_target, seen_texts):
    return df_target[~df_target["text"].isin(seen_texts)].reset_index(drop=True)


def _split_80_10_10(df, strat_col="label", seed=SEED):
    train_df, temp_df = train_test_split(
        df, test_size=0.2, random_state=seed, stratify=df[strat_col]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=seed, stratify=temp_df[strat_col]
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def _save_splits(out_dir, train_df, val_df, test_df):
    os.makedirs(out_dir, exist_ok=True)
    # Enforce zero overlap across splits by normalized text
    train_texts = set(train_df["text"])
    val_df = _dedup_against(val_df, train_texts)
    used_texts = train_texts | set(val_df["text"])
    test_df = _dedup_against(test_df, used_texts)

    assert len(set(train_df["text"]) & set(val_df["text"])) == 0
    assert len(set(train_df["text"]) & set(test_df["text"])) == 0
    assert len(set(val_df["text"]) & set(test_df["text"])) == 0

    train_df.to_json(os.path.join(out_dir, "train.jsonl"), orient="records", lines=True, force_ascii=False)
    val_df.to_json(os.path.join(out_dir, "val.jsonl"), orient="records", lines=True, force_ascii=False)
    test_df.to_json(os.path.join(out_dir, "test.jsonl"), orient="records", lines=True, force_ascii=False)

    summary = {
        "train": len(train_df),
        "val": len(val_df),
        "test": len(test_df),
        "train_labels": train_df["label"].value_counts().to_dict(),
        "val_labels": val_df["label"].value_counts().to_dict(),
        "test_labels": test_df["label"].value_counts().to_dict(),
    }
    with open(os.path.join(out_dir, "split_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def build_all_processed_splits(base_dir=None):
    if base_dir is None:
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    proc_root = os.path.join(base_dir, "Datasets", "processed")
    summaries = {}

    # 1. THAR (80/10/10 stratified)
    print("Building splits: THAR...")
    thar_path = os.path.join(base_dir, "Datasets", "Hate Speech Training", "THAR", "THAR-Dataset.csv")
    df_thar = pd.DataFrame(load_thar(thar_path))
    tr_thar, va_thar, te_thar = _split_80_10_10(df_thar, strat_col="label")
    summaries["thar"] = _save_splits(os.path.join(proc_root, "thar"), tr_thar, va_thar, te_thar)

    # 2. Dravidian (official train -> 90/10 train/val; official dev -> locked held-out test)
    print("Building splits: Dravidian...")
    drav_dir = os.path.join(base_dir, "Datasets", "Hate Speech Training", "Dravidian-Offensive-Language-Identification", "Datasets")
    df_drav_tr_full = pd.DataFrame(load_all_dravidian(drav_dir, split="train"))
    df_drav_dev = pd.DataFrame(load_all_dravidian(drav_dir, split="dev"))
    df_drav_tr_full["strat_key"] = df_drav_tr_full["language"].astype(str) + "_" + df_drav_tr_full["label"].astype(str)
    tr_drav, va_drav = train_test_split(
        df_drav_tr_full, test_size=0.1111, random_state=SEED, stratify=df_drav_tr_full["strat_key"]
    )
    tr_drav = tr_drav.drop(columns=["strat_key"]).reset_index(drop=True)
    va_drav = va_drav.drop(columns=["strat_key"]).reset_index(drop=True)
    summaries["dravidian"] = _save_splits(os.path.join(proc_root, "dravidian"), tr_drav, va_drav, df_drav_dev)

    # 3. Hate Combined (THAR + Dravidian preserving exact per-source split boundaries)
    print("Building splits: hate_combined (THAR + Dravidian)...")
    tr_comb = pd.concat([tr_thar, tr_drav], ignore_index=True).drop_duplicates(subset=["text"])
    va_comb = pd.concat([va_thar, va_drav], ignore_index=True).drop_duplicates(subset=["text"])
    te_comb = pd.concat([te_thar, df_drav_dev], ignore_index=True).drop_duplicates(subset=["text"])
    summaries["hate_combined"] = _save_splits(os.path.join(proc_root, "hate_combined"), tr_comb, va_comb, te_comb)

    # 4. OLID (train 90/10 -> train/val; official testset-levela -> test)
    print("Building splits: OLID...")
    olid_dir = os.path.join(drav_dir, "OLID")
    df_olid_tr_full = pd.DataFrame(load_olid(olid_dir, split="train"))
    df_olid_te = pd.DataFrame(load_olid(olid_dir, split="test"))
    tr_olid, va_olid = train_test_split(
        df_olid_tr_full, test_size=0.1, random_state=SEED, stratify=df_olid_tr_full["label"]
    )
    summaries["olid"] = _save_splits(
        os.path.join(proc_root, "olid"),
        tr_olid.reset_index(drop=True),
        va_olid.reset_index(drop=True),
        df_olid_te,
    )

    # 5. IndicSentiment (all 13 languages, 70/15/15 stratified by language+label, 2-class)
    print("Building splits: IndicSentiment...")
    indic_dir = os.path.join(base_dir, "Datasets", "Sentiment Training", "IndicSentiment", "data")
    df_sent = pd.DataFrame(load_all_indic_sentiment(indic_dir, splits=("validation", "test")))
    df_sent["strat_key"] = df_sent["language"].astype(str) + "_" + df_sent["label"].astype(str)
    tr_sent, temp_sent = train_test_split(
        df_sent, test_size=0.30, random_state=SEED, stratify=df_sent["strat_key"]
    )
    va_sent, te_sent = train_test_split(
        temp_sent, test_size=0.50, random_state=SEED, stratify=temp_sent["strat_key"]
    )
    summaries["indicsentiment"] = _save_splits(
        os.path.join(proc_root, "indicsentiment"),
        tr_sent.drop(columns=["strat_key"]).reset_index(drop=True),
        va_sent.drop(columns=["strat_key"]).reset_index(drop=True),
        te_sent.drop(columns=["strat_key"]).reset_index(drop=True),
    )

    with open(os.path.join(proc_root, "all_splits_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)
    print(f"All processed splits saved under {proc_root}")
    return summaries


def load_processed_splits(dataset_name, base_dir=None):
    """
    Loads pre-built leak-free train/val/test HuggingFace DatasetDict.
    """
    if base_dir is None:
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    split_dir = os.path.join(base_dir, "Datasets", "processed", dataset_name)
    if not os.path.exists(os.path.join(split_dir, "train.jsonl")):
        build_all_processed_splits(base_dir)

    ds_dict = {}
    for sp in ("train", "val", "test"):
        fp = os.path.join(split_dir, f"{sp}.jsonl")
        df = pd.read_json(fp, lines=True)
        ds_dict[sp] = Dataset.from_pandas(df, preserve_index=False)
    return DatasetDict(ds_dict)


if __name__ == "__main__":
    summary = build_all_processed_splits()
    print(json.dumps(summary, indent=2))

