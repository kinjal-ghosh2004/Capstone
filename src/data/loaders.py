import csv
import json
import os
import pandas as pd
from datasets import Dataset, concatenate_datasets

from .label_mapping import map_sentiment, map_hate
from .preprocessing import preprocess_dataframe

METADATA_COLS = ["text", "label", "original_label", "dataset", "language", "split"]


def _to_dataset(df):
    if df is None or df.empty:
        return None
    for col in METADATA_COLS:
        if col not in df.columns:
            df[col] = ""
    return Dataset.from_pandas(df[METADATA_COLS], preserve_index=False)


def load_indic_sentiment(file_path, language=None, split_name="unknown"):
    """
    Load an IndicSentiment JSONL file while preserving metadata.
    Note: IndicSentiment contains only Positive (0) and Negative (1) labels.
    """
    if language is None:
        language = os.path.splitext(os.path.basename(file_path))[0]

    data = []
    skipped = 0
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
                text = obj.get("INDIC REVIEW", "")
                orig_label = obj.get("LABEL", "")
                mapped_label = map_sentiment(orig_label)
                if mapped_label is not None:
                    data.append(
                        {
                            "text": text,
                            "label": int(mapped_label),
                            "original_label": str(orig_label),
                            "dataset": "IndicSentiment",
                            "language": language,
                            "split": split_name,
                        }
                    )
                else:
                    skipped += 1
            except Exception:
                skipped += 1

    df = pd.DataFrame(data)
    if not df.empty:
        df = preprocess_dataframe(df, "text")
    return _to_dataset(df)


def load_all_indic_sentiment(indic_data_dir, splits=("validation", "test")):
    """
    Loads all 13 language files from IndicSentiment for the requested splits.
    """
    ds_list = []
    for sp in splits:
        split_dir = os.path.join(indic_data_dir, sp)
        if not os.path.exists(split_dir):
            continue
        for fname in sorted(os.listdir(split_dir)):
            if fname.endswith(".json"):
                lang = os.path.splitext(fname)[0]
                ds = load_indic_sentiment(os.path.join(split_dir, fname), language=lang, split_name=sp)
                if ds is not None:
                    ds_list.append(ds)
    return concatenate_datasets(ds_list) if ds_list else None


def load_gluecos_sentiment(gluecos_dir, split="train"):
    """
    Loads GLUECoS Sentiment_EN_HI if Processed_Data has been downloaded.
    """
    roman_path = os.path.join(gluecos_dir, "Data", "Processed_Data", "Sentiment_EN_HI", "Romanized", f"{split}.txt")
    if not os.path.exists(roman_path):
        return None

    rows = []
    with open(roman_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\r\n\t").split("\t")
            if len(parts) >= 2:
                mapped = map_sentiment(parts[1])
                if mapped is not None:
                    rows.append(
                        {
                            "text": parts[0],
                            "label": int(mapped),
                            "original_label": parts[1],
                            "dataset": "GLUECoS",
                            "language": "hi-en",
                            "split": split,
                        }
                    )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = preprocess_dataframe(df, "text")
    return _to_dataset(df)


def load_thar(file_path):
    """
    Load THAR dataset (Hindi-English religious hate speech).
    """
    df = pd.read_csv(file_path, encoding="utf-8")
    df["original_label"] = df["SubTask1"].astype(str)
    if "SubTask2" in df.columns:
        df["original_label"] = df["SubTask1"].astype(str) + "|" + df["SubTask2"].astype(str).str.strip()
    df["label"] = df["SubTask1"].apply(map_hate)
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)
    df = df.rename(columns={"Comment": "text"})
    df["dataset"] = "THAR"
    df["language"] = "hi-en"
    df["split"] = "single_file"
    df = preprocess_dataframe(df, "text")
    return _to_dataset(df)


def load_dravidian(file_path, language="unknown", split_name="unknown"):
    """
    Load Dravidian Kannada, Malayalam, or Tamil tab-separated files.
    Excludes non-target-language rows ('not-Kannada', 'not-malayalam', 'not-Tamil')
    rather than mislabeling them as Non-Offensive.
    """
    rows = []
    total_raw = 0
    malformed = 0
    excluded_lang = 0

    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            total_raw += 1
            parts = line.rstrip("\r\n\t").split("\t")
            if len(parts) < 2:
                malformed += 1
                continue
            text = " ".join(parts[:-1]).strip()
            orig_label = parts[-1].strip()
            mapped = map_hate(orig_label)
            if mapped is None:
                excluded_lang += 1
                continue
            rows.append(
                {
                    "text": text,
                    "label": int(mapped),
                    "original_label": orig_label,
                    "dataset": f"Dravidian_{language}",
                    "language": language,
                    "split": split_name,
                }
            )

    if total_raw > 0:
        print(
            f"  [Dravidian {language}/{split_name}] raw={total_raw}, kept={len(rows)}, "
            f"excluded_non_target_or_unmapped={excluded_lang}, malformed={malformed}"
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = preprocess_dataframe(df, "text")
    return _to_dataset(df)


def load_all_dravidian(base_dir, split="train"):
    """
    Loads Kannada, Malayalam, and Tamil for a specific split ('train' or 'dev') and combines them.
    """
    ds_list = []
    specs = [
        ("kn", os.path.join(base_dir, "Kannada", f"kannada_offensive_{split}.csv")),
        ("ml", os.path.join(base_dir, "Malayalam", f"mal_full_offensive_{split}.csv")),
        ("ta", os.path.join(base_dir, "Tamil", f"tamil_offensive_full_{split}.csv")),
    ]
    for lang, path in specs:
        if os.path.exists(path):
            ds = load_dravidian(path, language=lang, split_name=split)
            if ds is not None:
                ds_list.append(ds)
    return concatenate_datasets(ds_list) if ds_list else None


def load_unlabeled_dravidian_test(base_dir):
    """
    Loads the genuinely unlabeled Dravidian competition test texts for leak-free DAPT.
    """
    specs = [
        os.path.join(base_dir, "Kannada", "kannada_offensive_test.csv"),
        os.path.join(base_dir, "Malayalam", "mal_full_offensive_test.csv"),
        os.path.join(base_dir, "Tamil", "tamil_offensive_full_test.csv"),
    ]
    texts = []
    for path in specs:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    t = line.strip()
                    if t:
                        texts.append(t)
    return texts


def load_olid(olid_dir, split="train"):
    """
    Loads OLID English offensive language dataset ('train' or 'test').
    """
    if split == "train":
        fp = os.path.join(olid_dir, "olid-training-v1.0.tsv")
        df = pd.read_csv(fp, sep="\t", encoding="utf-8")
        df = df.rename(columns={"tweet": "text", "subtask_a": "original_label"})
    elif split == "test":
        tw_fp = os.path.join(olid_dir, "testset-levela.tsv")
        lb_fp = os.path.join(olid_dir, "labels-levela.csv")
        df_tw = pd.read_csv(tw_fp, sep="\t", encoding="utf-8")
        df_lb = pd.read_csv(lb_fp, header=None, names=["id", "original_label"], encoding="utf-8")
        df = df_tw.merge(df_lb, on="id", how="inner").rename(columns={"tweet": "text"})
    else:
        raise ValueError(f"Unsupported OLID split: {split}")

    df["label"] = df["original_label"].apply(map_hate)
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)
    df["dataset"] = "OLID"
    df["language"] = "en"
    df["split"] = split
    df = preprocess_dataframe(df, "text")
    return _to_dataset(df)
