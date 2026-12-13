import json
import os
import re
import sys
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sys.path.insert(0, os.path.dirname(__file__))
from data.loaders import (
    load_all_dravidian,
    load_all_indic_sentiment,
    load_olid,
    load_thar,
)
from data.preprocessing import EMOJI_PATTERN, detect_script_profile


def load_profanity_lexicon(base_dir):
    fp = os.path.join(
        base_dir,
        "Datasets",
        "Hate Speech Training",
        "Hinglish-Offensive-Text-Classification",
        "Hinglish_Profanity_List.csv",
    )
    if not os.path.exists(fp):
        return set()
    df = pd.read_csv(fp, encoding="latin-1", header=None)
    return set(df[0].dropna().astype(str).str.strip().str.lower().tolist())


def extract_features(text, profanity_words):
    text = str(text)
    words = text.split()
    lower_words = [w.lower().strip(".,!?\"'()[]{}:;") for w in words]

    urls = len(re.findall(r"https?://\S+", text))
    hashtags = len(re.findall(r"#\w+", text))
    mentions = len(re.findall(r"@\w+", text))
    emojis = len(EMOJI_PATTERN.findall(text))
    elongations = len(re.findall(r"(.)\1{2,}", text))
    exclamations = text.count("!")
    questions = text.count("?")
    profanity_hits = sum(1 for w in lower_words if w in profanity_words)
    script_profile = detect_script_profile(text)

    return {
        "word_count": len(words),
        "char_count": len(text),
        "urls": urls,
        "hashtags": hashtags,
        "mentions": mentions,
        "emojis": emojis,
        "elongations": elongations,
        "exclamations": exclamations,
        "questions": questions,
        "profanity_hits": profanity_hits,
        "script_profile": script_profile,
        "words": [w for w in lower_words if w],
    }


def analyze_dataset(df, task_type, name, profanity_words, base_dir):
    if df is None or df.empty:
        return None

    stats = []
    vocab = Counter()
    for text in df["text"].tolist():
        feat = extract_features(text, profanity_words)
        vocab.update(feat["words"])
        stats.append(feat)

    df_stats = pd.DataFrame(stats)
    out_dir = os.path.join(
        base_dir, "results", "sentiment_eda" if task_type == "sentiment" else "hate_eda"
    )
    os.makedirs(out_dir, exist_ok=True)

    # Label distribution plot using readable original/mapped labels
    plt.figure(figsize=(8, 5))
    order = df["label"].value_counts().index.tolist()
    sns.countplot(y="label", data=df, order=order)
    plt.title(f"Harmonized Label Distribution: {name} (n={len(df)})")
    plt.xlabel("Count")
    plt.ylabel("Mapped Label")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{name}_label_dist.png"))
    plt.close()

    summary = {
        "Dataset": name,
        "Sample_Count": int(len(df)),
        "Avg_Word_Length": round(float(df_stats["word_count"].mean()), 2),
        "Min_Word_Length": int(df_stats["word_count"].min()),
        "Max_Word_Length": int(df_stats["word_count"].max()),
        "Avg_Char_Length": round(float(df_stats["char_count"].mean()), 2),
        "Vocabulary_Size": int(len(vocab)),
        "Top_20_Tokens": vocab.most_common(20),
        "Label_Distribution": df["label"].value_counts().to_dict(),
        "Original_Label_Distribution": df["original_label"].value_counts().head(15).to_dict()
        if "original_label" in df.columns
        else {},
        "Language_Distribution": df["language"].value_counts().to_dict()
        if "language" in df.columns
        else {},
        "Script_Distribution": df_stats["script_profile"].value_counts().to_dict(),
        "Total_URLs": int(df_stats["urls"].sum()),
        "Total_Hashtags": int(df_stats["hashtags"].sum()),
        "Total_Mentions": int(df_stats["mentions"].sum()),
        "Total_Emojis": int(df_stats["emojis"].sum()),
        "Total_Elongated_Tokens": int(df_stats["elongations"].sum()),
        "Total_Exclamations": int(df_stats["exclamations"].sum()),
        "Total_Questions": int(df_stats["questions"].sum()),
        "Samples_With_Hinglish_Profanity": int((df_stats["profanity_hits"] > 0).sum()),
    }

    with open(os.path.join(out_dir, f"{name}_stats.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    print(
        f"[EDA {name}] n={summary['Sample_Count']}, vocab={summary['Vocabulary_Size']}, "
        f"emojis={summary['Total_Emojis']}, scripts={summary['Script_Distribution']}"
    )
    return summary


def main():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    profanity_words = load_profanity_lexicon(base_dir)
    print(f"Loaded {len(profanity_words)} Hinglish profanity lexicon entries.")

    # 1. THAR
    df_thar = pd.DataFrame(
        load_thar(os.path.join(base_dir, "Datasets", "Hate Speech Training", "THAR", "THAR-Dataset.csv"))
    )
    analyze_dataset(df_thar, "hate", "THAR", profanity_words, base_dir)

    # 2. Dravidian (train + dev per language and combined)
    drav_dir = os.path.join(
        base_dir, "Datasets", "Hate Speech Training", "Dravidian-Offensive-Language-Identification", "Datasets"
    )
    drav_frames = []
    for sp in ("train", "dev"):
        ds_drav = load_all_dravidian(drav_dir, split=sp)
        if ds_drav is not None:
            drav_frames.append(pd.DataFrame(ds_drav))
    if drav_frames:
        df_drav = pd.concat(drav_frames, ignore_index=True)
        for lang, sub in df_drav.groupby("language"):
            analyze_dataset(sub.reset_index(drop=True), "hate", f"Dravidian_{lang}", profanity_words, base_dir)
        analyze_dataset(df_drav, "hate", "Dravidian_Combined", profanity_words, base_dir)

    # 3. OLID (train + test)
    olid_dir = os.path.join(drav_dir, "OLID")
    df_olid = pd.concat(
        [pd.DataFrame(load_olid(olid_dir, "train")), pd.DataFrame(load_olid(olid_dir, "test"))],
        ignore_index=True,
    )
    analyze_dataset(df_olid, "hate", "OLID", profanity_words, base_dir)

    # 4. IndicSentiment (validation + test across all 13 languages)
    indic_dir = os.path.join(base_dir, "Datasets", "Sentiment Training", "IndicSentiment", "data")
    df_sent = pd.DataFrame(load_all_indic_sentiment(indic_dir, splits=("validation", "test")))
    analyze_dataset(df_sent, "sentiment", "IndicSentiment_Full", profanity_words, base_dir)


if __name__ == "__main__":
    main()
