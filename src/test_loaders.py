import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from data.loaders import load_indic_sentiment, load_thar, load_all_dravidian, load_olid


def test():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    print("Testing THAR loader...")
    thar_ds = load_thar(os.path.join(base_dir, "Datasets", "Hate Speech Training", "THAR", "THAR-Dataset.csv"))
    print(f"THAR Dataset: {len(thar_ds)} samples. Features: {list(thar_ds.features.keys())}")

    print("\nTesting Dravidian loader...")
    dravidian_dir = os.path.join(
        base_dir, "Datasets", "Hate Speech Training", "Dravidian-Offensive-Language-Identification", "Datasets"
    )
    drav_train = load_all_dravidian(dravidian_dir, split="train")
    print(f"Dravidian Train Dataset: {len(drav_train)} samples. Features: {list(drav_train.features.keys())}")

    print("\nTesting OLID loader...")
    olid_train = load_olid(os.path.join(dravidian_dir, "OLID"), split="train")
    print(f"OLID Train Dataset: {len(olid_train)} samples. Features: {list(olid_train.features.keys())}")

    print("\nTesting IndicSentiment loader...")
    sent_path = os.path.join(base_dir, "Datasets", "Sentiment Training", "IndicSentiment", "data", "validation", "hi.json")
    sent_ds = load_indic_sentiment(sent_path, language="hi", split_name="validation")
    print(f"IndicSentiment HI Validation: {len(sent_ds)} samples. Features: {list(sent_ds.features.keys())}")

    print("\nSample (THAR):", thar_ds[0])


if __name__ == "__main__":
    test()
