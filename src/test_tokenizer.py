import os
from data.loaders import load_thar
from data.tokenize_utils import get_tokenizer, tokenize_dataset, create_dataloader, DEFAULT_BASE_MODEL


def test():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    thar_ds = load_thar(os.path.join(base_dir, "Datasets", "Hate Speech Training", "THAR", "THAR-Dataset.csv"))
    thar_ds = thar_ds.select(range(100))

    print(f"Loading IndicBERTv2 tokenizer from {DEFAULT_BASE_MODEL}...")
    tokenizer = get_tokenizer(DEFAULT_BASE_MODEL)

    print("Tokenizing dataset (static padding for DataLoader check)...")
    tokenized_ds = tokenize_dataset(thar_ds, tokenizer, max_length=64, dynamic_padding=False)
    print(f"Features after tokenization: {list(tokenized_ds.features.keys())}")

    dataloader = create_dataloader(tokenized_ds, batch_size=16)
    batch = next(iter(dataloader))
    print("\nBatch shapes:")
    for k, v in batch.items():
        print(f"  {k}: {v.shape}")
    print("\nTokenization test successful!")


if __name__ == "__main__":
    test()
