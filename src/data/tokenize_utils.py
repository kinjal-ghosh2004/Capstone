import os
import torch
from transformers import AutoTokenizer
from torch.utils.data import DataLoader

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_BASE_MODEL = os.path.join(base_dir, "Datasets", "Pretraining")
DEFAULT_ADAPTED_MODEL = os.path.join(base_dir, "Datasets", "Pretraining_Adapted")

# Keep MODEL_NAME pointing to the base pretrained IndicBERTv2 model by default
MODEL_NAME = DEFAULT_BASE_MODEL


def get_tokenizer(model_name=DEFAULT_BASE_MODEL):
    """
    Initializes and returns the fast tokenizer for IndicBERTv2.
    """
    return AutoTokenizer.from_pretrained(model_name)


def tokenize_dataset(dataset, tokenizer, max_length=128, dynamic_padding=True):
    """
    Tokenizes a HuggingFace Dataset.
    When dynamic_padding=True, pads dynamically in DataCollatorWithPadding during batching.
    When dynamic_padding=False, pads statically to max_length (for raw PyTorch DataLoader).
    """
    pad_arg = False if dynamic_padding else "max_length"

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            padding=pad_arg,
            truncation=True,
            max_length=max_length,
        )

    tokenized_dataset = dataset.map(tokenize_function, batched=True)

    columns_to_return = ["input_ids", "attention_mask", "label"]
    if "token_type_ids" in tokenized_dataset.features:
        columns_to_return.append("token_type_ids")

    if not dynamic_padding:
        tokenized_dataset.set_format(type="torch", columns=columns_to_return)
    else:
        # Remove raw string metadata columns so Trainer / DataCollatorWithPadding only sees tensor fields
        keep = set(columns_to_return)
        drop_cols = [c for c in tokenized_dataset.column_names if c not in keep]
        if drop_cols:
            tokenized_dataset = tokenized_dataset.remove_columns(drop_cols)

    return tokenized_dataset


def create_dataloader(tokenized_dataset, batch_size=32, shuffle=True):
    """
    Creates a PyTorch DataLoader from a statically-padded tokenized dataset.
    """
    return DataLoader(tokenized_dataset, batch_size=batch_size, shuffle=shuffle)
