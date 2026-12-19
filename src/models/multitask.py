import json
import os
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModel

TASK_CHOICES = ("sentiment", "hate")


class MultiTaskIndicBERT(nn.Module):
    """
    Shared IndicBERTv2 encoder with task-specific classification heads
    for Sentiment Analysis and Hate/Offensive Language Detection.
    """

    def __init__(
        self,
        model_name_or_path,
        num_sentiment_labels=2,
        num_hate_labels=2,
        dropout=0.1,
        pooling="cls",
        backbone_config=None,
    ):
        super().__init__()
        if pooling not in ("cls", "mean"):
            raise ValueError(f"Unsupported pooling mode: {pooling}")

        self.pooling = pooling
        self.num_sentiment_labels = int(num_sentiment_labels)
        self.num_hate_labels = int(num_hate_labels)
        self.dropout_prob = float(dropout)

        if backbone_config is not None:
            self.config = backbone_config
            self.encoder = AutoModel.from_config(backbone_config)
        else:
            self.config = AutoConfig.from_pretrained(model_name_or_path)
            self.encoder = AutoModel.from_pretrained(model_name_or_path, config=self.config)

        hidden_size = self.config.hidden_size
        self.dropout = nn.Dropout(self.dropout_prob)
        self.sentiment_head = nn.Linear(hidden_size, self.num_sentiment_labels)
        self.hate_head = nn.Linear(hidden_size, self.num_hate_labels)

    def _pool(self, last_hidden_state, attention_mask):
        if self.pooling == "mean":
            mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
            summed = torch.sum(last_hidden_state * mask, dim=1)
            counts = torch.clamp(mask.sum(dim=1), min=1e-9)
            return summed / counts
        return last_hidden_state[:, 0]

    def forward(
        self,
        input_ids,
        attention_mask,
        task,
        token_type_ids=None,
        labels=None,
        class_weights=None,
    ):
        if task not in TASK_CHOICES:
            raise ValueError(f"Unknown task '{task}'. Expected one of {TASK_CHOICES}.")

        encoder_kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            encoder_kwargs["token_type_ids"] = token_type_ids

        outputs = self.encoder(**encoder_kwargs)
        pooled = self._pool(outputs.last_hidden_state, attention_mask)
        pooled = self.dropout(pooled)

        if task == "sentiment":
            logits = self.sentiment_head(pooled)
            num_labels = self.num_sentiment_labels
        else:
            logits = self.hate_head(pooled)
            num_labels = self.num_hate_labels

        result = {"logits": logits}
        if labels is not None:
            if class_weights is not None:
                weight = class_weights.to(device=logits.device, dtype=logits.dtype)
                loss_fct = nn.CrossEntropyLoss(weight=weight)
            else:
                loss_fct = nn.CrossEntropyLoss()
            result["loss"] = loss_fct(logits.view(-1, num_labels), labels.view(-1))
        return result

    def save_pretrained(self, save_dir, tokenizer=None, extra_meta=None):
        os.makedirs(save_dir, exist_ok=True)
        self.config.save_pretrained(save_dir)
        state = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(state, os.path.join(save_dir, "model.safetensors"))

        meta = {
            "architecture": "MultiTaskIndicBERT",
            "pooling": self.pooling,
            "dropout": self.dropout_prob,
            "num_sentiment_labels": self.num_sentiment_labels,
            "num_hate_labels": self.num_hate_labels,
        }
        if extra_meta:
            meta.update(extra_meta)
        with open(os.path.join(save_dir, "multitask_config.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        if tokenizer is not None:
            tokenizer.save_pretrained(save_dir)

    @classmethod
    def from_pretrained(cls, model_dir, map_location="cpu"):
        with open(os.path.join(model_dir, "multitask_config.json"), "r", encoding="utf-8") as f:
            meta = json.load(f)
        backbone_config = AutoConfig.from_pretrained(model_dir)
        model = cls(
            model_name_or_path=model_dir,
            num_sentiment_labels=meta["num_sentiment_labels"],
            num_hate_labels=meta["num_hate_labels"],
            dropout=meta.get("dropout", 0.1),
            pooling=meta.get("pooling", "cls"),
            backbone_config=backbone_config,
        )
        state = load_file(os.path.join(model_dir, "model.safetensors"), device=str(map_location))
        model.load_state_dict(state, strict=True)
        return model
