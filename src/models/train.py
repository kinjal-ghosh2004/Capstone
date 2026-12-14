import argparse
import glob
import os
import shutil
import sys
import numpy as np
import torch
import torch.nn as nn
from datasets import ClassLabel
from transformers import (
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data.splits import load_processed_splits
from data.tokenize_utils import DEFAULT_BASE_MODEL, get_tokenizer, tokenize_dataset
from evaluation.metrics import (
    DATASET_CONFIGS,
    compute_classification_metrics,
    plot_confusion_matrix,
    save_experiment_result,
)


class CustomTrainer(Trainer):
    def __init__(self, class_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if class_weights is not None:
            self.class_weights = torch.tensor(class_weights, dtype=torch.float32)
        else:
            self.class_weights = None

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        if self.class_weights is not None:
            weight = self.class_weights.to(device=logits.device, dtype=logits.dtype)
            loss_fct = nn.CrossEntropyLoss(weight=weight)
        else:
            loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def make_compute_metrics(class_names):
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        m = compute_classification_metrics(labels, preds, class_names)
        return {
            "accuracy": m["accuracy"],
            "f1_macro": m["macro_f1"],
            "f1_weighted": m["weighted_f1"],
        }

    return compute_metrics


def main():
    parser = argparse.ArgumentParser(description="Fine-tune IndicBERTv2 on leak-free train/val/test splits")
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=list(DATASET_CONFIGS.keys()),
        help="Processed dataset name under Datasets/processed/",
    )
    parser.add_argument("--model_path", type=str, default=DEFAULT_BASE_MODEL, help="Base or DAPT-adapted model path")
    parser.add_argument("--exp_name", type=str, default=None, help="Experiment identifier for checkpoints and logs")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_length", type=int, default=160)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    args = parser.parse_args()

    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    cfg = DATASET_CONFIGS[args.dataset]
    num_labels = cfg["num_labels"]
    class_names = cfg["class_names"]

    is_adapted = "adapted" in os.path.basename(os.path.normpath(args.model_path)).lower()
    exp_name = args.exp_name or f"{'dapt' if is_adapted else 'indicbertv2'}_{args.dataset}"

    print(f"Experiment: {exp_name} | Dataset: {args.dataset} | Model: {args.model_path}")
    tokenizer = get_tokenizer(args.model_path)

    splits = load_processed_splits(args.dataset, base_dir=base_dir)
    train_ds = splits["train"].cast_column("label", ClassLabel(num_classes=num_labels))
    val_ds = splits["val"].cast_column("label", ClassLabel(num_classes=num_labels))
    test_ds = splits["test"].cast_column("label", ClassLabel(num_classes=num_labels))

    print(f"Split sizes -> train: {len(train_ds)}, val: {len(val_ds)}, held-out test: {len(test_ds)}")

    train_tok = tokenize_dataset(train_ds, tokenizer, max_length=args.max_length, dynamic_padding=True)
    val_tok = tokenize_dataset(val_ds, tokenizer, max_length=args.max_length, dynamic_padding=True)
    test_tok = tokenize_dataset(test_ds, tokenizer, max_length=args.max_length, dynamic_padding=True)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_path, num_labels=num_labels, ignore_mismatched_sizes=True
    )
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    labels = np.array(train_ds["label"])
    total_samples = len(labels)
    class_weights = []
    for c in range(num_labels):
        count = np.sum(labels == c)
        class_weights.append(total_samples / (num_labels * count) if count > 0 else 0.0)

    output_dir = os.path.join(base_dir, "results", "models", exp_name)
    best_dir = os.path.join(output_dir, "best_model")
    use_cuda = torch.cuda.is_available()

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=1,
        save_only_model=True,
        report_to="none",
        fp16=use_cuda,
        warmup_steps=100,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        seed=42,
    )

    trainer = CustomTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=make_compute_metrics(class_names),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print("Starting training (early stopping on validation split ONLY)...")
    trainer.train()

    val_metrics = trainer.evaluate(val_tok)
    print("Validation metrics:", val_metrics)

    os.makedirs(best_dir, exist_ok=True)
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)

    for ckpt_dir in glob.glob(os.path.join(output_dir, "checkpoint-*")):
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    print("Evaluating best checkpoint on LOCKED held-out test split...")
    test_out = trainer.predict(test_tok)
    y_pred = np.argmax(test_out.predictions, axis=-1)
    y_true = test_out.label_ids
    test_metrics = compute_classification_metrics(y_true, y_pred, class_names)
    print(f"\n=== HELD-OUT TEST REPORT ({exp_name}) ===")
    print(test_metrics["report_text"])
    print(
        f"Accuracy={test_metrics['accuracy']:.4f} | Macro-F1={test_metrics['macro_f1']:.4f} | "
        f"Weighted-F1={test_metrics['weighted_f1']:.4f}"
    )

    cm_path = os.path.join(base_dir, "results", "plots", f"cm_{exp_name}.png")
    plot_confusion_matrix(y_true, y_pred, class_names, f"{exp_name}\n(Held-Out Test)", cm_path)

    save_experiment_result(
        exp_name,
        {
            "exp_name": exp_name,
            "model": "DAPT + IndicBERTv2" if is_adapted else "IndicBERTv2",
            "model_path": args.model_path,
            "checkpoint": best_dir,
            "dataset": args.dataset,
            "task": cfg["task"],
            "split": "test",
            "num_samples": int(len(y_true)),
            "val_f1_macro": round(float(val_metrics.get("eval_f1_macro", 0.0)), 4),
            **{k: v for k, v in test_metrics.items() if k != "report_text"},
        },
        base_dir=base_dir,
    )
    print(f"Saved model -> {best_dir}")


if __name__ == "__main__":
    main()
