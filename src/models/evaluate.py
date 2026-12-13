import argparse
import glob
import json
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datasets import ClassLabel
from transformers import AutoModelForSequenceClassification, DataCollatorWithPadding, Trainer, TrainingArguments

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data.splits import load_processed_splits
from data.tokenize_utils import get_tokenizer, tokenize_dataset
from evaluation.metrics import (
    DATASET_CONFIGS,
    compute_classification_metrics,
    plot_confusion_matrix,
    save_experiment_result,
)


def plot_comparative_analysis(dataset_name, base_dir):
    exp_dir = os.path.join(base_dir, "results", "experiments")
    records = []
    for fp in sorted(glob.glob(os.path.join(exp_dir, "*.json"))):
        with open(fp, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if obj.get("dataset") == dataset_name:
            records.append((obj.get("model", fp), float(obj.get("macro_f1", 0.0)) * 100.0))

    if not records:
        return

    order_hint = [
        "Zero-Shot IndicBERTv2",
        "TF-IDF + Logistic Regression",
        "TF-IDF + SVM",
        "BiLSTM",
        "IndicBERTv2",
        "DAPT + IndicBERTv2",
    ]
    records.sort(key=lambda x: order_hint.index(x[0]) if x[0] in order_hint else 99)

    labels = [r[0] for r in records]
    scores = [r[1] for r in records]

    plt.figure(figsize=(10, 5))
    bars = plt.bar(labels, scores, color=["#b0b0b0" if i < 4 else "#4c72b0" for i in range(len(labels))])
    plt.ylabel("Macro F1 Score (%)")
    plt.title(f"Model Comparison on Held-Out Test Split: {dataset_name}")
    plt.ylim(0, 105)
    plt.xticks(rotation=20, ha="right")
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, yval + 1, f"{yval:.1f}%", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    out_path = os.path.join(base_dir, "results", "plots", f"comparison_{dataset_name}.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Saved dynamic comparison chart -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate Fine-Tuned IndicBERTv2 on Held-Out Test Split")
    parser.add_argument("--dataset", type=str, required=True, choices=list(DATASET_CONFIGS.keys()))
    parser.add_argument("--exp_name", type=str, required=True, help="Folder under results/models/<exp_name>/best_model")
    args = parser.parse_args()

    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    model_path = os.path.join(base_dir, "results", "models", args.exp_name, "best_model")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    cfg = DATASET_CONFIGS[args.dataset]
    class_names = cfg["class_names"]

    tokenizer = get_tokenizer(model_path)
    splits = load_processed_splits(args.dataset, base_dir=base_dir)
    test_ds = splits["test"].cast_column("label", ClassLabel(num_classes=cfg["num_labels"]))
    df_meta = pd.DataFrame(splits["test"])

    test_tok = tokenize_dataset(test_ds, tokenizer, max_length=160, dynamic_padding=True)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)

    eval_args = TrainingArguments(
        output_dir=os.path.join(base_dir, "results", "tmp_eval"),
        per_device_eval_batch_size=32,
        report_to="none",
    )
    trainer = Trainer(model=model, args=eval_args, processing_class=tokenizer, data_collator=collator)
    pred_out = trainer.predict(test_tok)
    y_pred = np.argmax(pred_out.predictions, axis=-1)
    y_true = pred_out.label_ids

    metrics = compute_classification_metrics(y_true, y_pred, class_names)
    print(f"\n=== HELD-OUT TEST EVALUATION ({args.exp_name} on {args.dataset}) ===")
    print(metrics["report_text"])
    print(
        f"Accuracy={metrics['accuracy']:.4f} | Macro-F1={metrics['macro_f1']:.4f} | "
        f"Weighted-F1={metrics['weighted_f1']:.4f}"
    )

    # Per-language breakdown if multiple languages exist
    per_lang = {}
    if "language" in df_meta.columns and df_meta["language"].nunique() > 1:
        print("\nPer-Language Breakdown:")
        for lang, idx in df_meta.groupby("language").groups.items():
            idx_list = list(idx)
            m_lang = compute_classification_metrics(y_true[idx_list], y_pred[idx_list], class_names)
            per_lang[lang] = {
                "n": len(idx_list),
                "accuracy": m_lang["accuracy"],
                "macro_f1": m_lang["macro_f1"],
                "weighted_f1": m_lang["weighted_f1"],
            }
            print(
                f"  {lang} (n={len(idx_list)}): Acc={m_lang['accuracy']:.4f}, "
                f"Macro-F1={m_lang['macro_f1']:.4f}, Weighted-F1={m_lang['weighted_f1']:.4f}"
            )

    cm_path = os.path.join(base_dir, "results", "plots", f"cm_{args.exp_name}.png")
    plot_confusion_matrix(y_true, y_pred, class_names, f"Confusion Matrix: {args.exp_name}", cm_path)

    is_adapted = "dapt" in args.exp_name.lower()
    save_experiment_result(
        args.exp_name,
        {
            "exp_name": args.exp_name,
            "model": "DAPT + IndicBERTv2" if is_adapted else "IndicBERTv2",
            "checkpoint": model_path,
            "dataset": args.dataset,
            "task": cfg["task"],
            "split": "test",
            "num_samples": int(len(y_true)),
            "per_language": per_lang,
            **{k: v for k, v in metrics.items() if k != "report_text"},
        },
        base_dir=base_dir,
    )
    plot_comparative_analysis(args.dataset, base_dir)


if __name__ == "__main__":
    main()
