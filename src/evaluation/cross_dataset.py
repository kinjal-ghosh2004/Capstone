import argparse
import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from datasets import ClassLabel
from transformers import AutoModelForSequenceClassification, DataCollatorWithPadding, Trainer, TrainingArguments

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data.splits import load_processed_splits
from data.tokenize_utils import get_tokenizer, tokenize_dataset
from evaluation.metrics import DATASET_CONFIGS, compute_classification_metrics


def eval_checkpoint_on_split(model_dir, target_dataset, base_dir, lang_filter=None):
    cfg = DATASET_CONFIGS[target_dataset]
    splits = load_processed_splits(target_dataset, base_dir=base_dir)
    test_ds = splits["test"]
    if lang_filter is not None:
        test_ds = test_ds.filter(lambda x: x["language"] == lang_filter)
    if len(test_ds) == 0:
        return None

    test_ds = test_ds.cast_column("label", ClassLabel(num_classes=cfg["num_labels"]))
    tokenizer = get_tokenizer(model_dir)
    test_tok = tokenize_dataset(test_ds, tokenizer, max_length=160, dynamic_padding=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)

    eval_args = TrainingArguments(
        output_dir=os.path.join(base_dir, "results", "tmp_eval"),
        per_device_eval_batch_size=32,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=eval_args,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    )
    out = trainer.predict(test_tok)
    y_pred = np.argmax(out.predictions, axis=-1)
    y_true = out.label_ids
    m = compute_classification_metrics(y_true, y_pred, cfg["class_names"])
    m["num_samples"] = int(len(y_true))
    return m


def main():
    parser = argparse.ArgumentParser(description="Phase 6: Cross-Dataset & Cross-Language Evaluation")
    parser.add_argument("--prefix", type=str, default="indicbertv2", help="Checkpoint prefix (e.g. indicbertv2 or dapt)")
    args = parser.parse_args()

    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    models_root = os.path.join(base_dir, "results", "models")

    # Pairs: (source_exp_dataset, target_dataset, target_lang_filter, label)
    eval_pairs = [
        ("thar", "thar", None, "THAR"),
        ("thar", "dravidian", None, "Dravidian (All)"),
        ("thar", "dravidian", "kn", "Dravidian (kn)"),
        ("thar", "dravidian", "ml", "Dravidian (ml)"),
        ("thar", "dravidian", "ta", "Dravidian (ta)"),
        ("thar", "olid", None, "OLID (en)"),
        ("dravidian", "thar", None, "THAR"),
        ("dravidian", "dravidian", None, "Dravidian (All)"),
        ("dravidian", "olid", None, "OLID (en)"),
        ("olid", "thar", None, "THAR"),
        ("olid", "dravidian", None, "Dravidian (All)"),
        ("olid", "olid", None, "OLID (en)"),
        ("hate_combined", "thar", None, "THAR"),
        ("hate_combined", "dravidian", None, "Dravidian (All)"),
        ("hate_combined", "olid", None, "OLID (en)"),
    ]

    rows = []
    for src_ds, tgt_ds, lang_f, tgt_label in eval_pairs:
        ckpt = os.path.join(models_root, f"{args.prefix}_{src_ds}", "best_model")
        if not os.path.exists(ckpt):
            print(f"[SKIP] Missing checkpoint: {ckpt}")
            continue
        m = eval_checkpoint_on_split(ckpt, tgt_ds, base_dir, lang_filter=lang_f)
        if m is None:
            continue
        rows.append(
            {
                "Train_Source": f"{args.prefix}_{src_ds}",
                "Test_Target": tgt_label,
                "Samples": m["num_samples"],
                "Accuracy": m["accuracy"],
                "Macro_F1": m["macro_f1"],
                "Weighted_F1": m["weighted_f1"],
            }
        )
        print(
            f"{args.prefix}_{src_ds} -> {tgt_label} | n={m['num_samples']} | "
            f"Acc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f} | Weighted-F1={m['weighted_f1']:.4f}"
        )

    if rows:
        df = pd.DataFrame(rows)
        out_csv = os.path.join(base_dir, "results", f"cross_dataset_matrix_{args.prefix}.csv")
        df.to_csv(out_csv, index=False)
        print(f"Saved cross-dataset matrix -> {out_csv}")

        pivot = df.pivot(index="Train_Source", columns="Test_Target", values="Macro_F1")
        plt.figure(figsize=(10, 5))
        sns.heatmap(pivot, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0.0, vmax=1.0)
        plt.title(f"Cross-Dataset & Cross-Language Generalization (Macro-F1, {args.prefix})")
        plt.tight_layout()
        plot_fp = os.path.join(base_dir, "results", "plots", f"cross_dataset_heatmap_{args.prefix}.png")
        os.makedirs(os.path.dirname(plot_fp), exist_ok=True)
        plt.savefig(plot_fp)
        plt.close()
        print(f"Saved heatmap -> {plot_fp}")


if __name__ == "__main__":
    main()

