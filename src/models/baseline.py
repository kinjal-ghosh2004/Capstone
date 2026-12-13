import os
import sys
import torch
from transformers import AutoModelForSequenceClassification, DataCollatorWithPadding

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data.splits import load_processed_splits
from data.tokenize_utils import DEFAULT_BASE_MODEL, get_tokenizer, tokenize_dataset
from evaluation.metrics import DATASET_CONFIGS, compute_classification_metrics, save_experiment_result


def evaluate_zero_shot(model, ds_tokenized, collator, device, batch_size=32):
    model.eval()
    loader = torch.utils.data.DataLoader(ds_tokenized, batch_size=batch_size, shuffle=False, collate_fn=collator)
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels").to(device)
            inputs = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(**inputs).logits
            preds = torch.argmax(logits, dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
    return all_labels, all_preds


def run_baselines():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    print(f"Using device: {device} | Base model: {DEFAULT_BASE_MODEL}")

    tokenizer = get_tokenizer(DEFAULT_BASE_MODEL)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    log_lines = ["=== ZERO-SHOT INDICBERTv2 BASELINES (HELD-OUT TEST SPLITS) ===\n"]
    datasets_to_eval = ["thar", "dravidian", "hate_combined", "olid", "indicsentiment"]

    for ds_name in datasets_to_eval:
        cfg = DATASET_CONFIGS[ds_name]
        splits = load_processed_splits(ds_name, base_dir=base_dir)
        test_ds = splits["test"]
        test_tok = tokenize_dataset(test_ds, tokenizer, max_length=128, dynamic_padding=True)

        torch.manual_seed(42)
        model = AutoModelForSequenceClassification.from_pretrained(
            DEFAULT_BASE_MODEL, num_labels=cfg["num_labels"], ignore_mismatched_sizes=True
        ).to(device)

        y_true, y_pred = evaluate_zero_shot(model, test_tok, collator, device)
        metrics = compute_classification_metrics(y_true, y_pred, cfg["class_names"])

        print(
            f"[Zero-Shot | {ds_name}] n={len(y_true)} | Acc={metrics['accuracy']:.4f} | "
            f"Macro-F1={metrics['macro_f1']:.4f} | Weighted-F1={metrics['weighted_f1']:.4f}"
        )

        log_lines.append(f"--- {ds_name} (n={len(y_true)}) ---")
        log_lines.append(f"Accuracy: {metrics['accuracy']:.4f}")
        log_lines.append(f"Precision (Macro): {metrics['macro_precision']:.4f}")
        log_lines.append(f"Recall (Macro): {metrics['macro_recall']:.4f}")
        log_lines.append(f"F1 (Macro): {metrics['macro_f1']:.4f}")
        log_lines.append(f"F1 (Weighted): {metrics['weighted_f1']:.4f}")
        log_lines.append(metrics["report_text"] + "\n")

        save_experiment_result(
            f"zeroshot_{ds_name}",
            {
                "model": "Zero-Shot IndicBERTv2",
                "dataset": ds_name,
                "task": cfg["task"],
                "split": "test",
                "num_samples": len(y_true),
                **{k: v for k, v in metrics.items() if k != "report_text"},
            },
            base_dir=base_dir,
        )

    out_path = os.path.join(base_dir, "results", "baseline_metrics.txt")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))
    print(f"Saved zero-shot baseline metrics -> {out_path}")


if __name__ == "__main__":
    run_baselines()
