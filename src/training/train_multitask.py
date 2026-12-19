import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
from datasets import ClassLabel
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding, get_cosine_schedule_with_warmup

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data.splits import load_processed_splits
from data.tokenize_utils import DEFAULT_BASE_MODEL, get_tokenizer, tokenize_dataset
from evaluation.metrics import (
    DATASET_CONFIGS,
    compute_classification_metrics,
    plot_confusion_matrix,
    save_experiment_result,
)
from models.multitask import MultiTaskIndicBERT


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights(labels_array, num_labels):
    total = len(labels_array)
    weights = []
    for c in range(num_labels):
        count = int(np.sum(labels_array == c))
        weights.append(total / (num_labels * count) if count > 0 else 0.0)
    return torch.tensor(weights, dtype=torch.float32)


def make_infinite_loader(loader):
    while True:
        for batch in loader:
            yield batch


@torch.no_grad()
def evaluate_task(model, loader, task, class_names, device, use_amp=False):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        labels = batch.pop("labels").to(device)
        inputs = {k: v.to(device) for k, v in batch.items()}
        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model(**inputs, task=task, labels=labels)
        logits = out["logits"]
        total_loss += float(out["loss"].item())
        n_batches += 1
        preds = torch.argmax(logits, dim=-1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    metrics = compute_classification_metrics(all_labels, all_preds, class_names)
    metrics["loss"] = round(total_loss / max(n_batches, 1), 4)
    return np.array(all_labels), np.array(all_preds), metrics


def compute_per_language(df_meta, y_true, y_pred, class_names):
    per_lang = {}
    if "language" in df_meta.columns and df_meta["language"].nunique() > 1:
        for lang, idx in df_meta.groupby("language").groups.items():
            idx_list = list(idx)
            m_lang = compute_classification_metrics(y_true[idx_list], y_pred[idx_list], class_names)
            per_lang[str(lang)] = {
                "n": len(idx_list),
                "accuracy": m_lang["accuracy"],
                "macro_f1": m_lang["macro_f1"],
                "weighted_f1": m_lang["weighted_f1"],
            }
    return per_lang


def main():
    parser = argparse.ArgumentParser(description="Phase 8: Multi-Task Learning with Shared IndicBERTv2 Encoder")
    parser.add_argument("--model_path", type=str, default=DEFAULT_BASE_MODEL, help="Base or DAPT-adapted encoder path")
    parser.add_argument("--exp_name", type=str, default="mtl_base", help="Experiment name (e.g. mtl_base or mtl_dapt)")
    parser.add_argument("--sentiment_dataset", type=str, default="indicsentiment", choices=["indicsentiment"])
    parser.add_argument("--hate_dataset", type=str, default="hate_combined", choices=["thar", "dravidian", "hate_combined", "olid"])
    parser.add_argument("--pooling", type=str, default="cls", choices=["cls", "mean"])
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_length", type=int, default=160)
    parser.add_argument("--sampling_temp", type=float, default=2.0, help="Temperature T for p_t ~ N_t^(1/T)")
    parser.add_argument("--sentiment_weight", type=float, default=1.0)
    parser.add_argument("--hate_weight", type=float, default=1.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps_per_epoch", type=int, default=-1, help="Override batches per epoch (-1 = auto)")
    parser.add_argument("--max_steps", type=int, default=-1, help="Stop early after N optimizer steps (smoke test)")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--no_class_weights", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

    sent_cfg = DATASET_CONFIGS[args.sentiment_dataset]
    hate_cfg = DATASET_CONFIGS[args.hate_dataset]

    print(
        f"=== Phase 8 MTL: {args.exp_name} ===\n"
        f"Device: {device} (AMP={use_amp}) | Backbone: {args.model_path}\n"
        f"Sentiment: {args.sentiment_dataset} | Hate: {args.hate_dataset} | "
        f"Pooling: {args.pooling} | T={args.sampling_temp} | weights=({args.sentiment_weight}, {args.hate_weight})"
    )

    tokenizer = get_tokenizer(args.model_path)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Load leak-free splits
    sent_splits = load_processed_splits(args.sentiment_dataset, base_dir=base_dir)
    hate_splits = load_processed_splits(args.hate_dataset, base_dir=base_dir)

    sent_test_meta = pd.DataFrame(sent_splits["test"])
    hate_test_meta = pd.DataFrame(hate_splits["test"])

    def prep_loader(ds, num_labels, shuffle, batch_size):
        ds_cast = ds.cast_column("label", ClassLabel(num_classes=num_labels))
        tok = tokenize_dataset(ds_cast, tokenizer, max_length=args.max_length, dynamic_padding=True)
        return DataLoader(tok, batch_size=batch_size, shuffle=shuffle, collate_fn=collator)

    sent_train_loader = prep_loader(sent_splits["train"], sent_cfg["num_labels"], True, args.batch_size)
    sent_val_loader = prep_loader(sent_splits["val"], sent_cfg["num_labels"], False, args.batch_size * 2)
    sent_test_loader = prep_loader(sent_splits["test"], sent_cfg["num_labels"], False, args.batch_size * 2)

    hate_train_loader = prep_loader(hate_splits["train"], hate_cfg["num_labels"], True, args.batch_size)
    hate_val_loader = prep_loader(hate_splits["val"], hate_cfg["num_labels"], False, args.batch_size * 2)
    hate_test_loader = prep_loader(hate_splits["test"], hate_cfg["num_labels"], False, args.batch_size * 2)

    # Temperature-scaled proportional sampling probabilities
    n_sent_b = len(sent_train_loader)
    n_hate_b = len(hate_train_loader)
    w_s = n_sent_b ** (1.0 / args.sampling_temp)
    w_h = n_hate_b ** (1.0 / args.sampling_temp)
    p_sent = w_s / (w_s + w_h)
    batches_per_epoch = args.steps_per_epoch if args.steps_per_epoch > 0 else (n_sent_b + n_hate_b)
    print(
        f"Train batches -> Sentiment: {n_sent_b}, Hate: {n_hate_b} | "
        f"Sampling p(sent)={p_sent:.3f}, p(hate)={1.0 - p_sent:.3f} | batches/epoch={batches_per_epoch}"
    )

    sent_class_weights = None
    hate_class_weights = None
    if not args.no_class_weights:
        sent_class_weights = compute_class_weights(np.array(sent_splits["train"]["label"]), sent_cfg["num_labels"])
        hate_class_weights = compute_class_weights(np.array(hate_splits["train"]["label"]), hate_cfg["num_labels"])
        print(f"Class weights -> Sentiment: {sent_class_weights.tolist()} | Hate: {hate_class_weights.tolist()}")

    model = MultiTaskIndicBERT(
        model_name_or_path=args.model_path,
        num_sentiment_labels=sent_cfg["num_labels"],
        num_hate_labels=hate_cfg["num_labels"],
        dropout=args.dropout,
        pooling=args.pooling,
    ).to(device)

    if args.gradient_checkpointing:
        model.encoder.gradient_checkpointing_enable()

    # Align pad token id if needed
    if tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    grouped_params = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(grouped_params, lr=args.lr)

    opt_steps_per_epoch = math.ceil(batches_per_epoch / args.grad_accum)
    total_opt_steps = opt_steps_per_epoch * args.epochs
    if args.max_steps > 0:
        total_opt_steps = min(total_opt_steps, args.max_steps)
    warmup_steps = int(total_opt_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    sent_iter = make_infinite_loader(sent_train_loader)
    hate_iter = make_infinite_loader(hate_train_loader)
    rng = random.Random(args.seed)

    best_dir = os.path.join(base_dir, "results", "models", args.exp_name, "best_model")
    best_mean_f1 = -1.0
    no_improve = 0
    global_opt_step = 0
    history = []

    is_adapted = "adapted" in os.path.basename(os.path.normpath(args.model_path)).lower()
    model_label = "Multi-Task IndicBERTv2 (DAPT)" if is_adapted else "Multi-Task IndicBERTv2 (Base)"

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = {"sentiment": 0.0, "hate": 0.0}
        running_cnt = {"sentiment": 0, "hate": 0}

        for b_idx in range(1, batches_per_epoch + 1):
            task = "sentiment" if rng.random() < p_sent else "hate"
            batch = next(sent_iter if task == "sentiment" else hate_iter)
            labels = batch.pop("labels").to(device)
            inputs = {k: v.to(device) for k, v in batch.items()}
            cw = sent_class_weights if task == "sentiment" else hate_class_weights
            task_w = args.sentiment_weight if task == "sentiment" else args.hate_weight

            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(**inputs, task=task, labels=labels, class_weights=cw)
                loss = (out["loss"] * task_w) / args.grad_accum

            scaler.scale(loss).backward()
            running_loss[task] += float(out["loss"].item())
            running_cnt[task] += 1

            if b_idx % args.grad_accum == 0 or b_idx == batches_per_epoch:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_opt_step += 1

                if global_opt_step % 200 == 0:
                    s_avg = running_loss["sentiment"] / max(running_cnt["sentiment"], 1)
                    h_avg = running_loss["hate"] / max(running_cnt["hate"], 1)
                    print(
                        f"  [Epoch {epoch} | step {global_opt_step}/{total_opt_steps}] "
                        f"sent_loss={s_avg:.4f} ({running_cnt['sentiment']}b) | "
                        f"hate_loss={h_avg:.4f} ({running_cnt['hate']}b) | "
                        f"lr={scheduler.get_last_lr()[0]:.2e}"
                    )

                if args.max_steps > 0 and global_opt_step >= args.max_steps:
                    break

        # Validation on BOTH tasks
        _, _, val_sent = evaluate_task(model, sent_val_loader, "sentiment", sent_cfg["class_names"], device, use_amp)
        _, _, val_hate = evaluate_task(model, hate_val_loader, "hate", hate_cfg["class_names"], device, use_amp)
        mean_f1 = 0.5 * (val_sent["macro_f1"] + val_hate["macro_f1"])
        elapsed = time.time() - t0

        epoch_log = {
            "epoch": epoch,
            "elapsed_sec": round(elapsed, 1),
            "sent_train_loss": round(running_loss["sentiment"] / max(running_cnt["sentiment"], 1), 4),
            "hate_train_loss": round(running_loss["hate"] / max(running_cnt["hate"], 1), 4),
            "val_sent_macro_f1": val_sent["macro_f1"],
            "val_hate_macro_f1": val_hate["macro_f1"],
            "val_mean_macro_f1": round(mean_f1, 4),
        }
        history.append(epoch_log)
        print(
            f"Epoch {epoch} done ({elapsed:.1f}s) | "
            f"val_sent_F1={val_sent['macro_f1']:.4f} | val_hate_F1={val_hate['macro_f1']:.4f} | "
            f"mean_F1={mean_f1:.4f}"
        )

        if mean_f1 > best_mean_f1:
            best_mean_f1 = mean_f1
            no_improve = 0
            model.save_pretrained(
                best_dir,
                tokenizer=tokenizer,
                extra_meta={
                    "exp_name": args.exp_name,
                    "backbone_path": args.model_path,
                    "sentiment_dataset": args.sentiment_dataset,
                    "hate_dataset": args.hate_dataset,
                    "sentiment_classes": sent_cfg["class_names"],
                    "hate_classes": hate_cfg["class_names"],
                    "best_epoch": epoch,
                    "best_val_mean_macro_f1": round(mean_f1, 4),
                    "sampling_temp": args.sampling_temp,
                    "sentiment_weight": args.sentiment_weight,
                    "hate_weight": args.hate_weight,
                },
            )
            print(f"  -> Saved new best Multi-Task checkpoint ({mean_f1:.4f}) to {best_dir}")
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping triggered after {epoch} epochs (patience={args.patience}).")
                break

        if args.max_steps > 0 and global_opt_step >= args.max_steps:
            break

    # Load best validation checkpoint and evaluate ONCE on locked held-out test splits
    print("\nLoading best Multi-Task checkpoint for locked held-out test evaluation...")
    best_model = MultiTaskIndicBERT.from_pretrained(best_dir, map_location="cpu").to(device)

    y_sent_true, y_sent_pred, test_sent = evaluate_task(
        best_model, sent_test_loader, "sentiment", sent_cfg["class_names"], device, use_amp
    )
    y_hate_true, y_hate_pred, test_hate = evaluate_task(
        best_model, hate_test_loader, "hate", hate_cfg["class_names"], device, use_amp
    )

    sent_per_lang = compute_per_language(sent_test_meta, y_sent_true, y_sent_pred, sent_cfg["class_names"])
    hate_per_lang = compute_per_language(hate_test_meta, y_hate_true, y_hate_pred, hate_cfg["class_names"])

    print(f"\n=== HELD-OUT TEST: SENTIMENT ({args.exp_name} on {args.sentiment_dataset}) ===")
    print(test_sent["report_text"])
    print(f"=== HELD-OUT TEST: HATE ({args.exp_name} on {args.hate_dataset}) ===")
    print(test_hate["report_text"])
    if hate_per_lang:
        print("Hate per-language breakdown:", json.dumps(hate_per_lang, indent=2))

    plot_confusion_matrix(
        y_sent_true,
        y_sent_pred,
        sent_cfg["class_names"],
        f"{args.exp_name} — Sentiment\n({args.sentiment_dataset} Test)",
        os.path.join(base_dir, "results", "plots", f"cm_{args.exp_name}_sentiment.png"),
    )
    plot_confusion_matrix(
        y_hate_true,
        y_hate_pred,
        hate_cfg["class_names"],
        f"{args.exp_name} — Hate/Offensive\n({args.hate_dataset} Test)",
        os.path.join(base_dir, "results", "plots", f"cm_{args.exp_name}_hate.png"),
    )

    # Save task-aligned JSON files so Phase 9 compare_models.py reads them cleanly
    save_experiment_result(
        f"{args.exp_name}_sentiment",
        {
            "exp_name": f"{args.exp_name}_sentiment",
            "model": model_label,
            "model_path": args.model_path,
            "checkpoint": best_dir,
            "dataset": args.sentiment_dataset,
            "task": "sentiment",
            "split": "test",
            "num_samples": int(len(y_sent_true)),
            "per_language": sent_per_lang,
            "best_val_mean_macro_f1": round(best_mean_f1, 4),
            **{k: v for k, v in test_sent.items() if k != "report_text"},
        },
        base_dir=base_dir,
    )
    save_experiment_result(
        f"{args.exp_name}_hate",
        {
            "exp_name": f"{args.exp_name}_hate",
            "model": model_label,
            "model_path": args.model_path,
            "checkpoint": best_dir,
            "dataset": args.hate_dataset,
            "task": "hate",
            "split": "test",
            "num_samples": int(len(y_hate_true)),
            "per_language": hate_per_lang,
            "best_val_mean_macro_f1": round(best_mean_f1, 4),
            **{k: v for k, v in test_hate.items() if k != "report_text"},
        },
        base_dir=base_dir,
    )
    save_experiment_result(
        args.exp_name,
        {
            "exp_name": args.exp_name,
            "model": model_label,
            "checkpoint": best_dir,
            "sentiment_dataset": args.sentiment_dataset,
            "hate_dataset": args.hate_dataset,
            "sampling_temp": args.sampling_temp,
            "sentiment_weight": args.sentiment_weight,
            "hate_weight": args.hate_weight,
            "best_val_mean_macro_f1": round(best_mean_f1, 4),
            "test_sentiment_macro_f1": test_sent["macro_f1"],
            "test_sentiment_weighted_f1": test_sent["weighted_f1"],
            "test_hate_macro_f1": test_hate["macro_f1"],
            "test_hate_weighted_f1": test_hate["weighted_f1"],
            "history": history,
        },
        base_dir=base_dir,
    )
    print(f"\nPhase 8 complete for {args.exp_name}. Saved checkpoint -> {best_dir}")


if __name__ == "__main__":
    main()
