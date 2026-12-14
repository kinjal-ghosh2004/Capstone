import argparse
import glob
import json
import math
import os
import shutil
import sys
import pandas as pd
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForMaskedLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data.build_dapt_corpus import build_leak_free_dapt_corpus
from data.preprocessing import normalize_text
from data.tokenize_utils import DEFAULT_ADAPTED_MODEL, DEFAULT_BASE_MODEL, get_tokenizer


def verify_no_leakage(corpus_path, base_dir):
    proc_root = os.path.join(base_dir, "Datasets", "processed")
    held_out = set()
    for ds_name in ("thar", "dravidian", "olid", "hate_combined", "indicsentiment"):
        for sp in ("val", "test"):
            fp = os.path.join(proc_root, ds_name, f"{sp}.jsonl")
            if os.path.exists(fp):
                df = pd.read_json(fp, lines=True)
                for t in df["text"].astype(str):
                    held_out.add(normalize_text(t))
    with open(corpus_path, "r", encoding="utf-8") as f:
        corpus_lines = {normalize_text(line) for line in f if line.strip()}
    overlap = corpus_lines & held_out
    if overlap:
        raise RuntimeError(f"Leakage check failed: {len(overlap)} corpus lines overlap with val/test splits!")
    print(f"Leakage check PASSED: 0 overlap across {len(corpus_lines)} DAPT lines vs {len(held_out)} val/test texts.")
    return len(corpus_lines)


def main():
    parser = argparse.ArgumentParser(description="Phase 7: Leak-Free Domain-Adaptive Pretraining (DAPT) for IndicBERTv2")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max_length", type=int, default=160)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    args = parser.parse_args()

    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    corpus_path = os.path.join(base_dir, "Datasets", "corpus_dapt_clean.txt")
    if not os.path.exists(corpus_path):
        build_leak_free_dapt_corpus(base_dir)

    num_corpus_lines = verify_no_leakage(corpus_path, base_dir)

    print(f"Loading base IndicBERTv2 tokenizer & model from: {DEFAULT_BASE_MODEL}")
    tokenizer = get_tokenizer(DEFAULT_BASE_MODEL)
    raw_datasets = load_dataset("text", data_files={"train": corpus_path})
    split = raw_datasets["train"].train_test_split(test_size=0.05, seed=42)

    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, max_length=args.max_length)

    tokenized_datasets = split.map(tokenize_function, batched=True, remove_columns=["text"])

    model = AutoModelForMaskedLM.from_pretrained(DEFAULT_BASE_MODEL)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=True, mlm_probability=0.15)
    output_dir = os.path.join(base_dir, "results", "models", "dapt")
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
        save_total_limit=1,
        save_only_model=True,
        fp16=use_cuda,
        warmup_steps=200,
        weight_decay=0.01,
        report_to="none",
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["test"],
        data_collator=data_collator,
    )

    print("Starting leak-free Domain-Adaptive Pretraining (MLM)...")
    train_res = trainer.train()
    eval_results = trainer.evaluate()
    perplexity = math.exp(eval_results["eval_loss"])
    print(f"DAPT Eval Loss: {eval_results['eval_loss']:.4f} | Perplexity: {perplexity:.2f}")

    os.makedirs(DEFAULT_ADAPTED_MODEL, exist_ok=True)
    trainer.save_model(DEFAULT_ADAPTED_MODEL)
    tokenizer.save_pretrained(DEFAULT_ADAPTED_MODEL)
    shutil.rmtree(output_dir, ignore_errors=True)

    metrics = {
        "corpus_path": corpus_path,
        "corpus_lines": num_corpus_lines,
        "epochs": args.epochs,
        "train_loss": round(float(train_res.training_loss), 4),
        "eval_loss": round(float(eval_results["eval_loss"]), 4),
        "perplexity": round(float(perplexity), 4),
        "adapted_model_dir": DEFAULT_ADAPTED_MODEL,
    }
    metrics_fp = os.path.join(base_dir, "results", "dapt_metrics.json")
    with open(metrics_fp, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved DAPT weights -> {DEFAULT_ADAPTED_MODEL} and metrics -> {metrics_fp}")


if __name__ == "__main__":
    main()
