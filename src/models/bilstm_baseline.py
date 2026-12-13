import os
import sys
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset as TorchDataset

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data.splits import load_processed_splits
from evaluation.metrics import (
    DATASET_CONFIGS,
    compute_classification_metrics,
    plot_confusion_matrix,
    save_experiment_result,
)


class SimpleVocab:
    def __init__(self, texts, max_vocab_size=25000):
        self.pad_idx = 0
        self.unk_idx = 1
        self.word2idx = {"<PAD>": self.pad_idx, "<UNK>": self.unk_idx}

        counter = Counter()
        for text in texts:
            counter.update(str(text).split())

        for word, _ in counter.most_common(max_vocab_size - 2):
            self.word2idx[word] = len(self.word2idx)

    def __len__(self):
        return len(self.word2idx)

    def encode(self, text, max_len=128):
        tokens = str(text).split()
        idx_seq = [self.word2idx.get(w, self.unk_idx) for w in tokens][:max_len]
        if len(idx_seq) < max_len:
            idx_seq.extend([self.pad_idx] * (max_len - len(idx_seq)))
        return idx_seq


class TextDataset(TorchDataset):
    def __init__(self, texts, labels, vocab, max_len=128):
        self.encoded_texts = [vocab.encode(t, max_len) for t in texts]
        self.labels = [int(y) for y in labels]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.encoded_texts[idx], dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        embedded = self.dropout(self.embedding(x))
        output, (hidden, _) = self.lstm(embedded)
        hidden_concat = self.dropout(torch.cat((hidden[-2, :, :], hidden[-1, :, :]), dim=1))
        return self.fc(hidden_concat)


def _predict(model, loader, device):
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for texts, targets in loader:
            texts = texts.to(device)
            out = model(texts)
            preds = torch.argmax(out, dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(targets.tolist())
    return all_targets, all_preds


def train_and_evaluate(model, train_loader, val_loader, test_loader, class_weights, class_names, ds_name, plot_path, device):
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    best_val_f1 = -1.0
    best_state = None
    patience = 3
    no_improve = 0

    for epoch in range(10):
        model.train()
        for texts, targets in train_loader:
            texts, targets = texts.to(device), targets.to(device)
            optimizer.zero_grad()
            out = model(texts)
            loss = criterion(out, targets)
            loss.backward()
            optimizer.step()

        y_val_true, y_val_pred = _predict(model, val_loader, device)
        val_metrics = compute_classification_metrics(y_val_true, y_val_pred, class_names)
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    y_true, y_pred = _predict(model, test_loader, device)
    metrics = compute_classification_metrics(y_true, y_pred, class_names)
    plot_confusion_matrix(y_true, y_pred, class_names, f"BiLSTM Confusion Matrix\n({ds_name})", plot_path)
    return len(y_true), metrics


def run_bilstm_baseline():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    out_dir = os.path.join(base_dir, "results")
    plot_dir = os.path.join(out_dir, "plots")
    metrics_log_path = os.path.join(out_dir, "classical_baseline_metrics.txt")

    datasets_to_eval = ["thar", "dravidian", "hate_combined", "olid", "indicsentiment"]
    log_lines = ["\n=== NEURAL BASELINE (BiLSTM) METRICS (VAL EARLY-STOP -> HELD-OUT TEST) ===\n"]

    for ds_name in datasets_to_eval:
        cfg = DATASET_CONFIGS[ds_name]
        splits = load_processed_splits(ds_name, base_dir=base_dir)
        df_tr = pd.DataFrame(splits["train"])
        df_va = pd.DataFrame(splits["val"])
        df_te = pd.DataFrame(splits["test"])

        vocab = SimpleVocab(df_tr["text"])
        train_ds = TextDataset(df_tr["text"], df_tr["label"], vocab)
        val_ds = TextDataset(df_va["text"], df_va["label"], vocab)
        test_ds = TextDataset(df_te["text"], df_te["label"], vocab)

        train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

        labels = df_tr["label"].values
        counts = np.bincount(labels, minlength=cfg["num_labels"])
        total = len(labels)
        weights = [total / (cfg["num_labels"] * c) if c > 0 else 0.0 for c in counts]

        model = BiLSTMClassifier(len(vocab), embed_dim=128, hidden_dim=128, num_classes=cfg["num_labels"]).to(device)
        plot_path = os.path.join(plot_dir, f"cm_bilstm_{ds_name}.png")

        n_test, metrics = train_and_evaluate(
            model, train_loader, val_loader, test_loader, weights, cfg["class_names"], ds_name, plot_path, device
        )

        print(
            f"[BiLSTM | {ds_name}] n={n_test} | Acc={metrics['accuracy']:.4f} | "
            f"Macro-F1={metrics['macro_f1']:.4f} | Weighted-F1={metrics['weighted_f1']:.4f}"
        )

        log_lines.append(f"--- {ds_name} | BiLSTM (n={n_test}) ---")
        log_lines.append(f"Accuracy: {metrics['accuracy']:.4f}")
        log_lines.append(f"Precision (Macro): {metrics['macro_precision']:.4f}")
        log_lines.append(f"Recall (Macro): {metrics['macro_recall']:.4f}")
        log_lines.append(f"F1 (Macro): {metrics['macro_f1']:.4f}")
        log_lines.append(f"F1 (Weighted): {metrics['weighted_f1']:.4f}")
        log_lines.append(metrics["report_text"] + "\n")

        save_experiment_result(
            f"bilstm_{ds_name}",
            {
                "model": "BiLSTM",
                "dataset": ds_name,
                "task": cfg["task"],
                "split": "test",
                "num_samples": n_test,
                **{k: v for k, v in metrics.items() if k != "report_text"},
            },
            base_dir=base_dir,
        )

    with open(metrics_log_path, "a", encoding="utf-8") as f:
        f.write("\n".join(log_lines))
    print(f"Appended BiLSTM metrics -> {metrics_log_path}")


if __name__ == "__main__":
    run_bilstm_baseline()
