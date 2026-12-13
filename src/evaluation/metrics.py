import json
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

DATASET_CONFIGS = {
    "thar": {"task": "hate", "class_names": ["Non-Offensive", "Offensive/Hate"], "num_labels": 2},
    "dravidian": {"task": "hate", "class_names": ["Non-Offensive", "Offensive/Hate"], "num_labels": 2},
    "olid": {"task": "hate", "class_names": ["Non-Offensive", "Offensive/Hate"], "num_labels": 2},
    "hate_combined": {"task": "hate", "class_names": ["Non-Offensive", "Offensive/Hate"], "num_labels": 2},
    "indicsentiment": {"task": "sentiment", "class_names": ["Positive", "Negative"], "num_labels": 2},
}


def compute_classification_metrics(y_true, y_pred, class_names):
    labels_list = list(range(len(class_names)))
    acc = float(accuracy_score(y_true, y_pred))
    macro_p = float(precision_score(y_true, y_pred, labels=labels_list, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, labels=labels_list, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels_list, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=labels_list, average="weighted", zero_division=0))

    report_text = classification_report(
        y_true, y_pred, labels=labels_list, target_names=class_names, digits=4, zero_division=0
    )
    report_dict = classification_report(
        y_true, y_pred, labels=labels_list, target_names=class_names, output_dict=True, zero_division=0
    )
    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "report_text": report_text,
        "report_dict": report_dict,
    }


def plot_confusion_matrix(y_true, y_pred, class_names, title, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    labels_list = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels_list)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def save_experiment_result(exp_name, payload, base_dir=None):
    if base_dir is None:
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    exp_dir = os.path.join(base_dir, "results", "experiments")
    os.makedirs(exp_dir, exist_ok=True)
    out_path = os.path.join(exp_dir, f"{exp_name}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return out_path

