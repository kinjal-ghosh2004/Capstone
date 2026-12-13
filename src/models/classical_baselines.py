import os
import sys
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data.splits import load_processed_splits
from evaluation.metrics import (
    DATASET_CONFIGS,
    compute_classification_metrics,
    plot_confusion_matrix,
    save_experiment_result,
)


def run_classical_baselines():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    out_dir = os.path.join(base_dir, "results")
    plot_dir = os.path.join(out_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    metrics_log_path = os.path.join(out_dir, "classical_baseline_metrics.txt")
    log_lines = ["=== CLASSICAL BASELINES METRICS (HELD-OUT TEST SPLITS) ===\n"]

    datasets_to_eval = ["thar", "dravidian", "hate_combined", "olid", "indicsentiment"]

    for ds_name in datasets_to_eval:
        cfg = DATASET_CONFIGS[ds_name]
        splits = load_processed_splits(ds_name, base_dir=base_dir)
        df_train = pd.DataFrame(splits["train"])
        df_test = pd.DataFrame(splits["test"])

        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), max_features=30000, sublinear_tf=True)
        X_train_vec = vectorizer.fit_transform(df_train["text"])
        X_test_vec = vectorizer.transform(df_test["text"])
        y_train = df_train["label"].values
        y_test = df_test["label"].values

        models = {
            "TF-IDF + Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            "TF-IDF + SVM": LinearSVC(class_weight="balanced", random_state=42),
        }

        for model_name, model in models.items():
            model.fit(X_train_vec, y_train)
            y_pred = model.predict(X_test_vec)
            metrics = compute_classification_metrics(y_test, y_pred, cfg["class_names"])

            short_m = "lr" if "Logistic" in model_name else "svm"
            plot_path = os.path.join(plot_dir, f"cm_tfidf_{short_m}_{ds_name}.png")
            plot_confusion_matrix(y_test, y_pred, cfg["class_names"], f"{model_name}\n({ds_name})", plot_path)

            print(
                f"[{model_name} | {ds_name}] n={len(y_test)} | Acc={metrics['accuracy']:.4f} | "
                f"Macro-F1={metrics['macro_f1']:.4f} | Weighted-F1={metrics['weighted_f1']:.4f}"
            )

            log_lines.append(f"--- {ds_name} | {model_name} (n={len(y_test)}) ---")
            log_lines.append(f"Accuracy: {metrics['accuracy']:.4f}")
            log_lines.append(f"Precision (Macro): {metrics['macro_precision']:.4f}")
            log_lines.append(f"Recall (Macro): {metrics['macro_recall']:.4f}")
            log_lines.append(f"F1 (Macro): {metrics['macro_f1']:.4f}")
            log_lines.append(f"F1 (Weighted): {metrics['weighted_f1']:.4f}")
            log_lines.append(metrics["report_text"] + "\n")

            save_experiment_result(
                f"tfidf_{short_m}_{ds_name}",
                {
                    "model": model_name,
                    "dataset": ds_name,
                    "task": cfg["task"],
                    "split": "test",
                    "num_samples": int(len(y_test)),
                    **{k: v for k, v in metrics.items() if k != "report_text"},
                },
                base_dir=base_dir,
            )

    with open(metrics_log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))
    print(f"Saved classical baseline metrics -> {metrics_log_path}")


if __name__ == "__main__":
    run_classical_baselines()
