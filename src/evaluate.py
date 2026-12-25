"""Evaluate trained models on the test set.

python -m src.evaluate --model all
"""
import argparse
import json
import logging
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from . import config, data, models

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("evaluate")


def plot_confusion(cm, class_names, out_path, title):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    for ax, mat, fmt, sub in ((axes[0], cm, "d", "counts"), (axes[1], norm, ".2f", "row-normalised")):
        sns.heatmap(mat, annot=True, fmt=fmt, cmap="Blues", cbar=False, ax=ax,
                    xticklabels=class_names, yticklabels=class_names)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{title} ({sub})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def evaluate_model(name):
    _, _, test_ds, class_names = data.load_datasets(augment=False)
    path = config.model_path(name)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - train it first (python -m src.train --model {name})")
    model = models.load_trained(path)

    y_true = np.concatenate([np.argmax(y, axis=1) for _, y in test_ds])
    t0 = time.time()
    y_prob = model.predict(test_ds, verbose=0)
    infer_ms = (time.time() - t0) / len(y_true) * 1000
    y_pred = np.argmax(y_prob, axis=1)

    report = classification_report(y_true, y_pred, target_names=class_names,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))

    out_dir = config.REPORTS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion(cm, class_names, out_dir / "confusion_matrix.png", name)

    train_seconds = None
    hist_file = out_dir / "history.json"
    if hist_file.exists():
        train_seconds = json.loads(hist_file.read_text()).get("train_seconds")

    metrics = {
        "model": name,
        "accuracy": report["accuracy"],
        "precision_macro": report["macro avg"]["precision"],
        "recall_macro": report["macro avg"]["recall"],
        "f1_macro": report["macro avg"]["f1-score"],
        "per_class": {c: report[c] for c in class_names},
        "confusion_matrix": cm.tolist(),
        "params": int(model.count_params()),
        "model_size_mb": round(path.stat().st_size / 1e6, 1),
        "inference_ms_per_image": round(infer_ms, 2),
        "train_minutes": round(train_seconds / 60, 1) if train_seconds else None,
        "n_test_images": int(len(y_true)),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info("[%s] acc=%.4f  macroF1=%.4f  (%d test images)",
             name, metrics["accuracy"], metrics["f1_macro"], len(y_true))
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="all", help=f"one of {config.ALL_MODELS} or 'all'")
    a = p.parse_args()
    names = config.ALL_MODELS if a.model == "all" else [a.model]
    for name in names:
        if config.model_path(name).exists() or a.model != "all":
            evaluate_model(name)
        else:
            log.warning("Skipping %s (no trained model found)", name)


if __name__ == "__main__":
    main()
