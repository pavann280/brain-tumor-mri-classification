"""Train the custom CNN and/or transfer-learning models.

Examples
--------
python -m src.train --model custom_cnn
python -m src.train --model mobilenetv2 --epochs 15 --fine-tune-epochs 10
python -m src.train --model all
"""
import argparse
import json
import logging
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow import keras

from . import config, data, models

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("train")


def _callbacks(path, monitor_start=None):
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=config.EARLY_STOP_PATIENCE, restore_best_weights=True
        ),
        keras.callbacks.ModelCheckpoint(
            str(path), monitor="val_loss", save_best_only=True,
            initial_value_threshold=monitor_start,
        ),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3, min_lr=1e-7),
    ]


def _compile(model, lr):
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )


def plot_history(history: dict, out_path, title, phase_boundary=None):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, label in zip(axes, ("accuracy", "loss"), ("Accuracy", "Loss")):
        ax.plot(history[key], label="train")
        ax.plot(history[f"val_{key}"], label="validation")
        if phase_boundary:
            ax.axvline(phase_boundary - 0.5, ls="--", c="grey", label="fine-tuning starts")
        ax.set_title(f"{title} - {label}")
        ax.set_xlabel("epoch")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def train_model(name, epochs, fine_tune_epochs, pretrained=True, use_class_weights=True):
    train_ds, val_ds, _, class_names = data.load_datasets(augment=True)
    data.save_class_names(class_names)
    weights = data.compute_class_weights(class_names) if use_class_weights else None

    model = models.build_model(name, len(class_names), pretrained=pretrained)
    out = config.model_path(name)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    report_dir = config.REPORTS_DIR / name
    report_dir.mkdir(parents=True, exist_ok=True)

    start = time.time()
    _compile(model, config.LEARNING_RATE)
    log.info("[%s] phase 1: %d epochs, %s params", name, epochs, f"{model.count_params():,}")
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                   class_weight=weights, callbacks=_callbacks(out), verbose=2)
    history = {k: list(v) for k, v in h1.history.items()}
    boundary = None

    if name != config.CUSTOM_MODEL and fine_tune_epochs > 0:
        models.unfreeze_top_layers(model)
        _compile(model, config.FINE_TUNE_LR)
        boundary = len(history["loss"])
        log.info("[%s] phase 2 (fine-tuning): up to %d epochs", name, fine_tune_epochs)
        h2 = model.fit(
            train_ds, validation_data=val_ds, epochs=fine_tune_epochs,
            class_weight=weights, verbose=2,
            callbacks=_callbacks(out, monitor_start=min(history["val_loss"])),
        )
        for k, v in h2.history.items():
            history.setdefault(k, []).extend(v)

    train_seconds = time.time() - start
    if not out.exists():                       # safety net: checkpoint never fired
        model.save(out)

    (report_dir / "history.json").write_text(
        json.dumps({"history": history, "train_seconds": train_seconds,
                    "fine_tune_start_epoch": boundary}, indent=2)
    )
    plot_history(history, report_dir / "training_curves.png", name, boundary)
    log.info("[%s] done in %.1f min -> %s", name, train_seconds / 60, out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model", default="all", help=f"one of {config.ALL_MODELS} or 'all'")
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--fine-tune-epochs", type=int, default=config.FINE_TUNE_EPOCHS)
    p.add_argument("--no-pretrained", action="store_true",
                   help="random init instead of ImageNet weights (offline smoke tests only)")
    p.add_argument("--no-class-weights", action="store_true")
    a = p.parse_args()

    names = config.ALL_MODELS if a.model == "all" else [a.model]
    for name in names:
        train_model(name, a.epochs, a.fine_tune_epochs,
                    pretrained=not a.no_pretrained, use_class_weights=not a.no_class_weights)


if __name__ == "__main__":
    main()
