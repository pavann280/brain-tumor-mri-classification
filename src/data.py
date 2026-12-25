"""Dataset loading, class-balance helpers and augmentation."""
import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from . import config

log = logging.getLogger(__name__)
AUTOTUNE = tf.data.AUTOTUNE


def find_split_dirs(data_dir: Path = config.DATA_DIR) -> dict:
    """Locate train / val / test folders, tolerating common naming variants."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {data_dir}\n"
            "Download it with `python scripts/download_data.py` or set BTMRI_DATA_DIR."
        )
    found = {}
    for split, aliases in config.SPLIT_ALIASES.items():
        for alias in aliases:
            if (data_dir / alias).is_dir():
                found[split] = data_dir / alias
                break
    if "train" not in found:
        raise FileNotFoundError(
            f"No training folder (one of {config.SPLIT_ALIASES['train']}) inside {data_dir}"
        )
    return found


def class_counts(split_dir: Path) -> dict:
    """Number of images per class folder."""
    counts = {}
    for cls in sorted(p for p in Path(split_dir).iterdir() if p.is_dir()):
        counts[cls.name] = sum(
            1 for f in cls.rglob("*") if f.suffix.lower() in config.IMAGE_EXTS
        )
    return counts


def _load(directory, shuffle, subset=None, validation_split=None):
    return keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="categorical",
        color_mode="rgb",                 # MRI slices are grayscale; replicate to 3 channels
        image_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        shuffle=shuffle,
        seed=config.SEED,
        validation_split=validation_split,
        subset=subset,
    )


def get_augmenter() -> keras.Sequential:
    """Augmentation pipeline (rotation, flips, zoom, shifts, brightness).

    Applied only to the training set, inside the tf.data pipeline, so the saved
    models stay clean and inference never augments.
    """
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.08),                      # about +/- 29 degrees
            layers.RandomZoom(0.15),
            layers.RandomTranslation(0.1, 0.1),
            layers.RandomBrightness(0.2, value_range=(0, 255)),
        ],
        name="augmentation",
    )


def load_datasets(augment: bool = True, data_dir: Path = config.DATA_DIR):
    """Return (train_ds, val_ds, test_ds, class_names).

    Pixels are left in 0-255; each model normalises internally (see models.py),
    which keeps the saved .h5 files self-contained for the Streamlit app.
    """
    splits = find_split_dirs(data_dir)

    if "val" in splits:
        train_ds = _load(splits["train"], shuffle=True)
        val_ds = _load(splits["val"], shuffle=False)
    else:
        log.info("No validation folder found; holding out %.0f%% of train.", config.VAL_SPLIT * 100)
        # Both subsets MUST use the same shuffle + seed, otherwise the split is
        # computed on different file orders: val becomes a single class and leaks into train.
        train_ds = _load(splits["train"], True, "training", config.VAL_SPLIT)
        val_ds = _load(splits["train"], True, "validation", config.VAL_SPLIT)

    if "test" in splits:
        test_ds = _load(splits["test"], shuffle=False)
    else:
        log.warning("No test folder found; the validation split is reused as the test set.")
        test_ds = val_ds

    class_names = train_ds.class_names

    if augment:
        aug = get_augmenter()
        train_ds = train_ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=AUTOTUNE)

    return (
        train_ds.prefetch(AUTOTUNE),
        val_ds.prefetch(AUTOTUNE),
        test_ds.prefetch(AUTOTUNE),
        class_names,
    )


def compute_class_weights(class_names, data_dir: Path = config.DATA_DIR) -> dict:
    """Balanced class weights {class_index: weight} to counter class imbalance."""
    counts = class_counts(find_split_dirs(data_dir)["train"])
    n = [max(counts.get(c, 0), 1) for c in class_names]
    total, k = sum(n), len(n)
    return {i: total / (k * c) for i, c in enumerate(n)}


def save_class_names(class_names) -> None:
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.class_names_path().write_text(json.dumps(list(class_names), indent=2))


def load_class_names() -> list:
    return json.loads(config.class_names_path().read_text())
