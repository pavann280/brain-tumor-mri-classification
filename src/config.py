"""Central configuration for the Brain Tumor MRI classification project.

Everything tweakable lives here so the other modules stay free of magic numbers.
Paths can be overridden with environment variables (handy on Colab / Kaggle).
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Where the dataset lives (see README for the expected folder layout).
DATA_DIR = Path(os.environ.get("BTMRI_DATA_DIR", ROOT / "data" / "brain_tumor_mri"))
MODELS_DIR = Path(os.environ.get("BTMRI_MODELS_DIR", ROOT / "models"))
REPORTS_DIR = Path(os.environ.get("BTMRI_REPORTS_DIR", ROOT / "reports"))

# Image / training settings
IMG_SIZE = (224, 224)
INPUT_SHAPE = (*IMG_SIZE, 3)
BATCH_SIZE = 32
SEED = 42
VAL_SPLIT = 0.15          # only used when the dataset has no validation folder

# Training schedule
EPOCHS = 30               # custom CNN, or phase 1 (frozen base) of transfer learning
FINE_TUNE_EPOCHS = 15     # phase 2 (top layers unfrozen)
LEARNING_RATE = 1e-3
FINE_TUNE_LR = 1e-5
FINE_TUNE_LAYERS = 30     # how many layers of the pretrained base to unfreeze
EARLY_STOP_PATIENCE = 6

# Models that can be trained / compared
CUSTOM_MODEL = "custom_cnn"
TRANSFER_MODELS = ["resnet50", "mobilenetv2", "inceptionv3", "efficientnetb0"]
ALL_MODELS = [CUSTOM_MODEL, *TRANSFER_MODELS]

# Folder-name aliases so different copies of the dataset all work.
SPLIT_ALIASES = {
    "train": ["Training", "train", "Train", "training"],
    "val": ["Validation", "valid", "val", "validation", "Valid"],
    "test": ["Testing", "test", "Test", "testing"],
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def model_path(name: str) -> Path:
    return MODELS_DIR / f"{name}.h5"


def class_names_path() -> Path:
    return MODELS_DIR / "class_names.json"
