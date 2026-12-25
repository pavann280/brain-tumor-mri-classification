"""Create a tiny fake 4-class image dataset to smoke-test the pipeline offline.

NOT for real results - only proves the code runs end to end.
python scripts/make_synthetic_data.py /tmp/fake_mri
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
rng = np.random.default_rng(0)


def make(cls_idx, size=256):
    yy, xx = np.mgrid[:size, :size]
    img = rng.normal(40, 10, (size, size))
    img += 120 * (((yy - size / 2) ** 2 + (xx - size / 2) ** 2) < (size * 0.4) ** 2)  # "skull"
    if cls_idx != 2:                                         # lesion position differs per class
        cy, cx = [(0.35, 0.35), (0.35, 0.65), None, (0.7, 0.5)][cls_idx]
        img += 90 * (((yy - cy * size) ** 2 + (xx - cx * size) ** 2) < (size * 0.08) ** 2)
    return Image.fromarray(np.clip(img, 0, 255).astype("uint8"))


def main(root, n_train=40, n_test=12):
    root = Path(root)
    for split, n in (("Training", n_train), ("Testing", n_test)):
        for i, cls in enumerate(CLASSES):
            d = root / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for k in range(n):
                make(i).save(d / f"{cls}_{k}.jpg")
    print("synthetic data at", root)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/fake_mri")
