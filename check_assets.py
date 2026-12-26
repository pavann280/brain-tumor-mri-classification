"""Check the bundled kernel arrays before starting the demo. No scan data needed."""
import json
from pathlib import Path

import numpy as np

MODELS = Path(__file__).resolve().parent / "models"


def check(folder=MODELS):
    labels = json.loads((folder / "class_names.json").read_text())
    if labels != ["glioma", "meningioma", "notumor", "pituitary"]:
        raise ValueError("Unexpected class order. The first score receives the glioma offset.")
    rows = 0
    for name in ["support_0.npz", "support_1.npz"]:
        with np.load(folder / name, allow_pickle=False) as archive:
            features = archive["features"]
            if features.ndim != 2 or features.shape[1] != 3392 or not np.isfinite(features).all():
                raise ValueError(f"Invalid feature block: {name}")
            rows += features.shape[0]
    with np.load(folder / "readout.npz", allow_pickle=False) as archive:
        weights, bias = archive["weights"], archive["bias"]
        if not rows or weights.shape != (rows, len(labels)) or not np.isfinite(weights).all():
            raise ValueError("The readout does not match the feature rows and classes")
        if bias.size != 1 or not np.isfinite(bias).all():
            raise ValueError("Expected one finite glioma offset")
        print(f"{rows:,} support rows · {len(labels)} labels · offset {bias.item():+.2f}")


if __name__ == "__main__":
    check()
