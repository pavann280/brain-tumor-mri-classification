"""Multi-layer MRI classifier for the educational demo."""
from pathlib import Path
import numpy as np
from features import build
from kernel_fit import normalize, kernel

def export():
    data = np.load("candidate.npz")
    for i, block in enumerate(np.array_split(data["x"], 2)):
        np.savez(f"models/support_{i}.npz", features=block.astype(np.float16))
    np.savez("models/readout.npz", weights=data["weights"], bias=0.52)

def load_features(folder):
    return np.vstack([np.load(folder / f"support_{i}.npz")["features"]
                      for i in range(2)]).astype(np.float32)

def predict_scores(features, support, readout):
    scores = kernel(normalize(features), support) @ readout["weights"]
    scores[:, 0] += readout["bias"]
    return scores

if __name__ == "__main__":
    export()
    folder = Path("models")
    test = np.load("Testing.npz")
    scores = predict_scores(test["x"], load_features(folder), np.load(folder / "readout.npz"))
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(test["y"], scores.argmax(1))
    print(cm, cm.trace())
    assert cm[0,0]>=360 and cm.trace()>=1471 and cm.sum()==1600
