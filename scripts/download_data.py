"""Download the Brain Tumor MRI dataset from Kaggle into data/brain_tumor_mri.

Requires a Kaggle account:  pip install kagglehub  and  either `kagglehub.login()`
or a ~/.kaggle/kaggle.json API token.

Default slug is the popular 4-class dataset (glioma / meningioma / pituitary / notumor).
Use --slug if your mentor points you to a different copy.
"""
import argparse
import shutil
from pathlib import Path

import kagglehub

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--slug", default="masoudnickparvar/brain-tumor-mri-dataset")
    p.add_argument("--dest", default=str(ROOT / "data" / "brain_tumor_mri"))
    a = p.parse_args()

    src = Path(kagglehub.dataset_download(a.slug))
    dest = Path(a.dest)
    if dest.exists():
        print(f"{dest} already exists - leaving it untouched.")
        return
    shutil.copytree(src, dest)
    print("Dataset ready at", dest)
    print("Subfolders:", sorted(p.name for p in dest.iterdir()))


if __name__ == "__main__":
    main()
