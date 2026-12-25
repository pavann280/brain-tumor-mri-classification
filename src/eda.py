"""Step 1 - understand the dataset: class balance, image sizes, sample images.

python -m src.eda
"""
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from . import config, data


def main():
    out = config.REPORTS_DIR / "eda"
    out.mkdir(parents=True, exist_ok=True)
    splits = data.find_split_dirs()

    # 1) class distribution per split
    fig, axes = plt.subplots(1, len(splits), figsize=(5 * len(splits), 4), squeeze=False)
    for ax, (split, d) in zip(axes[0], splits.items()):
        counts = data.class_counts(d)
        ax.bar(counts.keys(), counts.values(), color="#4C78A8")
        ax.set_title(f"{split}: {sum(counts.values())} images")
        ax.tick_params(axis="x", rotation=20)
        print(split, counts)
    fig.tight_layout()
    fig.savefig(out / "class_distribution.png", dpi=130)
    plt.close(fig)

    # 2) image-size consistency
    train_dir = splits["train"]
    files = [f for f in train_dir.rglob("*") if f.suffix.lower() in config.IMAGE_EXTS]
    random.seed(config.SEED)
    sample = random.sample(files, min(300, len(files)))
    sizes = {}
    for f in sample:
        with Image.open(f) as im:
            sizes[im.size] = sizes.get(im.size, 0) + 1
    print(f"{len(sizes)} distinct resolutions in a {len(sample)}-image sample (top 5):",
          sorted(sizes.items(), key=lambda kv: -kv[1])[:5])

    # 3) sample grid
    classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    fig, axes = plt.subplots(len(classes), 5, figsize=(11, 2.3 * len(classes)), squeeze=False)
    for r, cls in enumerate(classes):
        imgs = [f for f in (train_dir / cls).rglob("*") if f.suffix.lower() in config.IMAGE_EXTS]
        for c, f in enumerate(random.sample(imgs, min(5, len(imgs)))):
            axes[r][c].imshow(Image.open(f).convert("RGB"))
            axes[r][c].axis("off")
            if c == 0:
                axes[r][c].set_title(cls, loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "sample_images.png", dpi=110)
    print("EDA figures saved to", out)


if __name__ == "__main__":
    main()
