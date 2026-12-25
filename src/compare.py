"""Compare all evaluated models and pick the one to deploy.

python -m src.compare
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import config


def load_metrics() -> pd.DataFrame:
    rows = []
    for f in sorted(config.REPORTS_DIR.glob("*/metrics.json")):
        m = json.loads(f.read_text())
        rows.append({k: m[k] for k in (
            "model", "accuracy", "precision_macro", "recall_macro", "f1_macro",
            "params", "model_size_mb", "inference_ms_per_image", "train_minutes")})
    if not rows:
        raise SystemExit("No metrics found - run `python -m src.evaluate` first.")
    return pd.DataFrame(rows)


def choose_best(df: pd.DataFrame) -> str:
    """Best macro-F1 wins; models within 0.5 pt of the top are tie-broken by speed."""
    top = df["f1_macro"].max()
    contenders = df[df["f1_macro"] >= top - 0.005]
    return contenders.sort_values("inference_ms_per_image").iloc[0]["model"]


def main():
    df = load_metrics().sort_values("f1_macro", ascending=False).reset_index(drop=True)
    best = choose_best(df)

    df.to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)
    (config.REPORTS_DIR / "model_comparison.md").write_text(
        df.round(4).to_markdown(index=False) + f"\n\n**Selected for deployment:** `{best}`\n"
    )

    fig, ax = plt.subplots(figsize=(9, 4.5))
    df.set_index("model")[["accuracy", "precision_macro", "recall_macro", "f1_macro"]].plot.bar(ax=ax)
    ax.set_ylim(max(0, df[["accuracy", "f1_macro"]].min().min() - 0.1), 1.0)
    ax.set_title("Test-set performance by model")
    ax.set_ylabel("score")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=0)
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "model_comparison.png", dpi=130)

    config.MODELS_DIR.mkdir(exist_ok=True)
    (config.MODELS_DIR / "best_model.json").write_text(json.dumps({"best_model": best}, indent=2))
    print(df.round(4).to_string(index=False))
    print(f"\nBest model for deployment: {best}")


if __name__ == "__main__":
    main()
