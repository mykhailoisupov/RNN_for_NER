"""W&B histories of the transformer runs -> docs/figures/transformer_curves.png and transformer_gradient_flow.png, and
the per-epoch scores as a table.

    uv run --group eda --env-file .env python -m scripts.transformer_figures
"""
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wandb

from scripts.figures import COLORS, FIGURES, mean_abs, style
from src.config import WANDB_ENTITY, WANDB_TRANSFORMER_PROJECT

RUNS = {
    "vgg9k380": "base, no ¶",
    "ovr42pmq": "base, ¶",
    "3x2o7f1n": "large, seed 42",
    "yucwabp8": "large, seed 1",
    "ypc6245r": "large, seed 2",
}
FLOW_RUNS = ("ovr42pmq", "3x2o7f1n")
MATRICES = ("attention.self.query", "attention.self.value", "intermediate.dense", "output.dense")
LAYER = re.compile(r"gradients/\w+\.encoder\.layer\.(\d+)\.(.+)\.weight$")


def history(run_id):
    run = wandb.Api().run(f"{WANDB_ENTITY}/{WANDB_TRANSFORMER_PROJECT}/{run_id}")
    return list(run.scan_history(page_size=1000))


def steps(rows, key):
    return np.array([(r["train/global_step"], r[key]) for r in rows if r.get(key) is not None])


def per_epoch(rows):
    keys = ["eval/loss", "eval/val_f1", "eval/val_f1_kyiv", "eval/sample_f1"]
    df = pd.DataFrame([{k: r[k] for k in ["train/epoch", *keys]} for r in rows if r.get("eval/val_f1") is not None])
    return df.rename(columns=lambda k: k.split("/")[1]).round({"epoch": 0})


def layer_flow(rows):
    """Mean |gradient| of the encoder's weight matrices per layer, over the first and the last fifth of the steps. The
    hooks see fp16 gradients before the loss scale is undone, so only layers of one fifth compare."""
    logged = [r for r in rows if any(isinstance(v, dict) for k, v in r.items() if k.startswith("gradients/"))]
    fifth = max(1, len(logged) // 5)
    out = {}
    for part, chunk in (("first fifth", logged[:fifth]), ("last fifth", logged[-fifth:])):
        by_layer = {}
        for r in chunk:
            for key, hist in r.items():
                if isinstance(hist, dict) and (m := LAYER.match(key)) and m[2] in MATRICES:
                    by_layer.setdefault(int(m[1]), []).append(mean_abs(hist))
        head = [mean_abs(r[k]) for r in chunk for k in r if k.endswith("classifier.weight") and isinstance(r[k], dict)]
        out[part] = np.array([np.mean(by_layer[k]) for k in sorted(by_layer)]), np.mean(head)
    return out


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    rows = {run_id: history(run_id) for run_id in RUNS}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for (run_id, label), color in zip(RUNS.items(), COLORS):
        loss, norm = steps(rows[run_id], "train/loss"), steps(rows[run_id], "train/grad_norm")
        smooth = pd.Series(loss[:, 1]).rolling(5, center=True, min_periods=1).mean()
        dash = "--" if "base" in label else "-"
        axes[0].plot(loss[:, 0], smooth, dash, color=color, lw=2, label=f"{label} ({run_id})")
        axes[1].plot(norm[:, 0], norm[:, 1], dash, color=color, lw=1.2, alpha=0.8)
        curve = per_epoch(rows[run_id])
        axes[2].plot(curve["epoch"], curve["val_f1"], dash, color=color, lw=2, marker="o", ms=4)
        axes[2].plot(curve["epoch"], curve["val_f1_kyiv"], ":", color=color, lw=1.5, marker="s", ms=3)
    style(axes[0], "Train loss (label smoothing 0.05: floor ≈ 0.18)", "cross-entropy")
    style(axes[1], "Gradient norm before clipping at 1.0", "‖g‖₂")
    axes[1].set_yscale("log")
    style(axes[2], "Val F1 per epoch (dotted: Kyiv channel posts)", "F1")
    axes[2].set_xticks([1, 2])
    for ax, xlabel in zip(axes, ("training step", "training step", "epoch")):
        ax.set_xlabel(xlabel)
    fig.legend(loc="lower center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIGURES / "transformer_curves.png", dpi=130)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, run_id in zip(axes, FLOW_RUNS):
        for (part, (layers, head)), color in zip(layer_flow(rows[run_id]).items(), COLORS):
            ax.plot(np.arange(1, len(layers) + 1), layers, color=color, lw=2, marker="o", ms=3, label=part)
            ax.axhline(head, color=color, lw=1, ls="--")
        ax.set_yscale("log")
        ax.set_xlabel("encoder layer (dashed: classifier head)")
        style(ax, f"{RUNS[run_id]} ({run_id})", "mean |gradient| × fp16 loss scale")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIGURES / "transformer_gradient_flow.png", dpi=130)

    print(pd.concat({f"{RUNS[r]} ({r})": per_epoch(rows[r]) for r in RUNS}).to_string())


if __name__ == "__main__":
    main()
