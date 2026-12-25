"""Plot the direct-silhouette controls and paired ASDS contrasts from the audit."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[2] / "artifacts/paper_ijdar/revision/development.json"
INK = "#162c3d"
BLUE = "#146778"
RED = "#b44324"
MUTED = "#465d6a"
GRID = "#d4dcdf"


def draw():
    data = json.loads(SOURCE.read_text())["spearman"]
    data["aligned_patch"] = json.loads(SOURCE.with_name("visual_features.json").read_text())[
        "spearman"
    ]["aligned_patch"]
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.3,
            "pdf.fonttype": 42,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": INK,
        }
    )
    fig = plt.figure(figsize=(6.30, 2.90))
    fig.text(0.006, 0.93, "a   Direct ink and human ratings", weight="bold", size=8.4)
    fig.text(0.523, 0.93, "b   Paired change in association", weight="bold", size=8.4)
    fig.text(0.006, 0.852, "Same images and registration, unless noted", size=6.6, color=MUTED)
    fig.text(0.523, 0.852, "Recorded-union ASDS minus each control", size=6.6, color=MUTED)
    sides = [
        (
            (0.16, 0.216, 0.267, 0.584),
            [
                ("SSIM", "ssim"),
                ("Ink IoU", "direct_iou"),
                ("DINO patch", "aligned_patch"),
                ("HOG cosine", "hog"),
                ("−Chamfer", "chamfer"),
                ("−HD95", "hausdorff95"),
                ("ASDS", "direct"),
                ("Unaligned¹", "direct_unaligned"),
            ],
            (-0.12, 0.72),
            [0, 0.2, 0.4, 0.6],
            "Spearman ρ",
            0.493,
        ),
        (
            (0.726, 0.216, 0.190, 0.584),
            [
                ("Equal weights", "equal"),
                ("No polar", "omit_polar"),
                ("No grid", "omit_grid"),
                ("No projections", "omit_projection"),
                ("Polar alone", "polar"),
                ("Only translation", "centroid"),
                ("No alignment", "no_registration"),
                ("Direct ink", "direct"),
            ],
            (-0.10, 0.15),
            [-0.1, 0, 0.1],
            "Difference in ρ",
            0.992,
        ),
    ]
    for side, (bbox, items, lim, ticks, axis, tx) in enumerate(sides):
        ax = fig.add_axes(bbox)
        ax.set_xlim(lim)
        ax.set_ylim(-0.55, len(items) - 0.45)
        ax.set_yticks(np.arange(len(items))[::-1], labels=[s for s, _ in items])
        ax.tick_params(length=0, pad=3, labelsize=6.8)
        ax.set_xticks(ticks)
        ax.set_xlabel(axis, labelpad=3, fontsize=7.2)
        for tick in ticks:
            ax.axvline(
                tick,
                color=MUTED if tick == 0 else GRID,
                linewidth=0.8 if tick == 0 else 0.5,
                linestyle="--" if tick == 0 else "-",
                zorder=1,
            )
        for idx, (_, key) in enumerate(items):
            values = data[("asds - " if side else "") + key]
            x = values["estimate"]
            lo, hi = values["ci95"]
            y = len(items) - 1 - idx
            color = RED if key == "direct" else BLUE
            ax.plot([lo, hi], [y, y], lw=1.1, color=color, zorder=2)
            ax.plot([lo, hi], [y, y], lw=0, marker="|", ms=4, mew=0.9, color=color, zorder=3)
            ax.scatter([x], [y], s=14, color=color, edgecolor="white", linewidth=0.4, zorder=4)
            label = (f"{x:.4f}" if side and key == "direct" else f"{x:.3f}").replace("-", "−")
            fig.text(
                tx,
                bbox[1] + bbox[3] * (y + 0.55) / (len(items) + 0.10),
                label,
                fontsize=6.7,
                ha="right",
                va="center",
                color=color,
                weight="bold" if key == "direct" else "normal",
            )
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.text(
        0.006,
        0.012,
        "¹ ASDS without registration. Bars show 95% character-cluster bootstrap intervals.",
        size=6.6,
        color=MUTED,
    )
    fig.savefig(HERE / "scalar_effects.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    draw()
