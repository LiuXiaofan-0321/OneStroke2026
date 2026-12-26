"""Compare scalar controls and the effect of using genuinely held-out predictions."""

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

    def load(name):
        return json.loads(SOURCE.with_name(name + ".json").read_text())

    fitted = load("crossfit_scores")
    groups = load("group_sensitivity_predicted")
    panel = load("original_panel")
    data["xfit"] = fitted["spearman"]["xfit"]
    by_reader = {role: items["xfit - direct"] for role, items in panel["association"].items()}
    by_reader["no_reuse"] = fitted["disjoint_spearman"]["xfit - direct"]
    by_reader["groups"] = groups["no_group_reuse"]["spearman"]["xfit - direct"]
    by_reader["resized"] = fitted["spearman"]["xfit - direct_160"]
    for k in ("direct", "asds", "xfit"):
        assert abs(data[k]["estimate"] - panel["association"]["panel"][k]["estimate"]) < 1e-12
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
    fig = plt.figure(figsize=(6.30, 3.0))
    fig.text(0.006, 0.93, "a   Association with panel mean", weight="bold", size=8.4)
    fig.text(0.523, 0.93, "b   Effect of changing the silhouette", weight="bold", size=8.4)
    fig.text(0.006, 0.852, "Last three rows use the same ASDS formula", size=6.6, color=MUTED)
    fig.text(0.523, 0.852, "Predicted union minus direct ink", size=6.6, color=MUTED)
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
                ("Recorded", "asds"),
                ("Direct ink", "direct"),
                ("Predicted", "xfit"),
            ],
            (-0.12, 0.72),
            [0, 0.2, 0.4, 0.6],
            "Spearman ρ",
            0.493,
        ),
        (
            (0.726, 0.216, 0.190, 0.584),
            [
                ("Author A", "author_1"),
                ("Author B", "author_2"),
                ("Collaborator", "collaborator"),
                ("Author mean", "authors"),
                ("Panel median", "median"),
                ("No image reuse", "no_reuse"),
                ("No group reuse", "groups"),
                ("160 px control", "resized"),
                ("Panel mean", "panel"),
            ],
            (-0.086, 0.056),
            [-0.08, -0.04, 0, 0.04],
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
        ax.axhline(3.5 if side else 2.5, color=GRID, linewidth=0.7, zorder=1)
        for tick in ticks:
            ax.axvline(
                tick,
                color=MUTED if tick == 0 else GRID,
                linewidth=0.8 if tick == 0 else 0.5,
                linestyle="--" if tick == 0 else "-",
                zorder=1,
            )
        for idx, (_, key) in enumerate(items):
            values = (by_reader if side else data)[key]
            x = values["estimate"]
            lo, hi = values["ci95"]
            y = len(items) - 1 - idx
            highlight = key in ("xfit", "panel")
            color = RED if highlight else BLUE
            ax.plot([lo, hi], [y, y], lw=1.1, color=color, zorder=2)
            ax.plot([lo, hi], [y, y], lw=0, marker="|", ms=4, mew=0.9, color=color, zorder=3)
            ax.scatter(
                [x],
                [y],
                s=22 if highlight else 14,
                marker="D" if highlight else "o",
                color=color,
                edgecolor="white",
                linewidth=0.4,
                zorder=4,
            )
            label = f"{x:.3f}".replace("-", "−")
            fig.text(
                tx,
                bbox[1] + bbox[3] * (y + 0.55) / (len(items) + 0.10),
                label,
                fontsize=6.7,
                ha="right",
                va="center",
                color=color,
                weight="bold" if highlight else "normal",
            )
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.text(
        0.006,
        0.012,
        "Diamonds mark the predicted union and its paired contrast on all 150 pairs. Bars show 95% intervals.",
        size=6.6,
        color=MUTED,
    )
    fig.savefig(HERE / "scalar_effects.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    draw()
