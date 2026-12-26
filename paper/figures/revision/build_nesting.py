"""Plot a post hoc overlap audit, keeping all unordered same-character pairs."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

from onestroke_model.revision.common import RESULTS, glyph
from onestroke_model.revision.protocol import digest, read_csv, save_json
from onestroke_model.revision.render_groups import group

HERE = Path(__file__).resolve().parent
INK = "#152d3b"
GRAY = "#718491"
TEAL = "#006e79"
RED = "#b64b22"
SOURCE = RESULTS / "within_character_screen.csv"


def example(row):
    a, b = [glyph(row[k]) < 240 for k in ("first", "second")]
    if int((a & b).sum()) != int(row["intersection"]):
        raise ValueError("Intersection mismatch")
    out = np.ones((*a.shape, 3))
    out[a ^ b] = to_rgb("#db9853")
    out[a & b] = to_rgb(INK)
    return out


def draw():
    rows = read_csv(SOURCE)
    if len(rows) != 7070:
        raise ValueError("Incomplete screen")
    a, b, i = [
        np.array([int(row[k]) for row in rows]) for k in ("n_first", "n_second", "intersection")
    ]
    x = 2 * i / (a + b)
    y = i / np.minimum(a, b)
    tag = np.array(
        [
            0 if r["same_group"] == "0" else (1 if group(r["first"]).endswith("/19-20") else 2)
            for r in rows
        ]
    )
    if np.bincount(tag).tolist() != [6972, 40, 58]:
        raise ValueError("Unexpected screen sizes")
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.55,
            "pdf.fonttype": 42,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    fig = plt.figure(figsize=(5.10, 2.67))
    fig.text(0.005, 0.943, "a   Within-character pairs", weight="bold", fontsize=8.5)
    fig.text(0.72, 0.943, "b   Unaligned ink", weight="bold", fontsize=8.5)
    ax = fig.add_axes([0.102, 0.24, 0.56, 0.632])
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.055)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel("Foreground Dice", labelpad=2)
    ax.set_ylabel("Fraction of smaller mask covered", labelpad=1.8)
    ax.set_axisbelow(True)
    ax.grid(True, alpha=0.42, lw=0.45)
    ax.tick_params(length=2, pad=2, width=0.4)
    for side, sp in ax.spines.items():
        if side in ("top", "right"):
            sp.set_visible(False)
        else:
            sp.set_color(GRAY)
            sp.set_linewidth(0.6)
    for j, (clr, shape) in enumerate([(GRAY, "."), (TEAL, "o"), (RED, "^")]):
        ax.scatter(
            x[tag == j],
            y[tag == j],
            s=2.5 if not j else 6.5,
            c=clr,
            alpha=0.40 if not j else 0.88,
            edgecolor="none",
            marker=shape,
            rasterized=not j,
        )
    for z, (clr, sh, text) in zip(
        [0.013, 0.263, 0.444],
        [(TEAL, "o", "19–20  (40)"), (RED, "^", "15–17  (58)"), (GRAY, ".", "Other  (6,972)")],
        strict=True,
    ):
        fig.add_artist(
            Line2D(
                [z],
                [0.04],
                marker=sh,
                markersize=4.1 if sh != "." else 6.5,
                linewidth=0,
                color=clr,
                transform=fig.transFigure,
            )
        )
        fig.text(z + 0.016, 0.04, text, va="center", fontsize=6.55)
    examples = []
    for j, (first, second) in enumerate((("0/19", "0/20"), ("35/15", "35/17"))):
        k = next(k for k, r in enumerate(rows) if (r["first"], r["second"]) == (first, second))
        row = rows[k]
        ay = 0.565 - 0.41 * j
        pic = fig.add_axes([0.743, ay, 0.173, 0.33])
        pic.imshow(example(row), interpolation="none")
        pic.set_axis_off()
        fig.text(
            0.83,
            ay - 0.022,
            f"{first} and {second}",
            ha="center",
            fontsize=6.9,
            color=TEAL if j == 0 else RED,
        )
        examples.append(
            {"first": first, "second": second, "dice": float(x[k]), "containment": float(y[k])}
        )
    fig.text(0.83, 0.03, "Shared / unshared", ha="center", fontsize=6.7)
    fig.savefig(HERE / "nesting.pdf", dpi=520, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    save_json(
        HERE / "nesting.json",
        {
            "source": digest(SOURCE),
            "examples": examples,
            "selection": "First test index pair and highest raw Dice pair. No alignment or normalization.",
        },
    )


if __name__ == "__main__":
    draw()
