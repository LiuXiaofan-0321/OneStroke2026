"""Replot the archived sample directly from its recovered arrays.

Preserve the same character, first exported stroke and family colours as the
September source. Document the two detected markers and report a
verified pixel assignment at a crossing.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, ConnectionPatch, Rectangle
from PIL import Image
from scipy.ndimage import binary_dilation, center_of_mass, label

from onestroke_model.revision.common import DATA, labels
from onestroke_model.revision.protocol import digest, save_json

HERE = Path(__file__).resolve().parent
SID = "33/18"
COLORS = ["#D62728", "#009E73", "#0072B2", "#E69F00", "#7B4AB5", "#00A6D6"]
INK, MUTED, RULE = "#152d3b", "#465e6a", "#acbcc2"


def colored(active, colors):
    weights = active.sum(-1)
    out = np.ones((*weights.shape, 3), float)
    for j, col in enumerate(colors):
        out[active[..., j]] = to_rgb(col)
    out[weights > 1] = 0
    return out


def prepare():
    path = DATA / SID
    full = np.asarray(Image.open(path / "0.jpg").convert("RGB"))
    single = np.asarray(Image.open(path / "1.jpg").convert("RGB"))
    y = labels(SID)
    if not np.array_equal(
        y,
        np.stack(
            [np.load(path / ("mask_" + str(i) + ".npy")) for i in (1, 2, 3, 4, 5, "key_point")],
            axis=-1,
        ),
    ):
        raise ValueError("Channel mismatch")
    count = y[:, :, :5].sum(-1)
    # The rightmost substantial vertical / horizontal crossing is visually isolated.
    cross, n = label(y[..., 0] & y[..., 2])
    centres = [center_of_mass(cross == j) for j in range(1, n + 1) if (cross == j).sum() > 15]
    cy, cx = map(round, max(centres, key=lambda p: p[1]))
    if y[cy, cx, :5].tolist() != [1, 0, 1, 0, 0]:
        raise ValueError("Missing labelled crossing")
    rgb = single.astype(int)
    green = (rgb[:, :, 1] - np.maximum(rgb[:, :, 0], rgb[:, :, 2])) > 40
    comps, n = label(green)
    points = [center_of_mass(comps == j) for j in range(1, n + 1) if (comps == j).sum() > 3]
    if len(points) != 2 or not all(y[round(b), round(a), 5] for b, a in points):
        raise ValueError("The two original green markers must be in the endpoint proxy")
    return full, single, y, points, (cy, cx), count


def draw():
    full, isolated, y, points, (cy, cx), count = prepare()
    w, h = 6.30, 3.01
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.35,
            "pdf.fonttype": 42,
            "text.color": INK,
            "image.interpolation": "none",
        }
    )
    fig = plt.figure(figsize=(w, h))

    def text(x, y, s, **kw):
        return fig.text(x / w, y / h, s, **kw)

    def panel(x, y, size, arr, frame=False):
        ax = fig.add_axes((x / w, y / h, size / w, size / h))
        ax.imshow(arr, interpolation="none")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(frame)
            spine.set_color(RULE)
            spine.set_linewidth(0.45)
        return ax

    text(0.02, 2.87, "a   Recorded rasters", weight="bold", fontsize=7.65)
    text(2.38, 2.87, "b   Labels at a crossing", weight="bold", fontsize=7.65)
    text(0.02, 2.66, "Complete glyph", fontsize=7.0)
    text(1.18, 2.66, "Stroke export", fontsize=7.0)
    text(2.38, 2.66, "Family masks", fontsize=7.0)
    text(3.87, 2.66, "Enlarged region", fontsize=7.0)
    region = np.s_[62:424, 78:440]
    panel(0.01, 1.46, 1.13, full[region])
    ax = panel(1.11, 1.46, 1.13, isolated[78:216, 88:226])
    for y0, x0 in points:
        ax.add_patch(Circle((x0 - 88, y0 - 78), 6, edgecolor=COLORS[5], lw=0.85, fill=False))
    image = colored(y[:, :, :5], COLORS[:5])
    ax = panel(2.34, 1.46, 1.13, image[region])
    radius = 23
    y1, x1 = cy - radius, cx - radius
    size = 2 * radius + 1
    ax.add_patch(
        Rectangle((x1 - 78 - 0.5, y1 - 62 - 0.5), size, size, edgecolor=INK, lw=0.65, fill=False)
    )
    zoom = panel(3.86, 1.52, 1.03, image[y1 : y1 + size, x1 : x1 + size], True)
    for d in (0, size):
        fig.add_artist(
            ConnectionPatch(
                xyA=(x1 + size - 78 - 0.5, y1 - 62 - 0.5 + d),
                coordsA=ax.transData,
                xyB=(-0.5, d - 0.5),
                coordsB=zoom.transData,
                lw=0.45,
                color=RULE,
            )
        )
    zoom.add_patch(
        Rectangle((radius - 0.5, radius - 0.5), 1, 1, edgecolor="white", lw=0.5, fill=False)
    )
    for j, s in enumerate(["F1   Vertical", "F3   Horizontal", "Both families"]):
        color = [COLORS[0], COLORS[2], "black"][j]
        ypos = 2.38 - 0.21 * j
        fig.add_artist(
            Rectangle(
                (5.01 / w, (ypos - 0.04) / h),
                0.081 / w,
                0.081 / h,
                color=color,
                transform=fig.transFigure,
            )
        )
        text(5.16, ypos, s, va="center", fontsize=6.75)
    text(5.01, 1.69, "Centre pixel", fontsize=6.9)
    text(5.01, 1.51, "[1, 0, 1, 0, 0]", fontsize=7.35, weight="bold")
    text(0.02, 1.28, "Sample 33/18", fontsize=6.8, color=MUTED)
    text(1.12, 1.28, "Two proxy markers", fontsize=6.55, color=MUTED)
    text(
        2.38,
        1.28,
        f"{(count > 1).sum():,} of {(count > 0).sum():,} ink pixels carry more than one family.",
        color=MUTED,
        fontsize=6.75,
    )
    fig.add_artist(
        plt.Line2D([0.003, 0.997], [0.395, 0.395], color=RULE, lw=0.5, transform=fig.transFigure)
    )
    text(0.02, 1.00, "c   Six stored targets", weight="bold", fontsize=7.65)
    text(6.27, 1.00, "Markers enlarged for display", ha="right", fontsize=6.8, color=MUTED)
    for j, title in enumerate(
        [
            "F1  Vertical",
            "F2  Left / rising",
            "F3  Horizontal",
            "F4  Right / dot",
            "F5  Compound",
            "Endpoint proxy",
        ]
    ):
        x = 0.026 + j * 1.052
        text(x, 0.806, title, fontsize=6.55)
        layer = y[..., j]
        if j == 5:
            layer = binary_dilation(layer, iterations=2)
        panel(x + 0.078, 0.0, 0.766, colored(layer[..., None], [COLORS[j]])[region])
    fig.savefig(HERE / "acquisition.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    save_json(
        HERE / "acquisition.json",
        {
            "sample": SID,
            "sha256": {f: digest(DATA / SID / f) for f in ["0.jpg", "1.jpg", "0.npy"]},
            "marker_centres_yx": points,
            "foreground": int((count > 0).sum()),
            "multiple": int((count > 1).sum()),
            "crossing_xy": [cx, cy],
            "labels": y[cy, cx, :5].astype(int).tolist(),
            "display": "Native full and isolated RGB windows. Binary channel renderings. Only the sixth mask is dilated twice for display.",
        },
    )


if __name__ == "__main__":
    draw()
