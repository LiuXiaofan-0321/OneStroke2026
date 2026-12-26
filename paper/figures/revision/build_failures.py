"""Recompute three diagnostic cases with distinct types of disagreement.

The examples illustrate known disagreements. They are selected deliberately,
not used for quantitative estimation or parameter selection.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, Rectangle

from onestroke_model.controlled_perturbations import PreparedReferenceScorer
from onestroke_model.direct_ink_asds import _ink_stack
from onestroke_model.revision import stress, transfer
from onestroke_model.revision.common import DATA, RESULTS
from onestroke_model.revision.protocol import digest, read_csv, save_json
from onestroke_model.style_scoring import _iou
from onestroke_model.visible_residual import (
    Warp,
    attributed_mass,
    cell_mass,
    cover,
    dominant_family,
    refine_translation,
    region_scores,
)

HERE = Path(__file__).resolve().parent
INK = "#152d3b"
GOOD = "#006b72"
EXTRA = "#bd572a"
MISSED = "#5e49a1"
GRAY = "#e2e7e9"


def cases():
    primary = read_csv(RESULTS / "removal_project.csv")
    mixed = read_csv(RESULTS / "stress.csv")
    wrong = [r for r in primary if not int(r["extra_attributed"])]
    if len(wrong) != 1:
        raise ValueError("Unexpected family error count")
    miss = next(r for r in mixed if int(r["extra_top_cell"]) == 0)
    repeat = next(r for r in mixed if r["sample_id"] == "project-33-18")
    return (
        (wrong[0], False, "Only wrong family under translation"),
        (miss, True, "First off-grid peak miss in the original case order"),
        (repeat, True, "Same sample as Figure 1 under the off-grid transform"),
    )


def calculate(case, row, mixed, model, th):
    if mixed:
        src, control, user, truth, scale, angle, info = stress.stress_pair(case)
    else:
        user, truth, info = transfer.removal(case)
        src = transfer.square(case.gray)
        control = np.roll(src, (info["dy"], info["dx"]), (0, 1))
        scale, angle = 1.0, 0.0
    u, r = user < 240, src < 240
    pr, pu = [transfer.predict(model, th, x)[..., :5] for x in (src, user)]
    _, t = PreparedReferenceScorer(_ink_stack(r)).align(_ink_stack(u))
    warp = refine_translation(u, r, Warp.from_search(t))
    aligned = warp.apply(r)
    residual = aligned ^ u
    shares = attributed_mass(u, aligned, pu, warp.apply(pr))
    pred = dominant_family(shares)
    cells = cover(cell_mass(residual))
    peak = int(cell_mass(residual).argmax())
    goal = set(map(int, np.flatnonzero(cell_mass(truth))))
    metrics = region_scores(cells, goal)
    pix = _iou(truth, residual)
    if int(row["family"]) != info["family"] or int(row["extra_predicted_label"]) != pred:
        raise ValueError("Attribution differs from primary study")
    np.testing.assert_allclose(
        [pix, metrics["iou"], float(peak in goal)],
        [float(row["extra_" + k]) for k in ("pixel_iou", "grid_iou", "top_cell")],
        rtol=0,
        atol=1e-12,
    )
    truth_panel = np.ones((*u.shape, 3))
    truth_panel[(control < 240)] = to_rgb(GRAY)
    truth_panel[truth] = to_rgb(INK)
    overlay = np.ones((*u.shape, 3))
    overlay[residual & truth] = to_rgb(GOOD)
    overlay[residual & ~truth] = to_rgb(EXTRA)
    overlay[truth & ~residual] = to_rgb(MISSED)
    return [src, user, truth_panel, overlay], {
        "image": case.uid,
        "edit": info,
        "scale": scale,
        "rotation_degrees": angle,
        "selected_fit": vars(warp),
        "predicted": pred,
        "pixel_iou": pix,
        "grid_iou": metrics["iou"],
        "true_cells": sorted(goal),
        "predicted_cells": sorted(cells),
        "peak": peak,
    }


def grid(ax, d):
    ax.set_xlim(0, 3)
    ax.set_ylim(3, 0)
    for k in range(9):
        x, y = k % 3, k // 3
        fill = "#9acdd0" if k in d["predicted_cells"] else "#f2f4f4"
        ax.add_patch(Rectangle((x + 0.03, y + 0.03), 0.94, 0.94, ec="#b7c1c4", fc=fill, lw=0.4))
        if k in d["true_cells"]:
            ax.add_patch(Rectangle((x + 0.09, y + 0.09), 0.82, 0.82, ec=INK, fc="none", lw=1.15))
        if d["peak"] == k:
            ax.add_patch(Circle((x + 0.5, y + 0.5), 0.15, color=INK))
    ax.set_axis_off()


def draw(mapping, checkpoint):
    from torch import set_num_threads

    set_num_threads(1)
    selected = cases()
    images = {r["sample_id"] for r, _, _ in selected}
    source = {c.uid: c for c in transfer.legacy_cases(mapping) if c.uid in images}
    model, th = transfer.load_b2(checkpoint)
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.3,
            "pdf.fonttype": 42,
            "text.color": INK,
            "image.interpolation": "none",
        }
    )
    w, h = 6.30, 3.86
    fig = plt.figure(figsize=(w, h))

    def text(x, y, label, **kw):
        fig.text(x / w, y / h, label, **kw)

    columns = (0.02, 1.075, 2.13, 3.185, 4.24, 5.31)
    for x, s in zip(
        columns,
        ("Reference", "Candidate", "True change", "Residual", "Cells", "Outcome"),
        strict=True,
    ):
        text(x, 3.69, s, weight="bold", fontsize=7.6)
    records = []
    for i, (row, mixed, reason) in enumerate(selected):
        case = source[row["sample_id"]]
        panels, d = calculate(case, row, mixed, model, th)
        sid = case.uid.removeprefix("project-").replace("-", "/")
        d["reason"] = reason
        d["source_sha256"] = digest(DATA / sid / "0.jpg")
        records.append(d)
        bottom = 2.61 - i * 1.05
        for j in range(5):
            ax = fig.add_axes((columns[j] / w, bottom / h, 0.973 / w, 0.973 / h))
            if j < 4:
                ax.imshow(panels[j], cmap="gray", vmin=0, vmax=255)
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set(linewidth=0.45, color="#c1ccce")
            else:
                grid(ax, d)
        text(columns[-1], bottom + 0.83, f"{'abc'[i]}   {sid}", weight="bold")
        text(columns[-1], bottom + 0.65, "Mixed" if mixed else "Shift only", fontsize=7.0)
        text(columns[-1], bottom + 0.43, f"Pixel   {d['pixel_iou']:.3f}", fontsize=7.0)
        text(columns[-1], bottom + 0.26, f"Cell     {d['grid_iou']:.3f}", fontsize=7.0)
        text(
            columns[-1],
            bottom + 0.05,
            f"F{d['edit']['family']}  →  F{d['predicted']}",
            weight="bold",
        )
    fig.add_artist(
        plt.Line2D(
            [0.003, 0.997], [0.111, 0.111], lw=0.45, color="#bdc8cc", transform=fig.transFigure
        )
    )
    for x, title, color in (
        (0.02, "True positive", GOOD),
        (1.55, "False positive", EXTRA),
        (3.15, "False negative", MISSED),
    ):
        fig.add_artist(
            Rectangle(
                (x / w, 0.22 / h), 0.095 / w, 0.095 / h, color=color, transform=fig.transFigure
            )
        )
        text(x + 0.16, 0.27, title, va="center", fontsize=7.1)
    text(4.83, 0.27, "True → predicted", va="center", fontsize=7.1)
    text(
        0.02,
        0.036,
        "Cells      Outline = truth       Shading = 90% proposal       Dot = peak cell",
        fontsize=7.1,
    )
    fig.savefig(HERE / "failure_modes.pdf", metadata={"CreationDate": None, "ModDate": None})
    save_json(
        HERE / "failure_modes.json",
        {"checkpoint": transfer.SHA_B2, "cells": "zero-based row-major", "rows": records},
    )
    plt.close(fig)


if __name__ == "__main__":
    args = transfer.cli().parse_args()
    draw(args.mapping, args.checkpoint)
