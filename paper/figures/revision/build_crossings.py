"""Show fixed crossing examples selected by target count before comparing predictions."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
from scipy.ndimage import label

from onestroke_model.controlled_perturbations import PreparedReferenceScorer
from onestroke_model.direct_ink_asds import _ink_stack
from onestroke_model.revision import crossfit_eval as ce
from onestroke_model.revision import transfer as t
from onestroke_model.revision.common import RESULTS, SEEDS, glyph, labels
from onestroke_model.revision.protocol import read_csv, save_json
from onestroke_model.revision.removal import masks5
from onestroke_model.visible_residual import Warp

HERE = Path(__file__).resolve().parent
SEED = SEEDS[0]
INK, BLUE, RED = "#172f40", "#086875", "#b74323"
PALETTE = ["#cbd4d9", BLUE, RED, "#633f7c", "#e5ac3e"]
HEADS = ("overlap", ce.SINGLE, "exclusive")


def examples():
    records = read_csv(RESULTS / "heldout_allocations.csv")
    ranks = sorted(
        (int(r["crossings"]), r["candidate"], r["reference"])
        for r in records
        if r["variant"] == "overlap" and int(r["seed"]) == SEED
    )
    if len(ranks) != 120:
        raise ValueError("Expected all 120 eligible natural pairs")
    # Rank 60 of 120 is the lower median, with ID tie-breaking.
    return [ranks[59], ranks[-1]]


def panels(n, a, b):
    ids = [v.split("-", 1)[1].replace("-", "/") for v in (a, b)]
    u, r = [t.square(glyph(s)) < t.THRESHOLD for s in ids]
    target_u, target_r = [masks5(labels(s)[..., :5]) for s in ids]
    _, fit = PreparedReferenceScorer(_ink_stack(r)).align(_ink_stack(u))
    warp = Warp.from_search(fit)
    r = warp.apply(r)
    truth = np.where(u[..., None], target_u, warp.apply(target_r))
    cover = (u ^ r) & (truth.sum(-1) > 1)
    if cover.sum() != n:
        raise ValueError("Crossing counts disagree with the registration")
    lab, _ = label(cover, np.ones((3, 3), bool))
    active = lab == (1 + np.argmax(np.bincount(lab.ravel())[1:]))
    y, x = np.nonzero(active)
    cx, cy = [(int(v.max()) + int(v.min())) // 2 for v in (x, y)]
    radius = 22
    region = np.s_[cy - radius : cy + radius, cx - radius : cx + radius]
    families = np.flatnonzero(truth[active].any(0))
    if len(families) != 2 or active[region].sum() != len(y):
        raise ValueError("Expected the recorded two-family component")
    values = [truth]
    for head in HEADS:
        bank, _ = ce.panels(head)
        pu, pr = [masks5(ce.restored(bank[SEED][s])[..., :5]) for s in ids]
        values.append(np.where(u[..., None], pu, warp.apply(pr)))
    detail = {
        "candidate": a,
        "reference": b,
        "count": int(n),
        "component": len(y),
        "center": [cx, cy],
        "families": (families + 1).tolist(),
        "scores": {},
    }
    context = np.full((*u.shape, 3), 1.0)
    context[u & r] = to_rgb("#a8b7bf")
    context[u ^ r] = to_rgb(INK)
    zooms = []
    for key, value in zip(("truth", *HEADS), values, strict=True):
        indicator = value[..., families[0]].astype(int) + 2 * value[..., families[1]].astype(int)
        other = value.sum(-1) > value[..., families].sum(-1)
        indicator[other] = 4
        raster = np.full_like(context, 1)
        raster[u | r] = to_rgb("#e9edef")
        for i, color in enumerate(PALETTE):
            raster[active & (indicator == i)] = to_rgb(color)
        nlabels = value[active].sum(1, keepdims=True)
        shares = value[active] / np.maximum(nlabels, 1)
        score = np.minimum(shares, truth[active] * 0.5).sum(1).mean()
        detail["scores"][key] = float(score)
        zooms.append(raster[region])
    return context, (cx - radius, cy - radius, 2 * radius), zooms, detail


def draw():
    mpl.rcParams.update(
        {"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 8, "text.color": INK}
    )
    fig = plt.figure(figsize=(6.44, 3.72))
    rows = []
    width = 0.143
    height = width * 6.44 / 3.72
    names = ("Aligned ink", "Target", "Overlapping", "One label", "Exclusive")
    left = np.linspace(0.144, 0.847, 5)
    for lx, name in zip(left, names, strict=True):
        fig.text(lx + width / 2, 0.961, name, weight="bold", ha="center", va="center")
    for i, case in enumerate(examples()):
        context, (x, y, length), images, info = panels(*case)
        rows.append(info)
        base = 0.661 - i * 0.408
        fig.text(0.004, base + 0.165, ["(a) Median", "(b) Largest"][i], weight="bold")
        fig.text(0.004, base + 0.106, f"{info['count']:,} pixels", fontsize=7.25)
        fig.text(0.004, base + 0.048, f"Zoom {info['component']}", fontsize=7.25)
        for j, image in enumerate([context, *images]):
            ax = fig.add_axes((left[j], base, width, height))
            ax.imshow(image, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set(color="#acbdc5", linewidth=0.45)
            if j == 0:
                ax.add_patch(Rectangle((x, y), length, length, ec=RED, fill=False, lw=1.4))
            if j >= 2:
                score = info["scores"][HEADS[j - 2]]
                fig.text(
                    left[j] + width / 2, base - 0.047, f"{score:.3f}", ha="center", weight="bold"
                )
        a, b = info["families"]
        for lx, color, name in zip(
            (0.016, 0.207, 0.404, 0.55, 0.776),
            (BLUE, RED, PALETTE[3], PALETTE[4], PALETTE[0]),
            (f"Family {a}", f"Family {b}", "Both", "Other family", "Unassigned"),
            strict=True,
        ):
            yy = base - 0.101
            fig.add_artist(Rectangle((lx, yy), 0.015, 0.026, fc=color, ec="none"))
            fig.text(lx + 0.021, yy + 0.012, name, va="center", fontsize=7.3)
    fig.text(
        0.006,
        0.046,
        "Values give mean target mass recovered per pixel in the highlighted component.",
        fontsize=7.75,
    )
    save_json(HERE / "crossing_examples.json", {"seed": SEED, "examples": rows})
    fig.savefig(HERE / "crossing_examples.pdf", dpi=450, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    draw()
