"""An actual raster intervention on the previously illustrated crossing case.

The case is fixed to the first archival qualitative example, without selection
based on correctness. Rebuild after running revision.transfer on project images.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

from onestroke_model.controlled_perturbations import PreparedReferenceScorer
from onestroke_model.direct_ink_asds import _ink_stack
from onestroke_model.revision import transfer
from onestroke_model.revision.common import DATA
from onestroke_model.revision.protocol import digest, save_json
from onestroke_model.style_scoring import _iou
from onestroke_model.visible_residual import (
    Warp,
    attributed_mass,
    dominant_family,
    refine_translation,
)

HERE = Path(__file__).resolve().parent
BLUE = "#086875"
RED = "#b74323"
INK = "#152d3b"
GRAY = "#b8bec4"
RULE = "#96a6ab"


def overlay(candidate, registered):
    image = np.ones((*candidate.shape, 3), np.float32)
    image[candidate & registered] = to_rgb(GRAY)
    image[registered & ~candidate] = to_rgb(BLUE)
    image[candidate & ~registered] = to_rgb(RED)
    return image


def draw(mapping):
    found = next(case for case in transfer.legacy_cases(mapping) if case.uid == "project-33-18")
    edit = transfer.removal(found)
    images = transfer.canvases(found, edit)
    pred = transfer.read_predictions(found, images)
    _, truth, info = edit
    r, u = [x < transfer.THRESHOLD for x in images]
    _, t = PreparedReferenceScorer(_ink_stack(r)).align(_ink_stack(u))
    old = Warp.from_search(t)
    new = refine_translation(u, r, old)
    cur, alt = old.apply(r), new.apply(r)
    tensor = attributed_mass(u, alt, pred[1, ..., :5], new.apply(pred[0, ..., :5]))
    share = tensor.sum((0, 1)) / tensor.sum()
    decision = dominant_family(tensor)
    ious = [_iou(u ^ a, truth) for a in (cur, alt)]
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.3,
            "pdf.fonttype": 42,
            "text.color": INK,
            "image.interpolation": "none",
        }
    )
    fig = plt.figure(figsize=(6.30, 2.09))

    def text(x, y, label, **kw):
        fig.text(x / 6.30, y / 2.09, label, **kw)

    for i, (name, tile, note) in enumerate(
        zip(
            ["a   Reference", "b   Candidate", "c   Centroid fit", "d   Refined fit"],
            [images[0], images[1], overlay(u, cur), overlay(u, alt)],
            [
                "Test glyph 33/18",
                "Deletion + shift",
                f"Pixel IoU  {ious[0]:.3f}",
                f"Pixel IoU  {ious[1]:.3f}",
            ],
            strict=True,
        )
    ):
        x = 0.02 + 1.22 * i
        text(x, 1.91, name, weight="bold", fontsize=7.55)
        ax = fig.add_axes((x / 6.30, 0.655 / 2.09, 1.145 / 6.30, 1.145 / 2.09))
        ax.imshow(tile, cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set(linewidth=0.5, color="#c1ccce")
        if i >= 2:
            for k in (170, 341):
                ax.axvline(k - 0.5, lw=0.4, color=RULE, linestyle="--")
                ax.axhline(k - 0.5, lw=0.4, color=RULE, linestyle="--")
        text(x + 0.57, 0.47, note, ha="center", fontsize=7.0)
    text(4.94, 1.91, "e   Residual shares", fontsize=7.55, weight="bold")
    for i, (amount, name) in enumerate(
        zip(share, ["F1", "F2", "F3", "F4", "F5", "N/A"], strict=True)
    ):
        y = 1.69 - i * 0.182
        color = BLUE if i + 1 == decision else ("#8497a0" if i < 5 else "#66706e")
        text(4.945, y, name, va="center", fontsize=6.65)
        for v, c in ((1, "#e8eeef"), (amount, color)):
            if v > 0:
                fig.add_artist(
                    Rectangle(
                        (5.19 / 6.30, (y - 0.039) / 2.09),
                        0.66 * v / 6.30,
                        0.078 / 2.09,
                        facecolor=c,
                        edgecolor="none",
                        transform=fig.transFigure,
                    )
                )
        text(6.265, y, f"{100 * amount:.0f}%", ha="right", va="center", fontsize=6.75)
    text(5.595, 0.47, f"Label F{info['family']}   Vote F{decision}", ha="center", fontsize=7.0)
    fig.add_artist(
        plt.Line2D(
            [0.003, 0.995], [0.175, 0.175], lw=0.5, color="#c1ccce", transform=fig.transFigure
        )
    )
    for x, name, color in (
        (0.04, "Shared ink", GRAY),
        (1.22, "Missing ink", BLUE),
        (2.52, "Extra ink", RED),
    ):
        fig.add_artist(
            Rectangle(
                (x / 6.30, 0.105 / 2.09),
                0.095 / 6.30,
                0.095 / 2.09,
                color=color,
                transform=fig.transFigure,
            )
        )
        text(x + 0.165, 0.153, name, va="center", fontsize=7.0)
    text(3.75, 0.153, "F1–F5  families      N/A  unassigned ink", va="center", fontsize=6.9)
    fig.savefig(HERE / "visible_attribution.pdf", metadata={"CreationDate": None, "ModDate": None})
    save_json(
        HERE / "visible_attribution.json",
        {
            "sample": "33/18",
            "reason": "same first crossing case as archived qualitative panel",
            "source_sha256": digest(DATA / "33/18/0.jpg"),
            "checkpoint": transfer.SHA_B2,
            "edit": info,
            "old": vars(old),
            "refined": vars(new),
            "pixel_iou": ious,
            "share_including_unassigned": share.tolist(),
            "winner": decision,
            "rendering": "Native test canvases and categorical overlap overlays. Bars display unrounded mass. Labels round percentages independently.",
        },
    )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", required=True, type=Path)
    draw(parser.parse_args().mapping)
