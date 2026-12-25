"""Separate clipping during an intervention from clipping by a fitted warp.

The historical screen applies to the intervention. Here we replay the selected
reference warp for every policy and compare them on their common retained rows.
"""

from __future__ import annotations

from collections import defaultdict
from functools import cache

from onestroke_model.controlled_perturbations import apply_perturbation
from onestroke_model.perturbation_benchmark import load_reference_cache
from onestroke_model.revision.common import RESULTS
from onestroke_model.revision.extent import key
from onestroke_model.revision.protocol import PAPER, read_csv, save_json
from onestroke_model.revision.registration import (
    INDEX,
    best_extensions,
    loss,
    raster_clipping,
)
from onestroke_model.revision.statistics import paired_means
from onestroke_model.style_scoring import _centroid, _ink
from onestroke_model.visible_residual import Warp, strongest_translation

POLICIES = ("none", "translation", "constrained", "wide_coarse", "wide_fine", "extra")


def warp(record):
    return Warp(
        float(record["selected_scale"]),
        float(record["selected_rotation_degrees"]),
        int(float(record["selected_translation_x"])),
        int(float(record["selected_translation_y"])),
    )


def replay(reference, rows, original):
    source = reference["masks"].astype(bool)
    fg = source.any(-1)
    ri = _ink(source)
    ax, ay = _centroid(ri)

    @cache
    def clips(w):
        return int(raster_clipping(fg, w.scale, w.degrees, dx=w.dx, dy=w.dy))

    changed = []
    for row in rows:
        rid, edit, level = row["ref"], row["edit"], float(row["level"])
        if rid != reference["reference_id"]:
            raise ValueError("Reference mismatch")
        r = original[rid, edit, level]
        constrained = warp(r["current_constrained"])
        observed = apply_perturbation(source, rid, edit, level)
        if not observed.valid:
            raise ValueError("Expected a valid observation")
        u = _ink(observed.masks)
        x, y = _centroid(u)
        trans = Warp(1.0, 0.0, round(x - ax), round(y - ay))
        extra = strongest_translation(u, ri) if int(row["refined_warp_changed"]) else constrained
        if row["family"] == "structural" and extra != Warp(1.0, 0.0, 0, 0):
            raise ValueError("Refined structural fit is not identity")
        fits = {
            "translation": trans,
            "constrained": constrained,
            "wide_coarse": warp(r["wide_similarity"]),
            "wide_fine": constrained,
            "extra": extra,
        }
        for name, t in fits.items():
            row[name + "_crop"] = clips(t)
        if int(row["new_winner"]):
            changed.append(
                (row, u, observed.masks, (float(r["current_constrained"]["ink_iou"]), constrained))
            )
    if changed:
        best = best_extensions(source, [r[1] for r in changed], [r[3] for r in changed])
        for (row, _, masks, _), (_, fit) in zip(changed, best, strict=True):
            if abs(loss(masks, fit.apply(source)) - float(row["wide_fine"])) > 1e-9:
                raise ValueError("Changed fine-grid solution")
            row["wide_fine_crop"] = clips(fit)


def summary(rows):
    result = {}
    for name in ("nuisance", "structural"):
        sub = [r for r in rows if int(r["eligible"]) and r["family"] == name]
        retained = [r for r in sub if all(not int(r[k + "_crop"]) for k in POLICIES[1:])]
        result[name] = {
            "eligible": len(sub),
            "complete": len(retained),
            "complete_references": len({r["ref"] for r in retained}),
            "cropped": {k: sum(int(r[k + "_crop"]) for r in sub) for k in POLICIES[1:]},
            "statistics": paired_means(
                {k: [float(r[k]) for r in retained] for k in POLICIES},
                [r["ref"] for r in retained],
                [("constrained", k) for k in ("none", "wide_coarse", "wide_fine", "extra")],
            ),
        }
    return result


def augment(rows):
    _, refs = load_reference_cache(INDEX)
    groups = defaultdict(list)
    by_key = defaultdict(dict)
    for r in rows:
        if int(r["eligible"]):
            groups[r["ref"]].append(r)
        else:
            # Some screened transforms stop before translation is specified.
            r["raster_loss"] = ""
    for old in read_csv(PAPER / "alignment_ablation/alignment_ablation_results.csv"):
        if old["valid"] == "True":
            by_key[key(old)][old["alignment_variant"]] = old
    for i, ref in enumerate(refs, 1):
        replay(ref, groups[ref["reference_id"]], by_key)
        if i % 20 == 0:
            print("Fitted warp audit", i, flush=True)
    result = summary(rows)
    save_json(RESULTS / "postfit.json", result)
    print({k: (d["cropped"], d["complete"]) for k, d in result.items()})
