"""Measure residual extent and family attribution on the frozen diagnostic suite.

No changes to the old trigger, score formula or historical figures. Explicitly
separate forced proposals (the intervention exists) from gated localization.
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from onestroke_model.alignment_ablation import _score_pre_aligned
from onestroke_model.controlled_perturbations import apply_perturbation
from onestroke_model.perturbation_benchmark import load_reference_cache
from onestroke_model.revision.common import CHANNELS, RESULTS
from onestroke_model.revision.protocol import CACHE, PAPER, read_csv, save_csv, save_json
from onestroke_model.revision.statistics import paired_means
from onestroke_model.style_scoring import _ink, _iou
from onestroke_model.visible_residual import (
    Warp,
    attributed_mass,
    cell_mass,
    cover,
    dominant_family,
    refine_translation,
    region_scores,
)

INDEX = "references/cache/segformer_b2_v1/index.json"
RAW = CACHE / "extent.csv"


def key(r):
    return r["reference_id"], r["perturbation"], float(r["severity"])


def proposal(u, r, ui, ri, truth):
    """Report both visible ink and channel-only evidence, with identical warps."""
    cells = frozenset(np.flatnonzero(cell_mass(truth)))
    if not cells:
        raise ValueError("Empty edit")
    residual = ui ^ ri
    mass = attributed_mass(ui, ri, u[..., :5], r[..., :5])
    area = cell_mass(residual)
    family = dominant_family(mass)
    # A channel-only alternative uses the most changed family, including
    # changes which are invisible in the union silhouette.
    changed = u[..., :5] ^ r[..., :5]
    counts = changed.sum((0, 1))
    ch = int(np.argmax(counts))
    selected = changed[..., ch]
    result = {
        "visible_family": family,
        "channel_family": ch + 1 if counts[ch] else 0,
        "pixel": _iou(residual, truth),
        "channel_pixel": _iou(selected, truth),
        "empty": int(not area.sum()),
    }
    for name, counts in (("visible", area), ("channel", cell_mass(selected))):
        prediction = cover(counts)
        score = region_scores(prediction, cells)
        result.update({f"{name}_{k}": v for k, v in score.items()})
        result[name + "_n"] = len(prediction)
        result[name + "_single"] = float(bool(counts.max()) and int(counts.argmax()) in cells)
    for coverage in (0.8, 0.95):
        result[f"visible_iou{round(100 * coverage)}"] = region_scores(cover(area, coverage), cells)[
            "iou"
        ]
    return result


def measure():
    diag = {
        key(r): r
        for r in read_csv(PAPER / "feedback_diagnostic/after/feedback_diagnostic_results.csv")
    }
    by_id = defaultdict(list)
    for row in read_csv(PAPER / "controlled_perturbation/perturbation_results.csv"):
        if row["status"] == "valid":
            by_id[row["reference_id"]].append(row)
    _, refs = load_reference_cache(INDEX)
    rows = []
    for i, ref in enumerate(refs, 1):
        reference = ref["masks"].astype(bool)
        ri = _ink(reference)
        for r in by_id[ref["reference_id"]]:
            rid, edit, level = key(r)
            record = diag[rid, edit, level]
            truth = json.loads(record["truth_json"])
            outcome = apply_perturbation(reference, rid, edit, level)
            assert outcome.valid
            u = outcome.masks.astype(bool)
            ui = _ink(u)
            old = Warp(
                float(r["selected_scale"]),
                float(r["selected_rotation_degrees"]),
                int(float(r["selected_translation_x"])),
                int(float(r["selected_translation_y"])),
            )
            new = refine_translation(ui, ri, old)
            aligned = old.apply(reference)
            if abs(_iou(_ink(aligned), ui) - float(r["ink_iou"])) > 1e-12:
                raise ValueError("Historical registration mismatch")
            revised = new.apply(reference) if old != new else aligned
            score = float(r["prototype_structure_score"])
            new_score = (
                _score_pre_aligned(u, revised, alignment_policy={}, selected_transform={})[
                    "prototype_structure_score"
                ]
                if old != new
                else score
            )
            row = {
                "ref": rid,
                "style": ref["style_id"],
                "edit": edit,
                "family": r["family"],
                "level": level,
                "old_drop": 100 - score,
                "new_drop": 100 - new_score,
                "change_warp": int(old != new),
            }
            if truth["affected_regions"]:
                target = CHANNELS.index(truth["target_channel"])
                change = reference[..., target] ^ u[..., target]
                k = int(np.count_nonzero(cell_mass(change)))
                if k != len(truth["affected_regions"]):
                    raise ValueError("Changed regions do not match the frozen benchmark")
                reported = int(
                    any(
                        f["finding_id"] == "local_direction_structure"
                        for f in json.loads(record["findings_json"])[:3]
                    )
                )
                row.update(
                    {
                        "k": k,
                        "reported": reported,
                        "old_exact": int(record["exact_region_localization"] == "True"),
                        "old_hit": int(record["overlap_region_localization"] == "True"),
                        "hidden_share": 1 - float((ui ^ ri).sum()) / float(change.sum()),
                    }
                )
                row["old_iou"] = row["old_hit"] / k
                for name, other in (("frozen", aligned), ("extra", revised)):
                    info = proposal(u, other, ui, _ink(other), change)
                    for field, v in info.items():
                        if field.endswith("_family"):
                            v = int(v == target + 1)
                        row[name + "_" + field] = v
                    row[name + "_gated_iou"] = reported * info["visible_iou"]
                    row[name + "_gated_exact"] = reported * info["visible_exact"]
            rows.append(row)
        if i % 10 == 0:
            print("Extent", i, flush=True)
    if len(rows) != len(diag) or len(rows) != 7604:
        raise ValueError("Expected the full controlled suite")
    columns = list(dict.fromkeys(k for r in rows for k in r))
    save_csv(RAW, ({k: r.get(k, "") for k in columns} for r in rows))


def table(rows, fields, contrasts=()):
    values = {k: [float(r[k]) for r in rows] for k in fields}
    g = [r["ref"] for r in rows]
    return {
        "n": len(rows),
        "references": len(set(g)),
        "statistics": paired_means(values, g, contrasts),
    }


def analyse():
    rows = read_csv(RAW)
    local = [r for r in rows if r["k"]]
    assert len(local) == 4000
    measures = [k for k in local[0] if k.startswith(("frozen_", "extra_"))]
    comparisons = [
        ("frozen_gated_iou", "old_iou"),
        ("extra_gated_iou", "old_iou"),
        ("extra_visible_iou", "frozen_visible_iou"),
        ("extra_pixel", "frozen_pixel"),
        ("extra_visible_iou", "extra_channel_iou"),
        ("extra_visible_family", "extra_channel_family"),
    ]
    report = {
        "local": table(
            local,
            ["k", "reported", "old_iou", "old_exact", "hidden_share", "change_warp", *measures],
            comparisons,
        )
    }
    for family in ("nuisance", "structural"):
        report[family] = table(
            [r for r in rows if r["family"] == family],
            ["old_drop", "new_drop", "change_warp"],
            [("new_drop", "old_drop")],
        )
    for edit in sorted({r["edit"] for r in local}):
        report[edit] = table(
            [r for r in local if r["edit"] == edit],
            [
                "old_iou",
                "frozen_visible_iou",
                "extra_visible_iou",
                "extra_channel_iou",
                "extra_visible_family",
                "extra_channel_family",
                "hidden_share",
                "old_exact",
                "frozen_gated_exact",
                "extra_gated_exact",
                "extra_pixel",
                "frozen_pixel",
            ],
        )
    save_json(RESULTS / "extent.json", report)
    print(
        {name: round(stats["estimate"], 4) for name, stats in report["local"]["statistics"].items()}
    )


if __name__ == "__main__":
    measure()
    analyse()
