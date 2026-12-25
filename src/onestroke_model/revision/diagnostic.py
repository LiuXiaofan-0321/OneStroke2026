"""Reconcile diagnostic denominators and quantify localization without ignoring abstentions."""

from __future__ import annotations

import json
from collections import Counter

from onestroke_model.revision.common import RESULTS
from onestroke_model.revision.protocol import PAPER, read_csv, save_json
from onestroke_model.revision.statistics import paired_means


def diagnostic_row(row):
    truth = json.loads(row["truth_json"])
    findings = json.loads(row["findings_json"])
    ids = [r["finding_id"] for r in findings]
    local = next((f for f in findings[:3] if f["finding_id"] == "local_direction_structure"), {})
    cells = set(truth["affected_regions"])
    k = len(cells)
    primary = truth["primary_cause"]
    metrics = {
        "reported": int(bool(local)),
        "silent": int(not findings),
        "required": int(primary in ids[:3]),
        "first": int(bool(ids) and ids[0] == primary),
    }
    if cells:
        hit = int(local.get("region") in cells)
        correct = int(local.get("channel") == truth["target_channel"])
        signed = truth["difference_type"] is not None
        sign = int(signed and local.get("difference_type") == truth["difference_type"])
        metrics.update(
            {
                "k": k,
                "exact": int(k == 1 and hit),
                "hit": hit,
                "uniform_hit": k / 9,
                "uniform_iou": 1 / 9,
                "uniform_exact": int(k == 1) / 9,
                "all_cells_iou": k / 9,
                "iou": hit / k,
                "set_f1": 2 * hit / (1 + k),
                "family": correct,
                "family_hit": correct * hit,
                "family_exact": correct * hit * (k == 1),
                "signed": signed,
                "sign": sign,
                "joint": sign * correct * hit,
            }
        )
        # The frozen cell metric does not check direction or sign.
        for computed, frozen in [
            ("exact", "exact_region_localization"),
            ("hit", "overlap_region_localization"),
            ("family", "canonical_local_channel_accuracy"),
        ]:
            if bool(metrics[computed]) != (row[frozen] == "True"):
                raise ValueError((row["reference_id"], computed, frozen))
    if primary and bool(metrics["required"]) != (row["required_recall_at_3"] == "True"):
        raise ValueError("Required finding mismatch")
    return {
        "id": row["reference_id"],
        "style": row["style_id"],
        "edit": row["perturbation"],
        "has_primary": bool(primary),
        "has_cells": bool(cells),
        **metrics,
    }


def subset(rows, metrics, contrasts=()):
    keys = metrics.split()
    values = {k: [r[k] for r in rows] for k in keys}
    groups = [r["id"] for r in rows]
    return {
        "n": len(rows),
        "references": len(set(groups)),
        "statistics": paired_means(values, groups, contrasts),
    }


def analyse():
    raw = read_csv(PAPER / "feedback_diagnostic/feedback_diagnostic_results.csv")
    valid = [r for r in raw if r["status"] == "valid" and r["rule_variant"] == "current"]
    if (
        len(valid) != 7604
        or len({(r["reference_id"], r["perturbation"], r["severity"]) for r in valid}) != 7604
    ):
        raise ValueError("Require the complete 200-reference run")
    a = [diagnostic_row(r) for r in valid]
    required = [r for r in a if r["has_primary"]]
    local = [r for r in a if r["has_cells"]]
    signed = [r for r in local if r["signed"]]
    one = [r for r in local if r["k"] == 1]
    multi = [r for r in local if r["k"] > 1]
    counts = Counter(r["k"] for r in local)
    if len(local) != 4000 or len(signed) != 3200:
        raise ValueError("Unexpected localization denominators")
    report = {
        "valid": len(a),
        "required": subset(required, "required first"),
        "no_primary": subset([r for r in a if not r["has_primary"]], "silent reported"),
        "cell_count_distribution": dict(sorted(counts.items())),
        "edits": subset(
            local,
            "reported exact hit family family_hit family_exact iou set_f1 uniform_hit uniform_exact uniform_iou all_cells_iou",
            [("hit", "uniform_hit"), ("iou", "uniform_iou"), ("exact", "uniform_exact")],
        ),
        "signed": subset(signed, "sign joint"),
        "singleton": subset(one, "reported hit family_hit"),
        "multi": subset(multi, "reported hit family_hit iou"),
        "by_style": {},
        "by_edit": {},
        "success_counts": {
            k: int(sum(r[k] for r in local))
            for k in ("exact", "hit", "family", "family_hit", "family_exact", "reported")
        },
    }
    for style in sorted({r["style"] for r in local}):
        report["by_style"][style] = subset(
            [r for r in local if r["style"] == style],
            "reported exact hit family_hit iou uniform_hit",
        )
    for edit in sorted({r["edit"] for r in a}):
        block = [r for r in a if r["edit"] == edit]
        fields = "required first" if block[0]["has_primary"] else "silent reported"
        if block[0]["has_cells"]:
            fields += " exact hit family family_hit iou uniform_hit"
        report["by_edit"][edit] = subset(block, fields)
    save_json(RESULTS / "diagnostics.json", report)
    print(report["success_counts"])
    print("Cells", counts)
    for field in ("required", "no_primary", "edits", "signed", "singleton", "multi"):
        print(
            field,
            report[field]["n"],
            {k: round(d["estimate"], 4) for k, d in report[field]["statistics"].items()},
        )


if __name__ == "__main__":
    analyse()
