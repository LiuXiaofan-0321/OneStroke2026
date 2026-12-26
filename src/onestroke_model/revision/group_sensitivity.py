"""Assess possible dependence of distinct rasters with strongly nested ink.

No changes to the original sample membership. The groups are within an
identity and partition, and are not assumed to be writer or session labels.
"""

from __future__ import annotations

import argparse

import numpy as np

from onestroke_model.revision.common import RESULTS, samples
from onestroke_model.revision.pixels import pooled
from onestroke_model.revision.protocol import DEV, read_csv, save_json
from onestroke_model.revision.render_groups import group, one_per_group, retained_pairs
from onestroke_model.revision.statistics import paired_means, paired_spearman

ROLES = ("candidate_instance_id", "reference_instance_id")


def sid(x):
    return x.removeprefix("project-").replace("-", "/")


def subsets(rows):
    # Order matters only for determining which tied maximum matching to keep.
    keep = retained_pairs(rows)
    return {
        "cross_group": [r for r in rows if group(r[ROLES[0]]) != group(r[ROLES[1]])],
        "no_group_reuse": [r for r in rows if r["pair_id"] in keep],
        "drop_entire_batches": [r for r in rows if all(group(r[k]) == r[k] for k in ROLES)],
    }


def panel(*, crossfit=False):
    original = {r["source_pair_id"]: r for r in read_csv(DEV)}
    items = read_csv(RESULTS / "development_ablations.csv")
    predicted = {}
    if crossfit:
        predicted = {r["pair_id"]: r for r in read_csv(RESULTS / "crossfit_pairs.csv")}
        if predicted.keys() != original.keys():
            raise ValueError("Missing cross-fitted scores")
    report = {"distinct_groups": len({group(r[k]) for r in items for k in ROLES})}
    for scope, rows in subsets(items).items():
        y = [float(original[r["pair_id"]]["human_mean"]) for r in rows]
        labels = [r["char_id"] for r in rows]
        scores = {
            k: [float(r[k]) for r in rows] for k in ("asds", "direct", "production", "coverage")
        }
        scores["oof"] = [float(original[r["pair_id"]]["spatial_group_cv_oof_score"]) for r in rows]
        contrasts = [("asds", "direct"), ("oof", "coverage")]
        if crossfit:
            for name in ("xfit", "xfit_coverage", "xfit_production"):
                scores[name] = [float(predicted[r["pair_id"]][name]) for r in rows]
            contrasts.append(("xfit", "direct"))
        report[scope] = {
            "n": len(y),
            "characters": len(set(labels)),
            "spearman": paired_spearman(scores, y, labels, contrasts),
        }
    return report


def natural(eligible):
    pairs = read_csv(RESULTS / "natural_allocations.csv")
    names = (
        "visible_attributed",
        "visible_duplicated",
        "visible_trees",
        "visible_ungated",
        "full_attributed",
        "full_ungated",
        "primary_attributed",
        "primary_trees",
    )
    contrasts = [
        ("visible_attributed", y)
        for y in ("visible_duplicated", "visible_ungated", "visible_trees")
    ]
    contrasts.append(("full_attributed", "full_ungated"))
    scopes = {
        "cross_group": [
            r for r in pairs if group(sid(r["candidate"])) != group(sid(r["reference"]))
        ],
        "same_group": [
            r for r in pairs if group(sid(r["candidate"])) == group(sid(r["reference"]))
        ],
        "one_pair": [
            r for r in pairs if {sid(r[k]) for k in ("candidate", "reference")} <= eligible
        ],
    }
    report = {}
    for name, rows in scopes.items():
        groups = [r["char"] for r in rows]
        if (
            sorted(np.unique(groups, return_counts=True)[1])
            != [2 if name == "cross_group" else 1] * 40
        ):
            raise ValueError("Unbalanced natural comparison")
        report[name] = {
            "n": len(rows),
            "statistics": paired_means(
                {k: [float(r[k]) for r in rows] for k in names}, groups, contrasts
            ),
        }
    return report


def project(eligible):
    obs = read_csv(RESULTS / "pixels_project.csv")
    reduced = []
    for r in obs:
        if sid(r["sample_id"]) in eligible:
            counts = {
                k.removeprefix("main_"): int(v)
                for k, v in r.items()
                if k.startswith(("main_", "direct_"))
            }
            reduced.append({"seed": r["seed"], "cluster": r["cluster"], **counts})
    if len(reduced) != 80:
        raise ValueError("Need one member per putative source in the test split")
    result, _ = pooled(reduced)
    for case in ("removal_project", "stress"):
        rows = [r for r in read_csv(RESULTS / (case + ".csv")) if sid(r["sample_id"]) in eligible]
        fields = (
            "extra_attributed",
            "extra_joint",
            "extra_svm",
            "extra_pixel_iou",
            "extra_grid_iou",
        )
        result[case] = paired_means(
            {k: [float(r[k]) for r in rows] for k in fields},
            [r["cluster"] for r in rows],
            [("extra_attributed", "extra_svm")],
        )
    return result


def base():
    eligible = one_per_group([r["sample_id"] for r in samples()])
    if len(eligible) != 690:
        raise ValueError("Unexpected number of rendering groups")
    return {"panel": panel(), "natural": natural(eligible), "project": project(eligible)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predicted", action="store_true")
    args = p.parse_args()
    if not args.predicted:
        save_json(RESULTS / "group_sensitivity.json", base())
    else:
        save_json(RESULTS / "group_sensitivity_predicted.json", panel(crossfit=True))
