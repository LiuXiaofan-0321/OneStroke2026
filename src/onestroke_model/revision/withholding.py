"""Exploratory decision to withhold a proposal on mixed image transformations.

Each held-out character supplies three matched edit/control pairs. No edited
example, even on training characters, enters threshold estimation.
"""

from __future__ import annotations

import numpy as np

from onestroke_model.revision.common import RESULTS
from onestroke_model.revision.protocol import read_csv, save_json
from onestroke_model.revision.statistics import REPS, summary, weights


def threshold_draws(control, groups, w):
    """Nearest-rank 95th percentile, leaving the whole current character out."""
    thresholds = np.empty_like(w, dtype=float)
    order = control.argsort(kind="stable")
    for name in np.unique(groups):
        keep = groups == name
        train = order[~keep[order]]
        cumulative = np.cumsum(w[:, train], axis=1)
        n = cumulative[:, -1]
        if (n == 0).any():
            raise ValueError("A draw contains only one character")
        idx = (cumulative < np.ceil(0.95 * n[:, None])).sum(1)
        thresholds[:, keep] = control[train[idx], None]
    return thresholds


def metrics(control, edit, iou, joint, groups, w):
    t = threshold_draws(control, groups, w)
    fire = edit > t
    n = w.sum(axis=1)
    # This equals AUROC with half credit on ties. Each edit and its matched
    # control always have the same cluster multiplicity.
    comp = (edit[:, None] > control) + 0.5 * (edit[:, None] == control)
    return {
        "fpr": (w * (control > t)).sum(1) / n,
        "sensitivity": (w * fire).sum(1) / n,
        "iou": (w * fire * iou).sum(1) / n,
        "joint": (w * fire * joint).sum(1) / n,
        "auc": ((w @ comp) * w).sum(1) / (n * n),
    }


def evaluate(rows, *, reps=REPS):
    groups = np.array([r["cluster"] for r in rows])
    if len(rows) != 120 or not np.all(np.unique(groups, return_counts=True)[1] == 3):
        raise ValueError("Need all matched stress conditions")
    point = {}
    draws = {}
    ranges = {}
    for k in ("standard", "extra"):
        fields = ("control", "residual", "grid_iou", "joint")
        inputs = [np.array([float(r[k + "_" + f]) for r in rows]) for f in fields]
        unit = np.ones((1, len(rows)))
        cutoffs = threshold_draws(inputs[0], groups, unit)
        ranges[k] = [float(cutoffs.min()), float(cutoffs.max())]
        for name, score in metrics(*inputs, groups, unit).items():
            point[k + "_" + name] = score[0]
            draws[k + "_" + name] = []
        for w in weights(groups, reps):
            for name, v in metrics(*inputs, groups, w).items():
                draws[k + "_" + name].append(v)
    contrasts = [
        ("extra_" + k, "standard_" + k) for k in ("fpr", "sensitivity", "iou", "joint", "auc")
    ]
    return {
        "edits": len(rows),
        "controls": len(rows),
        "clusters": len(set(groups)),
        "percentile": 95,
        "threshold_ranges": ranges,
        "statistics": summary(point, {k: np.concatenate(v) for k, v in draws.items()}, contrasts),
    }


if __name__ == "__main__":
    d = evaluate(read_csv(RESULTS / "stress.csv"))
    save_json(RESULTS / "withholding.json", d)
    print({k: round(v["estimate"], 3) for k, v in d["statistics"].items()})
