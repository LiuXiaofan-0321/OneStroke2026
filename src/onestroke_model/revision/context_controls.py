"""Parser-free family controls on the exact same visible intervention residual.

The hand-coded control receives the difference mask. The local learner sees
both aligned ink images and uses the same supervised estimator as natural.py.
Each stored primary result must match a fresh support computation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from onestroke_model.controlled_perturbations import PreparedReferenceScorer
from onestroke_model.direct_ink_asds import _ink_stack
from onestroke_model.revision import natural, stress, transfer
from onestroke_model.revision.common import RESULTS
from onestroke_model.revision.protocol import read_csv, save_csv, save_json
from onestroke_model.revision.statistics import paired_means
from onestroke_model.style_scoring import _iou
from onestroke_model.visible_residual import Warp, dominant_family, refine_translation


def orientation(mask):
    """Nearest unoriented axis. Isotropic residuals fall in the residual family."""
    y, x = np.nonzero(mask)
    if not len(x):
        return 0
    a = np.stack([x - x.mean(), y - y.mean()])
    values, axes = np.linalg.eigh(a @ a.T)
    if values[-1] <= 2 * values[0]:
        return 5
    # x increases to the right, y downwards. The slope of a falling-left
    # stroke is negative. The two signs of each eigenvector are equivalent.
    unit = np.array([[0, 1], [-1, 1], [1, 0], [1, 1]], dtype=float)
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    return 1 + int(np.argmax(np.abs(unit @ axes[:, -1])))


def controls(u, r, forest):
    _, fitted = PreparedReferenceScorer(_ink_stack(r)).align(_ink_stack(u))
    initial = Warp.from_search(fitted)
    refined = refine_translation(u, r, initial)
    for name, warp in (("standard", initial), ("extra", refined)):
        aligned = warp.apply(r)
        support = aligned ^ u
        yield (
            name,
            support,
            orientation(support),
            dominant_family(natural.forest_mass(u, aligned, forest)),
        )


def inspect_case(case, mixed):
    if mixed:
        result = stress.stress_pair(case)
        if result is None:
            return None
        clean, _, changed, truth, _, _, info = result
    else:
        result = transfer.removal(case)
        if result is None:
            return None
        changed, truth, info = result
        clean = transfer.square(case.gray)
    return changed < transfer.THRESHOLD, clean < transfer.THRESHOLD, truth, info["family"]


def evaluate(args, domain, forest):
    mixed = domain == "stress"
    inputs = "project" if mixed else domain
    filename = "stress.csv" if mixed else f"removal_{domain}.csv"
    primary = {r["sample_id"]: r for r in read_csv(RESULTS / filename)}
    rows = []
    for case in transfer.source_cases(args.archives, args.mapping, inputs):
        result = inspect_case(case, mixed)
        if result is None:
            continue
        u, r, truth, family = result
        old = primary[case.uid]
        if family != int(old["family"]):
            raise ValueError(f"Different intervention on {case.uid}")
        d = {
            "sample_id": case.uid,
            "cluster": case.cluster,
            "family": family,
            "empty_records": case.empty_records,
        }
        for name, mask, angle, moments in controls(u, r, forest):
            if abs(float(old[name + "_pixel_iou"]) - _iou(truth, mask)) > 1e-12:
                raise ValueError("Inconsistent residual")
            d.update(
                {
                    name + "_orientation": int(angle == family),
                    name + "_local": int(moments == family),
                    name + "_svm": int(old[name + "_svm"]),
                    name + "_attributed": int(old[name + "_attributed"]),
                }
            )
        rows.append(d)
        if len(rows) % 50 == 0:
            print(domain, len(rows), flush=True)
    if set(primary) != {r["sample_id"] for r in rows} or len(rows) != len(primary):
        raise ValueError("Unpaired rows")
    save_csv(RESULTS / f"context_{domain}.csv", rows)
    result = report(rows)
    if any(r["empty_records"] for r in rows):
        result["without_empty"] = report([r for r in rows if not r["empty_records"]])
    save_json(RESULTS / f"context_{domain}.json", result)
    print(domain, result["statistics"]["extra_attributed - extra_local"], flush=True)


def report(rows):
    contrasts = [
        (p + "_attributed", p + "_" + k)
        for p in ("standard", "extra")
        for k in ("orientation", "local", "svm")
    ]
    metrics = {k: [r[k] for r in rows] for k in rows[0] if k.startswith(("standard_", "extra_"))}
    return {
        "n": len(rows),
        "statistics": paired_means(metrics, [r["cluster"] for r in rows], contrasts),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives", type=Path, required=True)
    p.add_argument("--mapping", type=Path, required=True)
    sources = ("project", "stress", "w", "k")
    p.add_argument("--domains", nargs="+", choices=sources, default=sources)
    args = p.parse_args()
    model, _ = natural.fit()
    for source in args.domains:
        evaluate(args, source, model)
