"""Measure family agreement on the two sides of signed-cell aggregation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from onestroke_model.controlled_perturbations import PreparedReferenceScorer
from onestroke_model.direct_ink_asds import _ink_stack
from onestroke_model.revision import allocation_resolution, natural, transfer
from onestroke_model.revision.common import RESULTS
from onestroke_model.revision.protocol import read_csv, save_csv, save_json
from onestroke_model.revision.removal import masks5
from onestroke_model.visible_residual import Warp, cell_indices


def measure_pair(candidate, reference, forest, prior):
    u, gu, pu = candidate
    b, gb, pb = reference
    _, t = PreparedReferenceScorer(_ink_stack(b)).align(_ink_stack(u))
    w = Warp.from_search(t)
    r, gr, pr = w.apply(b), w.apply(gb), w.apply(pb)
    pieces = []
    for sign, (src, dst, gt, pred) in enumerate(((r, u, gr, pr), (u, r, gu, pu))):
        y, x, cell = cell_indices(src & ~dst, 3)
        if len(y):
            pieces.append(
                (
                    cell + 9 * sign,
                    gt[y, x],
                    pred[y, x],
                    prior[cell],
                    forest.predict(natural.local_features(src, y, x)),
                )
            )
    signed, truth, parser, base, local = (np.concatenate(z) for z in zip(*pieces, strict=True))
    k = np.bincount(truth.sum(1), minlength=6)
    results = allocation_resolution.measure(
        natural.shares(truth),
        {"prior": base, "trees": local, "attributed": natural.shares(parser)},
        signed,
    )
    return {
        "pixels": len(signed),
        "crossings": int(k[2:].sum()),
        **{f"n_{i}": int(c) for i, c in enumerate(k)},
        **results,
    }


def evaluate(mapping):
    forest, prior = natural.fit()
    bank = {}
    for case in transfer.legacy_cases(mapping):
        images = transfer.canvases(case, transfer.removal(case))
        pred = transfer.read_predictions(case, images)[0, ..., :5]
        bank[case.uid] = (images[0] < transfer.THRESHOLD, masks5(case.gt), pred)
    results = []
    pairs = read_csv(RESULTS / "natural_allocations.csv")
    if len(pairs) != 120 or len(bank) != 120:
        raise ValueError("Need the original standard-test natural pairs")
    for i, row in enumerate(pairs):
        a, b = row["candidate"], row["reference"]
        result = measure_pair(bank[a], bank[b], forest, prior)
        for k in ("prior", "trees", "attributed"):
            np.testing.assert_allclose(
                result[k + "_cell"], float(row["visible_" + k]), rtol=0, atol=1e-9
            )
        results.append({"candidate": a, "reference": b, "char": row["char"], **result})
        if (i + 1) % 15 == 0:
            print(i + 1, flush=True)
    report = allocation_resolution.summary(results)
    save_csv(RESULTS / "allocation_resolution.csv", results)
    save_json(RESULTS / "allocation_resolution.json", report)
    print({k: round(v["estimate"], 6) for k, v in report["statistics"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mapping", type=Path, required=True)
    evaluate(p.parse_args().mapping)
