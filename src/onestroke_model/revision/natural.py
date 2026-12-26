"""Directional allocation on all natural pairs in the standard test split.

The shared input residual determines *where* visible ink changed for all
methods. The independent stored masks determine the allocation target.
This is not a teacher study or a direct measure of pedagogical salience.
"""

from __future__ import annotations

import itertools
from collections import defaultdict

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from onestroke_model.controlled_perturbations import PreparedReferenceScorer
from onestroke_model.direct_ink_asds import _ink_stack
from onestroke_model.revision import transfer
from onestroke_model.revision.common import QC, RESULTS, glyph, labels
from onestroke_model.revision.protocol import CACHE, read_csv, save_csv, save_json
from onestroke_model.revision.removal import masks5
from onestroke_model.revision.statistics import paired_means
from onestroke_model.visible_residual import (
    Warp,
    attributed_mass,
    cell_indices,
    cell_mass,
    dominant_family,
)

WORK = CACHE / "natural"
RADII = (4, 12, 36)
SEED = 20261225


def local_features(ink, y, x):
    """Ink mass and first/second moments in three square pixel neighbourhoods."""
    h, w = ink.shape
    yy, xx = np.ogrid[:h, :w]
    terms = [ink, ink * xx, ink * yy, ink * (xx**2), ink * (yy**2), ink * xx * yy]
    integral = [np.pad(t.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0))) for t in terms]
    features = [x / w, y / h]
    for r in RADII:
        x1, x2 = np.maximum(x - r, 0), np.minimum(x + r + 1, w)
        y1, y2 = np.maximum(y - r, 0), np.minimum(y + r + 1, h)
        n, sx, sy, sxx, syy, sxy = [t[y2, x2] + t[y1, x1] - t[y1, x2] - t[y2, x1] for t in integral]
        if np.any(n == 0):
            raise ValueError("Compute descriptors on ink")
        cx, cy = sx / n, sy / n
        features.extend(
            [
                n / (2 * r + 1) ** 2,
                (cx - x) / r,
                (cy - y) / r,
                (sxx / n - cx * cx) / r**2,
                (syy / n - cy * cy) / r**2,
                (sxy / n - cx * cy) / r**2,
            ]
        )
    return np.column_stack(features).astype(np.float32)


def shares(active):
    k = active.sum(1, keepdims=True)
    return np.hstack((active / np.maximum(k, 1), k == 0))


def prepare():
    rng = np.random.default_rng(SEED)
    ids = [
        r["sample_id"] for r in read_csv(QC / "standard_splits_qc_v1.csv") if r["split"] == "train"
    ]
    if len(ids) != 530:
        raise ValueError("Require the original QC training split")
    xx = []
    yy = []
    prior = np.zeros((9, 6))
    for i, sid in enumerate(ids, 1):
        ink = transfer.square(glyph(sid)) < transfer.THRESHOLD
        gt = masks5(labels(sid)[..., :5])
        y, x, cell = cell_indices(ink, 3)
        target = shares(gt[y, x])
        np.add.at(prior, cell, target)
        ix = rng.choice(len(y), size=128, replace=False)
        xx.append(local_features(ink, y[ix], x[ix]))
        yy.append(target[ix])
        if i % 50 == 0:
            print("Local features", i, flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        WORK / "train.npz",
        x=np.vstack(xx),
        y=np.vstack(yy),
        prior=prior / prior.sum(1, keepdims=True),
    )


def fit():
    if not (WORK / "train.npz").exists():
        prepare()
    data = np.load(WORK / "train.npz", allow_pickle=False)
    forest = ExtraTreesRegressor(
        n_estimators=64,
        max_depth=24,
        min_samples_leaf=5,
        max_features="sqrt",
        random_state=SEED,
        n_jobs=1,
    )
    forest.fit(data["x"], data["y"])
    return forest, data["prior"]


def forest_mass(u, r, forest):
    out = np.zeros((2, 9, 6))
    for sign, (src, dst) in enumerate(((r, u), (u, r))):
        y, x, c = cell_indices(src & ~dst, 3)
        if len(y):
            np.add.at(out[sign], c, forest.predict(local_features(src, y, x)))
    return out


def channel_mass(u, r):
    out = np.zeros((2, 9, 6))
    for sign, (src, dst) in enumerate(((r, u), (u, r))):
        for ch in range(5):
            out[sign, :, ch] = cell_mass(src[..., ch] & ~dst[..., ch])
    return out


def allocation_score(estimate, target):
    if not target.sum():
        raise ValueError("Empty target")
    if not estimate.sum():
        return 0.0
    return float(np.minimum(estimate / estimate.sum(), target / target.sum()).sum())


def scores(pair, forest, prior):
    (a, ua, ga, pa), (b, rb, gb, pb) = pair
    _, t = PreparedReferenceScorer(_ink_stack(rb)).align(_ink_stack(ua))
    warp = Warp.from_search(t)
    r, gt, p = warp.apply(rb), warp.apply(gb), warp.apply(pb)
    target = attributed_mass(ua, r, ga, gt)
    full = channel_mass(ga, gt)
    signed = np.stack([cell_mass(r & ~ua), cell_mass(ua & ~r)])
    methods = {
        "prior": signed[..., None] * prior,
        "trees": forest_mass(ua, r, forest),
        "ungated": channel_mass(pa, p),
        "duplicated": attributed_mass(ua, r, pa, p, split=False),
        "attributed": attributed_mass(ua, r, pa, p),
    }
    for name in ("prior", "trees", "attributed"):
        np.testing.assert_allclose(methods[name].sum(2), signed, atol=1e-7)
    row = {
        "candidate": a,
        "reference": b,
        "char": a.split("-")[1],
        "truth_unassigned": target[:, :, 5].sum() / target.sum(),
        "pred_unassigned": methods["attributed"][:, :, 5].sum() / target.sum(),
    }
    for name, m in methods.items():
        row["visible_" + name] = allocation_score(m, target)
        row["full_" + name] = allocation_score(m, full)
        row["primary_" + name] = int(dominant_family(m) == dominant_family(target))
    return row


def evaluate(mapping):
    forest, prior = fit()
    by_char = defaultdict(list)
    for case in transfer.legacy_cases(mapping):
        images = transfer.canvases(case, transfer.removal(case))
        pred = transfer.read_predictions(case, images)[0, ..., :5]
        by_char[case.cluster].append(
            (case.uid, images[0] < transfer.THRESHOLD, masks5(case.gt), pred)
        )
    if len(by_char) != 40 or any(len(g) != 3 for g in by_char.values()):
        raise ValueError("Require all three test glyphs of every character")
    rows = []
    for c in sorted(by_char, key=int):
        for a, b in itertools.combinations(by_char[c], 2):
            pair = (a, b) if transfer.hashed_order(a[0], b[0], "role")[0] % 2 else (b, a)
            rows.append(scores(pair, forest, prior))
        print("Natural test character", c, flush=True)
    save_csv(RESULTS / "natural_allocations.csv", rows)
    values = {k: [float(r[k]) for r in rows] for k in list(rows[0])[3:]}
    contrasts = [
        (prefix + "_attributed", prefix + "_" + comp)
        for prefix in ("visible", "full", "primary")
        for comp in ("prior", "trees", "ungated", "duplicated")
    ]
    report = paired_means(values, [r["char"] for r in rows], contrasts)
    print(report)
    save_json(RESULTS / "natural.json", report)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--mapping", type=Path)
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.mapping:
        evaluate(args.mapping)
    else:
        parser.error("provide --prepare or --mapping")
