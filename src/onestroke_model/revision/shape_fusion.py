"""Source-trained shape votes on blind, re-registered visible deletions.

The intervention generator uses stroke annotations to produce the pair.
Only the two observed ink masks enter registration and feature extraction.
First write a table of predictions; scoring against labels is separate.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier

from onestroke_model.controlled_perturbations import PreparedReferenceScorer
from onestroke_model.direct_ink_asds import _ink_stack
from onestroke_model.revision import removal, transfer
from onestroke_model.revision.common import QC, fold_of
from onestroke_model.revision.protocol import CACHE, read_csv, save_csv
from onestroke_model.visible_residual import Warp, refine_translation

DOMAINS = {"project": 120, "w": 728, "k": 936}
SEED = 20261226


def blind_features(candidate, reference):
    """Match the archived refined registration. The first argument is the candidate."""
    _, search = PreparedReferenceScorer(_ink_stack(reference)).align(_ink_stack(candidate))
    warp = refine_translation(candidate, reference, Warp.from_search(search))
    residual = candidate ^ warp.apply(reference)
    if not residual.any():
        raise ValueError("The fixed deletion cohort requires a visible residual")
    return warp, int(residual.sum()), removal.shape_features(residual)


def extract(domain, archives, mapping, output):
    rows, features = [], []
    for case in transfer.source_cases(archives, mapping, domain):
        edit = transfer.removal(case)
        if edit is None:
            continue
        original, edited = transfer.canvases(case, edit)
        warp, n, x = blind_features(edited < transfer.THRESHOLD, original < transfer.THRESHOLD)
        rows.append(
            {
                "sample_id": case.uid,
                "scale": warp.scale,
                "degrees": warp.degrees,
                "dx": warp.dx,
                "dy": warp.dy,
                "changed_pixels": n,
            }
        )
        features.append(x)
        if len(rows) % 100 == 0:
            print(domain, len(rows), flush=True)
    if len(rows) != DOMAINS[domain] or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Incomplete or duplicated fixed deletion cohort")
    save_csv(output / f"warps_{domain}.csv", rows)
    return [r["sample_id"] for r in rows], np.stack(features)


def calibration_splits(y, mapping):
    """Recover character groups in the cached training row order.

    The QC training set has 3,536 stroke records but only 3,535 visible
    supports. Several adjacent annotations may have the same family. All
    compatible ways of omitting one record must give identical fold IDs.
    """
    families = transfer.stroke_mapping(mapping)
    expected, folds = [], []
    for row in read_csv(QC / "standard_splits_qc_v1.csv"):
        if row["split"] == "train":
            labels = families[int(row["char_id"])]
            expected.extend(labels)
            folds.extend([fold_of(row["sample_id"])] * len(labels))
    y, expected, folds = map(np.asarray, (y, expected, folds))
    if y.shape != (3535,) or len(expected) != len(y) + 1:
        raise ValueError("Unexpected source training subset")
    first = np.flatnonzero(y != expected[1:])
    last = np.flatnonzero(y != expected[:-1])
    start = int(first[-1]) + 1 if first.size else 0
    stop = int(last[0]) if last.size else len(y)
    if start > stop or len(np.unique(folds[start : stop + 1])) != 1:
        raise ValueError("Ambiguous source calibration folds")
    if not np.array_equal(np.delete(expected, start), y):
        raise ValueError("Unexpected source ordering")
    group = np.delete(folds, start)
    return [(np.flatnonzero(group != i), np.flatnonzero(group == i)) for i in range(5)]


def geometry_features(x):
    """Retain orientation and aspect ratio while dropping absolute position.

    The 3 x 3 HOG blocks each contain four nine-bin gradient histograms.
    Normalized second moments use the same coordinate frame as the crop.
    """
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[1] != 333 or not np.isfinite(x).all():
        raise ValueError("Expected finite HOG and geometry features")
    hog = x[:, :-9]
    _, fill, w, h, _, _, xx, xy, yy = x[:, -9:].T
    hists = hog.reshape(-1, 3, 3, 2, 2, 9)
    direction = hists.mean((1, 2, 3, 4))
    trace = np.maximum(xx + yy, 1e-12)
    cos2, sin2 = (xx - yy) / trace, 2 * xy / trace
    corr = xy / np.sqrt(np.maximum(xx * yy, 1e-24))
    shape = np.column_stack(
        (
            fill,
            w / (w + h),
            cos2,
            sin2,
            np.hypot(cos2, sin2),
            corr,
            xx / w**2,
            yy / h**2,
            xy / (w * h),
        )
    )
    return np.column_stack((hog, direction, shape))


def predict(features, mapping):
    """Train and calibrate only on the 530 project training glyphs."""
    baseline, _ = removal.fit(mapping)
    with np.load(removal.WORK / "svm.npz", allow_pickle=False) as data:
        x, y = data["x"], data["y"]
    calibrated = CalibratedClassifierCV(
        baseline, method="sigmoid", cv=calibration_splits(y, mapping), ensemble=False, n_jobs=1
    ).fit(x, y)
    trees = ExtraTreesClassifier(
        n_estimators=512, class_weight="balanced", random_state=SEED, n_jobs=1
    ).fit(geometry_features(x), y)
    if any(not np.array_equal(m.classes_, np.arange(1, 6)) for m in (baseline, calibrated, trees)):
        raise ValueError("Unexpected family codes")
    svm = calibrated.predict_proba(features)
    geometry = trees.predict_proba(geometry_features(features))
    shape = (svm + geometry) / 2
    return baseline.predict(features), {"svm": svm, "geometry": geometry, "shape": shape}


def run(archives, mapping, output, jobs):
    output.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = [pool.submit(extract, d, archives, mapping, output) for d in DOMAINS]
        groups = [task.result() for task in tasks]
    ids = [uid for names, _ in groups for uid in names]
    features = np.vstack([x for _, x in groups])
    hard, probabilities = predict(features, mapping)
    rows = []
    for i, uid in enumerate(ids):
        row = {"sample_id": uid, "svm": int(hard[i])}
        for name, p in probabilities.items():
            row.update({f"{name}_{j}": float(q) for j, q in enumerate(p[i], 1)})
        rows.append(row)
    save_csv(output / "predictions.csv", rows)
    print("Blind shape predictions:", len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=Path("incoming"))
    parser.add_argument("--mapping", type=Path, default=Path("incoming/stroke_vector_mapping.py"))
    parser.add_argument("--output", type=Path, default=CACHE / "shape_fusion")
    parser.add_argument("--jobs", type=int, default=1, choices=(1, 2, 3))
    args = parser.parse_args()
    run(args.archives, args.mapping, args.output, args.jobs)
