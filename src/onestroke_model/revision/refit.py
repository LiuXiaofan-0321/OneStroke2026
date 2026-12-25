"""Repeat the 861-point training search *inside* every character bootstrap.

The OOF point estimate must reproduce the published rows. Intervals still
condition on the retrospective feature families and the fixed five folds.
"""

from __future__ import annotations

import numpy as np

from onestroke_model.revision.common import DIRECT, RESULTS
from onestroke_model.revision.protocol import DEV, read_csv, save_json
from onestroke_model.revision.statistics import (
    REPS,
    SEED,
    interval,
    weighted_rank,
    weighted_spearman,
    weights,
)
from onestroke_model.spatial_score_development import _feature_matrix, _simplex_weights


def candidates(features):
    target = np.array([0.15, 0.70, 0.15])
    # Put the preferred candidate first for all exact ties in training rho.
    grid = np.array(
        sorted(
            _simplex_weights(),
            key=lambda w: (
                float(np.abs(w - target).sum()),
                -float(w[1]),
                -float(w[0]),
                -float(w[2]),
            ),
        )
    )
    values = 100 * (features @ grid.T)
    if np.any(np.diff(np.sort(values, axis=0), axis=0) == 0):
        raise ValueError("Fast covariance search needs tie-free predictor rankings")
    return grid, values


def fit_fold(x, y, groups, w):
    """Select via exact weighted rank covariance for each clustered resample.

    There are no predictor ties before resampling. After resampling their
    multiplicities are the same for every candidate, hence the rank variances
    are identical. Only the covariance is needed to order the candidates.
    """
    _, g = np.unique(groups, return_inverse=True)
    n = len(y)
    # before[k,i,c] counts observations in cluster c ranked below item i
    # plus half its own multiplicity. Repeated clusters never cross folds.
    order = np.argsort(x.T, axis=1)
    membership = np.eye(g.max() + 1, dtype=np.float64)[g]
    ordered = membership[order]
    before = ordered.cumsum(1) - 0.5 * ordered
    before = np.take_along_axis(before, np.argsort(order, axis=1)[:, :, None], axis=1)
    # Compress repeated orderings caused by the fine weight grid.
    _, idx = np.unique(order, axis=0, return_index=True)
    idx.sort()
    kernel = np.ascontiguousarray(before[idx].reshape(len(idx), -1).T)
    choices = []
    freq = w[:, np.unique(g, return_index=True)[1]]
    if not np.array_equal(w, freq[:, g]):
        raise ValueError("A character must have the same weight on every row")
    for offset in range(0, len(w), 256):
        block = w[offset : offset + 256]
        centred = weighted_rank(y, block) * block
        if not np.all(np.any(centred, axis=1)):
            raise ValueError("Degenerate training bootstrap")
        products = centred[:, :, None] * freq[offset : offset + 256, None, :]
        cov = products.reshape(len(block), n * membership.shape[1]) @ kernel
        choices.append(idx[cov.argmax(1)])
    return np.concatenate(choices)


def predict_oof(features, target, folds, groups, w):
    grid, x = candidates(features)
    out = np.full_like(w, np.nan, dtype=float)
    by_fold = {}
    for fold in sorted(set(folds)):
        train = folds != fold
        if set(groups[train]) & set(groups[~train]):
            raise ValueError("Fold leakage")
        selected = fit_fold(x[train], target[train], groups[train], w[:, train])
        out[:, ~train] = x[~train][:, selected].T
        by_fold[int(fold)] = grid[selected]
    if not np.isfinite(out).all():
        raise ValueError("Missing OOF values")
    return out, by_fold


def refit_spearman(predictions, y, w):
    """Rank each refitted OOF vector separately. Absent items have zero mass."""
    result = []
    for start in range(0, len(w), 256):
        xb = predictions[start : start + 256]
        wb = w[start : start + 256]
        order = xb.argsort(axis=1)
        sx = np.take_along_axis(xb, order, axis=1)
        if np.any(np.diff(sx, axis=1) == 0):
            result.extend(weighted_spearman(x, y, v[None])[0] for x, v in zip(xb, wb, strict=True))
            continue
        sw = np.take_along_axis(wb, order, axis=1)
        sy = np.take_along_axis(weighted_rank(y, wb), order, axis=1)
        rx = sw.cumsum(axis=1) - 0.5 * sw - 0.5 * sw.sum(1, keepdims=True)
        result.extend((rx * sy * sw).sum(1) / np.sqrt((rx**2 * sw).sum(1) * (sy**2 * sw).sum(1)))
    return np.array(result)


def main():
    dev = read_csv(DEV)
    direct = {r["source_pair_id"]: float(r["direct_ink_asds_score"]) for r in read_csv(DIRECT)}
    groups = np.array([r["char_id"] for r in dev])
    folds = np.array([int(r["group_cv_fold"]) for r in dev])
    y = np.array([float(r["human_mean"]) for r in dev])
    w = np.vstack((np.ones(len(y)), *weights(groups, REPS, SEED)))
    predicted, by_fold = predict_oof(_feature_matrix(dev), y, folds, groups, w)
    recorded = np.array([float(r["spatial_group_cv_oof_score"]) for r in dev])
    np.testing.assert_allclose(predicted[0], recorded, rtol=0, atol=1e-10)
    rho = refit_spearman(predicted, y, w)
    report = {
        "seed": SEED,
        "replicates": REPS,
        "cluster_n": len(set(groups)),
        "candidates": len(_simplex_weights()),
        "rho": interval(rho[0], rho[1:]),
        "mean_weights_by_fold_grid_polar_projection": {
            str(k): v[1:].mean(0).tolist() for k, v in by_fold.items()
        },
    }
    scores = {
        k: np.array([float(r[k]) for r in dev])
        for k in (
            "coverage_aware_score",
            "production_score",
            "spatial_structure_score",
            "polar_js_similarity",
        )
    }
    scores["direct"] = np.array([direct[r["source_pair_id"]] for r in dev])
    for k, x in scores.items():
        diff = rho - weighted_spearman(x, y, w)
        report[f"refit_minus_{k}"] = interval(diff[0], diff[1:])
    save_json(RESULTS / "refit.json", report)
    print(report)


if __name__ == "__main__":
    main()
