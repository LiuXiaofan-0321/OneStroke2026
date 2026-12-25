"""Repeat the 861-point training search *inside* every character bootstrap.

The OOF point estimate must reproduce the published rows. Intervals still
condition on the retrospective feature families and the fixed five folds.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau, spearmanr

from onestroke_model.revision.common import RESULTS
from onestroke_model.revision.protocol import DEV, DIRECT, read_csv, save_json
from onestroke_model.revision.statistics import (
    REPS,
    SEED,
    interval,
    paired_spearman,
    weighted_rank,
    weighted_spearman,
    weights,
)
from onestroke_model.spatial_score_development import (
    WEIGHT_GRID_DENOMINATOR,
    _feature_matrix,
    _simplex_weights,
)


def candidates(features, *, neutral_ties=False):
    target = np.array([0.15, 0.70, 0.15])

    def distance(w):
        if neutral_ties:
            # Minimum squared distance to uniform on this simplex. Integer
            # arithmetic preserves exact ties between permutations.
            return int(np.square(np.rint(WEIGHT_GRID_DENOMINATOR * w)).sum())
        return float(np.abs(w - target).sum())

    # Put the preferred candidate first for all exact ties in training rho.
    grid = np.array(
        sorted(
            _simplex_weights(),
            key=lambda w: (
                distance(w),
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


def predict_oof(features, target, folds, groups, w, *, neutral_ties=False):
    grid, x = candidates(features, neutral_ties=neutral_ties)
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


def score_range(dev, scores, target, groups):
    """Character extremes vs interior ranks of the original stratified sample.

    These are within-frame sensitivities, not estimates for unsampled pairs.
    This comparison holds the features and historical OOF predictions fixed.
    """
    extreme = np.zeros(len(dev), bool)
    for g in np.unique(groups):
        order = sorted(
            np.flatnonzero(groups == g),
            key=lambda i: (scores["production"][i], dev[i]["source_pair_id"]),
        )
        if len(order) not in (3, 4):
            raise ValueError("Unexpected number selected per character")
        extreme[order[0]] = extreme[order[-1]] = True
    if extreme.sum() != 80:
        raise ValueError("Expected two extremes per character")
    result = {}
    for name, sub in (("extremes", extreme), ("interior", ~extreme)):
        result[name] = {
            "n": int(sub.sum()),
            "characters": len(np.unique(groups[sub])),
            "spearman": paired_spearman(
                {k: v[sub] for k, v in scores.items()},
                target[sub],
                groups[sub],
                [("asds", "direct"), ("oof", "coverage")],
            ),
        }
    # Different pair counts per stratum, but every character appears in both.
    paired = np.vstack((np.ones(len(target)), *weights(groups, REPS, SEED)))
    result["extremes_minus_interior"] = {}
    for k, v in scores.items():
        a, b = (
            weighted_spearman(v[sub], target[sub], paired[:, sub]) for sub in (extreme, ~extreme)
        )
        diff = a - b
        result["extremes_minus_interior"][k] = interval(diff[0], diff[1:])
    result["full_kendall_tau_b"] = {
        k: float(kendalltau(v, target, variant="b").statistic) for k, v in scores.items()
    }
    positions = np.array(
        [
            [int(r[k + "_instance_id"].split("/")[1]) for k in ("candidate", "reference")]
            for r in dev
        ]
    )
    result["omit_one_index_fixed_scores"] = {}
    for index in np.unique(positions):
        retained = (positions != index).all(1)
        result["omit_one_index_fixed_scores"][str(index)] = {
            "retained": int(retained.sum()),
            "rho": {
                k: float(spearmanr(v[retained], target[retained]).statistic)
                for k, v in scores.items()
            },
        }
    result["omit_one_character_fixed_scores"] = {}
    for k, x in scores.items():
        rho = [
            float(spearmanr(x[groups != g], target[groups != g]).statistic)
            for g in np.unique(groups)
        ]
        result["omit_one_character_fixed_scores"][k] = [min(rho), max(rho)]
    return result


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
    report["fit_by_fold"] = {
        str(fold): {
            "train_pairs": int((folds != fold).sum()),
            "test_pairs": int((folds == fold).sum()),
            "test_characters": len(set(groups[folds == fold])),
            "observed_grid_polar_projection": v[0].tolist(),
            "bootstrap_percentiles_grid_polar_projection": np.quantile(
                v[1:], [0.025, 0.975], axis=0
            ).tolist(),
            "unique_choices": len(np.unique(v[1:], axis=0)),
        }
        for fold, v in by_fold.items()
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
    sensitivity = score_range(
        dev,
        {
            "production": scores["production_score"],
            "coverage": scores["coverage_aware_score"],
            "asds": scores["spatial_structure_score"],
            "direct": scores["direct"],
            "oof": recorded,
        },
        y,
        groups,
    )
    save_json(RESULTS / "score_range.json", sensitivity)
    save_json(RESULTS / "refit.json", report)
    print(report)


if __name__ == "__main__":
    main()
