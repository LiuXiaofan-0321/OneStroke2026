"""Paired resampling of character/reference clusters, with re-ranking for ties."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence

import numpy as np

REPS = 10_000
SEED = 20261225


def check(values):
    a = np.asarray(values, dtype=np.float64)
    if a.ndim != 1 or len(a) == 0 or not np.isfinite(a).all():
        raise ValueError("Expected a nonempty vector of finite values")
    return a


def weights(groups, reps=REPS, seed=SEED, batch=256):
    """Integer frequencies for a draw of clusters, applied to every row in a cluster."""
    names, inverse = np.unique(groups, return_inverse=True)
    if len(names) < 2 or reps <= 0:
        raise ValueError("Need at least two clusters and positive replicate count")
    rng = np.random.default_rng(seed)
    for start in range(0, reps, batch):
        n = min(reps - start, batch)
        k = len(names)
        samples = rng.integers(k, size=(n, k)) + k * np.arange(n)[:, None]
        counts = np.bincount(samples.ravel(), minlength=n * k).reshape(n, k)
        yield counts[:, inverse].astype(np.float64)


def ratio(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b != 0)


def interval(point, draws):
    ok = np.isfinite(draws)
    return {
        "estimate": float(point) if np.isfinite(point) else None,
        "ci95": np.quantile(np.asarray(draws)[ok], [0.025, 0.975]).tolist() if ok.any() else None,
        "valid_draws": int(ok.sum()),
    }


def summary(point, draws, contrasts=()):
    result = {k: interval(v, draws[k]) for k, v in point.items()}
    for a, b in contrasts:
        result[f"{a} - {b}"] = interval(point[a] - point[b], draws[a] - draws[b])
    return result


def weighted_rank(values, frequencies):
    """Centred mid-ranks of each row after integer frequency expansion."""
    _, inverse = np.unique(values, return_inverse=True)
    order = np.argsort(inverse)
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(inverse[order]))]
    mass = np.add.reduceat(frequencies[:, order], starts, axis=1)
    centre = mass.cumsum(axis=1) - 0.5 * mass - 0.5 * frequencies.sum(axis=1, keepdims=True)
    return centre[:, inverse]


def weighted_spearman(x, y, w):
    a, b = weighted_rank(x, w), weighted_rank(y, w)
    return ratio(
        (a * b * w).sum(axis=1), np.sqrt((a * a * w).sum(axis=1) * (b * b * w).sum(axis=1))
    )


def paired_spearman(scores: Mapping, y, groups: Sequence, contrasts=(), *, reps=REPS, seed=SEED):
    """All score correlations and paired differences use exactly the same cluster draws."""
    y = check(y)
    values = {k: check(v) for k, v in scores.items()}
    if len(y) != len(groups) or any(len(v) != len(y) for v in values.values()):
        raise ValueError("Cluster, score and outcome vectors must align")
    w = np.ones((1, len(y)))
    point = {k: weighted_spearman(v, y, w)[0] for k, v in values.items()}
    draws = {k: [] for k in values}
    for w in weights(groups, reps, seed):
        yr = weighted_rank(y, w)
        ym = (yr * yr * w).sum(axis=1)
        for k, x in values.items():
            xr = weighted_rank(x, w)
            draws[k].append(
                ratio((yr * xr * w).sum(axis=1), np.sqrt(ym * (xr * xr * w).sum(axis=1)))
            )
    return summary(point, {k: np.concatenate(v) for k, v in draws.items()}, contrasts)


def paired_means(values: Mapping, groups, contrasts=(), *, reps=REPS, seed=SEED):
    """Cluster resampling for row-weighted means, allowing unequal cluster sizes."""
    names = list(values)
    a = np.stack([check(values[k]) for k in names], axis=1)
    if len(groups) != len(a):
        raise ValueError("Cluster count mismatch")
    unique, inverse = np.unique(groups, return_inverse=True)
    sums = np.zeros((len(unique), len(names)))
    np.add.at(sums, inverse, a)
    n = np.bincount(inverse)
    draws = np.vstack([(w @ sums) / (w @ n)[:, None] for w in weights(unique, reps, seed)])
    return summary(
        dict(zip(names, a.mean(axis=0), strict=True)),
        dict(zip(names, draws.T, strict=True)),
        contrasts,
    )


def within_character(scores, y, groups, contrasts=(), *, reps=REPS):
    """Average the concordance of non-tied judgments equally across characters."""
    y = check(y)
    groups = np.asarray(groups)
    valid = []
    per = {k: [] for k in scores}
    pairs = ties = 0
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        all_pairs = list(itertools.combinations(idx, 2))
        strict = [(a, b) if y[a] > y[b] else (b, a) for a, b in all_pairs if y[a] != y[b]]
        pairs += len(strict)
        ties += len(all_pairs) - len(strict)
        if not strict:
            continue
        valid.append(g)
        for k, v in scores.items():
            per[k].append(np.mean([0.5 + 0.5 * np.sign(v[a] - v[b]) for a, b in strict]))
    return {
        "informative_characters": len(valid),
        "comparisons": pairs,
        "tied_judgments": ties,
        "agreement": paired_means(per, valid, contrasts, reps=reps) if len(valid) >= 2 else None,
    }


def weighted_agreement(y, w):
    """ICC(A,1) and ICC(A,k) for complete columns. No rater resampling."""
    n = w.sum(1)
    k = y.shape[1]
    gm = (w @ y.mean(1)) / n
    row = k * ((w @ (y.mean(1) ** 2)) - n * gm**2) / (n - 1)
    column = n * ((w @ y / n[:, None] - gm[:, None]) ** 2).sum(1) / (k - 1)
    total = w @ (y * y).sum(1) - n * k * gm**2
    error = (total - (n - 1) * row - (k - 1) * column) / ((n - 1) * (k - 1))
    single = row + (k - 1) * error + k * (column - error) / n
    average = row + (column - error) / n
    return {"icc_A1": ratio(row - error, single), "icc_Ak": ratio(row - error, average)}


def weighted_repeat(a, b, w):
    # For quadratic weights, the common scale factor cancels in observed/expected.
    n = w.sum(1)
    diff = np.abs(a - b)
    expected = (w @ (a * a + b * b)) / n - 2 * (w @ a) * (w @ b) / (n * n)
    return {
        "qwk": 1 - ratio((w @ (diff * diff)) / n, expected),
        "mad": (w @ diff) / n,
        "exact": (w @ (diff == 0)) / n,
        "within_one": (w @ (diff <= 1)) / n,
    }


def agreement(y, groups, *, repeats=False, reps=REPS):
    y = np.asarray(y, dtype=float)
    if y.ndim != 2 or y.shape[0] != len(groups) or not np.isfinite(y).all():
        raise ValueError("Require a complete pair-by-rater matrix")
    if y.shape[1] < 2 or len(set(groups)) < 2:
        return None
    if repeats and y.shape[1] != 2:
        raise ValueError("Each repeat must have a canonical mate")

    def metric(w):
        return weighted_repeat(y[:, 0], y[:, 1], w) if repeats else weighted_agreement(y, w)

    point = metric(np.ones((1, len(y))))
    draws = [metric(w) for w in weights(groups, reps)]
    return {k: interval(v[0], np.concatenate([d[k] for d in draws])) for k, v in point.items()}
