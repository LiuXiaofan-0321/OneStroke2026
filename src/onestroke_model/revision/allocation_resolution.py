"""Compare directional agreement before and after pooling signed cells."""

from __future__ import annotations

import numpy as np

from onestroke_model.revision.statistics import REPS, paired_means

SOURCES = ("prior", "trees", "attributed", "ceiling")


def histogram(values, groups):
    """Six entries per residual pixel, including one for unassigned mass."""
    shares = np.asarray(values, dtype=float)
    labels = np.asarray(groups)
    if (
        shares.ndim != 2
        or shares.shape != (len(labels), 6)
        or not len(shares)
        or labels.ndim != 1
        or not np.issubdtype(labels.dtype, np.integer)
        or np.any(labels < 0)
        or np.any(labels >= 18)
        or np.any(shares < 0)
        or not np.allclose(shares.sum(1), 1, rtol=0, atol=1e-7)
    ):
        raise ValueError("Need unit shares and one signed-cell ID in [0,17] per pixel")
    result = np.zeros((18, 6))
    np.add.at(result, labels, shares)
    return result


def nearest_integer_histogram(mass):
    """Maximize sum of minima with integer bins at fixed row totals.

    Each row is one signed cell. The one-label oracle may use any label
    (or no label) at any pixel of that cell. This is a ceiling only.
    """
    mass = np.asarray(mass, dtype=float)
    if mass.ndim != 2 or mass.shape[1] != 6 or not np.isfinite(mass).all() or (mass < 0).any():
        raise ValueError("Expected nonnegative six-bin masses")
    total = mass.sum(1)
    rounded = np.rint(total).astype(np.int64)
    if not np.allclose(total, rounded, rtol=0, atol=1e-7):
        raise ValueError("Each total must equal the number of pixels in its signed cell")
    out = np.floor(mass).astype(np.int64)
    for row, extra in enumerate(rounded - out.sum(1)):
        order = np.argsort(-(mass[row] - out[row]), kind="stable")
        out[row, order[:extra]] += 1
    if (out.sum(1) != rounded).any():
        raise ValueError("Incorrect rounding budget")
    return out


def measure(truth, estimates, groups):
    target = histogram(truth, groups)
    n = len(truth)
    oracle = nearest_integer_histogram(target)
    records = {
        "ceiling_pixel": float(np.max(truth, axis=1).mean()),
        "ceiling_cell": float(np.minimum(oracle, target).sum() / n),
    }
    for name, p in estimates.items():
        binned = histogram(p, groups)
        records[name + "_pixel"] = float(np.minimum(p, truth).sum() / n)
        records[name + "_cell"] = float(np.minimum(binned, target).sum() / n)
    for name in [*estimates, "ceiling"]:
        if records[name + "_pixel"] > records[name + "_cell"] + 1e-10:
            raise ValueError("Pooling cannot decrease intersection on common support")
    return records


def summary(rows, *, reps=REPS):
    fields = [name + "_" + scale for name in SOURCES for scale in ("pixel", "cell")]
    values = {k: [float(r[k]) for r in rows] for k in fields}
    if any(min(v) < 0 or max(v) > 1 + 1e-10 for v in values.values()):
        raise ValueError("Invalid intersection")
    comparisons = [(k + "_cell", k + "_pixel") for k in SOURCES]
    comparisons.extend([("attributed_" + scale, "trees_" + scale) for scale in ("pixel", "cell")])
    for high, low in comparisons[: len(SOURCES)]:
        if np.any(np.array(values[high]) + 1e-10 < values[low]):
            raise ValueError("Invalid per-pair granularity gap")
    groups = [r["char"] for r in rows]
    return {
        "pairs": len(rows),
        "characters": len(set(groups)),
        "pixels": sum(int(r["pixels"]) for r in rows),
        "crossings": sum(int(r["crossings"]) for r in rows),
        "counts": [sum(int(r[f"n_{j}"]) for r in rows) for j in range(6)],
        "statistics": paired_means(values, groups, comparisons, reps=reps),
    }
