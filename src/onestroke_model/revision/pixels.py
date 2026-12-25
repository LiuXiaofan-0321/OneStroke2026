"""Pixel-pooled scores and paired bootstrap intervals from sufficient counts."""

from __future__ import annotations

import numpy as np

from onestroke_model.revision.statistics import REPS, interval, ratio, weights


def counts(pred, target, *, valid=None, endpoint=True):
    """Overlapping family masks in HWC order, optional sixth endpoint field."""
    p, y = np.asarray(pred, bool), np.asarray(target, bool)
    if p.shape[:2] != y.shape[:2] or p.ndim != 3 or y.ndim != 3 or min(p.shape[2], y.shape[2]) < 5:
        raise ValueError("Require same-size family masks")
    if valid is not None:
        p = p & valid[..., None]
        y = y & valid[..., None]
    output = {}

    def add(name, a, b):
        output[f"{name}_pred"] = int(np.count_nonzero(a))
        output[f"{name}_true"] = int(np.count_nonzero(b))
        output[f"{name}_tp"] = int(np.count_nonzero(a & b))

    for c in range(5):
        add(f"d{c + 1}", p[..., c], y[..., c])
    if endpoint:
        add("end", p[..., 5], y[..., 5])
    a = p[..., :5].sum(-1)
    b = y[..., :5].sum(-1)
    add("ink", a > 0, b > 0)
    add("overlap", a >= 2, b >= 2)
    exact = (p[..., :5] == y[..., :5]).all(-1)
    output["exact_overlap"] = int(np.count_nonzero(exact & (b >= 2)))
    output["exact_singleton"] = int(np.count_nonzero(exact & (b == 1)))
    return output


def metrics(total):
    """Input is a mapping from count names to [draw, seed] matrices."""
    dice = {}
    for k in total:
        if k.endswith("_tp"):
            name = k[:-3]
            dice[name] = ratio(2 * total[k], total[name + "_true"] + total[name + "_pred"])
    dice["macro"] = np.mean([dice[f"d{i}"] for i in range(1, 6)], axis=0)
    dice["overlap_precision"] = ratio(total["overlap_tp"], total["overlap_pred"])
    dice["overlap_recall"] = ratio(total["overlap_tp"], total["overlap_true"])
    dice["overlap_fraction"] = ratio(total["overlap_true"], total["ink_true"])
    dice["exact_overlap"] = ratio(total["exact_overlap"], total["overlap_true"])
    dice["exact_singleton"] = ratio(
        total["exact_singleton"], total["ink_true"] - total["overlap_true"]
    )
    return dice


def pooled(rows, *, reps=REPS, fields=None):
    """Rows are count dicts with 'cluster' and 'seed'. No independent pixel tests."""
    names = list(
        fields or (k for k in rows[0] if k not in {"cluster", "seed", "sample_id", "variant"})
    )
    labels = sorted({r["cluster"] for r in rows})
    seeds = sorted({r["seed"] for r in rows})
    shape = (len(labels), len(seeds))
    sufficient = np.zeros((*shape, len(names)))
    ng = np.zeros(shape, dtype=int)
    group_index = {k: i for i, k in enumerate(labels)}
    for r in rows:
        ix = group_index[r["cluster"]], seeds.index(r["seed"])
        ng[ix] += 1
        sufficient[ix] += np.array([int(r[f]) for f in names])
    if not ng.all() or np.any(ng != ng[:, :1]):
        raise ValueError("Every seed must cover the same clusters and rows")

    def apply(w):
        totals = (w @ sufficient.reshape(len(labels), -1)).reshape(len(w), len(seeds), -1)
        return metrics({k: totals[..., i] for i, k in enumerate(names)})

    point = apply(np.ones((1, len(labels))))
    draws = {k: [] for k in point}
    for w in weights(labels, reps):
        for k, values in apply(w).items():
            draws[k].append(values.mean(1))
    by_seed = {k: [float(x) if np.isfinite(x) else None for x in v[0]] for k, v in point.items()}
    draws = {k: np.concatenate(values) for k, values in draws.items()}
    result = {k: interval(point[k].mean(), v) for k, v in draws.items()}
    return {
        "n": int(ng[:, 0].sum()),
        "clusters": len(labels),
        "seeds": seeds,
        "estimates": result,
        "per_seed": by_seed,
    }, draws


def ablation(rows, reference="overlap", *, reps=REPS):
    by_variant = {
        k: [r for r in rows if r["variant"] == k] for k in sorted({r["variant"] for r in rows})
    }
    summaries = {}
    draws = {}
    for name, block in by_variant.items():

        def identity(r):
            return (r["sample_id"], r["cluster"], r["seed"])

        keys = {identity(r) for r in block}
        if len(keys) != len(block) or keys != {identity(r) for r in by_variant[reference]}:
            raise ValueError("Ablations must be paired across every glyph and seed")
        summaries[name], draws[name] = pooled(block, reps=reps)
    contrasts = {}
    for name in by_variant:
        if name == reference:
            continue
        row = {}
        for metric in ("macro", "overlap", "exact_overlap", "exact_singleton", "ink", "end"):
            if metric not in draws[name]:
                continue
            diff = draws[reference][metric] - draws[name][metric]
            point = (
                summaries[reference]["estimates"][metric]["estimate"]
                - summaries[name]["estimates"][metric]["estimate"]
            )
            row[metric] = interval(point, diff)
        contrasts[reference + " - " + name] = row
    return {"variants": summaries, "contrasts": contrasts}
