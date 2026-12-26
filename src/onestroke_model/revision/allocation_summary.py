"""Summarize paired attribution with all three seeds kept together per character."""

from __future__ import annotations

import numpy as np

from onestroke_model.revision.common import SEEDS
from onestroke_model.revision.statistics import REPS, interval, ratio, weights


def summarize(rows, *, reps=REPS):
    variants = sorted({r["variant"] for r in rows})
    expected = None
    support = {}
    estimates = {}
    draws = {}
    for name in variants:
        block = [r for r in rows if r["variant"] == name]
        indexed = {(r["candidate"], r["reference"], int(r["seed"])) for r in block}
        if not expected:
            expected = indexed
        if indexed != expected or len(indexed) != len(block):
            raise ValueError("Unpaired attribution observations")
        for r in block:
            key = r["candidate"], r["reference"]
            n = int(r["pixels"]), int(r["crossings"]), r["char"]
            if support.setdefault(key, n) != n:
                raise ValueError("Each method and seed must receive the same support")
        if {int(r["seed"]) for r in block} != set(SEEDS) or len(block) != len(support) * len(SEEDS):
            raise ValueError("Incomplete seed coverage")
        labels, idx = np.unique([r["char"] for r in block], return_inverse=True)
        names = ("visible", "full", "primary", "pixels", "shared", "crossings", "shared_crossings")
        unit = np.zeros((len(labels), len(names) + 1))
        for r, j in zip(block, idx, strict=True):
            unit[j] += [1, *[float(r[k]) for k in names]]

        def compute(w, totals=unit):
            n, vis, full, primary, px, share, cross, common = (w @ totals).T
            return {
                "visible": vis / n,
                "full": full / n,
                "primary": primary / n,
                "pixel_agreement": share / px,
                "crossing_agreement": ratio(common, cross),
            }

        point = compute(np.ones((1, len(labels))))
        batches = [compute(w) for w in weights(labels, reps)]
        draws[name] = {k: np.concatenate([b[k] for b in batches]) for k in point}
        estimates[name] = {k: interval(v[0], draws[name][k]) for k, v in point.items()}
    contrasts = {}
    for name in variants:
        if name == "overlap":
            continue
        contrasts["overlap - " + name] = {
            k: interval(
                estimates["overlap"][k]["estimate"] - estimates[name][k]["estimate"],
                draws["overlap"][k] - v,
            )
            for k, v in draws[name].items()
        }
    return {
        "pairs": len(support),
        "pixels": sum(n[0] for n in support.values()),
        "crossings": sum(n[1] for n in support.values()),
        "pairs_with_crossings": sum(n[1] > 0 for n in support.values()),
        "variants": estimates,
        "contrasts": contrasts,
    }
