"""Summaries for paired, disjoint cross-medium identity galleries."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from onestroke_model.revision.statistics import REPS, paired_means

METHODS = ("iou", "unaligned", "direct", "predicted", "production", "coverage")


def ranking(scores, correct):
    """Probability of outranking a within-gallery impostor and fractional top-one."""
    x = np.asarray(scores, float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or not 0 <= correct < len(x):
        raise ValueError("Expected a finite gallery and one matching reference")
    other = np.delete(x, correct)
    wins = (x[correct] > other) + 0.5 * (x[correct] == other)
    return float(wins.mean()), float(x[correct] == x.max()) / int(np.sum(x == x.max()))


def summarize(rows, *, reps=REPS):
    groups = defaultdict(list)
    for r in rows:
        groups[int(r["dyad"])].append(r)
    blocks = []
    fields = [method + "_" + metric for method in METHODS for metric in ("rank", "first")]
    for i, block in sorted(groups.items()):
        n = len({int(r["query"]) for r in block})
        lookup = {(int(r["query"]), int(r["reference"])): r for r in block}
        if len(block) != n * n or set(lookup) != {(a, b) for a in range(n) for b in range(n)}:
            raise ValueError("Incomplete or duplicated query/gallery matrix")
        record = {"dyad": i, "identities": n, "chance_rank": 0.5, "chance_first": 1 / n}
        for name in METHODS:
            wins = []
            for a in range(n):
                x = [float(lookup[a, b][name]) for b in range(n)]
                wins.append(ranking(x, a))
            record[name + "_rank"], record[name + "_first"] = np.mean(wins, axis=0).tolist()
        blocks.append(record)
    values = {k: [d[k] for d in blocks] for k in fields + ["chance_first", "chance_rank"]}
    differences = [
        (x + "_" + metric, "direct_" + metric)
        for x in METHODS
        if x != "direct"
        for metric in ("rank", "first")
    ]
    differences.extend([("direct_rank", "chance_rank"), ("direct_first", "chance_first")])
    summary = paired_means(values, [d["dyad"] for d in blocks], differences, reps=reps)
    return {
        "dyads": len(blocks),
        "queries": sum(d["identities"] for d in blocks),
        "comparisons": len(rows),
        "blank_parses": sum(
            int(r["query_blank"]) + int(r["reference_blank"])
            for r in rows
            if r["query"] == r["reference"]
        ),
        "statistics": summary,
        "by_dyad": blocks,
    }
