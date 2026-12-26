"""Two descriptive checks on the completed, fixed CUDA comparisons.

Rebuild from table rows only. No model, rating sheet or image is loaded.
See paper/revision/RTX5080.md for denominators and timing.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from onestroke_model.revision.common import RESULTS, SEEDS
from onestroke_model.revision.protocol import read_csv, save_json
from onestroke_model.revision.statistics import REPS, SEED, interval, paired_means, ratio, weights

OUTPUT = RESULTS / "paired_diagnostics.json"
CONTROLS = ("svm", "local", "orientation")


def split_allocation(rows, *, reps=REPS):
    """Decompose recovered mass per *all* changed pixels with common draws."""
    variants = sorted({r["variant"] for r in rows})
    if "overlap" not in variants or len(variants) < 2:
        raise ValueError("Need a matched reference and at least one comparison")
    labels = sorted({r["char"] for r in rows})
    index = {c: i for i, c in enumerate(labels)}
    support = {}
    seen = set()
    # Shared area, crossing area, recovered mass at crossings and elsewhere.
    unit = np.zeros((len(labels), len(variants), 4))
    for r in rows:
        pair = (r["candidate"], r["reference"])
        key = (pair, int(r["seed"]), r["variant"])
        if key in seen:
            raise ValueError("Duplicate allocation")
        seen.add(key)
        n, k = int(r["pixels"]), int(r["crossings"])
        a = float(r["shared_crossings"])
        b = float(r["shared"]) - a
        if not (0 < n and 0 <= k <= n and 0 <= a <= k and -1e-8 <= b <= n - k + 1e-8):
            raise ValueError("Impossible recovery")
        values = (r["char"], n, k)
        if support.setdefault(pair, values) != values:
            raise ValueError("Unmatched changed or crossing pixels")
        unit[index[r["char"]], variants.index(r["variant"])] += (n, k, a, b)
    if seen != {(p, s, v) for p in support for s in SEEDS for v in variants}:
        raise ValueError("Incomplete matched seeds or methods")

    def evaluate(w):
        totals = (w @ unit.reshape(len(labels), -1)).reshape(len(w), len(variants), 4)
        n, k, a, b = np.moveaxis(totals, 2, 0)
        base = variants.index("overlap")
        parts = {
            "crossing_share": (k / n)[:, base],
        }
        for i, v in enumerate(variants):
            parts[f"{v} outside"] = ratio(b[:, i], n[:, i] - k[:, i])
            if i == base:
                continue
            dx = a[:, base] - a[:, i]
            dy = b[:, base] - b[:, i]
            name = f"overlap - {v}"
            parts[f"{name} at crossings"] = ratio(dx, k[:, i])
            parts[f"{name} outside"] = ratio(dy, n[:, i] - k[:, i])
            parts[f"{name} crossing contribution"] = dx / n[:, i]
            parts[f"{name} outside contribution"] = dy / n[:, i]
            parts[f"{name} overall"] = (dx + dy) / n[:, i]
        return parts

    point = evaluate(np.ones((1, len(labels))))
    draws = [evaluate(w) for w in weights(labels, reps)]
    return {k: interval(v[0], np.concatenate([d[k] for d in draws])) for k, v in point.items()}


def indexed(rows):
    table = {r["sample_id"]: r for r in rows}
    if len(table) != len(rows) or not table:
        raise ValueError("Duplicate or absent sample IDs")
    return table


def compare_edits(edits, controls, *, reps=REPS):
    """Compare decisions without treating the original and GPU fits as interchangeable."""
    observed, baseline = indexed(edits), indexed(controls)
    if observed.keys() != baseline.keys():
        raise ValueError("Different deletion sets")
    saved_changes = 0
    methods = ("frozen", "completed", *CONTROLS)
    hits = {k: [] for k in methods}
    groups = []
    for key in sorted(observed):
        r, b = observed[key], baseline[key]
        if any(r[k] != b[k] for k in ("family", "cluster", "empty_records")):
            raise ValueError("Unpaired deletion or cluster")
        family = int(r["family"])
        if family not in range(1, 6) or r["frozen"] != r["restricted"]:
            raise ValueError("Inconsistent frozen prediction")
        groups.append(r["cluster"])
        for name in ("frozen", "completed"):
            label = int(r[name])
            if label not in range(6):
                raise ValueError("Invalid predicted family")
            hits[name].append(int(label == family))
        for name in CONTROLS:
            hit = int(b["extra_" + name])
            if hit not in (0, 1):
                raise ValueError("Invalid direct-ink outcome")
            hits[name].append(hit)
        saved_changes += int(b["extra_attributed"]) != hits["frozen"][-1]
    pairs = [(v, k) for v in ("frozen", "completed") for k in CONTROLS]
    pairs.append(("completed", "frozen"))
    values = {k: np.array(x) for k, x in hits.items()}
    return {
        "edits": len(groups),
        "clusters": len(set(groups)),
        "frozen_hit_disagreements_with_context_table": saved_changes,
        "correct": {k: sum(x) for k, x in hits.items()},
        "discordant": {
            f"{a} - {b}": {
                "gained": int((values[a] > values[b]).sum()),
                "lost": int((values[a] < values[b]).sum()),
            }
            for a, b in pairs
        },
        "accuracy": paired_means(values, groups, pairs, reps=reps),
    }


def build():
    allocation = split_allocation(read_csv(RESULTS / "heldout_allocations.csv"))
    held = json.loads((RESULTS / "heldout_allocations.json").read_text(encoding="utf-8"))
    for pair, metrics in held["contrasts"].items():
        for label, name in (("at crossings", "crossing_agreement"), ("overall", "pixel_agreement")):
            for field in ("estimate", "ci95"):
                np.testing.assert_allclose(
                    allocation[f"{pair} {label}"][field], metrics[name][field], atol=1e-10, rtol=0
                )
    deletion = {}
    for d in ("project", "w", "k"):
        rows = read_csv(RESULTS / f"support_edits_{d}.csv")
        controls = read_csv(RESULTS / f"context_{d}.csv")
        deletion[d] = compare_edits(rows, controls)
        if d == "k":
            deletion["k_without_empty"] = compare_edits(
                [r for r in rows if not int(r["empty_records"])],
                [r for r in controls if not int(r["empty_records"])],
            )
    return {"replicates": REPS, "seed": SEED, "allocation": allocation, "deletions": deletion}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    if p.parse_args().check:
        from onestroke_model.revision.verify import compare_nested

        compare_nested(build(), json.loads(OUTPUT.read_text(encoding="utf-8")))
        print("Paired diagnostics OK")
    else:
        save_json(OUTPUT, build())
