"""Image-free paired transfer estimates, using only the released tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from onestroke_model.revision.common import RESULTS
from onestroke_model.revision.pixels import ablation
from onestroke_model.revision.protocol import read_csv, save_csv, save_json
from onestroke_model.revision.statistics import REPS, SEED, paired_means

SIZES = {"project": (120, 120), "w": (729, 728), "k": (937, 936)}
VIEWS = ("tone", "pooled", "adaptive", "completed_views")
TARGET = "completed_views"
SUMMARY = RESULTS / "transfer_followup.json"
PIXELS = RESULTS / "normalized_counts.csv"
DECISIONS = RESULTS / "normalized_votes.csv"


def index(rows):
    items = {r["sample_id"]: r for r in rows}
    if len(items) != len(rows):
        raise ValueError("Duplicate edit")
    return items


def distribution(r, prefix):
    p = np.array([float(r[prefix + str(i)]) for i in range(1, 6)])
    if not np.isfinite(p).all() or min(p) < 0 or abs(p.sum() - 1) > 1e-7:
        raise ValueError("Invalid evidence distribution")
    return p


def decisions(row):
    # Geometric mean needs no calibration or threshold on external cases.
    p = distribution(row, "p")

    def label(v):
        return int(np.argmax(v) + 1)

    output = {k: int(row[k]) for k in (*VIEWS, "soft", "svm")}
    if output["soft"] != label(p) or any(v not in range(6) for v in output.values()):
        raise ValueError("Inconsistent class prediction")
    for name in ("svm", "geometry", "shape"):
        q = distribution(row, name + "_")
        output[name + "_soft"] = label(q)
        output[name + "_fusion"] = label(p * q)
    for name in ("raw", "tone"):
        native = distribution(row, name + "_p")
        output[name + "_soft"] = label(native)
        output[name + "_shape_fusion"] = label(native * distribution(row, "shape_"))
    return output


def summarize(edits, *, reps=REPS):
    methods = [k for k in edits[0] if k not in ("sample_id", "cluster", "family", "empty_records")]
    y = np.array([int(r["family"]) for r in edits])
    hits = {k: np.array([int(r[k]) for r in edits]) == y for k in methods}
    contrasts = [("shape_fusion", k) for k in methods if k != "shape_fusion"]
    contrasts.extend(
        (k, b) for k in ("soft", "completed_views", "shape_soft") for b in ("frozen", "svm")
    )
    contrasts.extend([("soft", "raw_soft"), ("tone_soft", "raw_soft"), ("tone_soft", "frozen")])
    groups = [r["cluster"] for r in edits]
    return {
        "eligible": len(edits),
        "clusters": len(set(groups)),
        "correct": {k: int(v.sum()) for k, v in hits.items()},
        "accuracy": paired_means(hits, groups, contrasts, reps=reps),
        "changes": {
            f"{a} - {b}": {
                "gained": int((hits[a] & ~hits[b]).sum()),
                "lost": int((hits[b] & ~hits[a]).sum()),
            }
            for a, b in contrasts
        },
        "by_family": {
            str(j): {
                "n": int((y == j).sum()),
                "correct": {k: int(v[y == j].sum()) for k, v in hits.items()},
            }
            for j in range(1, 6)
        },
    }


def from_tables(counts, votes, *, reps=REPS):
    expected = set()
    report = {"replicates": reps, "seed": SEED, "domains": {}}
    by_id = index(votes)
    for d, (n, m) in SIZES.items():
        baseline = read_csv(RESULTS / f"support_counts_{d}.csv")
        source = index([r for r in baseline if r["variant"] == "frozen"])
        new = [r for r in counts if r["sample_id"] in source]
        if (
            len(source) != n
            or len(new) != n * len(VIEWS)
            or {(r["sample_id"], r["variant"]) for r in new}
            != {(i, k) for i in source for k in VIEWS}
        ):
            raise ValueError("Missing images or repeated views")
        expected.update(source)
        all_counts = baseline + new
        for r in all_counts:
            original = source[r["sample_id"]]
            for k in r:
                if (k in ("cluster", "seed", "empty_records") or k.endswith("_true")) and r[
                    k
                ] != original[k]:
                    raise ValueError("Target, seed or cluster changed")
        archived = index(read_csv(RESULTS / f"removal_{d}.csv"))
        edits = read_csv(RESULTS / f"support_edits_{d}.csv")
        if len(edits) != m or index(edits).keys() != archived.keys():
            raise ValueError("Different cases from the original B2 comparison")
        combined = []
        for r in edits:
            uid = r["sample_id"]
            row = by_id[uid]
            if any(r[k] != row[k] for k in ("cluster", "empty_records")):
                raise ValueError("Mismatched cohort")
            if (
                row["svm"] != archived[uid]["extra_svm_label"]
                or r["family"] != archived[uid]["family"]
            ):
                raise ValueError("Different reference label or shape comparator")
            combined.append({**r, **decisions(row)})
        for clean in [False, True] if d == "k" else [False]:
            take = [r for r in combined if not clean or not int(r["empty_records"])]
            rows = [
                {k: v for k, v in r.items() if k != "empty_records"}
                for r in all_counts
                if not clean or not int(r["empty_records"])
            ]
            items = ablation(rows, reference=TARGET, reps=reps)
            domain = d + "_without_empty" if clean else d
            if clean and (len(take) != 438 or items["variants"][TARGET]["n"] != 439):
                raise ValueError("Incorrect complete-annotation subset")
            report["domains"][domain] = {"parsing": items, "deletions": summarize(take, reps=reps)}
    if (
        len(by_id) != sum(m for n, m in SIZES.values())
        or {r["sample_id"] for r in counts} != expected
    ):
        raise ValueError("Unexpected additional images")
    return report


def assemble(folder, shape_path):
    counts = []
    votes = []
    shapes = index(read_csv(shape_path))
    for d in SIZES:
        counts.extend(read_csv(folder / f"views_{d}.csv"))
        for r in read_csv(folder / f"votes_{d}.csv"):
            votes.append({**r, **shapes[r["sample_id"]]})
    if index(votes).keys() != shapes.keys():
        raise ValueError("Different shape and parser cohorts")
    result = from_tables(counts, votes)
    save_csv(PIXELS, counts)
    save_csv(DECISIONS, votes)
    save_json(SUMMARY, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--views", type=Path)
    p.add_argument("--shape", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.check:
        from onestroke_model.revision.verify import compare_nested

        compare_nested(
            from_tables(read_csv(PIXELS), read_csv(DECISIONS)),
            json.loads(SUMMARY.read_text(encoding="utf8")),
        )
        print("Transfer comparisons reproduced")
    elif args.views and args.shape:
        assemble(args.views, args.shape)
    else:
        p.error("Provide --views and --shape or use --check")
