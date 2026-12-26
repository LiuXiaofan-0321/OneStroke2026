"""Does changing the parser alter the fixed scalar comparison on the 150 rated pairs?

All masks are predictions on characters absent from fitting. The same images,
score weights and human means are used for every head. No follow-up answers
are accessed. A per-fit projection preserves each union. Voting is a separate
nonlinear decoder, so the projection identity is checked before any voting.
"""

from __future__ import annotations

import argparse

import numpy as np

from onestroke_model.revision.common import RESULTS, SEEDS
from onestroke_model.revision.protocol import DEV, read_csv, save_csv, save_json
from onestroke_model.revision.statistics import REPS, paired_spearman

HEADS = ("overlap", "exclusive", "no_endpoint", "no_boundary")


def summarize(rows, *, reps=REPS):
    dev = {r["source_pair_id"]: r for r in read_csv(DEV)}
    baseline = {r["pair_id"]: r for r in read_csv(RESULTS / "crossfit_pairs.csv")}
    seen = {r["pair_id"] for r in rows}
    if len(rows) != 150 or seen != set(dev) or seen != set(baseline):
        raise ValueError("Incomplete or duplicated development-pair comparison")
    target, groups, scores = [], [], {k: [] for k in ("direct", "direct_160", "previous", *HEADS)}
    for r in rows:
        key = r["pair_id"]
        b = baseline[key]
        if str(r["char_id"]) != dev[key]["char_id"] or str(r["char_id"]) != b["char_id"]:
            raise ValueError("Mismatched development identity")
        target.append(float(dev[key]["human_mean"]))
        groups.append(b["char_id"])
        for k in ("direct", "direct_160"):
            scores[k].append(float(b[k]))
        scores["previous"].append(float(b["xfit"]))
        for head in HEADS:
            scores[head].append(float(r[head]))
    return {
        "pairs": len(rows),
        "clusters": len(set(groups)),
        "spearman": paired_spearman(
            scores, target, groups, [("overlap", k) for k in scores if k != "overlap"], reps=reps
        ),
    }


def compute(head):
    from onestroke_model.revision import crossfit_eval as evaluation
    from onestroke_model.revision import scalar

    bank, vote = evaluation.panels(head)
    rows = read_csv(DEV)
    if head == "overlap":
        single, _ = evaluation.panels(evaluation.SINGLE)
        for seed in SEEDS:
            for sid, bits in bank[seed].items():
                if not np.array_equal((bits & 248) != 0, (single[seed][sid] & 248) != 0):
                    raise ValueError("Projection changed a per-seed silhouette")
    scores = {}
    for i, row in enumerate(rows, 1):
        scores[row["source_pair_id"]] = scalar.pair_features(row, vote, detailed=False)["asds"]
        if i % 25 == 0:
            print(head, i, flush=True)
    return scores


def run(jobs):
    if jobs == 1:
        results = [compute(head) for head in HEADS]
    else:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(compute, HEADS))
    rows = []
    for pair in read_csv(DEV):
        key = pair["source_pair_id"]
        values = {k: d[key] for k, d in zip(HEADS, results, strict=True)}
        rows.append({"pair_id": key, "char_id": pair["char_id"], **values})
    stats = summarize(rows)
    save_csv(RESULTS / "head_pairs.csv", rows)
    save_json(RESULTS / "head_scores.json", stats)
    print(stats["spearman"]["overlap - direct"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    run(p.parse_args().jobs)
