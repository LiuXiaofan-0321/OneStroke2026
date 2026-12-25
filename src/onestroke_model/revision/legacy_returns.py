"""Optional author-involvement sensitivity, exclusively from supplied 2026 CSVs.

Regenerate only presentation *identifiers* with the original study function.
No original rating is inferred from the pair averages. Instead, those averages
are checked after a complete, unique set of recorded answers has been loaded.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from onestroke_model.revision.protocol import CACHE, DEV, DIRECT, digest, read_csv, save_json
from onestroke_model.revision.statistics import agreement, paired_spearman

NAMES = ("E01", "E02", "E03")


def key_from_records(dev, supplied=None):
    ids = {r["source_pair_id"] for r in dev}
    if supplied:
        key = read_csv(supplied)
    else:
        from onestroke_model.expert_study_freeze import _make_presentations

        key = _make_presentations(
            [{"pair_id": r["source_pair_id"]} for r in dev], duplicate_fraction=0.10, seed=20260812
        )
    canonical = {}
    repeat = {}
    for row in key:
        pid = row["source_pair_id"]
        flag = str(row["is_repeat"]).lower()
        if flag not in {"true", "false", "1", "0"}:
            raise ValueError("Unrecognized repeat flag")
        dest = repeat if flag in {"true", "1"} else canonical
        if pid in dest or pid not in ids:
            raise ValueError("Bad presentation mapping")
        dest[pid] = row["blinded_pair_id"]
    if (
        set(canonical) != ids
        or len(canonical) != 150
        or len(repeat) != 15
        or len(set(canonical.values()) | set(repeat.values())) != 165
    ):
        raise ValueError("Incomplete or ambiguous old study mapping")
    return canonical, repeat


def read_answers(paths, allowed):
    answers = {}
    for path in paths:
        for row in read_csv(path):
            k = row["evaluator_id"].strip(), row["blinded_pair_id"].strip()
            if k in answers or k[0] not in NAMES or k[1] not in allowed:
                raise ValueError(
                    "Unexpected evaluator, duplicate or unknown ID. Supply the archived presentation key if necessary."
                )
            value = float(row.get("rating", row.get("structural_similarity_rating_1_to_5", "")))
            if value not in (1, 2, 3, 4, 5):
                raise ValueError("Expected integer ratings 1 to 5")
            answers[k] = int(value)
    if len(answers) != 3 * 165:
        raise ValueError("Require the three original returns with all 165 presentations each")
    return answers


def analyse(paths, non_author, supplied_key=None):
    if non_author not in NAMES:
        raise ValueError("Identify the non-author from project records")
    dev = read_csv(DEV)
    ids = [r["source_pair_id"] for r in dev]
    groups = [r["char_id"] for r in dev]
    canonical, repeat = key_from_records(dev, supplied_key)
    answers = read_answers(paths, set(canonical.values()) | set(repeat.values()))
    y = np.array([[answers[e, canonical[pid]] for e in NAMES] for pid in ids])
    if not np.allclose(y.mean(1), [float(r["human_mean"]) for r in dev], rtol=0, atol=1e-12):
        raise ValueError("Per-pair mean mismatch with the archived cohort. Check the original key.")
    direct = {r["source_pair_id"]: float(r["direct_ink_asds_score"]) for r in read_csv(DIRECT)}
    outcomes = {"panel": y.mean(1)}
    for i, e in enumerate(NAMES):
        outcomes[e] = y[:, i]
        outcomes["without_" + e] = np.delete(y, i, axis=1).mean(1)
    systems = {
        "production": [float(r["production_score"]) for r in dev],
        "coverage": [float(r["coverage_aware_score"]) for r in dev],
        "asds": [float(r["spatial_structure_score"]) for r in dev],
        "direct": [direct[pid] for pid in ids],
    }
    repeat_groups = [groups[ids.index(pid)] for pid in repeat]
    repeated = {
        e: [[answers[e, canonical[pid]], answers[e, repeat[pid]]] for pid in repeat] for e in NAMES
    }
    icc = agreement(y, groups)
    pooled = agreement([r for e in NAMES for r in repeated[e]], repeat_groups * 3, repeats=True)
    checks = {
        k: (stat["estimate"] is not None and abs(stat["estimate"] - value) < 0.0005)
        for k, stat, value in [
            ("icc_single", icc["icc_A1"], 0.448),
            ("icc_mean", icc["icc_Ak"], 0.709),
            ("pooled_exact", pooled["exact"], 0.489),
            ("pooled_within_one", pooled["within_one"], 0.933),
            ("pooled_qwk", pooled["qwk"], 0.634),
        ]
    }
    return {
        "source_digests": [digest(p) for p in paths],
        "non_author_as_confirmed": non_author,
        "matches_rounded_public_summary": checks,
        "icc": icc,
        "pooled_repeats": pooled,
        "inter_rater": {
            NAMES[i] + "/" + NAMES[j]: agreement(y[:, [i, j]], groups, repeats=True)
            for i, j in combinations(range(3), 2)
        },
        "non_author_only": paired_spearman(
            systems, outcomes[non_author], groups, [("asds", "direct"), ("asds", "coverage")]
        ),
        "sensitivity": {
            k: paired_spearman(outcomes, x, groups, [(non_author, "panel")])
            for k, x in systems.items()
        },
        "repeat": {
            e: agreement(
                repeated[e],
                repeat_groups,
                repeats=True,
            )
            for e in NAMES
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--non-author", choices=NAMES, required=True)
    p.add_argument("--key", type=Path, help="Optional original expert_rating_pairs.csv")
    p.add_argument("--out", type=Path, default=CACHE / "returns/original_panel.json")
    args = p.parse_args()
    result = analyse(args.files, args.non_author, args.key)
    save_json(args.out, result)
    if not all(result["matches_rounded_public_summary"].values()):
        print(
            "Check differences from archived summary before reporting",
            result["matches_rounded_public_summary"],
        )
    print(args.out)


if __name__ == "__main__":
    main()
