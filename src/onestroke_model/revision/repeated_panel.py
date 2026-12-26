"""Score newly returned CSVs for the original 150 comparisons, separately.

The CSV layout establishes the presentation key only. Recruitment, blinding
and consent require separate records. Never release responses or profiles.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from onestroke_model.expert_study_freeze import _evaluator_order, _make_presentations
from onestroke_model.revision.common import RESULTS
from onestroke_model.revision.legacy_returns import NAMES, ORIGINAL_VERSION
from onestroke_model.revision.protocol import CACHE, DEV, read_csv, save_json
from onestroke_model.revision.render_groups import retained_pairs
from onestroke_model.revision.returns import scalar_block
from onestroke_model.revision.statistics import REPS, SEED, paired_spearman, within_character

RATING = "structural_similarity_rating_1_to_5"
PRESENTATION_SEED = 20260812


def read_deck(path, deck, targets):
    """Check the issued order and every join, then retain only analytical fields."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        required = {"evaluator_id", "presentation_order", "blinded_pair_id", "target_char", RATING}
        if len(set(fields)) != len(fields) or not required.issubset(fields):
            raise ValueError("Missing or duplicated CSV fields")
        rows = list(reader)
    if len(rows) != len(deck) or not rows:
        raise ValueError("Incomplete return")
    code = rows[0]["evaluator_id"]
    if code not in NAMES:
        raise ValueError("Unrecognized questionnaire")
    order = _evaluator_order(deck, code, seed=PRESENTATION_SEED)
    rows.sort(key=lambda r: int(r["presentation_order"]))
    answers = []
    seen = set()
    for i, (row, key) in enumerate(zip(rows, order, strict=True), 1):
        pid = key["source_pair_id"]
        if (
            None in row
            or row["evaluator_id"] != code
            or int(row["presentation_order"]) != i
            or row["blinded_pair_id"] != key["blinded_pair_id"]
            or row["target_char"] != targets[pid]["target_char"]
            or row.get("study_version", "") not in ("", ORIGINAL_VERSION)
        ):
            raise ValueError("Unexpected respondent, version, presentation or target")
        if "consent_confirmed" in row and row["consent_confirmed"].strip().lower() not in {
            "true",
            "1",
            "yes",
        }:
            raise ValueError("Consent field not confirmed")
        if row[RATING] not in {"1", "2", "3", "4", "5"}:
            raise ValueError("Expected a rating from 1 to 5")
        answers.append(
            {
                "evaluator_id": code,
                "pair_id": pid,
                "char_id": targets[pid]["char_id"],
                "is_repeat": int(pid in seen),
                "key_repeat": int(key["is_repeat"]),
                "answer": int(row[RATING]),
            }
        )
        seen.add(pid)
    return code, answers


def response_audit(rows, names):
    """Compare vectors by blind key and presentation, never by CSV row number."""
    decks = {}
    for name in names:
        block = [r for r in rows if r["evaluator_id"] == name]
        keyed = {(r["pair_id"], r["key_repeat"]): r["answer"] for r in block}
        if not keyed or len(keyed) != len(block):
            raise ValueError("Repeated or missing presentation key")
        decks[name] = keyed
    keys = sorted(decks[names[0]])
    if any(sorted(deck) != keys for deck in decks.values()):
        raise ValueError("Mismatched presentations")
    matrix = np.array([[decks[e][key] for e in names] for key in keys])
    _, indices = np.unique(matrix, axis=1, return_index=True)
    repeats = {pid for pid, flag in keys if flag}
    one = np.array([pid not in repeats for pid, _ in keys])
    ties = np.ptp(matrix, axis=1) == 0
    stats = {
        "distinct_response_vectors": len(indices),
        "complete_agreement": int(ties.sum()),
        "presented_once": int(one.sum()),
        "complete_agreement_presented_once": int(ties[one].sum()),
        "pairwise_mismatches_sorted": sorted(
            int(np.count_nonzero(matrix[:, i] != matrix[:, j]))
            for i in range(len(names))
            for j in range(i)
        ),
    }
    return stats, np.sort(indices)


def summarize(paths, *, include_cuda=True, reps=REPS):
    dev = read_csv(DEV)
    old = {r["source_pair_id"]: r for r in dev}
    deck = _make_presentations(
        [{"pair_id": p} for p in old], duplicate_fraction=0.10, seed=PRESENTATION_SEED
    )
    if len(dev) != len(old) or len(old) != 150 or len(deck) != 165:
        raise ValueError("Expected the archived 150-pair questionnaire")
    tables = {}
    for path in paths:
        code, answers = read_deck(path, deck, old)
        if code in tables:
            raise ValueError("Duplicate questionnaire")
        tables[code] = answers
    if set(tables) != set(NAMES):
        raise ValueError("Expected three complete questionnaires")
    rows = [row for name in NAMES for row in tables[name]]
    source = read_csv(RESULTS / "crossfit_pairs.csv")
    matched = retained_pairs(read_csv(RESULTS / "development_ablations.csv"))
    book = {r["pair_id"]: {**r, "group_disjoint": int(r["pair_id"] in matched)} for r in source}
    if (
        set(book) != set(old)
        or len(source) != len(book)
        or len(matched) != 117
        or any(old[p]["char_id"] != r["char_id"] for p, r in book.items())
    ):
        raise ValueError("Inconsistent scorebook")
    ids = sorted(old)
    group = [old[p]["char_id"] for p in ids]
    historical = np.array([float(old[p]["human_mean"]) for p in ids])

    def ratings(field):
        entries = {(r["pair_id"], r["evaluator_id"]): r["answer"] for r in rows if not r[field]}
        if len(entries) != len(ids) * len(NAMES):
            raise ValueError("Non-unique canonical observations")
        return np.array([[entries[p, e] for e in NAMES] for p in ids])

    first = ratings("is_repeat")
    keyed = ratings("key_repeat")
    audit, indices = response_audit(rows, NAMES)
    audit["first_unanimous"] = int(np.sum(np.ptp(first, axis=1) == 0))
    audit["first_frequencies_1_to_5"] = np.bincount(first.ravel(), minlength=6)[1:].tolist()
    # Recover both ICC points from unordered sufficient statistics, without
    # disclosing which pair, reader or character received any rating.
    audit["item_sum_histogram"] = np.bincount(first.sum(1), minlength=16).tolist()
    audit["sum_of_squared_rater_totals"] = int((first.sum(0) ** 2).sum())
    repeat_table = np.zeros((5, 5), dtype=int)
    by_pair = {p: i for i, p in enumerate(ids)}
    for j, code in enumerate(NAMES):
        for row in tables[code]:
            if row["is_repeat"]:
                i = by_pair[row["pair_id"]]
                repeat_table[first[i, j] - 1, row["answer"] - 1] += 1
    audit["first_by_second"] = repeat_table.tolist()
    audit["changed_means_first"] = int(np.sum(np.abs(first.mean(1) - historical) > 1e-10))
    audit["changed_means_keyed"] = int(np.sum(np.abs(keyed.mean(1) - historical) > 1e-10))
    if np.allclose(keyed.mean(1), historical, rtol=0, atol=1e-10):
        raise ValueError("Possible reuse of the archived ratings. Verify provenance separately.")
    # Reuse the scalar analysis on identical pairs without claiming this was
    # the newer HTML instrument or that any reader was independently recruited.
    result = scalar_block(rows, list(NAMES), book, "B", old, reps=reps)
    keyed_result = scalar_block(
        [{**r, "is_repeat": r["key_repeat"]} for r in rows], list(NAMES), book, "B", old, reps=reps
    )
    result["between_reader_qwk_sorted"] = sorted(
        v["qwk"]["estimate"]
        for v in result["between_rater"].values()
        if v["qwk"]["estimate"] is not None
    )
    result["individual_repeat_sorted_per_metric"] = {
        k: sorted(
            item["agreement"][k]["estimate"]
            for code, item in result["repeats"].items()
            if code != "pooled" and item["agreement"][k]["estimate"] is not None
        )
        for k in ("qwk", "exact", "within_one")
    }
    for field in ("evaluators", "individual_spearman", "between_rater"):
        result.pop(field)
    pooled = result.pop("repeats")["pooled"]
    result["retest"] = pooled
    scores = {k: [float(book[p][k]) for p in ids] for k in ("asds", "direct", "xfit")}
    contrasts = [("asds", "direct"), ("xfit", "direct")]
    if include_cuda:
        estimates = read_csv(RESULTS / "head_pairs.csv")
        lookup = {r["pair_id"]: r for r in estimates}
        if (
            len(estimates) != len(ids)
            or set(lookup) != set(old)
            or any(lookup[p]["char_id"] != old[p]["char_id"] for p in ids)
        ):
            raise ValueError("CUDA comparison on different cases")
        for k in ("overlap", "exclusive", "no_boundary", "no_endpoint"):
            scores[k] = [float(lookup[p][k]) for p in ids]
            contrasts.append((k, "direct"))
        contrasts.extend([("overlap", k) for k in ("exclusive", "no_endpoint", "no_boundary")])

    def correlations(y):
        return paired_spearman(scores, y, group, contrasts, reps=reps)

    retained = np.array([p in matched for p in ids])
    subset = paired_spearman(
        {k: np.array(v)[retained] for k, v in scores.items()},
        first.mean(1)[retained],
        np.array(group)[retained],
        contrasts,
        reps=reps,
    )
    per_reader = [correlations(first[:, i]) for i in range(first.shape[1])]
    summary = {
        k: sorted(r[k]["estimate"] for r in per_reader if r[k]["estimate"] is not None)
        for k in scores
    }
    return {
        "replicates": reps,
        "seed": SEED,
        "presentations": len(rows),
        "response_audit": audit,
        "repeat_first": sum(r["key_repeat"] and not r["is_repeat"] for r in rows),
        "repeat_characters": len({r["char_id"] for r in rows if r["is_repeat"]}),
        "first_presentation": result,
        "individual_rho_sorted_per_method": summary,
        "score_comparisons": correlations(first.mean(1)),
        "within_character": within_character(scores, first.mean(1), group, contrasts, reps=reps),
        "disjoint_score_comparisons": subset,
        "legacy_key_sensitivity": {
            "icc": keyed_result["icc"],
            "panel_change": keyed_result["panel_change"],
            "rating_change": keyed_result["rating_change"],
            "original_panel_mean": keyed_result["mean_rating_spearman"]["original_panel_mean"],
            "score_comparisons": correlations(keyed.mean(1)),
        },
        "median_sensitivity": correlations(np.median(first, axis=1)),
        "one_per_distinct_response_vector": correlations(first[:, indices].mean(1)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("returns", type=Path, nargs=3)
    parser.add_argument("--archived-scores-only", action="store_true")
    args = parser.parse_args()
    result = summarize(args.returns, include_cuda=not args.archived_scores_only)
    suffix = "archived_scores" if args.archived_scores_only else "with_cuda"
    output = CACHE / "repeated_panel" / f"{suffix}.json"
    save_json(output, result)
    if result["response_audit"]["distinct_response_vectors"] != len(NAMES):
        print("Identical complete vectors detected. Verify provenance before interpreting ICC.")
    print(output)


if __name__ == "__main__":
    main()
