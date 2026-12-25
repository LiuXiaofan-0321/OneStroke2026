"""Validate independent results files and analyse complete blocks separately.

Do not point this at old author returns. It never reconstructs original ratings.
Inputs, individual-level exports and by-respondent reports remain local.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np

from onestroke_model.revision.protocol import (
    BLOCKS,
    CACHE,
    DEV,
    RATERS,
    V3_RATERS,
    V3_VERSION,
    V3_WORK,
    VERSION,
    WORK,
    digest,
    read_csv,
    save_json,
)
from onestroke_model.revision.return_tables import fragment
from onestroke_model.revision.statistics import (
    REPS,
    agreement,
    paired_means,
    paired_spearman,
    within_character,
)


def unique_keys(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError(f"Duplicate JSON field or answer {key}")
        obj[key] = value
    return obj


def parse_response(path, key, fingerprint, *, version=VERSION):
    data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_keys)
    if not isinstance(data, dict) or data.get("kind") != "results":
        raise ValueError(f"Use a results export, not an in-progress backup: {path.name}")
    rater = data.get("rater")
    if (
        version not in (VERSION, V3_VERSION)
        or rater not in (V3_RATERS if version == V3_VERSION else RATERS)
        or data.get("version") != version
        or data.get("fingerprint") != fingerprint
    ):
        raise ValueError("Evaluator, version or frozen design mismatch")
    profile = data.get("profile")
    if (
        not isinstance(profile, dict)
        or profile.get("consent") is not True
        or profile.get("independent") is not True
    ):
        raise ValueError("Consent and independence need confirmation")
    if profile.get("background") not in (
        "teacher",
        "specialist",
        "practitioner",
        "other",
    ) or profile.get("experience") not in ("lt3", "3to9", "10plus"):
        raise ValueError("Missing or invalid background fields")
    table = {r["blind_id"]: r for r in key if r["evaluator_id"] == rater}
    answers = data.get("answers")
    if not isinstance(answers, dict) or not answers or not answers.keys() <= table.keys():
        raise ValueError("Empty export, foreign presentation, or unknown ID")
    rows = []
    for bid, value in answers.items():
        row = table[bid]
        if row["block"] == "C":
            if (
                not isinstance(value, list)
                or len(value) > 3
                or not all(type(v) is int and 1 <= v <= 9 for v in value)
                or len(set(value)) != len(value)
            ):
                raise ValueError(f"Invalid cell set at {bid}")
        elif type(value) is not int or not 1 <= value <= 5:
            raise ValueError(f"Expected an integer from 1 through 5 at {bid}")
        rows.append({**row, "answer": value})
    expected = Counter(row["block"] for row in table.values())
    actual = Counter(row["block"] for row in rows)
    for i, b in enumerate(BLOCKS):
        if actual[b] and any(actual[c] != expected[c] for c in BLOCKS[:i]):
            raise ValueError("A later block cannot precede completion of the previous block")
    info = {
        "sha256": digest(path),
        "received": {b: actual[b] for b in BLOCKS},
        "missing": {b: expected[b] - actual[b] for b in BLOCKS},
        "background": profile["background"],
        "experience": profile["experience"],
    }
    return rater, rows, info


def scalar_block(table, ids, scorebook, block, old, *, reps=REPS):
    pair_ids = sorted({r["pair_id"] for r in table})
    group = [scorebook[p]["char_id"] for p in pair_ids]
    if len(pair_ids) != {"A": 100, "B": 150}[block] or len(set(group)) != 40:
        raise ValueError("Expected the entire prespecified block")
    canonical = {
        (r["pair_id"], r["evaluator_id"]): r["answer"] for r in table if not int(r["is_repeat"])
    }
    if len(canonical) != len(pair_ids) * len(ids):
        raise ValueError("Missing or duplicated canonical presentation")
    y = np.array([[canonical[p, e] for e in ids] for p in pair_ids])
    scores = {
        k: [float(scorebook[p][k]) for p in pair_ids]
        for k in ("asds", "direct", "xfit", "production", "coverage")
    }
    contrasts = [("asds", "direct"), ("xfit", "direct"), ("asds", "coverage")]
    if block == "B":
        scores["original_panel_mean"] = [float(old[p]["human_mean"]) for p in pair_ids]
    stats = {
        "canonical_n": len(pair_ids),
        "character_n": len(set(group)),
        "evaluators": ids,
        "n_evaluators": len(ids),
        "mean_rating_spearman": paired_spearman(scores, y.mean(1), group, contrasts, reps=reps),
        "individual_spearman": {
            e: paired_spearman(scores, y[:, i], group, reps=reps) for i, e in enumerate(ids)
        },
        "icc": agreement(y, group, reps=reps),
        "between_rater": {
            ids[i] + "/" + ids[j]: agreement(y[:, [i, j]], group, repeats=True, reps=reps)
            for i, j in itertools.combinations(range(len(ids)), 2)
        },
        "repeats": {},
    }
    # Keep the frozen primary mean-rating analysis above. These descriptive
    # checks ask about ordering and changes with a different rating panel.
    stats["within_character"] = within_character(scores, y.mean(1), group, contrasts, reps=reps)
    if block == "B":
        original = np.array(scores["original_panel_mean"])
        ratings = {"independent": y.mean(1), "original": original}
        stats["panel_change"] = {
            k: paired_spearman(ratings, scores[k], group, [("independent", "original")], reps=reps)[
                "independent - original"
            ]
            for k in ("asds", "direct", "xfit", "production", "coverage")
        }
        stats["rating_change"] = paired_means(
            {"signed": y.mean(1) - original, "absolute": np.abs(y.mean(1) - original)},
            group,
            reps=reps,
        )
    keep = np.array([int(scorebook[p]["group_disjoint"]) == 1 for p in pair_ids])
    if not keep.all():
        kept_groups = np.array(group)[keep]
        stats["no_shared_render_group"] = {
            "n": int(keep.sum()),
            "characters": len(set(kept_groups)),
            "mean_rating_spearman": paired_spearman(
                {k: np.asarray(v)[keep] for k, v in scores.items()},
                y.mean(1)[keep],
                kept_groups,
                contrasts,
                reps=reps,
            ),
            "icc": agreement(y[keep], kept_groups, reps=reps),
        }
    for e in [*ids, "pooled"]:
        repeat = [
            r for r in table if int(r["is_repeat"]) and (e == "pooled" or r["evaluator_id"] == e)
        ]
        observed = [[canonical[r["pair_id"], r["evaluator_id"]], r["answer"]] for r in repeat]
        stats["repeats"][e] = {
            "n": len(repeat),
            "agreement": agreement(
                observed, [r["char_id"] for r in repeat], repeats=True, reps=reps
            ),
        }
    return stats


def location_block(table, ids, scorebook, *, reps=REPS):
    results = {}
    annotations = {
        e: {row["pair_id"]: set(row["answer"]) for row in table if row["evaluator_id"] == e}
        for e in ids
    }
    for e, cells in annotations.items():
        if len(cells) != 40:
            raise ValueError("Require one localization item per character")
        active = [p for p, v in cells.items() if v]
        values = {}
        for k in ("direct_cell", "xfit_cell", "ink_peak", "share_peak"):
            prediction = {p: int(scorebook[p][k]) for p in active}
            values[k + "_hit"] = [int(prediction[p] in cells[p]) for p in active]
            values[k + "_iou"] = [float(prediction[p] in cells[p]) / len(cells[p]) for p in active]
        proposals = {p: set(map(int, scorebook[p]["ink_extent"].split())) for p in active}
        values["ink_extent_iou"] = [
            len(proposals[p] & cells[p]) / len(proposals[p] | cells[p]) for p in active
        ]
        values["ink_extent_exact"] = [int(proposals[p] == cells[p]) for p in active]
        values["ink_extent_size"] = [len(proposals[p]) for p in active]
        values["marked_size"] = [len(cells[p]) for p in active]
        values["uniform_hit"] = [len(cells[p]) / 9 for p in active]
        results[e] = {
            "items": 40,
            "no_clear_difference": 40 - len(active),
            "marked": len(active),
            "conditional_on_marked": paired_means(
                values,
                active,
                [
                    ("xfit_cell_hit", "direct_cell_hit"),
                    ("share_peak_hit", "ink_peak_hit"),
                    ("share_peak_iou", "ink_peak_iou"),
                    ("ink_extent_iou", "ink_peak_iou"),
                ],
                reps=reps,
            )
            if len(active) >= 2
            else None,
        }
    for a, b in itertools.combinations(ids, 2):
        x, y = annotations[a], annotations[b]
        active = [p for p in x if x[p] or y[p]]
        values = {"jaccard": [len(x[p] & y[p]) / len(x[p] | y[p]) for p in active]}
        results[a + "/" + b] = {
            "both_empty": 40 - len(active),
            "jaccard_either_marked": paired_means(values, active, reps=reps)
            if len(active) >= 2
            else None,
        }
    return results


def analyse(paths, folder, *, reps=REPS):
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    key = read_csv(folder / "coordinator_key.csv")
    if len({r["blind_id"] for r in key}) != len(key) or len(key) != 315 * len(RATERS):
        raise ValueError("Invalid coordinator key")
    score_rows = read_csv(folder / "followup_scores.csv")
    if (
        digest(folder / "followup_scores.csv") != meta["scores_sha256"]
        or digest(folder / "coordinator_key.csv") != meta["key_sha256"]
    ):
        raise ValueError("Files do not match the coordinator manifest")
    scores = {r["pair_id"]: r for r in score_rows}
    if (
        len(scores) != 250
        or len(score_rows) != 250
        or any(scores[r["pair_id"]]["char_id"] != r["char_id"] for r in key)
    ):
        raise ValueError("Inconsistent key and scorebook")
    old = {r["source_pair_id"]: r for r in read_csv(DEV)}
    responses = {}
    ledger = {}
    for path in paths:
        e, rows, info = parse_response(path, key, meta["design_sha256"], version=meta["version"])
        if e in responses:
            raise ValueError(f"Two exports for {e}. Supply one latest file per evaluator.")
        responses[e] = rows
        ledger[e] = info
    report = {
        "version": meta["version"],
        "design_sha256": meta["design_sha256"],
        "n_exports": len(responses),
        "analysis": "Complete blocks only, no imputation, resample characters, raters fixed.",
        "bootstrap_draws": reps,
        "returns": ledger,
        "blocks": {},
    }
    for b in BLOCKS:
        ids = sorted(e for e in ledger if ledger[e]["missing"][b] == 0)
        if not ids:
            report["blocks"][b] = {"status": "No complete return"}
            continue
        table = [r for e in ids for r in responses[e] if r["block"] == b]
        report["blocks"][b] = (
            scalar_block(table, ids, scores, b, old, reps=reps)
            if b != "C"
            else location_block(table, ids, scores, reps=reps)
        )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--coordinator", type=Path)
    p.add_argument("--out", type=Path, default=CACHE / "returns")
    p.add_argument("files", nargs="+", type=Path)
    a = p.parse_args()
    if a.coordinator is None:
        form = json.loads(a.files[0].read_text(encoding="utf-8-sig"))
        key_dir = V3_WORK if form.get("version") == V3_VERSION else WORK
        a.coordinator = key_dir / "coordinator"
    report = analyse(a.files, a.coordinator)
    save_json(a.out / "independent.json", report)
    tex = fragment(report)
    (a.out / "independent_tables.tex").write_text(
        tex or "% No complete block. Do not report a result.\n", encoding="utf-8"
    )
    with (a.out / "independent_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "block",
                "n_pairs",
                "n_raters",
                "statistic",
                "estimate",
                "low",
                "high",
                "valid_bootstraps",
            ]
        )
        for b in ("A", "B"):
            part = report["blocks"][b]
            for metric, v in {
                **part.get("mean_rating_spearman", {}),
                **(part.get("icc") or {}),
                **{
                    "independent_minus_original_rho_" + k: s
                    for k, s in part.get("panel_change", {}).items()
                },
                **{"rating_change_" + k: s for k, s in part.get("rating_change", {}).items()},
            }.items():
                writer.writerow(
                    [
                        b,
                        part["canonical_n"],
                        part["n_evaluators"],
                        metric,
                        v["estimate"],
                        *(v["ci95"] or ["", ""]),
                        v["valid_draws"],
                    ]
                )
    print(
        "Complete independent panels",
        {b: report["blocks"][b].get("n_evaluators", 0) for b in ("A", "B")},
    )
    print(a.out / "independent.json")


if __name__ == "__main__":
    main()
