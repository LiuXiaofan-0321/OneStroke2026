"""Restricted-input, aggregate-only reanalysis of the original development panel.

Run with the three byte-preserved CSVs and the study lead's non-author code.
The default output excludes IDs, item-level answers, comments and profiles.
The bootstrap resamples characters, never readers. See paper/revision/DESIGN.md.
"""

from __future__ import annotations

import argparse
import re
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from onestroke_model.expert_validation import icc_2_1_and_2_k
from onestroke_model.revision.common import RESULTS
from onestroke_model.revision.legacy_returns import NAMES, validated_panel
from onestroke_model.revision.protocol import CACHE, DIRECT, digest, read_csv, save_json
from onestroke_model.revision.refit import predict_oof, refit_spearman
from onestroke_model.revision.render_groups import retained_pairs
from onestroke_model.revision.statistics import (
    REPS,
    SEED,
    agreement,
    interval,
    paired_spearman,
    weighted_spearman,
    weights,
    within_character,
)
from onestroke_model.spatial_score_development import FEATURE_ORDER, _feature_matrix

RECORD = Path("paper/supplementary/PROVENANCE.md")
ROLES = ("author_1", "author_2", "collaborator")


def check_archives(files):
    """Require the three distinct original files for the paper's exact replay."""
    archived = dict(
        re.findall(r"- (E0[123]) return SHA-256:\s+.(\w{64})", RECORD.read_text(encoding="utf-8"))
    )
    if len(files) != 3 or set(archived) != set(NAMES):
        raise ValueError("Require the three archived returns and their published digests")
    codes = set()
    for f in files:
        rows = read_csv(f)
        code = rows[0]["evaluator_id"] if rows else None
        if code not in NAMES or digest(f) != archived[code] or code in codes:
            raise ValueError("Original bytes or evaluator set differ from the archived returns")
        if len(rows) != 165 or any(
            r["evaluator_id"] != code or r["consent_confirmed"].lower() != "true" for r in rows
        ):
            raise ValueError("Unexpected number, respondent, or consent flag")
        codes.add(code)


def author_refit(annotated, direct, authors, collaborator, folds, groups, *, reps=REPS):
    """Read one outcome for tuning and the other only after all fits."""
    w = np.vstack((np.ones(len(groups)), *weights(groups, reps, SEED)))
    recorded, chosen = predict_oof(annotated, authors, folds, groups, w, neutral_ties=True)
    # No tuning on collaborator ratings or direct features. Each training
    # draw produces exactly the same weight vector for both input sources.
    matched = np.full_like(recorded, np.nan)
    for fold, coefficients in chosen.items():
        test = folds == fold
        matched[:, test] = 100 * coefficients @ direct[test].T
    if not np.isfinite(matched).all():
        raise ValueError("Missing direct prediction")
    a = refit_spearman(recorded, collaborator, w)
    b = refit_spearman(matched, collaborator, w)
    return {
        "replicates": reps,
        "folds": len(chosen),
        "candidates": 861,
        "asds": interval(a[0], a[1:]),
        "direct": interval(b[0], b[1:]),
        "asds - direct": interval(a[0] - b[0], a[1:] - b[1:]),
        "full_sample_weights_grid_polar_projection": {
            str(f): c[0].tolist() for f, c in chosen.items()
        },
    }


def agreement_summaries(y, repeated, groups, repeat_groups, roles):
    pooled = [response for code in roles for response in repeated[code]]
    icc = agreement(y, groups)
    anova = icc_2_1_and_2_k(y)
    for k, reference in [("icc_A1", "icc_2_1"), ("icc_Ak", "icc_2_k")]:
        np.testing.assert_allclose(icc[k]["estimate"], anova[reference], rtol=0, atol=1e-12)
    repeat = {
        role: agreement(repeated[code], repeat_groups, repeats=True)
        for role, code in zip(ROLES, roles, strict=True)
    }
    repeat["pooled"] = agreement(pooled, repeat_groups * 3, repeats=True)
    for stat, expected in [
        (icc["icc_A1"], 0.448),
        (icc["icc_Ak"], 0.709),
        (repeat["pooled"]["qwk"], 0.634),
        (repeat["pooled"]["exact"], 0.489),
        (repeat["pooled"]["within_one"], 0.933),
    ]:
        if abs(stat["estimate"] - expected) >= 0.0005:
            raise ValueError("Does not reproduce the original reliability report")
    pairs = {
        ROLES[i] + " / " + ROLES[j]: agreement(y[:, [i, j]], groups, repeats=True)
        for i, j in combinations(range(3), 2)
    }
    # These two pooled integers and the public means suffice to reproduce
    # both absolute-agreement ICC points without releasing a single return.
    sums = {
        "sum_of_squared_ratings": int((y**2).sum()),
        "sum_of_squared_rater_totals": int((y.sum(0) ** 2).sum()),
    }
    return {"icc": icc, "icc_sums": sums, "repeat": repeat, "between": pairs}


def _contrasts(scores):
    pairs = [("asds", "direct"), ("asds", "coverage")]
    if "xfit" in scores:
        pairs.extend([("xfit", "direct"), ("xfit", "asds")])
    return pairs


def associations(y, scores, groups, keep):
    outcomes = {role: y[:, i] for i, role in enumerate(ROLES)}
    outcomes["authors"] = y[:, :2].mean(1)
    outcomes["panel"] = y.mean(1)
    outcomes["median"] = np.median(y, axis=1)
    collaborator = outcomes["collaborator"]
    pairs = _contrasts(scores)
    summary = {
        name: paired_spearman(scores, target, groups, pairs) for name, target in outcomes.items()
    }
    for name, v in scores.items():
        for role, target in outcomes.items():
            np.testing.assert_allclose(
                spearmanr(v, target).statistic, summary[role][name]["estimate"], rtol=0, atol=1e-12
            )
    differences = {}
    for name, v in scores.items():
        contrasts = [("collaborator", "authors"), ("collaborator", "panel")]
        result = paired_spearman(outcomes, v, groups, contrasts)
        differences[name] = {k: stat for k, stat in result.items() if " - " in k}
    sub = {k: x[keep] for k, x in scores.items()}
    selected = {
        "n": int(keep.sum()),
        "characters": len(set(groups[keep])),
        "spearman": paired_spearman(sub, collaborator[keep], groups[keep], pairs),
    }
    leave_out = {}
    for a, b in pairs:
        ds = []
        for c in np.unique(groups):
            mask = (groups != c).astype(float)[None]
            ds.append(
                float(
                    weighted_spearman(scores[a], collaborator, mask)[0]
                    - weighted_spearman(scores[b], collaborator, mask)[0]
                )
            )
        leave_out[f"{a} - {b}"] = [min(ds), max(ds)]
    return {
        "association": summary,
        "differences_by_role": differences,
        "collaborator_without_group_reuse": selected,
        "collaborator_within": within_character(scores, collaborator, groups, pairs),
        "collaborator_omit_one_character": leave_out,
        "authors_vs_collaborator": paired_spearman(
            {"authors": outcomes["authors"]}, collaborator, groups
        )["authors"],
    }


def compute(files, non_author, *, preliminary=False):
    check_archives(files)
    dev, y, repeated, repeat_groups = validated_panel(files, non_author)
    roles = [c for c in NAMES if c != non_author] + [non_author]
    y = y[:, [NAMES.index(c) for c in roles]]
    groups = np.array([r["char_id"] for r in dev])
    folds = np.array([int(r["group_cv_fold"]) for r in dev])
    ids = [r["source_pair_id"] for r in dev]
    direct = {r["source_pair_id"]: r for r in read_csv(DIRECT)}
    direct_features = np.asarray(
        [[float(direct[k]["direct_" + name]) for name in FEATURE_ORDER] for k in ids]
    )
    scores = {
        "asds": np.array([float(r["spatial_structure_score"]) for r in dev]),
        "direct": np.array([float(direct[k]["direct_ink_asds_score"]) for k in ids]),
        "production": np.array([float(r["production_score"]) for r in dev]),
        "coverage": np.array([float(r["coverage_aware_score"]) for r in dev]),
    }
    np.testing.assert_allclose(
        100 * direct_features @ np.asarray([0.15, 0.70, 0.15]), scores["direct"], rtol=0, atol=1e-10
    )
    if not preliminary:
        rows = read_csv(RESULTS / "crossfit_pairs.csv")
        predictions = {r["pair_id"]: r for r in rows}
        if len(rows) != len(ids) or set(predictions) != set(ids):
            raise ValueError("Incomplete cross-fitted predictions")
        for k in ("asds", "direct"):
            np.testing.assert_allclose(
                [float(predictions[pid][k]) for pid in ids], scores[k], rtol=0, atol=1e-10
            )
        scores["xfit"] = np.array([float(predictions[k]["xfit"]) for k in ids])
    selected = retained_pairs([{**r, "pair_id": r["source_pair_id"]} for r in dev])
    keep = np.array([pid in selected for pid in ids])
    if len(selected) != 117 or len(set(repeat_groups)) != 15:
        raise ValueError("Unexpected grouped subset or repeated characters")
    return {
        "seed": SEED,
        "replicates": REPS,
        "matched_return_hashes": len(files),
        "pairs": len(ids),
        "characters": len(set(groups)),
        "repeat_pairs": len(repeat_groups),
        "repeat_characters": len(set(repeat_groups)),
        "canonical_judgments": int(y.size),
        "repeat_judgments": sum(map(len, repeated.values())),
        **agreement_summaries(y, repeated, groups, repeat_groups, roles),
        **associations(y, scores, groups, keep),
        "author_refit": author_refit(
            _feature_matrix(dev), direct_features, y[:, :2].mean(1), y[:, 2], folds, groups
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("returns", nargs=3, type=Path)
    p.add_argument("--non-author", required=True, choices=NAMES)
    p.add_argument(
        "--preliminary", action="store_true", help="Skip pending cross-fits. Save privately."
    )
    a = p.parse_args()
    report = compute(a.returns, a.non_author, preliminary=a.preliminary)
    out = (
        CACHE / "returns/panel_preliminary.json"
        if a.preliminary
        else RESULTS / "original_panel.json"
    )
    save_json(out, report)
    print(out)


if __name__ == "__main__":
    main()
