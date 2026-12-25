"""Verify the shared observation keys and report multiplicity-adjusted rank tests."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np

from onestroke_model.revision.common import RESULTS
from onestroke_model.revision.extent import key
from onestroke_model.revision.protocol import PAPER, read_csv, save_csv, save_json
from onestroke_model.revision.statistics import paired_means


def holm(values):
    p = np.asarray(values, float)
    if p.ndim != 1 or not len(p) or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("Expected probabilities")
    ix = p.argsort()
    adjusted = np.zeros(len(p))
    adjusted[ix] = np.minimum(1, np.maximum.accumulate(p[ix] * np.arange(len(p), 0, -1)))
    return adjusted.tolist()


def keyed(rows):
    valid = [r for r in rows if r["status"] == "valid"]
    index = {key(r): r for r in valid}
    if len(index) != len(valid) or len(valid) != 7604:
        raise ValueError("Incomplete or duplicated reference, edit, severity tuple")
    return index


def main():
    base = PAPER / "journal_statistics"
    raw = read_csv(PAPER / "controlled_perturbation/perturbation_results.csv")
    if len(raw) != 8400 or len({key(r) for r in raw}) != 8400:
        raise ValueError("Incomplete perturbation run")
    valid = keyed(raw)
    feedback = keyed(read_csv(PAPER / "feedback_diagnostic/after/feedback_diagnostic_results.csv"))
    audit = read_csv(PAPER / "structure_score_audit/score_audit_results.csv")
    if sum(r["perturbation"] == "identity" for r in audit) != 200:
        raise ValueError("Missing self-baselines")
    coverage = keyed([r for r in audit if r["perturbation"] != "identity"])
    align = read_csv(PAPER / "alignment_ablation/alignment_ablation_results.csv")
    kept = [r for r in align if r["valid"] == "True"]
    variants = Counter(r["alignment_variant"] for r in kept)
    if len(variants) != 3 or set(variants.values()) != {7604}:
        raise ValueError("Incomplete alignment ablation")
    alignments = {(key(r), r["alignment_variant"]): r for r in kept}
    if len(alignments) != 3 * len(valid):
        raise ValueError("Duplicate alignment results")
    deltas = []
    for k, row in valid.items():
        for variant in variants:
            if (k, variant) not in alignments:
                raise ValueError("Unpaired observation")
        np.testing.assert_allclose(
            [
                float(feedback[k]["score"]),
                float(coverage[k]["v1_current"]),
                float(alignments[k, "current_constrained"]["score"]),
            ],
            float(row["prototype_structure_score"]),
            atol=1e-9,
            rtol=0,
        )
        deltas.append(
            float(coverage[k]["v1_coverage_corrected"]) - float(coverage[k]["v1_current"])
        )
    families = read_csv(base / "alignment_paired_statistics.csv")
    primary = [r for r in families if r["scope_type"] == "family"]
    if len(primary) != 4:
        raise ValueError("Expected four original contrasts")
    adjusted = holm([float(r["wilcoxon_p_two_sided"]) for r in primary])
    save_csv(
        RESULTS / "alignment_primary.csv",
        [{**r, "holm_p": p} for r, p in zip(primary, adjusted, strict=True)],
    )
    save_csv(
        RESULTS / "alignment_by_edit.csv",
        [r for r in families if r["scope_type"] == "perturbation"],
    )
    save_csv(
        RESULTS / "controlled_by_edit.csv",
        read_csv(base / "controlled_perturbation_journal_statistics.csv"),
    )
    save_csv(
        RESULTS / "failure_categories.csv", read_csv(base / "feedback_failure_taxonomy_summary.csv")
    )
    cross = PAPER / "cross_reference"
    cross_data = json.loads((cross / "cross_reference_statistics.json").read_text())
    including_identity = [
        float(r["v1_coverage_corrected"]) - float(r["v1_current"])
        for r in audit
        if r["status"] == "valid"
    ]
    if len(including_identity) != 7804:
        raise ValueError("Unexpected historical denominator")
    report = {
        "attempted": len(raw),
        "valid": len(valid),
        "invalid": dict(Counter(r["perturbation"] for r in raw if r["status"] != "valid")),
        "inactive_references": [
            r
            for r in read_csv(base / "inactive_channel_distribution.csv")
            if r["style_id"] == "ALL"
        ],
        "both_empty": sum(int(r["inactive_direction_count"]) > 0 for r in coverage.values()),
        "correction": {
            "mean": float(np.mean(deltas)),
            "min": float(min(deltas)),
            "max": float(max(deltas)),
            "nonzero": int(np.count_nonzero(np.abs(deltas) > 1e-12)),
            "including_200_identities": float(np.mean(including_identity)),
            "paired": paired_means({"delta": deltas}, [x[0] for x in valid])["delta"],
        },
        "cross_reference": read_csv(cross / "cross_reference_summary.csv"),
        "effect": cross_data["effects_vs_negative"]["same_character_cross_style"]["cliffs_delta"],
        "family_holm_p": adjusted,
    }
    save_json(RESULTS / "historical.json", report)
    print(report)


if __name__ == "__main__":
    main()
