"""Structure comparisons on original pairs. Both human panels stay separate.

The private CSV access occurs only after prediction. No per-item target, rater
identifier, or response is written. Run from the repository root.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
from scipy.stats import rankdata

from onestroke_model.revision import repeated_panel
from onestroke_model.revision.common import FOLDS, RESULTS, fold_of
from onestroke_model.revision.protocol import DEV, read_csv, save_csv, save_json
from onestroke_model.revision.refit import refit_spearman
from onestroke_model.revision.render_groups import retained_pairs
from onestroke_model.revision.statistics import (
    REPS,
    SEED,
    paired_spearman,
    summary,
    weighted_spearman,
    weights,
    within_character,
)

# Include direct 160px and the exact same held-out parser as controls.
COMBINATIONS = {
    "joint": ("direct", "form_shape", "layout_overlap"),
    "joint_ink": ("direct", "form_shape", "layout_ink"),
    "canvas_joint": ("direct_unaligned", "form_canvas", "layout_overlap"),
    "canvas_ink": ("direct_unaligned", "form_canvas", "layout_ink"),
    "canvas_projection": ("direct_unaligned", "form_canvas", "layout_projection"),
    "canvas_exclusive": ("direct_unaligned", "form_canvas", "layout_exclusive"),
}
BASE = (
    "direct",
    "direct_unaligned",
    "direct_160",
    "direct_iou",
    "chamfer",
    "hog",
    "form_layout",
    "form_transport",
    "form_skeleton",
    "form_frame",
    "layout_ink",
)
REGRESSIONS = {"ridge_ink": BASE, "ridge": (*BASE, "layout_overlap", "overlap")}
CHECKS = (
    "gallery_joint",
    "gallery_ink",
    "gallery_blend",
    "gallery_blend_ink",
    "mass_overlap",
    "mass_ink",
    "mass_blend",
    "mass_blend_ink",
    "mass_projection",
    "mass_exclusive",
    "mass_blend_projection",
    "mass_blend_exclusive",
)
CANDIDATES = (
    "form_shape",
    "form_canvas",
    "layout_ink",
    "layout_overlap",
    *COMBINATIONS,
    *REGRESSIONS,
    *CHECKS,
)
CONTRASTS = [(a, b) for a in CANDIDATES for b in ("direct", "overlap", "direct_160")] + [
    ("layout_overlap", "layout_ink"),
    ("layout_overlap", "layout_projection"),
    ("joint", "joint_ink"),
    ("canvas_joint", "canvas_ink"),
    ("ridge", "ridge_ink"),
    ("gallery_joint", "gallery_ink"),
    ("gallery_blend", "gallery_blend_ink"),
    ("mass_overlap", "mass_ink"),
    ("mass_blend", "mass_blend_ink"),
    ("mass_blend", "mass_blend_projection"),
    ("mass_blend", "mass_blend_exclusive"),
    ("mass_blend", "canvas_joint"),
    ("gallery_blend", "canvas_joint"),
    ("form_canvas", "form_shape"),
    ("overlap", "direct"),
]


def keyed(rows, key="pair_id"):
    table = {r[key]: r for r in rows}
    if len(table) != len(rows) or len(rows) != 150:
        raise ValueError("Expect 150 unique pairs")
    return table


def percentile(x, train):
    """Midpoint of the training empirical CDF jump, including ties."""
    t = np.sort(x[train])
    return (np.searchsorted(t, x, "left") + np.searchsorted(t, x, "right")) / (2 * len(t))


def recalibrate(features, groups, w):
    """Rebuild every training-fold CDF inside each character resample."""
    folds = np.array([fold_of(c) for c in groups])
    out = {}
    for key, area, blend in (
        ("canvas_joint", "mass_overlap", "mass_blend"),
        ("canvas_ink", "mass_ink", "mass_blend_ink"),
    ):
        names = (*COMBINATIONS[key], area)
        c = np.zeros_like(w, dtype=float)
        mass = np.zeros_like(c)
        for fold in FOLDS:
            train, test = folds != fold, folds == fold
            if not np.any(test):
                continue
            totals = w[:, train].sum(1, keepdims=True)
            if not totals.all():
                raise ValueError("Empty training fold")
            scores = []
            for k in names:
                x = features[k]
                earlier = x[train, None] < x[test]
                ties = x[train, None] == x[test]
                scores.append((w[:, train] @ (earlier + 0.5 * ties)) / totals)
            c[:, test] = np.mean(scores[:3], axis=0)
            mass[:, test] = 0.5 * (c[:, test] + scores[3])
        out[key] = c
        out[blend] = mass
    return out


def sensitivity(features, groups, y, *, reps=REPS):
    """Intervals for nuisance calibration, conditional on fitted parser outputs."""
    differences = [
        ("mass_blend", "direct"),
        ("mass_blend", "overlap"),
        ("mass_blend", "mass_blend_ink"),
        ("canvas_joint", "direct"),
        ("canvas_joint", "canvas_ink"),
    ]
    values = {}
    for w in weights(groups, reps):
        for k, scores in recalibrate(features, groups, w).items():
            values.setdefault(k, []).append(refit_spearman(scores, y, w))
        for k in ("direct", "overlap"):
            values.setdefault(k, []).append(weighted_spearman(features[k], y, w))
    point = {k: weighted_spearman(features[k], y, np.ones((1, len(y))))[0] for k in values}
    return summary(point, {k: np.concatenate(result) for k, result in values.items()}, differences)


def combine(features, old, groups):
    """Score each character with quantiles and coefficients from other characters."""
    n = len(old)
    folds = np.array([fold_of(c) for c in groups])
    predictions = {k: np.full(n, np.nan) for k in (*COMBINATIONS, *REGRESSIONS)}
    coefficients = []
    for f in FOLDS:
        tr = folds != f
        test = ~tr
        if not test.any() or set(groups[test]).intersection(groups[tr]):
            raise ValueError("Fold mismatch")
        q = {k: percentile(x, tr) for k, x in features.items()}
        for name, keys in COMBINATIONS.items():
            predictions[name][test] = np.mean([q[k][test] for k in keys], axis=0)
        y = (rankdata(old[tr]) - 0.5) / tr.sum() - 0.5
        for name, keys in REGRESSIONS.items():
            x = np.column_stack([q[k] for k in keys]) - 0.5
            # A fixed monotonic ridge, no search on either set of evaluation scores.
            # Scale column penalty by expected variance of a uniform percentile.
            penalty = np.sqrt(0.2 * tr.sum() / 12)
            beta, _ = nnls(
                np.vstack((x[tr], np.eye(len(keys)) * penalty)), np.r_[y, np.zeros(len(keys))]
            )
            predictions[name][test] = 0.5 + x[test] @ beta
            coefficients.append(
                {
                    "fold": f,
                    "method": name,
                    "n_train": int(tr.sum()),
                    "n_test": int(test.sum()),
                    "coefficients": dict(zip(keys, beta.tolist(), strict=True)),
                }
            )
    if any(not np.isfinite(v).all() for v in predictions.values()):
        raise ValueError("Missing out-of-fold prediction")
    return predictions, coefficients


def features_from_rows(geometry, layout, gallery, mass):
    tables = [
        keyed(read_csv(RESULTS / f"{key}.csv"))
        for key in ("development_ablations", "crossfit_pairs", "head_pairs")
    ]
    forms, families = keyed(geometry), keyed(layout)
    dev = keyed(read_csv(DEV), "source_pair_id")
    ids = sorted(dev)
    groups = np.array([dev[p]["char_id"] for p in ids])
    keep = retained_pairs(tables[0].values())
    if len(keep) != 117:
        raise ValueError("Unexpected number of distinct rendering groups")
    old = np.array([float(dev[p]["human_mean"]) for p in ids])
    features = {}
    for table, keys in [
        (
            tables[0],
            ("direct", "direct_iou", "direct_unaligned", "chamfer", "hog", "asds", "coverage"),
        ),
        (tables[1], ("direct_160",)),
        (tables[2], ("overlap", "exclusive")),
        (forms, tuple(k for k in forms[ids[0]] if k.startswith("form_"))),
        (families, tuple(k for k in families[ids[0]] if k.startswith("layout_"))),
        (keyed(gallery), ("gallery_joint", "gallery_ink")),
        (keyed(mass), ("mass_overlap", "mass_ink", "mass_projection", "mass_exclusive")),
    ]:
        if table.keys() != dev.keys() or any(table[p]["char_id"] != dev[p]["char_id"] for p in ids):
            raise ValueError("Nonmatching characters or pair IDs")
        for k in keys:
            features[k] = np.array([float(table[p][k]) for p in ids])
    derived, coefficients = combine(features, old, groups)
    folds = np.array([fold_of(c) for c in groups])
    for suffix, can, key, gal in (
        ("", "canvas_joint", "mass_overlap", "gallery_joint"),
        ("_ink", "canvas_ink", "mass_ink", "gallery_ink"),
        ("_projection", "canvas_projection", "mass_projection", None),
        ("_exclusive", "canvas_exclusive", "mass_exclusive", None),
    ):
        rank = np.empty(len(groups))
        for f in FOLDS:
            rank[folds == f] = percentile(features[key], folds != f)[folds == f]
        derived["mass_blend" + suffix] = (derived[can] + rank) * 0.5
        if gal is not None:
            derived["gallery_blend" + suffix] = (derived[can] + features[gal]) * 0.5
    return (
        ids,
        groups,
        np.array([p in keep for p in ids]),
        old,
        {**features, **derived},
        coefficients,
    )


def score_panel(features, y, groups, keep, *, reps=REPS):
    active = {
        k: features[k]
        for k in (*CANDIDATES, "direct", "direct_160", "overlap", "layout_projection")
    }
    subset = {k: x[keep] for k, x in active.items()}
    return {
        "full": paired_spearman(features, y, groups, CONTRASTS, reps=reps),
        "disjoint": paired_spearman(subset, y[keep], groups[keep], CONTRASTS, reps=reps),
        "within": within_character(active, y, groups, CONTRASTS, reps=reps),
        "recalibrated": sensitivity(features, groups, y, reps=reps),
    }


def second_targets(files, ids):
    # Use the original question key, but take the first actual encounter per reader.
    from onestroke_model.expert_study_freeze import _make_presentations

    targets = keyed(read_csv(DEV), "source_pair_id")
    deck = _make_presentations(
        [{"pair_id": p} for p in targets],
        duplicate_fraction=0.10,
        seed=repeated_panel.PRESENTATION_SEED,
    )
    rows = []
    names = []
    for path in files:
        code, table = repeated_panel.read_deck(path, deck, targets)
        rows.extend(table)
        names.append(code)
    if len(names) != 3 or set(names) != set(repeated_panel.NAMES):
        raise ValueError("Require all three new forms")
    audit, idx = repeated_panel.response_audit(rows, names)

    def matrix(key):
        answers = {(r["pair_id"], r["evaluator_id"]): r["answer"] for r in rows if not r[key]}
        return np.array([[answers[p, code] for code in names] for p in ids])

    y = matrix("is_repeat")
    return {
        "second": y.mean(1),
        "unique_vectors": y[:, idx].mean(1),
        "keyed": matrix("key_repeat").mean(1),
    }, audit


def compute(geometry, layout, gallery, mass, files=(), reps=REPS):
    ids, groups, keep, old, features, coefficients = features_from_rows(
        geometry, layout, gallery, mass
    )
    library = keyed(gallery)
    results = {
        "replicates": reps,
        "seed": SEED,
        "pairs": len(ids),
        "characters": len(set(groups)),
        "disjoint_pairs": int(keep.sum()),
        "coefficients": coefficients,
        "original": score_panel(features, old, groups, keep, reps=reps),
    }
    rows = [
        {
            "pair_id": p,
            "char_id": groups[i],
            "fold": fold_of(groups[i]),
            **{
                k: v
                for k, v in library[p].items()
                if k
                in (
                    "gallery_n",
                    "gallery_pairs",
                    "gallery_form",
                    "gallery_layout_overlap",
                    "gallery_layout_ink",
                    "gallery_asds",
                )
            },
            **{
                k: float(x[i])
                for k, x in features.items()
                if k.startswith(("form_", "layout_"))
                or k in COMBINATIONS
                or k in REGRESSIONS
                or k in CHECKS
            },
        }
        for i, p in enumerate(ids)
    ]
    if files:
        second, audit = second_targets(files, ids)
        results["response_audit"] = audit
        results["second"] = score_panel(features, second.pop("second"), groups, keep, reps=reps)
        for k, y in second.items():
            results[k] = paired_spearman(features, y, groups, CONTRASTS, reps=reps)
    return rows, results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry", type=Path)
    p.add_argument("--layout", type=Path)
    p.add_argument("--gallery", type=Path)
    p.add_argument("--mass", type=Path)
    p.add_argument("--forms", nargs=3, type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    table = RESULTS / "structure_followup.csv"
    output = RESULTS / "structure_followup.json"
    if args.check:
        import json

        from onestroke_model.revision.verify import compare_nested

        saved = read_csv(table)
        rows, stats = compute(saved, saved, saved, saved, args.forms)
        for old, row in zip(saved, rows, strict=True):
            if old["pair_id"] != row["pair_id"] or old["char_id"] != row["char_id"]:
                raise ValueError("Changed pair key")
            for k in set(row) - {"pair_id", "char_id"}:
                np.testing.assert_allclose(float(old[k]), float(row[k]), atol=1e-10, rtol=0)
        original = json.loads(output.read_text(encoding="utf8"))
        compare_nested(stats, {k: original[k] for k in stats})
        print("Verified", "both panels" if args.forms else "public original-panel results")
        return
    if not all((args.geometry, args.layout, args.gallery, args.mass, args.forms)):
        p.error("Generation requires all four feature tables and the private forms")
    rows, stats = compute(
        read_csv(args.geometry),
        read_csv(args.layout),
        read_csv(args.gallery),
        read_csv(args.mass),
        args.forms,
    )
    save_csv(table, rows)
    save_json(output, stats)
    print("Saved anonymous summaries only")


if __name__ == "__main__":
    main()
