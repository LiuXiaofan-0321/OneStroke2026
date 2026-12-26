"""Rebuild the historical sampling frame and score derivations without raw rater files.

The blinded follow-up IDs are fixed by study.py before scores are computed.
Only the 150 development pairs have known ratings.
"""

from __future__ import annotations

import argparse
from itertools import combinations

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from skimage.feature import hog
from skimage.metrics import structural_similarity

from onestroke_model.controlled_perturbations import PreparedReferenceScorer, _stack_translate
from onestroke_model.direct_ink_asds import _ink_stack
from onestroke_model.expert_candidate_pairs import (
    construct_balanced_pairs,
    select_internal_review_pairs,
)
from onestroke_model.revision.common import RESULTS, fold_of, glyph, labels, samples
from onestroke_model.revision.protocol import CACHE, DEV, DIRECT, read_csv, save_csv, save_json
from onestroke_model.revision.statistics import paired_spearman, within_character
from onestroke_model.revision.study import ROLES, make_pairs, token
from onestroke_model.spatial_structure_score import (
    compute_spatial_structure_components,
    spatial_structure_score,
)
from onestroke_model.structure_score_audit import (
    compute_score_components,
    score_v1_coverage_corrected,
)
from onestroke_model.style_scoring import _centroid, _ink

WORK = CACHE / "scalar"


def asds(x, y):
    return spatial_structure_score(compute_spatial_structure_components(x, y))


def translation(x, y):
    (a, b), (c, d) = _centroid(_ink(x)), _centroid(_ink(y))
    return _stack_translate(y, round(a - c), round(b - d))


def contour_baselines(u, r):
    """Larger is better. Distances in pixels on a common aligned canvas."""
    a = u & ~binary_erosion(u)
    b = r & ~binary_erosion(r)
    xy, yx = distance_transform_edt(~a)[b], distance_transform_edt(~b)[a]

    def descriptor(m):
        return hog(
            m.astype(float),
            orientations=9,
            pixels_per_cell=(25, 25),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
        )

    x, y = descriptor(u), descriptor(r)
    return {
        "chamfer": -float(xy.mean() + yx.mean()) / 2,
        "hausdorff95": -max(np.quantile(xy, 0.95), np.quantile(yx, 0.95)),
        "ssim": structural_similarity(u.astype(float), r.astype(float), data_range=1.0),
        "hog": float(x @ y) / (np.linalg.norm(x) * np.linalg.norm(y)),
    }


def dominant_cell(u, r):
    """Largest absolute signed difference count in a direction-cell or ink-cell."""
    h, w, c = u.shape
    counts = np.zeros((c, 3, 3), int)
    for y, x in np.ndindex(3, 3):
        sl = np.s_[y * h // 3 : (y + 1) * h // 3, x * w // 3 : (x + 1) * w // 3]
        for a, b in ((u, r), (r, u)):
            counts[:, y, x] = np.maximum(counts[:, y, x], (a[sl] & ~b[sl]).sum((0, 1)))
    return int(counts.argmax() % 9) + 1 if counts.max() > 0 else 0


def pair_features(row, load_masks=labels, *, detailed=True):
    u, r = (load_masks(row[k]) for k in ROLES)
    evidence, a = PreparedReferenceScorer(r).score(u)
    c = compute_score_components(u, a, source_reference_masks=r)
    comp = compute_spatial_structure_components(u, a)
    score = spatial_structure_score(comp)
    result = {
        "production": evidence["prototype_structure_score"],
        "coverage": score_v1_coverage_corrected(c),
        "asds": score,
        "iou": c.ink_iou,
        "direction": c.direction_macro_active,
        "endpoint": c.keypoint_f1_radius_3,
        "cell": dominant_cell(u[..., :5], a[..., :5]),
    }
    if not detailed:
        return result
    p, g, q = comp.polar_js_similarity, comp.grid_js_similarity, comp.projection_js_similarity
    result.update(
        {
            "polar": p,
            "grid": g,
            "projection": q,
            "equal": (g + p + q) / 3,
            "omit_polar": (g + q) / 2,
            "omit_grid": (0.7 * p + 0.15 * q) / 0.85,
            "omit_projection": (0.7 * p + 0.15 * g) / 0.85,
            "no_registration": asds(u, r),
            "centroid": asds(u, translation(u, r)),
            "no_endpoint": (0.55 * c.direction_macro_active + 0.25 * c.ink_iou) / 0.8,
            "no_ink": (0.55 * c.direction_macro_active + 0.20 * c.keypoint_f1_radius_3_coverage)
            / 0.75,
            "no_direction": (0.25 * c.ink_iou + 0.2 * c.keypoint_f1_radius_3_coverage) / 0.45,
        }
    )
    x, y = (_ink_stack(glyph(row[k]) < 240) for k in ROLES)
    b, warp = PreparedReferenceScorer(y).align(x)
    reverse, _ = PreparedReferenceScorer(x).align(y)
    result.update(
        {
            "direct": asds(x, b),
            "direct_unaligned": asds(x, y),
            "direct_centroid": asds(x, translation(x, y)),
            "direct_reverse": asds(y, reverse),
            "direct_iou": warp["alignment_ink_iou"],
            "direct_cell": dominant_cell(x[..., :1], b[..., :1]),
        }
    )
    result.update(contour_baselines(x[:, :, 0], b[:, :, 0]))
    return result


def score_pool():
    """Recheck whether the submitted study was stratified by production score."""
    pool = construct_balanced_pairs(samples())
    scores = []
    for i, pair in enumerate(pool):
        u, r = (labels(pair[k + "_sample_id"]) for k in ("candidate", "reference"))
        evidence, _ = PreparedReferenceScorer(r).score(u)
        scores.append({**pair, "current_score": evidence["prototype_structure_score"]})
        if (i + 1) % 50 == 0:
            print("Original sampling frame", i + 1, flush=True)
    selected = select_internal_review_pairs(scores)
    orig = {r["source_pair_id"]: r for r in read_csv(DEV)}
    same = set(orig) & {r["pair_id"] for r in selected}
    save_csv(WORK / "sampling_frame.csv", scores)
    matches = []
    for p in selected:
        if p["pair_id"] in same:
            r = orig[p["pair_id"]]
            assert all(
                r[s + "_instance_id"] == p[s + "_sample_id"] for s in ("candidate", "reference")
            )
            matches.append(abs(float(r["production_score"]) - p["current_score"]))
    audit = {
        "pool": len(pool),
        "same_as_original": len(same),
        "max_score_error": max(matches),
        "selected_ranks_3": [1, 5, 10],
        "selected_ranks_4": [1, 4, 7, 10],
    }
    print("Selection", audit, flush=True)
    save_json(RESULTS / "sampling.json", audit)


def natural_rows():
    pairs = make_pairs()
    old = {r["source_pair_id"]: r for r in read_csv(DEV)}
    ink = {r["source_pair_id"]: r for r in read_csv(DIRECT)}
    rows = []
    for i, pair in enumerate(pairs["B"] + pairs["A"], 1):
        row = {**pair, **pair_features(pair)}
        pid = pair["pair_id"]
        if pid in old:
            source = old[pid]
            assert fold_of(pair[ROLES[0]]) == int(source["group_cv_fold"])
            for k, orig in [
                ("production", "production_score"),
                ("coverage", "coverage_aware_score"),
                ("asds", "spatial_structure_score"),
                ("polar", "polar_js_similarity"),
                ("grid", "grid_js_similarity"),
                ("projection", "projection_js_similarity"),
            ]:
                if abs(row[k] - float(source[orig])) > 1e-8:
                    raise ValueError((pid, k, row[k], source[orig]))
            if abs(row["direct"] - float(ink[pid]["direct_ink_asds_score"])) > 1e-8:
                raise ValueError(f"Direct-ink score mismatch for {pid}")
            assert all(ink[pid][k] == source[k] for k in (*ROLES, "human_mean", "char_id"))
        rows.append(row)
        if i % 10 == 0:
            print("Natural scores", i, flush=True)
    save_csv(WORK / "scores.csv", rows)
    # No proposed ratings or keys from the independent cohort are released.
    save_csv(RESULTS / "development_ablations.csv", [r for r in rows if r["pair_id"] in old])


def disjoint_indices(rows):
    groups = np.array([r["char_id"] for r in rows])
    # Retain a deterministic maximum-cardinality subset without shared glyphs.
    disjoint = []
    for g in np.unique(groups):
        indices = np.flatnonzero(groups == g)
        subsets = [
            q
            for k in range(1, len(indices) + 1)
            for q in combinations(indices, k)
            if len({rows[i][role] for i in q for role in ROLES}) == 2 * len(q)
        ]
        disjoint.extend(
            min(subsets, key=lambda q: (-len(q), token(*[rows[i]["pair_id"] for i in q])))
        )
    return disjoint


def analyse():
    rows = read_csv(RESULTS / "development_ablations.csv")
    old = {r["source_pair_id"]: r for r in read_csv(DEV)}
    if len(rows) != 150 or {r["pair_id"] for r in rows} != set(old):
        raise ValueError("Expected exactly the 150 development pairs")
    fields = [k for k in rows[0] if k not in ("pair_id", "char_id", *ROLES, "cell", "direct_cell")]
    target = np.array([float(old[r["pair_id"]]["human_mean"]) for r in rows])
    scores = {k: np.array([float(r[k]) for r in rows]) for k in fields}
    scores["oof"] = np.array([float(old[r["pair_id"]]["spatial_group_cv_oof_score"]) for r in rows])
    groups = np.array([r["char_id"] for r in rows])
    tests = [
        ("asds", k)
        for k in (
            "production",
            "coverage",
            "no_registration",
            "centroid",
            "omit_grid",
            "omit_projection",
            "omit_polar",
            "polar",
            "equal",
            "direct",
        )
    ]
    tests += [
        ("direct", k)
        for k in (
            "direct_unaligned",
            "direct_centroid",
            "direct_reverse",
            "direct_iou",
            "chamfer",
            "hausdorff95",
            "ssim",
            "hog",
        )
    ]
    tests += [("coverage", k) for k in ("production", "no_endpoint", "no_direction", "no_ink")]
    tests += [("oof", "coverage"), ("oof", "direct")]
    disjoint = disjoint_indices(rows)
    report = {
        "canonical_pairs": len(rows),
        "distinct_instances": len({r[k] for r in rows for k in ROLES}),
        "spearman": paired_spearman(scores, target, groups, tests),
        "within": within_character(scores, target, groups, tests),
        "disjoint_n": len(disjoint),
        "disjoint_spearman": paired_spearman(
            {k: scores[k][disjoint] for k in ("production", "coverage", "asds", "direct", "oof")},
            target[disjoint],
            groups[disjoint],
            [("asds", "direct"), ("oof", "coverage")],
        ),
    }
    save_json(RESULTS / "development.json", report)
    print(report["spearman"]["asds"], report["spearman"]["asds - direct"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", choices=("sampling", "pairs", "stats"))
    args = p.parse_args()
    if args.only in (None, "pairs"):
        natural_rows()
    if args.only in (None, "stats"):
        analyse()
    if args.only in (None, "sampling"):
        score_pool()
