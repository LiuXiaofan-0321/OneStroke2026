"""Paired, image-level test of where and which family changed.

The primary contrast compares the attributed mass with a classifier on the
same visible residual. A test mask defines the intervention and criterion
only. No scoring function receives the true warp, family or edit support.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from skimage.feature import hog
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from onestroke_model.controlled_perturbations import PreparedReferenceScorer
from onestroke_model.direct_ink_asds import _ink_stack
from onestroke_model.revision import transfer
from onestroke_model.revision.common import RESULTS
from onestroke_model.revision.pixels import counts, pooled
from onestroke_model.revision.protocol import CACHE, read_csv, save_csv, save_json
from onestroke_model.revision.statistics import paired_means
from onestroke_model.style_scoring import _iou
from onestroke_model.visible_residual import (
    Warp,
    attributed_mass,
    cell_mass,
    cover,
    dominant_family,
    refine_translation,
    region_scores,
)

WORK = CACHE / "removal"


def shape_features(mask):
    """HOG on a square aspect-preserving crop, plus whole-residual geometry."""
    y, x = np.nonzero(mask)
    if not len(y):
        raise ValueError("No residual")
    h, w = mask.shape
    box = mask[y.min() : y.max() + 1, x.min() : x.max() + 1]
    bh, bw = box.shape
    crop = transfer.square(mask=False, arr=255 * (~box).astype(np.uint8), size=32, content=28)
    hist = hog(
        crop.astype(float),
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
    )
    a, b = (x - x.mean()) / w, (y - y.mean()) / h
    geometry = np.array(
        [
            len(x) / (h * w),
            len(x) / (bh * bw),
            bw / w,
            bh / h,
            x.mean() / w,
            y.mean() / h,
            np.mean(a * a),
            np.mean(a * b),
            np.mean(b * b),
        ]
    )
    return np.r_[hist, geometry]


def training_data(mapping):
    """Only exposure-matched QC train glyphs. No CCSE or validation examples."""
    features = []
    classes = []
    seen = set()
    for case in transfer.legacy_cases(mapping, split="train"):
        seen.add(case.uid)
        for _, c, _, s in transfer.visible_strokes(case):
            features.append(shape_features(s))
            classes.append(c)
    if len(seen) != 530:
        raise ValueError("Expected exactly the QC training split")
    WORK.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(WORK / "svm.npz", x=np.array(features), y=np.array(classes))
    print("SVM training examples", len(classes), Counter(classes), flush=True)


def fit(mapping):
    if not (WORK / "svm.npz").is_file():
        training_data(mapping)
    with np.load(WORK / "svm.npz", allow_pickle=False) as data:
        model = make_pipeline(
            StandardScaler(), SVC(C=10, class_weight="balanced", kernel="rbf", gamma="scale")
        )
        model.fit(data["x"], data["y"])
        return model, Counter(data["y"].tolist())


def measure(candidate, reference, user_labels, ref_labels, warp, svm):
    """Return blind predictions on a common warp. A missing label is an error."""
    r = warp.apply(reference)
    rp = warp.apply(ref_labels)
    residual = r ^ candidate
    diff = rp ^ user_labels
    per_family = diff.sum((0, 1))
    counts_ink = cell_mass(residual)
    mass = attributed_mass(candidate, r, user_labels, rp)
    duplicate = attributed_mass(candidate, r, user_labels, rp, split=False)
    if not np.allclose(mass.sum((0, 2)), counts_ink):
        raise ValueError("Ink conservation failed")
    shape = int(svm.predict(shape_features(residual)[None])[0]) if residual.any() else 0
    return {
        "mask": residual,
        "cells": cover(counts_ink),
        "primary": int(counts_ink.argmax()) if residual.any() else -1,
        "svm": shape,
        "ungated": int(per_family.argmax()) + 1 if per_family.any() else 0,
        "duplicated": dominant_family(duplicate),
        "attributed": dominant_family(mass),
        "unassigned": float(mass[:, :, 5].sum() / max(1, mass.sum())),
    }


def assess(u, r, pu, pr, svm):
    _, t = PreparedReferenceScorer(_ink_stack(r)).align(_ink_stack(u))
    standard = Warp.from_search(t)
    extra = refine_translation(u, r, standard)
    before = measure(u, r, pu, pr, standard, svm)
    after = before if standard == extra else measure(u, r, pu, pr, extra, svm)
    return {"standard": before, "extra": after}, standard != extra


def score_output(output, truth, family):
    cells = frozenset(np.flatnonzero(cell_mass(truth)))
    if not cells:
        raise ValueError("Blank intervention")
    spatial = region_scores(output["cells"], cells)
    hit = int(output["primary"] in cells)
    correct = {k: int(output[k] == family) for k in ("svm", "ungated", "duplicated", "attributed")}
    return {
        "pixel_iou": _iou(truth, output["mask"]),
        "grid_iou": spatial["iou"],
        "grid_exact": spatial["exact"],
        "top_cell": hit,
        "unassigned": output["unassigned"],
        **correct,
        "joint": correct["attributed"] * hit,
        "svm_joint": correct["svm"] * hit,
        "svm_label": output["svm"],
        "predicted_label": output["attributed"],
    }


def masks5(target):
    return np.stack([transfer.square(m, mask=True) for m in np.moveaxis(target, -1, 0)], axis=2)


def pixel_records(case, binary, ink, domain):
    target = masks5(case.gt)
    result = {"cluster": case.cluster, "sample_id": case.uid, "seed": 20260709}
    result["empty_records"] = case.empty_records
    variants = {"main": None}
    if domain != "project":
        for k, ignored in (("without16", {16}), ("basic", set(transfer.CCSE) - transfer.BASIC)):
            ignore = np.zeros(case.gray.shape, bool)
            for _, _, cat, m in case.strokes:
                if cat in ignored:
                    ignore |= m
            variants[k] = ~transfer.square(ignore, mask=True)
    truth_ink = target.any(2)
    result.update(
        direct_tp=int((truth_ink & ink).sum()),
        direct_pred=int(ink.sum()),
        direct_true=int(truth_ink.sum()),
    )
    for label, valid in variants.items():
        values = counts(binary, target, endpoint=False, valid=valid)
        result.update({label + "_" + k: v for k, v in values.items()})
    return result


def evaluate(args, domain, model):
    observations = []
    pixels = []
    for i, case in enumerate(transfer.source_cases(args.archives, args.mapping, domain), 1):
        edit = transfer.removal(case)
        images = transfer.canvases(case, edit)
        pred = transfer.read_predictions(case, images)[..., :5]
        ink = images[0] < transfer.THRESHOLD
        pixels.append(pixel_records(case, pred[0], ink, domain))
        if edit is not None:
            _, truth, metadata = edit
            methods, changed = assess(images[1] < transfer.THRESHOLD, ink, pred[1], pred[0], model)
            obs = {
                "cluster": case.cluster,
                "sample_id": case.uid,
                "family": metadata["family"],
                "empty_records": case.empty_records,
                "category": metadata["category"],
                "changed_warp": int(changed),
                "truth_size": int(truth.sum()),
                "cells": int(np.count_nonzero(cell_mass(truth))),
            }
            for name, value in methods.items():
                measured = score_output(value, truth, metadata["family"])
                obs.update({name + "_" + k: v for k, v in measured.items()})
            observations.append(obs)
        if i % 50 == 0:
            print(domain, i, flush=True)
    if len(pixels) != (120 if domain == "project" else transfer.SOURCES[domain][1]):
        raise ValueError("Incomplete transfer split")
    save_csv(RESULTS / f"removal_{domain}.csv", observations)
    save_csv(RESULTS / f"pixels_{domain}.csv", pixels)


def report(domain, distribution, *, without_empty=False):
    rows = read_csv(RESULTS / f"removal_{domain}.csv")
    pixels = read_csv(RESULTS / f"pixels_{domain}.csv")
    if without_empty:
        pixels = [r for r in pixels if int(r["empty_records"]) == 0]
        rows = [r for r in rows if int(r["empty_records"]) == 0]
    result = {
        "n": len(pixels),
        "eligible": len(rows),
        "skipped": len(pixels) - len(rows),
        "svm_training_counts": dict(sorted(distribution.items())),
    }
    for variant in ["main"] if domain == "project" else ["main", "without16", "basic"]:
        group = []
        for r in pixels:
            counts = {
                k[len(variant) + 1 :]: int(v) for k, v in r.items() if k.startswith(variant + "_")
            }
            if variant == "main":
                counts.update({k: int(v) for k, v in r.items() if k.startswith("direct_")})
            group.append({"seed": r["seed"], "cluster": r["cluster"], **counts})
        summary, draws = pooled(group)
        if variant == "basic":
            # Only the four unambiguous prototypes are evaluated here.
            fields = [f"d{i}" for i in range(1, 5)]
            d = np.mean([draws[k] for k in fields], axis=0)
            result["basic_macro4"] = {
                "estimate": float(np.mean([summary["estimates"][k]["estimate"] for k in fields])),
                "ci95": np.quantile(d, [0.025, 0.975]).tolist(),
            }
        else:
            result[variant] = summary["estimates"]
    contrasts = []
    for name in ("standard", "extra"):
        contrasts.extend(
            [(name + "_attributed", name + "_" + k) for k in ("svm", "ungated", "duplicated")]
        )
        contrasts.append((name + "_joint", name + "_svm_joint"))
    contrasts.extend(
        [
            ("extra_" + k, "standard_" + k)
            for k in ("pixel_iou", "attributed", "svm", "grid_iou", "joint")
        ]
    )
    fields = [
        k for k in rows[0] if k.startswith(("standard_", "extra_")) and not k.endswith("_label")
    ]
    values = {k: [float(r[k]) for r in rows] for k in fields + ["changed_warp"]}
    groups = [r["cluster"] for r in rows]
    result["removal"] = paired_means(values, groups, contrasts)
    result["family_counts"] = {c: sum(r["family"] == c for r in rows) for c in "12345"}
    result["by_family"] = {}
    for k in [
        "standard_svm",
        "standard_attributed",
        "extra_svm",
        "extra_attributed",
        "extra_ungated",
    ]:
        values = [
            float(np.mean([float(r[k]) for r in rows if r["family"] == c]))
            if result["family_counts"][c]
            else None
            for c in "12345"
        ]
        result["by_family"][k] = {
            "accuracy": values,
            "balanced": float(np.mean([v for v in values if v is not None])),
        }
    if without_empty:
        return result
    if any(int(r["empty_records"]) > 0 for r in pixels):
        result["without_empty"] = report(domain, distribution, without_empty=True)
    save_json(RESULTS / f"transfer_{domain}.json", result)
    print(
        domain,
        result["n"],
        len(rows),
        result["main"]["macro"],
        result["removal"]["extra_attributed - extra_svm"],
    )


def main():
    parser = transfer.cli()
    parser.add_argument("--fit-only", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.fit_only:
        training_data(args.mapping)
        return
    model, distribution = fit(args.mapping)
    for domain in args.domains:
        if not args.report_only:
            evaluate(args, domain, model)
        report(domain, distribution)


if __name__ == "__main__":
    main()
