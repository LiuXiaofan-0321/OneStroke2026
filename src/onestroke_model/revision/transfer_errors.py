"""Decompose frozen transfer errors with no new fit or threshold selection."""

from __future__ import annotations

import argparse

import numpy as np

from onestroke_model.revision.common import RESULTS
from onestroke_model.revision.protocol import read_csv, save_json
from onestroke_model.revision.statistics import REPS, interval, ratio, weights


def ratios(groups, counts, transform, reps):
    """Compute ratios of resampled counts. Preserve empty strata as missing."""
    c = np.column_stack(list(counts.values()))
    if c.shape[0] != len(groups):
        raise ValueError("Counts and resampling groups must agree")

    def stats(w):
        t = w @ c
        return transform(dict(zip(counts, t.T, strict=True)))

    point = stats(np.ones((1, len(groups))))
    draws = [stats(w) for w in weights(groups, reps=reps)]
    return {k: interval(v[0], np.concatenate([d[k] for d in draws])) for k, v in point.items()}


def partitions(rows, *, reps=REPS):
    """An exact family set at annotated ink can never have empty prediction."""

    def arr(name):
        return np.array([int(r["main_" + name]) for r in rows])

    n = arr("ink_true")
    covered = arr("ink_tp")
    exact = arr("exact_singleton") + arr("exact_overlap")
    buckets = {"missing": n - covered, "different": covered - exact, "exact": exact}
    if np.any(n <= 0) or any((x < 0).any() for x in buckets.values()):
        raise ValueError("The pixel partition is inconsistent")

    def norm(v):
        return {k: ratio(x, sum(v.values())) for k, x in v.items()}

    return {
        "images": len(rows),
        "true_pixels": int(n.sum()),
        "counts": {k: int(x.sum()) for k, x in buckets.items()},
        "fractions": ratios([r["cluster"] for r in rows], buckets, norm, reps),
    }


def decisions(rows, *, reps=REPS):
    def arr(name, cast=int):
        return np.array([cast(r[name]) for r in rows])

    target = arr("family")
    labels = arr("extra_predicted_label")
    descriptor = arr("extra_svm_label")
    unassigned = arr("extra_unassigned", float)
    if not np.all((unassigned >= 0) & (unassigned <= 1)) or not np.all(
        (target >= 1) & (target <= 5)
    ):
        raise ValueError("Invalid family code or unexplained residual")
    a, b = labels == target, descriptor == target
    if not np.array_equal(a, arr("extra_attributed")) or not np.array_equal(b, arr("extra_svm")):
        raise ValueError("Family decision inconsistent with accuracy indicator")
    keep = unassigned < 0.5
    counts = {"all": np.ones(len(a), dtype=int)}
    strata = {}
    for flag, mask in [("retained", keep), ("omitted", ~keep)]:
        counts[flag] = mask
        counts[flag + "_parser"] = a & mask
        counts[flag + "_svm"] = b & mask
        strata[flag] = {
            "n": int(mask.sum()),
            "both_correct": int((a & b & mask).sum()),
            "parser_only": int((a & ~b & mask).sum()),
            "svm_only": int((b & ~a & mask).sum()),
            "neither": int((~a & ~b & mask).sum()),
        }

    def norm(v):
        d = {"coverage": ratio(v["retained"], v["all"])}
        for group in ("retained", "omitted"):
            parser, svm = (ratio(v[group + "_" + key], v[group]) for key in ("parser", "svm"))
            d[group + "_parser"] = parser
            d[group + "_svm"] = svm
            d[group + "_difference"] = parser - svm
        return d

    def matrix(pred):
        if np.any(pred < 0) or np.any(pred > 5):
            raise ValueError("Predicted a family outside the ontology")
        cm = np.zeros((5, 6), dtype=int)
        np.add.at(cm, (target - 1, pred), 1)
        return cm.tolist()

    return {
        "edits": len(rows),
        "assigned_majority": strata,
        "parser_correct_only": int((a & ~b).sum()),
        "svm_correct_only": int((~a & b).sum()),
        "no_parser_label": int((labels == 0).sum()),
        "confusion_parser": matrix(labels),
        "confusion_svm": matrix(descriptor),
        "statistics": ratios([r["cluster"] for r in rows], counts, norm, reps),
    }


def summarize(domain, *, reps=REPS):
    masks = read_csv(RESULTS / f"pixels_{domain}.csv") if domain != "stress" else []
    edits = read_csv(RESULTS / ("stress.csv" if domain == "stress" else f"removal_{domain}.csv"))

    def make(images, removed):
        result = {"decisions": decisions(removed, reps=reps)}
        if images:
            result["parsed_ink"] = partitions(images, reps=reps)
        return result

    report = make(masks, edits)
    if domain == "k":
        report["without_empty"] = make(
            [r for r in masks if not int(r["empty_records"])],
            [r for r in edits if not int(r["empty_records"])],
        )
    return report


def main():
    possible = ("project", "w", "k", "stress")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domains", nargs="+", choices=possible, default=possible)
    a = parser.parse_args()
    for domain in a.domains:
        d = summarize(domain)
        save_json(RESULTS / f"errors_{domain}.json", d)
        for p in [d] + ([d["without_empty"]] if "without_empty" in d else []):
            s = p["decisions"]
            if "parsed_ink" in p:
                print(
                    domain,
                    {k: round(v["estimate"], 4) for k, v in p["parsed_ink"]["fractions"].items()},
                )
            print(domain, s["assigned_majority"], s["statistics"]["retained_difference"])


if __name__ == "__main__":
    main()
