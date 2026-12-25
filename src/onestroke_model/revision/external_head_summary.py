"""Matched external comparisons from image-level counts. No training dependencies."""

from __future__ import annotations

import csv
import gzip
import io
from itertools import product

import numpy as np

from onestroke_model.revision.common import FOLDS, RESULTS, SEEDS
from onestroke_model.revision.pixels import metrics
from onestroke_model.revision.statistics import REPS, interval, ratio, weights

SINGLE = "single_label_decode"
HEADS = ("overlap", SINGLE, "exclusive")
EVIDENCE = RESULTS / "external_head_counts.csv.gz"
KEYS = ("sample_id", "seed", "fold", "variant")
MEASURES = ("macro", "ink", "overlap", "exact_overlap", "exact_singleton", "missing")


def write_counts(rows, path=None):
    with (
        (path or EVIDENCE).open("wb") as out,
        gzip.GzipFile(fileobj=out, filename="", mode="wb", mtime=0) as z,
        io.TextIOWrapper(z, encoding="utf8", newline="") as text,
    ):
        writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_counts(path=None):
    with gzip.open(path or EVIDENCE, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def source_summary(rows, *, reps=REPS, fits=None, projection=False):
    heads = HEADS[:2] if projection else HEADS
    fit_ids = list(product(SEEDS, FOLDS)) if fits is None else list(fits)
    lookup = {f: i for i, f in enumerate(fit_ids)}
    names = sorted({r["sample_id"] for r in rows})
    index = {sid: i for i, sid in enumerate(names)}
    fields = [k for k in rows[0] if k not in KEYS]
    shape = (len(names), len(heads), len(fit_ids))
    if len(rows) != int(np.prod(shape)):
        raise ValueError("Incomplete external comparison")
    values = np.full((*shape, len(fields)), -1.0)
    for r in rows:
        point = (
            index[r["sample_id"]],
            heads.index(r["variant"]),
            lookup[int(r["seed"]), int(r["fold"])],
        )
        values[point] = [int(r[k]) for k in fields]
    if (values < 0).any():
        raise ValueError("Negative counts or duplicate image, head and fit")
    for j, k in enumerate(fields):
        if k.endswith("_true") and not np.all(values[..., j] == values[:, :1, :1, j]):
            raise ValueError("Truth differs across matched fits")
        if k.startswith("ink_") and not np.array_equal(values[:, 0, :, j], values[:, 1, :, j]):
            raise ValueError("The projected head changed the silhouette")
    if np.any(values[:, 1:, :, fields.index("overlap_pred")] != 0):
        raise ValueError("Exclusive decisions cannot emit an overlap")

    def apply(w):
        totals = (w @ values.reshape(len(names), -1)).reshape((len(w), *shape[1:], len(fields)))
        d = dict(zip(fields, np.moveaxis(totals, -1, 0), strict=True))
        score = metrics(d)
        score["missing"] = 1 - ratio(d["ink_tp"], d["ink_true"])
        return np.stack([score[k] for k in MEASURES], axis=-1)

    point = apply(np.ones((1, len(names))))[0]
    # Compute a ratio separately for each model under the same image
    # multiplicities, then average 15 metrics. No pooled ensemble or
    # pseudo-replication by treating models as new test observations.
    draws = np.concatenate([apply(w).mean(2) for w in weights(names, reps=reps)], axis=0)
    if not np.isfinite(point).all() or not np.isfinite(draws).all():
        raise ValueError("Undefined held-out metric")
    stats = point.mean(1)
    summary = {"n": len(names), "fits_per_variant": len(fit_ids), "variants": {}, "contrasts": {}}
    for i, head in enumerate(heads):
        summary["variants"][head] = {
            k: interval(stats[i, j], draws[:, i, j]) for j, k in enumerate(MEASURES)
        }
        if i:
            delta = point[0] - point[i]
            summary["contrasts"]["overlap - " + head] = {
                k: {
                    **interval(stats[0, j] - stats[i, j], draws[:, 0, j] - draws[:, i, j]),
                    "positive_fits": int((delta[:, j] > 0).sum()),
                    "range": [float(delta[:, j].min()), float(delta[:, j].max())],
                }
                for j, k in enumerate(MEASURES)
            }
    return summary


def summarize(rows, meta, *, reps=REPS, projection=False):
    heads = HEADS[:2] if projection else HEADS
    result = {}
    for source in ("w", "k"):
        take = [r for r in rows if r["sample_id"].startswith(source + "-")]
        ids = {r["sample_id"] for r in take}
        if len(ids) != meta["images"][source] or ids.intersection(meta["kai_shared_with_project"]):
            raise ValueError("Source selection or exposure mismatch")
        result[source] = source_summary(take, reps=reps, projection=projection)
    if sum(v["n"] for v in result.values()) * len(heads) * len(FOLDS) * len(SEEDS) != len(rows):
        raise ValueError("Unexpected extra external image")
    return result
