"""Verify all archived metrics and count independent units before writing tables."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from onestroke_model.revision.common import QC, RESULTS, SEEDS, checked_glyph, samples
from onestroke_model.revision.protocol import DEV, PAPER, read_csv, save_json

METRICS = (
    "macro_dice",
    "macro_iou",
    "keypoint_f1",
    "boundary_f1",
    "keypoint_f1_tolerance_1",
    "keypoint_f1_tolerance_3",
    "keypoint_f1_tolerance_5",
)


def verify_hash(path, expected):
    content = path.read_bytes()
    lf = content.replace(b"\r\n", b"\n")
    if not any(
        hashlib.sha256(value).hexdigest() == expected
        for value in (content, lf, lf.replace(b"\n", b"\r\n"))
    ):
        raise ValueError(f"Unexpected source digest {path}")


def archived():
    base = PAPER / "task1"
    runs = read_csv(base / "results_per_seed.csv")
    parsed = defaultdict(list)
    summary = []
    if len({r["experiment_name"] for r in runs}) != 18 or len(runs) != 18:
        raise ValueError("Need all 18 independent training records")
    for r in runs:
        path = base / "formal_runs" / r["experiment_name"]
        verify_hash(path / "thresholds_val.json", r["thresholds_sha256"])
        verify_hash(path / "test_metrics.json", r["test_metrics_sha256"])
        test = json.loads((path / "test_metrics.json").read_text())
        val = json.loads((path / "thresholds_val.json").read_text())
        if not (
            test["split"] == "test"
            and val["calibration_split"] == "val"
            and test["formal_evaluation"]
            and val["formal_calibration"]
            and not test["max_batches"]
            and not val["max_batches"]
            and test["thresholds"] == val["best_thresholds"]
            and test["checkpoint"] == val["checkpoint"]
        ):
            raise ValueError(f"Unexpected evaluation provenance {path}")
        for kind in ("splits", "manifest", "qc_exclusions"):
            contract = test["data_contract"]
            verify_hash(QC / Path(contract[kind]).name, contract[kind + "_sha256"])
        if (
            test["data_contract"]["split_counts"]["test"]
            != {"main_qc": 120, "character_disjoint": 116}[r["split_name"]]
        ):
            raise ValueError("Unexpected test split")
        values = {k: float(test[k]) for k in METRICS[:4]}
        for rad in (1, 3, 5):
            values[f"keypoint_f1_tolerance_{rad}"] = float(
                test["keypoint_tolerance"][str(rad)]["f1"]
            )
        np.testing.assert_allclose(
            [float(r[k]) for k in METRICS], [values[k] for k in METRICS], rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            [
                values["macro_dice"],
                values["macro_iou"],
                values["boundary_f1"],
                values["keypoint_f1"],
            ],
            [
                np.mean(test["dice"][:5]),
                np.mean(test["iou"][:5]),
                np.mean(test["boundary_f1_per_channel"][:5]),
                test["dice"][5],
            ],
        )
        parsed[r["split_name"], r["model_name"]].append(
            (int(r["seed"]), values, test["dice"][:5], test["thresholds"])
        )
    for r in read_csv(base / "results_summary.csv"):
        group = parsed[r["split_name"], r["model_name"]]
        if len(group) != 3 or {s for s, *_ in group} != set(SEEDS):
            raise ValueError("Seed mismatch")
        result = {}
        for k in METRICS:
            arr = np.array([t[k] for _, t, _, _ in group])
            np.testing.assert_allclose(
                [arr.mean(), arr.std(ddof=1)],
                [float(r[k + "_mean"]), float(r[k + "_std"])],
                rtol=0,
                atol=1e-12,
            )
            result[k] = {
                "mean": float(arr.mean()),
                "sd": float(arr.std(ddof=1)),
                "range": [float(arr.min()), float(arr.max())],
            }
        ds = np.array([d for _, _, d, _ in group])
        summary.append(
            {
                "split": r["split_name"],
                "model": r["model_name"],
                "summary": result,
                "direction_dice_mean": ds.mean(0).tolist(),
                "direction_dice_sd": ds.std(0, ddof=1).tolist(),
                "upper_grid_hits": sum(
                    int(t[f"vec{c}"] > 0.8999) for _, _, _, t in group for c in range(1, 6)
                ),
            }
        )
    if len(summary) != 6:
        raise ValueError("Missing runs in summary")
    return summary


def cohort():
    pairs = read_csv(DEV)
    ids = [r[k + "_instance_id"] for r in pairs for k in ("candidate", "reference")]
    split = {r["sample_id"]: r["split"] for r in read_csv(QC / "standard_splits_qc_v1.csv")}
    joint = Counter(
        "-".join(sorted([split[r[k + "_instance_id"]] for k in ("candidate", "reference")]))
        for r in pairs
    )
    return {
        "n": len(pairs),
        "characters": len({r["char_id"] for r in pairs}),
        "distinct_samples": len(set(ids)),
        "appearance_counts": dict(Counter(Counter(ids).values())),
        "b2_exposure": dict(joint),
    }


def labels_audit():
    descriptors = []
    for row in samples():
        gray, mask = checked_glyph(row)
        n = mask[:, :, :5].sum(2)
        descriptors.append(
            [
                int((n > 0).sum()),
                int((n >= 2).sum()),
                int((n >= 3).sum()),
                int(mask[..., 5].sum()),
                int((mask[..., 5] & (n == 0)).sum()),
                int(n.max()),
                int((gray < 240).sum()),
            ]
        )
    values = np.asarray(descriptors)
    return {
        "n": len(values),
        "n_with_multilabel_pixels": int(np.sum(values[:, 1] > 0)),
        "maximum_active_families": int(values[:, 5].max()),
        "union_pixels": int(values[:, 0].sum()),
        "overlap_pixels": int(values[:, 1].sum()),
        "three_or_more": int(values[:, 2].sum()),
        "overlap_fraction": float(values[:, 1].sum() / values[:, 0].sum()),
        "endpoint_pixels": int(values[:, 3].sum()),
        "marker_outside_union": int(values[:, 4].sum()),
    }


def main():
    result = {"formal": archived(), "cohort": cohort(), "labels": labels_audit()}
    save_json(RESULTS / "audit.json", result)
    print(result["cohort"], result["labels"])
    for r in result["formal"]:
        print(r["split"], r["model"], r["upper_grid_hits"], "of 15 boundary thresholds")


if __name__ == "__main__":
    main()
