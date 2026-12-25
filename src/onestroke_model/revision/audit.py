"""Verify all archived metrics and count independent units before writing tables."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from onestroke_model.revision.common import (
    QC,
    RESULTS,
    SEEDS,
    checked_glyph,
    glyph,
    labels,
    samples,
)
from onestroke_model.revision.protocol import DEV, PAPER, read_csv, save_csv, save_json
from onestroke_model.revision.render_groups import group
from onestroke_model.style_scoring import _dice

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
        verify_hash(
            Path("configs/paper_ijdar") / (r["experiment_name"] + ".yaml"), r["config_sha256"]
        )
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


def calibration():
    """Validate the chosen grid points against every archived validation curve."""
    base = PAPER / "task1"
    rows = []
    for r in read_csv(base / "results_per_seed.csv"):
        val = json.loads(
            (base / "formal_runs" / r["experiment_name"] / "thresholds_val.json").read_text()
        )
        thresholds = np.array(val["threshold_grid"])
        np.testing.assert_allclose(thresholds, np.linspace(0.1, 0.9, 17), rtol=0, atol=3e-8)
        for name, curve in val["dice_by_channel"].items():
            idx = int(np.argmax(curve))
            np.testing.assert_allclose(
                [thresholds[idx], curve[idx]],
                [val["best_thresholds"][name], val["best_dice"][name]],
                atol=1e-12,
                rtol=0,
            )
            if name == "keypoint":
                continue
            rows.append(
                {
                    "experiment": r["experiment_name"],
                    "channel": name,
                    "threshold": float(thresholds[idx]),
                    "selected": float(curve[idx]),
                    "at_050": float(curve[8]),
                    "at_085": float(curve[15]),
                    "at_090": float(curve[16]),
                }
            )
    if len(rows) != 90:
        raise ValueError("Require all 5 curves for 18 original runs")
    upper = [r["at_090"] - r["at_085"] for r in rows if r["threshold"] > 0.8999]
    return {
        "grid_hits": len(upper),
        "increment_on_upper_hits_min_median_max": np.quantile(upper, [0, 0.5, 1]).tolist(),
        "channels": rows,
    }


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


def near_duplicates():
    """Apply the archived image-and-channel criterion within each retained character."""
    records = {r["sample_id"]: r["split"] for r in read_csv(QC / "standard_splits_qc_v1.csv")}
    groups = defaultdict(list)
    for record in samples():
        groups[record["char_id"]].append(record["sample_id"])
    counts = Counter()
    high = {}
    peak = {}
    suspects = []
    comparisons = []
    for ids in groups.values():
        ink = {sid: glyph(sid) < 240 for sid in ids}
        size = {sid: int(mask.sum()) for sid, mask in ink.items()}
        for x, y in combinations(ids, 2):
            intersection = int(np.count_nonzero(ink[x] & ink[y]))
            d = 2 * intersection / (size[x] + size[y])
            paired = group(x) == group(y)
            if paired and records[x] != records[y]:
                raise ValueError("A rendering group spans the standard split")
            comparisons.append(
                {
                    "first": x,
                    "second": y,
                    "n_first": size[x],
                    "n_second": size[y],
                    "intersection": intersection,
                    "same_group": int(paired),
                }
            )
            kinds = ["all"]
            if {records[x], records[y]} == {"train", "test"}:
                kinds.append("train_test")
            if records[x] == "test" and records[y] == "test":
                kinds.append("natural")
            for k in kinds:
                counts[k] += 1
                if d > high.get(k, -1):
                    high[k] = d
                    peak[k] = [x, y]
            # The original criterion requires passing both tests. No mask
            # calculation is needed when the raw foreground test fails.
            if d >= 0.995:
                a, b = labels(x), labels(y)
                mask_dice = np.mean([_dice(a[..., j], b[..., j]) for j in range(6)])
                if mask_dice >= 0.995:
                    suspects.append([x, y, d, float(mask_dice)])
    nested = [r["intersection"] / min(r["n_first"], r["n_second"]) for r in comparisons]
    first = [r for r in comparisons if r["same_group"] and r["first"].endswith("/19")]
    other = [r for r in comparisons if r["same_group"] and not r["first"].endswith("/19")]
    save_csv(RESULTS / "within_character_screen.csv", comparisons)
    return {
        "render_groups": len(set(map(group, records))),
        "linked_cases": len(first) + len(other),
        "test_links": len(first),
        "validation_links": len(other),
        "test_min_containment": min(
            r["intersection"] / min(r["n_first"], r["n_second"]) for r in first
        ),
        "val_min_containment": min(
            r["intersection"] / min(r["n_first"], r["n_second"]) for r in other
        ),
        "containment_ge_095": sum(v >= 0.95 for v in nested),
        "ungrouped_ge_095": sum(
            v >= 0.95 and not r["same_group"] for r, v in zip(comparisons, nested, strict=True)
        ),
        "ungrouped_ge_090": sum(
            v >= 0.9 and not r["same_group"] for r, v in zip(comparisons, nested, strict=True)
        ),
        "within_character_pairs": dict(counts),
        "max_raw_dice": high,
        "at_max": peak,
        "suspects": suspects,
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


def compare_restoration(report, regenerated):
    """Validate a second restoration against the frozen contracts and split IDs."""
    raw = json.loads(report.read_text(encoding="utf-8"))
    from onestroke_model.data.legacy_gt_recovery import LEGACY_ARCHIVE_SHA256

    if raw["archive_sha256"] != LEGACY_ARCHIVE_SHA256 or raw["status"] != "VERIFIED":
        raise ValueError("Unverified acquisition archive")
    if (
        not raw["stacked_equals_independent_for_all_complete_samples"]
        or not raw["binary_masks_for_all_complete_samples"]
    ):
        raise ValueError("The binary arrays and six-channel stacks must agree")
    if raw["labels_generated_or_fabricated"] or raw["reference_cache_used_as_ground_truth"]:
        raise ValueError("Unexpected target source")
    matched = {}
    for name in (
        "standard_splits_qc_v1.csv",
        "character_disjoint_splits_qc_v1.csv",
        "manifest_qc_v1.csv",
        "dataset_qc_exclusion_contract_v1.csv",
    ):
        a, b = read_csv(QC / name), read_csv(regenerated / name)
        if name == "manifest_qc_v1.csv":
            # Root directories differ for independent restorations. Require identical
            # relative paths and reject paths outside the declared source root.
            roots = (Path("data/legacy_gt_v1/output_img"), Path(raw["dataset_root"]))
            for rows, root in zip((a, b), roots, strict=True):
                for row in rows:
                    for field, value in row.items():
                        if field.endswith("_path") or field == "sample_dir":
                            row[field] = (
                                Path(value).resolve().relative_to(root.resolve()).as_posix()
                            )
        if a != b:
            raise ValueError("Different QC population, split or exclusions in " + name)
        matched[name] = len(a)
    f = "dataset_qc_audit_v1.csv"
    a, b = read_csv(QC / f), read_csv(regenerated / f)
    if len(a) != 840:
        raise ValueError("Missing input samples")
    changed = []
    for old, new in zip(a, b, strict=True):
        fields = {k for k in old if old[k] != new[k]}
        if fields:
            if fields - {"image_gt_ink_iou", "image_pixel_sha256", "duplicate_group_id"} or old[
                "sample_id"
            ] not in {"37/10", "37/11"}:
                raise ValueError(f"Unexpected change to {old['sample_id']} in {fields}")
            if (
                new["image_pixel_sha256"]
                != "61dca3bbddb6a4e7ec8c1441d351520ae4589a45ed3094c86323eec8799f83c6"
            ):
                raise ValueError("Unexpected JPEG decoder variant")
            changed.append(
                {
                    "sample_id": old["sample_id"],
                    "old_iou": float(old["image_gt_ink_iou"]),
                    "decoded_iou": float(new["image_gt_ink_iou"]),
                    "old_hash": old["image_pixel_sha256"],
                    "decoded_hash": new["image_pixel_sha256"],
                    "decision": old["decision"],
                }
            )
    result = {
        k: raw[k]
        for k in (
            "archive_sha256",
            "total_sample_count",
            "complete_gt_sample_count",
            "incomplete_sample_count",
            "fully_array_verified_sample_count",
            "binary_masks_for_all_complete_samples",
            "stacked_equals_independent_for_all_complete_samples",
            "excluded_character_ids",
        )
    }
    result.update(
        {
            "matched_contract_rows": matched,
            "same_mask_digests": len(a),
            "same_qc_decisions": len(a),
            "same_image_digests": len(a) - len(changed),
            "decoder_changes": changed,
        }
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--restoration-report",
        type=Path,
        default=Path("artifacts/data_recovery/verification_report.json"),
    )
    parser.add_argument("--replay-qc", type=Path, default=Path("artifacts/revision_qc"))
    args = parser.parse_args()
    restoration = compare_restoration(args.restoration_report, args.replay_qc)
    save_json(RESULTS / "restoration.json", restoration)
    save_json(RESULTS / "calibration.json", calibration())
    save_json(RESULTS / "near_duplicates.json", near_duplicates())
    print("Restoration", restoration["same_mask_digests"], restoration["same_image_digests"])
    result = {"formal": archived(), "cohort": cohort(), "labels": labels_audit()}
    save_json(RESULTS / "audit.json", result)
    print(result["cohort"], result["labels"])
    for r in result["formal"]:
        print(r["split"], r["model"], r["upper_grid_hits"], "of 15 boundary thresholds")


if __name__ == "__main__":
    main()
