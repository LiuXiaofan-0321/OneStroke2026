"""Fast, image-free checks of the released evidence. No weights, training or network."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from onestroke_model.revision import (
    allocation_resolution,
    external_head_summary,
    group_sensitivity,
    identity,
    transfer_errors,
    withholding,
)
from onestroke_model.revision.allocation_summary import summarize
from onestroke_model.revision.audit import archived, calibration, cohort, verify_hash
from onestroke_model.revision.budget_design import BUDGETS, limited_indices
from onestroke_model.revision.common import QC, RESULTS, SEEDS, fold_of, samples
from onestroke_model.revision.pixels import metrics
from onestroke_model.revision.postfit import summary as summarize_fits
from onestroke_model.revision.protocol import DEV, DIRECT, PAPER, read_csv
from onestroke_model.revision.render_groups import group
from onestroke_model.revision.source_tiles import summarize as summarize_tiles


def data(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def eq(a, b):
    np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-10)


def mean(rows, k):
    return float(np.mean([float(r[k]) for r in rows]))


def rho(x, y):
    a = rankdata(np.asarray(x, float))
    b = rankdata(np.asarray(y, float))
    return np.corrcoef(a, b)[0, 1]


def unique(rows, key, n):
    if len(rows) != n or len({r[key] for r in rows}) != n:
        raise ValueError(f"Expected {n} unique {key} values")


def compare_nested(actual, saved):
    if isinstance(actual, dict):
        if actual.keys() != saved.keys():
            raise ValueError("Different statistical fields")
        for k, v in actual.items():
            compare_nested(v, saved[k])
    elif isinstance(actual, list):
        for a, b in zip(actual, saved, strict=True):
            compare_nested(a, b)
    elif actual is None or isinstance(actual, str):
        if actual != saved:
            raise ValueError("Unexpected missing value or identifier")
    else:
        eq(actual, saved)


def icc_from_aggregates(means, k, sum_of_squared_ratings, sum_of_squared_rater_totals):
    """Absolute agreement from the public means plus two anonymous sums."""
    means = np.asarray(means, dtype=float)
    n = len(means)
    correction = k * means.sum() ** 2 / n
    row = k * np.square(means - means.mean()).sum()
    col = sum_of_squared_rater_totals / n - correction
    resid = sum_of_squared_ratings - correction - row - col
    if min(row, col, resid) < -1e-10:
        raise ValueError("Impossible panel aggregates")
    a, b, e = row / (n - 1), col / (k - 1), resid / ((n - 1) * (k - 1))
    return (
        (a - e) / (a + (k - 1) * e + k * (b - e) / n),
        (a - e) / (a + (b - e) / n),
    )


def check_panel():
    """Verify identities and report consistency, without imputing any raw answers."""
    panel = data("original_panel")
    means = [float(r["human_mean"]) for r in read_csv(DEV)]
    for key, expected in {
        "matched_return_hashes": 3,
        "pairs": 150,
        "characters": 40,
        "repeat_pairs": 15,
        "repeat_characters": 15,
        "canonical_judgments": 450,
        "repeat_judgments": 45,
        "replicates": 10_000,
        "seed": 20261225,
    }.items():
        eq(panel[key], expected)
    a, b = icc_from_aggregates(means, 3, **panel["icc_sums"])
    eq(a, panel["icc"]["icc_A1"]["estimate"])
    eq(b, panel["icc"]["icc_Ak"]["estimate"])
    eq([round(a, 3), round(b, 3)], [0.448, 0.709])
    for k, expected in (("exact", 22 / 45), ("within_one", 42 / 45), ("mad", 26 / 45)):
        eq(panel["repeat"]["pooled"][k]["estimate"], expected)
        eq(
            np.mean(
                [
                    panel["repeat"][r][k]["estimate"]
                    for r in ("author_1", "author_2", "collaborator")
                ]
            ),
            expected,
        )
    eq(round(panel["repeat"]["pooled"]["qwk"]["estimate"], 3), 0.634)
    if len(panel["between"]) != 3:
        raise ValueError("Incomplete pairwise reader agreement")
    for stats in (
        *panel["association"].values(),
        panel["collaborator_without_group_reuse"]["spearman"],
        panel["collaborator_within"]["agreement"],
        panel["author_refit"],
    ):
        for k, estimate in stats.items():
            if " - " in k:
                lhs, rhs = k.split(" - ")
                eq(stats[lhs]["estimate"] - stats[rhs]["estimate"], estimate["estimate"])
    for k, stats in panel["differences_by_role"].items():
        for name, s in stats.items():
            lhs, rhs = name.split(" - ")
            eq(
                panel["association"][lhs][k]["estimate"] - panel["association"][rhs][k]["estimate"],
                s["estimate"],
            )
    for k in ("asds", "direct", "coverage", "production", "xfit"):
        target = data("crossfit_scores" if k == "xfit" else "development")["spearman"]
        compare_nested(panel["association"]["panel"][k], target[k])
    for v in panel["author_refit"]["full_sample_weights_grid_polar_projection"].values():
        eq(sum(v), 1)
        eq(np.rint(np.array(v) * 40), np.array(v) * 40)
    eq(panel["collaborator_without_group_reuse"]["n"], 117)
    eq(
        panel["collaborator_within"]["comparisons"]
        + panel["collaborator_within"]["tied_judgments"],
        210,
    )

    def check_intervals(t):
        if not isinstance(t, dict):
            return
        if "estimate" in t:
            eq(t["valid_draws"], panel["replicates"])
            low, high = t["ci95"]
            if not -1.00001 <= low <= high <= 4.00001:
                raise ValueError("Invalid agreement or correlation bounds")
        for child in t.values():
            check_intervals(child)

    check_intervals(panel)


def check_groups():
    rows = read_csv(RESULTS / "within_character_screen.csv")
    audit = data("near_duplicates")
    split = {r["sample_id"]: r["split"] for r in read_csv(QC / "standard_splits_qc_v1.csv")}
    ids = [r["first"] for r in rows] + [r["second"] for r in rows]
    if set(ids) != set(split) or len(set(map(group, ids))) != 690:
        raise ValueError("Incorrect screened set")
    if len(rows) != 7070 or len({tuple(sorted((r["first"], r["second"]))) for r in rows}) != 7070:
        raise ValueError("Missing or duplicated screen")
    containment = []
    for r in rows:
        x, y = r["first"], r["second"]
        if x == y or x.split("/")[0] != y.split("/")[0]:
            raise ValueError("Screen includes different characters or a self-pair")
        linked = group(x) == group(y)
        if int(r["same_group"]) != int(linked) or (linked and split[x] != split[y]):
            raise ValueError("Group assignment or split changed")
        containment.append(int(r["intersection"]) / min(int(r["n_first"]), int(r["n_second"])))
    eq(sum(v >= 0.95 for v in containment), audit["containment_ge_095"])
    eq(sum(int(r["same_group"]) for r in rows), audit["linked_cases"])
    compare_nested(group_sensitivity.base(), data("group_sensitivity"))


def check_sources():
    # All public hashes with physical copies, plus the pinned hashes for
    # the external archive and B2 checkpoint. The blind key is private.
    table = Path("paper/ESM_1.tex").read_text(encoding="utf-8")
    parts = re.findall(r"\\texttt\{([0-9a-f]{32})\}", table)
    if len(parts) != 24:
        raise ValueError("Unexpected provenance table")
    codes = [a + b for a, b in zip(parts[::2], parts[1::2], strict=True)]
    pinned = {
        1: QC / "dataset_qc_exclusion_contract_v1.csv",
        2: PAPER / "character_disjoint/splits_character_disjoint.csv",
        3: QC / "character_disjoint_splits_qc_v1.csv",
        4: PAPER / "task1/results_per_seed.csv",
        5: PAPER / "task1/checkpoint_manifest.csv",
        6: Path("references/cache/segformer_b2_v1/index.json"),
        9: PAPER / "spatial_score_development/frozen_spatial_score_v1.json",
        10: PAPER / "spatial_score_development/development_report.json",
        11: PAPER / "direct_ink_asds/direct_ink_asds_report.json",
    }
    for index, path in pinned.items():
        verify_hash(path, codes[index])
    manifest = json.loads(pinned[6].read_text())
    restored = data("restoration")
    if restored["archive_sha256"] != codes[0] or manifest["checkpoint_sha256"] != codes[7]:
        raise ValueError("Incorrect pinned hashes")
    if codes[8] not in Path("paper/supplementary/PROVENANCE.md").read_text(encoding="utf-8"):
        raise ValueError("Original blind key identifier changed")
    eq(restored["same_mask_digests"], 840)
    eq(restored["same_qc_decisions"], 840)
    if len(restored["decoder_changes"]) + restored["same_image_digests"] != 840:
        raise ValueError("Unaccounted JPEGs")


def check_tiles():
    rows = read_csv(RESULTS / "source_tiles.csv")
    unique(rows, "sample_id", 840)
    old = {r["sample_id"]: r for r in read_csv(QC / "dataset_qc_audit_v1.csv")}
    if any((old[r["sample_id"]]["decision"] == "KEEP") != bool(int(r["kept"])) for r in rows):
        raise ValueError("Tile audit does not match sample IDs")
    retained = [r for r in rows if int(r["kept"])]
    details = data("source_tiles")
    for k, r in (("complete", rows), ("qc", retained)):
        if summarize_tiles(r) != details[k]:
            raise ValueError("Unexpected tile replay values")
    eq(details["qc"]["marker_recorded"], data("audit")["labels"]["endpoint_pixels"])
    sensitivity = data("tile_sensitivity")
    pairs = read_csv(RESULTS / "tile_pairs.csv")
    unique(pairs, "pair_id", 150)
    human = {r["source_pair_id"]: r["human_mean"] for r in read_csv(DEV)}
    y = [human[r["pair_id"]] for r in pairs]
    assoc = {}
    for name, d in sensitivity["human"].items():
        if " - " in name:
            a, b = name.split(" - ")
            val = assoc[a] - assoc[b]
        else:
            val = rho([r[name] for r in pairs], y)
        assoc[name] = val
        eq(val, d["estimate"])
    tile_pixels = read_csv(RESULTS / "tile_pixels.csv")
    for name in ("archived", "replayed"):
        sub = [r for r in tile_pixels if r["variant"] == name]
        unique(sub, "sample_id", 120)
        total = {
            k: sum(int(r[k]) for r in sub)
            for k in sub[0]
            if k not in ("cluster", "sample_id", "seed", "variant")
        }
        for k, v in metrics(total).items():
            eq(v, sensitivity["project"][name][k]["estimate"])
    eq(
        sensitivity["project"]["archived"]["macro"]["estimate"],
        data("transfer_project")["main"]["macro"]["estimate"],
    )


def check_original():
    check_sources()
    if calibration() != data("calibration"):
        raise ValueError("Calibration curves changed")
    original = data("audit")
    if json.loads(json.dumps(cohort())) != original["cohort"]:
        raise ValueError("Pair ledger changed")
    for live, record in zip(archived(), original["formal"], strict=True):
        if (live["model"], live["split"]) != (record["model"], record["split"]):
            raise ValueError("Wrong archived model")
        eq(live["direction_dice_mean"], record["direction_dice_mean"])
        for k, v in live["summary"].items():
            eq(v["mean"], record["summary"][k]["mean"])
            eq(v["sd"], record["summary"][k]["sd"])
    d = read_csv(DEV)
    unique(d, "source_pair_id", 150)
    if any(
        fold_of(r["candidate_instance_id"]) != int(r["group_cv_fold"])
        or fold_of(r["reference_instance_id"]) != int(r["group_cv_fold"])
        for r in d
    ):
        raise ValueError("Fold mismatch")
    eq(
        rho([r["human_mean"] for r in d], [r["spatial_group_cv_oof_score"] for r in d]),
        data("refit")["rho"]["estimate"],
    )
    sampling = data("sampling")
    if sampling["same_as_original"] != 150 or sampling["pool"] != 400:
        raise ValueError("Unexpected sampling frame")
    eq(sampling["max_score_error"], 0)


def check_scores(name, table):
    d = data(name)
    rows = read_csv(RESULTS / (table + ".csv"))
    unique(rows, "pair_id", 150)
    development = {r["source_pair_id"]: r for r in read_csv(DEV)}
    if "direct" not in rows[0]:
        direct = {r["source_pair_id"]: r["direct_ink_asds_score"] for r in read_csv(DIRECT)}
        for r in rows:
            r["direct"] = direct[r["pair_id"]]
    y = [development[r["pair_id"]]["human_mean"] for r in rows]
    observed = {}
    for k in d["spearman"]:
        if " - " in k:
            a, b = k.split(" - ")
            observed[k] = observed[a] - observed[b]
        else:
            x = [
                development[r["pair_id"]]["spatial_group_cv_oof_score"] if k == "oof" else r[k]
                for r in rows
            ]
            observed[k] = rho(x, y)
        eq(observed[k], d["spearman"][k]["estimate"])
        if d["spearman"][k]["valid_draws"] != 10000:
            raise ValueError(f"Unexpected resampling count for {k}")


def check_masks():
    raw = gzip.decompress((RESULTS / "mask_observations.csv.gz").read_bytes()).decode()
    rows = list(csv.DictReader(io.StringIO(raw)))
    if len(rows) != 8400 or len({(r["ref"], r["edit"], r["level"]) for r in rows}) != 8400:
        raise ValueError("Incomplete intervention ledger")
    valid = [r for r in rows if r["eligible"] == "1"]
    diag = data("diagnostics")
    if len(valid) != 7604 or len(valid) != diag["valid"]:
        raise ValueError("Inconsistent eligibility")
    local = [r for r in valid if r["diagnostic_has_cells"] == "1"]
    if len(local) != 4000:
        raise ValueError("Unexpected local subset")
    for k, d in diag["edits"]["statistics"].items():
        if " - " not in k:
            eq(mean(local, "diagnostic_" + k), d["estimate"])
    for k, d in data("extent")["local"]["statistics"].items():
        if " - " in k:
            continue
        alias = {
            "reported": "diagnostic_reported",
            "k": "diagnostic_k",
            "old_hit": "diagnostic_hit",
            "change_warp": "refined_warp_changed",
            "old_iou": "diagnostic_iou",
            "old_exact": "diagnostic_exact",
        }
        eq(mean(local, alias.get(k, k)), d["estimate"])
    compare_nested(summarize_fits(rows), data("postfit"))
    aligned = data("registration")
    for family in ("nuisance", "structural"):
        sub = [r for r in valid if r["family"] == family]
        for k in ("none", "translation", "constrained", "wide_fine"):
            eq(mean(sub, k), aligned[family]["statistics"][k]["estimate"])
        eq(mean(sub, "extra"), data("extent")[family]["statistics"]["new_drop"]["estimate"])
        for contrast in read_csv(RESULTS / "alignment_primary.csv"):
            if contrast["family"] == family:
                k = "none" if contrast["comparison"].endswith("no_alignment") else "wide_coarse"
                eq(mean(sub, k), float(contrast["comparator_mean"]))
                eq(mean(sub, "constrained"), float(contrast["current_mean"]))
    deltas = [float(r["constrained"]) - float(r["coverage"]) for r in valid]
    correction = data("historical")["correction"]
    for op in ("min", "mean", "max"):
        eq(getattr(np, op)(deltas), correction[op])
    for r in valid:
        if r["family"] == "structural":
            eq(float(r["none"]), float(r["extra"]))
    if (
        sum(int(r["raster_loss"]) for r in valid)
        != len(valid) - aligned["no_raster_loss"]["n"] - 4800
    ):
        raise ValueError("Raster-loss audit mismatch")


def check_crossfit(*, expanded=False):
    training = ("overlap", "no_boundary", "no_endpoint", "exclusive") if expanded else ("overlap",)
    stem = "crossfit" if expanded else "projection"
    base = "character_counts" if expanded else "projection_counts"
    rows = read_csv(RESULTS / (base + ".csv"))
    d = data(stem + "_segmentation")
    log = data(stem + "_training")
    expected = {(v, s, f) for v in training for s in SEEDS for f in range(5)}
    if len(log) != len(expected) or {(r["variant"], r["seed"], r["fold"]) for r in log} != expected:
        raise ValueError("Missing auxiliary fit")
    if (
        len({r["checkpoint"] for r in log}) != len(expected)
        or len({r["input_sha256"] for r in log}) != 1
    ):
        raise ValueError("Unexpected checkpoint or input reuse")
    ids = [r["sample_id"] for r in samples()]
    if len(rows) != (len(training) + 1) * len(SEEDS) * 40 or set(d["variants"]) != set(training) | {
        "single_label_decode"
    }:
        raise ValueError("Unexpected decoder, seed or character counts")
    for fit in log:
        nt = sum(fold_of(sid) == fit["fold"] for sid in ids)
        if (fit["epochs"], fit["test_n"], fit["train_n"]) != (40, nt, len(ids) - nt):
            raise ValueError("Incorrect training schedule or cohort")
        held = set(fit["test_chars"])
        if held & set(fit["train_chars"]) or held | set(fit["train_chars"]) != set(range(40)):
            raise ValueError("Character leakage")
        if held != {i for i in range(40) if fold_of(str(i)) == fit["fold"]}:
            raise ValueError("Inconsistent fold")
    check_per_seed(rows, d)
    grouped_rows = read_csv(RESULTS / (base + "_grouped.csv"))
    check_per_seed(grouped_rows, data(stem + "_grouped"))
    for records, saved in [(rows, d), (grouped_rows, data(stem + "_grouped"))]:
        for r in records:
            if r["variant"] == "single_label_decode" and int(r["overlap_pred"]) != 0:
                raise ValueError("Projection emitted overlapping labels")
        label = "overlap - single_label_decode"
        eq(saved["contrasts"][label]["ink"]["estimate"], 0)
        for k in ("macro", "overlap", "ink", "exact_overlap", "exact_singleton"):
            eq(
                saved["variants"]["overlap"]["estimates"][k]["estimate"]
                - saved["variants"]["single_label_decode"]["estimates"][k]["estimate"],
                saved["contrasts"][label][k]["estimate"],
            )
    compare_nested(group_sensitivity.panel(crossfit=True), data("group_sensitivity_predicted"))


def check_budget():
    logs = data("budget_training")
    rows = read_csv(RESULTS / "budget_counts.csv")
    if len(logs) != 30 or len(rows) != 240:
        raise ValueError("Incomplete budget comparison")
    schedule = {(r["per_character"], r["seed"], r["fold"]): r for r in logs}
    ids = [r["sample_id"] for r in samples()]
    if len({r["checkpoint"] for r in logs}) != 30 or len({r["input_sha256"] for r in logs}) != 1:
        raise ValueError("Check unique budget checkpoints and common inputs")
    for fold in range(5):
        train = [i for i, x in enumerate(ids) if fold_of(x) != fold]
        for seed in SEEDS:
            seq = None
            for budget in BUDGETS:
                r = schedule[budget, seed, fold]
                current = [ids[i] for i in limited_indices(ids, train, seed, budget)]
                if current != r["epoch_presentations"] or r["train_n"] != len(set(current)):
                    raise ValueError("Unexpected labeled subset")
                order = [int(k.split("/")[0]) for k in current]
                if seq is not None and order != seq:
                    raise ValueError("Mismatch in training character order")
                seq = order
                if (
                    r["variant"] != "overlap"
                    or r["epochs"] != 40
                    or r["updates"] != 40 * ((len(seq) + 7) // 8)
                ):
                    raise ValueError("Unequal budget schedule")
                if set(r["test_chars"]) != set(range(40)) - set(seq) or r["test_n"] != len(
                    ids
                ) - len(train):
                    raise ValueError("Overlapping characters in budget study")
    check_per_seed(rows, data("budget_segmentation"))


def check_per_seed(rows, d):
    for variant, summary in d["variants"].items():
        for j, seed in enumerate(sorted(SEEDS)):
            sub = [r for r in rows if r["variant"] == variant and int(r["seed"]) == seed]
            unique(sub, "cluster", 40)
            totals = {
                k: sum(int(r[k]) for r in sub)
                for k in sub[0]
                if k not in ("seed", "variant", "cluster") and sub[0][k]
            }
            ratios = metrics(totals)
            for k, v in summary["per_seed"].items():
                if v[j] is not None:
                    eq(ratios[k], v[j])
                    if None not in v:
                        eq(np.mean(v), summary["estimates"][k]["estimate"])
                elif np.isfinite(ratios[k]):
                    raise ValueError("A valid seed metric was omitted")


def check_attribution(*, expanded=False):
    prefix = "heldout" if expanded else "projection"
    variants = 5 if expanded else 2
    rows = read_csv(RESULTS / (prefix + "_allocations.csv"))
    expected = {
        (r["candidate"], r["reference"], r["char"])
        for r in read_csv(RESULTS / "natural_allocations.csv")
    }
    if len(rows) != 360 * variants or expected != {
        (r["candidate"], r["reference"], r["char"]) for r in rows
    }:
        raise ValueError("Cross-fitted comparisons on different pairs")
    d = data(prefix + "_allocations")
    report = summarize(rows)
    reduced = [
        r
        for r in rows
        if group(group_sensitivity.sid(r["candidate"]))
        != group(group_sensitivity.sid(r["reference"]))
    ]
    if len(reduced) != 240 * variants:
        raise ValueError("Unexpected filtered allocation count")
    compare_nested(summarize(reduced), data(prefix + "_between_groups"))
    for k in ("pairs", "pixels", "crossings", "pairs_with_crossings"):
        eq(d[k], report[k])
    for kind in ("variants", "contrasts"):
        for key, values in report[kind].items():
            for k, stat in values.items():
                eq(d[kind][key][k]["estimate"], stat["estimate"])
                eq(d[kind][key][k]["ci95"], stat["ci95"])
    for variant in ("exclusive", "single_label_decode") if expanded else ("single_label_decode",):
        if d["variants"][variant]["crossing_agreement"]["estimate"] > 0.5 + 1e-10:
            raise ValueError("Infeasible single-label result")


def compare_means(rows, values):
    for k, v in values.items():
        if " - " in k:
            a, b = k.split(" - ")
            value = mean(rows, a) - mean(rows, b)
        else:
            value = mean(rows, k)
        eq(value, v["estimate"])


def check_pixels(rows, removed, d, domain):
    unique(rows, "sample_id", d["n"])
    unique(removed, "sample_id", d["eligible"])
    if len(removed) + d["skipped"] != len(rows):
        raise ValueError(f"Unexplained loss for {domain}")
    cohorts = {r["sample_id"]: (r["cluster"], r["empty_records"]) for r in rows}
    for r in removed:
        if cohorts[r["sample_id"]] != (r["cluster"], r["empty_records"]):
            raise ValueError("Mismatched segmentation and deletion cohorts")
        for method in ("extra", "standard"):
            eq(int(r[method + "_attributed"]), int(r[method + "_predicted_label"] == r["family"]))
            eq(int(r[method + "_svm"]), int(r[method + "_svm_label"] == r["family"]))
            eq(
                int(r[method + "_joint"]),
                int(r[method + "_attributed"]) * int(r[method + "_top_cell"]),
            )
    for prefix in ["main"] if domain == "project" else ["main", "without16", "basic"]:
        totals = {
            k.removeprefix(prefix + "_"): sum(int(r[k]) for r in rows)
            for k in rows[0]
            if k.startswith((prefix + "_", "direct_"))
        }
        values = metrics(totals)
        if prefix == "basic":
            eq(np.mean([values[f"d{i}"] for i in range(1, 5)]), d["basic_macro4"]["estimate"])
        else:
            for k, item in d[prefix].items():
                if item["estimate"] is not None:
                    eq(values[k], item["estimate"])
    for c, n in d["family_counts"].items():
        block = [r for r in removed if r["family"] == c]
        eq(len(block), n)
        if n:
            for k, v in d["by_family"].items():
                eq(mean(block, k), v["accuracy"][int(c) - 1])
    compare_means(removed, d["removal"])


def check_context(domain, primary):
    rows = read_csv(RESULTS / f"context_{domain}.csv")
    d = data("context_" + domain)
    unique(rows, "sample_id", len(primary))
    old = {r["sample_id"]: r for r in primary}
    fields = [
        "cluster",
        "family",
        "standard_attributed",
        "extra_attributed",
        "standard_svm",
        "extra_svm",
    ]
    if any(r[k] != old[r["sample_id"]][k] for r in rows for k in fields):
        raise ValueError("Changed intervention or primary outcomes")
    compare_means(rows, d["statistics"])
    if domain == "k":
        clean = [r for r in rows if r["empty_records"] == "0"]
        eq(len(clean), d["without_empty"]["n"])
        compare_means(clean, d["without_empty"]["statistics"])


def check_granularity(natural):
    rows = read_csv(RESULTS / "allocation_resolution.csv")
    if len(rows) != 120:
        raise ValueError("Incomplete resolution test")
    for r, base in zip(rows, natural, strict=True):
        for key in ("candidate", "reference", "char"):
            if r[key] != base[key]:
                raise ValueError("Different natural comparison")
        k = np.array([int(r[f"n_{i}"]) for i in range(6)])
        eq(int(r["pixels"]), k.sum())
        eq(int(r["crossings"]), k[2:].sum())
        eq(k[0] / k.sum(), float(base["truth_unassigned"]))
        eq(float(r["ceiling_pixel"]), (k / np.maximum(1, np.arange(6))).sum() / k.sum())
        for field in ("trees", "attributed", "prior"):
            eq(float(r[field + "_cell"]), float(base["visible_" + field]))
    compare_nested(allocation_resolution.summary(rows), data("allocation_resolution"))


def check_transfer(domains):
    external = data("external_audit")
    for domain, n in domains.items():
        d = data("transfer_" + domain)
        rows = read_csv(RESULTS / f"pixels_{domain}.csv")
        unique(rows, "sample_id", n)
        removed = read_csv(RESULTS / f"removal_{domain}.csv")
        if domain != "project":
            a = external[domain]
            eq(len(rows), a["n"])
            eq(sum(int(r["empty_records"]) for r in rows), a["empty_masks"])
            eq(len(removed), a["eligible_deletions"])
            eq(len({r["cluster"] for r in rows}), n)
            if a["empty_masks"]:
                clean = [r for r in rows if r["empty_records"] == "0"]
                edited = [r for r in removed if r["empty_records"] == "0"]
                eq(len(clean), a["images_without_empty"])
                eq(len(edited), a["eligible_without_empty"])
                check_pixels(clean, edited, d["without_empty"], domain)
        check_pixels(rows, removed, d, domain)
        check_context(domain, removed)
        compare_nested(transfer_errors.summarize(domain), data("errors_" + domain))
    if "project" in domains:
        nat = read_csv(RESULTS / "natural_allocations.csv")
        if Counter(r["char"] for r in nat) != Counter({str(i): 3 for i in range(40)}):
            raise ValueError("Unbalanced natural selection")
        compare_means(nat, data("natural"))
        check_granularity(nat)
        stress = read_csv(RESULTS / "stress.csv")
        unique(stress, "sample_id", data("stress")["n"])
        compare_means(stress, data("stress")["statistics"])
        check_context("stress", stress)
        compare_nested(transfer_errors.summarize("stress"), data("errors_stress"))
        d = withholding.evaluate(stress)
        stored = data("withholding")["statistics"]
        for k, r in d["statistics"].items():
            eq(r["estimate"], stored[k]["estimate"])
            eq(r["ci95"], stored[k]["ci95"])


def check_external_heads(*, expanded=False):
    d = data("external_heads" if expanded else "external_projection")
    rows = external_head_summary.read_counts(
        None if expanded else RESULTS / "external_projection_counts.csv.gz"
    )
    info = d["metadata"]
    if (info["size"], info["canvas"], info["content"]) != (160, 512, 448):
        raise ValueError("Unexpected head transfer framing")
    audit = data("external_audit")
    shared = set(info["kai_shared_with_project"])
    if len(shared) != audit["k"]["unique_names_shared_with_project"]:
        raise ValueError("Incorrect number of shared identities")
    expected = set()
    for source in ("w", "k"):
        if info["sources"][source] != audit[source]["archive_sha256"]:
            raise ValueError("Different transfer data")
        if source == "w" or expanded:
            eligible = {
                r["sample_id"]
                for r in read_csv(RESULTS / f"pixels_{source}.csv")
                if int(r["empty_records"]) == 0
            }
        else:
            eligible = set(info["kai_shared_without_empty_masks"]) | {
                r["sample_id"] for r in rows if r["sample_id"].startswith("k-")
            }
        eq(len(eligible), audit[source]["images_without_empty"])
        expected.update(eligible - shared)
        eq(len(eligible - shared), info["images"][source])
        if source == "k" and set(info["kai_shared_without_empty_masks"]) != eligible & shared:
            raise ValueError("Unexpected shared identities among nonempty records")
    eq(len(expected), 729 + 433)
    expected_fits = {
        (r["variant"], r["seed"], r["fold"], r["checkpoint"])
        for r in data("crossfit_training" if expanded else "projection_training")
        if r["variant"] in ("overlap", "exclusive")
    }
    observed_fits = {(r["variant"], r["seed"], r["fold"], r["checkpoint"]) for r in d["fits"]}
    nfits = 30 if expanded else 15
    if expected_fits != observed_fits or len(expected_fits) != nfits or len(d["fits"]) != nfits:
        raise ValueError("External fits do not match the project ablations")
    if {r["sample_id"] for r in rows} != expected:
        raise ValueError("Incomplete external head sample")
    compare_nested(
        external_head_summary.summarize(rows, info, projection=not expanded), d["statistics"]
    )


def check_galleries():
    scores = read_csv(RESULTS / "historical_galleries.csv")
    d = data("historical_galleries")
    recomputed = identity.summarize(scores)
    for stat, count in (("dyads", 22), ("queries", 139), ("comparisons", 979)):
        eq(recomputed[stat], count)
        eq(d[stat], count)
    eq(recomputed["blank_parses"], d["blank_parses"])
    for k, item in recomputed["statistics"].items():
        eq(item["estimate"], d["statistics"][k]["estimate"])
        eq(item["ci95"], d["statistics"][k]["ci95"])


def check_repeated_panel(report):
    """Check the anonymous ICC and retest summaries without any private responses."""
    audit = report["response_audit"]
    panel = report["first_presentation"]
    if (
        report["presentations"],
        panel["canonical_n"],
        panel["character_n"],
        panel["n_evaluators"],
        panel["retest"]["n"],
    ) != (495, 150, 40, 3, 45) or report["replicates"] != 10000:
        raise ValueError("Unexpected repeated-panel sample")
    hist = np.asarray(audit["item_sum_histogram"], dtype=int)
    ratings = np.asarray(audit["first_frequencies_1_to_5"], dtype=int)
    items = np.repeat(np.arange(16), hist)
    levels = np.arange(1, 6)
    if len(items) != 150 or ratings.sum() != 450 or items.min() < 3:
        raise ValueError("Unexpected panel frequencies")
    eq(items.sum(), ratings @ levels)
    single, average = icc_from_aggregates(
        items / 3, 3, ratings @ (levels**2), audit["sum_of_squared_rater_totals"]
    )
    eq(single, panel["icc"]["icc_A1"]["estimate"])
    eq(average, panel["icc"]["icc_Ak"]["estimate"])
    table = np.asarray(audit["first_by_second"], dtype=int)
    if table.shape != (5, 5) or table.min() < 0 or table.sum() != 45:
        raise ValueError("Invalid retest table")
    distances = np.abs(levels[:, None] - levels)
    expected = np.outer(table.sum(1), table.sum(0)) / table.sum()
    retest = panel["retest"]["agreement"]
    eq(np.trace(table) / 45, retest["exact"]["estimate"])
    eq(table[distances <= 1].sum() / 45, retest["within_one"]["estimate"])
    eq((table * distances).sum() / 45, retest["mad"]["estimate"])
    eq(
        1 - (table * distances**2).sum() / (expected * distances**2).sum(),
        retest["qwk"]["estimate"],
    )
    for block in (
        report["score_comparisons"],
        report["one_per_distinct_response_vector"],
        report["legacy_key_sensitivity"]["score_comparisons"],
        report["median_sensitivity"],
    ):
        for key, stat in block.items():
            if " - " in key:
                a, b = key.split(" - ")
                eq(stat["estimate"], block[a]["estimate"] - block[b]["estimate"])
    for field in ("asds", "direct", "xfit"):
        compare_nested(panel["mean_rating_spearman"][field], report["score_comparisons"][field])


def check_cuda_tables():
    """Recompute uncertainty from the public counts, including the two new controls."""
    from onestroke_model.revision import head_scores, ink_support, paired_diagnostics
    from onestroke_model.revision.pixels import ablation

    hardware = data("cuda_hardware")
    models = data("crossfit_training") + data("budget_training")
    if len(models) != 90 or len({r["checkpoint"] for r in models}) != 90:
        raise ValueError("Missing or duplicated model across the two grids")
    if len({r["input_sha256"] for r in models}) != 1 or not hardware["device"].startswith("cuda:"):
        raise ValueError("Inconsistent CUDA cohort")
    steps = 0
    for m in models:
        if (m["device"], m["device_name"], m["torch"], m["epochs"]) != (
            hardware["device"],
            hardware["name"],
            hardware["torch"],
            40,
        ):
            raise ValueError("Mixed training environments")
        presentations = len(m["epoch_presentations"]) if "per_character" in m else m["train_n"]
        steps += 40 * ((presentations + 7) // 8)
    eq(steps, 205440)
    eq(hardware["updates"], steps)
    for table, summary, count, reference in (
        ("character_counts", "crossfit_segmentation", 769, "overlap"),
        ("character_counts_grouped", "crossfit_grouped", 690, "overlap"),
        ("budget_counts", "budget_segmentation", 769, "budget_4"),
    ):
        # One row per bootstrap unit. Empty endpoint fields mark a removed loss.
        rows = []
        for r in read_csv(RESULTS / (table + ".csv")):
            record = {k: v for k, v in r.items() if v != ""}
            rows.append({**record, "sample_id": r["cluster"], "seed": int(r["seed"])})
        report = ablation(rows, reference=reference)
        saved = data(summary)
        for v, details in report["variants"].items():
            eq(details.pop("n"), 40)
            eq(saved["variants"][v].pop("n"), count)
        compare_nested(report, saved)
    compare_nested(head_scores.summarize(read_csv(RESULTS / "head_pairs.csv")), data("head_scores"))
    for domain, n, m in (("project", 120, 120), ("w", 729, 728), ("k", 937, 936)):
        counts = read_csv(RESULTS / f"support_counts_{domain}.csv")
        edits = read_csv(RESULTS / f"support_edits_{domain}.csv")
        unique(edits, "sample_id", m)
        pixels = paired_diagnostics.indexed(read_csv(RESULTS / f"pixels_{domain}.csv"))
        if len(counts) != 3 * n or len(pixels) != n:
            raise ValueError("Incomplete decoder comparison")
        by_key = {(r["sample_id"], r["variant"]): r for r in counts}
        if set(by_key) != {(i, v) for i in pixels for v in ink_support.DECODERS}:
            raise ValueError("Changed decoder image set")
        for row in counts:
            base = pixels[row["sample_id"]]
            if any(row[k] != base[k] for k in ("cluster", "empty_records")):
                raise ValueError("Decoder comparison on different images")
            for k, v in row.items():
                if k.endswith("_true"):
                    eq(int(v), int(base["main_" + k]))
            if row["variant"] == "completed":
                frozen = by_key[row["sample_id"], "frozen"]
                restricted = by_key[row["sample_id"], "restricted"]
                # Completion supplies one family at previously empty ink pixels.
                # It cannot add a crossing or undo a correct off-ink crossing loss.
                for field in ("overlap_pred", "overlap_tp", "exact_overlap"):
                    if row[field] != restricted[field] or int(row[field]) > int(frozen[field]):
                        raise ValueError("Inconsistent crossing count under ink completion")
                for field in ("tp", "pred", "true"):
                    eq(int(row["ink_" + field]), int(base["direct_" + field]))
        compare_nested(ink_support.report(counts, edits), data("support_" + domain))
    compare_nested(paired_diagnostics.build(), data("paired_diagnostics"))


def main():
    choices = (
        "basic",
        "panel",
        "tiles",
        "groups",
        "features",
        "masks",
        "project",
        "external",
        "heads",
        "identity",
        "crossfit",
    )
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--only",
        nargs="+",
        choices=(*choices, "budget", "expanded", "b2-kai", "cuda-tables", "repeated-panel"),
        default=choices,
    )
    args = p.parse_args()
    for name in args.only:
        if name == "panel":
            check_panel()
        if name == "groups":
            check_groups()
        if name == "tiles":
            check_tiles()
        if name == "budget":
            check_budget()
        if name == "cuda-tables":
            check_cuda_tables()
        if name == "repeated-panel":
            check_repeated_panel(data("repeated_panel"))
        if name == "basic":
            check_original()
            check_scores("development", "development_ablations")
        if name == "features":
            check_scores("visual_features", "visual_features")
        if name == "masks":
            check_masks()
        if name == "project":
            check_transfer({"project": 120})
        if name == "external":
            check_transfer({"w": 729})
        if name == "b2-kai":
            check_transfer({"k": 937})
        if name == "expanded":
            check_crossfit(expanded=True)
            check_attribution(expanded=True)
            check_external_heads(expanded=True)
        if name == "heads":
            check_external_heads()
        if name == "identity":
            check_galleries()
        if name == "crossfit":
            check_crossfit()
            check_attribution()
            check_scores("crossfit_scores", "crossfit_pairs")
        print(name, "OK", flush=True)


if __name__ == "__main__":
    main()
