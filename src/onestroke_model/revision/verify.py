"""Fast, image-free checks of the released evidence. No weights, training or network."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from collections import Counter

import numpy as np
from scipy.stats import rankdata

from onestroke_model.revision import identity
from onestroke_model.revision.allocation_summary import summarize
from onestroke_model.revision.audit import archived, cohort
from onestroke_model.revision.budget_design import BUDGETS, limited_indices
from onestroke_model.revision.common import RESULTS, SEEDS, fold_of, samples
from onestroke_model.revision.pixels import metrics
from onestroke_model.revision.protocol import DEV, DIRECT, read_csv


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


def check_original():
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


def check_crossfit():
    rows = read_csv(RESULTS / "character_counts.csv")
    d = data("crossfit_segmentation")
    log = data("crossfit_training")
    expected = {
        (v, s, f)
        for v in ("overlap", "no_boundary", "no_endpoint", "exclusive")
        for s in SEEDS
        for f in range(5)
    }
    if len(log) != 60 or {(r["variant"], r["seed"], r["fold"]) for r in log} != expected:
        raise ValueError("Missing auxiliary fit")
    if len({r["checkpoint"] for r in log}) != 60 or len({r["input_sha256"] for r in log}) != 1:
        raise ValueError("Unexpected checkpoint or input reuse")
    ids = [r["sample_id"] for r in samples()]
    if len(rows) != 600:
        raise ValueError("Expected 5 heads, 3 seeds and 40 identities")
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
                    eq(np.mean(v), summary["estimates"][k]["estimate"])


def check_attribution():
    rows = read_csv(RESULTS / "heldout_allocations.csv")
    expected = {
        (r["candidate"], r["reference"], r["char"])
        for r in read_csv(RESULTS / "natural_allocations.csv")
    }
    if len(rows) != 1800 or expected != {(r["candidate"], r["reference"], r["char"]) for r in rows}:
        raise ValueError("Cross-fitted comparisons on different pairs")
    d = data("heldout_allocations")
    report = summarize(rows)
    for k in ("pairs", "pixels", "crossings", "pairs_with_crossings"):
        eq(d[k], report[k])
    for kind in ("variants", "contrasts"):
        for key, values in report[kind].items():
            for k, stat in values.items():
                eq(d[kind][key][k]["estimate"], stat["estimate"])
                eq(d[kind][key][k]["ci95"], stat["ci95"])
    for variant in ("exclusive", "single_label_decode"):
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
    if "project" in domains:
        nat = read_csv(RESULTS / "natural_allocations.csv")
        if Counter(r["char"] for r in nat) != Counter({str(i): 3 for i in range(40)}):
            raise ValueError("Unbalanced natural selection")
        compare_means(nat, data("natural"))
        stress = read_csv(RESULTS / "stress.csv")
        unique(stress, "sample_id", data("stress")["n"])
        compare_means(stress, data("stress")["statistics"])
        check_context("stress", stress)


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


def main():
    choices = (
        "budget",
        "basic",
        "features",
        "masks",
        "project",
        "external",
        "identity",
        "crossfit",
    )
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", nargs="+", choices=choices, default=choices)
    args = p.parse_args()
    for name in args.only:
        if name == "budget":
            check_budget()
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
            check_transfer({"w": 729, "k": 937})
        if name == "identity":
            check_galleries()
        if name == "crossfit":
            check_crossfit()
            check_attribution()
            check_scores("crossfit_scores", "crossfit_pairs")
        print(name, "OK", flush=True)


if __name__ == "__main__":
    main()
