"""Rebuild manuscript and ESM tables directly from the analysis JSON files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper/tables"
STATS = ROOT / "artifacts/paper_ijdar/revision"
CHECK_ONLY = False
NL = r" \\"
MODELS = {"unet": "U-Net", "deeplabv3plus": "DeepLabV3+", "segformer": "SegFormer-B2"}
TASKS = {
    "overlap": "Overlapping",
    "single_label_decode": "Single-label decoding",
    "exclusive": "Exclusive softmax",
    "no_endpoint": "No endpoint loss",
    "no_boundary": "No boundary loss",
}


def load(name):
    return json.loads((STATS / f"{name}.json").read_text(encoding="utf-8"))


def number(x, dp=3):
    if x is None:
        return "--"
    return f"{x:.{dp}f}"


def estimate(d):
    return number(d["estimate"])


def ci(d):
    a, b = d["ci95"]
    return f"$[{a:.3f}, {b:.3f}]$"


def with_ci(d):
    value = estimate(d)
    if value.startswith("-"):
        value = "$" + value + "$"
    return value + " " + ci(d)


def table(name, caption, headers, rows, *, esm=False, compact=False, colspec=None):
    """Non-floating supplementary tables fit as indivisible blocks."""
    env = "table" if compact else "table*"
    top = (
        [
            r"\begin{center}\begin{minipage}{\linewidth}",
            r"\refstepcounter{table}",
            r"\noindent\textbf{Table \thetable.} " + caption + r"\par\smallskip",
        ]
        if esm
        else [rf"\begin{{{env}}}[t]", r"\caption{" + caption + "}"]
    )
    specs = colspec or ("l" + "r" * (len(headers) - 1))
    lines = top + [
        r"\label{tab:" + name.replace("_", "-") + "}",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + specs + r"@{}}",
        r"\toprule",
        " & ".join(headers) + NL,
        r"\midrule",
    ]
    for values in rows:
        if values is None:
            lines.append(r"\midrule")
        else:
            if len(values) != len(headers):
                raise ValueError(f"{name}: invalid table row")
            lines.append(" & ".join(values) + NL)
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\end{minipage}\end{center}" if esm else rf"\end{{{env}}}",
        ]
    )
    file = OUT / f"{name}.tex"
    content = "\n".join(lines) + "\n"
    if CHECK_ONLY:
        if file.read_text(encoding="utf-8") != content:
            raise SystemExit(f"Stale generated table {file}")
        print(file.name, "OK")
    else:
        file.write_text(content, encoding="utf-8")


def archived():
    data = load("audit")["formal"]
    rows = []
    for split, short in [("main_qc", "Standard"), ("character_disjoint", "Disjoint")]:
        if rows:
            rows.append(None)
        for model, label in MODELS.items():
            item = next(x for x in data if x["model"] == model and x["split"] == split)
            vals = [number(x) for x in item["direction_dice_mean"]]
            vals += [
                number(item["summary"][f"keypoint_f1_tolerance_{r}"]["mean"]) for r in (1, 3, 5)
            ]
            rows.append([short, label, *vals])
    table(
        "supplementary_families",
        r"Mean Dice for families 1--5 and endpoint-proxy F1 at radii 1, 3 and 5 pixels, averaged over the three original seeds. Disjoint denotes the character-disjoint split.",
        ["Split", "Model", "1", "2", "3", "4", "5", "F1(1)", "F1(3)", "F1(5)"],
        rows,
        esm=True,
        colspec="llrrrrrrrr",
    )


def panel_audit():
    d = load("original_panel")
    role = {
        "author_1": "Author A",
        "author_2": "Author B",
        "collaborator": "Collaborator",
        "pooled": "Pooled",
        "authors": "Author mean",
        "panel": "Panel mean",
        "median": "Panel median",
    }

    def fmt(x, dp=3):
        # Suppress negative zero from floating-point evaluation of kappa.
        return f"{x:.{dp}f}" if abs(x) >= 0.5 * 10 ** (-dp) else f"{0:.{dp}f}"

    def entry(stat, dp=3):
        a, b = stat["ci95"]
        return "$" + fmt(stat["estimate"], dp) + r"\;[" + fmt(a, dp) + ", " + fmt(b, dp) + "]$"

    rows = []
    for field in ("between", "repeat"):
        if rows:
            rows.append(None)
        for key, stat in d[field].items():
            which = " and ".join(role[part] for part in key.split(" / "))
            n = (
                d["pairs"]
                if field == "between"
                else d["repeat_judgments" if key == "pooled" else "repeat_pairs"]
            )
            rows.append(
                [
                    which,
                    str(n),
                    str(round(n * stat["exact"]["estimate"])),
                    str(round(n * stat["within_one"]["estimate"])),
                    estimate(stat["mad"]),
                    entry(stat["qwk"]),
                ]
            )
    table(
        "rater_reliability",
        r"Between-reader agreement on canonical pairs (top) and same-reader agreement on hidden repeats (bottom). Exact and within one point give counts. MAD is mean absolute difference. Quadratic weighted kappa has a 95\% character interval.",
        ["Readers", r"$n$", "Exact", r"Within $\pm1$", "MAD", r"Weighted $\kappa$"],
        rows,
        esm=True,
    )
    inputs = list(d["association"].items())
    comp = d["collaborator_without_group_reuse"]
    inputs.extend([("restricted", comp["spearman"]), ("refit", d["author_refit"])])
    role.update({"restricted": "No reuse", "refit": "Refitted"})
    predicted = "xfit" in d["association"]["panel"]
    for gap in (False, True):
        keys = ["asds", "direct"] if not gap else ["asds - direct"]
        header = [r"Recorded $-$ direct"] if gap else ["Recorded", "Direct"]
        if predicted:
            keys.append("xfit - direct" if gap else "xfit")
            header.append(r"Predicted $-$ direct" if gap else "Predicted")
        rows = []
        for name, stats in inputs:
            if name in ("authors", "restricted"):
                rows.append(None)
            rows.append(
                [
                    role[name],
                    *[entry(stats[k], 4 if gap else 3) if k in stats else "--" for k in keys],
                ]
            )
        table(
            "supplementary_role_contrasts" if gap else "supplementary_raters",
            (
                r"Paired differences between the correlations above. The 95\% intervals are pointwise. The same resampled characters are used on both sides of each comparison."
                if gap
                else r"ASDS association by reader or aggregation rule. Entries give Spearman $\rho$ and a 95\% interval. The last two rows use only the collaborator's judgments, first on 117 pairs without group reuse, then on all 150 with new weights trained on the two authors. Dashes mark untested combinations."
            ),
            ["Outcome", *header],
            rows,
            esm=True,
        )


def development():
    d = load("development")
    refit = load("refit")
    grouped = load("group_sensitivity")["panel"]["no_group_reuse"]["spearman"]
    s = d["spearman"]
    rows = []
    for key, title in [
        ("production", "Production"),
        ("coverage", "Coverage"),
        ("asds", "ASDS, recorded union"),
        ("direct", "ASDS, direct ink"),
        ("oof", "ASDS, refitted weights"),
    ]:
        main = refit["rho"] if key == "oof" else s[key]
        rows.append(
            [
                title,
                estimate(main),
                ci(main),
                with_ci(d["within"]["agreement"][key]),
                estimate(d["disjoint_spearman"][key]),
                estimate(grouped[key]),
            ]
        )
    if (STATS / "crossfit_scores.json").exists():
        extra = load("crossfit_scores")
        grouped_pred = load("group_sensitivity_predicted")["no_group_reuse"]["spearman"]
        for key, title in (
            ("xfit", "ASDS, predicted union"),
            ("xfit_coverage", "Coverage, predictions"),
            ("xfit_production", "Production, predictions"),
        ):
            v = extra["spearman"][key]
            rows.insert(
                -1,
                [
                    title,
                    estimate(v),
                    ci(v),
                    with_ci(extra["within"]["agreement"][key]),
                    estimate(extra["disjoint_spearman"][key]),
                    estimate(grouped_pred[key]),
                ],
            )
    table(
        "panel",
        r"Association with the mean of three ratings on 150 development pairs. Intervals resample characters. Concordance gives each character equal weight and uses 189 within-character comparisons. The last two columns use 130 pairs without image reuse and 117 without group reuse. The final row pools held-out predictions from the recorded masks and refits weights within each draw for the primary correlation interval.",
        [
            "Score",
            r"$\rho$",
            "95\\% CI",
            "Concordance [95\\% CI]",
            r"$\rho_{130}$",
            r"$\rho_{117}$",
        ],
        rows,
    )
    rows = []
    for key, title in [
        ("asds", "ASDS"),
        ("no_registration", "No registration"),
        ("centroid", "Only translation"),
        ("grid", "Grid"),
        ("polar", "Polar"),
        ("projection", "Projection"),
        ("omit_grid", "Omit grid"),
        ("omit_polar", "Omit polar"),
        ("omit_projection", "Omit projection"),
        ("equal", "Equal weights"),
        ("coverage", "Coverage"),
        ("no_endpoint", "Remove endpoint term"),
        ("no_direction", "Remove family term"),
        ("no_ink", "Remove ink term"),
        ("direction", "Active family Dice"),
        ("endpoint", "Endpoint-proxy F1"),
        ("iou", "Union IoU"),
        ("direct", "Direct ASDS"),
        ("direct_unaligned", "Direct, unaligned"),
        ("direct_centroid", "Direct, translation"),
        ("direct_reverse", "Direct, swap roles"),
        ("direct_iou", "Direct IoU"),
        ("chamfer", "Negative chamfer"),
        ("hausdorff95", "Negative HD95"),
        ("ssim", "SSIM"),
        ("hog", "HOG cosine"),
    ]:
        if key in ("coverage", "direct"):
            rows.append(None)
        rows.append([title, with_ci(s[key]), with_ci(d["within"]["agreement"][key])])
    table(
        "supplementary_scalar",
        r"Structural association and concordance on the development pairs. The first two blocks use recorded masks. The last block uses thresholded ink. Each cell gives an estimate and its 95\% interval.",
        ["Variant", r"Spearman $\rho$", "Concordance"],
        rows,
        esm=True,
    )
    rows = []
    for key, title in [
        ("asds - direct", "Recorded minus direct"),
        ("asds - no_registration", "Recorded minus unaligned"),
        ("asds - centroid", "Recorded minus translated"),
        ("asds - equal", "Recorded minus equal weights"),
        ("asds - polar", "Recorded minus polar alone"),
        ("coverage - production", "Coverage minus production"),
        ("coverage - no_direction", "Coverage minus no family term"),
        ("coverage - no_endpoint", "Coverage minus no endpoint term"),
        ("coverage - no_ink", "Coverage minus no ink term"),
        ("direct - direct_iou", "Direct minus IoU"),
        ("direct - chamfer", "Direct minus negative chamfer"),
        ("direct - hausdorff95", "Direct minus negative HD95"),
        ("direct - ssim", "Direct minus SSIM"),
        ("direct - hog", "Direct minus HOG"),
        ("direct - direct_reverse", "Direct minus swapped roles"),
    ]:
        rows.append([title, estimate(s[key]), ci(s[key])])
    rows.append(None)
    for key, title in [
        ("production_score", "Production"),
        ("coverage_aware_score", "Coverage"),
        ("polar_js_similarity", "Polar alone"),
        ("direct", "Direct ASDS"),
    ]:
        r = refit["refit_minus_" + key]
        rows.append(["Refitted OOF minus " + title, estimate(r), ci(r)])
    table(
        "supplementary_contrasts",
        r"Paired differences in Spearman correlation. Recorded and direct refer to ASDS. The last four rows repeat weight selection within each bootstrap draw. All intervals are pointwise.",
        ["Contrast", r"$\Delta\rho$", "95\\% CI"],
        rows,
        esm=True,
    )


def diagnostic():
    d = load("diagnostics")
    rows = []
    for field, key, title in [
        ("required", "required", "Required type in top three"),
        ("required", "first", "Required type ranked first"),
        ("no_primary", "silent", "No finding on rotation or compound"),
        ("edits", "reported", "Local proposal returned"),
        ("edits", "exact", "Exact cell set"),
        ("edits", "hit", "Any changed cell"),
        ("edits", "iou", "Mean cell-set IoU"),
        ("edits", "family", "Correct family"),
        ("edits", "family_hit", "Correct family and cell hit"),
        ("signed", "sign", "Correct missing/extra sign"),
        ("signed", "joint", "Sign, family and cell hit"),
        ("singleton", "hit", "Cell hit, one true cell"),
        ("multi", "hit", "Cell hit, multiple true cells"),
    ]:
        stats = d[field]["statistics"][key]
        rows.append([title, f"{d[field]['n']:,}", estimate(stats), ci(stats)])
    table(
        "supplementary_diagnostics",
        r"Diagnostic rates under the original rules. Rotation and compound edits have no required finding. Fragment shifts have no unique sign. Each interval resamples references.",
        ["Criterion", "Cases", "Value", r"95\% CI"],
        rows,
        esm=True,
    )
    rows = []
    for k, label in [
        ("direction_terminal_deletion", "Deletion"),
        ("extra_direction_fragment", "Addition"),
        ("local_fragment_shift", "Shift"),
        ("direction_width_dilate", "Dilation"),
        ("direction_width_erode", "Erosion"),
    ]:
        v = d["by_edit"][k]["statistics"]
        rows.append(
            [label, *[estimate(v[j]) for j in ("exact", "hit", "uniform_hit", "family_hit", "iou")]]
        )
    rows.append(None)
    s = d["edits"]["statistics"]
    rows.append(
        ["All", *[estimate(s[j]) for j in ("exact", "hit", "uniform_hit", "family_hit", "iou")]]
    )
    table(
        "localized",
        r"Original single-cell output on 800 cases per edit. Exact requires the entire truth set. Hit requires any true cell. Uniform is the expected hit of one random cell. Both requires a hit and the correct family. IoU compares cell sets.",
        ["Edit", "Exact", "Hit", "Uniform", "Both", "IoU"],
        rows,
        compact=True,
    )


def visual():
    d = load("visual_features")
    rows = []
    for prefix, title in (
        ("unaligned", "Unaligned"),
        ("aligned", "Aligned"),
        ("crop", "Aligned, crop"),
    ):
        for suffix, name in (("cls", "CLS"), ("patch", "Patch")):
            key = prefix + "_" + suffix
            rows.append(
                [
                    title if suffix == "cls" else "",
                    name,
                    with_ci(d["spearman"][key]),
                    with_ci(d["spearman"]["direct - " + key]),
                    estimate(d["within"]["agreement"][key]),
                ]
            )
    table(
        "supplementary_visual",
        r"Frozen DINOv2-S/14 on direct ink. The paired difference is direct-ink ASDS minus the corresponding visual feature correlation. Concordance averages within-character comparisons.",
        ["Input", "Token", r"$\rho$ [95\% CI]", r"Difference [95\% CI]", "Concordance"],
        rows,
        esm=True,
    )


def crossfit():
    d = load("crossfit_segmentation")
    unique = load("crossfit_grouped")
    rows = []
    for k, name in TASKS.items():
        values = d["variants"][k]["estimates"]
        rows.append(
            [
                name,
                with_ci(values["macro"]),
                estimate(values["ink"]),
                estimate(values["overlap"]),
                estimate(values["exact_overlap"]),
                estimate(values["exact_singleton"]),
                estimate(values["end"]) if "end" in values else "--",
            ]
        )
    table(
        "ablation",
        r"Auxiliary U-Net ablations on all 769 held-out predictions per seed. Dice is averaged over families. Ink denotes union Dice. Multi is F1 for detecting family overlap. Exact and Single are exact label-set recovery on true multi-family and single-family pixels, respectively. End is endpoint-proxy F1 at 160 pixels. Intervals resample identities with the same seeds retained.",
        ["Output", "Dice [95\\% CI]", "Ink", "Multi", "Exact", "Single", "End"],
        rows,
    )
    rows = []
    for k, name in TASKS.items():
        v = d["variants"][k]["per_seed"]
        for j, s in enumerate(d["variants"][k]["seeds"]):
            rows.append(
                [
                    name if j == 0 else "",
                    str(s),
                    *[
                        number(v[t][j]) if t in v else "--"
                        for t in ("macro", "overlap", "exact_overlap", "end")
                    ],
                ]
            )
        rows.append(None)
    table(
        "supplementary_crossfit",
        r"Per-seed metrics for the auxiliary ablations, pooled over five held-out folds. Multi is overlap detection F1 and Exact is exact recovery at overlap pixels.",
        ["Variant", "Seed", "Dice", "Multi", "Exact", "End"],
        rows[:-1],
        esm=True,
    )
    rows = []
    for k, name in list(TASKS.items())[1:]:
        dlt = d["contrasts"]["overlap - " + k]
        grouped = unique["contrasts"]["overlap - " + k]
        rows.append(
            [name, with_ci(dlt["macro"]), with_ci(dlt["exact_overlap"]), estimate(grouped["macro"])]
        )
    table(
        "supplementary_model_contrasts",
        r"Overlapping model minus each control, paired by character and training seed. The intervals condition on the three fixed seeds. Grouped repeats the family Dice contrast on the 690 representative images.",
        ["Control", "Family Dice", "Exact at overlaps", "Grouped"],
        rows,
        esm=True,
    )


def granularity():
    s = load("allocation_resolution")["statistics"]
    rows = []
    for key, title in (
        ("prior", "Cell prior"),
        ("trees", "Local moments"),
        ("attributed", "B2 allocation"),
        ("ceiling", "One-label ceiling"),
    ):
        pixel, cell = key + "_pixel", key + "_cell"
        rounded = with_ci(s[cell])
        if key == "ceiling":
            rows.append(None)
            low, high = s[cell]["ci95"]
            rounded = f"{s[cell]['estimate']:.5f} $[{low:.5f}, {high:.5f}]$"
        rows.append([title, with_ci(s[pixel]), rounded, with_ci(s[cell + " - " + pixel])])
    table(
        "supplementary_granularity",
        r"Intersection on the same natural residuals at pixel and signed-cell resolutions. The last row optimizes one-label answers separately at each resolution using the recorded targets. Intervals resample 40 characters.",
        ["Rule", "Pixel", "Cell", r"Cell $-$ pixel"],
        rows,
        esm=True,
    )


def external_heads():
    d = load("external_heads")
    inferences = []
    paired = []
    label = {"overlap": "Overlapping", "single_label_decode": "One label", "exclusive": "Exclusive"}
    for source, name in [("w", "HW"), ("k", "Kai")]:
        s = d["statistics"][source]
        for head, title in label.items():
            v = s["variants"][head]
            inferences.append(
                [
                    name + " " + str(s["n"]) if head == "overlap" else "",
                    title,
                    with_ci(v["macro"]),
                    *[
                        estimate(v[k])
                        for k in ("ink", "missing", "overlap", "exact_overlap", "exact_singleton")
                    ],
                ]
            )
            if head == "overlap":
                continue
            t = s["contrasts"]["overlap - " + head]["macro"]
            paired.append(
                [
                    name,
                    title,
                    with_ci(t),
                    number(t["range"][0]),
                    number(t["range"][1]),
                    str(t["positive_fits"]),
                ]
            )
        inferences.append(None)
    table(
        "supplementary_external_heads",
        r"Auxiliary models on CCSE at 160 pixels. HW uses all test images. Kai excludes incomplete annotations and characters in the project. Ink is union Dice. Miss is the unlabelled fraction of true foreground. Multi is overlap F1. Exact and Single give set recovery on crossings and single-family pixels.",
        ["Source", "Output", "Family Dice", "Ink", "Miss", "Multi", "Exact", "Single"],
        inferences[:-1],
        esm=True,
        colspec="llrrrrrr",
    )
    table(
        "supplementary_external_contrasts",
        r"Paired differences in mean family Dice for overlapping output minus each control. Min and Max span the 15 matched fits. Positive counts fits with a strictly positive difference. Each image draw retains all fits.",
        ["Source", "Control", r"Difference [95\% CI]", "Min", "Max", "Positive"],
        paired,
        esm=True,
        colspec="llrrrr",
    )


def transfer_errors():
    ink = []
    rows = []
    retained = []
    for source, name in [
        ("project", "Project"),
        ("w", "CCSE-HW"),
        ("k", "CCSE-Kai"),
        ("k", "Kai subset"),
        ("stress", "Project, mixed"),
    ]:
        d = load("errors_" + source)
        if name == "Kai subset":
            d = d["without_empty"]
        if "parsed_ink" in d:
            x = d["parsed_ink"]["fractions"]
            ink.append([name, *[with_ci(x[k]) for k in ("missing", "different", "exact")]])
        u = d["decisions"]
        m = u["assigned_majority"]
        rows.append(
            [
                name,
                str(u["edits"]),
                str(u["parser_correct_only"]),
                str(u["svm_correct_only"]),
                str(sum(a["neither"] for a in m.values())),
                str(u["no_parser_label"]),
            ]
        )
        s = u["statistics"]
        retained.append(
            [
                name,
                str(m["retained"]["n"]),
                estimate(s["retained_parser"]),
                estimate(s["retained_svm"]),
                with_ci(s["retained_difference"]),
                estimate(s["omitted_parser"]),
                estimate(s["omitted_svm"]),
            ]
        )
    table(
        "supplementary_missing",
        r"Partition of all annotated foreground pixels on the unmodified images. Missing means no predicted family, Different means a nonempty but incorrect set and Exact requires every label to match. The denominator excludes background.",
        ["Source", "Missing", "Different", "Exact"],
        ink,
        esm=True,
    )
    table(
        "supplementary_discordance",
        r"Disagreements on deletion family after refined registration. Share and SVM columns count cases where that method alone is correct. Neither counts joint failures. Blank counts cases with no parser label anywhere in the residual and can overlap with the previous columns.",
        ["Source", "Edits", "Share only", "SVM only", "Neither", "Blank"],
        rows,
        esm=True,
    )
    table(
        "supplementary_retained",
        r"Exploratory support check. Keep a case if more than half of the residual has a predicted family. The next three columns report accuracy on those same cases and the paired difference. The final columns give accuracies on omitted cases in the same order. Dashes denote empty subsets.",
        ["Source", "Kept", "Share", "SVM", r"Difference [95\% CI]", "Share out", "SVM out"],
        retained,
        esm=True,
    )


def transfer():
    rows = []
    extra = []
    for name, domain in [
        ("Project test", "project"),
        ("CCSE-HW", "w"),
        ("CCSE-Kai", "k"),
        ("Kai subset", "k"),
    ]:
        d = load("transfer_" + domain)
        if name == "Kai subset":
            d = d["without_empty"]
        v = d["main"]
        rows.append(
            [
                name,
                str(d["n"]),
                with_ci(v["macro"]),
                with_ci(v["overlap"]),
                estimate(v["exact_overlap"]),
                estimate(v["ink"]),
                estimate(v["direct"]),
            ]
        )
        if domain != "project":
            extra.append(
                [
                    name,
                    *[estimate(v[f"d{i}"]) for i in range(1, 6)],
                    estimate(d["without16"]["macro"]),
                    estimate(d["basic_macro4"]),
                ]
            )
    table(
        "transfer",
        r"Transfer of the same frozen pre-QC B2 model. All inputs share the padded evaluation canvas. Exact is conditional on true overlap. The last two columns compare predicted union and thresholded ink against the annotated union by Dice. The Kai subset excludes images with any empty record. Intervals resample characters for the project and images for CCSE.",
        [
            "Source",
            "Images",
            "Family Dice [95\\% CI]",
            "Overlap F1 [95\\% CI]",
            "Exact",
            "Union",
            "Ink",
        ],
        rows,
    )
    table(
        "supplementary_transfer",
        r"CCSE family Dice by category and mapping sensitivity. Excl.\ 16 recomputes five-family Dice without pixels touched by category 16. Basic averages four families on the restricted evaluation support.",
        ["Source", "1", "2", "3", "4", "5", r"Excl.\ 16", "Basic"],
        extra,
        esm=True,
    )


def registration():

    reg = load("registration")
    ext = load("extent")
    with (STATS / "alignment_primary.csv").open(encoding="utf-8") as f:
        data = list(csv.DictReader(f))

    def mean(family, key):
        if key == "wide":
            row = next(
                r
                for r in data
                if r["family"] == family and r["comparison"].endswith("wide_similarity")
            )
            return number(float(row["comparator_mean"]))
        if key == "refined":
            return estimate(ext[family]["statistics"]["new_drop"])
        return estimate(reg[family]["statistics"][key])

    rows = []
    for key, name in [
        ("none", "None"),
        ("translation", "Centroids only"),
        ("constrained", "Original (63)"),
        ("wide", "Wide, coarse (63)"),
        ("wide_fine", "Wide, fine (425)"),
        ("refined", "Extra translation"),
    ]:
        rows.append([name, mean("nuisance", key), mean("structural", key)])
    table(
        "matched_alignment",
        r"Mean production-score loss on the same 2,804 global and 4,800 structural interventions. The fine and original grids share their spacing. Extra translation adds one candidate to the original grid.",
        ["Alignment", "Global", "Structural"],
        rows,
        compact=True,
    )
    rows = []
    for row in data:
        name = "None" if row["comparison"].endswith("no_alignment") else "Wide"
        effect = float(row["benefit_delta_positive_favors_current"])
        rows.append(
            [
                name,
                "Global" if row["family"] == "nuisance" else "Structural",
                f"{effect:.3f}",
                f"$[{float(row['paired_bootstrap_ci95_low']):.3f},{float(row['paired_bootstrap_ci95_high']):.3f}]$",
                number(float(row["rank_biserial_positive_favors_current"])),
                "$<0.001$" if float(row["holm_p"]) < 0.001 else number(float(row["holm_p"])),
            ]
        )
    table(
        "supplementary_holm",
        r"Four original family-level contrasts against the constrained search. Positive values indicate less loss on global transforms or greater loss on structural edits for the original search. Wide is the coarse grid. Adjusted two-sided signed-rank tests use 200 reference means.",
        ["Control", "Family", "Effect", "95\\% CI", "RBC", "Holm $p$"],
        rows,
        esm=True,
    )
    rows = []
    for key, title in (
        ("global_translation", "Translation"),
        ("global_rotation", "Rotation"),
        ("global_scale_up", "Scale up"),
        ("global_scale_down", "Scale down"),
        ("compound_allowed_transform", "Compound"),
    ):
        v = reg[key]
        a = v["complete_by_level"]
        vals = [number(a[k]) for k in sorted(a, key=float)]
        rows.append(
            [
                title,
                str(v["screened_out_n"]),
                str(v["lost_in_retained"]),
                str(v["complete_references"]),
                *vals,
                *(["--"] if len(vals) == 3 else []),
            ]
        )
    table(
        "supplementary_clipping",
        r"Clipping audit. Out is the original excluded row count, Loss is the number of retained rows with observed raster loss, and Refs counts complete references. Columns 1--4 give mean original loss by increasing severity on these references only.",
        ["Transform", "Out", "Loss", "Refs", "1", "2", "3", "4"],
        rows,
        esm=True,
    )


def extent():
    d = load("extent")
    s = d["local"]["statistics"]
    rows = []
    for prefix, name in (("frozen", "Original"), ("extra", "Refined")):
        for key, kind in (("visible", "Ink"), ("channel", "Family")):
            r = prefix + "_" + key + "_"
            v = prefix + ("_channel_pixel" if key == "channel" else "_pixel")
            rows.append(
                [
                    name,
                    kind,
                    with_ci(s[r + "iou"]),
                    estimate(s[r + "exact"]),
                    with_ci(s[v]),
                    estimate(s[r + "family"]),
                ]
            )
    table(
        "extent",
        r"Forced proposals on 4,000 family edits. Ink uses visible changes with attribution by Eq.~\eqref{eq:allocation}. Family uses the channel with the most changed pixels. Regions cover 90\% of change mass. Both rules receive the same transform and the same cached input. Exact is equality of cell sets. Family accuracy uses the edited direction as target.",
        [
            "Alignment",
            "Support",
            "Cell IoU [95\\% CI]",
            "Exact",
            "Pixel IoU [95\\% CI]",
            "Family accuracy",
        ],
        rows,
    )
    rows = []
    for key, title in (
        ("direction_terminal_deletion", "Deletion"),
        ("extra_direction_fragment", "Addition"),
        ("local_fragment_shift", "Shift"),
        ("direction_width_dilate", "Dilation"),
        ("direction_width_erode", "Erosion"),
    ):
        st = d[key]["statistics"]
        rows.append(
            [
                title,
                *[
                    estimate(st[k])
                    for k in (
                        "hidden_share",
                        "old_iou",
                        "frozen_visible_iou",
                        "extra_visible_iou",
                        "extra_channel_iou",
                        "extra_visible_family",
                    )
                ],
            ]
        )
    table(
        "supplementary_extent",
        r"Fraction of edited family pixels hidden in the union and cell-set IoU by method. Single denotes the original gated cell. The next three methods are forced proposals using the original ink fit, refined ink fit or refined family mask. The last column is family accuracy of the refined ink proposal.",
        ["Edit", "Hidden", "Single", "Ink", "Refined", "Family", "Accuracy"],
        rows,
        esm=True,
    )


def removal():
    rows = []
    classes = []
    for domain, name in [
        ("project", "Project"),
        ("w", "CCSE-HW"),
        ("k", "CCSE-Kai"),
        ("k", "Kai subset"),
        ("stress", "Project, mixed"),
    ]:
        d = load("stress" if domain == "stress" else "transfer_" + domain)
        if name == "Kai subset":
            d = d["without_empty"]
        s = d["statistics"] if domain == "stress" else d["removal"]
        for p, w in [("standard", "Original"), ("extra", "Refined")]:
            rows.append(
                [
                    name if p == "standard" else "",
                    str(d["n"] if domain == "stress" else d["eligible"]) if p == "standard" else "",
                    w,
                    *[
                        estimate(s[p + "_" + k])
                        for k in ("pixel_iou", "grid_iou", "svm", "ungated", "attributed")
                    ],
                    with_ci(s[p + "_attributed - " + p + "_svm"]),
                ]
            )
        rows.append(None)
        if domain != "stress":
            b = d["by_family"]
            for k, method in [("extra_svm", "SVM"), ("extra_attributed", "Attributed")]:
                classes.append(
                    [
                        name if k == "extra_svm" else "",
                        method,
                        *[number(x) for x in b[k]["accuracy"]],
                        number(b[k]["balanced"]),
                    ]
                )
            classes.append(None)
    table(
        "removal",
        r"Deletions made before inference. Pixel and cell IoU use the common ink residual. SVM, Mask (largest family symmetric difference) and Share (Eq.~\ref{eq:allocation}) give family accuracy. The final column is paired Share minus SVM with a 95\% interval. Mixed adds off-grid scale and rotation.",
        ["Source", "$N$", "Fit", "Pixel", "Cell", "SVM", "Mask", "Share", "Difference [95\\% CI]"],
        rows[:-1],
        colspec="lrlrrrrrr",
    )
    table(
        "supplementary_removal",
        r"Family accuracy by removed family under refined alignment. Balanced accuracy gives each present family equal weight. This sensitivity analysis addresses frequency imbalance.",
        ["Source", "Rule", "1", "2", "3", "4", "5", "Balanced"],
        classes[:-1],
        esm=True,
    )


def natural():
    d = load("natural")
    rows = []
    for method, label in (
        ("prior", "Cell prior"),
        ("trees", "Local moments"),
        ("ungated", "Mask differences"),
        ("duplicated", "Full counts at crossings"),
        ("attributed", "Fractional shares"),
    ):
        rows.append(
            [
                label,
                with_ci(d["visible_" + method]),
                with_ci(d["full_" + method]),
                with_ci(d["primary_" + method]),
            ]
        )
    table(
        "natural",
        r"Unedited test pairs ($N=120$, 40 characters). Histogram intersection against two recorded targets, with 95\% intervals. The visible target partitions direct ink. The full target includes changes hidden inside common ink. The last column is agreement on the dominant family of visible change.",
        ["Method", "Visible target", "Full target", "Dominant family"],
        rows,
    )


def heldout():
    data = load("heldout_allocations")
    distinct = load("heldout_between_groups")
    rows = []
    for key, name in TASKS.items():
        cur = data["variants"][key]
        rows.append(
            [
                name,
                estimate(cur["visible"]),
                estimate(cur["full"]),
                estimate(cur["primary"]),
                estimate(cur["pixel_agreement"]),
                with_ci(cur["crossing_agreement"]),
                estimate(distinct["variants"][key]["visible"]),
            ]
        )
    table(
        "supplementary_heldout",
        r"Allocation on the same 120 unedited pairs, training without each test identity. Visible and Full are mean cell-histogram intersections and Top is dominant-family accuracy. Pixels and Crossings give per-pixel agreement over all changed ink and over recorded multi-family changes, respectively. Across uses the visible target on the 80 pairs from different groups.",
        ["Output", "Visible", "Full", "Top", "Pixels", r"Crossings [95\% CI]", "Across"],
        rows,
        esm=True,
    )
    rows = []
    for key, name in list(TASKS.items())[1:]:
        cur = data["contrasts"]["overlap - " + key]
        rows.append(
            [
                name,
                with_ci(cur["visible"]),
                with_ci(cur["pixel_agreement"]),
                with_ci(cur["crossing_agreement"]),
            ]
        )
    table(
        "supplementary_heldout_differences",
        r"Paired differences in attribution agreement, overlapping head minus each auxiliary control. The pairing fixes the character, pair, support and training seed.",
        ["Output", "Visible", "Pixels", "Crossings"],
        rows,
        esm=True,
    )


def prediction():
    d = load("crossfit_scores")
    keys = [
        ("xfit", "Majority union"),
        ("direct_160", "Resampled ink"),
        ("seed_20260811", "Seed 20260811"),
        ("seed_314159", "Seed 314159"),
        ("seed_271828", "Seed 271828"),
    ]
    rows = [
        [name, with_ci(d["spearman"][k]), with_ci(d["within"]["agreement"][k])] for k, name in keys
    ]
    rows.append(None)
    for k, name in [
        ("xfit - direct", "Majority minus ink"),
        ("xfit - direct_160", "Majority minus resampled ink"),
        ("xfit - asds", "Majority minus recorded"),
        ("xfit - xfit_coverage", "Majority minus predicted coverage"),
        ("xfit - xfit_production", "Majority minus predicted production"),
    ]:
        rows.append([name, with_ci(d["spearman"][k]), with_ci(d["within"]["agreement"][k])])
    table(
        "supplementary_prediction",
        r"Scores on held-out characters in the 150-pair study. The first five rows apply the same ASDS formula. Resampled ink is the direct control after the parser's input resizing. The second block shows paired differences.",
        ["Comparison", r"Spearman $\rho$", "Concordance"],
        rows,
        esm=True,
    )


def identity():
    d = load("historical_galleries")["statistics"]
    rows = []
    for key, name in [
        ("chance", "Random"),
        ("iou", "Ink IoU"),
        ("unaligned", "Unaligned ink ASDS"),
        ("direct", "Direct ASDS"),
        ("predicted", "Predicted ASDS"),
        ("production", "Predicted production"),
        ("coverage", "Predicted coverage"),
    ]:
        rows.append(
            [
                name,
                with_ci(d[key + "_rank"]),
                with_ci(d[key + "_first"]),
                with_ci(d[key + "_rank - direct_rank"])
                if key not in ("chance", "direct")
                else "--",
            ]
        )
    table(
        "supplementary_identity",
        r"Cross-medium identity comparison in HCSU. Win is the probability of outranking another reference from the same gallery. First is top-one accuracy. The difference is the win rate minus that of aligned direct-ink ASDS. Each of the 22 pairs of calligraphers contributes equally.",
        ["Measure", "Win", "First", "Difference"],
        rows,
        esm=True,
    )


def context():
    rows = []
    support = []
    for name, domain in [
        ("Project", "project"),
        ("CCSE-HW", "w"),
        ("CCSE-Kai", "k"),
        ("Kai subset", "k"),
        ("Project, mixed", "stress"),
    ]:
        d = load("context_" + domain)
        extra = load("stress" if domain == "stress" else "transfer_" + domain)
        if name == "Kai subset":
            d = d["without_empty"]
            extra = extra["without_empty"]
        s = d["statistics"]
        e = extra["statistics"] if domain == "stress" else extra["removal"]
        for pre, label in (("standard", "Original"), ("extra", "Refined")):
            rows.append(
                [
                    name if pre == "standard" else "",
                    label,
                    *[
                        estimate(s[pre + "_" + k])
                        for k in ("orientation", "svm", "local", "attributed")
                    ],
                    with_ci(s[pre + "_attributed - " + pre + "_local"]),
                ]
            )
        rows.append(None)
        support.append(
            [
                name,
                str(d["n"]),
                *[
                    estimate(e["extra_" + f])
                    for f in ("top_cell", "grid_exact", "joint", "unassigned", "duplicated")
                ],
                with_ci(e["extra_pixel_iou"]),
            ]
        )
    table(
        "supplementary_context",
        r"Accuracy in identifying the removed family. Axis is the geometric rule. Local aggregates predictions from neighbourhood moments. Share is the B2 allocation. The paired difference subtracts Local from Share.",
        ["Source", "Fit", "Axis", "SVM", "Local", "Share", r"Difference [95\% CI]"],
        rows[:-1],
        esm=True,
    )
    table(
        "supplementary_support",
        r"Additional measures after refined alignment. Hit uses the largest cell. Exact compares the 90\% proposal to all affected cells. Joint requires the correct family and a hit. Unassigned is the mean fraction of unexplained ink. Full counts each active family at a crossing and reports family accuracy.",
        ["Source", "Cases", "Hit", "Exact", "Joint", "Unassigned", "Full", r"Pixel IoU [95\% CI]"],
        support,
        esm=True,
    )


def budget():
    d = load("budget_segmentation")
    rows = []
    for key, label in [("budget_1", "One"), ("budget_4", "Four"), ("delta", "Four minus one")]:
        if key == "delta":
            rows.append(None)
            group = d["contrasts"]["budget_4 - budget_1"]
        else:
            group = d["variants"][key]["estimates"]
        rows.append([label, *[with_ci(group[k]) for k in ("macro", "overlap", "end")]])
    table(
        "supplementary_budget",
        r"One or four different labelled instances per training character. Both budgets use the same number of updates. Values are averages over seeds with character bootstrap intervals.",
        ["Budget", "Family Dice", "Overlap F1", "Endpoint F1"],
        rows,
        esm=True,
    )


def sensitivity():
    score = load("score_range")
    rows = []
    for k, n in [
        ("production", "Production"),
        ("coverage", "Coverage"),
        ("asds", "Recorded ASDS"),
        ("direct", "Direct ASDS"),
        ("oof", "Held-out weights"),
    ]:
        a, b = score["omit_one_character_fixed_scores"][k]
        rows.append(
            [
                n,
                with_ci(score["extremes"]["spearman"][k]),
                with_ci(score["interior"]["spearman"][k]),
                number(score["full_kendall_tau_b"][k]),
                f"{a:.3f}--{b:.3f}",
            ]
        )
    table(
        "supplementary_range",
        r"Sensitivity to selection. Extremes and Interior show Spearman correlations on 80 and 70 pairs, respectively. Kendall's $\tau_b$ uses all 150 pairs. Range shows the smallest and largest Spearman correlation when dropping each character in turn. These comparisons hold the scores fixed.",
        ["Score", "Extremes", "Interior", r"$\tau_b$", "Range"],
        rows,
        esm=True,
    )
    data = load("refit")["fit_by_fold"]
    rows = []
    for k, row in data.items():
        g, p, a = row["observed_grid_polar_projection"]
        lo, hi = row["bootstrap_percentiles_grid_polar_projection"]
        rows.append(
            [
                str(int(k) + 1),
                str(row["test_characters"]),
                str(row["test_pairs"]),
                number(p),
                number(g),
                number(a),
                f"{lo[1]:.3f}--{hi[1]:.3f}",
                str(row["unique_choices"]),
            ]
        )
    table(
        "supplementary_weights",
        r"Weight selection on the training folds. The first two counts refer to the held-out fold. Polar range gives the 2.5th and 97.5th percentiles across 10,000 refits. Unique counts distinct triples selected in those draws.",
        ["Fold", "Characters", "Pairs", "Polar", "Grid", "Proj.", "Polar range", "Unique"],
        rows,
        esm=True,
    )


def withholding():
    d = load("withholding")["statistics"]
    rows = []
    for k, name in [
        ("fpr", "False alarm"),
        ("sensitivity", "Sensitivity"),
        ("auc", "AUROC"),
        ("iou", "Cell-set IoU"),
        ("joint", "Family and peak"),
    ]:
        rows.append(
            [
                name,
                with_ci(d["standard_" + k]),
                with_ci(d["extra_" + k]),
                with_ci(d["extra_" + k + " - standard_" + k]),
            ]
        )
    table(
        "supplementary_withholding",
        r"Decision to issue a proposal on the mixed project test, with thresholds refitted in each character bootstrap. Difference subtracts the original fit from the refined fit. AUROC uses continuous residuals. The last two rows include all edited cases, assigning zero to withheld proposals.",
        ["Measure", "Original", "Refined", "Difference"],
        rows,
        esm=True,
    )


def original():
    """Archival means and seed SDs, with the best value determined before rounding."""
    d = load("audit")["formal"]
    rows = []
    for split, title in (("main_qc", "Standard"), ("character_disjoint", "Character-disjoint")):
        current = {r["model"]: r["summary"] for r in d if r["split"] == split}
        if rows:
            rows.append(None)
        for i, (model, name) in enumerate(MODELS.items()):
            fields = []
            for k in ("macro_dice", "macro_iou", "keypoint_f1", "boundary_f1"):
                v = current[model][k]
                s = f"{v['mean']:.4f} " + r"\pm " + f"{v['sd']:.4f}"
                if v["mean"] == max(m[k]["mean"] for m in current.values()):
                    s = r"\mathbf{" + s + "}"
                fields.append("$" + s + "$")
            rows.append([title if i == 0 else "", name, *fields])
    table(
        "segmentation_results",
        r"Original parser results. Entries are means and sample standard deviations over three training seeds. Bold denotes the highest mean within a split. Endpoint F1 uses exact pixel matches to the proxy.",
        ["Split", "Model", "Macro Dice", "Macro IoU", "Endpoint F1", "Boundary F1"],
        rows,
        colspec="llrrrr",
    )


def historic_details():
    labels = {
        "global_translation": "Translation",
        "global_rotation": "Rotation",
        "global_scale_up": "Scale up",
        "global_scale_down": "Scale down",
        "compound_allowed_transform": "Compound",
        "direction_terminal_deletion": "Deletion",
        "extra_direction_fragment": "Addition",
        "local_fragment_shift": "Shift",
        "direction_width_dilate": "Dilation",
        "direction_width_erode": "Erosion",
        "keypoint_shift": "Endpoint shift",
    }

    def read(name):
        with (STATS / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def fmt(val):
        if val in ("", None):
            return "--"
        t = number(float(val))
        return "$" + t + "$" if t.startswith("-") else t

    def bracket(a, b):
        return f"$[{float(a):.3f}, {float(b):.3f}]$"

    def prob(val):
        return "$<0.001$" if float(val) < 0.001 else fmt(val)

    data = read("controlled_by_edit")
    rows = []
    for r in data:
        if r["perturbation"] == "direction_terminal_deletion":
            rows.append(None)
        rows.append(
            [
                labels[r["perturbation"]],
                r["n_valid"],
                fmt(r["mean"]),
                fmt(r["median"]),
                fmt(r["std_ddof1"]),
                bracket(r["bootstrap_mean_ci95_low"], r["bootstrap_mean_ci95_high"]),
                r["n_complete_severity_curves"],
                fmt(r["severity_spearman_mean"]),
                fmt(r["adjacent_nonincreasing_rate"]),
            ]
        )
    table(
        "supplementary_controlled_perturbation_full",
        r"Production-score loss by intervention. The interval concerns mean loss. Refs counts references with a complete severity curve. On complete curves we report the mean Spearman correlation of score with severity where defined and the fraction of adjacent scores that do not increase (NI).",
        ["Edit", "Valid", "Mean", "Median", "SD", r"95\% CI", "Refs", r"$\rho_s$", "NI"],
        rows,
        esm=True,
    )

    paired = read("alignment_by_edit")
    rows = []
    for control, name in (("no_alignment", "None"), ("wide_similarity", "Wide")):
        if rows:
            rows.append(None)
        for key, title in labels.items():
            r = next(
                row
                for row in paired
                if row["comparison"].endswith(control) and row["perturbation"] == key
            )
            rows.append(
                [
                    name,
                    title,
                    r["n_reference_pairs"],
                    fmt(r["current_mean"]),
                    fmt(r["comparator_mean"]),
                    bracket(r["paired_bootstrap_ci95_low"], r["paired_bootstrap_ci95_high"]),
                    fmt(r["rank_biserial_positive_favors_current"]),
                    prob(r["wilcoxon_p_two_sided"]),
                ]
            )
    table(
        "supplementary_alignment_ablation_breakdown",
        r"Alignment by intervention. Orig. and Ctrl. denote mean losses with the original search and the control. The contrast is control minus original for global transformations and original minus control for structural edits. Wide uses the coarser grid. RBC denotes rank-biserial correlation. The individual two-sided $p$ values are unadjusted and descriptive.",
        ["Control", "Edit", "Refs", "Orig.", "Ctrl.", r"Contrast 95\% CI", "RBC", "$p$"],
        rows,
        esm=True,
        colspec="llrrrrrr",
    )

    d = load("historical")
    rows = [
        [r["inactive_direction_count"], r["reference_count"], fmt(r["fraction"])]
        for r in d["inactive_references"]
        if int(r["reference_count"])
    ]
    table(
        "supplementary_inactive_channels",
        r"Inactive families among 200 cached references. Inactive means that the reference contains no pixel of that family. The original scoring rule gives Dice 1 to two empty masks.",
        ["Inactive families", "References", "Fraction"],
        rows,
        esm=True,
    )
    crops = {
        "same_character_cross_style": "Same character across styles",
        "different_character_negative": "Different characters",
    }
    rows = [
        [
            crops[r["pair_type"]],
            r["n"],
            fmt(r["mean"]),
            fmt(r["median"]),
            bracket(r["mean_ci95_low"], r["mean_ci95_high"]),
        ]
        for r in d["cross_reference"]
        if r["pair_type"] in crops
    ]
    table(
        "supplementary_cross_reference",
        r"Production score on natural pairs from the two Calli-Tongji categories. Intervals resample the pairs within each group.",
        ["Comparison", "Pairs", "Mean", "Median", r"Mean 95\% CI"],
        rows,
        esm=True,
    )


def main():
    global CHECK_ONLY
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--part", nargs="+")
    p.add_argument(
        "--check", action="store_true", help="Compare with the committed TeX without writing files"
    )
    args = p.parse_args()
    CHECK_ONLY = args.check
    methods = (
        archived,
        original,
        historic_details,
        development,
        panel_audit,
        diagnostic,
        visual,
        crossfit,
        transfer,
        external_heads,
        transfer_errors,
        granularity,
        registration,
        extent,
        removal,
        natural,
        heldout,
        prediction,
        identity,
        context,
        budget,
        sensitivity,
        withholding,
    )
    unknown = set(args.part or ()) - {f.__name__ for f in methods}
    if unknown:
        p.error("Unknown table groups " + str(sorted(unknown)))
    for method in methods:
        if not args.part or method.__name__ in args.part:
            method()


if __name__ == "__main__":
    main()
