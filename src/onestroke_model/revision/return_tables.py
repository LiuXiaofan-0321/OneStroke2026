"""Prepare private, reviewable TeX fragments from verified returns only.

This module does not invent any rater identity, participant statement, missing
rating, approval or finding. The author must review the outputs and add the
actual recruitment and consent procedures before any manuscript use.
"""

from __future__ import annotations


def show(metric):
    if not metric or metric["estimate"] is None:
        return "--"
    ci = metric.get("ci95")
    value = f"{metric['estimate']:.3f}"
    return value + (f" $[{ci[0]:.3f}, {ci[1]:.3f}]$" if ci else "")


def table(caption, header, rows):
    return [
        r"\begin{center}\begin{minipage}{\linewidth}",
        r"\refstepcounter{table}",
        r"\noindent\textbf{Table \thetable.} " + caption + r"\par\smallskip",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrr@{}}",
        r"\toprule",
        " & ".join(header) + r" \\",
        r"\midrule",
        *[" & ".join(row) + r" \\" for row in rows],
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{minipage}\end{center}",
    ]


def fragment(report):
    blocks = report["blocks"]
    complete = [b for b in ("A", "B") if blocks[b].get("n_evaluators")]
    if not complete:
        return None
    lines = [
        "% Working fragment. Verify independent status and supply actual participation,",
        "% response rate, ethics determination, missingness and consent in the manuscript.",
        r"\section*{Independent judgments}",
        "We analysed complete blocks separately. Block A contains 100 previously",
        "unrated pairs with no image reused within the block or from the original",
        "study. Block B presents the original 150 pairs for independent rating.",
        "The two blocks cover the same 40 identities. The order is fixed by",
        "anonymous evaluator code. Each block includes an additional 10\\% hidden",
        "repeats, used only for within-evaluator agreement.",
        "The primary association is Spearman correlation between the frozen",
        "recorded-union ASDS and the independent mean rating in block A.",
        "Intervals resample whole characters in " + f"{report['bootstrap_draws']:,} draws,",
        "holding evaluators fixed. A dash denotes a non-estimable statistic.",
        "",
    ]
    for b in complete:
        d = blocks[b]
        n = d["n_evaluators"]
        count = d["canonical_n"]
        instrument = "new pairs" if b == "A" else "re-rated development pairs"
        lines.extend(
            [
                r"\noindent\textbf{Block "
                + b
                + r".} "
                + f"We analysed {n} complete "
                + ("return" if n == 1 else "returns")
                + f" on {count} {instrument}.",
                "A single return does not permit an inter-rater estimate."
                if n == 1
                else "The panel mean uses the independent returns only.",
            ]
        )
        items = [
            ("asds", "ASDS, recorded union"),
            ("direct", "ASDS, direct ink"),
            ("xfit", "ASDS, held-out parser"),
            ("production", "Production"),
            ("coverage", "Coverage"),
            ("original_panel_mean", "Original panel mean"),
            ("asds - direct", "Recorded minus direct"),
            ("xfit - direct", "Predicted minus direct"),
            ("asds - coverage", "Recorded minus coverage"),
        ]
        scores = d["mean_rating_spearman"]
        rows = []
        for k, name in items:
            if k not in scores:
                continue
            stat = scores[k]
            rows.append([name, show(stat), str(stat["valid_draws"])])
        for k, name in (("icc_A1", "ICC(2,1)"), ("icc_Ak", "ICC(2," + str(n) + ")")):
            if d["icc"]:
                stat = d["icc"][k]
                rows.append([name, show(stat), str(stat["valid_draws"])])
        rep = d["repeats"]["pooled"]
        if rep["agreement"]:
            for k, name in (
                ("qwk", "Repeat weighted kappa"),
                ("exact", "Exact repeat"),
                ("within_one", "Within one point"),
            ):
                stat = rep["agreement"][k]
                rows.append([name, show(stat), str(stat["valid_draws"])])
        lines += table(
            f"Block {b}. The first rows show correlations and paired differences in correlation. Repeat agreement pools {rep['n']} hidden repeats.",
            ["Measure", r"Estimate [95\% CI]", "Valid draws"],
            rows,
        )
        if b == "B":
            names = dict(items)
            rows = [
                [names[k], show(stat), str(stat["valid_draws"])]
                for k, stat in d["panel_change"].items()
            ]
            lines += table(
                "Change in association when the original panel is replaced by the independent "
                "readers on the same 150 pairs. Each difference subtracts the correlation "
                "with the original three-person mean. These are paired, exploratory comparisons.",
                ["Score", r"Change in $\rho$ [95\% CI]", "Valid draws"],
                rows,
            )
    locations = blocks["C"]
    if "status" not in locations:
        lines.extend(
            [
                r"\noindent\textbf{Exploratory location judgments.}",
                "Forty pairs from block A were used again, one per identity.",
                "Each evaluator could select up to three cells or no clear difference.",
                "Hit and cell-set IoU condition on a nonempty judgment. The final column",
                "uses the 90\\% visible proposal, without a cap on its size.",
            ]
        )
        rows = []
        rank = {r: i for i, r in enumerate(sorted(k for k in locations if "/" not in k), 1)}
        for r, i in rank.items():
            obs = locations[r]
            m = obs["conditional_on_marked"] or {}
            rows.append(
                [
                    f"Reader {i}, {obs['marked']}/40",
                    show(m.get("ink_peak_hit")),
                    show(m.get("ink_extent_iou")),
                ]
            )
        lines += table(
            "Location on natural pairs. Marked counts exclude judgments of no clear difference. Peak is the largest direct-ink cell after translation refinement.",
            ["Marked", "Peak hit", "Extent IoU"],
            rows,
        )
        joint = []
        for code, obs in sorted(locations.items()):
            if "/" not in code:
                continue
            i, j = code.split("/")
            result = obs["jaccard_either_marked"]
            joint.append(
                [
                    f"{rank[i]} and {rank[j]}",
                    str(obs["both_empty"]),
                    show(result["jaccard"] if result else None),
                ]
            )
        if joint:
            lines += table(
                "Between-reader overlap of marked cells on 40 natural pairs. The mean IoU "
                "uses pairs where at least one reader marked a cell.",
                ["Readers", "Both unmarked", r"Mean IoU [95\% CI]"],
                joint,
            )
    return "\n".join(lines) + "\n"
