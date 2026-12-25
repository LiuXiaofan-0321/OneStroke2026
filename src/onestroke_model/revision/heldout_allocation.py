"""Extend the natural test to same-seed ablations trained on other characters."""

from __future__ import annotations

import argparse

import numpy as np

from onestroke_model.controlled_perturbations import PreparedReferenceScorer
from onestroke_model.direct_ink_asds import _ink_stack
from onestroke_model.revision import crossfit, crossfit_eval, natural, transfer
from onestroke_model.revision.allocation_summary import summarize
from onestroke_model.revision.common import QC, RESULTS, SEEDS, glyph, labels
from onestroke_model.revision.protocol import read_csv, save_csv, save_json
from onestroke_model.revision.removal import masks5
from onestroke_model.revision.render_groups import group
from onestroke_model.visible_residual import Warp, attributed_mass, dominant_family


def pixel_match(active, truth):
    """Histogram intersection of two unit-mass assignments at each changed pixel."""
    if active.shape != truth.shape or active.ndim != 2 or active.shape[1] != 5:
        raise ValueError("Expected one five-bit direction set per pixel")
    shared = np.minimum(natural.shares(active), natural.shares(truth)).sum(1)
    crossing = truth.sum(1) > 1
    return len(shared), shared.sum(), int(crossing.sum()), shared[crossing].sum()


def compare(u, r, gu, gr, pu, pr):
    target = attributed_mass(u, r, gu, gr)
    full = natural.channel_mass(gu, gr)
    pred = attributed_mass(u, r, pu, pr)
    pixels, shared, crossings, match = map(
        sum,
        zip(
            pixel_match(pu[u & ~r], gu[u & ~r]),
            pixel_match(pr[r & ~u], gr[r & ~u]),
            strict=True,
        ),
    )
    if not np.allclose([target.sum(), pred.sum()], pixels):
        raise ValueError("Unexpected allocation total")
    return {
        "visible": natural.allocation_score(pred, target),
        "full": natural.allocation_score(pred, full),
        "primary": int(dominant_family(pred) == dominant_family(target)),
        "pixels": pixels,
        "shared": shared,
        "crossings": crossings,
        "shared_crossings": match,
    }


def test_glyphs():
    return {
        "project-" + r["sample_id"].replace("/", "-"): r["sample_id"]
        for r in read_csv(QC / "standard_splits_qc_v1.csv")
        if r["split"] == "test"
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--projection",
        action="store_true",
        help="Limit comparison to two decodings of the same fitted models",
    )
    args = parser.parse_args()
    heads = (
        ("overlap", crossfit_eval.SINGLE)
        if args.projection
        else (*crossfit.VARIANTS, crossfit_eval.SINGLE)
    )
    prefix = "projection" if args.projection else "heldout"
    ids = test_glyphs()
    pairs = read_csv(RESULTS / "natural_allocations.csv")
    if len(ids) != 120 or len(pairs) != 120:
        raise ValueError("Need the complete natural cohort")
    inputs = {i: transfer.square(glyph(sid)) < transfer.THRESHOLD for i, sid in ids.items()}
    gt = {i: masks5(labels(sid)[..., :5]) for i, sid in ids.items()}
    warps = {}
    for row in pairs:
        a, b = row["candidate"], row["reference"]
        u, r = inputs[a], inputs[b]
        _, t = PreparedReferenceScorer(_ink_stack(r)).align(_ink_stack(u))
        w = Warp.from_search(t)
        target = attributed_mass(u, w.apply(r), gt[a], w.apply(gt[b]))
        np.testing.assert_allclose(
            target[:, :, 5].sum() / target.sum(), float(row["truth_unassigned"])
        )
        warps[a, b] = w
    result = []
    for head in heads:
        bank, _ = crossfit_eval.panels(head)
        for seed in SEEDS:
            print(head, seed, flush=True)
            predictions = {
                i: masks5(crossfit_eval.restored(bank[seed][sid])[..., :5])
                for i, sid in ids.items()
            }
            for row in pairs:
                a, b = row["candidate"], row["reference"]
                w = warps[a, b]
                numbers = compare(
                    inputs[a],
                    w.apply(inputs[b]),
                    gt[a],
                    w.apply(gt[b]),
                    predictions[a],
                    w.apply(predictions[b]),
                )
                if (
                    head in (crossfit_eval.SINGLE, "exclusive")
                    and numbers["shared_crossings"] > 0.5 * numbers["crossings"] + 1e-10
                ):
                    raise ValueError("Exclusive model exceeded the crossing bound")
                result.append(
                    {
                        "variant": head,
                        "seed": seed,
                        "candidate": a,
                        "reference": b,
                        "char": row["char"],
                        **numbers,
                    }
                )
    save_csv(RESULTS / f"{prefix}_allocations.csv", result)
    save_json(RESULTS / f"{prefix}_allocations.json", summarize(result))
    reduced = [r for r in result if group(ids[r["candidate"]]) != group(ids[r["reference"]])]
    save_json(RESULTS / f"{prefix}_between_groups.json", summarize(reduced))


if __name__ == "__main__":
    main()
