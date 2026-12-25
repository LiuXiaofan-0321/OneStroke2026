"""Sensitivity to using the recovered stroke-tile recipe instead of stored targets.

This never changes the main targets, model, label mapping or the selection
of pairs or examples. Rerun after source_tiles and the B2 project predictions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from onestroke_model.revision import removal, scalar, transfer
from onestroke_model.revision.common import RESULTS
from onestroke_model.revision.pixels import counts, pooled
from onestroke_model.revision.protocol import DEV, read_csv, save_csv, save_json
from onestroke_model.revision.source_tiles import replayed
from onestroke_model.revision.statistics import interval, paired_spearman


def human():
    rows = []
    for r in read_csv(DEV):
        values = scalar.pair_features(r, replayed, detailed=False)
        rows.append(
            {
                "pair_id": r["source_pair_id"],
                "char_id": r["char_id"],
                "archived": r["spatial_structure_score"],
                "replayed": values["asds"],
                "original_production": r["production_score"],
                "replayed_production": values["production"],
                "original_coverage": r["coverage_aware_score"],
                "replayed_coverage": values["coverage"],
            }
        )
    save_csv(RESULTS / "tile_pairs.csv", rows)
    cols = list(rows[0])[2:]
    y = [float(r["human_mean"]) for r in read_csv(DEV)]
    return paired_spearman(
        {k: [float(r[k]) for r in rows] for k in cols},
        y,
        [r["char_id"] for r in rows],
        [
            ("replayed", "archived"),
            ("replayed_production", "original_production"),
            ("replayed_coverage", "original_coverage"),
        ],
    )


def project(mapping):
    rows = []
    for case in transfer.legacy_cases(mapping):
        images = transfer.canvases(case, transfer.removal(case))
        pred = transfer.read_predictions(case, images)[0, ..., :5]
        sid = case.uid.removeprefix("project-").replace("-", "/")
        for which, gt in (("archived", case.gt), ("replayed", replayed(sid)[..., :5])):
            rows.append(
                {
                    "variant": which,
                    "sample_id": case.uid,
                    "cluster": case.cluster,
                    "seed": 20260709,
                    **counts(pred, removal.masks5(gt), endpoint=False),
                }
            )
    save_csv(RESULTS / "tile_pixels.csv", rows)
    return segmentation(rows)


def segmentation(rows):
    stats, draws = {}, {}
    for name in ("archived", "replayed"):
        value, draws[name] = pooled([r for r in rows if r["variant"] == name])
        stats[name] = value["estimates"]
    stats["replayed - archived"] = {
        k: interval(
            stats["replayed"][k]["estimate"] - stats["archived"][k]["estimate"],
            draws["replayed"][k] - draws["archived"][k],
        )
        for k in ("macro", "ink", "overlap", "exact_overlap")
    }
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mapping", type=Path, required=True)
    report = {"project": project(p.parse_args().mapping), "human": human()}
    save_json(RESULTS / "tile_sensitivity.json", report)
    print(report["project"]["replayed - archived"]["macro"], report["human"]["replayed - archived"])
