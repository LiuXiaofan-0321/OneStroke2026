"""Character-specific reference percentiles using other, unjudged project glyphs.

A known character and a gallery for that character are required at inference.
Reference pairs share glyphs and are calibration points, not independent tests.
The gallery excludes all judged instances and their whole rendering groups.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from onestroke_model.direct_ink_asds import _ink_stack
from onestroke_model.revision import family_layout, form_geometry
from onestroke_model.revision.common import FOLDS, fold_of
from onestroke_model.revision.protocol import digest, save_csv
from onestroke_model.revision.render_groups import group, one_per_group
from onestroke_model.spatial_structure_score import (
    compute_spatial_structure_components,
    spatial_structure_score,
)

PARTS = ("gallery_form", "gallery_layout_overlap", "gallery_layout_ink", "gallery_asds")


def galleries(ids, pairs):
    excluded = {group(i) for _, _, a, b in pairs for i in (a, b)}
    kept = one_per_group([i for i in ids if group(i) not in excluded])
    if len({group(i) for i in kept}) != len(kept) or any(group(i) in excluded for i in kept):
        raise ValueError("Repeated or exposed rendering group")
    result = defaultdict(list)
    for sid in sorted(kept):
        result[sid.split("/")[0]].append(sid)
    if any(len(result[c]) < 2 for _, c, _, _ in pairs):
        raise ValueError("Need at least two remaining glyphs per character")
    return result


def similarities(a, b):
    form_a, layout_a, ink_a = a
    form_b, layout_b, ink_b = b
    geom = form_geometry.compare(form_a, form_b)
    layout = family_layout.compare(layout_a, layout_b)
    # Same 160-pixel input threshold (grayscale < 240) for all pairs.
    asds = spatial_structure_score(compute_spatial_structure_components(ink_a, ink_b))
    return np.array([geom["form_canvas"], layout["layout_overlap"], layout["layout_ink"], asds])


def percentiles(reference, item):
    """Mid-percentiles in [0,1]. A tie contributes half a comparison."""
    if reference.ndim != 2 or reference.shape[1] != len(PARTS) or not len(reference):
        raise ValueError("Invalid calibration matrix")
    if item.shape != (len(PARTS),) or not (
        np.isfinite(reference).all() and np.isfinite(item).all()
    ):
        raise ValueError("Invalid similarity")
    ranks = ((reference < item) + 0.5 * (reference == item)).mean(axis=0)
    result = dict(zip(PARTS, ranks.tolist(), strict=True))
    form, parsed, ink, asds = ranks
    result["gallery_joint"] = float((form + parsed + asds) / 3)
    result["gallery_ink"] = float((form + ink + asds) / 3)
    return result


def generate(root):
    folder = root / "artifacts/revision_work/crossfit"
    info = json.loads((folder / "inputs.json").read_text(encoding="utf-8"))
    ids = info["ids"]
    if len(ids) != 769 or len(set(ids)) != 769 or digest(folder / "inputs.npy") != info["sha256"]:
        raise ValueError("Expected the frozen 769-glyph bank")
    images = np.load(folder / "inputs.npy", mmap_mode="r", allow_pickle=False)[:, 0]
    manifest = root / "artifacts/paper_ijdar/revision/development_ablations.csv"
    with manifest.open(encoding="utf-8-sig") as f:
        if f.readline().split(",", 4)[:4] != [
            "pair_id",
            "char_id",
            "candidate_instance_id",
            "reference_instance_id",
        ]:
            raise ValueError("Unexpected pair manifest")
        pairs = [line.split(",", 4)[:4] for line in f]
    if (
        len(pairs) != 150
        or len({p for p, *_ in pairs}) != 150
        or len({c for _, c, _, _ in pairs}) != 40
    ):
        raise ValueError("Incomplete or repeated pair set")
    if any(
        a == b or any(i not in ids or i.split("/")[0] != c for i in (a, b)) for _, c, a, b in pairs
    ):
        raise ValueError("Invalid within-character pair")
    ref = galleries(ids, pairs)
    by_char = defaultdict(list)
    for p, c, a, b in pairs:
        by_char[c].append((p, a, b))
    output = {}
    for fold in FOLDS:
        idx = [i for i, sid in enumerate(ids) if fold_of(sid) == fold]
        bank = family_layout.load_fold(folder, fold, [ids[i] for i in idx], info["sha256"])
        lookup = {ids[i]: (i, j) for j, i in enumerate(idx)}
        for c, block in by_char.items():
            if fold_of(c) != fold:
                continue
            desc = {}
            for s in sorted(set(ref[c]) | {i for _, a, b in block for i in (a, b)}):
                i, j = lookup[s]
                image = images[i]
                desc[s] = (
                    form_geometry.describe(image),
                    family_layout.describe(image, bank[:, :, j]),
                    _ink_stack(image > 15),
                )
            matrix = np.array([similarities(desc[x], desc[y]) for x, y in combinations(ref[c], 2)])
            for p, a, b in block:
                output[p] = {
                    "pair_id": p,
                    "char_id": c,
                    "gallery_n": len(ref[c]),
                    "gallery_pairs": len(matrix),
                    **percentiles(matrix, similarities(desc[a], desc[b])),
                }
    return [output[p] for p, *_ in pairs]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    save_csv(args.output, generate(args.root))
