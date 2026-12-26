"""Exploratory area agreement at fixed spatial tolerances.

Use the archived direct-ink alignment for every method. Each per-pixel
unit of darkness is conserved, including the unassigned share. Readers
and annotated family labels are never passed to the comparison.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from onestroke_model.revision import family_layout as layout
from onestroke_model.revision.common import FOLDS, fold_of
from onestroke_model.revision.protocol import DIRECT, digest, read_csv, save_csv

SCALES = (0, 3, 9)


def maps(image, packed):
    mass = np.where(image > 15, image / 255, 0).astype(np.float32)
    active = layout.family_shares(packed).astype(np.float32)
    spare = np.maximum(0, 1 - active.sum(-1))
    direction = np.concatenate((active, spare[..., None]), axis=-1)
    return mass[..., None] * direction


def similarity(a, b):
    """Normalized soft overlap, integrating over the full stack."""
    numerator = 2 * np.sum(a * b, dtype=np.float64)
    total = np.sum(a * a, dtype=np.float64) + np.sum(b * b, dtype=np.float64)
    if not total:
        raise ValueError("Empty comparison")
    return float(numerator / total)


def compare(a, b, transform):
    if a.shape != b.shape or a.shape != (160, 160, 6):
        raise ValueError("Expected matching 160px mass fields")
    # One affine interpolation at pixel centres on the 160px grid.
    deg, scale, dx, dy = transform
    affine = cv2.getRotationMatrix2D((79.5, 79.5), deg, scale)
    affine[:, 2] += np.array([dx, dy]) * (160 / 500)
    warped = cv2.warpAffine(b, affine, (160, 160), flags=cv2.INTER_LINEAR)
    result = {}
    for name, first, second in [("overlap", a, warped), ("ink", a.sum(-1), warped.sum(-1))]:
        values = []
        for width in SCALES:

            def blur(x, sigma=width):
                return (
                    cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
                    if sigma
                    else x
                )

            values.append(similarity(blur(first), blur(second)))
        result["mass_" + name] = float(np.mean(values))
    return result


def build(root):
    cv2.setNumThreads(1)
    folder = root / "artifacts/revision_work/crossfit"
    meta = json.loads((folder / "inputs.json").read_text(encoding="utf8"))
    ids = meta["ids"]
    path = folder / "inputs.npy"
    if len(ids) != 769 or meta["sha256"] != digest(path):
        raise ValueError("Modified inputs")
    images = np.load(path, mmap_mode="r", allow_pickle=False)
    keys = [
        {
            k: r[k]
            for k in (
                "source_pair_id",
                "candidate_instance_id",
                "reference_instance_id",
                "char_id",
                "direct_selected_rotation_degrees",
                "direct_selected_scale",
                "direct_selected_translation_x",
                "direct_selected_translation_y",
            )
        }
        for r in read_csv(DIRECT)
    ]
    output = []
    for f in FOLDS:
        idx = [i for i, sid in enumerate(ids) if fold_of(sid) == f]
        bank = layout.load_fold(folder, f, [ids[j] for j in idx], meta["sha256"])
        lookup = {ids[i]: j for j, i in enumerate(idx)}

        for r in keys:
            if fold_of(r["char_id"]) != f:
                continue
            transform = [
                float(r["direct_selected_" + k])
                for k in ("rotation_degrees", "scale", "translation_x", "translation_y")
            ]

            a = lookup[r["candidate_instance_id"]]
            b = lookup[r["reference_instance_id"]]
            controls = {}
            for i, variant in enumerate(("overlap", "projection", "exclusive")):
                result = compare(
                    maps(images[idx[a], 0], bank[i, :, a]),
                    maps(images[idx[b], 0], bank[i, :, b]),
                    transform,
                )
                if i == 0:
                    controls["mass_ink"] = result["mass_ink"]
                elif not np.isclose(result["mass_ink"], controls["mass_ink"], rtol=0, atol=1e-6):
                    raise ValueError("The controls must preserve total ink")
                controls["mass_" + variant] = result["mass_overlap"]
            output.append(
                {
                    "pair_id": r["source_pair_id"],
                    "char_id": r["char_id"],
                    **controls,
                }
            )
    if len(output) != 150 or len({r["pair_id"] for r in output}) != 150:
        raise ValueError("Missing pair")
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    save_csv(args.output, build(args.root))
