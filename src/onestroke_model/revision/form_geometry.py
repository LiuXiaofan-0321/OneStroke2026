"""Rating-free geometric comparison of two 160-pixel darkness rasters.

Each shape is centred and divided by its own RMS radius, leaving aspect
ratio, rotation and relative stroke placement intact. Three equal-weight
similarities compare projected mass, local mass and centre lines. A fourth
term restores sensitivity to placement, scale and relative stroke width.
All parameters are fixed. No labels, cohort statistics or model outputs
are used in either score.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from onestroke_model.revision.protocol import digest, read_csv, save_csv

GRIDS = (3, 5, 9, 17)
ANGLES = np.arange(16) * (np.pi / 16)
AXES = np.stack((np.cos(ANGLES), np.sin(ANGLES)))
QUANTILES = (np.arange(256) + 0.5) / 256


@dataclass(frozen=True)
class Form:
    centroid: np.ndarray
    radius: float
    width: float
    projections: np.ndarray
    grids: tuple[np.ndarray, ...]
    skeleton: cKDTree


def soft_grid(points: np.ndarray, size: int) -> np.ndarray:
    """Bilinear mass distribution on a square spanning +/- two RMS radii."""
    scaled = np.clip((points + 2.0) * ((size - 1) / 4), 0, size - 1)
    lower = np.minimum(scaled.astype(int), size - 2)
    dx, dy = (scaled - lower).T
    origin = lower[:, 0] + size * lower[:, 1]
    mass = np.zeros(size * size)
    for i, u in enumerate((1 - dx, dx)):
        for j, v in enumerate((1 - dy, dy)):
            mass += np.bincount(origin + i + j * size, weights=u * v, minlength=size * size)
    return mass / len(points)


def describe(darkness: np.ndarray) -> Form:
    """Extract geometric descriptors with white at 0 and dark ink at 255."""
    image = np.asarray(darkness)
    if image.shape != (160, 160) or image.dtype != np.uint8:
        raise ValueError("Expected a 160 by 160 uint8 darkness raster")
    ink = image >= 128
    xy = np.argwhere(ink)[:, ::-1]
    if len(xy) < 2:
        raise ValueError("Need at least two ink pixels")
    centroid = xy.mean(axis=0)
    radius = float(np.sqrt(np.mean(np.sum((xy - centroid) ** 2, axis=1))))
    points = (xy - centroid) / radius
    # A uniform sample of each projected inverse CDF approximates the
    # 1-Wasserstein distance with equal mass for both shapes.
    projections = np.quantile(points @ AXES, QUANTILES, axis=0, method="inverted_cdf")
    grids = tuple(soft_grid(points, size) for size in GRIDS)
    centre = skeletonize(ink)
    skeleton = (np.argwhere(centre)[:, ::-1] - centroid) / radius
    distances = distance_transform_edt(np.pad(ink, 1))[1:-1, 1:-1]
    relative_width = 2 * float(np.median(distances[centre])) / radius
    return Form(centroid, radius, relative_width, projections, grids, cKDTree(skeleton))


def compare(a: Form, b: Form) -> dict[str, float]:
    """Symmetric similarities in [0, 1]. All components are retained."""

    def near(distance):
        # A shift of one quarter of an RMS radius halves proximity.
        return np.exp2(-4.0 * distance)

    def ratio(x, y):
        return min(x, y) / max(x, y)

    transport = near(np.mean(np.abs(a.projections - b.projections)))
    layout = 1.0 - np.mean(
        [
            np.linalg.norm(np.sqrt(x) - np.sqrt(y)) / np.sqrt(2)
            for x, y in zip(a.grids, b.grids, strict=True)
        ]
    )
    skeleton = 0.5 * (
        near(a.skeleton.query(b.skeleton.data)[0]).mean()
        + near(b.skeleton.query(a.skeleton.data)[0]).mean()
    )
    separation = np.linalg.norm(a.centroid - b.centroid)
    position = np.exp2(-4 * separation / (a.radius + b.radius))
    frame = (position + ratio(a.radius, b.radius) + ratio(a.width, b.width)) / 3
    shape = (transport + layout + skeleton) / 3
    return {
        "form_transport": float(transport),
        "form_layout": float(layout),
        "form_skeleton": float(skeleton),
        "form_frame": float(frame),
        "form_shape": float(shape),
        "form_canvas": float((3 * shape + frame) / 4),
    }


def score(darkness_a: np.ndarray, darkness_b: np.ndarray) -> dict[str, float]:
    return compare(describe(darkness_a), describe(darkness_b))


def pair_table(root=Path(".")):
    """Use only pair and instance keys and the first channel of inputs.npy."""
    work = Path(root) / "artifacts/revision_work/crossfit"
    pairs = Path(root) / "artifacts/paper_ijdar/revision/development_ablations.csv"
    meta = json.loads((work / "inputs.json").read_text(encoding="utf8"))
    path = work / "inputs.npy"
    if digest(path) != meta["sha256"] or meta["version"] != "family-unet16-160-v1":
        raise ValueError("Unexpected input tensor")
    images = np.load(path, mmap_mode="r", allow_pickle=False)
    ids = {sid: i for i, sid in enumerate(meta["ids"])}
    if len(ids) != 769 or len(meta["ids"]) != 769 or images.shape != (769, 7, 160, 160):
        raise ValueError("Unexpected image set")

    @cache
    def form(sid):
        return describe(images[ids[sid], 0])

    rows = []
    for row in read_csv(pairs):
        a, b = row["candidate_instance_id"], row["reference_instance_id"]
        if a == b or any(s.split("/")[0] != row["char_id"] for s in (a, b)):
            raise ValueError("Invalid within-character comparison")
        rows.append(
            {
                "pair_id": row["pair_id"],
                "char_id": row["char_id"],
                **compare(form(a), form(b)),
            }
        )
    if len(rows) != 150 or len({r["pair_id"] for r in rows}) != 150:
        raise ValueError("Incomplete or duplicated pairs")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    save_csv(args.output, pair_table(args.root))
