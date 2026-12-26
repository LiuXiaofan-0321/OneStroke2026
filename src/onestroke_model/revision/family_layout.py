"""Blind layout comparison using cached out-of-character family predictions.

The first four columns of the pair manifest supply identifiers only. No labels,
human judgments or previous scores enter the descriptors. Each pixel uses the
same ink support and coordinate frame for all three heads and the direct control.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from onestroke_model.revision.common import FOLDS, SEEDS, fold_of
from onestroke_model.revision.protocol import digest, save_csv

HEADS = ("overlap", "single_label_decode", "exclusive")
ANGLES = np.arange(16) * np.pi / 16
AXES = np.stack([np.cos(ANGLES), np.sin(ANGLES)])
QUANTILES = (np.arange(64) + 0.5) / 64


def family_shares(packed):
    """Split unit mass among active directions per seed, then average the votes."""
    active = np.unpackbits(packed[..., None], axis=-1, count=5)
    return (active / np.maximum(active.sum(-1, keepdims=True), 1)).mean(axis=0)


def describe(darkness, masks):
    """Return mass and quantiles for direct ink and each head's five directions.

    Darkness is 255 minus grayscale. Inverse square-root density weighting
    dampens the influence of thick strokes without giving specks unit weight.
    The blur scale is one twentieth of the common 160-pixel input width.
    """
    if darkness.shape != (160, 160) or masks.shape != (3, len(SEEDS), 160, 160):
        raise ValueError("Unexpected input or prediction dimensions")
    ink = np.where(darkness > 15, darkness / 255.0, 0.0)
    y, x = np.nonzero(ink)
    if len(y) < 2:
        raise ValueError("A nontrivial ink silhouette is required")
    density = gaussian_filter(ink, sigma=8, mode="constant")
    w = ink[y, x] / np.sqrt(density[y, x])
    w /= w.sum()
    xy = np.column_stack([x, y]).astype(float)
    xy -= w @ xy
    xy /= np.sqrt(w @ np.square(xy).sum(1))

    # Centring and isotropic scaling retain aspect ratio, angle and distances
    # between families. Recentring each family separately would lose the latter.
    areas = [w[:, None]]
    for head in masks:
        areas.append(w[:, None] * family_shares(head[:, y, x]))
    weights = np.hstack(areas)
    mass = weights.sum(0)
    quantiles = np.zeros((len(mass), len(ANGLES), len(QUANTILES)))
    for j, projected in enumerate((xy @ AXES).T):
        order = np.argsort(projected, kind="stable")
        cumulative = np.cumsum(weights[order], axis=0)
        points = projected[order]
        for i in np.flatnonzero(mass):
            cdf = cumulative[:, i]
            quantiles[i, j] = points[np.searchsorted(cdf, QUANTILES * cdf[-1])]
    return mass, quantiles


def compare(a, b):
    """Approximate sliced W1 by 64 midpoint quantiles in each of 16 directions."""
    mass_a, q_a = a
    mass_b, q_b = b
    distances = np.abs(q_a - q_b).mean(axis=(1, 2))
    ink = distances[0]
    common = np.minimum(mass_a[1:], mass_b[1:]).reshape(len(HEADS), 5)
    # Unmatched family mass cannot support a positional comparison. Route that
    # share back to the direct-ink distance, including when predictions are blank.
    family = (common * distances[1:].reshape(len(HEADS), 5)).sum(1)
    family += np.maximum(0, 1 - common.sum(1)) * ink
    joint = (ink + family) / 2
    return {
        "layout_ink": float(np.exp(-ink)),
        "layout_overlap": float(np.exp(-joint[0])),
        "layout_projection": float(np.exp(-joint[1])),
        "layout_exclusive": float(np.exp(-joint[2])),
        "layout_family": float(np.exp(-family[0])),
    }


def load_fold(folder, fold, ids, input_hash):
    """Require the same held-out glyphs and the correct fitted checkpoint per head."""
    predictions = []
    for head in HEADS:
        by_seed = []
        variant = "overlap" if head == "single_label_decode" else head
        for seed in SEEDS:
            path = folder / f"{variant}_{seed}_fold{fold}.json"
            meta = json.loads(path.read_text(encoding="utf-8"))
            if (
                (meta["seed"], meta["variant"], meta["fold"]) != (seed, variant, fold)
                or meta["input_sha256"] != input_hash
                or set(meta["test_chars"]) != {int(s.split("/")[0]) for s in ids}
                or set(meta["test_chars"]) & set(meta["train_chars"])
            ):
                raise ValueError("Unexpected training set or model")
            with np.load(
                folder / "predictions" / head / f"{seed}_{fold}.npz", allow_pickle=False
            ) as z:
                if list(z["ids"]) != ids or z["checkpoint"].item() != meta["checkpoint"]:
                    raise ValueError("Mismatched prediction bank")
                p = z["masks"]
                if p.shape != (len(ids), 160, 160, 1) or p.dtype != np.uint8 or (p & 3).any():
                    raise ValueError("Invalid packed mask")
                by_seed.append(p[..., 0])
        predictions.append(np.stack(by_seed))
    overlap, projected, exclusive = [p & 248 for p in predictions]
    if (
        np.any((overlap > 0) != (projected > 0))
        or np.any((projected & ~overlap) != 0)
        or np.any(projected & (projected - 1))
        or np.any(exclusive & (exclusive - 1))
    ):
        raise ValueError("Invalid projection or exclusive output")
    return np.stack(predictions)


def generate(root):
    folder = root / "artifacts/revision_work/crossfit"
    info = json.loads((folder / "inputs.json").read_text(encoding="utf-8"))
    ids = info["ids"]
    if len(ids) != 769 or len(set(ids)) != 769 or digest(folder / "inputs.npy") != info["sha256"]:
        raise ValueError("Expected the frozen 769-glyph bank")
    # Access the image channel only.
    images = np.load(folder / "inputs.npy", mmap_mode="r", allow_pickle=False)[:, 0]
    manifest = root / "artifacts/paper_ijdar/revision/development_ablations.csv"
    with manifest.open(encoding="utf-8-sig") as f:
        keys = f.readline().split(",", 4)[:4]
        if keys != ["pair_id", "char_id", "candidate_instance_id", "reference_instance_id"]:
            raise ValueError("Unexpected pair key schema")
        pairs = [line.split(",", 4)[:4] for line in f]
    if len(pairs) != 150 or len({p[0] for p in pairs}) != 150 or len({p[1] for p in pairs}) != 40:
        raise ValueError("Missing or repeated pair")
    needed = {s for _, _, a, b in pairs for s in (a, b)}
    if not needed.issubset(ids) or any(
        a == b or a.split("/")[0] != c or b.split("/")[0] != c for _, c, a, b in pairs
    ):
        raise ValueError("Invalid within-character comparison")

    descriptors = {}
    for fold in FOLDS:
        idx = [i for i, sid in enumerate(ids) if fold_of(sid) == fold]
        bank = load_fold(folder, fold, [ids[i] for i in idx], info["sha256"])
        for j, i in enumerate(idx):
            if ids[i] in needed:
                descriptors[ids[i]] = describe(images[i], bank[:, :, j])
    return [
        {"pair_id": p, "char_id": c, **compare(descriptors[a], descriptors[b])}
        for p, c, a, b in pairs
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    save_csv(args.output, generate(args.root))
