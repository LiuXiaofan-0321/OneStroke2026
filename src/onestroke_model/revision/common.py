"""Shared paths and small, portable data contracts. Run from the repository root."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from PIL import Image

from onestroke_model.data.dataset_qc import _sha256_array
from onestroke_model.spatial_score_development import _stable_fold

DATA = Path("data/legacy_gt_v1/output_img")
PAPER = Path("artifacts/paper_ijdar")
DEV = PAPER / "spatial_score_development/development_features_and_predictions.csv"
DIRECT = PAPER / "direct_ink_asds/direct_ink_asds_pairs.csv"
QC = Path("artifacts/data_qc")
CACHE = Path("artifacts/revision_work")  # raw data, predictions and weights stay local
RESULTS = PAPER / "revision"
SEEDS = (20260811, 314159, 271828)
FOLDS = tuple(range(5))
CHANNELS = ("vec1", "vec2", "vec3", "vec4", "vec5", "keypoint")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_csv(path: Path, rows: Iterable[dict]):
    rows = list(rows)
    if not rows:
        raise ValueError(f"Empty table: {path}")
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


def digest(path: Path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def samples():
    """Never use a rating, candidate pair or system score to split or train a parser."""
    keep = [r for r in read_csv(QC / "dataset_qc_audit_v1.csv") if r["decision"] == "KEEP"]
    ids = [r["sample_id"] for r in keep]
    manifest = read_csv(QC / "manifest_qc_v1.csv")
    if len(set(ids)) != 769 or len(ids) != 769 or set(ids) != {r["sample_id"] for r in manifest}:
        raise ValueError("Expected the frozen 769-glyph QC population")
    return sorted(keep, key=lambda r: (int(r["char_id"]), int(r["sample_index"])))


def fold_of(sample_id):
    return _stable_fold(sample_id.split("/")[0])


def glyph(sample_id, data_root=DATA):
    with Image.open(data_root / sample_id / "0.jpg") as image:
        return np.asarray(image.convert("L"))


def labels(sample_id, data_root=DATA):
    return np.load(data_root / sample_id / "0.npy", allow_pickle=False) > 0


def checked_glyph(row):
    sid = row["sample_id"]
    gray, mask = glyph(sid), labels(sid)
    if gray.shape != (500, 500) or mask.shape != (500, 500, 6):
        raise ValueError(f"Unexpected shape for {sid}")
    if _sha256_array(mask.astype(np.uint8)) != row["mask_content_sha256"]:
        raise ValueError(f"Mask mismatch for {sid}")
    # libjpeg variants can disagree on the canonical member of the 37/10,37/11 group.
    actual = _sha256_array(gray)
    if actual != row["image_pixel_sha256"] and (
        sid != "37/10"
        or actual != "61dca3bbddb6a4e7ec8c1441d351520ae4589a45ed3094c86323eec8799f83c6"
    ):
        raise ValueError(f"Unexpected decoded pixel mismatch for {sid}")
    return gray, mask
