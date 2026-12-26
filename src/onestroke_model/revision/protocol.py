"""Paths, I/O and ID conventions shared with the portable return analyser."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

PAPER = Path("artifacts/paper_ijdar")
DEV = PAPER / "spatial_score_development/development_features_and_predictions.csv"
DIRECT = PAPER / "direct_ink_asds/direct_ink_asds_pairs.csv"
CACHE = Path("artifacts/revision_work")
VERSION = "independent-v2-20261225"
RATERS = ("R04", "R05", "R06")
BLOCKS = ("A", "B", "C")
WORK = CACHE / "independent"
V3_VERSION = "independent-v3-20261225"
V3_RATERS = ("R07", "R08", "R09")
V3_WORK = CACHE / "independent_v3"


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
