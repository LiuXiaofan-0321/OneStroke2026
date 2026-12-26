"""Build private checkpoint archives by seed, with no pixels or human returns.

Run only after evaluating both the full and limited-budget models. A ZIP
restores training weights and logs only. Recreate the input array separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from onestroke_model.revision.common import RESULTS, SEEDS
from onestroke_model.revision.protocol import CACHE, digest

ROOT = CACHE / "crossfit"


def add(out, name, content):
    stamp = ZipInfo(name, date_time=(2026, 12, 25, 0, 0, 0))
    stamp.compress_type = ZIP_STORED if name.endswith(".pt") else ZIP_DEFLATED
    stamp.external_attr = 0o100644 << 16
    out.writestr(stamp, content)


def checkpoint_files(row):
    b = row.get("per_character")
    if b not in (None, 1, 4) or row["variant"] not in (
        "overlap",
        "exclusive",
        "no_endpoint",
        "no_boundary",
    ):
        raise ValueError("Unknown model")
    folder = ROOT / f"budget_{b}" if b else ROOT
    weights = folder / f"{row['variant']}_{int(row['seed'])}_fold{int(row['fold'])}.pt"
    log = weights.with_suffix(".json")
    info = json.loads(log.read_text(encoding="utf-8"))
    history = info.pop("loss")
    info["last_loss"] = history[-1]
    if len(history) != 40 or info != row or digest(weights) != row["checkpoint"]:
        raise ValueError(f"Archive mismatch for {weights}")
    return weights, log


def pack(directory, seed, records):
    rows = [r for r in records if r["seed"] == seed]
    runs = {(r["variant"], r.get("per_character"), r["fold"]) for r in rows}
    if len(rows) != 30 or len(runs) != 30:
        raise ValueError("Need 20 primary fits and 10 budget fits per seed")
    filename = directory / f"OneStroke-auxiliary-seed-{seed}.zip"
    files = [f for r in rows for f in checkpoint_files(r)]
    if len(set(files)) != 60:
        raise ValueError("Duplicate model or log")
    checks = {}
    with ZipFile(filename, "w") as z:
        for f in files:
            raw = f.read_bytes()
            checks[f.as_posix()] = hashlib.sha256(raw).hexdigest()
            add(z, f.as_posix(), raw)
        add(z, f"checksums-{seed}.json", json.dumps(checks, indent=2).encode())
    with ZipFile(filename) as z:
        if (
            z.testzip()
            or len(z.namelist()) != 61
            or any(hashlib.sha256(z.read(k)).hexdigest() != v for k, v in checks.items())
        ):
            raise ValueError("Invalid archived model content")
    return {
        "file": filename.name,
        "sha256": digest(filename),
        "bytes": filename.stat().st_size,
        "models": len(rows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    for name in ("crossfit_training", "budget_training"):
        records.extend(json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8")))
    manifest = [pack(args.out, seed, records) for seed in SEEDS]
    (args.out / "models.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    print(manifest)
