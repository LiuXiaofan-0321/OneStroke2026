"""Assemble a private Windows handoff from prepared inputs at the repository root.

Use --archives for the two CCSE archives and stroke_vector_mapping.py.
The frozen B2 checkpoint must be the real LFS object. Do not commit this ZIP.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = "OneStroke5080/"


def payload(archives, checkpoint):
    sources = {}
    for area in (
        "artifacts/revision_work/crossfit/inputs.npy",
        "artifacts/revision_work/crossfit/inputs.json",
        "artifacts/revision_work/external_heads/images.npz",
        "artifacts/revision_work/external_heads/inputs.json",
        "artifacts/revision_work/natural/train.npz",
        "artifacts/revision_work/removal/svm.npz",
        "artifacts/data_qc/dataset_qc_audit_v1.csv",
        "artifacts/data_qc/manifest_qc_v1.csv",
        "artifacts/data_qc/standard_splits_qc_v1.csv",
        "artifacts/data_audit/splits.csv",
        "configs/segformer_b2_v1_delivery.yaml",
        "artifacts/paper_ijdar/spatial_score_development/development_features_and_predictions.csv",
    ):
        sources[area] = ROOT / area
    for name in (
        "natural_allocations.csv",
        "development_ablations.csv",
        "group_sensitivity_predicted.json",
        "crossfit_pairs.csv",
        "external_audit.json",
        "pixels_w.csv",
        "pixels_project.csv",
        "removal_w.csv",
        "removal_project.csv",
    ):
        area = "artifacts/paper_ijdar/revision/" + name
        sources[area] = ROOT / area
    for name in (
        "kaiti_chinese_stroke_2021.zip",
        "handwritten_chinese_stroke_2021.zip",
        "stroke_vector_mapping.py",
    ):
        sources["incoming/" + name] = archives / name
    sources["checkpoints/segformer_b2_v1/best.pt"] = checkpoint
    with sources["artifacts/data_qc/standard_splits_qc_v1.csv"].open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["split"] == "test":
                d = ROOT / "data/legacy_gt_v1/output_img" / row["sample_id"]
                for p in [*d.glob("*.jpg"), d / "0.npy"]:
                    sources[p.relative_to(ROOT).as_posix()] = p
    return sources


def build(args):
    files = payload(args.archives, args.checkpoint)
    code = {
        p.relative_to(ROOT).as_posix(): p.read_bytes()
        for p in (ROOT / "src/onestroke_model").rglob("*.py")
    }
    for p in (
        "AGENT_PROMPT_zh.md",
        "README_zh.md",
        "RUN.cmd",
        "compat/sitecustomize.py",
        "experiment.py",
        "launch.py",
        "keep-framework.txt",
    ):
        raw = (HERE / p).read_bytes().replace(b"\r\n", b"\n")
        code["AGENTS.md" if p == "AGENT_PROMPT_zh.md" else p] = (
            raw.replace(b"\n", b"\r\n") if p.endswith(".cmd") else raw
        )
    code["figures/build_crossings.py"] = (
        ROOT / "paper/figures/revision/build_crossings.py"
    ).read_bytes()
    code["reference/INK_SUPPORT.md"] = (ROOT / "paper/revision/INK_SUPPORT.md").read_bytes()
    dest = args.output
    dest.parent.mkdir(exist_ok=True, parents=True)
    temp = dest.with_suffix(".part")
    with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=3) as z:
        hashes = {}
        for name, source in sorted(files.items()):
            with source.open("rb") as f:
                hashes[name] = hashlib.file_digest(f, "sha256").hexdigest()
            store = source.suffix in (".pt", ".npz", ".zip", ".jpg")
            z.write(source, PREFIX + name, compress_type=ZIP_STORED if store else ZIP_DEFLATED)
        if (
            hashes["checkpoints/segformer_b2_v1/best.pt"]
            != "64df27aafc0eeecc07c0ac52c6ff00eef6b290ae7baf964cd5cf786262f395ce"
        ):
            raise ValueError("Expected the original B2 weights")
        z.writestr(PREFIX + "INPUTS.json", json.dumps(hashes, indent=2, sort_keys=True))
        code["SOURCE.json"] = json.dumps(
            {n: hashlib.sha256(b).hexdigest() for n, b in code.items()}, indent=2, sort_keys=True
        ).encode()
        for n, b in sorted(code.items()):
            z.writestr(PREFIX + n, b)
    with ZipFile(temp) as z:
        if z.testzip() or len(z.namelist()) != len({p.casefold() for p in z.namelist()}):
            raise ValueError("Archive failed verification")
    temp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=ROOT / "incoming")
    parser.add_argument(
        "--checkpoint", type=Path, default=ROOT / "checkpoints/segformer_b2_v1/best.pt"
    )
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args())
