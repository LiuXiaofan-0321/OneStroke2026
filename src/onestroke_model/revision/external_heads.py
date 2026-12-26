"""Frozen external head comparison. No external fine-tuning or threshold selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image

from onestroke_model.expert_candidate_pairs import LEGACY_CHARACTER_NAMES
from onestroke_model.revision import crossfit as train
from onestroke_model.revision import transfer
from onestroke_model.revision.common import FOLDS, RESULTS, SEEDS
from onestroke_model.revision.external_head_summary import SINGLE, summarize, write_counts
from onestroke_model.revision.pixels import counts
from onestroke_model.revision.protocol import CACHE, digest, read_csv, save_csv, save_json

WORK = CACHE / "external_heads"
SOURCE = WORK / "images.npz"
HEADS = ("overlap", "exclusive")
SOURCES = ("w", "k")


def resized(case):
    """Match the B2 padded field of view at auxiliary resolution, including labels."""
    image = train.resize_ink(transfer.square(case.gray))
    shape = (train.SIZE, train.SIZE)
    target = np.stack(
        [
            np.asarray(
                Image.fromarray(transfer.square(mask, mask=True)).resize(
                    shape, Image.Resampling.NEAREST
                )
            )
            for mask in np.moveaxis(case.gt, -1, 0)
        ],
        axis=2,
    )
    if not target.any() or not image.any():
        raise ValueError("Empty input or labels after resizing")
    return image, target


def shared_with_project(archives):
    path = archives / transfer.SOURCES["k"][0]
    if digest(path) != transfer.SOURCES["k"][3]:
        raise ValueError("Incorrect CCSE-Kai archive")
    with ZipFile(path) as z:
        items = json.loads(z.read("annotations/instances_test2021.json"))["images"]
    ids = {"k-" + str(row["id"]) for row in items if row["font"] in LEGACY_CHARACTER_NAMES.values()}
    if len(ids) != 6 or len({row["font"] for row in items}) != 937:
        raise ValueError("Unexpected character metadata")
    return ids


def prepare(archives):
    shared = shared_with_project(archives)
    ids, images, targets = [], [], []
    complete = set()
    for source in SOURCES:
        for case in transfer.ccse_cases(archives, source):
            if case.empty_records:
                continue
            complete.add(case.uid)
            if case.uid in shared:
                continue
            x, y = resized(case)
            ids.append(case.uid)
            images.append(x)
            targets.append(y)
    if len(complete) != 729 + 439 or len(set(ids)) != len(ids) or set(ids) != complete - shared:
        raise ValueError("Unexpected source coverage")
    WORK.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(SOURCE, ids=ids, x=np.stack(images), y=np.stack(targets))
    record = {
        "size": train.SIZE,
        "canvas": transfer.SIZE,
        "content": transfer.CONTENT,
        "sources": {k: transfer.SOURCES[k][-1] for k in SOURCES},
        "kai_shared_with_project": sorted(shared),
        "kai_shared_without_empty_masks": sorted(complete & shared),
        "images": {s: sum(i.startswith(s + "-") for i in ids) for s in SOURCES},
    }
    save_json(WORK / "inputs.json", {**record, "input_sha256": digest(SOURCE)})
    print(record, flush=True)


@torch.inference_mode()
def collect(model, variant, seed, fold, ids, inputs, targets):
    """Label at 160. Collapse only after binarizing the overlapping model."""
    for start in range(0, len(ids), train.BATCH):
        indices = slice(start, start + train.BATCH)
        x = torch.from_numpy(inputs[indices, None]) / 255
        logits = model(x.to(next(model.parameters()).device)).cpu()
        pred = train.predict(logits, variant)
        outputs = {variant: pred[:, :5]}
        if variant == "overlap":
            winner = logits[:, :5].argmax(1, keepdim=True)
            outputs[SINGLE] = pred[:, :5] & (torch.arange(5)[None, :, None, None] == winner)
            if not torch.equal(outputs[SINGLE].any(1), outputs["overlap"].any(1)):
                raise ValueError("Single label projection changed the ink")
        for label, probs in outputs.items():
            pixels = probs.permute(0, 2, 3, 1).numpy()
            for uid, actual, binary in zip(ids[indices], targets[indices], pixels, strict=True):
                yield {
                    "sample_id": str(uid),
                    "variant": label,
                    "seed": seed,
                    "fold": fold,
                    **counts(binary, actual, endpoint=False),
                }


def record_path(variant, seed, fold):
    return WORK / f"{variant}_{seed}_{fold}.csv"


def signature(variant, seed, fold, inputs):
    return {"checkpoint": digest(train.model_path(variant, seed, fold)), "inputs": inputs}


def evaluate(heads, *, device="cpu", pairs=None):
    device = train.resolve_device(device)
    meta = json.loads((WORK / "inputs.json").read_text())
    if digest(SOURCE) != meta["input_sha256"]:
        raise ValueError("Rebuild external inputs")
    with np.load(SOURCE, allow_pickle=False) as data:
        ids, inputs, targets = data["ids"], data["x"], data["y"]
    for variant in heads:
        for seed in SEEDS:
            for fold in FOLDS:
                if pairs is not None and (seed, fold) not in pairs:
                    continue
                path = record_path(variant, seed, fold)
                record = path.with_suffix(".json")
                sig = signature(variant, seed, fold, meta["input_sha256"])
                if record.exists() and path.exists():
                    if json.loads(record.read_text()) == {**sig, "output_sha256": digest(path)}:
                        continue
                    raise ValueError("External counts from another experiment")
                model = train.load_model(variant, seed, fold).to(device)
                rows = collect(model, variant, seed, fold, ids, inputs, targets)
                save_csv(path, rows)
                save_json(record, {**sig, "output_sha256": digest(path)})
                print(variant, seed, fold, "complete", flush=True)


def release(*, projection=False):
    meta = json.loads((WORK / "inputs.json").read_text())
    fingerprint = meta.pop("input_sha256")
    if fingerprint != digest(SOURCE):
        raise ValueError("Changed input cache")
    rows = []
    fits = []
    for variant in ("overlap",) if projection else HEADS:
        for seed in SEEDS:
            for fold in FOLDS:
                p = record_path(variant, seed, fold)
                sig = signature(variant, seed, fold, fingerprint)
                if json.loads(p.with_suffix(".json").read_text()) != {
                    **sig,
                    "output_sha256": digest(p),
                }:
                    raise ValueError("Changed output or checkpoint")
                rows.extend(read_csv(p))
                fits.append(
                    {
                        "variant": variant,
                        "seed": seed,
                        "fold": fold,
                        "checkpoint": sig["checkpoint"],
                    }
                )
    stats = summarize(rows, meta, projection=projection)
    write_counts(rows, RESULTS / "external_projection_counts.csv.gz" if projection else None)
    save_json(
        RESULTS / ("external_projection.json" if projection else "external_heads.json"),
        {"metadata": meta, "fits": fits, "statistics": stats},
    )
    for source, detail in stats.items():
        print(
            source,
            detail["contrasts"]["overlap - " + (SINGLE if projection else "exclusive")]["macro"],
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives", type=Path, default=Path("incoming"))
    p.add_argument("--only", choices=("prepare", "overlap", "exclusive", "report", "projection"))
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.only in (None, "prepare"):
        prepare(args.archives)
    if args.only is None or args.only in HEADS:
        evaluate(HEADS if not args.only else (args.only,), device=args.device)
    if args.only in (None, "report", "projection"):
        release(projection=args.only == "projection")


if __name__ == "__main__":
    main()
