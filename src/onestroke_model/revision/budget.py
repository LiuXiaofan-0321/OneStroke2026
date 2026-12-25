"""Matched-update one-versus-four label study for character generalization."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from onestroke_model.revision import crossfit as train
from onestroke_model.revision.budget_design import BUDGETS, limited_indices
from onestroke_model.revision.common import FOLDS, RESULTS, SEEDS, samples
from onestroke_model.revision.crossfit_eval import collapse_counts
from onestroke_model.revision.pixels import ablation, counts
from onestroke_model.revision.protocol import digest, save_json


def path(b):
    return train.WORK / f"budget_{b}"


def model(b, seed, fold, ids):
    f = train.model_path("overlap", seed, fold, path(b))
    meta = json.loads(f.with_suffix(".json").read_text())
    idx, held, _, _ = train.partition(ids, fold)
    selected = limited_indices(ids, idx, seed, b)
    if meta["epoch_presentations"] != [ids[i] for i in selected] or meta["per_character"] != b:
        raise ValueError("Training subset does not match the fixed assignment")
    if meta["input_sha256"] != digest(train.INPUT_FILE):
        raise ValueError("Unexpected input file")
    meta["last_loss"] = meta.pop("loss")[-1]
    return train.load_model("overlap", seed, fold, path(b)), held, meta


def fit(budgets, folds, seeds, device="cpu"):
    device = train.resolve_device(device)
    ids = [r["sample_id"] for r in samples()]
    for seed in seeds:
        for fold in folds:
            for b in budgets:
                f = train.model_path("overlap", seed, fold, path(b))
                if not f.with_suffix(".json").exists():
                    print("Starting", b, seed, fold, flush=True)
                    train.fit("overlap", seed, fold, budget=b, work=path(b), device=device)
                train.check_device(f, device)
                model(b, seed, fold, ids)
                print("Completed", b, seed, fold, flush=True)


@torch.inference_mode()
def evaluate(device="cpu"):
    device = train.resolve_device(device)
    ids = [r["sample_id"] for r in samples()]
    inputs = np.load(train.INPUT_FILE, mmap_mode="r")
    rows = []
    manifest = []
    for b in BUDGETS:
        for seed in SEEDS:
            for fold in FOLDS:
                parser, indices, meta = model(b, seed, fold, ids)
                parser.to(device)
                manifest.append(meta)
                for start in range(0, len(indices), train.BATCH):
                    idx = indices[start : start + train.BATCH]
                    x = torch.from_numpy(inputs[idx, :1]) / 255.0
                    pred = (
                        train.predict(parser(x.to(device)), "overlap")
                        .permute(0, 2, 3, 1)
                        .cpu()
                        .numpy()
                    )
                    for i, m in zip(idx, pred, strict=True):
                        y = inputs[i, 1:].transpose(1, 2, 0) > 0
                        rows.append(
                            {
                                "variant": f"budget_{b}",
                                "seed": seed,
                                "cluster": ids[i].split("/")[0],
                                "sample_id": ids[i],
                                **counts(m, y),
                            }
                        )
                print("Evaluated", b, seed, fold, flush=True)
    stats = ablation(rows, reference="budget_4")
    collapse_counts(rows, RESULTS / "budget_counts.csv")
    save_json(RESULTS / "budget_training.json", manifest)
    save_json(RESULTS / "budget_segmentation.json", stats)


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--budgets", type=int, nargs="+", choices=BUDGETS, default=BUDGETS)
    p.add_argument("--folds", type=int, nargs="+", choices=FOLDS, default=FOLDS)
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--only", choices=("train", "evaluation"))
    args = p.parse_args()
    if args.only != "evaluation":
        fit(args.budgets, args.folds, args.seeds, args.device)
    if args.only != "train":
        evaluate(args.device)
