"""Run disjoint, paired character-fold jobs on CUDA, one process per GPU.

Prepare crossfit and external_heads inputs in a fresh checkout. After all workers
exit successfully, run the pooled budget evaluation and the cached reports once.
No human ratings or held-out scores enter fitting, routing or stopping.
"""

from __future__ import annotations

import argparse
import json
import math
from itertools import product
from time import monotonic

import numpy as np
import torch

from onestroke_model.revision import budget, crossfit, crossfit_eval, external_heads
from onestroke_model.revision.common import FOLDS, SEEDS, samples
from onestroke_model.revision.protocol import digest


def assigned(slot, slots):
    """Keep all six fits for a seed and fold on one device."""
    pairs = list(product(SEEDS, FOLDS))
    if not 0 <= slot < slots <= len(pairs):
        raise ValueError("Use zero-based slots with one or more complete pairs per worker")
    return pairs[slot::slots]


def check_inputs():
    meta = json.loads((crossfit.WORK / "inputs.json").read_text())
    ids = [row["sample_id"] for row in samples()]
    if (
        meta["ids"] != ids
        or meta["version"] != crossfit.VERSION
        or meta["sha256"] != digest(crossfit.INPUT_FILE)
    ):
        raise ValueError("Training inputs do not match the frozen manifest")
    ext = json.loads((external_heads.WORK / "inputs.json").read_text())
    if digest(external_heads.SOURCE) != ext["input_sha256"]:
        raise ValueError("External input archive failed verification")
    return ids


def run(slot, slots, device):
    pairs = assigned(slot, slots)
    device = crossfit.resolve_device(device)
    if device.type != "cuda":
        raise ValueError("This worker requires CUDA")
    torch.cuda.set_device(device.index if device.index is not None else 0)
    torch.set_num_threads(1)
    ids = check_inputs()
    inputs = np.load(crossfit.INPUT_FILE, mmap_mode="r")
    start = monotonic()
    print("Worker", slot, device, torch.cuda.get_device_name(device), pairs, flush=True)
    for seed, fold in pairs:
        for variant in crossfit.VARIANTS:
            path = crossfit.model_path(variant, seed, fold)
            if not path.with_suffix(".json").is_file():
                crossfit.fit(variant, seed, fold, device=device)
            crossfit.check_device(path, device)
            # Recreate held-out predictions even on resume to avoid stale decodes.
            crossfit_eval.evaluate_one(variant, seed, fold, ids, inputs, device=device)
            print("Evaluated", path.stem, round(monotonic() - start, 1), flush=True)
        budget.fit(budget.BUDGETS, [fold], [seed], device=device)
        print("Finished pair", seed, fold, round(monotonic() - start, 1), flush=True)
    external_heads.evaluate(external_heads.HEADS, device=device, pairs=set(pairs))
    print("Finished worker", slot, round(monotonic() - start, 1), flush=True)


def planned_updates(ids, pairs):
    total = 0
    for seed, fold in pairs:
        train, _, _, _ = crossfit.partition(ids, fold)
        sizes = [len(train)] * len(crossfit.VARIANTS)
        sizes.extend(len(budget.limited_indices(ids, train, seed, b)) for b in budget.BUDGETS)
        total += sum(math.ceil(n / crossfit.BATCH) * crossfit.EPOCHS for n in sizes)
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slot", type=int, required=True)
    parser.add_argument("--slots", type=int, required=True)
    parser.add_argument("--device", help="CUDA device, defaults to cuda:<slot>")
    parser.add_argument("--plan", action="store_true", help="Verify inputs and list jobs only")
    args = parser.parse_args()
    if args.plan:
        pairs = assigned(args.slot, args.slots)
        print(pairs, planned_updates(check_inputs(), pairs), "optimizer steps")
    else:
        run(args.slot, args.slots, args.device or f"cuda:{args.slot}")
