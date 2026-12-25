"""Character-held-out auxiliary parser. The 18 archival runs stay unchanged.

Run sequentially on one device or one worker per fold. No pretrained features, human
scores, test-set calibration, early stopping, or checkpoint selection.
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from onestroke_model.losses.multilabel import (
    _morphological_boundary,
    dice_loss_from_probs,
    focal_loss_from_logits,
)
from onestroke_model.models.unet import UNet
from onestroke_model.revision.common import FOLDS, SEEDS, checked_glyph, fold_of, samples
from onestroke_model.revision.protocol import CACHE, digest, save_json

SIZE = 160
WIDTH = 16
BATCH = 8
EPOCHS = 40
VARIANTS = ("overlap", "exclusive", "no_endpoint", "no_boundary")
VERSION = "family-unet16-160-v1"
WORK = CACHE / "crossfit"
INPUT_FILE = WORK / "inputs.npy"


def pack_inputs():
    """Freeze downsampled inputs once. Channel zero is darkness, channels 1:7 are GT."""
    rows = samples()
    WORK.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(
        INPUT_FILE, mode="w+", dtype=np.uint8, shape=(len(rows), 7, SIZE, SIZE)
    )
    for i, row in enumerate(rows):
        gray, masks = checked_glyph(row)
        out[i, 0] = resize_ink(gray)
        for c in range(6):
            out[i, 1 + c] = np.asarray(
                Image.fromarray(masks[:, :, c]).resize((SIZE, SIZE), Image.Resampling.NEAREST)
            )
    out.flush()
    save_json(
        WORK / "inputs.json",
        {"ids": [r["sample_id"] for r in rows], "version": VERSION, "sha256": digest(INPUT_FILE)},
    )


def resize_ink(gray):
    return 255 - np.asarray(Image.fromarray(gray).resize((SIZE, SIZE), Image.Resampling.BILINEAR))


def partition(ids, fold):
    if fold not in FOLDS:
        raise ValueError("Invalid fold")
    train = [i for i, sid in enumerate(ids) if fold_of(sid) != fold]
    test = [i for i, sid in enumerate(ids) if fold_of(sid) == fold]

    def chars(indices):
        return sorted({int(ids[i].split("/")[0]) for i in indices})

    if not train or not test or set(chars(train)).intersection(chars(test)):
        raise ValueError("Require disjoint character sets")
    return train, test, chars(train), chars(test)


def exclusive_target(directions):
    """A unit mass split across valid families at crossings, plus background."""
    n = directions.sum(1, keepdim=True)
    return torch.cat([directions / n.clamp_min(1), (n == 0).float()], 1)


def direction_probs(logits, variant):
    if variant == "exclusive":
        # A zero background logit fixes the additive softmax degree of freedom.
        return F.softmax(torch.cat([logits[:, :5], torch.zeros_like(logits[:, :1])], 1), 1)
    return torch.sigmoid(logits[:, :5])


def predict(logits, variant):
    p = direction_probs(logits, variant)
    if variant == "exclusive":
        dirs = F.one_hot(p.argmax(1), 6).permute(0, 3, 1, 2)[:, :5].bool()
    else:
        dirs = p >= 0.5
    end = (logits[:, 5:6] >= 0) if variant != "no_endpoint" else torch.zeros_like(dirs[:, :1])
    return torch.cat([dirs, end], 1)


def objective(logits, y, variant):
    d, e = y[:, :5], y[:, 5:6]
    p = direction_probs(logits, variant)
    if variant == "exclusive":
        classification = -(exclusive_target(d) * p.clamp_min(1e-7).log()).sum(1).mean()
    else:
        classification = F.binary_cross_entropy_with_logits(logits[:, :5], d)
    loss = classification + dice_loss_from_probs(p[:, :5], d)
    q = p[:, :5]
    if variant != "no_endpoint":
        ep = logits[:, 5:6].sigmoid()
        loss = loss + focal_loss_from_logits(logits[:, 5:6], e, alpha=0.75)
        loss = loss + dice_loss_from_probs(ep, e)
        q = torch.cat([q, ep], 1)
    if variant != "no_boundary":
        b = _morphological_boundary(q)
        target = _morphological_boundary(y[:, : q.shape[1]])
        loss = loss + 0.2 * (
            F.binary_cross_entropy(b.clamp(1e-5, 1 - 1e-5), target)
            + dice_loss_from_probs(b, target)
        )
    return loss


def augmented(batch):
    x = batch[:, :1] / 255.0
    y = batch[:, 1:].float()
    theta = torch.zeros((len(x), 2, 3))
    scale = 1.0 / torch.empty(len(x)).uniform_(0.90, 1.10)
    theta[:, 0, 0] = theta[:, 1, 1] = scale
    theta[:, :, 2].uniform_(-8.0 / SIZE, 8.0 / SIZE)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", align_corners=False)
    y = F.grid_sample(y, grid, mode="nearest", align_corners=False)
    return x, y


def model_path(variant, seed, fold, work=WORK):
    return work / f"{variant}_{seed}_fold{fold}.pt"


def load_model(variant, seed, fold, work=WORK):
    path = model_path(variant, seed, fold, work)
    info = json.loads(path.with_suffix(".json").read_text())
    ids = [r["sample_id"] for r in samples()]
    _, _, train_chars, test_chars = partition(ids, fold)
    if (
        info["version"],
        info["variant"],
        info["seed"],
        info["fold"],
        info["train_chars"],
        info["test_chars"],
        info["epochs"],
        info["checkpoint"],
    ) != (VERSION, variant, seed, fold, train_chars, test_chars, EPOCHS, digest(path)):
        raise ValueError(f"Invalid cross-fit model {path}")
    model = UNet(1, 6, WIDTH)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval().to(memory_format=torch.channels_last)


def resolve_device(request):
    """Respect an explicit GPU request. Never start a CPU job in its place."""
    device = torch.device(request)
    if device.type not in ("cuda", "cpu"):
        raise ValueError("Choose cpu, cuda, or cuda:N")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested but unavailable. Check the PyTorch CUDA build and driver."
            )
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError("CUDA index is not visible to this process")
    return device


def check_device(path, device):
    info = json.loads(path.with_suffix(".json").read_text())
    if torch.device(info.get("device", "cpu")).type != torch.device(device).type:
        raise ValueError(
            "Different training backend in this work directory. Use a separate checkout."
        )


def fit(variant, seed, fold, *, budget=None, work=WORK, device="cpu"):
    device = resolve_device(device)
    if (work == WORK) != (budget is None):
        raise ValueError("Keep limited-budget fits outside the main grid")
    path = model_path(variant, seed, fold, work)
    path.parent.mkdir(parents=True, exist_ok=True)
    inputs = json.loads((WORK / "inputs.json").read_text())
    ids = [r["sample_id"] for r in samples()]
    if (
        ids != inputs["ids"]
        or inputs["sha256"] != digest(INPUT_FILE)
        or inputs["version"] != VERSION
    ):
        raise ValueError("Rebuild auxiliary inputs")
    train, test, train_chars, test_chars = partition(ids, fold)
    budget_log = {}
    if budget is not None:
        from onestroke_model.revision.budget_design import limited_indices

        train = limited_indices(ids, train, seed, budget)
        budget_log = {
            "per_character": budget,
            "epoch_presentations": [ids[i] for i in train],
            "updates": EPOCHS * math.ceil(len(train) / BATCH),
        }
    data = torch.from_numpy(np.load(INPUT_FILE, mmap_mode="c"))
    train_idx = torch.tensor(train)
    torch.manual_seed(seed)
    model = UNet(1, 6, WIDTH).to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    history = []
    for epoch in range(EPOCHS):
        lr = 2e-5 + 0.5 * (2e-3 - 2e-5) * (1 + math.cos(math.pi * epoch / (EPOCHS - 1)))
        optimizer.param_groups[0]["lr"] = lr
        order = train_idx[torch.randperm(len(train_idx))]
        total = 0.0
        for index in order.split(BATCH):
            # Use identical CPU augmentation draws at the input to each model.
            x, y = augmented(data[index])
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(x), y, variant)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(index)
        history.append(total / len(train))
        print(path.stem, "epoch", epoch + 1, "training loss", round(history[-1], 5), flush=True)
    torch.save(model.state_dict(), path)
    save_json(
        path.with_suffix(".json"),
        {
            "version": VERSION,
            "variant": variant,
            "seed": seed,
            "fold": fold,
            "train_n": len(set(train)),
            **budget_log,
            "test_n": len(test),
            "train_chars": train_chars,
            "test_chars": test_chars,
            "input_sha256": inputs["sha256"],
            "epochs": EPOCHS,
            "loss": history,
            "checkpoint": digest(path),
            "torch": str(torch.__version__),
            "threads": torch.get_num_threads(),
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:N")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--folds", type=int, choices=FOLDS, nargs="+", default=FOLDS)
    parser.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    parser.add_argument("--variants", choices=VARIANTS, nargs="+", default=VARIANTS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.prepare:
        pack_inputs()
        return
    device = resolve_device(args.device)
    for variant in args.variants:
        for seed in args.seeds:
            for fold in args.folds:
                info = model_path(variant, seed, fold).with_suffix(".json")
                if info.exists():
                    check_device(info, device)
                    load_model(variant, seed, fold)
                    continue
                fit(variant, seed, fold, device=device)


if __name__ == "__main__":
    main()
