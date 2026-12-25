"""Frozen, generic visual features on the very same thresholded silhouettes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from onestroke_model.data.transforms import normalize_rgb
from onestroke_model.revision.common import DIRECT, RESULTS, glyph
from onestroke_model.revision.protocol import digest, read_csv, save_csv, save_json
from onestroke_model.revision.statistics import paired_spearman, within_character
from onestroke_model.style_scoring import _iou
from onestroke_model.visible_residual import Warp

REPO = "facebook/dinov2-small"
REV = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
WEIGHTS = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
CONFIG = "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d"


def prepare(ink, crop):
    # Full canvas for the primary comparison. The standard 256->224 centre
    # crop is an explicit sensitivity check since it may cut off strokes.
    image = Image.fromarray((~ink).astype(np.uint8) * 255).convert("RGB")
    side = 256 if crop else 224
    image = image.resize((side, side), Image.Resampling.BICUBIC)
    if crop:
        image = image.crop((16, 16, 240, 240))
    return normalize_rgb(image, "imagenet")


@torch.inference_mode()
def compare(model, x, y, b):
    data = [prepare(v, False) for v in (x, y, b)] + [prepare(v, True) for v in (x, b)]
    features = model(pixel_values=torch.from_numpy(np.stack(data))).last_hidden_state
    features = torch.nn.functional.normalize(features, dim=2)
    if features.shape != (5, 257, 384):
        raise ValueError("Expected class token followed by a 16 by 16 patch grid")
    values = {}
    for prefix, i, j in (("unaligned", 0, 1), ("aligned", 0, 2), ("crop", 3, 4)):
        similarity = (features[i] * features[j]).sum(1)
        values[prefix + "_cls"] = similarity[0].item()
        values[prefix + "_patch"] = similarity[1:].mean().item()
    return values


def evaluate(folder):
    from transformers import Dinov2Model

    torch.set_num_threads(1)
    if digest(folder / "config.json") != CONFIG or digest(folder / "model.safetensors") != WEIGHTS:
        raise ValueError(f"Expected {REPO} at {REV}")
    model = Dinov2Model.from_pretrained(folder, local_files_only=True, use_safetensors=True).eval()
    data = read_csv(DIRECT)
    scores = []
    for i, r in enumerate(data, 1):
        x, y = [glyph(r[s + "_instance_id"]) < 240 for s in ("candidate", "reference")]
        transform = Warp(
            float(r["direct_selected_scale"]),
            float(r["direct_selected_rotation_degrees"]),
            int(float(r["direct_selected_translation_x"])),
            int(float(r["direct_selected_translation_y"])),
        )
        b = transform.apply(y)
        if abs(_iou(x, b) - float(r["direct_alignment_ink_iou"])) > 1e-12:
            raise ValueError("Not the frozen direct-ink warp")
        scores.append(
            {"pair_id": r["source_pair_id"], "char_id": r["char_id"], **compare(model, x, y, b)}
        )
        if i % 10 == 0:
            print("DINOv2", i, flush=True)
    if len(scores) != 150 or len({r["pair_id"] for r in scores}) != 150:
        raise ValueError("Need all distinct pairs")
    save_csv(RESULTS / "visual_features.csv", scores)
    y = np.array([float(r["human_mean"]) for r in data])
    g = np.array([r["char_id"] for r in data])
    features = {k: np.array([r[k] for r in scores]) for k in list(scores[0])[2:]}
    contrasts = [("direct", k) for k in features]
    features["direct"] = np.array([float(r["direct_ink_asds_score"]) for r in data])
    report = {
        "repo": REPO,
        "revision": REV,
        "sha256": WEIGHTS,
        "spearman": paired_spearman(features, y, g, contrasts),
        "within": within_character(features, y, g, contrasts),
    }
    save_json(RESULTS / "visual_features.json", report)
    print(report["spearman"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    evaluate(p.parse_args().model)
