"""Independent, label-free views of each raster for frozen B2 transfer.

Run from the bundle root. Registration comes from the image-only shape step.
Annotations define the common intervention and evaluation, never the views.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from onestroke_model.revision import transfer as t
from onestroke_model.revision.protocol import read_csv, save_csv
from onestroke_model.visible_residual import Warp

SIZE = t.SIZE
SPAN = 326  # median long side of thresholded source-training ink, 102/160 * 512
VIEWS = ("original", "tone", "ink", "framed_tone", "framed_ink")


def views(gray):
    """Use only the current raster. Estimate contrast and framing before inference."""
    ink = gray < t.THRESHOLD
    black = np.where(ink, 0, 255).astype(np.uint8)
    _, tone = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU | cv2.THRESH_BINARY)
    x, y, w, h = cv2.boundingRect(ink.astype(np.uint8))
    s = SPAN / max(1, h, w)
    centre = (SIZE - 1) / 2
    m = np.array(
        [[s, 0, centre - s * (x + (w - 1) / 2)], [0, s, centre - s * (y + (h - 1) / 2)]], np.float32
    )

    def frame(a):
        return cv2.warpAffine(a, m, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderValue=255)

    # The source is nearly black on white. Increase the weight of normalized
    # views on pale ink, keeping the unmodified prediction on saturated strokes.
    pale = min(1.0, float(np.median(gray[ink])) / 128.0) if ink.any() else 0.0
    return np.stack([gray, tone, black, frame(tone), frame(black)]), m, pale


def restore(p, m):
    # Warp floating point probabilities back, then make discrete decisions.
    return np.stack(
        [
            cv2.warpAffine(q, m, (SIZE, SIZE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            for q in p
        ]
    )


@torch.inference_mode()
def infer(model, thresholds, images):
    inputs = [views(image) for image in images]
    a = torch.as_tensor(
        np.concatenate([v for v, _, _ in inputs]), device="cuda:0", dtype=torch.float32
    )
    mean = a.new_tensor([0.485, 0.456, 0.406])
    std = a.new_tensor([0.229, 0.224, 0.225])
    x = (a[..., None] / 255.0 - mean) / std
    logits = model(x.permute(0, 3, 1, 2))
    if not logits.is_cuda:
        raise RuntimeError("CUDA required")
    pred = logits[:, :5].sigmoid().cpu().numpy().reshape(len(images), len(VIEWS), 5, SIZE, SIZE)
    result = []
    for image, p, (_, matrix, pale) in zip(images, pred, inputs, strict=True):
        # Each of the two photometric views has a native and recentered version.
        q = (p[1] + p[2] + restore(p[3], matrix) + restore(p[4], matrix)) * 0.25
        mixed = (1 - pale) * p[0] + pale * q
        masks = {
            "tone": p[1] >= thresholds[:, None, None],
            "pooled": q >= thresholds[:, None, None],
            "adaptive": mixed >= thresholds[:, None, None],
        }
        # Keep decisions under the release thresholds and cover unassigned ink
        # using the same completion rule as the previous control.
        mask = masks["adaptive"] & (image[None] < t.THRESHOLD)
        missing = (image < t.THRESHOLD) & ~mask.any(0)
        iy, ix = np.nonzero(missing)
        if len(iy):
            mask[mixed[:, iy, ix].argmax(0), iy, ix] = True
        masks["completed_views"] = mask
        # The same fusion with native or tone-only evidence isolates the
        # contribution of the extra views without any new fitted parameters.
        result.append((masks, {"p": mixed, "raw_p": p[0], "tone_p": p[1]}))
    return result


def image_counts(pred, target):
    """Channel-first equivalent of the released sufficient counts."""
    npred = pred.sum(0, dtype=np.uint8)
    ntrue = target.sum(0, dtype=np.uint8)
    match = np.all(pred == target, axis=0)
    out = {}

    def append(key, x, y):
        out[key + "_pred"] = int(np.count_nonzero(x))
        out[key + "_true"] = int(np.count_nonzero(y))
        out[key + "_tp"] = int(np.count_nonzero(x & y))

    for i in range(5):
        append(f"d{i + 1}", pred[i], target[i])
    append("ink", npred > 0, ntrue > 0)
    append("overlap", npred >= 2, ntrue >= 2)
    out["exact_overlap"] = int(np.count_nonzero(match & (ntrue >= 2)))
    out["exact_singleton"] = int(np.count_nonzero(match & (ntrue == 1)))
    return out


def residual_regions(images, row):
    """Changes on each image's own canvas under the fixed blind registration."""
    warp = Warp(float(row["scale"]), float(row["degrees"]), int(row["dx"]), int(row["dy"]))
    if warp.scale != 1 or warp.degrees != 0:
        raise ValueError("The fixed deletion analysis requires translation-only registrations")
    ref, user = [a < t.THRESHOLD for a in images]
    aligned = warp.apply(ref)
    absent = Warp(1, 0, -warp.dx, -warp.dy).apply(aligned & ~user)
    added = user & ~aligned
    if (absent.sum() + added.sum()) != int(row["changed_pixels"]):
        raise ValueError("Mismatch with the blind shape residual")
    return (absent, added)


def vote(predictions, regions):
    """Retain soft evidence for fusion. Never pass an edit label to this function."""
    totals = {name: np.zeros(5) for name in predictions[0][1]}
    amounts = {k: np.zeros(5) for k in predictions[0][0]}
    for (masks, maps), region in zip(predictions, regions, strict=True):
        if not region.any():
            continue
        for name, p in maps.items():
            totals[name] += p[:, region].astype(float).sum(1)
        for k, labels in masks.items():
            active = labels[:, region].astype(float)
            amounts[k] += (active / np.maximum(1, active.sum(0))).sum(1)
    scores = {k: (v + 1e-9) / (v.sum() + 5e-9) for k, v in totals.items()}
    return {
        **{k: int(a.argmax() + 1) if a.any() else 0 for k, a in amounts.items()},
        "soft": int(scores["p"].argmax() + 1),
        **{f"{k}{i + 1}": float(x) for k, v in scores.items() for i, x in enumerate(v)},
    }


def run(args):
    if not torch.cuda.is_available() or "5080" not in torch.cuda.get_device_name(0):
        raise RuntimeError("RTX 5080 is required")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    model, thresholds = t.load_b2(args.checkpoint)
    model.to("cuda:0")
    print(torch.cuda.get_device_name(0), torch.__version__, "B2", t.SHA_B2, flush=True)
    start = time.monotonic()
    for d in args.domains:
        registration = {r["sample_id"]: r for r in read_csv(args.warps / f"warps_{d}.csv")}
        pixel, edits = [], []
        for i, case in enumerate(t.source_cases(args.archives, args.mapping, d), 1):
            edit = t.removal(case)
            ims = t.canvases(case, edit)
            pred = infer(model, thresholds[:5], ims)
            decisions = (
                vote(pred, residual_regions(ims, registration[case.uid]))
                if edit is not None
                else None
            )
            # Only now score against recorded labels.
            target = np.stack([t.square(c, mask=True) for c in np.moveaxis(case.gt, -1, 0)])
            record = {
                "sample_id": case.uid,
                "cluster": case.cluster,
                "empty_records": case.empty_records,
            }
            for name, m in pred[0][0].items():
                pixel.append(
                    {**record, "variant": name, "seed": 20260709, **image_counts(m, target)}
                )
            if decisions is not None:
                edits.append({**record, **decisions})
            if i % 100 == 0 or i == 1:
                print(d, i, round(time.monotonic() - start, 1), flush=True)
        if set(registration) != {r["sample_id"] for r in edits}:
            raise ValueError("Incorrect deletion set")
        save_csv(args.output / f"views_{d}.csv", pixel)
        save_csv(args.output / f"votes_{d}.csv", edits)
        print(
            d, "done", len(pixel) // 4, len(edits), round(time.monotonic() - start, 1), flush=True
        )


if __name__ == "__main__":
    p = t.cli()
    p.add_argument("--warps", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
