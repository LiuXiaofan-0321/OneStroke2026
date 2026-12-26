"""Exploratory off-grid scale/rotation and matched placement-only controls."""

from __future__ import annotations

import json

import numpy as np
import torch
from PIL import Image

from onestroke_model.controlled_perturbations import PreparedReferenceScorer
from onestroke_model.direct_ink_asds import _ink_stack
from onestroke_model.revision import removal, transfer
from onestroke_model.revision.common import RESULTS
from onestroke_model.revision.protocol import CACHE, save_csv, save_json
from onestroke_model.revision.statistics import paired_means
from onestroke_model.style_scoring import _iou
from onestroke_model.visible_residual import Warp, refine_translation

WORK = CACHE / "stress"


def place(arr, scale, angle, dx, dy):
    s = arr.shape[0]
    m = round(s * scale)
    tile = Image.fromarray(arr).resize((m, m), Image.Resampling.BILINEAR)
    canvas = Image.new("L", (s, s), color=255)
    canvas.paste(tile, ((s - m) // 2, (s - m) // 2))
    rotated = np.asarray(canvas.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=255))
    coords = np.argwhere(rotated < transfer.THRESHOLD)
    pos = coords + np.array([dy, dx])
    if np.any(pos < 0) or np.any(pos >= s):
        raise ValueError("Unexpected clipping in mixed stress test")
    return np.roll(rotated, (dy, dx), axis=(0, 1))


def stress_pair(case):
    edited = transfer.removal(case)
    if edited is None:
        return None
    translated, _, info = edited
    dx, dy = info["dx"], info["dy"]
    src = transfer.square(case.gray)
    deleted = np.roll(translated, (-dy, -dx), axis=(0, 1))
    h = transfer.hashed_order(case.uid, "mixed")
    scale, angle = (0.975, 1.025)[h[0] % 2], (-1.5, 1.5)[h[1] % 2]
    control = place(src, scale, angle, dx, dy)
    user = place(deleted, scale, angle, dx, dy)
    change = (control < transfer.THRESHOLD) & (user >= transfer.THRESHOLD)
    if not change.any():
        return None
    return src, control, user, change, scale, angle, info


def excess(r, control):
    _, t = PreparedReferenceScorer(_ink_stack(r)).align(_ink_stack(control))
    w = Warp.from_search(t)
    extra = refine_translation(control, r, w)
    return {"standard": 1 - _iou(control, w.apply(r)), "extra": 1 - _iou(control, extra.apply(r))}


def run(args):
    torch.set_num_threads(1)
    WORK.mkdir(parents=True, exist_ok=True)
    model, thresholds = transfer.load_b2(args.checkpoint)
    svm, _ = removal.fit(args.mapping)
    rows = []
    for i, case in enumerate(transfer.legacy_cases(args.mapping), 1):
        pair = stress_pair(case)
        if pair is None:
            continue
        src, control, user, change, scale, angle, info = pair
        dest = WORK / (case.uid + ".json")
        if dest.exists():
            rows.append(json.loads(dest.read_text()))
            continue
        images = transfer.canvases(case, transfer.removal(case))
        pr = transfer.read_predictions(case, images)[0, ..., :5]
        pu = transfer.predict(model, thresholds, user)[..., :5]
        r, u = src < transfer.THRESHOLD, user < transfer.THRESHOLD
        controls = excess(r, control < transfer.THRESHOLD)
        methods, changed = removal.assess(u, r, pu, pr, svm)
        record = {
            "cluster": case.cluster,
            "sample_id": case.uid,
            "scale": scale,
            "angle": angle,
            "family": info["family"],
            "changed_warp": int(changed),
        }
        for name, out in methods.items():
            result = removal.score_output(out, change, info["family"])
            # For binary images the union of U and T(R) equals U union the XOR residual.
            fraction = float(out["mask"].sum() / (out["mask"] | u).sum())
            result.update(
                {
                    "residual": fraction,
                    "control": controls[name],
                    "larger": int(fraction > controls[name] + 1e-12),
                }
            )
            record.update({name + "_" + k: v for k, v in result.items()})
        rows.append(record)
        save_json(dest, record)
        if i % 10 == 0:
            print("Mixed", i, flush=True)
    save_csv(RESULTS / "stress.csv", rows)
    fields = [
        k for k in rows[0] if k.startswith(("standard_", "extra_")) and not k.endswith("_label")
    ]
    data = {k: [r[k] for r in rows] for k in fields + ["changed_warp"]}
    comparisons = [
        ("extra_" + k, "standard_" + k)
        for k in ("pixel_iou", "attributed", "grid_iou", "residual", "larger")
    ]
    comparisons += [(name + "_attributed", name + "_svm") for name in ("extra", "standard")]
    stats = paired_means(data, [r["cluster"] for r in rows], comparisons)
    report = {"n": len(rows), "statistics": stats}
    save_json(RESULTS / "stress.json", report)
    print(len(rows), {k: round(v["estimate"], 4) for k, v in stats.items()})


if __name__ == "__main__":
    run(transfer.cli().parse_args())
