"""Separate the original range/spacing confound and audit the clipping screen.

All added comparisons preserve the legacy valid-row set for pairing. Independent
raster checks evaluate the historical bounding-box heuristic without changing it.
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
from PIL import Image

from onestroke_model.alignment_ablation import _score_pre_aligned
from onestroke_model.controlled_perturbations import apply_perturbation
from onestroke_model.perturbation_benchmark import load_reference_cache
from onestroke_model.revision.common import RESULTS
from onestroke_model.revision.protocol import CACHE, PAPER, read_csv, save_csv, save_json
from onestroke_model.revision.statistics import paired_means
from onestroke_model.style_scoring import _centroid, _ink, _scale_rotate
from onestroke_model.visible_residual import Warp

RAW = CACHE / "registration"
OLD = PAPER / "controlled_perturbation/perturbation_results.csv"
INDEX = "references/cache/segformer_b2_v1/index.json"


def cropped(arr, margin, h, w):
    return bool(
        arr[:margin].any()
        or arr[margin + h :].any()
        or arr[:, :margin].any()
        or arr[:, margin + w :].any()
    )


def raster_clipping(foreground, scale, angle, *, dx=0, dy=0):
    """Replay resize, paste, rotation and translation on a larger canvas.

    The margins preserve the centre and integer paste offset. Test loss
    after every stage, including at the intermediate scaling step.
    """
    h, w = foreground.shape
    margin = max(h, w) // 2
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    if size[0] > w + 2 * margin or size[1] > h + 2 * margin:
        raise ValueError("Insufficient audit margin")
    scaled = Image.fromarray(foreground.astype(np.uint8)).resize(size, Image.Resampling.NEAREST)
    canvas = Image.new("L", (w + 2 * margin, h + 2 * margin))
    canvas.paste(scaled, (margin + (w - size[0]) // 2, margin + (h - size[1]) // 2))
    if cropped(np.asarray(canvas), margin, h, w):
        return True
    if angle:
        canvas = canvas.rotate(angle, resample=Image.Resampling.NEAREST, fillcolor=0)
        if cropped(np.asarray(canvas), margin, h, w):
            return True
    if dx or dy:
        translated = np.roll(np.asarray(canvas), (dy, dx), axis=(0, 1))
        return cropped(translated, margin, h, w)
    return False


def translated_iou(user, n_user, candidate, dx, dy):
    """Exact IoU on the intersection of two translated canvases without allocating a warp."""
    h, w = user.shape
    if abs(dx) >= w or abs(dy) >= h:
        return 0.0
    sx, sy = max(0, -dx), max(0, -dy)
    ex, ey = min(w, w - dx), min(h, h - dy)
    left = candidate[sy:ey, sx:ex]
    right = user[sy + dy : ey + dy, sx + dx : ex + dx]
    a = int(np.count_nonzero(left))
    if not n_user and not a:
        return 1.0
    both = int(np.count_nonzero(left & right))
    return both / (n_user + a - both)


def dense_candidates():
    """362 new points outside the original 63 positions, at identical resolution."""
    for i in range(12, 29):
        for j in range(-12, 13):
            if 16 <= i <= 24 and -3 <= j <= 3:
                continue
            yield i / 20.0, float(j)


def best_extensions(reference, users, initial):
    """Retain original candidate on exact tie. Same centroid and raster convention."""
    best = list(initial)
    source = _ink(reference)
    prepared = [(_centroid(u), int(u.sum())) for u in users]
    for s, angle in dense_candidates():
        m = _scale_rotate(source, s, angle)
        n = int(m.sum())
        if not n:
            continue
        cx, cy = _centroid(m)
        for i, u in enumerate(users):
            (x, y), nu = prepared[i]
            if n <= best[i][0] * nu or best[i][0] == 1:
                # Even before cropping, candidate area bounds intersection.
                continue
            dx, dy = round(x - cx), round(y - cy)
            score = translated_iou(u, nu, m, dx, dy)
            if score > best[i][0]:
                best[i] = (score, Warp(s, angle, dx, dy))
    return best


def loss(u, r):
    return (
        100.0
        - _score_pre_aligned(u, r, alignment_policy={}, selected_transform={})[
            "prototype_structure_score"
        ]
    )


def audit_reference(ref, source_rows):
    r = ref["masks"].astype(bool)
    ri = _ink(r)
    center = _centroid(ri)
    fg = r.any(-1)
    rows = []
    users = []
    initial = []
    for row in source_rows:
        edit, level = row["perturbation"], float(row["severity"])
        eligible = row["status"] == "valid"
        info = json.loads(row["perturbation_metadata_json"])
        any_loss = False
        if row["family"] == "nuisance":
            any_loss = raster_clipping(
                fg,
                info.get("scale", 1.0),
                info.get("rotation_degrees", 0.0),
                dx=info.get("translation_x", 0),
                dy=info.get("translation_y", 0),
            )
        record = {
            "ref": ref["reference_id"],
            "style": ref["style_id"],
            "edit": edit,
            "level": level,
            "family": row["family"],
            "eligible": int(eligible),
            "raster_loss": int(any_loss),
            "none": "",
            "translation": "",
            "constrained": "",
            "wide_fine": "",
            "new_winner": "",
        }
        rows.append(record)
        if not eligible:
            continue
        outcome = apply_perturbation(r, ref["reference_id"], edit, level)
        if not outcome.valid:
            raise ValueError("Invalid historical observation")
        u = outcome.masks
        x, y = _centroid(_ink(u))
        shift = Warp(1.0, 0.0, round(x - center[0]), round(y - center[1]))
        old = Warp(
            float(row["selected_scale"]),
            float(row["selected_rotation_degrees"]),
            int(float(row["selected_translation_x"])),
            int(float(row["selected_translation_y"])),
        )
        initial.append((float(row["alignment_ink_iou"]), old))
        users.append(u)
        record.update(
            {
                "none": loss(u, r),
                "translation": loss(u, shift.apply(r)),
                "constrained": float(row["score_drop_from_identity"]),
            }
        )
    best = best_extensions(r, [_ink(u) for u in users], initial)
    for record, u, (_, old), (_, new) in zip(
        (t for t in rows if t["eligible"]), users, initial, best, strict=True
    ):
        record.update(
            {
                "wide_fine": loss(u, new.apply(r)) if old != new else record["constrained"],
                "new_winner": int(old != new),
            }
        )
    return rows


def run():
    by_id = defaultdict(list)
    for row in read_csv(OLD):
        by_id[row["reference_id"]].append(row)
    _, refs = load_reference_cache(INDEX)
    for i, ref in enumerate(refs):
        file = RAW / f"{i:03}.csv"
        if file.is_file():
            rows = read_csv(file)
            if len(rows) == 42 and all(row["ref"] == ref["reference_id"] for row in rows):
                continue
        save_csv(file, audit_reference(ref, by_id[ref["reference_id"]]))
        if i % 5 == 0:
            print("Nested grid", i + 1, flush=True)


def summarize(rows):
    data = {
        k: [float(r[k]) for r in rows]
        for k in ("none", "translation", "constrained", "wide_fine", "new_winner")
    }
    groups = [r["ref"] for r in rows]
    return {
        "n": len(rows),
        "references": len(set(groups)),
        "statistics": paired_means(
            data, groups, [("constrained", k) for k in ("none", "translation", "wide_fine")]
        ),
    }


def report():
    rows = [r for i in range(200) for r in read_csv(RAW / f"{i:03}.csv")]
    if len(rows) != 8400 or len({(r["ref"], r["edit"], r["level"]) for r in rows}) != 8400:
        raise ValueError("Expected complete audit")
    valid = [r for r in rows if int(r["eligible"])]
    out = {}
    for category in ("nuisance", "structural"):
        these = [r for r in valid if r["family"] == category]
        out[category] = summarize(these)
        if category == "nuisance":
            out["no_raster_loss"] = summarize([r for r in these if not int(r["raster_loss"])])
            all_valid = {r["ref"] for r in rows} - {
                r["ref"] for r in rows if not int(r["eligible"]) or int(r["raster_loss"])
            }
            out["complete_nuisance"] = summarize([r for r in these if r["ref"] in all_valid])
    for edit in sorted({r["edit"] for r in rows}):
        group = [r for r in rows if r["edit"] == edit]
        ok = [r for r in group if int(r["eligible"])]
        bad = {r["ref"] for r in group if not int(r["eligible"]) or int(r["raster_loss"])}
        complete = [r for r in ok if r["ref"] not in bad]
        out[edit] = {
            "valid": summarize(ok),
            "screened_out_n": len(group) - len(ok),
            "lost_in_retained": sum(int(r["raster_loss"]) for r in ok),
            "complete_references": 200 - len(bad),
            "complete_by_level": {
                str(level): float(
                    np.mean(
                        [float(r["constrained"]) for r in complete if float(r["level"]) == level]
                    )
                )
                for level in sorted({float(r["level"]) for r in complete})
            },
        }
    save_json(RESULTS / "registration.json", out)
    print(out["nuisance"], out["structural"])


if __name__ == "__main__":
    run()
    report()
