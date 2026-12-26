"""Audit stroke-to-family assignments and the marker recipe against saved masks.

The 840 historical stacks stay untouched. Decode each acquired stroke in
memory following the original PIL RGB and OpenCV HSV rules, and report
differences rather than overwriting a single annotation.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from onestroke_model.revision.common import QC, RESULTS, labels
from onestroke_model.revision.protocol import CACHE, read_csv, save_csv, save_json

WORK = CACHE / "tile_replay"


def filename(sid):
    return WORK / (sid.replace("/", "-") + ".npz")


def replayed(sid):
    with np.load(filename(sid), allow_pickle=False) as data:
        return np.unpackbits(data["y"], axis=-1, count=6).astype(bool)


def scan(sid, families):
    import cv2

    from onestroke_model.revision.transfer import stroke_file

    recorded = labels(sid)
    recipe = np.zeros_like(recorded)
    cc = Counter()
    for k, f in enumerate(families, 1):
        path = stroke_file(sid, k)
        with Image.open(path) as im:
            rgb = np.asarray(im.convert("RGB"))
        if rgb.shape != (500, 500, 3):
            raise ValueError("Unexpected stroke size")
        ink = rgb.min(2) < 240
        recipe[..., f - 1] |= ink
        if sid == "3/11" and k == 3 and (ink.sum() != 3559 or np.any(ink & ~recorded[..., f - 1])):
            raise ValueError("Check exceptional stroke filename")
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        hsv = cv2.cvtColor(cv2.resize(bgr, (500, 500)), cv2.COLOR_BGR2HSV)
        marker = cv2.inRange(hsv, (40, 40, 40), (80, 255, 255))
        cc[cv2.connectedComponents(marker, connectivity=8)[0] - 1] += 1
        recipe[..., 5] |= marker > 0
    result = {
        "sample_id": sid,
        "strokes": len(families),
        "zero": cc[0],
        "one": cc[1],
        "two": cc[2],
        "more": sum(v for k, v in cc.items() if k > 2),
    }
    for name, index in [("families", slice(0, 5)), ("marker", 5)]:
        original = recorded[..., index]
        observed = recipe[..., index]
        result[name + "_recorded"] = int(original.sum())
        result[name + "_missing"] = int((original & ~observed).sum())
        result[name + "_excess"] = int((~original & observed).sum())
    # Count a disagreement beyond radius one only where the other mask
    # of the SAME family has no pixel in the 3 x 3 neighbourhood.
    kernel = np.ones((3, 3), np.uint8)
    a, b = [z[..., :5].astype(np.uint8) for z in (recorded, recipe)]
    result["unmatched_at_one"] = int(
        (a & ~cv2.dilate(b, kernel)).sum() + (b & ~cv2.dilate(a, kernel)).sum()
    )
    WORK.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(filename(sid), y=np.packbits(recipe, axis=-1))
    return result


def summarize(rows):
    totals = {k: sum(int(r[k]) for r in rows) for k in rows[0] if k not in {"sample_id", "kept"}}
    totals["glyphs"] = len(rows)
    for name in ("families", "marker"):
        missed = totals[name + "_missing"]
        original = totals[name + "_recorded"]
        extra = totals[name + "_excess"]
        totals[name + "_exact_glyphs"] = sum(
            1 for r in rows if not int(r[name + "_missing"]) and not int(r[name + "_excess"])
        )
        totals[name + "_micro_iou"] = (original - missed) / (original + extra)
    if sum(totals[k] for k in ("zero", "one", "two", "more")) != totals["strokes"]:
        raise ValueError("Disconnected counts")
    return totals


def main():
    import cv2

    from onestroke_model.revision.transfer import stroke_mapping

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mapping", required=True, type=Path)
    mapping = stroke_mapping(p.parse_args().mapping)
    cv2.setNumThreads(1)
    rows = []
    for row in read_csv(QC / "dataset_qc_audit_v1.csv"):
        sid = row["sample_id"]
        rows.append(
            {"kept": int(row["decision"] == "KEEP"), **scan(sid, mapping[int(row["char_id"])])}
        )
        if len(rows) % 100 == 0:
            print("Acquisition replay", len(rows), flush=True)
    if len(rows) != 840 or sum(r["kept"] for r in rows) != 769:
        raise ValueError("Incomplete collection")
    report = {
        "opencv": cv2.__version__,
        "complete": summarize(rows),
        "qc": summarize([r for r in rows if r["kept"]]),
    }
    save_csv(RESULTS / "source_tiles.csv", rows)
    save_json(RESULTS / "source_tiles.json", report)
    print(report)


if __name__ == "__main__":
    main()
