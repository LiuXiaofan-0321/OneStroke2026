"""Cross-medium identification on HCSU Tie and Bei, with named authors disjoint.

Use the public README and corresponding CC BY-NC metadata and archives.
Only author/character/script labels are used. No Wild archive is required.
Cite Yao, Liu and Ye (ECCV 2026). Images and masks remain local.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyzipper
import torch
from PIL import Image

from onestroke_model.controlled_perturbations import PreparedReferenceScorer
from onestroke_model.direct_ink_asds import _ink_stack
from onestroke_model.expert_candidate_pairs import LEGACY_CHARACTER_NAMES
from onestroke_model.revision import identity, transfer
from onestroke_model.revision.common import RESULTS
from onestroke_model.revision.protocol import CACHE, digest, read_csv, save_csv, save_json
from onestroke_model.revision.scalar import asds
from onestroke_model.structure_score_audit import (
    compute_score_components,
    score_v1_coverage_corrected,
)
from onestroke_model.style_scoring import _ink

REVISION = "77b5185a2b1405beea27ba1bc424b06787241bd8"
HASHES = {
    "README.md": "40c6a55e5aa498f38007fcad9daf2f13774156ea2dd0acca25afabe1391f17ee",
    "DATA_LICENSE": "f4517978030b40ab9838bb4c78a0309e949f3a807b79c07b5c7010e78a7e1b7d",
    "bei.zip": "f4d1136b8887020eae170c0afc1c704fd7198a7b53de889fd8a37b9ac22d79dd",
    "tie.zip": "be81c6883e38bb81e24da59c830f37b75915d6c7925144ab7e7026ed6af6acf5",
    "tie_annotations.json": "81baaff20541c5655cf3d5bf3fa9f4d657ed79e8e1bafed19e8f88fa53a34625",
    "bei_annotations.json": "b6d27d2eeb7084ddd46cf9afcd6f32545914992ca9f8eb5e1b9fe4d8556d76fd",
}
WORK = CACHE / "hcsu"


def selection(root):
    for name, h in HASHES.items():
        if digest(root / name) != h:
            raise ValueError(f"Use the pinned snapshot of {name}")
    excluded = set(LEGACY_CHARACTER_NAMES.values())
    excluded.update(r["target_char"] for r in read_csv("references/calli_tongji_beta_manifest.csv"))
    catalog = {}
    for domain, n in (("tie", 3780), ("bei", 3240)):
        meta = json.loads((root / f"{domain}_annotations.json").read_text(encoding="utf-8"))
        if len(meta) != n:
            raise ValueError("Missing annotation")
        groups = defaultdict(set)
        for f in meta:
            author = f["calligrapher"]
            style = author + "-" + f["script_type"]
            key = f["char"], Path(f["filename"]).stem
            if author in ("王羲之", "欧阳询") or excluded.intersection(key):
                continue
            groups[style].add(key)
        catalog[domain] = groups
    candidates = []
    for tie, x in catalog["tie"].items():
        for bei, y in catalog["bei"].items():
            if tie.split("-")[0] != bei.split("-")[0] and len(x & y) >= 2:
                candidates.append((tie, bei, x & y))
    authors = set()
    chars = set()
    groups = []
    for t, b, common in sorted(candidates, key=lambda r: (-len(r[2]), r[0], r[1])):
        pair = {s.split("-")[0] for s in (t, b)}
        if pair & authors:
            continue
        unused = sorted(k for k in common if not chars.intersection(k))
        if len(unused) < 2:
            continue
        if any(len({k[j] for k in unused}) != len(unused) for j in (0, 1)):
            raise ValueError("Ambiguous within-gallery identity")
        authors.update(pair)
        chars.update(c for k in unused for c in k)
        groups.append((t, b, unused))
    if (
        len(authors),
        len(groups),
        sum(len(g) for _, _, g in groups),
        sum(len(g) ** 2 for _, _, g in groups),
    ) != (44, 22, 139, 979):
        raise ValueError("Historical gallery contract changed")
    return groups


def read_images(root, groups):
    images = {}
    tokens = set()
    readme = (root / "README.md").read_text(encoding="utf-8")
    for i, domain in enumerate(("tie", "bei")):
        with pyzipper.AESZipFile(root / (domain + ".zip")) as z:
            # The provider publishes the two opening passwords in the README.
            # Legacy non-UTF-8 member names were written as GBK.
            token = re.search(domain + r"[.]zip.: .(\w+)", readme)
            if not token:
                raise ValueError("Require the original provider README")
            z.setpassword(token[1].encode())
            paths = {
                (r.filename if r.flag_bits & 0x800 else r.filename.encode("cp437").decode("gbk")): r
                for r in z.infolist()
            }
            for idx, g in enumerate(groups):
                author, script = g[i].split("-")
                for k, (_, name) in enumerate(g[2]):
                    filename = f"{author}-{script[0]}/{name}.png"
                    with Image.open(io.BytesIO(z.read(paths[filename]))) as im:
                        x = transfer.square(np.asarray(im.convert("L")))
                    fingerprint = hashlib.sha256(x.tobytes()).hexdigest()
                    if fingerprint in tokens or not (x < transfer.THRESHOLD).any():
                        raise ValueError("Duplicate or empty historical raster")
                    images[idx, domain, k] = x, fingerprint
                    tokens.add(fingerprint)
    if len(tokens) != 278:
        raise ValueError("Image count mismatch")
    return images


def infer(images, checkpoint):
    model, thresholds = transfer.load_b2(checkpoint)
    WORK.mkdir(parents=True, exist_ok=True)
    stamp = digest(transfer.CONFIG)
    for i, (x, fingerprint) in enumerate(images.values(), 1):
        path = WORK / f"{stamp}-{fingerprint}.npy"
        if not path.exists():
            packed = np.packbits(transfer.predict(model, thresholds, x), axis=-1)
            tmp = path.with_suffix(".part.npy")
            np.save(tmp, packed, allow_pickle=False)
            tmp.replace(path)
        if i % 10 == 0 or i == 1:
            print("HCSU inference", i, flush=True)


def get_masks(item):
    x, fingerprint = item
    p = WORK / f"{digest(transfer.CONFIG)}-{fingerprint}.npy"
    packed = np.load(p, allow_pickle=False)
    y = np.unpackbits(packed, axis=-1, count=6).astype(bool)
    if y.shape != (512, 512, 6):
        raise ValueError("Bad cache")
    return _ink_stack(x < transfer.THRESHOLD), y


def evaluate(groups, images):
    rows = []
    for idx, (_, _, characters) in enumerate(groups):
        n = len(characters)
        queries = [get_masks(images[idx, "tie", a]) for a in range(n)]
        for b in range(n):
            r, pr = get_masks(images[idx, "bei", b])
            direct = PreparedReferenceScorer(r)
            predicted = PreparedReferenceScorer(pr) if _ink(pr).any() else None
            for a, (u, pu) in enumerate(queries):
                aligned, fit = direct.align(u)
                d = {
                    "dyad": idx,
                    "query": a,
                    "reference": b,
                    "query_blank": int(not _ink(pu).any()),
                    "reference_blank": int(predicted is None),
                    "iou": fit["alignment_ink_iou"],
                    "direct": asds(u, aligned),
                    "unaligned": asds(u, r),
                }
                if d["query_blank"] or d["reference_blank"]:
                    d.update(predicted=0.0, production=0.0, coverage=0.0)
                else:
                    evidence, pred = predicted.score(pu)
                    c = compute_score_components(pu, pred, source_reference_masks=pr)
                    d.update(
                        predicted=asds(pu, pred),
                        production=evidence["prototype_structure_score"],
                        coverage=score_v1_coverage_corrected(c),
                    )
                rows.append(d)
        print("HCSU gallery", idx + 1, flush=True)
    save_csv(RESULTS / "historical_galleries.csv", rows)
    summary = identity.summarize(rows)
    save_json(RESULTS / "historical_galleries.json", summary)
    print(
        summary["dyads"],
        summary["queries"],
        summary["comparisons"],
        summary["blank_parses"],
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hcsu", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/segformer_b2_v1/best.pt"))
    p.add_argument("--prepare", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    groups = selection(args.hcsu)
    images = read_images(args.hcsu, groups)
    save_json(WORK / "groups.json", groups)
    print("HCSU dyads, images", len(groups), len(images), flush=True)
    if args.prepare:
        return
    infer(images, args.checkpoint)
    evaluate(groups, images)


if __name__ == "__main__":
    main()
