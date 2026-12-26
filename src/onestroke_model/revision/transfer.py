"""Unadapted B2 on CCSE test images and controlled raster-level stroke removals.

Only the COCO test members are read. All edits are defined without a model.
Cache the two independent forward passes locally, never in the paper release.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image

from onestroke_model.config import load_yaml
from onestroke_model.data.transforms import normalize_rgb
from onestroke_model.models import build_model
from onestroke_model.revision.common import CHANNELS, DATA, QC, glyph, labels
from onestroke_model.revision.protocol import CACHE, digest, read_csv, save_json

SHA_B2 = "64df27aafc0eeecc07c0ac52c6ff00eef6b290ae7baf964cd5cf786262f395ce"
SHA_MAP = "92803df7d98cffaf6d8551ac16dedc74a484efaa570d34fb6ed3d690ede8717b"
SOURCES = {
    "w": (
        "handwritten_chinese_stroke_2021.zip",
        729,
        5418,
        "943afaac6749b82db32df8082557edae3c93812a4f65955c31c2bb389166f3a8",
    ),
    "k": (
        "kaiti_chinese_stroke_2021.zip",
        937,
        10961,
        "c49f76249a463c840c3c28ed363e3cdcfa419c5d2a82dc6963f4c0295fdf6eaa",
    ),
}
# One-based ontology in DESIGN.md. No fit or adaptation on CCSE.
CCSE = {i: 5 for i in range(1, 26)}
CCSE.update({1: 1, 19: 1, 24: 1, 25: 1, 3: 2, 4: 2, 8: 3, 2: 4, 7: 4, 18: 4})
BASIC = {8, 19, 4, 2}
SIZE, CONTENT = 512, 448
THRESHOLD = 240
CONFIG = Path("configs/segformer_b2_v1_delivery.yaml")
WORK = CACHE / "transfer"
VERSION = "visible-removal-v1"


def hashed_order(*parts):
    return hashlib.sha256(":".join(map(str, (VERSION, *parts))).encode()).digest()


@dataclass
class Case:
    uid: str
    cluster: str
    gray: np.ndarray
    gt: np.ndarray
    strokes: list[
        tuple[int, int, int, np.ndarray]
    ]  # instance, family (1–5), original category, mask
    empty_records: int = 0


def stroke_mapping(path):
    if digest(path) != SHA_MAP:
        raise ValueError("Not the original assignment file")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    (node,) = [
        n
        for n in tree.body
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "STROKE_VECTOR_MAP"
    ]
    raw = ast.literal_eval(node.value)
    if len(raw) != 40 or any(len(row) != row[0] + 1 for row in raw):
        raise ValueError("Invalid stroke map")
    return [r[1:] for r in raw]


def stroke_file(sid, k):
    # The original archive has one time-suffixed tile. All 3,559 ink
    # pixels of that tile lie in its recorded family (vec2).
    name = "3 11.56.56.jpg" if (sid, k) == ("3/11", 3) else f"{k}.jpg"
    return DATA / sid / name


def legacy_cases(mapping, split="test"):
    families = stroke_mapping(mapping)
    ids = [
        r["sample_id"] for r in read_csv(QC / "standard_splits_qc_v1.csv") if r["split"] == split
    ]
    old = {r["sample_id"]: r["split"] for r in read_csv(Path("artifacts/data_audit/splits.csv"))}
    if any(old[sid] != split for sid in ids):
        raise ValueError("Unexpected B2 exposure")
    for sid in ids:
        char = sid.split("/")[0]
        strokes = []
        for k, c in enumerate(families[int(char)], 1):
            with Image.open(stroke_file(sid, k)) as f:
                mask = np.any(np.asarray(f.convert("RGB")) < 240, axis=2)
            strokes.append((k, c, 0, mask))
        yield Case(
            "project-" + sid.replace("/", "-"), char, glyph(sid), labels(sid)[..., :5], strokes
        )


def coco_mask(segmentation, h, w):
    """COCO accepts polygon lists, uncompressed RLEs and encoded RLEs."""
    from pycocotools import mask as coco

    if isinstance(segmentation, list):
        encoded = coco.merge(coco.frPyObjects(segmentation, h, w))
    elif isinstance(segmentation["counts"], list):
        encoded = coco.frPyObjects(segmentation, h, w)
    else:
        encoded = segmentation
    actual = coco.decode(encoded).astype(bool)
    if actual.shape != (h, w):
        raise ValueError("Annotation dimensions disagree with image")
    return actual


def ccse_cases(root, domain):

    filename, n, n_ann, sha = SOURCES[domain]
    if digest(root / filename) != sha:
        raise ValueError(f"Unexpected CCSE archive for {domain}")
    with ZipFile(root / filename) as z:
        data = json.loads(z.read("annotations/instances_test2021.json"))
        by_image = defaultdict(list)
        for ann in data["annotations"]:
            by_image[ann["image_id"]].append(ann)
        if (len(data["images"]), len(data["annotations"]), len(by_image)) != (n, n_ann, n):
            raise ValueError("Incomplete COCO test split")
        for info in sorted(data["images"], key=lambda entry: entry["id"]):
            uid = domain + "-" + str(info["id"])
            h, w = info["height"], info["width"]
            with Image.open(io.BytesIO(z.read("test2021/" + info["file_name"]))) as f:
                gray = np.asarray(f.convert("L"))
            if gray.shape != (h, w):
                raise ValueError(f"Image dimensions disagree for {uid}")
            strokes = []
            gt = np.zeros((h, w, 5), bool)
            empty = 0
            for ann in by_image[info["id"]]:
                m = coco_mask(ann["segmentation"], h, w)
                if not m.any():
                    empty += 1
                    continue
                cat = ann["category_id"]
                c = CCSE[cat]
                strokes.append((ann["id"], c, cat, m))
                gt[..., c - 1] |= m
            if not strokes:
                raise ValueError("Missing annotation")
            yield Case(uid, uid, gray, gt, strokes, empty)


def visible_strokes(case):
    """Only remove ink belonging exclusively to a single annotated stroke.

    On project data also require agreement with the *stored* family mask:
    independently decoded JPEG tiles can disagree near antialiased edges.
    """
    ink = case.gray < THRESHOLD
    single = (np.sum([t[3] for t in case.strokes], axis=0) == 1) & (case.gt.sum(2) == 1) & ink
    for k, c, cat, s in case.strokes:
        support = single & s & case.gt[..., c - 1]
        if support.any() and int(support.sum()) < int(ink.sum()):
            yield k, c, cat, support


def square(arr, size=SIZE, content=CONTENT, *, mask=False):
    """White (zero for labels) padding, including a known translation margin."""
    h, w = arr.shape
    factor = content / max(h, w)
    shape = max(1, round(w * factor)), max(1, round(h * factor))
    im = Image.fromarray(arr).resize(
        shape, Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR
    )
    bg = Image.new(im.mode, (size, size), color=0 if mask else 255)
    bg.paste(im, ((size - shape[0]) // 2, (size - shape[1]) // 2))
    return np.asarray(bg)


def removal(case):
    """Pick once by hash, whiten exclusive pixels, then apply a known placement shift."""
    selected = min(visible_strokes(case), key=lambda t: hashed_order(case.uid, t[0]), default=None)
    if selected is None:
        return None
    k, c, cat, support = selected
    altered = case.gray.copy()
    altered[support] = 255
    original = square(case.gray)
    edited = square(altered)
    changed = (original < THRESHOLD) & (edited >= THRESHOLD)
    if not changed.any() or not (edited < THRESHOLD).any():
        return None
    dx, dy = [(12, 0), (0, 12), (-12, 0), (0, -12)][hashed_order(case.uid, "shift")[0] % 4]
    # The 32px margin guarantees white wrap on both axes.
    return (
        np.roll(edited, (dy, dx), (0, 1)),
        np.roll(changed, (dy, dx), (0, 1)),
        {"stroke": int(k), "family": int(c), "category": int(cat), "dx": dx, "dy": dy},
    )


def load_b2(checkpoint):
    if digest(checkpoint) != SHA_B2:
        raise ValueError("Use the full frozen SegFormer-B2 v1 checkpoint, not the LFS pointer")
    config = load_yaml(CONFIG)
    cfg = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = build_model(cfg["config"]["model"], load_pretrained=False)
    model.load_state_dict(cfg["model_state"], strict=True)
    model.eval().to(memory_format=torch.channels_last)
    thresholds = np.asarray([config["thresholds"][c] for c in CHANNELS], np.float32)
    return model, thresholds


@torch.inference_mode()
def predict(model, thresholds, grayscale, *, with_winner=False):
    x = normalize_rgb(Image.fromarray(grayscale).convert("RGB"), "imagenet")
    logits = model(
        torch.from_numpy(x[None]).to(
            device=next(model.parameters()).device, memory_format=torch.channels_last
        )
    )
    prob = logits[0].sigmoid().permute(1, 2, 0).cpu().numpy()
    binary = prob >= thresholds
    if with_winner:
        # A threshold-free choice is used only in the separate ink-support check.
        return binary, prob[..., :5].argmax(-1).astype(np.uint8)
    return binary


def source_cases(root, mapping, domain):
    if domain == "project":
        return legacy_cases(mapping)
    return ccse_cases(root, domain)


def signature(case, images):
    stamp = hashlib.sha256((VERSION + SHA_B2 + digest(CONFIG) + case.uid).encode())
    for x in images:
        stamp.update(x.tobytes())
    return stamp.hexdigest()


def read_predictions(case, images):
    with np.load(WORK / (case.uid + ".npz"), allow_pickle=False) as data:
        if data["signature"].item() != signature(case, images):
            raise ValueError(f"Stale prediction cache for {case.uid}")
        masks = np.unpackbits(data["masks"], axis=-1, count=6).astype(bool)
        if masks.shape != (len(images), SIZE, SIZE, 6):
            raise ValueError("Invalid cached shape")
        return masks


def canvases(case, edited):
    originals = [square(case.gray)]
    if edited is not None:
        originals.append(edited[0])
    return originals


def cache_predictions(root, mapping, checkpoint, domains, device="cpu", *, with_winner=False):
    from onestroke_model.revision.crossfit import resolve_device

    device = resolve_device(device)
    torch.set_num_threads(1)
    model, thresholds = load_b2(checkpoint)
    model.to(device)
    WORK.mkdir(exist_ok=True, parents=True)
    for domain in domains:
        audited = []
        for j, case in enumerate(source_cases(root, mapping, domain), 1):
            edited = removal(case)
            images = canvases(case, edited)
            file = WORK / (case.uid + ".npz")
            ready = file.exists()
            if ready and with_winner:
                with np.load(file, allow_pickle=False) as data:
                    ready = "winner" in data
            if not ready:
                # Each forward pass sees one raster only, with no mask or edit metadata.
                y = [predict(model, thresholds, x, with_winner=with_winner) for x in images]
                extra = {}
                if with_winner:
                    y, top = zip(*y, strict=True)
                    extra["winner"] = np.stack(top)
                tmp = file.with_suffix(".part.npz")
                np.savez_compressed(
                    tmp,
                    signature=signature(case, images),
                    masks=np.packbits(np.stack(y), axis=-1),
                    **extra,
                )
                tmp.replace(file)
            read_predictions(case, images)
            audited.append({"uid": case.uid, "sha256": digest(file), "edit": edited is not None})
            if j % 20 == 0 or j == 1:
                print(domain, j, case.uid, flush=True)
        if len(audited) != (120 if domain == "project" else SOURCES[domain][1]):
            raise ValueError("Missing images")
        save_json(
            WORK / (domain + ".json"),
            {
                "checkpoint_sha256": SHA_B2,
                "torch": str(torch.__version__),
                "config_sha256": digest(CONFIG),
                "entries": audited,
            },
        )
        print(
            domain, len(audited), "complete", sum(r["edit"] for r in audited), "edits", flush=True
        )


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives", type=Path, required=True)
    p.add_argument("--mapping", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/segformer_b2_v1/best.pt"))
    p.add_argument(
        "--domains", nargs="+", choices=("project", "w", "k"), default=["project", "w", "k"]
    )
    return p


if __name__ == "__main__":
    parser = cli()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--with-winner", action="store_true")
    args = parser.parse_args()
    cache_predictions(
        args.archives,
        args.mapping,
        args.checkpoint,
        args.domains,
        args.device,
        with_winner=args.with_winner,
    )
