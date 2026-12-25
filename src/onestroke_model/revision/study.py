"""Generate offline independent-rating packs from the frozen QC corpus.

Only blinded, self-contained HTML travels to an evaluator. Project personnel
keep the manifest, review sheets, responses and any identity key off Git.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from onestroke_model.expert_candidate_pairs import LEGACY_CHARACTER_NAMES
from onestroke_model.revision.common import (
    CACHE,
    DATA,
    DEV,
    PAPER,
    digest,
    glyph,
    labels,
    read_csv,
    samples,
    save_csv,
    save_json,
)

VERSION = "independent-v2-20261225"
RATERS = ("R04", "R05", "R06")
BLOCKS = ("A", "B", "C")
WORK = CACHE / "independent"
SPEC = PAPER / "spatial_score_development/frozen_spatial_score_v1.json"
ROLES = ("candidate_instance_id", "reference_instance_id")


def token(*values):
    return hashlib.sha256("|".join(map(str, (VERSION, *values))).encode()).hexdigest()[:20]


def make_pairs():
    """Draw without replacement. The only development fields read are IDs."""
    pool = samples()
    qc = {r["sample_id"]: r for r in pool}
    development = [
        dict(pair_id=r["source_pair_id"], char_id=r["char_id"], **{k: r[k] for k in ROLES})
        for r in read_csv(DEV)
    ]
    excluded = {r[k] for r in development for k in ROLES}
    if len(development) != 150 or len(excluded) != 280 or not excluded <= set(qc):
        raise ValueError("Development identities do not match the audited cohort")
    # Reject a duplicate even if it has a different ID.
    forbidden = {
        k: {qc[sid][k] for sid in excluded} for k in ("image_pixel_sha256", "mask_content_sha256")
    }
    chars = [str(i) for i in range(40)]
    extra = sorted(chars, key=lambda c: token("extra", c))[:20]
    fresh = []
    locations = []
    for c in chars:
        ids = sorted(
            (
                sid
                for sid, r in qc.items()
                if r["char_id"] == c
                and sid not in excluded
                and all(r[k] not in values for k, values in forbidden.items())
            ),
            key=lambda sid: token("glyph", sid),
        )
        need = 2 + int(c in extra)
        if len(ids) < 2 * need:
            raise ValueError(f"Insufficient unexposed glyphs for {c}")
        pairs = [
            {
                "pair_id": "NEW-" + token("pair", *ids[i : i + 2]),
                "char_id": c,
                "candidate_instance_id": ids[i],
                "reference_instance_id": ids[i + 1],
            }
            for i in range(0, 2 * need, 2)
        ]
        fresh.extend(pairs)
        locations.append(min(pairs, key=lambda row: token("cell", row["pair_id"])))
    fresh_ids = [r[k] for r in fresh for k in ROLES]
    if len(fresh_ids) != 200 or len(set(fresh_ids)) != 200 or set(fresh_ids) & excluded:
        raise ValueError("Fresh glyphs must be disjoint from both cohorts")
    for key in forbidden:
        if len({qc[sid][key] for sid in fresh_ids}) != 200:
            raise ValueError(f"Duplicate {key} in fresh cohort")
    if len({p["pair_id"] for p in fresh + development}) != 250:
        raise ValueError("Unexpected pair count")
    for p in fresh + development:
        if p[ROLES[0]] == p[ROLES[1]] or any(qc[p[k]]["char_id"] != p["char_id"] for k in ROLES):
            raise ValueError("Invalid same-character pair")
    return {"A": fresh, "B": development, "C": locations}


def check_assets(pairs):
    """Apply the pre-existing near-duplicate rule without system scores."""
    for r in pairs:
        a, b = [glyph(r[k]) < 240 for k in ROLES]
        if not a.any() or not b.any():
            raise ValueError(f"Blank image in {r['pair_id']}")
        if 2 * (a & b).sum() / (a.sum() + b.sum()) < 0.995:
            continue
        y, z = [labels(r[k]) for k in ROLES]
        den = y.sum((0, 1)) + z.sum((0, 1))
        d = np.divide(2 * (y & z).sum((0, 1)), den, out=np.ones(6), where=den > 0)
        if d.mean() >= 0.995:
            raise ValueError(f"Review near duplicate {r['pair_id']}")


def schedule(pairs, rater, block):
    """Repeat 10% of canonical trials at least 20 presentations later."""
    canonical = sorted(pairs, key=lambda r: token(rater, block, "order", r["pair_id"]))
    n = len(canonical)
    repeats = 0 if block == "C" else n // 10
    chosen = {
        r["pair_id"] for r in sorted(pairs, key=lambda r: token("repeat", r["pair_id"]))[:repeats]
    }
    order = [(r, False) for r in canonical] + [
        (r, True) for r in canonical if r["pair_id"] in chosen
    ]
    # Shuffle the entire deck, marking the first encounter as canonical.
    # No repeats-only tail and no evaluator sees repeat flags or source IDs.
    if repeats:
        for trial in range(50000):
            shuffled = sorted(
                order,
                key=lambda x: token(rater, block, "shuffle", trial, x[0]["pair_id"], int(x[1])),
            )
            last = {}
            for index, (row, _) in enumerate(shuffled):
                pid = row["pair_id"]
                if pid in last and index - last[pid] < 20:
                    break
                last[pid] = index
            else:
                order = shuffled
                break
        else:
            raise RuntimeError("Could not space repeats")
    seen = set()
    rows = []
    for i, (r, _) in enumerate(order, 1):
        pid = r["pair_id"]
        rows.append(
            dict(
                evaluator_id=rater,
                block=block,
                position=i,
                blind_id=token("blind", rater, block, pid, i),
                is_repeat=int(pid in seen),
                **r,
            )
        )
        seen.add(pid)
    return rows


def design():
    pairs = make_pairs()
    key = [r for rater in RATERS for b in BLOCKS for r in schedule(pairs[b], rater, b)]
    hashes = {
        sid: digest(DATA / sid / "0.jpg") for sid in sorted({r[k] for r in key for k in ROLES})
    }
    contract = {
        "version": VERSION,
        "order": key,
        "assets": hashes,
        "specification": json.loads(SPEC.read_text(encoding="utf-8")),
    }
    fingerprint = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    return pairs, key, fingerprint


def review(pairs, path):
    path.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 21, index=2)
    for start in range(0, len(pairs), 20):
        page = Image.new("RGB", (1680, 1200), "#e6e9eb")
        draw = ImageDraw.Draw(page)
        for i, row in enumerate(pairs[start : start + 20]):
            x, y = (i % 4) * 420, (i // 4) * 240
            title = f"{start + i + 1:03}  {LEGACY_CHARACTER_NAMES[row['char_id']]}"
            draw.rectangle((x + 2, y + 2, x + 417, y + 237), fill="white")
            draw.text((x + 14, y + 2), title, font=font, fill="#244052")
            for j, k in enumerate(ROLES):
                with Image.open(DATA / row[k] / "0.jpg") as im:
                    page.paste(
                        im.resize((196, 196), Image.Resampling.LANCZOS), (x + 10 + j * 203, y + 36)
                    )
        page.save(path / f"review-{start // 20 + 1:02}.png")


def html(key, fingerprint, rater):
    deck = []
    assets = {}
    for r in key:
        if r["evaluator_id"] != rater:
            continue
        item = {
            "id": r["blind_id"],
            "block": r["block"],
            "char": LEGACY_CHARACTER_NAMES[r["char_id"]],
        }
        for k, side in zip(ROLES, ("left", "right"), strict=True):
            sid = r[k]
            aid = token("asset", rater, sid)
            if aid not in assets:
                assets[aid] = base64.b64encode((DATA / sid / "0.jpg").read_bytes()).decode("ascii")
            item[side] = aid
        deck.append(item)
    assert Counter(r["block"] for r in deck) == {"A": 110, "B": 165, "C": 40}
    payload = {
        "version": VERSION,
        "rater": rater,
        "fingerprint": fingerprint,
        "items": deck,
        "assets": assets,
    }
    template = Path(__file__).with_name("study.html").read_text(encoding="utf-8")
    return template.replace(
        "/*STUDY_DATA*/", json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=WORK)
    p.add_argument(
        "--review",
        action="store_true",
        help="Render the new pair contact sheets (requires a CJK font)",
    )
    p.add_argument(
        "--package",
        action="store_true",
        help="Prepare blinded HTML for local release by the study lead",
    )
    a = p.parse_args()
    pairs, key, fingerprint = design()
    check_assets(pairs["A"])
    a.out.mkdir(parents=True, exist_ok=True)
    save_csv(a.out / "coordinator_key.csv", key)
    save_csv(a.out / "new_pairs.csv", pairs["A"])
    if a.review:
        review(pairs["A"], a.out / "check")
    if a.package:
        for rater in RATERS:
            file = a.out / f"{rater}.html"
            file.write_text(html(key, fingerprint, rater), encoding="utf-8")
    info = {
        "version": VERSION,
        "design_sha256": fingerprint,
        "block_counts": {b: len(rows) for b, rows in pairs.items()},
        "files": {f.name: digest(f) for f in sorted(a.out.glob("R*.html"))} if a.package else {},
        "new_pair_sha256": digest(a.out / "new_pairs.csv"),
        "development_overlap": 0,
        "distinct_new_glyphs": 200,
        "labels_collected_by_generator": 0,
    }
    save_json(a.out / "manifest.json", info)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
