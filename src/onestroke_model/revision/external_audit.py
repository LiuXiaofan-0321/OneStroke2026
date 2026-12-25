"""Check CCSE COCO integrity and exposure before interpreting the transfer tests."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from onestroke_model.expert_candidate_pairs import LEGACY_CHARACTER_NAMES
from onestroke_model.revision import transfer
from onestroke_model.revision.common import RESULTS, glyph, samples
from onestroke_model.revision.protocol import save_json


def image_id(gray):
    return hashlib.sha256(transfer.square(gray).tobytes()).hexdigest()


def audit(root):
    fingerprints = {image_id(glyph(r["sample_id"])) for r in samples()}
    results = {}
    for domain, (path, n, n_ann, sha) in transfer.SOURCES.items():
        with ZipFile(root / path) as z:
            raw = json.loads(z.read("annotations/instances_test2021.json"))
        annotated = [a for a in raw["annotations"]]
        if len({a["id"] for a in annotated}) != n_ann or {a["image_id"] for a in annotated} != {
            r["id"] for r in raw["images"]
        }:
            raise ValueError("Unexpected COCO identifiers")
        classes = {c["id"]: c["name"] for c in raw["categories"]}
        if set(classes) != set(transfer.CCSE):
            raise ValueError("Unexpected category set")
        images = list(raw["images"])
        available = [r["font"] for r in images if r.get("font")]
        raw_ids = []
        empty = []
        complete_eligible = 0
        choices = []
        zero = 0
        for case in transfer.ccse_cases(root, domain):
            raw_ids.append(image_id(case.gray))
            empty.append(case.empty_records)
            zero += int(not case.gt.any())
            edited = transfer.removal(case)
            if edited is not None:
                choices.append(edited[2]["category"])
                complete_eligible += int(case.empty_records == 0)
        if len(raw_ids) != n or zero:
            raise ValueError(f"Expected {n} nonempty targets, got {len(raw_ids) - zero}")
        record = {
            "n": n,
            "n_annotations": n_ann,
            "crowd_records": sum(int(a["iscrowd"]) for a in annotated),
            "empty_masks": sum(empty),
            "images_with_empty": sum(int(n > 0) for n in empty),
            "images_without_empty": empty.count(0),
            "eligible_without_empty": complete_eligible,
            "archive_sha256": sha,
            "categories": classes,
            "test_category_counts": dict(
                sorted(Counter(a["category_id"] for a in annotated).items())
            ),
            "images_with_font_field": len(available),
            "unique_names": len(set(available)) if available else None,
            "unique_names_shared_with_project": len(
                set(available) & set(LEGACY_CHARACTER_NAMES.values())
            )
            if available
            else None,
            "unique_rasters": len(set(raw_ids)),
            "rasters_duplicating_qc": len(set(raw_ids) & fingerprints),
            "eligible_deletions": len(choices),
            "selected_categories": dict(sorted(Counter(choices).items())),
        }
        results[domain] = record
        print(domain, {k: v for k, v in record.items() if not isinstance(v, dict)}, flush=True)
    save_json(RESULTS / "external_audit.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    audit(parser.parse_args().archives)
