"""Build a compact, image-free public ledger for the 8,400 mask interventions."""

from __future__ import annotations

import csv
import gzip
import io

from onestroke_model.revision import diagnostic, extent, registration
from onestroke_model.revision.common import RESULTS
from onestroke_model.revision.protocol import PAPER, read_csv

PATH = RESULTS / "mask_observations.csv.gz"


def unit_key(row):
    return row["ref"], row["edit"], float(row["level"])


def rows():
    ext = {unit_key(r): r for r in read_csv(extent.RAW)}
    base = {
        extent.key(r): diagnostic.diagnostic_row(r)
        for r in read_csv(PAPER / "feedback_diagnostic/after/feedback_diagnostic_results.csv")
    }
    legacy = {
        (extent.key(r), r["alignment_variant"]): r
        for r in read_csv(PAPER / "alignment_ablation/alignment_ablation_results.csv")
        if r["valid"] == "True"
    }
    audit = {
        extent.key(r): r
        for r in read_csv(PAPER / "structure_score_audit/score_audit_results.csv")
        if r["status"] == "valid" and r["perturbation"] != "identity"
    }
    if not (len(ext) == len(base) == len(audit) == 7604 and len(legacy) == 22812):
        raise ValueError("Incomplete observation sources")
    combined = []
    for i in range(200):
        for row in read_csv(registration.RAW / f"{i:03}.csv"):
            k = unit_key(row)
            if int(row["eligible"]):
                for name, field in [
                    ("no_alignment", "none"),
                    ("current_constrained", "constrained"),
                ]:
                    if abs(float(row[field]) - float(legacy[k, name]["score_drop"])) > 1e-9:
                        raise ValueError(f"Registration did not reproduce for {k}")
                row["wide_coarse"] = legacy[k, "wide_similarity"]["score_drop"]
                row["coverage"] = audit[k]["v1_coverage_corrected_drop"]
                row["extra"] = ext[k]["new_drop"]
                row["refined_warp_changed"] = ext[k]["change_warp"]
                if abs(float(row["constrained"]) - float(ext[k]["old_drop"])) > 1e-9:
                    raise ValueError("Inconsistent historical score")
                for key, v in base[k].items():
                    if key in {"id", "style", "edit"}:
                        continue
                    row["diagnostic_" + key] = int(v) if isinstance(v, bool) else v
                if base[k]["has_cells"]:
                    for f, v in ext[k].items():
                        if f.startswith(("extra_", "frozen_")) or f == "hidden_share":
                            row[f] = v
            combined.append(row)
    if len(combined) != 8400 or len(set(map(unit_key, combined))) != 8400:
        raise ValueError("Unexpected number of rows")
    return combined


def write_units(path=PATH):
    from onestroke_model.revision.postfit import augment

    data = rows()
    augment(data)
    keys = list(dict.fromkeys(k for r in data for k in r))
    stream = io.StringIO()
    w = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
    w.writeheader()
    w.writerows(sorted(data, key=unit_key))
    path.write_bytes(gzip.compress(stream.getvalue().encode(), compresslevel=9, mtime=0))
    print(path, len(data), len(keys), path.stat().st_size)


def read_units(path=PATH):
    with gzip.open(path, "rt", encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    write_units()
