"""Exploratory ink-supported B2 decoding on the identical rasters and warps.

See paper/revision/INK_SUPPORT.md. No model or decision threshold is fitted.
The original decoder remains the reference for the reported transfer tests.
"""

from __future__ import annotations

import numpy as np

from onestroke_model.revision.common import RESULTS
from onestroke_model.revision.pixels import ablation, counts
from onestroke_model.revision.protocol import digest, save_csv, save_json
from onestroke_model.revision.statistics import REPS, paired_means
from onestroke_model.visible_residual import attributed_mass, dominant_family

DECODERS = ("frozen", "restricted", "completed")


def decode(ink, binary, winner):
    """Restrict to visible ink, then label unassigned ink with one family."""
    ink, binary = np.asarray(ink, bool), np.asarray(binary, bool)
    winner = np.asarray(winner)
    if ink.ndim != 2 or binary.shape != (*ink.shape, 5) or winner.shape != ink.shape:
        raise ValueError("Expected one mask and five aligned family channels")
    if winner.dtype.kind not in "iu" or np.any((winner < 0) | (winner >= 5)):
        raise ValueError("Expected zero-based family winners")
    restricted = binary & ink[..., None]
    completed = restricted.copy()
    y, x = np.nonzero(ink & ~restricted.any(-1))
    completed[y, x, winner[y, x]] = True
    return dict(zip(DECODERS, (binary, restricted, completed), strict=True))


def decisions(u, r, user, ref, warp):
    aligned = warp.apply(r)
    labels = {}
    for key in DECODERS:
        mass = attributed_mass(u, aligned, user[key], warp.apply(ref[key]))
        labels[key] = dominant_family(mass)
        if key == "completed" and mass[..., 5].sum():
            raise ValueError("Completed residual contains unassigned ink")
    if labels["restricted"] != labels["frozen"]:
        raise ValueError("Dropping off-ink predictions changed attribution")
    return labels


def summarize(rows, edits, *, reps=REPS):
    measurements = [dict(r) for r in rows]
    for row in measurements:
        row.pop("empty_records")
        # Report the frozen checkpoint ID as text, matching the CSV replay.
        # Keep the verifier strict about the value and every numerical result.
        row["seed"] = str(row["seed"])
    if {r["variant"] for r in rows} != set(DECODERS):
        raise ValueError("All three decoders are required")
    y = np.array([int(r["family"]) for r in edits])
    output = {k: np.array([int(r[k]) for r in edits]) for k in DECODERS}
    if (
        not np.array_equal(output["frozen"], output["restricted"])
        or not np.isin(y, range(1, 6)).all()
        or not np.isin(output["frozen"], range(6)).all()
        or not np.isin(output["completed"], range(6)).all()
    ):
        raise ValueError("Unexpected assignment or change in restricted decoder")
    hits = {k: v == y for k, v in output.items()}
    pairs = paired_means(
        hits,
        [r["cluster"] for r in edits],
        [("completed", "frozen")],
        reps=reps,
    )
    return {
        "images": len(rows) // len(DECODERS),
        "edits": len(edits),
        "gained": int((hits["completed"] & ~hits["frozen"]).sum()),
        "lost": int((~hits["completed"] & hits["frozen"]).sum()),
        "accuracy": pairs,
        "parsing": ablation(measurements, reference="completed", reps=reps),
    }


def report(rows, edits, *, reps=REPS):
    result = summarize(rows, edits, reps=reps)
    if any(int(r["empty_records"]) for r in rows):
        result["without_empty"] = summarize(
            [r for r in rows if not int(r["empty_records"])],
            [r for r in edits if not int(r["empty_records"])],
            reps=reps,
        )
    return result


def evaluate(args, domain):
    import json

    from onestroke_model.controlled_perturbations import PreparedReferenceScorer
    from onestroke_model.direct_ink_asds import _ink_stack
    from onestroke_model.revision import transfer
    from onestroke_model.revision.removal import masks5
    from onestroke_model.visible_residual import Warp, refine_translation

    meta = json.loads((transfer.WORK / f"{domain}.json").read_text())
    if meta["checkpoint_sha256"] != transfer.SHA_B2 or meta["config_sha256"] != digest(
        transfer.CONFIG
    ):
        raise ValueError("Unrecognized B2 configuration")
    rows, edits = [], []
    cases = transfer.source_cases(args.archives, args.mapping, domain)
    for idx, (case, entry) in enumerate(zip(cases, meta["entries"], strict=True), 1):
        edit = transfer.removal(case)
        images = transfer.canvases(case, edit)
        pred = transfer.read_predictions(case, images)[..., :5]
        path = transfer.WORK / (case.uid + ".npz")
        if (
            entry["uid"] != case.uid
            or entry["sha256"] != digest(path)
            or entry["edit"] != (edit is not None)
        ):
            raise ValueError("Prediction and edit manifest disagree")
        with np.load(path, allow_pickle=False) as data:
            top = data["winner"]
        if top.shape != pred.shape[:3]:
            raise ValueError("Winner cache and images disagree")
        ink = images[0] < transfer.THRESHOLD
        ref = decode(ink, pred[0], top[0])
        target = masks5(case.gt)
        ids = {"sample_id": case.uid, "cluster": case.cluster, "empty_records": case.empty_records}
        for key, labels in ref.items():
            rows.append(
                {**ids, "seed": 20260709, "variant": key, **counts(labels, target, endpoint=False)}
            )
        if edit is not None:
            u = images[1] < transfer.THRESHOLD
            user = decode(u, pred[1], top[1])
            _, fit = PreparedReferenceScorer(_ink_stack(ink)).align(_ink_stack(u))
            warp = refine_translation(u, ink, Warp.from_search(fit))
            decision = decisions(u, ink, user, ref, warp)
            edits.append({**ids, "family": edit[2]["family"], **decision})
        if idx % 50 == 0:
            print(domain, idx, flush=True)
    save_csv(RESULTS / f"support_counts_{domain}.csv", rows)
    save_csv(RESULTS / f"support_edits_{domain}.csv", edits)
    stats = report(rows, edits)
    save_json(RESULTS / f"support_{domain}.json", stats)
    print(domain, stats["images"], stats["edits"], stats["accuracy"]["completed - frozen"])


if __name__ == "__main__":
    from onestroke_model.revision.transfer import cli

    a = cli().parse_args()
    for d in a.domains:
        evaluate(a, d)
