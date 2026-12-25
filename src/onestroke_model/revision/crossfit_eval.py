"""Evaluate auxiliary ablations and cross-fitted scoring on the original canvas."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from PIL import Image

from onestroke_model.revision import crossfit as train
from onestroke_model.revision import scalar, study
from onestroke_model.revision.common import FOLDS, RESULTS, SEEDS, fold_of, glyph, samples
from onestroke_model.revision.pixels import ablation, counts
from onestroke_model.revision.protocol import DEV, digest, read_csv, save_csv, save_json
from onestroke_model.revision.statistics import paired_spearman, within_character
from onestroke_model.visible_residual import (
    Warp,
    attributed_mass,
    cell_mass,
    cover,
    refine_translation,
)

CACHE = train.WORK / "predictions"
SINGLE = "single_label_decode"


@torch.inference_mode()
def evaluate_one(variant, seed, fold, ids, inputs):
    model = train.load_model(variant, seed, fold)
    _, indices, _, _ = train.partition(ids, fold)
    result = []
    yhat = {}
    for start in range(0, len(indices), train.BATCH):
        idx = indices[start : start + train.BATCH]
        x = torch.from_numpy(inputs[idx, :1]) / 255.0
        logits = model(x)
        masks = train.predict(logits, variant)
        decoded = {variant: masks}
        if variant == "overlap":
            # Select one member only where some channel was active. Preserve union.
            winner = logits[:, :5].argmax(1, keepdim=True)
            single = masks.clone()
            single[:, :5] &= torch.arange(5)[None, :, None, None] == winner
            if not torch.equal(single[:, :5].any(1), masks[:, :5].any(1)):
                raise AssertionError("Single-label projection changed the silhouette")
            decoded[SINGLE] = single
        for name, pred in decoded.items():
            binary = pred.permute(0, 2, 3, 1).numpy()
            for i, m in zip(idx, binary, strict=True):
                actual = inputs[i, 1:].transpose(1, 2, 0) > 0
                row = counts(m, actual)
                result.append(
                    {
                        "seed": seed,
                        "variant": name,
                        "sample_id": ids[i],
                        "cluster": ids[i].split("/")[0],
                        **row,
                    }
                )
            yhat.setdefault(name, []).append(np.packbits(binary, axis=-1))
    path = train.model_path(variant, seed, fold)
    meta = json.loads(path.with_suffix(".json").read_text())
    meta["last_loss"] = meta.pop("loss")[-1]
    if meta["input_sha256"] != digest(train.INPUT_FILE):
        raise ValueError("Mismatched training targets")
    for head, packed in yhat.items():
        path = prediction_file(head, seed, fold)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            ids=[ids[i] for i in indices],
            masks=np.concatenate(packed),
            checkpoint=meta["checkpoint"],
        )
    return result, meta


def segmentation(variants=train.VARIANTS):
    ids = [r["sample_id"] for r in samples()]
    inputs = np.load(train.INPUT_FILE, mmap_mode="r")
    rows = []
    manifest = []
    for variant in variants:
        for seed in SEEDS:
            for fold in FOLDS:
                print(variant, seed, fold, flush=True)
                data, info = evaluate_one(variant, seed, fold, ids, inputs)
                rows.extend(data)
                manifest.append(info)
    if set(variants) == set(train.VARIANTS):
        report = ablation(rows)
        # No endpoint prediction was made by this variant. Do not tabulate a fictitious zero.
        for group in ("estimates", "per_seed"):
            report["variants"]["no_endpoint"][group].pop("end")
        report["contrasts"]["overlap - no_endpoint"].pop("end")
        save_json(RESULTS / "crossfit_segmentation.json", report)
        save_json(RESULTS / "crossfit_training.json", manifest)
        save_csv(train.WORK / "counts.csv", rows)
        collapse_counts(rows, RESULTS / "character_counts.csv")


def collapse_counts(rows, output):
    # Reduce the public sufficient counts to the bootstrap unit.
    keys = ("variant", "seed", "cluster")
    grouped = {}
    for r in rows:
        key = tuple(r[k] for k in keys)
        group = grouped.setdefault(key, {k: r[k] for k in keys})
        for k, v in r.items():
            if k not in (*keys, "sample_id"):
                group[k] = group.get(k, 0) + v
    for group in grouped.values():
        if group["variant"] == "no_endpoint":
            for k in ("end_true", "end_pred", "end_tp"):
                group[k] = ""
    save_csv(output, grouped.values())


def restored(bits):
    # One byte per pixel, nearest-neighbour restoration of already thresholded labels.
    im = Image.fromarray(np.asarray(bits, dtype=np.uint8).squeeze(-1))
    a = np.asarray(im.resize((500, 500), Image.Resampling.NEAREST))
    return np.unpackbits(a[..., None], axis=-1, count=6).astype(bool)


def prediction_file(variant, seed, fold):
    return CACHE / variant / f"{seed}_{fold}.npz"


def panels(variant="overlap"):
    per_seed = {}
    wanted = {r["sample_id"] for r in samples()}
    for seed in SEEDS:
        bank = {}
        for fold in FOLDS:
            model_key = "overlap" if variant == SINGLE else variant
            path = train.model_path(model_key, seed, fold)
            with np.load(prediction_file(variant, seed, fold), allow_pickle=False) as data:
                if data["checkpoint"].item() != digest(path):
                    raise ValueError("Predictions do not match current weights")
                for sid, m in zip(data["ids"], data["masks"], strict=True):
                    if sid in bank or fold_of(str(sid)) != fold:
                        raise ValueError("Incorrect out-of-fold prediction")
                    bank[str(sid)] = m
        if set(bank) != wanted:
            raise ValueError("Incomplete prediction bank")
        per_seed[seed] = bank

    def majority(sid):
        a, b, c = (per_seed[s][sid] for s in SEEDS)
        return restored((a & b) | (a & c) | (b & c))

    return per_seed, majority


def blind_localization(row, majority):
    """Score the natural follow-up without access to the hidden return file.

    The original ink and prediction-only single cells stay in the scorebook.
    Extra comparisons share the same registration and signed support. Cell IDs
    in the form are 1-based. A deterministic prefix has the same 90% coverage
    as the main controlled experiment, with no cap on the number of cells.
    """
    x, y = [glyph(row[k]) < 240 for k in study.ROLES]
    _, t = scalar.PreparedReferenceScorer(scalar._ink_stack(y)).align(scalar._ink_stack(x))
    warp = refine_translation(x, y, Warp.from_search(t), radius=round(32 * len(x) / 512))
    r = warp.apply(y)
    a, b = [majority(row[k])[..., :5] for k in study.ROLES]
    cells = cell_mass(x ^ r)
    mass = attributed_mass(x, r, a, warp.apply(b))[:, :, :5]
    return {
        "ink_peak": int(cells.argmax()) + 1 if cells.any() else 0,
        "share_peak": int(np.unravel_index(mass.argmax(), mass.shape)[1]) + 1 if mass.any() else 0,
        "ink_extent": " ".join(str(c + 1) for c in sorted(cover(cells))),
    }


def coordinator(rows):
    folder = study.WORK / "coordinator"
    folder.mkdir(exist_ok=True, parents=True)
    info = json.loads((study.WORK / "manifest.json").read_text())
    _, key, stamp = study.design()
    if stamp != info["design_sha256"]:
        raise ValueError("Return key differs from rating materials")
    save_csv(folder / "coordinator_key.csv", key)
    if digest(folder / "coordinator_key.csv") != digest(study.WORK / "coordinator_key.csv"):
        raise ValueError("Presentation order changed")
    fields = (
        "pair_id",
        "char_id",
        "asds",
        "direct",
        "xfit",
        "production",
        "coverage",
        "direct_cell",
        "xfit_cell",
        "ink_peak",
        "share_peak",
        "ink_extent",
    )
    save_csv(folder / "followup_scores.csv", [{k: r[k] for k in fields} for r in rows])
    info.update(
        {
            "key_sha256": digest(folder / "coordinator_key.csv"),
            "scores_sha256": digest(folder / "followup_scores.csv"),
        }
    )
    save_json(folder / "manifest.json", info)


def human():
    bank, majority = panels()
    rows = read_csv(scalar.WORK / "scores.csv")
    targets = {r["source_pair_id"]: float(r["human_mean"]) for r in read_csv(DEV)}
    for i, row in enumerate(rows, 1):
        if i % 10 == 0:
            print("Out-of-character pairs", i, flush=True)
        result = scalar.pair_features(row, majority, detailed=False)
        row.update(
            {
                "xfit": result["asds"],
                "xfit_cell": result["cell"],
                "xfit_production": result["production"],
                "xfit_coverage": result["coverage"],
            }
        )
        row.update(blind_localization(row, majority))
        if row["pair_id"] in targets:
            for seed in SEEDS:

                def individual(sid, s=seed):
                    return restored(bank[s][sid])

                row[f"seed_{seed}"] = scalar.pair_features(row, individual, detailed=False)["asds"]

            def resampled(sid):
                down = train.resize_ink(glyph(sid))
                m = Image.fromarray((255 - down) < 240).resize((500, 500), Image.Resampling.NEAREST)
                return scalar._ink_stack(np.asarray(m))

            x, y = [resampled(row[k]) for k in study.ROLES]
            row["direct_160"] = scalar.asds(x, scalar.PreparedReferenceScorer(y).align(x)[0])
    coordinator(rows)
    dev = [r for r in rows if r["pair_id"] in targets]
    if len(dev) != 150:
        raise ValueError("Incomplete human cohort")
    names = [
        "asds",
        "direct",
        "xfit",
        "production",
        "coverage",
        "xfit_production",
        "xfit_coverage",
        "direct_160",
        *[f"seed_{s}" for s in SEEDS],
    ]
    contrasts = [
        ("xfit", k) for k in ("asds", "direct", "direct_160", "xfit_coverage", "xfit_production")
    ]
    contrasts.extend([("xfit_coverage", "coverage"), ("xfit_production", "production")])
    scores = {k: np.array([float(r[k]) for r in dev]) for k in names}
    target = np.array([targets[r["pair_id"]] for r in dev])
    groups = np.asarray([r["char_id"] for r in dev])
    keep = scalar.disjoint_indices(dev)
    report = {
        "n": len(dev),
        "clusters": len(set(groups)),
        "spearman": paired_spearman(scores, target, groups, contrasts),
        "within": within_character(scores, target, groups, contrasts),
        "disjoint_n": len(keep),
        "disjoint_spearman": paired_spearman(
            {k: x[keep] for k, x in scores.items()}, target[keep], groups[keep], contrasts
        ),
        "score_association": paired_spearman(
            {"direct": scores["direct"], "asds": scores["asds"]}, scores["xfit"], groups
        ),
    }
    save_csv(
        RESULTS / "crossfit_pairs.csv",
        [{k: r[k] for k in ("pair_id", "char_id", *names)} for r in dev],
    )
    save_json(RESULTS / "crossfit_scores.json", report)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("segmentation", "overlap", "human"))
    args = parser.parse_args()
    if args.only in ("segmentation", None):
        segmentation()
    elif args.only == "overlap":
        segmentation(("overlap",))
    if args.only in ("human", None):
        human()
