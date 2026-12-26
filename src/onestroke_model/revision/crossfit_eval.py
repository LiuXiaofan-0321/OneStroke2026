"""Evaluate auxiliary ablations and cross-fitted scoring on the original canvas."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from PIL import Image

from onestroke_model.revision import crossfit as train
from onestroke_model.revision.common import FOLDS, RESULTS, SEEDS, fold_of, glyph, samples
from onestroke_model.revision.pixels import ablation, counts
from onestroke_model.revision.protocol import DEV, digest, read_csv, save_csv, save_json
from onestroke_model.revision.render_groups import group as rendering_group
from onestroke_model.revision.render_groups import one_per_group, retained_pairs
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
def evaluate_one(variant, seed, fold, ids, inputs, *, device="cpu"):
    device = train.resolve_device(device)
    model = train.load_model(variant, seed, fold).to(device)
    _, indices, _, _ = train.partition(ids, fold)
    result = []
    yhat = {}
    for start in range(0, len(indices), train.BATCH):
        idx = indices[start : start + train.BATCH]
        x = torch.from_numpy(inputs[idx, :1]) / 255.0
        logits = model(x.to(device)).cpu()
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


def prediction_counts(variant, seed, fold, ids, inputs, input_hash):
    """Recount saved hard predictions without treating an incomplete fold as final."""
    heads = (variant, SINGLE) if variant == "overlap" else (variant,)
    if not all(prediction_file(head, seed, fold).exists() for head in heads):
        return evaluate_one(variant, seed, fold, ids, inputs)
    # Recheck all provenance, including the fitted state and withheld characters.
    train.load_model(variant, seed, fold)
    path = train.model_path(variant, seed, fold)
    meta = json.loads(path.with_suffix(".json").read_text())
    meta["last_loss"] = meta.pop("loss")[-1]
    if meta["input_sha256"] != input_hash:
        raise ValueError("Cached fit used different targets")
    _, indices, _, _ = train.partition(ids, fold)
    restored_predictions = {}
    for head in heads:
        with np.load(prediction_file(head, seed, fold), allow_pickle=False) as data:
            if data["checkpoint"].item() != meta["checkpoint"] or list(data["ids"]) != [
                ids[i] for i in indices
            ]:
                raise ValueError("Predictions do not match the held-out fold")
            packed = data["masks"]
            if packed.shape != (len(indices), train.SIZE, train.SIZE, 1) or (packed & 3).any():
                raise ValueError("Expected six packed labels on the auxiliary canvas")
            restored_predictions[head] = np.unpackbits(packed, axis=-1, count=6).astype(bool)
    if variant == "overlap":
        full = restored_predictions[variant]
        single = restored_predictions[SINGLE]
        if (
            (single & ~full).any()
            or not np.array_equal(full[..., :5].any(-1), single[..., :5].sum(-1))
            or not np.array_equal(full[..., 5], single[..., 5])
        ):
            raise ValueError("Cached projection did not preserve ink and endpoint")
    result = []
    for start in range(0, len(indices), train.BATCH):
        for head, predictions in restored_predictions.items():
            for j in range(start, min(start + train.BATCH, len(indices))):
                i = indices[j]
                actual = inputs[i, 1:].transpose(1, 2, 0) > 0
                result.append(
                    {
                        "seed": seed,
                        "variant": head,
                        "sample_id": ids[i],
                        "cluster": ids[i].split("/")[0],
                        **counts(predictions[j], actual),
                    }
                )
    return result, meta


def segmentation(variants=train.VARIANTS, *, ready_only=False, reuse=False):
    ids = [r["sample_id"] for r in samples()]
    inputs = np.load(train.INPUT_FILE, mmap_mode="r")
    input_hash = digest(train.INPUT_FILE) if reuse else None
    rows = []
    manifest = []
    for variant in variants:
        for seed in SEEDS:
            for fold in FOLDS:
                if ready_only:
                    if not train.model_path(variant, seed, fold).with_suffix(".json").is_file():
                        continue
                    heads = (variant, SINGLE) if variant == "overlap" else (variant,)
                    if all(prediction_file(h, seed, fold).is_file() for h in heads):
                        continue
                print(variant, seed, fold, flush=True)
                if reuse:
                    data, info = prediction_counts(variant, seed, fold, ids, inputs, input_hash)
                else:
                    data, info = evaluate_one(variant, seed, fold, ids, inputs)
                rows.extend(data)
                manifest.append(info)
    if not ready_only and set(variants) in (set(train.VARIANTS), {"overlap"}):
        decode_only = set(variants) == {"overlap"}
        stem = "projection" if decode_only else "crossfit"
        counts_stem = "projection_counts" if decode_only else "character_counts"
        selected = one_per_group(ids)
        if len(selected) != 690:
            raise ValueError("Incorrect number of rendering groups")
        save_json(RESULTS / (stem + "_training.json"), manifest)
        save_csv(train.WORK / (stem + "_counts.csv"), rows)
        for filtered, summary, table in [
            (rows, stem + "_segmentation", counts_stem),
            (
                [r for r in rows if r["sample_id"] in selected],
                stem + "_grouped",
                counts_stem + "_grouped",
            ),
        ]:
            report = ablation(filtered)
            # A model with no endpoint supervision has no scored endpoint output.
            if not decode_only:
                for field in ("estimates", "per_seed"):
                    report["variants"]["no_endpoint"][field].pop("end")
                report["contrasts"]["overlap - no_endpoint"].pop("end")
            save_json(RESULTS / (summary + ".json"), report)
            collapse_counts(filtered, RESULTS / (table + ".csv"))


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
    from onestroke_model.revision import scalar, study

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


def coordinator(rows, *, strict):
    from onestroke_model.revision import study

    root = study.V3_WORK if strict else study.WORK
    folder = root / "coordinator"
    folder.mkdir(exist_ok=True, parents=True)
    info = json.loads((root / "manifest.json").read_text())
    pairs, key, stamp = study.design(strict=strict)
    old_groups = {rendering_group(r[k]) for r in pairs["B"] for k in study.ROLES}
    keep = retained_pairs(pairs["A"], old_groups) | retained_pairs(pairs["B"])
    required = {r["pair_id"] for r in key}
    rows = [
        {**r, "group_disjoint": int(r["pair_id"] in keep)} for r in rows if r["pair_id"] in required
    ]
    if len(required) != 250 or len(rows) != 250 or {r["pair_id"] for r in rows} != required:
        raise ValueError("Scorebook and forms disagree")
    if stamp != info["design_sha256"]:
        raise ValueError("Return key differs from rating materials")
    save_csv(folder / "coordinator_key.csv", key)
    if digest(folder / "coordinator_key.csv") != digest(root / "coordinator_key.csv"):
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
        "group_disjoint",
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
    from onestroke_model.revision import scalar, study

    bank, majority = panels()
    rows = read_csv(scalar.WORK / "scores.csv")
    known = {r["pair_id"] for r in rows}
    for pair in study.make_pairs(strict=True)["A"]:
        if pair["pair_id"] not in known:
            rows.append({**pair, **scalar.pair_features(pair)})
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
    coordinator(rows, strict=False)
    coordinator(rows, strict=True)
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
    parser.add_argument("--only", choices=("segmentation", "overlap", "human", "ready"))
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Recount existing predictions for the full segmentation report",
    )
    args = parser.parse_args()
    if args.only in ("segmentation", None):
        segmentation(reuse=args.reuse)
    elif args.only == "ready":
        segmentation(ready_only=True)
    elif args.only == "overlap":
        segmentation(("overlap",), reuse=args.reuse)
    if args.only in ("human", None):
        human()
