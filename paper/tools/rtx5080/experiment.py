"""One-GPU protocol for the Windows handoff. Only verified summaries leave the PC."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from onestroke_model.revision import crossfit as train
from onestroke_model.revision import (
    crossfit_eval,
    external_heads,
    gpu_grid,
    head_scores,
    ink_support,
    transfer,
)
from onestroke_model.revision.common import RESULTS
from onestroke_model.revision.protocol import digest, read_csv, save_json

LOG = Path("logs")
OUT = Path("outputs")
W = Path("artifacts/revision_work")
COMMON = ["--archives", "incoming", "--mapping", "incoming/stroke_vector_mapping.py"]
START = time.monotonic()
GPU = {}
EXPORT = set()


def status(stage):
    counts = sum(p.with_suffix(".json").is_file() for p in train.WORK.rglob("*.pt"))
    info = {
        "stage": stage,
        "completed_models": counts,
        "total_models": 90,
        "session_seconds": round(time.monotonic() - START),
    }
    save_json(LOG / "status.tmp", info)
    (LOG / "status.tmp").replace(LOG / "status.json")
    print(f"[{info['session_seconds']} s | {counts}/90] {stage}", flush=True)


def invoke(task, module, args, outputs=(), reuse=True):
    files = [RESULTS / o for o in outputs]
    stamp = LOG / (task + ".done.json")
    if reuse and stamp.exists() and all(p.is_file() for p in files):
        meta = json.loads(stamp.read_text())
        if meta and meta == {p.name: digest(p) for p in files}:
            print("Reusing verified outputs:", task, flush=True)
            EXPORT.update(files)
            return
    cmd = [sys.executable, "-u"]
    cmd += [module] if module.endswith(".py") else ["-m", "onestroke_model.revision." + module]
    cmd += args
    with (LOG / (task + ".log")).open("a", encoding="utf-8") as out:
        print("Starting", task, flush=True)
        with subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        ) as child:
            for line in child.stdout:
                out.write(line)
                out.flush()
                if "training loss" not in line or any(
                    f"epoch {n} " in line for n in (1, 10, 20, 30, 40)
                ):
                    print(task, line.rstrip(), flush=True)
                if "Finished pair" in line:
                    status("GPU " + line.strip())
            if child.wait():
                raise RuntimeError(f"Failed: {task}. See logs/{task}.log. Restart with RUN.cmd.")
    if files:
        save_json(stamp, {p.name: digest(p) for p in files})
        EXPORT.update(files)


def preflight():
    device = train.resolve_device(GPU["device"])
    if (
        device.type != "cuda"
        or not torch.cuda.is_available()
        or "5080" not in torch.cuda.get_device_name(device)
    ):
        raise RuntimeError("A working CUDA RTX 5080 is required.")
    if str(torch.__version__) != GPU["torch"]:
        raise RuntimeError("Unexpected PyTorch environment change")
    torch.set_num_threads(1)
    torch.cuda.set_device(device)
    ids = gpu_grid.check_inputs()
    updates = gpu_grid.planned_updates(ids, gpu_grid.assigned(0, 1))
    if updates != 205440:
        raise RuntimeError("Unexpected training schedule")
    # Verify a real SegFormer forward pass before committing to the long run.
    model, thresholds = transfer.load_b2(Path("checkpoints/segformer_b2_v1/best.pt"))
    model.to(device)
    test = transfer.predict(model, thresholds, np.full((512, 512), 255, np.uint8))
    if test.shape != (512, 512, 6):
        raise ValueError("B2 output shape")
    del model
    torch.cuda.empty_cache()
    import importlib.metadata as meta

    GPU["libraries"] = {
        p: meta.version(p)
        for p in (
            "numpy",
            "Pillow",
            "transformers",
            "scipy",
            "scikit-learn",
            "pycocotools",
            "scikit-image",
        )
    }
    GPU["updates"] = updates
    GPU["inputs"] = digest(Path("INPUTS.json"))
    GPU["code"] = digest(Path("SOURCE.json"))
    print("Preflight passed", GPU, flush=True)
    return device


def validate_models():
    stamps = set()
    for name, n in [("crossfit_training", 60), ("budget_training", 30)]:
        records = json.loads((RESULTS / (name + ".json")).read_text())
        if len(records) != n:
            raise ValueError("Incomplete model grid")
        for row in records:
            root = train.WORK
            if "per_character" in row:
                root = root / f"budget_{row['per_character']}"
            w = train.model_path(row["variant"], row["seed"], row["fold"], root)
            r = json.loads(w.with_suffix(".json").read_text())
            if (
                r["device"] != GPU["device"]
                or r["device_name"] != GPU["name"]
                or r["torch"] != GPU["torch"]
                or r["input_sha256"] != digest_cached()
                or r["checkpoint"] != digest(w)
                or r["checkpoint"] != row["checkpoint"]
                or len(r["loss"]) != 40
                or not np.isfinite(r["loss"]).all()
            ):
                raise ValueError(f"Inconsistent model {w}")
            stamps.add(r["checkpoint"])
            EXPORT.add(w.with_suffix(".json"))
    if len(stamps) != 90:
        raise ValueError("Missing or duplicate checkpoints")


def digest_cached():
    return json.loads((train.WORK / "inputs.json").read_text())["sha256"]


def validate_reports():
    from onestroke_model.revision.verify import compare_nested

    compare_nested(
        head_scores.summarize(read_csv(RESULTS / "head_pairs.csv")),
        json.loads((RESULTS / "head_scores.json").read_text()),
    )
    for d, n in (("project", 120), ("w", 729), ("k", 937)):
        rows = read_csv(RESULTS / f"support_counts_{d}.csv")
        edits = read_csv(RESULTS / f"support_edits_{d}.csv")
        if len(rows) != 3 * n or len(edits) != {"project": 120, "w": 728, "k": 936}[d]:
            raise ValueError("Incomplete B2 evaluation")
        compare_nested(
            ink_support.report(rows, edits), json.loads((RESULTS / f"support_{d}.json").read_text())
        )


def package():
    EXPORT.update([LOG / "hardware.json", Path("INPUTS.json"), Path("SOURCE.json")])
    # Never sweep unrelated JSON or PDFs from the working directory into a handoff.
    EXPORT.update(W / "transfer" / f"{d}.json" for d in ("project", "w", "k"))
    EXPORT.add(W / "external_heads/inputs.json")
    EXPORT.update(
        external_heads.record_path(variant, seed, fold).with_suffix(".json")
        for variant in external_heads.HEADS
        for seed, fold in gpu_grid.assigned(0, 1)
    )
    EXPORT.update([Path("figures/crossing_examples.json"), Path("figures/crossing_examples.pdf")])
    manifest = {str(p.as_posix()): digest(p) for p in sorted(EXPORT)}
    if any(p.suffix not in {".csv", ".json", ".gz", ".pdf"} for p in EXPORT):
        raise ValueError("Unexpected return file type")
    out = OUT / "OneStroke-results.zip"
    temp = out.with_suffix(".part")
    with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(EXPORT):
            z.write(p, p.as_posix())
        z.writestr("CHECKSUMS.json", json.dumps(manifest, indent=2))
    import hashlib

    with ZipFile(temp) as z:
        if z.testzip() or any(
            hashlib.sha256(z.read(k)).hexdigest() != h for k, h in manifest.items()
        ):
            raise ValueError("Return archive integrity failure")
    temp.replace(out)
    (OUT / "SHA256.txt").write_text(digest(out) + "  " + out.name + "\n", encoding="utf8")
    print("Verified", out, out.stat().st_size, "bytes", flush=True)


def run():
    device = str(preflight())
    if sys.argv[1] == "--check":
        return
    info = LOG / "hardware.json"
    if info.exists() and json.loads(info.read_text()) != GPU:
        raise RuntimeError(
            "Environment or code changed. Preserve this run and extract a fresh copy."
        )
    save_json(info, GPU)
    status("Training and held-out prediction")
    invoke("grid", "gpu_grid", ["--device", device, "--slots", "1", "--slot", "0"])
    # The general --reuse evaluator can infer missing outputs on CPU. This
    # bundle requires a full CUDA prediction bank before any pooled recount.
    for seed, fold in gpu_grid.assigned(0, 1):
        for head in (*train.VARIANTS, crossfit_eval.SINGLE):
            if not crossfit_eval.prediction_file(head, seed, fold).is_file():
                raise RuntimeError("Incomplete CUDA predictions. Resume with RUN.cmd --run.")
    status("Checking 90 fitted models")
    invoke(
        "budget",
        "budget",
        ["--only", "evaluation", "--device", device],
        ["budget_training.json", "budget_counts.csv", "budget_segmentation.json"],
    )
    invoke(
        "segmentation",
        "crossfit_eval",
        ["--only", "segmentation", "--reuse"],
        [
            "crossfit_training.json",
            "crossfit_segmentation.json",
            "crossfit_grouped.json",
            "character_counts.csv",
            "character_counts_grouped.csv",
        ],
    )
    validate_models()
    status("Frozen B2 and matched controls")

    def b2():
        invoke(
            "b2",
            "transfer",
            COMMON + ["--domains", "k", "project", "w", "--device", device, "--with-winner"],
        )

    def comparisons():
        invoke(
            "heads",
            "external_heads",
            ["--only", "report"],
            ["external_heads.json", "external_head_counts.csv.gz"],
        )
        invoke(
            "allocation",
            "heldout_allocation",
            [],
            ["heldout_allocations.csv", "heldout_allocations.json", "heldout_between_groups.json"],
        )
        invoke("scores", "head_scores", ["--jobs", "2"], ["head_pairs.csv", "head_scores.json"])

    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(f) for f in (b2, comparisons)]
        for job in futures:
            job.result()
    status("Paired attribution and transfer analysis")

    def controls():
        invoke(
            "removal",
            "removal",
            COMMON + ["--domains", "k"],
            ["pixels_k.csv", "removal_k.csv", "transfer_k.json"],
        )
        invoke(
            "context",
            "context_controls",
            COMMON + ["--domains", "k"],
            ["context_k.csv", "context_k.json"],
        )
        invoke("errors", "transfer_errors", ["--domains", "k"], ["errors_k.json"])

    def support(d):
        invoke(
            "support_" + d,
            "ink_support",
            COMMON + ["--domains", d],
            [f"support_{d}.json", f"support_counts_{d}.csv", f"support_edits_{d}.csv"],
        )

    with ThreadPoolExecutor(3) as pool:
        futures = [pool.submit(controls), *(pool.submit(support, d) for d in ("k", "w", "project"))]
        for job in futures:
            job.result()
    status("Recomputing paired statistics")
    invoke("verify", "verify", ["--only", "budget", "expanded", "b2-kai"])
    validate_reports()
    invoke("examples", "figures/build_crossings.py", [])
    package()
    status("DONE")


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    GPU.update(json.loads(sys.argv[2]))
    LOG.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    with (LOG / "run.lock").open("a+b") as lock:
        if os.name == "nt":
            import ctypes
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            run()
        except BaseException:
            status("INCOMPLETE")
            raise
        finally:
            if os.name == "nt":
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
