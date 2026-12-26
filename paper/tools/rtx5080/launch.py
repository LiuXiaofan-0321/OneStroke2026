"""Select a local CUDA environment. Never install or replace PyTorch."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROBE = """
import sys, json
assert sys.version_info >= (3, 10), "Python 3.10+ required"
import torch
if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable with "+str(torch.__version__))
i = next((i for i in range(torch.cuda.device_count()) if '5080' in torch.cuda.get_device_name(i)),None)
if i is None: raise RuntimeError("No visible RTX 5080")
device = 'cuda:'+str(i)
x = torch.ones((1,1,32,32),device=device)
y = torch.nn.functional.conv2d(x,torch.ones((1,1,3,3),device=device))
assert y.is_cuda and float(y.min())==9
print('GPU_OK '+json.dumps(dict(device=device,name=torch.cuda.get_device_name(i),
 torch=str(torch.__version__),cuda=torch.version.cuda,python=sys.version.split()[0],
 capability=list(torch.cuda.get_device_capability(i)),vram_mib=torch.cuda.get_device_properties(i).total_memory//1048576)))
"""


def candidates():
    if os.environ.get("ONESTROKE_PYTHON"):
        yield Path(os.environ["ONESTROKE_PYTHON"].strip('"'))
        return
    for name, rel in (("VIRTUAL_ENV", "Scripts/python.exe"), ("CONDA_PREFIX", "python.exe")):
        if os.getenv(name):
            yield Path(os.environ[name]) / rel
    yield Path(sys.executable)
    if os.name != "nt":
        return
    exe = shutil.which("python")
    if exe and "windowsapps" not in exe.lower():
        yield Path(exe)
    config = Path.home() / ".conda/environments.txt"
    if config.exists():
        for line in config.read_text(encoding="utf8", errors="replace").splitlines():
            if line.strip():
                yield Path(line.strip()) / "python.exe"
    for base in ("miniconda3", "anaconda3", "miniforge3", ".conda"):
        d = Path.home() / base
        yield from (d / "envs").glob("*/python.exe")
        yield d / "python.exe"
    if shutil.which("py"):
        lines = subprocess.run(["py", "-0p"], check=False, capture_output=True).stdout.decode(
            errors="replace"
        )
        for line in lines.splitlines():
            m = re.search(r"([A-Za-z]:.*python\.exe)\s*$", line, re.IGNORECASE)
            if m:
                yield Path(m.group(1))


def select():
    for exe in dict.fromkeys(candidates()):
        if not exe.is_file():
            continue
        try:
            r = subprocess.run(
                [str(exe), "-c", PROBE], check=False, capture_output=True, timeout=75
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        for line in r.stdout.decode(errors="replace").splitlines():
            if r.returncode == 0 and line.startswith("GPU_OK "):
                return str(exe), json.loads(line[7:])
        print("Skipped", exe, r.stderr.decode(errors="replace").strip()[-250:])
    raise SystemExit(
        "No CUDA-enabled RTX 5080 environment passed the GPU convolution test. "
        "Activate your existing PyTorch environment and run python launch.py --run."
    )


def check_files():
    for index in ("INPUTS.json", "SOURCE.json"):
        data = json.loads(Path(index).read_text(encoding="utf8"))
        for name, expected in data.items():
            p = Path(name)
            if not p.is_file():
                raise FileNotFoundError(name)
            h = hashlib.sha256()
            with p.open("rb") as f:
                for b in iter(lambda: f.read(2**20), b""):
                    h.update(b)
            if h.hexdigest() != expected:
                raise ValueError("File has changed: " + name)
        print(index, len(data), "checksums verified", flush=True)


def main():
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_mutually_exclusive_group()
    for arg in ("--check", "--plan", "--run", "--status"):
        actions.add_argument(arg, action="store_true")
    args = p.parse_args()
    if args.status:
        f = Path("logs/status.json")
        print(f.read_text(encoding="utf8") if f.exists() else "No local run yet.")
        return 0
    check_files()
    if args.plan:
        print(
            "90 CUDA fits | 40 epochs | 205440 updates | B2 on project, HW and Kai | no training started"
        )
        return 0
    if shutil.disk_usage(ROOT).free < 3 * 1024**3:
        raise SystemExit("Free at least 3 GiB on the project drive.")
    exe, hardware = select()
    print("Using", exe, hardware, flush=True)
    pyver = ".".join(hardware["python"].split(".")[:2])
    target = ROOT / ".deps" / pyver
    env = os.environ.copy()
    env.update(
        PYTHONUTF8="1",
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        MPLBACKEND="Agg",
        PYTHONPATH=os.pathsep.join(
            [str(ROOT / "src"), str(ROOT / "compat"), str(target), env.get("PYTHONPATH", "")]
        ).rstrip(os.pathsep),
    )
    required = "import torch,numpy,PIL,yaml,scipy,skimage,sklearn,matplotlib,pycocotools.mask;from transformers import SegformerConfig, SegformerForSemanticSegmentation;from onestroke_model.revision import gpu_grid,removal,ink_support"
    if subprocess.run([exe, "-c", required], env=env, check=False, capture_output=True).returncode:
        print(
            "Preparing project-only analysis libraries. Existing torch and CUDA are preserved.",
            flush=True,
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        req = [
            "numpy>=1.26,<3",
            "Pillow>=10",
            "PyYAML>=6",
            "tqdm>=4.66",
            "scipy>=1.11",
            "scikit-image>=0.22",
            "scikit-learn>=1.4",
            "pycocotools>=2.0.8",
            "transformers==4.57.3",
            "matplotlib>=3.8",
        ]
        subprocess.run(
            [
                exe,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--only-binary=:all:",
                "--target",
                str(target),
                "-c",
                "keep-framework.txt",
                *req,
            ],
            check=True,
        )
        subprocess.run([exe, "-c", required], env=env, check=True)
    return subprocess.call(
        [exe, "-u", "experiment.py", "--check" if args.check else "--run", json.dumps(hardware)],
        env=env,
    )


if __name__ == "__main__":
    raise SystemExit(main())
