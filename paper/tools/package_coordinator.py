"""Private offline analysis kit for the study lead. No forms or response data."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from onestroke_model.revision.protocol import CACHE, DEV, WORK, digest, read_csv

ROOT = Path(__file__).resolve().parents[2]
CODE = Path("onestroke_model")
MAIN = '''"""Run from an unpacked coordinator kit. Requires Python 3.11+ and NumPy."""
import os
import sys
from pathlib import Path

from onestroke_model.revision.returns import main

if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    paths = [str(Path(p).resolve()) for p in sys.argv[1:]]
    if not paths:
        paths = sorted(str(f) for f in (folder/"returns").glob("*.json"))
    if not paths:
        raise SystemExit("请先把每位评估者的最新 results 文件放在 returns 目录。")
    os.chdir(folder)
    sys.argv = [sys.argv[0], "--out", str(folder/"analysis"), *paths]
    main()
'''

GUIDE = """研究负责人专用，切勿发送给评价者。本包不含任何新评分。

1. 解压整个包。每人只留一份最新的 results JSON，放进 returns 文件夹。保留收到的原文件，不要把 backup 文件充当结果。
2. 使用 Python 3.11 或更新版，在解压目录内依次运行
   python -m pip install numpy
   python analyze.py
3. 查看 analysis/independent_summary.csv 和 analysis/independent.json。
   CSV 给出 A、B 组完成者的 Spearman 相关、同题差值、可估计的 ICC 及字符聚类区间。
   JSON 另含各组缺答数、单人结果、隐藏重复题、评价者间的一致性与 C 组位置。
   部分提交只纳入已完成的组。重复题不进入相关系数。少于两位完成者时不报告新组间 ICC。
4. 把未交回、未完成人数及原因单独记录。不要根据评分高低或是否赞成模型删人。
   A 是新字样，B 是旧字样独立复评。主终点为 A 组 asds，direct 为直接墨迹，
   xfit 为按字留出的分割结果。original_panel_mean 是原三人均分。C 组仅为探索，
   无明显差异率另列，位置命中和交并比以有标记的题为分母。
5. 网页中的自述不能替代身份核对和正式知情同意。按机构批准的方案保管与销毁数据。
   如不方便本地计算，可以只把每人最新的 results JSON 发回当前对话。
"""


def package(output: Path):
    coord = WORK / "coordinator"
    manifest = json.loads((coord / "manifest.json").read_text())
    if (
        digest(coord / "coordinator_key.csv") != manifest["key_sha256"]
        or digest(coord / "followup_scores.csv") != manifest["scores_sha256"]
    ):
        raise ValueError("Input hashes do not match")
    subset = io.StringIO()
    writer = csv.DictWriter(
        subset, fieldnames=["source_pair_id", "human_mean"], extrasaction="ignore"
    )
    writer.writeheader()
    writer.writerows(read_csv(DEV))
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as z:
        z.writestr("00-负责人阅读.txt", GUIDE.encode("utf-8-sig"))
        z.writestr("analyze.py", MAIN)
        z.writestr("returns/", "")
        z.writestr(DEV.as_posix(), subset.getvalue())
        for name in (
            "__init__.py",
            "constants.py",
            "revision/__init__.py",
            "revision/protocol.py",
            "revision/statistics.py",
            "revision/returns.py",
        ):
            z.write(ROOT / "src" / CODE / name, CODE / name)
        for name in ("manifest.json", "coordinator_key.csv", "followup_scores.csv"):
            z.write(coord / name, coord / name)
    with ZipFile(output) as z:
        if z.testzip() or any("_results_" in s for s in z.namelist()):
            raise ValueError("Check analysis archive")
    print(output, output.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=CACHE / "coordinator.zip")
    package(parser.parse_args().out)
