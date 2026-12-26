"""Private offline analysis kit for the study lead. No forms or response data."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from onestroke_model.revision.legacy_returns import key_from_records
from onestroke_model.revision.protocol import CACHE, DEV, DIRECT, V3_WORK, WORK, digest, read_csv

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

OLD = '''"""Optional, separate analysis of complete original panel CSVs."""
import os
import sys
from pathlib import Path

from onestroke_model.revision.legacy_returns import main

if __name__ == "__main__":
    folder=Path(__file__).resolve().parent
    os.chdir(folder)
    files=sorted(str(p) for p in (folder/"original").iterdir() if p.suffix.lower() in (".csv", ".json"))
    if not files:
        raise SystemExit("请把原三人的合并 CSV、逐人 CSV 或完整的旧版 JSON 备份放在 original 目录。")
    if "--key" not in sys.argv:
        sys.argv.extend(["--key","original_regenerated_key.csv"])
    sys.argv.extend(["--out","analysis/original_panel.json",*files])
    main()
'''


GUIDE = """研究负责人专用，切勿发送给评价者。本包不含任何新评分。

1. 解压整个包。每人只留一份最新的 results JSON，放进 returns 文件夹。保留收到的原文件，不要把 backup 文件充当结果。
2. 使用 Python 3.11 或更新版，在解压目录内依次运行
   python -m pip install numpy
   python analyze.py
3. 查看 analysis/independent_summary.csv 和 analysis/independent.json。
   CSV 给出 A、B 组完成者的 Spearman 相关、同题差值、可估计的 ICC 及字符聚类区间。
   B 组另列同一批字对上独立复评与原三人均分的相关差值和评分差异。差值均按新减旧计算。
   JSON 另含各组缺答数、单人结果、隐藏重复题、评价者间的一致性与 C 组位置。
   另有 independent_tables.tex 供核对后插入补充材料。请据实补充招募、伦理和知情同意信息，切勿直接投稿。
   部分提交只纳入已完成的组。重复题不进入相关系数。少于两位完成者时不报告新组间 ICC。
   如有 no_shared_render_group 项，会另给出按保守样本分组筛除重叠后的次要结果。
4. 把未交回、未完成人数及原因单独记录。不要根据评分高低或是否赞成模型删人。
   A 是新字样，B 是旧字样独立复评。主终点为 A 组 asds，direct 为直接墨迹，
   xfit 为按字留出的分割结果。original_panel_mean 是原三人均分。C 组仅为探索，
   无明显差异率另列，位置命中和交并比以有标记的题为分母。
5. 网页中的自述不能替代身份核对和正式知情同意。按机构批准的方案保管与销毁数据。
   如不方便本地计算，可以只把每人最新的 results JSON 发回当前对话。

原三人的 495 条评分已核验。若需本地复核，可单独执行以下步骤。
  将旧三人的匿名逐题 CSV（每人 165 条）或单份 merged_ratings.csv 放在 original 文件夹内。
  旧版 E01 至 E03 的完整 expert_ratings_backup.json 同样可用，同一人的两种格式只交一份。
  如要重跑，请用研究负责人确认的非作者编号替换下方的 EXX。
  python analyze_original.py --non-author EXX
  程序只重建题号对应关系，不重建任何答案。如保留原始键表，可另加 --key 文件路径。
  analysis/original_panel.json 给出逐人、留一人、非作者单人结果及重测、一致性与区间。
  如 matches_rounded_public_summary 中有 false，请先查验原始文件与题号对应关系。
  不要将这些结果或原始回收文件发送给其他评价者或提交公开仓库。
"""


def package(output: Path, *, legacy_v2=False):
    study = WORK if legacy_v2 else V3_WORK
    coord = study / "coordinator"
    manifest = json.loads((coord / "manifest.json").read_text())
    if (
        digest(coord / "coordinator_key.csv") != manifest["key_sha256"]
        or digest(coord / "followup_scores.csv") != manifest["scores_sha256"]
    ):
        raise ValueError("Input hashes do not match")

    def subset(rows, fields):
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        return stream.getvalue()

    dev = read_csv(DEV)
    keys = key_from_records(dev)
    old_key = [
        {"source_pair_id": pid, "blinded_pair_id": bid, "is_repeat": flag}
        for flag, mapping in enumerate(keys)
        for pid, bid in mapping.items()
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as z:
        prefix = (
            "适用卷号 R04 至 R06（v2），仅用于已开始的旧版研究。\n"
            if legacy_v2
            else "适用卷号 R07 至 R09（v3）。\n"
        )
        z.writestr("00-负责人阅读.txt", (prefix + GUIDE).encode("utf-8-sig"))
        z.writestr("analyze.py", MAIN)
        z.writestr("returns/", "")
        z.writestr("original/", "")
        z.writestr("analyze_original.py", OLD)
        z.writestr(
            DEV.as_posix(),
            subset(
                dev,
                [
                    "source_pair_id",
                    "char_id",
                    "target_char",
                    "human_mean",
                    "production_score",
                    "coverage_aware_score",
                    "spatial_structure_score",
                ],
            ),
        )
        z.writestr(
            DIRECT.as_posix(), subset(read_csv(DIRECT), ["source_pair_id", "direct_ink_asds_score"])
        )
        z.writestr("original_regenerated_key.csv", subset(old_key, list(old_key[0])))
        for name in (
            "__init__.py",
            "constants.py",
            "revision/__init__.py",
            "revision/protocol.py",
            "revision/statistics.py",
            "revision/returns.py",
            "revision/legacy_returns.py",
            "revision/return_tables.py",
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
    parser.add_argument(
        "--legacy-v2",
        action="store_true",
        help="Analyse a study already begun with the R04 to R06 forms",
    )
    a = parser.parse_args()
    package(a.out, legacy_v2=a.legacy_v2)
