# OneStroke 本地实验包

将 ZIP 完整解压到较短的本地目录，例如 `D:\OneStroke5080`。用本地 Agent 打开含 `AGENTS.md` 的这一层。也可直接双击 `RUN.cmd`。请保留至少 5 GB 空间，运行期间保持电脑供电，关闭占用大量显存的游戏。

本包使用现有的 Windows x64 Python 3.10 以上环境，优先使用已激活的环境。建议 Python 3.11 或 3.12，支持 Blackwell 的 PyTorch 和能实际运行的 RTX 5080。包内没有 Python、CUDA、PyTorch 安装程序，启动器不会安装或替换这些框架。若缺少用于评估的其他库，首次运行可能需要联网，补充库仅写入当前目录的 `.deps`。

| 目的 | PowerShell 命令 |
|---|---|
| 核对包内文件，不训练 | `.\RUN.cmd --plan` |
| 核对输入、显卡卷积和 B2 前向，不训练 | `.\RUN.cmd --check` |
| 开始或继续全部实验 | `.\RUN.cmd --run` |
| 查看当前阶段 | `.\RUN.cmd --status` |
| 查看最近的训练记录 | `Get-Content .\logs\grid.log -Tail 10` |

若已经在正确的 Conda 或 venv 环境中，可直接执行 `python launch.py --run`。指定解释器时，设置 `$env:ONESTROKE_PYTHON = (Get-Command python.exe).Source`。如果 Windows 无法加载 torch DLL，先检查本机现有环境和 Microsoft VC++ 运行库。预检失败后不会切换到 CPU 训练。

## 输入与恢复

包内有 769 个训练和留出样本的冻结张量、外部辅助评估输入、项目测试字样及笔画、两份 CCSE 官方压缩包、固定的传统对照特征和原始 B2 权重。无需另外克隆仓库、拉 Git LFS 或下载数据。请勿解压 `incoming` 里的数据压缩包。B2 用于复现冻结评测，不会作为 90 个 U-Net 的初始权重。

每完成一个模型会保存权重、输入校验值、留出字符和训练曲线。中途退出，重新运行即可。尚未完成的单个模型从第 1 轮重来。复用已完成的模型时会重新检查并生成预测。恢复时应使用同一目录、设备和 Python 环境。模型保存在 `artifacts/revision_work/crossfit`，B2 缓存在 `artifacts/revision_work/transfer`。不要手动混入其他运行的文件。

完成后只需取 `outputs/OneStroke-results.zip`。它含配对统计、逐项计数、训练记录、示例图和校验值，不含模型、原始数据或个人答卷。保留本机工作目录，供需要时复查。

## 来源

研究复核专用，请勿将数据包提交到公开仓库。项目代码来自 LiuXiaofan-0321/OneStroke2026 的 revision/ijdar-evidence 分支，基础代码为 ffec5df，随包提供新增本地启动器和图表脚本。项目字样来自 ChloeWeever/OneStroke 的 7cffa3f 版。外部数据来自 Liu 等人的 [CCSE](https://github.com/lizhaoliu-Lec/CCSE)，按原数据集许可使用。原 B2 位于项目的 checkpoints/segformer_b2_v1/best.pt。详细摘要见 INPUTS.json 和 SOURCE.json。
