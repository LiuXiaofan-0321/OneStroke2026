# OneStroke 论文修订交接

## 当前结果

起点为仓库提交 `8ffc2a8`，原投稿归档保留在 `paper/releases/2026-09-17-submission/`。新主稿入口为 `paper/manuscript.tex`，补充材料为 `paper/ESM_1.tex`。编译、数据版本和逐表复核步骤见 [README](README.md)。数字对应本次存档，正式复训后应另行核对。

| 编辑关注点 | 已有证据 | 解释范围 |
|---|---|---|
| 方法贡献 | 固定有增减方向的墨迹差异，按活跃类别分摊每个像素。给出质心偏移、格内抵消和单标签上界。 | 结构总分仅取轮廓，标签归属主要影响解释。 |
| 解析器与直接墨迹 | 150 对上，标注并集、直接墨迹、按字留出的预测并集相关为 0.556、0.556、0.541。 | 预测减直接的差值为 −0.014，95% 区间为 −0.054 至 0.027。没有证明总分提升或等效。 |
| 人工评价 | 核对 3 份原始文件、450 条正式评分与 45 条重测。单人和均分 ICC 分别为 0.448 和 0.709。 | 去掉两名作者后仍只有一位合作评估者。独立复评方案见 [执行单](RATERS_zh.md)。 |
| 重叠标签 | 5 折、3 个种子共 15 份完整模型。对相同输出执行单标签投影。交叉像素上的归属吻合度由 0.406 增到 0.581。 | 全部变化像素上仅增 0.002。这里比较解码方式，不能推断另训互斥模型的效果。 |
| 定位 | 4,000 次掩膜编辑中，保留原有未触发情况时格子集合 IoU 从 0.268 到 0.648。混合变化下单格命中 114/120，完全命中仅 3/120。 | 人工干预不能验证教学意义。 |
| 泛化 | 729 张 CCSE-HW 和 433 张无空标注且不与项目重字的 CCSE-Kai 完成辅助模型比较。HCSU 含 44 位书家、139 个字。 | B2 的外部删笔评测只用手写集，正确 522/728，墨迹形状分类器为 601/728。跨媒介实验只检验字形身份。 |

## 不训练也可复核

在仓库根目录执行以下命令。使用 Python 3.12。第一组命令不需要原图、个人答卷、模型权重或 GPU。

```bash
python -m pip install -e ".[paper]"
python -m onestroke_model.revision.verify
python paper/tools/revision_tables.py --check
```

```bash
(cd paper && latexmk -pdf -file-line-error -halt-on-error manuscript.tex ESM_1.tex)
python paper/tools/check_paper.py
```

## 留待 GPU 的工作

当前版本没有使用未完成的训练或推理结果。完整的互斥分类、去掉端点监督、去掉边界项、每字一个与四个样本的配对预算实验，以及 B2 的完整 CCSE-Kai 推理留待后续。请在**单独的干净副本**里进行，保留本次归档及已发出的盲评方案。外部数据按 [数据说明](README.md#full-rerun) 获取。本次核验的统计结果用 `projection_*`、`external_projection*` 和 `crossfit_scores.json` 保存。

已提供 CUDA 入口，本次环境没有实测 CUDA。安装与显卡、驱动匹配的 PyTorch 后，按 README 准备 QC 数据、图像及训练依赖。以下仅为后续命令，不会随解压或运行复核命令自动执行。

```bash
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
python -m onestroke_model.revision.crossfit --prepare
python -m onestroke_model.revision.crossfit --device cuda
python -m onestroke_model.revision.budget --device cuda
python -m onestroke_model.revision.crossfit_eval --only segmentation
```

前两项训练合计 60 个完整数据设置和 30 个小样本设置。可按 `--folds` 与 `--seeds` 分配任务。若只想重做稿中重叠模型，使用 `--variants overlap --device cuda`，之后按 README 中对应小节评估。显式指定 CUDA 时，不可用会报错。输入增强、缓存读取、统计和部分评估仍使用主机处理器。请勿把旧的 CPU 拟合和新 GPU 拟合混作同一配对实验。

另有 `python -m onestroke_model.revision.transfer --device cuda --archives incoming --mapping incoming/stroke_vector_mapping.py --domains k` 可在独立目录运行 B2 楷体推理。完整扩展结果需要另行生成表格与配对区间，未更新文字并核验前不纳入当前论文。

## 交稿前

复核期刊审稿全文、补齐独立人员的真实评分，按机构要求确认伦理、知情同意、授权、资金和作者声明。旧评分文件不必重复提交。原始答卷和研究人员私有资料不要进入 Git。主文按原仓库的 20 页上限检查，新增内容后重新编译，必要时把次要表格放进补充材料。核对清单见 [作者检查](AUTHOR_CHECKLIST.md)。
