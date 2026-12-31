# Multi-state Design

为溶质结合蛋白（SBP）设计一条序列，同时兼顾开放态（`apo`）与配体结合闭合态（`holo`），任务名为 `sbp`。内置示例为大肠杆菌 RbsB 与皮质醇（`HCY`）。完整方法背景与外部后续步骤见[方法原理](method.zh-CN.md)与[公开统计](data/README.zh-CN.md)。

## 示例

```bash
hl run examples/sbp/example.toml
```

<details>
<summary>AI 提示词 · 运行示例</summary>

```text
进入 Hallucination Lab 仓库根目录，激活 .venv。
运行随附的 Multi-state Design 示例：
hl run examples/sbp/example.toml
等待运行结束，按终端打印的实际输出目录核对 report.md 和 sequences.fasta，汇报运行状态、输出目录和这两个文件的路径。
如果失败，说明出错位置和原因并停止，不要重复运行。
```

</details>

[example.toml](example.toml) · 首次运行报告 `runs/demo-sbp/report.md`

## 使用自己的输入

运行 `hl init --task sbp --custom --name my-sbp` 通过向导生成 `my-sbp.toml`，也可以直接保存下方配置。

```toml
task = "sbp"
name = "my-sbp"
protein = "data/sbp.fasta"
ligands = ["data/ligand.sdf"]
editable = "A:32-35"

[[apo_layers]]
pairs_1based = [[1, 2]]
width_A = 1.0
ceiling = 0.5
coverage_scale = 1.0
weight = 1.0

[[holo_windows]]
sites = [{ residue_1based = 32, distance_cap_A = 6.0 }]
```

<details>
<summary>AI 提示词 · 核对我的输入</summary>

```text
阅读 examples/sbp/README.zh-CN.md 并激活 .venv。
仅使用我提供的输入和设置，检查现有配置或整理 Multi-state Design 的配置文件 my-sbp.toml。
缺少必填字段或文件路径时先向我确认，不要猜测数值或改动任务默认参数。
运行 `hl check my-sbp.toml --json`，汇报 `inputs`、`backend`、`total_steps`、`output_dir`、`ready` 和 `message`。
检查完成后即停止，不要启动运行，也不要把检查报告为已完成运行。
```

</details>

| 字段 | 说明 |
| --- | --- |
| `protein` | 已有单链 SBP 蛋白的 FASTA 文件或直接序列 |
| `ligands` | 单个配体，支持 `["data/ligand.sdf"]`、`["ccd:HCY"]`、`["smiles:..."]` 或配体对象数组 |
| `editable` / `hinge` | `editable` 指定可变位点。可选的 `hinge` 位点须为 `editable` 的子集，仍允许突变。 |
| `apo_layers` / `holo_windows` | 必填的 `apo` 距离层与 `holo` 接触窗口（上方数值仅作格式示意，不是其他体系默认值） |

相对路径按 TOML 文件所在目录解析，结果写入当前启动目录。单条 FASTA 标题首词为单个大写字母（如 `>A`）时保留该链名，普通描述标题使用默认链名 `A`。

每个 SDF 文件只放一个分子，仅读取分子图与立体信息，忽略坐标。所有位点从 1 开始编号，范围包含两端且须在蛋白长度内，例如 `"32-35,60"` 或 `"A:32-35"`。完整格式见[准备输入](../../docs/user-guide/inputs.zh-CN.md)。

## 运行并查看结果

```bash
hl check my-sbp.toml
```

运行前确认任务已就绪（脚本或助手可用 `hl check my-sbp.toml --json`，检查 `ready` 为 `true`，未就绪时查看 `message`）。

```bash
hl run my-sbp.toml
```

<details>
<summary>AI 提示词 · 检查并运行</summary>

```text
阅读 examples/sbp/README.zh-CN.md 并激活 .venv。
先运行 `hl check my-sbp.toml --json`。仅当 `ready` 为 true 时再运行 `hl run my-sbp.toml`。
若校验报错，报告 `error.message` 并停止。若 `ready` 为 false，报告 `message` 并停止。
等待完成，按终端打印的实际输出目录核对 report.md 和 sequences.fasta，汇报运行状态、输出目录和两个文件路径。若失败则报告原因并停止。
```

</details>

首次运行写入 `runs/my-sbp/`。不使用 `--resume` 再次运行同名任务时，会依次新建 `runs/my-sbp-1/`、`runs/my-sbp-2/` 等目录，不覆盖已有结果，终端会打印实际输出路径。可用 `hl status <目录>` 查看进度或读取已保存结果。

- `report.md` 汇总运行状态、**Final**（最后一步）与 **Best**（评分最优步）对照表、评分、序列和 `history.svg` 分数图，样式见[输出示例](../../docs/user-guide/report.zh-CN.md)。
- `sequences.fasta` 保存 **Final** 和 **Best** 序列。
- `history.svg`（无评估记录时不生成）、`summary.json`、`history.json` 和 `resolved.toml` 保存评分变化图、结构化摘要、逐步历史与实际配置。

> **AI 提示词 · 查询状态并解读报告**　只读运行 `hl status <目录> --json`，汇报 `status` 和 `liveness`。仅当本轮返回 `report_path` 和 `sequences_path` 时，读取这两个文件，比较 Final 和 Best 的步号、分数及序列。

RbsB 预设的结构损失包含两项。A3 促进无配体时的双瓣张开，W14 促进结合态口袋与皮质醇的接触。报告中的 **Best** 是评估分数最低的序列。研究中还会根据结构达标情况另选中间序列，送入 AF3 预测。

完整 [AlphaFold 3](https://github.com/google-deepmind/alphafold3) 预测、逆折叠与筛选在 `hl run` 之外进行。后期研究中，[LASErMPNN](https://github.com/polizzilab/LASErMPNN) 和 [LigandMPNN](https://github.com/dauparas/LigandMPNN) 各采一半，每个模型内部对两态 logits 取平均。选优、双态解码与复验见[方法原理](method.zh-CN.md)，选区依据见[公开统计](data/README.zh-CN.md)。

## 参考资料

- [AlphaFold 3](https://github.com/google-deepmind/alphafold3)（[Abramson 等，*Nature*，2024](https://doi.org/10.1038/s41586-024-07487-w)）
- [LASErMPNN](https://github.com/polizzilab/LASErMPNN)（[Fry 等，*Nature*，2026](https://doi.org/10.1038/s41586-026-10670-w)）
- [LigandMPNN](https://github.com/dauparas/LigandMPNN)（[Dauparas 等，*Nature Methods*，2025](https://doi.org/10.1038/s41592-025-02626-1)）
- 内置 RbsB 参考来自 RCSB PDB [1URP](https://www.rcsb.org/structure/1URP)（开放态）、[2DRI](https://www.rcsb.org/structure/2DRI)（闭合态）及皮质醇 CCD [HCY](https://www.rcsb.org/ligand/HCY)。

[全部任务](../README.zh-CN.md) · [方法原理](method.zh-CN.md) · [公开统计](data/README.zh-CN.md) · [安装](../../docs/getting-started/install.zh-CN.md) · [准备输入](../../docs/user-guide/inputs.zh-CN.md) · [读取结果](../../docs/user-guide/results.zh-CN.md) · [English](README.md)
