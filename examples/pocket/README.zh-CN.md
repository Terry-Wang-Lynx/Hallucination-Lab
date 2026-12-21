# Pocket Design

在已有的单链或多链蛋白骨架上新建或改造小分子结合口袋。内置示例在结合皮质醇（`HCY`）的 NTF2 折叠骨架（`8UQF`）上重设计 18 个口袋位点。

## 示例

```bash
hl run examples/pocket/example.toml
```

<details>
<summary>AI 提示词 · 运行示例</summary>

```text
进入 Hallucination Lab 仓库根目录，激活 .venv。
运行随附的 Pocket Design 示例：
hl run examples/pocket/example.toml
等待运行结束，按终端打印的实际输出目录核对 report.md 和 sequences.fasta，汇报运行状态、输出目录和这两个文件的路径。
如果失败，说明出错位置和原因并停止，不要重复运行。
```

</details>

[example.toml](example.toml) · 首次运行报告 `runs/demo-pocket/report.md`

## 使用自己的输入

运行 `hl init --task pocket --custom --name my-pocket` 通过向导生成 `my-pocket.toml`，也可以直接保存下方配置。

```toml
task = "pocket"
name = "my-pocket"
protein = "data/protein.fasta"
ligands = ["data/ligand.sdf"]
editable = "A:25-31"
```

<details>
<summary>AI 提示词 · 核对我的输入</summary>

```text
阅读 examples/pocket/README.zh-CN.md 并激活 .venv。
仅使用我提供的输入和设置，检查现有配置或整理 Pocket Design 的配置文件 my-pocket.toml。
缺少必填字段或文件路径时先向我确认，不要猜测数值或改动任务默认参数。
运行 hl check my-pocket.toml，汇报解析后的输入、计划后端、步数和输出目录。
检查完成后即停止，不要启动运行，也不要把检查结果报告为已完成运行。
```

</details>

| 字段 | 说明 |
| --- | --- |
| `protein` | 已有蛋白骨架 FASTA 文件（单链或多链）或直接序列 |
| `ligands` | 配体列表，支持 SDF 文件（`"data/ligand.sdf"`）、`"ccd:HCY"`、`"smiles:..."` 或配体对象数组 |
| `editable` | 允许编辑的口袋位点 |

相对路径按 TOML 文件所在目录解析，结果写入当前启动目录。单条 FASTA 标题首词为单个大写字母（如 `>A`）时保留该链名，普通描述标题使用默认链名 `A`，多条 FASTA 用每条标题首词作链名。

每个 SDF 文件只放一个分子，仅读取分子图与立体信息，忽略坐标。位点从 1 开始编号，范围包含两端，例如 `"25-31,40"` 或 `"A:25-31,B:6-8"`。完整格式见[准备输入](../../docs/user-guide/inputs.zh-CN.md)。

## 运行并查看结果

```bash
hl check my-pocket.toml
```

仅当最后一行以 `Native available` 或 `Native and Balanced CUDA available` 开头时再运行。出现 `Static checks only` 等其他提示请停止。

```bash
hl run my-pocket.toml
```

<details>
<summary>AI 提示词 · 检查并运行</summary>

```text
阅读 examples/pocket/README.zh-CN.md 并激活 .venv。
先运行 hl check my-pocket.toml。仅当最后一行以 "Native available" 或 "Native and Balanced CUDA available" 开头时再运行 hl run my-pocket.toml。
校验失败时先与我核对修正。出现 "Static checks only" 等其他提示时停止并汇报，不要运行。
等待完成，按终端打印的实际输出目录核对 report.md 和 sequences.fasta，汇报运行状态、输出目录和两个文件路径。若失败则报告原因并停止。
```

</details>

首次运行写入 `runs/my-pocket/`。不使用 `--resume` 再次运行同名任务时，会依次新建 `runs/my-pocket-1/`、`runs/my-pocket-2/` 等目录，不覆盖已有结果，终端会打印实际输出路径。可用 `hl status <目录>` 查看进度或读取已保存结果。

- `report.md` 记录运行状态、评分、最后一步 **Final** 和评分最优步 **Best**，样式见[输出示例](../../docs/user-guide/report.zh-CN.md)。
- `sequences.fasta` 保存 **Final** 和 **Best** 序列。
- `summary.json`、`history.json` 和 `resolved.toml` 保存结构化摘要、逐步历史与实际配置。

> **AI 提示词 · 查询状态并解读报告：** 对我的输出目录运行 `hl status`，再读取 `report.md` 和 `sequences.fasta`。汇报运行状态、实际目录、**Final** 与 **Best** 的步数和评分以及两条序列是否一致；只读查看，不要启动、续跑或修改任务。

逆折叠推荐使用 [LigandMPNN](https://github.com/dauparas/LigandMPNN) 或 [LASErMPNN](https://github.com/polizzilab/LASErMPNN)。

## 参考资料

- 内置 NTF2 折叠皮质醇结合骨架（`hcy129_mpnn5`）与复合物来自 RCSB PDB [8UQF](https://www.rcsb.org/structure/8UQF)（[Lee et al., *Nature Communications*, 2026](https://doi.org/10.1038/s41467-026-70953-8)），皮质醇定义来自 RCSB CCD [HCY](https://www.rcsb.org/ligand/HCY)。

[全部任务](../README.zh-CN.md) · [安装](../../docs/getting-started/install.zh-CN.md) · [准备输入](../../docs/user-guide/inputs.zh-CN.md) · [运行任务](../../docs/user-guide/running.zh-CN.md) · [读取结果](../../docs/user-guide/results.zh-CN.md) · [English](README.md)
