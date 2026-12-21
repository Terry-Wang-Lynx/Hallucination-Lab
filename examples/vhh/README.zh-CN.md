# VHH Design

保留纳米抗体框架与单链或多链靶蛋白，重设计手工标注的 CDR 位点。内置示例为 HEL 与 D3-L11 VHH 复合物。VHH 设计也可以参考 [BindCraft2](https://www.pacesalab.com/bindcraft)，针对指定表位的抗体设计可以参考 [Germinal](https://github.com/SantiagoMille/germinal)。

## 示例

```bash
hl run examples/vhh/example.toml
```

<details>
<summary>AI 提示词 · 运行示例</summary>

```text
进入 Hallucination Lab 仓库根目录，激活 .venv。
运行随附的 VHH Design 示例：
hl run examples/vhh/example.toml
等待运行结束，按终端打印的实际输出目录核对 report.md 和 sequences.fasta，汇报运行状态、输出目录和这两个文件的路径。
如果失败，说明出错位置和原因并停止，不要重复运行。
```

</details>

[example.toml](example.toml) · 首次运行报告 `runs/demo-vhh/report.md`

## 使用自己的输入

运行 `hl init --task vhh --custom --name my-vhh` 通过向导生成 `my-vhh.toml`，也可以直接保存下方配置。

```toml
task = "vhh"
name = "my-vhh"
target = "data/target.fasta"
vhh = "data/vhh.fasta"
editable = "31-34"
```

<details>
<summary>AI 提示词 · 核对我的输入</summary>

```text
阅读 examples/vhh/README.zh-CN.md 并激活 .venv。
仅使用我提供的输入和设置，检查现有配置或整理 VHH Design 的配置文件 my-vhh.toml。
缺少必填字段或文件路径时先向我确认，不要猜测数值或改动任务默认参数。
运行 `hl check my-vhh.toml --json`，汇报 `inputs`、`backend`、`total_steps`、`output_dir`、`ready` 和 `message`。
检查完成后即停止，不要启动运行，也不要把检查报告为已完成运行。
```

</details>

| 字段 | 说明 |
| --- | --- |
| `target` | 固定靶蛋白 FASTA 文件（单链或多链）或直接序列 |
| `vhh` | 起始单链 VHH 的 FASTA 文件或直接序列 |
| `editable` | 人工标出的 CDR 可编辑位点（不自动识别 CDR） |

相对路径按 TOML 文件所在目录解析，结果写入当前启动目录。单条 FASTA 标题首词为单个大写字母（如 `>A`）时保留该链名，普通描述标题使用默认链名，多条 FASTA 用每条标题首词作链名。

`editable` 填写 VHH 链上的位点，从 1 开始编号，范围包含两端，例如 `"31-34"` 或 `"B:31-34,52-56"`。完整格式见[准备输入](../../docs/user-guide/inputs.zh-CN.md)。

## 运行并查看结果

```bash
hl check my-vhh.toml
```

运行前确认任务已就绪（脚本或助手可用 `hl check my-vhh.toml --json`，检查 `ready` 为 `true`，未就绪时查看 `message`）。

```bash
hl run my-vhh.toml
```

<details>
<summary>AI 提示词 · 检查并运行</summary>

```text
阅读 examples/vhh/README.zh-CN.md 并激活 .venv。
先运行 `hl check my-vhh.toml --json`。仅当 `ready` 为 true 时再运行 `hl run my-vhh.toml`。
若校验报错，报告 `error.message` 并停止。若 `ready` 为 false，报告 `message` 并停止。
等待完成，按终端打印的实际输出目录核对 report.md 和 sequences.fasta，汇报运行状态、输出目录和两个文件路径。若失败则报告原因并停止。
```

</details>

首次运行写入 `runs/my-vhh/`。不使用 `--resume` 再次运行同名任务时，会依次新建 `runs/my-vhh-1/`、`runs/my-vhh-2/` 等目录，不覆盖已有结果，终端会打印实际输出路径。可用 `hl status <目录>` 查看进度或读取已保存结果。

- `report.md` 汇总运行状态、**Final**（最后一步）与 **Best**（评分最优步）对照表、评分、序列和 `history.svg` 分数图，样式见[输出示例](../../docs/user-guide/report.zh-CN.md)。
- `sequences.fasta` 保存 **Final** 和 **Best** 序列。
- `history.svg`（无评估记录时不生成）、`summary.json`、`history.json` 和 `resolved.toml` 保存评分变化图、结构化摘要、逐步历史与实际配置。

> **AI 提示词 · 查询状态并解读报告：** 对我的输出目录运行 `hl status <目录> --json`，再读取 `report.md` 和 `sequences.fasta`。汇报 `status`、`liveness`、实际目录、**Final** 与 **Best** 的步数和评分以及两条序列是否一致。只读查看，不要启动、续跑或修改任务。

逆折叠推荐使用 [ProteinMPNN](https://github.com/dauparas/ProteinMPNN) 或 [AbMPNN](https://zenodo.org/records/8164693)。

## 参考资料

- 内置复合物与序列来自 RCSB PDB [6JB8](https://www.rcsb.org/structure/6JB8)（[Akiba et al., *Scientific Reports*, 2019](https://doi.org/10.1038/s41598-019-50722-y)），HEL 对应 UniProt `P00698`。

[全部任务](../README.zh-CN.md) · [安装](../../docs/getting-started/install.zh-CN.md) · [准备输入](../../docs/user-guide/inputs.zh-CN.md) · [运行任务](../../docs/user-guide/running.zh-CN.md) · [读取结果](../../docs/user-guide/results.zh-CN.md) · [English](README.md)
