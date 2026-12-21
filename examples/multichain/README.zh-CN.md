# Multi-chain Design

指定需要相互作用的链对，从头或基于已有链联合设计多链蛋白复合物。内置示例为四条 64 残基链组成的 A₂B₂ 异源四聚体。多链设计也可以参考 [ColabDesign](https://github.com/sokrypton/ColabDesign) 与 [AlphaDesign](https://pubmed.ncbi.nlm.nih.gov/40527958/)。

## 示例

```bash
hl run examples/multichain/example.toml
```

<details>
<summary>AI 提示词 · 运行示例</summary>

```text
进入 Hallucination Lab 仓库根目录，激活 .venv。
运行随附的 Multi-chain Design 示例：
hl run examples/multichain/example.toml
等待运行结束，按终端打印的实际输出目录核对 report.md 和 sequences.fasta，汇报运行状态、输出目录和这两个文件的路径。
如果失败，说明出错位置和原因并停止，不要重复运行。
```

</details>

[example.toml](example.toml) · 首次运行报告 `runs/demo-multichain/report.md`

## 使用自己的输入

运行 `hl init --task multichain --custom --name my-multichain` 通过向导生成 `my-multichain.toml`，也可以直接保存下方配置。

```toml
task = "multichain"
name = "my-multichain"
chains = { A = 80, B = 80 }
interfaces = ["A:B"]
```

<details>
<summary>AI 提示词 · 核对我的输入</summary>

```text
阅读 examples/multichain/README.zh-CN.md 并激活 .venv。
仅使用我提供的输入和设置，检查现有配置或整理 Multi-chain Design 的配置文件 my-multichain.toml。
缺少必填字段或文件路径时先向我确认，不要猜测数值或改动任务默认参数。
运行 `hl check my-multichain.toml --json`，汇报 `inputs`、`backend`、`total_steps`、`output_dir`、`ready` 和 `message`。
检查完成后即停止，不要启动运行，也不要把检查报告为已完成运行。
```

</details>

| 字段 | 说明 |
| --- | --- |
| `chains` / `protein` | 链名到长度、序列或单条 FASTA 的映射（`{ A = 80, B = 80 }`），或通过 `protein = "data/complex.fasta"` 传入多条 FASTA |
| `interfaces` | 需要互作的链对列表，例如 `["A:B"]` |
| `chain_groups` | 可选 TOML 字段，替代 `chains`/`protein` 并通过 `chain_ids` 指定共享同一序列的多条副本链 |
| `symmetry` | 可选 TOML 对称性字段，用于配置 `type`、`units` 与 `weight` |

相对路径按 TOML 文件所在目录解析，结果写入当前启动目录。多条 FASTA 用每条标题首词作链名，单条 FASTA 标题首词为单个大写字母（如 `>A`）时保留该链名，普通描述标题使用默认链名。

`interfaces` 按链名填写互作链对，例如 `"A:B"`。完整格式见[准备输入](../../docs/user-guide/inputs.zh-CN.md)。

## 运行并查看结果

```bash
hl check my-multichain.toml
```

运行前确认任务已就绪（脚本或助手可用 `hl check my-multichain.toml --json`，检查 `ready` 为 `true`，未就绪时查看 `message`）。

```bash
hl run my-multichain.toml
```

<details>
<summary>AI 提示词 · 检查并运行</summary>

```text
阅读 examples/multichain/README.zh-CN.md 并激活 .venv。
先运行 `hl check my-multichain.toml --json`。仅当 `ready` 为 true 时再运行 `hl run my-multichain.toml`。
若校验报错，报告 `error.message` 并停止。若 `ready` 为 false，报告 `message` 并停止。
等待完成，按终端打印的实际输出目录核对 report.md 和 sequences.fasta，汇报运行状态、输出目录和两个文件路径。若失败则报告原因并停止。
```

</details>

首次运行写入 `runs/my-multichain/`。不使用 `--resume` 再次运行同名任务时，会依次新建 `runs/my-multichain-1/`、`runs/my-multichain-2/` 等目录，不覆盖已有结果，终端会打印实际输出路径。可用 `hl status <目录>` 查看进度或读取已保存结果。

- `report.md` 汇总运行状态、**Final**（最后一步）与 **Best**（评分最优步）对照表、评分、序列和 `history.svg` 分数图，样式见[输出示例](../../docs/user-guide/report.zh-CN.md)。
- `sequences.fasta` 保存 **Final** 和 **Best** 序列。
- `history.svg`（无评估记录时不生成）、`summary.json`、`history.json` 和 `resolved.toml` 保存评分变化图、结构化摘要、逐步历史与实际配置。

> **AI 提示词 · 查询状态并解读报告：** 对我的输出目录运行 `hl status <目录> --json`，再读取 `report.md` 和 `sequences.fasta`。汇报 `status`、`liveness`、实际目录、**Final** 与 **Best** 的步数和评分以及两条序列是否一致。只读查看，不要启动、续跑或修改任务。

逆折叠推荐使用 [ProteinMPNN](https://github.com/dauparas/ProteinMPNN)。

## 参考资料

- [ColabDesign](https://github.com/sokrypton/ColabDesign)（`colabdesign/af/loss.py`）— 距离分布接触与熵损失约定。
- [AlphaDesign](https://pubmed.ncbi.nlm.nih.gov/40527958/) — Jendrusch et al., *Molecular Systems Biology*, 2025。

[全部任务](../README.zh-CN.md) · [安装](../../docs/getting-started/install.zh-CN.md) · [准备输入](../../docs/user-guide/inputs.zh-CN.md) · [运行任务](../../docs/user-guide/running.zh-CN.md) · [读取结果](../../docs/user-guide/results.zh-CN.md) · [English](README.md)
