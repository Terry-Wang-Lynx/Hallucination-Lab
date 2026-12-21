# Ligand Binder Design

给定一个或多个固定小分子配体，从头设计结合蛋白或重设计已有单链，无需预先指定口袋。内置示例为咖啡因（CCD `CFF`）设计一条 100 残基单链。

## 示例

```bash
hl run examples/ligand_binder/example.toml
```

<details>
<summary>AI 提示词 · 运行示例</summary>

```text
进入 Hallucination Lab 仓库根目录，激活 .venv。
运行随附的 Ligand Binder Design 示例：
hl run examples/ligand_binder/example.toml
等待运行结束，按终端打印的实际输出目录核对 report.md 和 sequences.fasta，汇报运行状态、输出目录和这两个文件的路径。
如果失败，说明出错位置和原因并停止，不要重复运行。
```

</details>

[example.toml](example.toml) · 首次运行报告 `runs/demo-ligand_binder/report.md`

## 使用自己的输入

运行 `hl init --task ligand_binder --custom --name my-ligand_binder` 通过向导生成 `my-ligand_binder.toml`，也可以直接保存下方配置。

```toml
task = "ligand_binder"
name = "my-ligand_binder"
ligands = ["data/ligand.sdf"]
length = 120
```

<details>
<summary>AI 提示词 · 核对我的输入</summary>

```text
阅读 examples/ligand_binder/README.zh-CN.md 并激活 .venv。
仅使用我提供的输入和设置，检查现有配置或整理 Ligand Binder Design 的配置文件 my-ligand_binder.toml。
缺少必填字段或文件路径时先向我确认，不要猜测数值或改动任务默认参数。
运行 hl check my-ligand_binder.toml，汇报解析后的输入、计划后端、步数和输出目录。
检查完成后即停止，不要启动运行，也不要把检查结果报告为已完成运行。
```

</details>

| 字段 | 说明 |
| --- | --- |
| `ligands` | 配体列表，支持 SDF 文件（`"data/ligand.sdf"`）、`"ccd:CFF"`、`"smiles:..."` 或配体对象数组 |
| `length` / `protein` | 新链残基数（`length`）或已有单链蛋白 FASTA/序列（`protein`） |
| `editable` | 使用 `protein` 时可选的可编辑位点 |

相对路径按 TOML 文件所在目录解析，结果写入当前启动目录。简洁输入中的 `protein` 仅支持单链，单条 FASTA 标题首词为单个大写字母（如 `>A`）时保留该链名，普通描述标题使用默认链名 `A`。

每个 SDF 文件只放一个分子，仅读取分子图与立体信息，忽略坐标。位点从 1 开始编号，范围包含两端，例如 `"2-4,7"` 或 `"A:2-4,7"`。完整格式见[准备输入](../../docs/user-guide/inputs.zh-CN.md)。

## 运行并查看结果

```bash
hl check my-ligand_binder.toml
```

仅当最后一行以 `Native available` 或 `Native and Balanced CUDA available` 开头时再运行。出现 `Static checks only` 等其他提示请停止。

```bash
hl run my-ligand_binder.toml
```

<details>
<summary>AI 提示词 · 检查并运行</summary>

```text
阅读 examples/ligand_binder/README.zh-CN.md 并激活 .venv。
先运行 hl check my-ligand_binder.toml。仅当最后一行以 "Native available" 或 "Native and Balanced CUDA available" 开头时再运行 hl run my-ligand_binder.toml。
校验失败时先与我核对修正。出现 "Static checks only" 等其他提示时停止并汇报，不要运行。
等待完成，按终端打印的实际输出目录核对 report.md 和 sequences.fasta，汇报运行状态、输出目录和两个文件路径。若失败则报告原因并停止。
```

</details>

首次运行写入 `runs/my-ligand_binder/`。不使用 `--resume` 再次运行同名任务时，会依次新建 `runs/my-ligand_binder-1/`、`runs/my-ligand_binder-2/` 等目录，不覆盖已有结果，终端会打印实际输出路径。可用 `hl status <目录>` 查看进度或读取已保存结果。

- `report.md` 记录运行状态、评分、最后一步 **Final** 和评分最优步 **Best**，样式见[输出示例](../../docs/user-guide/report.zh-CN.md)。
- `sequences.fasta` 保存 **Final** 和 **Best** 序列。
- `summary.json`、`history.json` 和 `resolved.toml` 保存结构化摘要、逐步历史与实际配置。

> **AI 提示词 · 查询状态并解读报告：** 对我的输出目录运行 `hl status`，再读取 `report.md` 和 `sequences.fasta`。汇报运行状态、实际目录、**Final** 与 **Best** 的步数和评分以及两条序列是否一致；只读查看，不要启动、续跑或修改任务。

逆折叠推荐使用 [LigandMPNN](https://github.com/dauparas/LigandMPNN) 或 [LASErMPNN](https://github.com/polizzilab/LASErMPNN)。

## 参考资料

- 内置咖啡因配体定义来自 RCSB CCD [CFF](https://www.rcsb.org/ligand/CFF)。
- [Pocket Design](../pocket/README.zh-CN.md)、[ColabDesign](https://github.com/sokrypton/ColabDesign/blob/main/colabdesign/af/loss.py#L283-L309) 与 [BindCraft](https://github.com/martinpacesa/BindCraft/blob/main/functions/colabdesign_utils.py#L352-L376) — 距离分布口袋、接触、熵与螺旋偏好损失约定。

[全部任务](../README.zh-CN.md) · [安装](../../docs/getting-started/install.zh-CN.md) · [准备输入](../../docs/user-guide/inputs.zh-CN.md) · [运行任务](../../docs/user-guide/running.zh-CN.md) · [读取结果](../../docs/user-guide/results.zh-CN.md) · [English](README.md)
