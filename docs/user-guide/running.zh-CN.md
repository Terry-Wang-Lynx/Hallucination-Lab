# 运行与批处理

用 `hl check` 预检配置，用 `hl run` 运行单个或一批任务，用 `--resume` 续跑未完成的任务，用 `hl status` 只读查看实时进度或历史状态。

## 运行前预检

```bash
hl check my-run.toml
```

**AI 提示词 · 仅检查配置**

```text
在仓库根目录激活 .venv 并执行 `hl check my-run.toml`。回报计划动作、实际输入路径、计划后端、步数、输出目录和就绪提示；不要启动计算，也不要把检查结果报成运行完成。
```

`hl check` 为只读命令，会显示以下四种计划动作之一：

| 计划动作 | 含义 |
| --- | --- |
| `run` | 在新的 `runs/<name>`（或自动编号）目录中启动新运行。 |
| `resume` | 配合 `--resume`，从最近一次已校验的快照继续（`Resume from step <k>`）。 |
| `restart` | 配合 `--resume`，上次中断前尚未保存快照，将在同一目录内开始新尝试。 |
| `skip` | 配合 `--resume`，匹配到的运行已处于 `COMPLETED` 状态。若文件不全，按原参数加 `--resume` 补写，无需重算。 |

新任务仅在 `hl check` 最后一行以 `Native available` 或 `Native and Balanced CUDA available` 开头时就绪。缺少 GPU 或模型权重时，`hl check` 仍可校验配置并以退出码 `0` 返回 `Static checks only` 等提示。条件不足时 `hl run` 会在启动前退出。

## 运行单个任务

```bash
hl run my-run.toml
```

<details>
<summary>AI 提示词 · 检查并运行单个任务</summary>

```text
在 Hallucination Lab 仓库根目录激活 .venv。
先执行 `hl check my-run.toml`。仅当最后一行以 `Native available` 或
`Native and Balanced CUDA available` 开头时再运行 `hl run my-run.toml` 并等待结束。
出现 `Static checks only` 等其他提示时停止并汇报，不要运行。
按终端打印的实际输出目录核对 report.md 和 sequences.fasta 是否存在，
回报最终状态、实际后端和两个文件路径。保留已有运行目录。若失败，回报状态和错误。
```

</details>

首次运行会写入 `runs/<name>/`。不带 `--resume` 重复运行同一文件不会覆盖旧目录，而是自动编号为 `runs/<name>-1/`、`runs/<name>-2/`，并在启动前打印实际的 `Output` 路径。需要区分不同实验时，建议各自使用不同的 `name`。

## 选择计算后端

默认（`--backend auto`）在配置和本机环境支持时选择 `cuda`（`balanced_cuda`），否则自动使用 `native`（JAX）。可用 `--backend`（或在 TOML 中写 `backend`）固定后端：

| 选项 | 行为 |
| --- | --- |
| `auto` | 默认。环境和配置支持时选 `cuda`，否则选 `native`。 |
| `native` | 固定使用参考 Native JAX 路径。 |
| `cuda` | 固定使用 `balanced_cuda`。不兼容或未安装时在 `hl check` / 启动前报错，不静默回退。 |

底层后端名（`balanced_cuda`、`balanced_jax`、`fast`）也受支持，详见[参数参考](../reference/parameters.zh-CN.md)和 [CUDA 配置](../../cuda/README.zh-CN.md)。

```bash
hl run my-run.toml --backend native
```

**AI 提示词 · 指定 Native 后端运行**

```text
在仓库根目录激活 .venv 并执行 `hl run my-run.toml --backend native`。等待运行结束，回报最终状态、实际后端以及 report.md 和 sequences.fasta 的路径，保留已有运行结果。
```

## 顺序运行多个任务（批处理）

给 `hl run` 传入多个 TOML 文件，即可在一张 GPU 上按顺序运行。

```bash
hl run trial-a.toml trial-b.toml
```

<details>
<summary>AI 提示词 · 顺序运行一批任务</summary>

```text
在 Hallucination Lab 仓库根目录激活 .venv。
先核对每个目标 TOML 文件是否存在并通过 `hl check`（缺少文件或配置时再问我，不得覆盖旧结果）。
然后按顺序执行整批任务，例如：
hl run trial-a.toml trial-b.toml
等待整批结束，读取终端打印的 batch_summary.json，汇总批次总状态及每项任务的状态、
输出目录、报告路径和失败原因。
```

</details>

- 每项任务各自写入 `runs/<name>/`（同名自动编号）。
- 批次汇总实时写入 `runs/batch/batch_summary.json`（后续批次自动编号为 `runs/batch-1/`、`runs/batch-2/`，启动时会打印 `Batch summary ...`）。
- **单项或写盘错误**：独立记录错误并保留已完成或部分结果状态，继续执行后续任务，批次总状态为 `COMPLETED_WITH_FAILURES`，退出码为 `1`。
- **中断（`Ctrl-C` / 信号）**：尽量为当前任务保存快照并立即停止批次，状态为 `INTERRUPTED`（退出码 `130`），未开始的任务保持 `NOT_STARTED`。
- **提前停止**：批次以 `STOPPED`（退出码 `1`）结束。

## 续跑未完成的任务

续跑前先预览匹配结果：

```bash
hl check my-run.toml --resume
```

确认后按实际情况选一条运行。

自动匹配单个任务目录：

```bash
hl run my-run.toml --resume
```

多个目录匹配时显式指定目录：

```bash
hl run my-run.toml --resume runs/my-run-1
```

按顺序续跑整批任务：

```bash
hl run --resume trial-a.toml trial-b.toml
```

<details>
<summary>AI 提示词 · 预览并续跑任务</summary>

```text
在 Hallucination Lab 仓库根目录激活 .venv。
先对目标文件执行 `hl check`（加 `--resume` 或 `--resume DIR`）。
确认匹配目录和计划动作。
若动作为 `skip`，对该目录运行 `hl status`，核对列出的 `report.md` 和
`sequences.fasta` 路径与本次目录中的实际文件是否相符。
若我仅要求查询，任何动作都只报告现状后停止。
否则一次只执行匹配的那一项操作。
动作为 `skip` 时，只有 `hl status` 列出的两项路径与实际文件相符才报告结果并停止。
未列出路径或文件不全时，用相同 `--resume` 或 `--resume DIR` 参数运行 `hl run` 补写，无需重算。
动作为 `resume` 或 `restart` 时，用相同 `--resume` 或 `--resume DIR` 参数运行 `hl run`。
运行结束后报告最终状态、步数进度和核实后的文件路径。
```

</details>

- 续跑会核对任务类型、名称、后端、源 TOML 路径以及配置和输入摘要。修改输入或设置后不再匹配，避免混用不一致的运行。
- 遇到 `skip` 时，对照 `hl status` 核对本次目录的 `report.md` 和 `sequences.fasta`。若计算已完成但文件不全，按原参数加 `--resume` 补写，无需重算。
- 同名自动编号目录有多个匹配时，需用 `--resume runs/<name>-1` 指定目录。
- 批量续跑时不跟目录参数，也不要重复列出同一个 TOML 文件：已完成的任务自动跳过，未完成或失败的任务在原目录续跑或重跑，尚未开始的任务正常启动。批量续跑会生成新的 `runs/batch-N/batch_summary.json`，保留旧批次记录。

## 查询进度（`hl status`）

`hl status` 严格只读。任务运行中也可以随时执行，它会直接读取 `.internal/` 中已确认的记录，不加载模型也不占用 GPU。

```bash
hl status runs/my-run
hl status runs/batch
```

**AI 提示词 · 只读查询进度**

```text
在仓库根目录激活 .venv，只读执行 `hl status runs/my-run`（或我指定的运行/批次目录）。对于 `hallucination-lab batch`，请直接查看 `batch_summary.json` 中的 `batch_status` 和 `tasks`。回报状态、步数进度、实际后端、活跃状态（Liveness）和错误信息，不要修改文件或重新提交任务。
```

查询单个目录时，`hl status` 会显示状态（`RUNNING`、`COMPLETED`、`INTERRUPTED`、`STOPPED`、`FAILED`）、后端信息、进度（`Step k/N`）、Final 与 Best 的步号和分数、已发布的结果路径以及 `Liveness`（`alive`、`ended`、`lost`、`unconfirmed`）。查询批次目录时，会显示批次状态并刷新正在运行的子任务进度。对于 `hallucination-lab batch`，请直接查看 `batch_summary.json` 中的 `batch_status` 和 `tasks`。

## 底层引擎批处理队列

如果需要使用 `hallucination-lab batch` 运行 `version = 1` 队列文件（`batch.toml`）、多种子展开（`--seeds`）、自定义扩展绑定（`--bind-loss`、`--bind-optimizer`）或在 Python 中通过 `ResidentRuntime` 复用缓存，见[引擎示例](../../examples/engine/README.zh-CN.md)、[命令行参考](../reference/cli.zh-CN.md)和 [Python API](../reference/api.zh-CN.md)。

---

[读懂结果](results.zh-CN.md) · [示例输出](report.zh-CN.md) · [常见问题](faq.zh-CN.md) · [命令行参考](../reference/cli.zh-CN.md)
