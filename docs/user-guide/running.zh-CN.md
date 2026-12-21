# 运行与批处理

用 `hl check` 预检配置，用 `hl run` 运行单个或一批任务，用 `--resume` 续跑未完成的任务，用 `hl status` 只读查看实时进度或历史状态。

## 运行前预检

```bash
hl check my-run.toml
```

**AI 提示词 · 仅检查配置**

```text
在仓库根目录激活 .venv 并执行 `hl check my-run.toml --json`。回报 `action`、`inputs`、`backend`、`total_steps`、`output_dir`、`ready` 和 `message`。不要启动计算，也不要把检查报成运行完成。
```

`hl check` 为只读命令，会显示以下四种计划动作之一：

| 计划动作 | 含义 |
| --- | --- |
| `run` | 在新的 `runs/<name>`（或自动编号）目录中启动新运行。 |
| `resume` | 配合 `--resume`，从最近一次已校验的快照继续（`Resume from step <k>`）。 |
| `restart` | 配合 `--resume`，上次中断前尚未保存快照，将在同一目录内开始新尝试。 |
| `skip` | 配合 `--resume`，匹配到的运行已处于 `COMPLETED` 状态。若缺少报告或 FASTA 文件，按原参数加 `--resume` 补写，无需重算。 |

缺少 GPU 或模型权重时，`hl check` 仍会校验配置并以退出码 `0` 返回。运行前请确认任务就绪——脚本或助手可执行 `hl check my-run.toml --json`，检查 `ready` 为 `true`（未就绪时查看 `message`）。条件不足时 `hl run` 会在启动前退出。

## 运行单个任务

```bash
hl run my-run.toml
```

<details>
<summary>AI 提示词 · 检查并运行单个任务</summary>

```text
在 Hallucination Lab 仓库根目录激活 .venv。
先执行 `hl check my-run.toml --json`。仅当 `ready` 为 true 时再运行
`hl run my-run.toml`。
若校验报错，报告 `error.message` 并停止。若 `ready` 为 false，报告 `message` 并停止。
等待完成，按终端打印的实际输出目录核对 report.md 和 sequences.fasta，回报最终状态、
实际后端和两个文件路径，保留已有目录。若失败，回报状态和错误。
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

给 `hl run` 传入多个 TOML 文件，即可在一张 GPU 上按顺序运行。`hl run` 会自动在整批任务间共用一个 `ResidentRuntime`，复用兼容的模型权重、CUDA 运行时与编译缓存。

```bash
hl run trial-a.toml trial-b.toml
```

<details>
<summary>AI 提示词 · 顺序运行一批任务</summary>

```text
在 Hallucination Lab 仓库根目录激活 .venv。
逐个用 `hl check <文件> --json` 校验目标 TOML，缺文件或配置再问我。
遇到校验错误或任务未就绪时停止，分别报告 `error.message` 或 `message`。
全部就绪后按顺序运行（如 `hl run trial-a.toml trial-b.toml`）。
结束后执行 `hl status <批次目录> --json`，汇总批次 `status` 及 `tasks` 中每项的
`status`、可用时的 `liveness`、`output_dir`、`report_path` 和 `error`。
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
先执行 `hl check <文件> --resume --json`（或 `--resume DIR --json`），确认
`output_dir`、`action`、`ready` 和 `message`。
若 `action` 为 `skip`，对该目录运行 `hl status <目录> --json`，核对 `report_path` 和
`sequences_path` 与实际文件是否相符。
若我仅要求查询，报告现状后停止。否则：`skip` 且报告和 FASTA 文件齐全时直接报告停止，缺少报告或 FASTA 文件时用相同
`--resume` 参数运行 `hl run` 补写（无需重算）。`resume` 或 `restart` 仅在 `ready` 为
true 时用相同 `--resume` 参数运行 `hl run`（否则汇报 `message` 并停止）。结束后报告最终状态、
步数进度和核实后的文件路径。
```

</details>

- 续跑根据 `task.json` 中的身份摘要核对任务类型、名称、后端、生效配置、输入、权重以及可恢复扩展引用。修改输入或设置后不再匹配，避免混用不一致的运行。
- 遇到 `skip` 时，对照 `hl status` 核对本次目录的 `report.md` 和 `sequences.fasta`。若计算已完成但缺少报告或 FASTA 文件，按原参数加 `--resume` 补写，无需重算。
- 同名自动编号目录有多个匹配时，需用 `--resume runs/<name>-1` 指定目录。
- 批量续跑时省略目录参数，每个任务文件只列一次。系统会跨批次查找匹配的运行。已完成的直接复用，未完成的在原目录续跑或重跑，找不到匹配记录的才新建运行。批量续跑会生成新的 `runs/batch-N/batch_summary.json`，保留旧批次记录。

## 查询进度（`hl status`）

`hl status` 严格只读。任务运行中也可以随时执行，它会直接读取运行目录中的 `summary.json`、`history.json` 和 `.lock`（批次目录读取 `batch_summary.json`），不加载模型也不占用 GPU。

```bash
hl status runs/my-run
hl status runs/batch
```

**AI 提示词 · 只读查询进度**

```text
在仓库根目录激活 .venv，只读执行 `hl status runs/my-run --json`（或我指定的运行/批次目录）。回报 `status`、`liveness`（或 `tasks` 各项）、步数进度、实际后端和错误信息，不要修改文件或重新提交。
```

查询单个目录时，`hl status` 会显示状态（`RUNNING`、`COMPLETED`、`INTERRUPTED`、`STOPPED`、`FAILED`）、后端信息、进度（`Step k/N`）、Final 与 Best 的步号和分数以及已发布的结果路径。仅当 `status` 为 `RUNNING` 时会显示 `Liveness`（写入进程仍持有 `.lock` 为 `alive`，进程异常退出为 `dead`；结束后省略，JSON 中为 `null`）。查询 `hl run` 批次目录时，会显示批次状态、刷新正在运行的子任务，并在可用时显示子任务 `Liveness`。在 `hl status` 后加 `--json` 可输出结构化结果（`status`、`liveness` 或批次 `tasks` 项）。

## Python 批处理与运行时复用

如需在 Python 中配合自定义损失、优化器或 `ExtensionRef` 顺序运行多个任务并复用权重、CUDA 运行时与编译缓存，可将 `runtime=ResidentRuntime()` 传给 `task.run()` 或 `task.score()`。如需在 Python 中向运行中的目录请求保存快照或平稳停止，请使用 `hl.checkpoint(path)` 和 `hl.stop(path)`。详见 [Python API](../reference/api.zh-CN.md)和[引擎示例](../../examples/engine/README.zh-CN.md)。

---

[读懂结果](results.zh-CN.md) · [示例输出](report.zh-CN.md) · [常见问题](faq.zh-CN.md) · [命令行参考](../reference/cli.zh-CN.md)
