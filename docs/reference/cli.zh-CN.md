# 命令行

`hl` 是 Hallucination Lab 唯一的命令行入口，`python -m hallucination_lab` 调用同一命令行。它既支持七项内置任务的简版 TOML，也直接支持完整的 `version = 1` 引擎 TOML 配置。

## 命令 · `hl`

```bash
hl --version
hl --help
hl init --help
```

**AI 提示词 · 查看已安装的命令**

```text
查看已安装的 `hl` 版本和可用命令，不创建文件。
```

| 命令 | 参数与行为 |
| --- | --- |
| `hl doctor` | 检查依赖、本地资源和 GPU 访问情况。`--model-path PATH` 指定要检查的权重。默认输出人类可读文本（`Ready`、`Check only` 或 `Missing`），加 `--json` 输出 JSON（`status`、`native`、`cuda`、`weights_path`、`message`）。 |
| `hl init` | 新建 TOML，不覆盖已有文件。省略 `--task KEY` 会显示任务菜单。`--name NAME` 默认为 `demo-KEY`，`-o FILE` 或 `--output FILE` 默认为 `NAME.toml`。 |
| `hl check FILE` | 预览一项任务，不创建结果文件。默认输出计划操作、后端、步数、输入路径、输出目录和提示，加 `--json` 输出结构化计划（含布尔值 `ready` 和 `message`）。 |
| `hl run FILE [FILE ...]` | 每项任务执行前都会检查。多个文件按顺序运行并自动共用一个 `ResidentRuntime`，另在当前目录的 `runs/` 下实时写入批次摘要。 |
| `hl status DIR` | 读取单个任务的保存目录（`summary.json`、`history.json`、`.lock`），或 `hl run` 生成的批次目录（`batch_summary.json`）。批次查看会刷新运行中的子任务并在可用时显示 `liveness`。加 `--json` 输出结构化结果（单次运行含 `status`、`liveness` 及路径/记录；批次含 `status` 和 `tasks`）。 |

任务键为 `denovo`、`binder`、`vhh`、`ligand_binder`、`pocket`、`multichain` 和 `sbp`。`init` 的输入模式三选一，可用 `--example`、`--custom` 或仅限从头设计的 `--length N`。省略模式会出现交互提示，直接回车选择示例。自定义文件路径相对输出 TOML 解析。详见[输入说明](../user-guide/inputs.zh-CN.md)。

### `check` 与 `run` 的共用选项

- `--backend NAME` 在本次调用中覆盖文件设置。如果只填了底层后端选项，切换前请移除冲突的 `compute_backend` 或 `cuda_grad_precision`。任务层默认为 `auto`，还可选 `native`、`cuda`（`balanced_cuda` 的别名）、`balanced_cuda`、`balanced_jax` 和 `fast`。详见[后端选择](../developer-guide/architecture.zh-CN.md)。
- `--resume` 根据 `task.json` 中的身份摘要查找匹配的运行。单项任务可用 `--resume DIR` 指定目录。预览会区分全新运行 `run`、跳过已完成任务 `skip`、从 `checkpoint.npz` 恢复 `resume` 和无快照时重新开始 `restart`。若计算已完成但缺少报告或 FASTA 文件，按原参数加 `--resume` 补写，无需重算。
- 不带目录参数的 `--resume` 可写在输入文件之前（例如 `hl run --resume a.toml b.toml`）。多文件恢复拒绝重复路径，也不能附带 `--resume DIR`。之前尚未开始的任务可以从头运行。普通失败后会继续处理后续任务（批次状态为 `COMPLETED_WITH_FAILURES`），停止或中断则结束队列。详见[运行与恢复](../user-guide/running.zh-CN.md)。

### `--json` 输出与退出码

`hl doctor`、`hl check` 和 `hl status` 均可加 `--json`，从标准输出读取一个 JSON 对象。

- `hl doctor --json` 返回环境状态 `status`、`native`、`cuda`、`weights_path` 和 `message`。
- `hl check FILE --json` 返回 `file`、`task`、`name`、`backend`、`output_dir`、`total_steps`、`inputs`、`execution_preview`、`resumable`、`action`、`attempt`、`resume_from_step`、`ready` 和 `message`。若 `ready` 为 `false`，查看 `message`。
- `hl status DIR --json` 返回任务或批次的 `status`。单次运行仅在 `status` 为 `"RUNNING"` 时返回 `liveness`（`"alive"` 或 `"dead"`），其余状态为 `null`。批次中每项的状态见 `tasks`，续跑时可通过 `attempt` 核对运行轮次。

带 `--json` 报错时读取 `error.message`（以及可能存在的 `error.code`、`error.phase`、`error.field`）。参数格式错误时，帮助信息写入标准错误，退出码为 `2`。

| 退出码 | 含义 |
| --- | --- |
| `0` | 命令正常返回。`hl doctor` 仍可能返回 `status: "Check only"`，`hl check` 可能返回 `ready: false`（查看 `message`），`hl status` 也可能读到 `FAILED`、`STOPPED`、`INTERRUPTED`、`COMPLETED_WITH_FAILURES` 或 `liveness: "dead"`。 |
| `1` | `hl doctor` 返回 `Missing`、命令或校验出错、任务停止，或 `hl run` 中存在失败任务。 |
| `2` | 参数解析错误。 |
| `130` | 中断。 |

## 完整 `version = 1` 配置与 Python 操作

`hl check` 和 `hl run` 也直接接收完整的 `version = 1` 引擎 TOML 文件。若省略 `task`，`hl` 会根据内置 `loss.id` 识别任务，否则按 `task = "engine"` 处理。完整配置字段见[参数参考](parameters.zh-CN.md)。

需要传入 Python 对象或操作运行目录的功能——绑定自定义损失或优化器（`loss`、`extra_loss`、`eval_loss`、`optimizer`）、对离散序列直接评分（`Task.score`）、导出已完成运行（`RunResult.export`）、请求保存快照（`hl.checkpoint`）或平稳停止运行（`hl.stop`）——均在 [Python API](api.zh-CN.md) 中提供。底层配置和扩展写法见[引擎示例](../../examples/engine/README.zh-CN.md)。
