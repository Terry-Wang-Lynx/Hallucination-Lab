# 命令行

七项内置任务使用 `hl`。需要底层引擎请求与 JSON 回执时使用 `hallucination-lab`。两套命令的选项、输出目录和退出码各不相同。

## 内置任务 · `hl`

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
| `hl run FILE [FILE ...]` | 每项任务执行前都会检查。多个文件按顺序运行，另在当前目录的 `runs/` 下写入批次摘要。 |
| `hl status DIR` | 读取单个任务的保存目录，或 `hl run` 生成的批次目录（`batch_summary.json`）。批次查看在可用时显示子任务 `liveness`。加 `--json` 输出结构化结果（单次运行含 `status`、`liveness` 及路径/记录。批次含 `status` 和 `tasks`）。 |

任务键为 `denovo`、`binder`、`vhh`、`ligand_binder`、`pocket`、`multichain` 和 `sbp`。`init` 的输入模式三选一，可用 `--example`、`--custom` 或仅限从头设计的 `--length N`。省略模式会出现交互提示，直接回车选择示例。自定义文件路径相对输出 TOML 解析。详见[输入说明](../user-guide/inputs.zh-CN.md)。

### `check` 与 `run` 的共用选项

- `--backend NAME` 在本次调用中覆盖文件设置。任务层默认为 `auto`，还可选 `native`、`cuda`（`balanced_cuda` 的别名）、`balanced_cuda`、`balanced_jax` 和 `fast`。详见[后端选择](../developer-guide/architecture.zh-CN.md)。
- `--resume` 查找匹配的运行。单项任务可用 `--resume DIR` 指定目录。预览会区分全新运行 `run`、跳过已完成任务 `skip`、从快照恢复 `resume` 和无快照时重新开始 `restart`。若计算已完成但文件不全，按原参数加 `--resume` 补写，无需重算。
- 多文件恢复拒绝重复路径。之前尚未开始的任务可以从头运行。普通失败后会继续处理后续任务，停止或中断则结束队列。详见[运行与恢复](../user-guide/running.zh-CN.md)。

### `hl` 的 `--json` 输出与退出码

默认输出适合在终端阅读。脚本可加 `--json`，从标准输出读取一个 JSON 对象。

- `hl doctor --json` 返回环境状态 `status` 和可用后端。
- `hl check FILE --json` 校验通过后返回 `ready`。若为 `false`，查看 `message`。
- `hl status DIR --json` 返回任务的 `status`，批次中每项的状态见 `tasks`。若 `liveness` 为 `null`，表示暂无进程信息。 续跑时可通过 `attempt` 核对运行轮次。

命令报错时读取 `error.message`。参数格式错误时，帮助信息写入标准错误，退出码为 `2`。

| 退出码 | 含义 |
| --- | --- |
| `0` | 命令正常返回。`hl doctor` 仍可能返回 `status: "Check only"`，`hl check` 可能返回 `ready: false`（查看 `message`），`hl status` 也可能读到 `FAILED`、`STOPPED`、`INTERRUPTED`、`COMPLETED_WITH_FAILURES` 或 `liveness: "lost"`。 |
| `1` | `hl doctor` 返回 `Missing`、命令或校验出错、任务停止，或 `hl run` 中存在失败任务。 |
| `2` | 参数解析错误。 |
| `130` | 中断。 |

## 引擎接口 · `hallucination-lab`

`python -m hallucination_lab` 调用同一底层命令行。下表列出可执行文件之后的主要参数。`--run-dir` 接收引擎运行目录。任务外层目录由 `hl status` 读取。

| 操作 | 主要参数 | 效果 |
| --- | --- | --- |
| `check` | `--operation OP` 和其余八项操作之一的参数 | 只读校验，不运行模型前向计算。 |
| `score` | `--config FILE` 加 `--candidate FILE` 或可重复的 `--var-seq VAR=SEQ` | 为离散候选评分，不创建运行目录或 Final、Best。 |
| `run` | `--config FILE --output DIR` | 新建引擎运行目录。 |
| `status` | `--run-dir DIR` | 读取状态、清单摘要、已登记文件和控制请求。 |
| `checkpoint` | `--run-dir DIR` | 为正在运行的任务提交快照请求。 |
| `stop` | `--run-dir DIR` | 请求平稳停止，或读取已结束的运行状态。 |
| `resume` | `--output NEW` 加 `--snapshot REF` 或 `--run-dir DIR --snapshot-id ID` | 校验快照并恢复到新目录。 |
| `export` | `--run-dir DIR --output NEW [--format FORMAT]` | 核验后默认导出 JSON。`markdown` 会另写 `report.md`。 |
| `batch` | 新队列用 `--output DIR` 加 `--batch-config FILE` 或 `--config FILE --seeds S1,S2` | 在一个 GPU 进程中顺序执行队列。 |

### 引擎选项

`run`、`score` 和 `batch` 可重复指定 `--set KEY=TOML_VALUE`。`--precision`、`--implementation`、`--execution-mode`、`--cuda-grad-precision` 依次对应 `precision.tier`、`model.implementation`、`model.execution_mode`、`model.cuda_grad_precision`。可选值见[参数参考](parameters.zh-CN.md)。仅通过批次清单恢复时不能覆盖计算设置。

调用时用 `--loss-impl`、`--eval-loss-impl` 或 `--optimizer-impl` 绑定可导入的 `package.module:factory`。`score` 仅接受两个损失选项。恢复时重新提供原有绑定。[引擎示例](../../examples/engine/README.zh-CN.md)展示了配置与扩展的对应关系。

### 回执与退出码

底层命令以 `0` 正常返回时向标准输出写入一份 JSON `Receipt`，日志发往标准错误。退出码为 `1` 到 `5` 时标准输出为空，错误回执写入标准错误。帮助与版本信息例外，以纯文本写入标准错误，退出码为 `0`。

| 退出码 | 类别 | 常见原因 |
| --- | --- | --- |
| `0` | `DONE` 或 `ACCEPTED` | 分别检查 `request_status`、`run_status` 和批次的 `payload.batch_status`。 |
| `1` | `INTERNAL` | 意外的内部错误。 |
| `2` | `USAGE`、`CONFIG` | 参数、TOML 语法、配置版本、类型或精度错误。 |
| `3` | `READ`、`DESTINATION` | 输入不可读、目标目录不可用或队列冲突。 |
| `4` | `CONTRACT`、`INTEGRITY` | 扩展不兼容，或快照、清单未通过校验。 |
| `5` | `EXECUTION` | 运行时错误、非有限值或信号中断。 |

校验顺序为 `USAGE → READ → CONFIG → CONTRACT → INTEGRITY → DESTINATION → EXECUTION`。同一阶段内按字段路径排列错误。

### 快照与导出

普通引擎 `run` 不会自动写快照。`ACCEPTED` 表示请求已排队。用 `status` 查看 `payload.control_requests` 和 `payload.snapshots` 确认结果。重复待办请求共用控制编号，各自有独立请求编号。快照请求先于停止请求处理。如果运行提前结束，待办请求可能变为 `REJECTED`。对已结束的运行请求快照会报 `CONTRACT`。

一次评估完成后，已确认的 `snapshots/snap_XXXXXX/` 保存变量、优化器、调度、随机状态、离散决策和快照元数据。恢复时会核对原代码、后端、精度及扩展的兼容性，复制截至该步的历史，并保持原目录不变。

导出时核对文件摘要和排序。可导出的运行包括已完成的运行，以及已停止且有可导出结果的运行。在首条结果保存前停止会使 Final 和 Best 均为空。导出包包含 `export_manifest.json`、`summary.json`、`resolved_config.json`、`history.json`、`distograms/*.npz` 和可选的 Markdown 报告。

### 引擎队列选项

| 选项 | 行为 |
| --- | --- |
| `--resume-mode MODE` | `fresh` 新建队列。`auto` 和 `skip_completed` 沿用原输出目录，需提供原有绑定。只有 `auto` 可以从已确认的快照恢复。 |
| `--continue-on-error BOOL` | 默认为 `true`。设为 `false` 时，首个失败任务会结束整个批次。 |
| `--retry-failed BOOL` | 默认为 `false`。设为 `true` 时，恢复阶段会重试符合条件的失败任务。 |

对于 `hallucination-lab batch`，请直接查看 `batch_summary.json` 中的 `batch_status` 和 `tasks`。队列字段、重试上限和部分失败处理见 [Python 参考中的引擎批次](api.zh-CN.md)。
