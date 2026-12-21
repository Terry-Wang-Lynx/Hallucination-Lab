# Agent 使用指南

根据当前请求，只读与这一步有关的文档。命令和字段以用户安装的版本为准。

| 用户想做什么 | 先读这里 | 应当说清楚 |
| --- | --- | --- |
| 安装或检查环境 | [安装与自检](docs/getting-started/install.zh-CN.md) | 当前环境、`hl doctor --json` 的 `status`（`Ready`、`Check only` 或 `Missing`）、`native`/`cuda` 与 `message` |
| 选择任务 | [任务索引](examples/README.zh-CN.md) | 推荐的一项任务，以及还缺少哪些输入 |
| 准备输入 | 对应任务 README 与[任务配置](docs/user-guide/inputs.zh-CN.md) | 保存的配置文件路径、`inputs`、`backend`、`output_dir` 和缺项 |
| 运行或续跑任务 | [运行任务](docs/user-guide/running.zh-CN.md) | `hl check <文件> --json` 的 `ready` 与 `message`、终端打印的实际输出目录、最终 `status` 及 `report.md`、`sequences.fasta` 路径 |
| 查看进度或结果 | [读懂结果](docs/user-guide/results.zh-CN.md) | 只读 `status` 与 `liveness`、实际后端、已有文件、Final 与 Best 步号及未完成项 |
| 开发或测试代码 | [开发指南](docs/developer-guide/README.zh-CN.md)与 [Python API](docs/reference/api.zh-CN.md) | 公开接口、模块边界与测试结果 |

## 如何执行

先了解用户的目标和已有文件，只问缺少的信息。重装前用 `hl doctor --json` 检查当前环境。用 `hl init` 新建任务，保留原始输入和已有结果。开发和测试产生的临时文件放在 `.tmp/`。详见[架构](docs/developer-guide/architecture.zh-CN.md)和[贡献与测试](docs/developer-guide/contributing.zh-CN.md)。

## 用 `--json` 判断状态

请按[命令行参考](docs/reference/cli.zh-CN.md)读取结构化字段，区分检查通过与任务完成。

- 先用 `hl doctor --json` 查看 `status`、`native`、`cuda` 和 `message`。
- 运行前用 `hl check <文件> --json` 查看 `action` 和 `ready`。若 `ready` 为 `false`，报告 `message`。若校验报错，报告 `error.message`。
- 用 `hl status <目录> --json` 只读查询。若 `status` 为 `RUNNING`，结合 `liveness` 判断进程是否仍在运行。若已停止或失败，查看 `stop_reason` 和 `error`。
- 单次运行完成后，按 `report_path` 和 `sequences_path` 核对文件。若缺少文件，用户要求续跑时可用 `--resume` 补写。仅查询时保持只读。
- 批次需逐项查看 `tasks` 中的状态、`liveness` 和错误。区分未启动和已完成的任务。`liveness` 为 `null` 表示暂无进程信息。 读取文件前，对照单次查询和批次记录的 `attempt`，仅使用本轮返回的文件路径。
- 对于底层命令 `hallucination-lab`，从 JSON 回执中读取 `request_status`、`run_status` 和 `payload.batch_status`。底层批次直接查看 `batch_summary.json` 的 `batch_status` 和 `tasks`。

给出已核实的文件路径和下一步操作，不输出密钥、权重内容和私有研究数据。
