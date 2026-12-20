# Agent 使用指南

根据当前请求，只读与这一步有关的文档。命令和字段以用户安装的版本为准。

| 用户想做什么 | 先读这里 | 应当说清楚 |
| --- | --- | --- |
| 安装或检查环境 | [安装与自检](docs/getting-started/install.zh-CN.md) | 当前环境、`hl doctor` 状态（`Ready`、`Check only` 或 `Missing`）、可用后端和仍缺项 |
| 选择任务 | [任务索引](examples/README.zh-CN.md) | 推荐的一项任务，以及还缺少哪些输入 |
| 准备输入 | 对应任务 README 与[任务配置](docs/user-guide/inputs.zh-CN.md) | 保存的配置文件路径、解析到的输入文件、缺项和预计输出目录 |
| 运行或续跑任务 | [运行任务](docs/user-guide/running.zh-CN.md) | `hl check` 就绪结果、终端打印的实际输出目录、最终状态及 `report.md`、`sequences.fasta` 路径 |
| 查看进度或结果 | [读懂结果](docs/user-guide/results.zh-CN.md) | 只读状态、实际后端、已有文件、Final 与 Best 步号及未完成项 |
| 开发或测试代码 | [开发指南](docs/developer-guide/README.zh-CN.md)与 [Python API](docs/reference/api.zh-CN.md) | 公开接口、模块边界与测试结果 |

## 如何执行

从用户的目标和已有文件开始，只问缺少的信息。已有 `.venv` 时先用 `hl doctor` 自检再决定是否重装。需要运行时，新建配置文件且不覆盖已有文件（未指定 `-o` 时 `hl init` 默认写入 `<name>.toml`），先用 `hl check` 确认就绪，再运行 `hl run`，并按终端打印的实际输出目录核对结果（同名重复运行会编号为 `runs/<name>-1/` 等）。

保留原始输入和已有结果。开发和测试产生的临时文件放在 `.tmp/`，模块边界与测试命令见[架构](docs/developer-guide/architecture.zh-CN.md)和[贡献与测试](docs/developer-guide/contributing.zh-CN.md)。

## 如何判断任务状态

不要把 `hl doctor` 或 `hl check` 当成已完成的运行。两者都是只读检查；`hl check` 即使未就绪也可能返回退出码 `0`，运行前务必读清提示信息。

状态查询和报告解读保持只读。用 `hl status <目录>` 查看单次运行和 `hl run` 批量运行：

- `RUNNING`：任务正在运行，结合显示的 `Liveness` 判断进程是否存活。
- `COMPLETED` 或 `skip`：只有 `hl status` 列出的 `report.md` 和 `sequences.fasta` 路径与本次目录实际文件相符才报告结果。未列出路径或文件不全时，按原参数加 `--resume` 或 `--resume DIR` 补写，无需重算。若用户仅要求查询，任何动作都只报告后停止。
- `STOPPED`、`INTERRUPTED`、`FAILED`：提前停止、中断或失败，先报告原因或错误，再列出已有记录。
- `hl run` 批量任务：逐项查看 `batch_summary.json`（批次状态可为 `RUNNING`、`COMPLETED`、`COMPLETED_WITH_FAILURES`、`STOPPED`、`INTERRUPTED`，子任务还可能为 `NOT_STARTED`、`CHECKED`），分开列出已完成和未完成的项。写盘错误会独立记录，总状态为 `COMPLETED_WITH_FAILURES`。
- 底层 `hallucination-lab` 命令：退出码 `0` 仅表示标准输出返回了一份 JSON `Receipt`，不代表任务全部成功；需检查 `request_status`、`run_status` 和 `payload.batch_status`（见[命令行参考](docs/reference/cli.zh-CN.md)）。对于 `hallucination-lab batch`，请直接查看 `batch_summary.json` 中的 `batch_status` 和 `tasks`。

给出已核实的文件路径和下一步操作，不输出密钥、权重内容和私有研究数据。
