# 读懂结果

打开输出目录中的 **`report.md`**（例如 `runs/demo-denovo/`）。先看标题下方的运行状态，再对照 **Final**/**Best** 对照表和内嵌的 `history.svg` 分数图（无评估记录时没有图），然后查看序列。

**AI 提示词 · 只读汇总结果**

```text
只读运行 `hl status <目录> --json`，汇报状态和进度。
若是批次，按 `tasks` 逐项汇报。对已有报告的任务再查询其 `output_dir`，核对 `attempt` 与批次记录一致。
仅在本轮返回 `report_path` 和 `sequences_path` 时读取对应文件，比较 Final 和 Best 的步号、分数及序列。
```

## Final 和 Best

| 记录 | 含义 |
| --- | --- |
| **Final** | 最后一个已完成步骤的结果。 |
| **Best** | 评分最优的一步（常规任务取最低分，分数并列时取最早的一步）。 |

两组结果可能完全相同。多链任务中，每组都包含同一步的完整链组；多态任务（`sbp`）会为各链标注对应状态（`apo` 或 `holo`）。**Best** 表示本次运行内部的相对排名。

[查看输出示例](report.zh-CN.md)

## 该打开哪个文件？

| 目标 | 文件 |
| --- | --- |
| 查看完成情况、**Final** 与 **Best** 对照表及分数图 | `report.md` |
| 单独查看评分变化图（无评估记录时不生成） | `history.svg` |
| 取出候选序列用于后续分析 | `sequences.fasta` |
| 在脚本中读取结构化结果 | `summary.json` |
| 查看逐步评分与序列数据 | `history.json` |
| 核对或复用本次生效配置 | `resolved.toml` |

## 未完整结束的运行与批处理

用 `hl status runs/<name>` 查看进度。续跑时，目录里可能还留着上一轮报告。加上 `--json`，等 `report_path` 和 `sequences_path` 都有值时再读取本轮文件。提前停止的报告只展示已完成的评估。

用 `hl status runs/batch` 查看每项任务的状态。部分任务失败时，其他已完成的结果仍可使用。

<details>
<summary>技术细节与导出</summary>

- **实际后端**：`report.md` 状态行和 `summary.json` 会记录实际执行的后端（及可能的回退原因），与 `hl check` 显示的计划后端分开记录。
- **运行状态文件**：每个保存目录内包含 `task.json`（任务身份摘要与 `run_id`）、`.lock`（活跃进程锁，供 `liveness` 检测）、`checkpoint.npz`（未完成时的最近可恢复快照，完成后自动删除）以及可选的 `distograms-<step>.npz`（当 `run.retain_distograms = true`）。如需查询或续跑，请保留 `task.json` 和 `checkpoint.npz`。
- **评分定义与独立导出**：评分与排序公式见[数学定义](../developer-guide/math.zh-CN.md)；要将已完成运行导出到独立新目录，见 [Python API](../reference/api.zh-CN.md) 中的 `RunResult.export(directory)`。

</details>

---

[输出示例](report.zh-CN.md) · [运行与批处理](running.zh-CN.md) · [常见问题](faq.zh-CN.md)
