# 读懂结果

打开输出目录中的 **`report.md`**（例如 `runs/demo-denovo/`）。先看标题下方的运行状态，再对照 **Final**/**Best** 对照表和内嵌的 `history.svg` 分数图（无评估记录时没有图），然后查看序列。

**AI 提示词 · 只读汇总结果**

```text
对我指定的运行目录或批次目录只读运行 `hl status <目录> --json`，到每个任务的输出目录读取已有的 `report.md` 和 `sequences.fasta`。回报每个任务的 `status`、可用时的 `liveness`、文件路径、Final 与 Best 的步号和分数以及两条序列是否相同。不要修改文件或启动运行。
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

任务运行中尚未生成 `report.md`，可用 `hl status runs/<name>`（脚本或助手可加 `--json`）查看实时进度。若提前停止或中断，`report.md` 只包含已完成的步骤，尚无评估记录时不生成 `history.svg`。批量运行可运行 `hl status runs/batch`（或查看 `batch_summary.json`）。部分失败时，已完成的任务结果仍可正常使用。

<details>
<summary>底层详情与引擎导出</summary>

- **实际后端**：`report.md` 状态行和 `summary.json` 会记录实际执行的后端（及可能的回退原因），与 `hl check` 显示的计划后端分开记录。
- **内部状态**：运行目录内的隐藏文件夹 `.internal/` 供 `hl status` 和 `--resume` 读取与校验，如需查询或续跑请保留。
- **评分定义与引擎导出**：评分与排序公式见[数学定义](../developer-guide/math.zh-CN.md)；底层 `hallucination-lab export` 导出包见[命令行参考](../reference/cli.zh-CN.md)。

</details>

---

[输出示例](report.zh-CN.md) · [运行与批处理](running.zh-CN.md) · [常见问题](faq.zh-CN.md)
