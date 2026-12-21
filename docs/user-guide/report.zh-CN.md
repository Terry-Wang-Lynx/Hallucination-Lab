# 输出示例

[`examples/denovo/example.toml`](../../examples/denovo/example.toml) 的模拟输出示例。

**demo-denovo** · 已完成 · De novo Design · 第 100 / 100 步

| 记录 | 步号 | 评分 | FASTA 记录 |
| --- | ---: | ---: | --- |
| **Final** | 100 | 0.42 | `final_A` |
| **Best** | 84 | 0.38 | `best_A` |

![100 步模拟评分变化曲线](../assets/example-history.svg)

这个示例取最低分。第 84 步得分最低，为 0.38。第 100 步结束时，得分为 0.42。

## `runs/demo-denovo/` 中的文件

- `report.md` — 运行状态、所用后端、**Final**/**Best** 对照表、内嵌 `history.svg` 分数图（有评估记录时）、详细评分与序列。
- `history.svg` — 嵌入 `report.md` 的评分变化图（无评估记录时不生成）。
- `sequences.fasta` — 候选序列（`final_A` 和 `best_A`；多链任务按链列出，多态任务带状态前缀）。
- `summary.json` — 结构化结果、软件版本与后端记录。
- `history.json` — 全部 100 步的评分与序列历史。
- `resolved.toml` — 本次实际生效的完整配置。

先看 `report.md` 确认任务完成并对照 **Final** 与 **Best**，再从 `sequences.fasta` 取用候选序列。

**AI 提示词 · 只读查看真实报告**

```text
只读运行 `hl status runs/demo-denovo --json`。如果我给了输出目录，就改用那个目录。汇报 `status` 和 `actual_backend`。
仅当本轮返回 `report_path` 和 `sequences_path` 时读取这两个文件，对比 Final 和 Best 的步号、分数和序列。
```

---

[读懂结果](results.zh-CN.md) · [快速开始](../getting-started/quickstart.zh-CN.md) · [运行与批处理](running.zh-CN.md)
