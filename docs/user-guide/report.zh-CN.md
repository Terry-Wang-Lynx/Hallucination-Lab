# 输出示例

[`examples/denovo/example.toml`](../../examples/denovo/example.toml) 的模拟输出示例。

**demo-denovo** · 已完成 · De novo Design · 第 100 / 100 步

| 记录 | 步号 | 评分 | FASTA 记录 |
| --- | ---: | ---: | --- |
| **Final** | 100 | 0.42 | `final_A` |
| **Best** | 84 | 0.38 | `best_A` |

![100 步模拟评分变化曲线](../assets/example-history.svg)

本模拟报告中分数越低越好：**Best** 在第 84 步获得最低分，**Final** 是第 100 步的结果。

## `runs/demo-denovo/` 中的文件

- `report.md` — 运行状态、所用后端，以及 **Final** 和 **Best** 的评分与序列。
- `sequences.fasta` — 候选序列（`final_A` 和 `best_A`；多链任务按链列出，多态任务带状态前缀）。
- `summary.json` — 结构化结果、软件版本与后端记录。
- `history.json` — 全部 100 步的评分与序列历史。
- `resolved.toml` — 本次实际生效的完整配置。

先看 `report.md` 确认任务完成并对照 **Final** 与 **Best**，再从 `sequences.fasta` 取用候选序列。

**AI 提示词 · 只读查看真实报告**

```text
以只读方式打开 runs/demo-denovo/（或我指定的运行目录），读取 report.md 和 sequences.fasta。回报运行状态、Final 与 Best 的步号和分数，以及两条序列是否相同；不要修改文件或启动运行。
```

---

[读懂结果](results.zh-CN.md) · [快速开始](../getting-started/quickstart.zh-CN.md) · [运行与批处理](running.zh-CN.md)
