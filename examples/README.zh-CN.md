# 选择设计任务

Hallucination Lab 通过 `hl` 命令提供七项内置设计任务。打开下方任意任务指南，即可运行随附的 `example.toml`，或替换为自己的输入。

| 设计任务 | 任务名 | 说明 |
| --- | --- | --- |
| [De novo Design](denovo/README.zh-CN.md) | `denovo` | 按指定长度从头设计单链蛋白，或对已有单链做整体或局部重设计。 |
| [Protein Binder Design](binder/README.zh-CN.md) | `binder` | 固定单链或多链靶蛋白，从头设计或重设计结合蛋白。 |
| [VHH Design](vhh/README.zh-CN.md) | `vhh` | 固定靶蛋白和纳米抗体框架区，重设计手工标注的 CDR 位点。 |
| [Ligand Binder Design](ligand_binder/README.zh-CN.md) | `ligand_binder` | 给定一个或多个固定小分子配体，从头设计或重设计结合蛋白，无需预先指定口袋。 |
| [Pocket Design](pocket/README.zh-CN.md) | `pocket` | 在已有蛋白骨架上改造原口袋或新建小分子结合口袋。 |
| [Multi-chain Design](multichain/README.zh-CN.md) | `multichain` | 指定需要相互作用的链对，联合设计多条蛋白链，支持可选对称性。 |
| [Multi-state Design](sbp/README.zh-CN.md) | `sbp` | 为溶质结合蛋白（SBP）设计同时兼顾开放态（`apo`）与配体结合态（`holo`）的序列。 |

> **AI 提示词** 根据我的目标和已有文件，推荐最合适的 Hallucination Lab 内置任务，说明对应 `example.toml` 的配置内容、所需输入并给出指南链接；只读分析，不创建文件也不启动运行。

需要自定义扩展、底层批量运行或 Python 内存接口时，见[引擎示例](engine/README.zh-CN.md)。

[快速开始](../docs/getting-started/quickstart.zh-CN.md) · [准备输入](../docs/user-guide/inputs.zh-CN.md) · [运行任务](../docs/user-guide/running.zh-CN.md) · [读取结果](../docs/user-guide/results.zh-CN.md) · [文档首页](../docs/README.zh-CN.md) · [English](README.md)
