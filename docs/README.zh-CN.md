# Hallucination Lab

基于 AlphaFold 3 距离分布的蛋白质序列设计工具；各指南附有可复制的 **AI 提示词**，供能操作终端的助手使用。

- **[安装与自检](getting-started/install.zh-CN.md)** — 配置共用环境，并用 `hl doctor` 验证就绪状态。
- **[快速开始](getting-started/quickstart.zh-CN.md)** — 预检并运行随附的 De novo Design 示例。
- **[输出示例](user-guide/report.zh-CN.md)** — 无需 GPU，预览模拟报告、Final、Best 和输出文件。
- **[准备输入](user-guide/inputs.zh-CN.md)** — 用 `hl init` 创建配置，并在运行前检查输入。
- **[开发指南](developer-guide/README.zh-CN.md)** — 使用 Python API、自定义损失函数或底层引擎。

## 设计任务

每份指南均含可运行示例、输入字段和输出说明。[如何选择任务？](../examples/README.zh-CN.md)

| 已有条件 | 设计目标 | 任务指南 |
| --- | --- | --- |
| 链长或已有序列 | 从头设计单链蛋白，或重设计已有序列。 | [De novo Design](../examples/denovo/README.zh-CN.md) |
| 蛋白靶点 | 为靶点设计新结合蛋白，或改造已有结合蛋白。 | [Protein Binder Design](../examples/binder/README.zh-CN.md) |
| 纳米抗体 | 保留框架，重设计选定的 CDR。 | [VHH Design](../examples/vhh/README.zh-CN.md) |
| 小分子 | 从头设计或重设计结合该小分子的蛋白质。 | [Ligand Binder Design](../examples/ligand_binder/README.zh-CN.md) |
| 已有蛋白骨架 | 在已有骨架上新建或改造小分子结合口袋。 | [Pocket Design](../examples/pocket/README.zh-CN.md) |
| 多条蛋白链 | 联合设计相互作用的多条链，支持对称性。 | [Multi-chain Design](../examples/multichain/README.zh-CN.md) |
| 溶质结合蛋白 | 同时面向开放态和配体结合闭合态设计同一序列。 | [Multi-state Design](../examples/sbp/README.zh-CN.md) |

## 运行与结果

- **[运行任务](user-guide/running.zh-CN.md)** — 后端选择、批量运行、续跑与状态查询。
- **[读取结果](user-guide/results.zh-CN.md)** — 输出文件、序列及 Final 与 Best 说明。
- **[常见问题](user-guide/faq.zh-CN.md)** — 环境、路径和常见报错排查。
- **[命令行参考](reference/cli.zh-CN.md)** — `hl` 与 `hallucination-lab` 命令、选项和退出码。

## 参考与开发

- **[Python API](reference/api.zh-CN.md)** — 加载任务、预检计划、内存运行和读取已有结果。
- **[参数参考](reference/parameters.zh-CN.md)** — 完整配置字段与默认值。
- **[架构](developer-guide/architecture.zh-CN.md)** — 执行流程、计算后端与模块边界。
- **[数学定义](developer-guide/math.zh-CN.md)** — 张量轴、距离分箱、梯度与排序规则。
- **[引擎示例](../examples/engine/README.zh-CN.md)** — 自定义损失、扩展与底层接口示例。
- **[CUDA 配置](../cuda/README.zh-CN.md)** — 可选原生 CUDA 编译与权重导出。
- **[参与开发](developer-guide/contributing.zh-CN.md)** — 开发环境与测试套件。
- **[Agent 指南](../AGENTS.zh-CN.md)** — AI 助手检查与运行任务的规则。
