# 开发指南

七项内置任务与完整的 `version = 1` 引擎配置共用同一命令行工具（`hl`）和同一套 Python 接口（`Task`、`load`、`open_run`、`ExtensionRef`、`ResidentRuntime`）。

## 选择接口

| 目标 | 入口 | 返回内容 |
| --- | --- | --- |
| 检查任务文件、顺序批处理或查看已有运行 | [`hl` 命令](../reference/cli.zh-CN.md) | 便于阅读的计划、实时状态或 JSON 输出 |
| 在 Python 中接入任务、自定义损失、评分或导出 | [`hl.Task`、`hl.load`、`hl.open_run`](../reference/api.zh-CN.md) | 计划字典、`RunResult` 或 `StepRecord` |
| 直接编写完整 `version = 1` 引擎配置 | [引擎示例](../../examples/engine/README.zh-CN.md)和[配置字段](../reference/parameters.zh-CN.md) | 完整 TOML 文件或 `hl.Task("engine", ...)` 映射 |

## 从结果追到源码

- [架构](architecture.zh-CN.md)按执行顺序介绍输入、校验、模型计算和存储，并说明在哪里核实后端是否发生回退。
- [数学定义](math.zh-CN.md)解释张量各轴、距离分箱、梯度和 [Final 与 Best](../user-guide/results.zh-CN.md) 的排序规则。
- [贡献与测试](contributing.zh-CN.md)列出源码和测试的对应关系，以及在独立开发环境中验证改动的方法。

[全部文档](../README.zh-CN.md)
