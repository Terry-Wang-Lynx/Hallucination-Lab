# 开发指南

七项内置任务共用一套 Python 接口和命令行工具。底层引擎另有一套接口，管理带版本的配置、扩展、控制请求和导出。

## 选择接口

| 目标 | 入口 | 返回内容 |
| --- | --- | --- |
| 检查任务文件、查看已有运行 | [`hl` 命令](../reference/cli.zh-CN.md) | 便于阅读的计划或状态 |
| 将内置任务接入 Python | [`hl.Task`、`hl.load`、`hl.open_run`](../reference/api.zh-CN.md) | 计划字典或 `RunResult` |
| 直接使用底层引擎 | [引擎示例](../../examples/engine/README.zh-CN.md)和[配置字段](../reference/parameters.zh-CN.md) | 每个 `Request` 对应一份 `Receipt` 回执 |

Python 里有两个名称相近的入口。使用 `import hallucination_lab as hl` 后，`task.check()` 预览一项任务，`hl.check(request)` 则检查一项底层操作。[Python 参考](../reference/api.zh-CN.md)列出了两者的返回类型、回调和错误。

## 从结果追到源码

- [架构](architecture.zh-CN.md)按执行顺序介绍输入、校验、模型计算和存储，并说明在哪里核实后端是否发生回退。
- [数学定义](math.zh-CN.md)解释张量各轴、距离分箱、梯度和 [Final 与 Best](../user-guide/results.zh-CN.md) 的排序规则。
- [贡献与测试](contributing.zh-CN.md)列出源码和测试的对应关系，以及在独立开发环境中验证改动的方法。

[全部文档](../README.zh-CN.md)
