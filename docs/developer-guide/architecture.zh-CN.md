# 架构

内置任务会转换为带版本的配置和一组扩展绑定。引擎先评估初始序列，再逐步更新，每次更新后都对离散序列评分。读取器只读取已确认的记录，因此无需加载模型就能查看进度。

## 从文件到结果

路径相对 `src/hallucination_lab/`。两种入口共用引擎，各有自己的目录约定和返回类型。

| 阶段 | 模块 | 职责 |
| --- | --- | --- |
| 内置任务 | `commands.py`、`api/task.py`、`api/task_config.py`、`applications/` | 读取任务、规范输入、选择后端并绑定应用默认实现。 |
| 引擎请求 | `cli.py`、`api/operations.py` | 校验请求并分派九种操作之一。 |
| 准备 | `config/`、`api/inputs.py`、`api/extensions.py` | 解析路径和默认值、核对标识符并构建调度计划。 |
| 前向计算 | `engine/features.py`、`engine/representation.py`、`backends/` | 合并静态输入和本步特征，运行 AF3 主干和距离分布预测头。 |
| 更新 | `engine/loss.py`、`engine/backward.py`、`engine/multistate.py`、`engine/optimizer.py` | 计算损失与梯度，仅更新可编辑变量。 |
| 评估 | `engine/schedule.py`、`engine/loop.py`、`results/tracker.py` | 推进调度，对离散序列评分并比较结果。 |
| 持久化 | `runtime/lifecycle.py`、`storage/`、`results/run.py` | 保存每步记录、核验文件并发布[任务结果](../user-guide/results.zh-CN.md)。 |

保存到磁盘的 `Task` 在恢复时沿用原来的外层目录。`.internal/task.json` 指向 `.internal/` 下当前生效的运行。只有引擎启动新一轮运行后，指针才会更新。每轮引擎运行有独立目录，恢复时会继承上一轮已核验的历史前缀。

## 模型边界

AF3 参考实现来自 Google DeepMind 的 AlphaFold 3，版本为 `b2f3d45fbfcacc5183bd5345d15df93571b8437f`，出处见 `NOTICE`。引擎只加载主干和距离分布预测头的参数，省去扩散头与置信度头。距离分布输出不含三维坐标。张量形状、特征通道、掩码和梯度见[数学定义](math.zh-CN.md)。

| 实现 | 执行方式 |
| --- | --- |
| `native` | JAX/XLA 参考实现。主干默认使用 BF16，权重保留 BF16/FP32 混合存储。 |
| `balanced_jax` | JAX/XLA 加速实现。缓存静态输入，重新计算 MSA 与模板的中间量。 |
| `balanced_cuda` | 引擎默认实现。前几轮循环使用 FP16/BF16，最后一轮前向和反向计算使用 TF32。变量、损失和默认优化器使用 FP32。 |
| `fast` | 前几轮循环使用 FP8，最后一轮默认使用 BF16。 |

两种 CUDA 实现都用 `libhl_af3_trunk_r10.so` 计算前几轮，用 `libhl_af3_grad_r10.so` 计算最后一轮。`recycle_count = 0` 时只执行最后一轮。`model.cuda_grad_precision` 同时控制这一轮的前向和反向精度。参见 [CUDA 配置](../../cuda/README.zh-CN.md)和[参数参考](../reference/parameters.zh-CN.md)。

## 计划后端与实际后端

任务层的 `backend="auto"` 在默认 CUDA 实现不兼容或不可用时可以改选 `native`。显式指定 CUDA 遇到同样的问题会在检查时报错。底层引擎仅根据配置预览后端，在检查本机 CUDA 库之前就可能报告需要回退到 JAX。

与 CUDA 不兼容的情况包括 `num_msa > 1024`、`return_aux_embeddings = true`、存在前置循环且要求全程求导，或存在前置循环且 `num_msa > 1` 并按 `af3` 模式逐轮采样。具体判断见 `contracts/env.py`。

| 证据 | 查看位置 |
| --- | --- |
| 任务预览与执行 | `task.check()["execution_preview"]` 及返回结果中的 `RunResult.actual_backend`、`actual_implementation` 和 `fallback_reason` |
| 引擎预览 | `payload.execution_preview` 或 `payload.batch_preview.backend_plan.tasks[task_id]` |
| 引擎执行 | `revisions/manifest_*.json` 中的 `provenance.fast_cuda_execution` 和 `provenance.model.effective_kernel_policy` 记录生效策略、回退与可用的库文件摘要。若有执行统计，导出的 Markdown 报告也会列出。 |

## 模块边界

- `contracts/` 和 `engine/alphabet.py` 使用标准库，`contracts/` 内部保持单向依赖。公开名称按需加载，导入配置、存储或报告代码不会启动加速器。
- `engine/` 依赖契约和引擎内部模块。`backends/` 也可以依赖引擎。两者都不导入命令层、API、运行时、存储、结果或应用模块。
- 各项任务的专用损失放在 `applications/` 或显式扩展中。配置文件只保存数据。[Python API](../reference/api.zh-CN.md) 在调用时绑定可执行代码。
