# 架构

七项内置任务的简版配置和完整 `version = 1` 引擎配置经过同一条 `Task` 管线，转换为规范化配置与扩展绑定。引擎先评估初始离散序列，再逐步更新，每次更新后都对离散序列评分。结果读取器直接读取已保存的摘要与历史文件，因此无需加载模型即可查看进度。

## 从文件到结果

路径相对 `src/hallucination_lab/`。命令行（`hl`）与 Python 接口（`Task`、`load`、`open_run`）调用同一套公开实现。

| 阶段 | 模块 | 职责 |
| --- | --- | --- |
| 入口与任务 | `commands.py`、`wizard.py`、`environment.py`、`api/task.py`、`api/task_config.py`、`api/task_inputs.py`、`api/ligands.py`、`applications/` | 解析命令行参数、发现本机资源、规范简版任务输入、选择后端并绑定应用默认实现。 |
| 准备与绑定 | `config/`、`api/inputs.py`、`api/callbacks.py` | 解析路径与 `version = 1` 默认值、校验约束、构建调度计划并适配 Python 回调或 `ExtensionRef` 工厂。 |
| 前向计算 | `engine/features.py`、`engine/representation.py`、`backends/` | 合并静态输入与本步特征、管理共享 `ResidentRuntime` 资源，运行 AF3 主干和距离分布预测头。 |
| 更新 | `engine/loss.py`、`engine/backward.py`、`engine/multistate.py`、`engine/optimizer.py` | 计算损失与梯度，仅更新可编辑变量。 |
| 评估与循环 | `engine/schedule.py`、`engine/loop.py`、`contracts/selection.py` | 推进调度、对离散序列评分、在同次运行内复用固定种子评估并比较候选。 |
| 执行与持久化 | `runtime.py`、`storage.py`、`results.py`、`history_svg.py` | 管理运行锁、快照、控制标记、实时 `summary.json` 更新并发布[任务结果](../user-guide/results.zh-CN.md)。 |

保存到磁盘的 `Task` 直接写入运行目录（`runs/<name>/`，同名自动编号）。`task.json` 保存任务身份摘要和 `run_id`；`.lock` 在运行活跃期间持有独占文件锁；`checkpoint.npz` 保存最近一次可恢复状态（`COMPLETED` 后自动删除）；`.checkpoint` 与 `.stop` 用于传递外部控制请求（`hl.checkpoint`、`hl.stop`）；运行中实时更新 `summary.json`，尝试结束时由 `publish()` 写出 `report.md`、`history.svg`、`sequences.fasta`、`history.json` 和 `resolved.toml`。恢复时沿用同一运行目录，校验 `task.json` 并从 `checkpoint.npz` 恢复（若无快照则原地重新开始）。

## 模型边界

AF3 参考实现来自 Google DeepMind 的 AlphaFold 3，版本为 `b2f3d45fbfcacc5183bd5345d15df93571b8437f`，出处见 `NOTICE`。引擎只加载主干和距离分布预测头的参数，省去扩散头与置信度头。距离分布输出不含三维坐标。张量形状、特征通道、掩码和梯度见[数学定义](math.zh-CN.md)。

| 实现 | 执行方式 |
| --- | --- |
| `native` | JAX/XLA 参考实现。主干默认使用 BF16，权重保留 BF16/FP32 混合存储。 |
| `balanced_jax` | JAX/XLA 加速实现。缓存静态输入，重新计算 MSA 与模板的中间量。 |
| `balanced_cuda` | 默认 CUDA 实现（`backend="cuda"`）。前几轮循环使用 FP16/BF16，最后一轮前向和反向计算使用 TF32。变量、损失和默认优化器使用 FP32。 |
| `fast` | 前几轮循环使用 FP8，最后一轮默认使用 BF16。 |

两种 CUDA 实现都用 `libhl_af3_trunk_r10.so` 计算前几轮，用 `libhl_af3_grad_r10.so` 计算最后一轮。`recycle_count = 0` 时只执行最后一轮。`model.cuda_grad_precision` 同时控制这一轮的前向和反向精度。参见 [CUDA 配置](../../cuda/README.zh-CN.md)和[参数参考](../reference/parameters.zh-CN.md)。

## 计划后端与实际后端

任务准备阶段，`backend="auto"` 在默认 CUDA 实现与配置不兼容或本机未安装 CUDA 组件时自动改选 `native`。显式指定 CUDA（`cuda`、`balanced_cuda` 或 `fast`）遇到同样问题会在 `check` 时直接报错，不会静默回退。

与 CUDA 不兼容的配置包括 `num_msa > 1024`、`return_aux_embeddings = true`、存在前置循环且要求全程求导（`recycle_count > 0` 且 `recycle_grad_mode = "full"`），以及存在前置循环且 `num_msa > 1` 并按 `af3` 模式逐轮采样。具体判断见 `contracts/env.py`。

| 证据 | 查看位置 |
| --- | --- |
| 任务预览 | `hl check FILE --json` 或 `task.check()`（`backend` 与 `execution_preview` 中的 `requested_implementation`、`planned_backend`、`config_fallback_reason`） |
| 执行与保存结果 | `RunResult`（`actual_backend`、`actual_implementation`、`fallback_reason`）、`hl status DIR --json`、`summary.json` 以及 `report.md` 顶部状态行 |

## 模块边界

- `contracts/` 和 `engine/alphabet.py` 使用标准库，`contracts/` 内部保持单向依赖。`hallucination_lab` 顶层导入保持轻量，读取配置、存储或结果不会启动 JAX 或加速器。
- `engine/` 依赖 `contracts/` 和引擎内部模块。`backends/` 也可以依赖 `engine/`。两者都不导入 `commands.py`、`api/`、`runtime.py`、`storage.py`、`results.py` 或 `applications/`。
- 各项任务的专用损失放在 `applications/` 或显式扩展中。配置文件只保存数据，[Python API](../reference/api.zh-CN.md) 在调用时绑定可执行代码。
