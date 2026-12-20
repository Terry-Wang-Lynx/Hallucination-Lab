# Python API

本页示例使用 `import hallucination_lab as hl`。内置任务使用 `Task` 和 `RunResult`。底层引擎接收 `Request`，返回 `Receipt`。请注意，`task.run()` 与 `hl.run(request)` 的参数不同。

## 预览任务

使用[快速上手](../getting-started/quickstart.zh-CN.md)中的 `examples/denovo/example.toml`，也可替换为自己的文件路径。

```python
import hallucination_lab as hl

task = hl.load("examples/denovo/example.toml")
plan = task.check()
print(plan["action"], plan["backend"], plan["output_dir"])
print(plan["ready"], plan["message"])
```

**AI 提示词 · 预览任务**

```text
用 Python 预览 `examples/denovo/example.toml`，报告是否就绪、计划后端和输出位置。不要启动运行。
```

| 调用 | 行为 |
| --- | --- |
| `hl.load(path)` | 读取一次 TOML。之后即使切换目录，输入仍相对原文件所在目录解析。文件中不能写 `base_dir`。完整引擎配置可通过已知内置 `loss.id` 识别任务。 |
| `hl.Task(task, name=None, *, base_dir=None, backend="auto", **options)` | 直接创建任务。名称默认为任务键，基准目录默认为构造时的工作目录。名称不可为空白，不可含路径分隔符或换行。 |
| `task.check(*, save=True, backend=None, resume=False, **kwargs)` | 返回计划字典，不加载权重或创建结果。可传入与执行时相同的回调。 |

计划包含 `task`、`name`、`inputs`、`total_steps`、`backend`、`execution_preview`、`ready`、`message`、`output_dir`、`attempt`、`resumable`、`action` 和 `resume_from_step`。若 `ready` 为假，请看 `message`。缺少执行依赖时，静态检查仍可能通过。预览不会占用输出目录。

## 执行任务

`task.run(*, save=True, backend=None, resume=False, loss=None, extra_loss=None, eval_loss=None, optimizer=None, adapter=None)` 会在执行前重新检查任务，返回 `RunResult`。下面沿用上方的任务对象。

```python
if not plan["ready"]:
    raise RuntimeError(plan["message"])
result = task.run()
print(result.status, result.run_dir)
```

**AI 提示词 · 执行已预览的任务**

```text
用 Python 加载 `examples/denovo/example.toml` 并检查是否就绪。若就绪，执行一次并报告状态和实际输出目录。出现错误时停止并报告。
```

- `save=True` 使用执行时工作目录下的 `runs/NAME`，同名时追加数字后缀。`save=False` 只在内存中保留结果，要求 `resume=False`。
- `backend=None` 沿用任务设置。传入名称可覆盖本次调用的后端。自带 `adapter` 须实现 `AF3AdapterProtocol`，由调用方管理生命周期。
- `resume=True` 会查找身份匹配的任务。可用字符串或 `Path` 指定一个保存目录。匹配依据包括来源路径、任务、名称、后端和身份摘要。恢复前先看 `action`，没有快照时可能从头开始。详见[恢复行为](../user-guide/running.zh-CN.md)。

## 读取保存的结果

`hl.open_run(path)` 从单个任务目录读取当前生效的运行。报告发布前也能读取进度。请替换为命令输出或 `result.run_dir` 中的实际目录。

```python
import hallucination_lab as hl

saved = hl.open_run("runs/demo-denovo")
print(saved.status, saved.step, saved.total_steps)
for role, record in (("Final", saved.final), ("Best", saved.best)):
    if record is not None:
        print(role, record.step, record.score, record.direction)
```

**AI 提示词 · 读取已保存的结果**

```text
用 `hl.open_run` 读取现有任务目录 `runs/demo-denovo`，报告状态和已有的 Final、Best 分数与步数。保持文件不变。
```

| `RunResult` 字段 | 读法 |
| --- | --- |
| `task`、`name`、`run_id`、`attempt`、`software_version`、`input_checksums` | 任务与本轮运行的身份、版本和输入来源。 |
| `status`、`liveness`、`error`、`stopped_early`、`stop_reason`、`resumable` | 状态、进程信息和诊断。实现支持恢复也可能还没有快照。 |
| `backend`、`actual_backend`、`actual_implementation`、`fallback_reason` | 计划后端和已有执行记录。 |
| `step`、`total_steps`、`history`、`opt_steps` | 初评前和初评完成后 `step` 都是零。查看 `history` 是否为空即可区分。`opt_steps` 记录每次更新的 `source_step`、`opt_loss` 和 `opt_terms`。 |
| `final`、`best` | 可能为空的 `StepRecord`。`history` 中每条记录含 `step`、`score`、`terms`、`direction`、`sequences`、`cache_hit`。单态序列以链名为键，多态以 `state:chain` 为键。 |
| `run_dir`、`report_path`、`sequences_path`、`summary_path`、`history_path`、`config_path` | 路径可能为 `None`。只有发布文件齐全且摘要与当前结果一致时，读取器才会返回发布文件的路径。 |

## 回调与扩展

`loss` 替换优化损失，`extra_loss` 向其中添加一项。两者都必须最小化，分项名不能重复。`eval_loss` 为离散序列评分并决定排名。未单独指定评估损失时，评分沿用优化损失，包括附加项。

| 接口 | 约定 |
| --- | --- |
| 损失回调 | 接收 `Step`，通过 `input.states`、`output`、`sequence` 按状态访问数据。`index` 和 `params` 供优化使用。返回实数标量或 `(scalar, {name: scalar})`。 |
| `LossProtocol` | 提供 `LossMetadata` 和 `compute(LossInput) → LossOutput`。标识、参数、方向与可比范围须符合配置。评估只使用离散输入和模型输出。 |
| 优化器对象 | 提供 `init(params)` 和 `step(params, grads, state) → (new_params, new_state)`。若自定义序列化，须同时提供 `serialize_state` 和 `deserialize_state`。完整的 `OptimizerProtocol` 还需声明 `OptimizerMetadata` 并支持状态序列化。 |

现场传入的回调和实例仅在本进程有效，保存的运行无法恢复。需要恢复的扩展应使用与配置匹配、可导入的 `hl.ExtensionRef("package.module:factory")`。工厂以关键字参数接收配置值。恢复时重新传入绑定。不要在静态配置或批次清单中写入实现路径。

## 引擎请求

`hl.Request(operation=..., inputs=..., config=..., overrides=...)` 默认使用版本 `1`，各映射默认为空。`inputs` 包括 `run_dir`、`output_dir`、`config_path` 等操作参数，检查请求还需 `target_operation`。单个配置可通过 `inputs["config_path"]` 或内联 `config` 二选一提供。`overrides` 优先级更高。九种操作的行为见[命令参考](cli.zh-CN.md)。

| 调用 | 可选关键字参数 |
| --- | --- |
| `hl.status(req)`、`hl.checkpoint(req)`、`hl.stop(req)`、`hl.export(req)` | 无 |
| `hl.score(req)` | `extensions`、`adapter` |
| `hl.run(req)`、`hl.resume(req)` | `extensions`、`adapter`、`on_run_started` |
| `hl.check(req)`、`hl.batch(req)` | `extensions`、`adapter`、`task_extensions`、`named_extensions`。批次另可传入 `on_task_event`。 |

`hl.execute(req, ...)` 按 `req.operation` 分派。`hl.ExtensionBindings(opt_loss=..., eval_loss=..., optimizer=...)` 负责绑定扩展。`hl.load_toml_config(path)` 返回解析后的映射和文件所在目录。`hl.resolve_config(config_path=...)` 返回 `ResolvedConfig`，包含 `raw`、`effective`、`sources`、`precision_policy` 和 `config_digest`。单个字段可查 `hl.CONFIG_SCHEMA` 或[参数参考](parameters.zh-CN.md)。

`Receipt` 含 `version`、`operation`、`request_id`、`run_id`、`request_status`、`run_status`，以及 `payload`、`error` 中有值的一项。捕获 `hl.HallucinationLabError` 后，可查看 `diagnostic` 和可能存在的 `receipt`。诊断包含错误码、阶段、字段、影响、消息和相关编号。`hl.receipt_to_dict` 与 `hl.diagnostic_to_dict` 将记录转为字典。任务输入错误也可能抛出 `ValueError` 等常规 Python 异常。

## 引擎批次

`hl.batch(req)` 和 `hallucination-lab batch` 都使用常驻运行时。多文件 `hl run` 有[自己的规则](../user-guide/running.zh-CN.md)。引擎队列复用兼容的权重、编译图和缓冲区。各任务的随机状态、优化器、调度、快照和输出相互独立。

| 队列字段 | 含义 |
| --- | --- |
| `version`、`defaults`、`tasks` | 版本 `1` 的 TOML 或 JSON 队列。加上种子后缀后，`task_id` 仍需匹配 `[A-Za-z0-9][A-Za-z0-9._-]{0,127}`。 |
| `config_path`、`base_dir`、`overrides` | 相对基准目录从队列文件所在目录解析。任务设置优先于默认值。请求覆盖项的相对路径按任务分别解析。 |
| `loss_ref`、`eval_loss_ref`、`optimizer_ref` | 用 `named_extensions` 绑定别名，或用 `task_extensions` 按任务绑定。命令行对应 `--bind-loss`、`--bind-eval-loss`、`--bind-optimizer`，值为 `ALIAS=MODULE:FACTORY`。 |
| `batch.continue_on_error` | 默认 `true`。部分失败时可能返回退出码 `0`、`request_status="DONE"`、`run_status="FAILED"` 和 `payload.batch_status="COMPLETED_WITH_FAILURES"`。设为假时遇到首个错误即停止。 |
| `batch.resume_mode` | 默认 `fresh`。`auto` 和 `skip_completed` 都核验并跳过已完成任务。只有 `auto` 从已确认的快照恢复停止或中断的任务。其他可执行任务会开启新一轮运行。 |
| `batch.retry_failed`、`batch.max_retries` | 默认 `false` 和 `0`。重试上限取值 `0` 到 `10`，开启重试且上限为零时允许重试一次。 |

每个批次目录只允许一个写入进程。`batch_manifest.json` 固定队列身份和原始路径，`batch_state.json` 记录历次尝试，`batch_summary.json` 汇总结果、后端计划、内存分配策略和耗时。队列改变或目录移动会触发 `DESTINATION`。仅凭清单恢复时，如果清单引用的文件已改变，会触发 `INTEGRITY`。中断本身不保证已保存快照。

<details>
<summary>常驻运行时和内存分配器的默认行为</summary>

`hl.ResidentRuntime` 是上下文管理器。`acquire_adapter` 提供适配器，每项任务前后分别调用 `prepare_for_task` 与 `finish_task`，`stats` 报告复用统计，`close` 释放资源。缓存上限为 `adapter_cache_maxsize=8`、`compiled_cache_maxsize=16` 和 `pack_cache_maxsize=8`。其余默认值为 `large_token_threshold=384`、`trim_cuda_mempool=True` 和 `release_fwd_on_r0_large=True`。

在新进程中，若调用者未指定分配器，混合 JAX/CUDA 队列会在加载 JAX 前设置 `XLA_PYTHON_CLIENT_ALLOCATOR=platform`。单一后端队列、调用者已有设置或 JAX 已导入时，分配器保持原状。若任务间内存未释放，可查看摘要中的 `jax_allocator`。

</details>
