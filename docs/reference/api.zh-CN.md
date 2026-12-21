# Python API

本页示例使用 `import hallucination_lab as hl`。七项内置任务与完整的 `version = 1` 引擎配置共用同一套 `Task` 和 `RunResult` 接口。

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
| `hl.load(path)` | 读取一次 TOML。之后即使切换目录，输入仍相对原文件所在目录解析。文件中不能写 `base_dir`。若省略 `task`，已知内置 `loss.id` 会自动识别为对应任务，否则默认为 `"engine"`。 |
| `hl.Task(task, name=None, *, base_dir=None, backend="auto", **options)` | 直接创建任务。可传入七项任务键与简版字段，或传入 `task="engine"` 与完整 `version = 1` 配置映射（`version`、`problem`、`loss`、`schedule` 等）。名称默认为任务键，基准目录默认为构造时的工作目录。名称不可为空白，不可含路径分隔符或换行。 |
| `task.check(*, save=True, backend=None, resume=False, **kwargs)` | 返回计划字典，不加载权重或创建文件。可传入与执行时相同的回调、适配器或运行时参数。 |

自定义适配器需提供稳定的 `adapter_digest` 和 `weights_digest` 才能续跑。

计划包含 `task`、`name`、`backend`、`output_dir`、`total_steps`、`inputs`、`execution_preview`、`resumable`、`action`、`attempt`、`resume_from_step`、`ready` 和 `message`。若 `ready` 为假，请看 `message`。缺少执行依赖时，静态检查仍可能通过。预览不会占用输出目录。

## 执行任务

`task.run(*, save=True, backend=None, resume=False, loss=None, extra_loss=None, eval_loss=None, optimizer=None, adapter=None, runtime=None)` 会在执行前重新检查任务，返回 `RunResult`。下面沿用上方的任务对象。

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

- `save=True` 使用执行时工作目录下的 `runs/NAME`，同名时追加数字后缀（`-1`、`-2` 等）。`save=False` 只在内存中保留结果，要求 `resume=False`。
- `backend=None` 沿用任务设置。传入名称可覆盖本次调用的后端。
- `adapter` 传入调用方管理的 `AF3AdapterProtocol`；`runtime` 传入共用的 `ResidentRuntime`。二者只能二选一。
- `resume=True` 在 `runs/` 下查找 `task.json` 身份匹配的任务（涵盖任务类型、名称、后端、生效配置、准备后的输入、权重和可恢复扩展引用）。传入字符串或 `Path` 可指定一个保存目录。恢复前先看 `action`：`resume` 从 `checkpoint.npz` 续跑，`restart` 在缺少快照时于原目录重新开始，`skip` 对已完成的运行直接补写结果而不重算。详见[恢复行为](../user-guide/running.zh-CN.md)。

## 对离散序列评分

`task.score(sequences, *, backend=None, loss=None, extra_loss=None, eval_loss=None, adapter=None, runtime=None)` 在内存中（`save=False`）对一组离散序列直接评分，不运行优化器也不创建运行目录，返回 `StepRecord`。

```python
record = task.score({"denovo": "M" * 100})
print(record.score, record.terms)
```

- `sequences` 须为 `dict`，将 `problem.design_vars` 声明的每个变量名映射到标准氨基酸序列字符串（无设计变量的任务传 `{}`）。
- 评分遵循任务的 `eval` 协议（已配置 `eval.loss` 时用之，否则用 `[loss]`，并叠加传入 `score` 的 `loss`、`extra_loss` 或 `eval_loss` 覆盖）。

## 读取、控制与导出保存的运行

`hl.open_run(path)` 只读方式读取运行目录（`summary.json`、`history.json` 和 `.lock`），不加载模型也不写磁盘。请替换为 `hl run` 打印或 `result.run_dir` 返回的实际目录。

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
| `task`、`name`、`run_id`、`attempt`、`software_version` | 任务与本轮运行的身份及记录的软件版本。 |
| `status`、`liveness`、`error`、`stopped_early`、`stop_reason`、`resumable` | 状态与诊断。仅当 `status == "RUNNING"` 时 `liveness` 为 `"alive"` 或 `"dead"`，其余状态为 `None`。可恢复任务在尚未写盘前也可能没有 `checkpoint.npz`。 |
| `backend`、`actual_backend`、`actual_implementation`、`fallback_reason` | 计划后端和实际执行记录（`"hl_cuda_r10"`、`"jax"` 或 `"mixed"`）。 |
| `step`、`total_steps`、`history`、`opt_steps` | 第零步的初评完成前，`final` 为 `None`。`opt_steps` 记录每次更新的 `source_step`、`opt_loss` 和 `opt_terms`。 |
| `final`、`best` | 可能为空的 `StepRecord`。`history` 中每条记录含 `step`、`score`、`terms`、`direction`、`sequences`、`cache_hit`。单态序列以链名为键，多态以 `state:chain` 为键。 |
| `run_dir`、`report_path`、`sequences_path`、`summary_path`、`history_path`、`config_path` | 路径可能为 `None`。当 `status == "RUNNING"` 时，`open_run` 只暴露 `summary_path`；结果文件在运行结束发布后才返回路径。 |

| 控制与导出函数 | 行为 |
| --- | --- |
| `hl.checkpoint(path)` | 向运行中且可恢复的目录 `path` 发出快照请求，在下一步完成后写入 `checkpoint.npz`。目录无活跃运行或不可恢复时抛出 `ValueError`。 |
| `hl.stop(path)` | 请求运行中的目录 `path` 在下一个步边界平稳停止，保存 `checkpoint.npz`（若可恢复）并以 `STOPPED` 状态发布结果。目录无活跃运行时抛出 `ValueError`。 |
| `result.export(directory)` | 创建新目录 `directory`，写入独立的 `report.md`、`sequences.fasta`、`summary.json`、`history.json`、`history.svg`（有评估记录时）以及 `resolved.toml`（若 `result.config_path` 存在）。返回 `run_dir` 指向 `directory` 且 `resumable=False` 的新 `RunResult`。若 `result.status == "RUNNING"` 则抛出 `ValueError`。 |

保存的运行目录直接存放状态和结果文件：`task.json`（身份摘要与 `run_id`）、`.lock`（活跃进程锁）、`checkpoint.npz`（未完成时的最近可恢复快照，完成后自动删除）、`summary.json`、`history.json`、`report.md`、`history.svg`、`sequences.fasta`、`resolved.toml`，以及在 `run.retain_distograms = true` 时按步保存的 `distograms-<step>.npz`。

## 回调与扩展

`loss` 替换优化损失，`extra_loss` 向其中添加一项。两者都必须最小化，分项名不能重复。`eval_loss` 为离散序列评分并决定排名。未单独指定评估损失时，评分沿用优化损失，包括附加项。

| 接口 | 约定 |
| --- | --- |
| 损失回调 | 接收 `Step`（`input`、`output`、`sequence`、`index`、`params`），通过 `input.states`、`output`、`sequence` 按状态访问数据。`index` 和 `params` 供优化使用（评估时为 `None` / 空映射）。返回实数标量或 `(scalar, {name: scalar})`。 |
| `LossProtocol` | 提供 `LossMetadata` 和 `compute(LossInput) → LossOutput`。标识、参数、方向与可比范围须符合配置。评估只使用离散输入和模型输出。 |
| 优化器对象 | 提供 `init(params)` 和 `step(params, grads, state) → (new_params, new_state)`。若自定义序列化，须同时提供 `serialize_state` 和 `deserialize_state`。完整的 `OptimizerProtocol` 还需声明 `OptimizerMetadata` 并支持状态序列化。 |

现场传入的回调和实例仅在本进程有效，会使保存的运行不可恢复（`resumable=False`）。需要恢复的扩展应使用与配置匹配、可导入的 `hl.ExtensionRef("package.module:factory")`（或字符串 `"package.module:factory"`）。工厂以关键字参数接收配置中的 `params`。`extra_loss` 的工厂不接收参数。恢复时需重新传入绑定。不要在 TOML 配置文件中写入实现路径。

配置和契约错误会抛出 `hl.HallucinationLabError`，其 `.diagnostic` 包含 `code`、`phase`、`field`、`impact`、`message` 和 `related_ids`。简版任务输入校验以及控制/导出检查也可能抛出 `ValueError` 或 `TypeError` 等常规 Python 异常。

## 顺序批处理与 `ResidentRuntime`

在同一 Python 进程中顺序执行多个任务或评分调用时，可用 `ResidentRuntime` 上下文管理器并通过 `runtime=runtime` 传入。命令行 `hl run FILE1 FILE2 ...` 会自动创建并共用一个 `ResidentRuntime`。

```python
import hallucination_lab as hl
from hallucination_lab.backends.resident_runtime import ResidentRuntime

with ResidentRuntime() as runtime:
    for path in ("trial-a.toml", "trial-b.toml"):
        result = hl.load(path).run(runtime=runtime)
        print(path, result.status, result.run_dir)
```

`ResidentRuntime` 在任务间复用同一份已加载权重、兼容的 CUDA 运行时以及有界适配器/编译缓存；每个任务仍保持独立的随机状态、优化器、调度、快照和输出目录。

当 `balanced_cuda` 和 `fast` 都使用 CUDA recycle 前向库时，请分进程运行，因为该库在首次使用时即固定 FP8 设置。

<details>
<summary>ResidentRuntime 默认参数与显存设置</summary>

`ResidentRuntime` 是上下文管理器，提供 `acquire_adapter`、`prepare_for_task`、`finish_task`、`stats` 和 `close`。默认参数为 `adapter_cache_maxsize=8`、`compiled_cache_maxsize=16`、`pack_cache_maxsize=8`、`large_token_threshold=384`、`trim_cuda_mempool=True` 和 `release_fwd_on_r0_large=True`。

在同一进程中混用 JAX 与 CUDA 任务时，请在导入 JAX 之前设置 `XLA_PYTHON_CLIENT_PREALLOCATE=false`（或 `XLA_PYTHON_CLIENT_ALLOCATOR=platform`），以便在任务之间释放显存。

</details>

如需不构造 `Task` 而直接校验或查看规范化后的 `version = 1` 引擎配置，可调用 `hallucination_lab.config.resolve_config(config=mapping, base_dir=...)`，返回的 `ResolvedConfig` 包含 `effective` 和 `precision_policy`。详见[参数参考](parameters.zh-CN.md)。
