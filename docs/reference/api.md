# Python API

The examples use `import hallucination_lab as hl`. Built-in tasks and full `version = 1` engine configurations share the same `Task` and `RunResult` interface.

## Preview a task

Use `examples/denovo/example.toml` from the [quickstart](../getting-started/quickstart.md), or substitute the path to your own file.

```python
import hallucination_lab as hl

task = hl.load("examples/denovo/example.toml")
plan = task.check()
print(plan["action"], plan["backend"], plan["output_dir"])
print(plan["ready"], plan["message"])
```

**AI prompt · Preview the task**

```text
Preview `examples/denovo/example.toml` in Python. Report readiness, the planned backend and the destination. Do not start a run.
```

| Call | Behavior |
| --- | --- |
| `hl.load(path)` | Reads TOML once and resolves inputs relative to its directory, even after a directory change. Omit `base_dir` from the file. If `task` is omitted, a recognized built-in `loss.id` selects that task; otherwise `task` defaults to `"engine"`. |
| `hl.Task(task, name=None, *, base_dir=None, backend="auto", **options)` | Constructs a task directly. Pass one of the seven task keys with compact fields, or `task="engine"` with a full `version = 1` configuration mapping (`version`, `problem`, `loss`, `schedule`, etc.). The default name is the task key; the default base is the working directory at construction. The name must be nonblank, with no path separators or line breaks. |
| `task.check(*, save=True, backend=None, resume=False, **kwargs)` | Returns a plan dictionary without loading weights or creating files. Accepts the same callback, adapter, and runtime arguments as execution. |

For a custom adapter, expose stable `adapter_digest` and `weights_digest` values to enable resume.

A plan contains `task`, `name`, `backend`, `output_dir`, `total_steps`, `inputs`, `execution_preview`, `resumable`, `action`, `attempt`, `resume_from_step`, `ready` and `message`. When `ready` is false, read `message`. A static check can succeed while execution dependencies are missing. A preview does not reserve the output directory.

## Execute a task

`task.run(*, save=True, backend=None, resume=False, loss=None, extra_loss=None, eval_loss=None, optimizer=None, adapter=None, runtime=None)` checks the task again before execution and returns a `RunResult`. This example uses the task above.

```python
if not plan["ready"]:
    raise RuntimeError(plan["message"])
result = task.run()
print(result.status, result.run_dir)
```

**AI prompt · Run the previewed task**

```text
In Python, load `examples/denovo/example.toml` and check readiness. If ready, run the task once and report the status and actual output directory. Stop and report any error.
```

- `save=True` writes to `runs/NAME` under the working directory at execution, adding a numeric suffix (`-1`, `-2`, …) to avoid collisions. `save=False` keeps the result in memory and requires `resume=False`.
- `backend=None` uses the task's selection. Passing a name overrides it for that call.
- `adapter` supplies a caller-owned `AF3AdapterProtocol`; `runtime` supplies a shared `ResidentRuntime`. Choose either `adapter` or `runtime`, not both.
- `resume=True` searches `runs/` for a directory whose `task.json` matches this task's identity (task, name, backend, resolved config, prepared inputs, weights, and resumable extension refs). A string or `Path` selects one saved directory. Inspect `action` before resuming: `resume` restores `checkpoint.npz`, `restart` starts a fresh attempt in the same directory when no checkpoint exists, and `skip` republishes an already `COMPLETED` run without recomputing. See [resume behavior](../user-guide/running.md).

## Score discrete sequences

`task.score(sequences, *, backend=None, loss=None, extra_loss=None, eval_loss=None, adapter=None, runtime=None)` evaluates one discrete candidate in memory (`save=False`) without running the optimizer or creating a run directory, and returns a `StepRecord`.

```python
record = task.score({"denovo": "M" * 100})
print(record.score, record.terms)
```

- `sequences` must be a `dict` mapping every variable ID declared in `problem.design_vars` to a standard amino-acid sequence string (or `{}` for a task with no design variables).
- Evaluation uses the task's `eval` protocol (`eval.loss` if configured, otherwise `[loss]`, plus any `loss`, `extra_loss`, or `eval_loss` overrides passed to `score`).

## Read, control, and export saved runs

`hl.open_run(path)` reads a saved run directory (`summary.json`, `history.json`, and `.lock`) without loading the model or writing to disk. Substitute the actual directory printed by `hl run` or returned in `result.run_dir`.

```python
import hallucination_lab as hl

saved = hl.open_run("runs/demo-denovo")
print(saved.status, saved.step, saved.total_steps)
for role, record in (("Final", saved.final), ("Best", saved.best)):
    if record is not None:
        print(role, record.step, record.score, record.direction)
```

**AI prompt · Read saved results**

```text
Use `hl.open_run` to read the existing task directory `runs/demo-denovo`. Report status and any available Final and Best scores with their steps. Leave all files unchanged.
```

| `RunResult` fields | Interpretation |
| --- | --- |
| `task`, `name`, `run_id`, `attempt`, `software_version` | Task and attempt identity and recorded software version. |
| `status`, `liveness`, `error`, `stopped_early`, `stop_reason`, `resumable` | Recorded state and diagnostics. `liveness` is `"alive"` or `"dead"` while `status == "RUNNING"`, and `None` otherwise. A resumable task can still lack `checkpoint.npz` before a checkpoint is saved. |
| `backend`, `actual_backend`, `actual_implementation`, `fallback_reason` | Planned backend and actual execution evidence (`"hl_cuda_r10"`, `"jax"`, or `"mixed"`). |
| `step`, `total_steps`, `history`, `opt_steps` | At step zero, `final` is `None` until the initial evaluation finishes. `opt_steps` holds updates with `source_step`, `opt_loss` and `opt_terms`. |
| `final`, `best` | Optional `StepRecord` objects. Each record in `history` has `step`, `score`, `terms`, `direction`, `sequences` and `cache_hit`. Sequence keys are chain IDs for one state and `state:chain` for multiple states. |
| `run_dir`, `report_path`, `sequences_path`, `summary_path`, `history_path`, `config_path` | Paths may be `None`. While `status == "RUNNING"`, `open_run` exposes only `summary_path`; published file paths appear once written on attempt end. |

| Control and export helpers | Behavior |
| --- | --- |
| `hl.checkpoint(path)` | Requests `checkpoint.npz` to be saved after the next completed step in an active, resumable run directory `path`. Raises `ValueError` if no run is active or the run is not resumable. |
| `hl.stop(path)` | Requests an active run in `path` to stop cleanly at the next step boundary, writing `checkpoint.npz` (when resumable) and publishing results with status `STOPPED`. Raises `ValueError` if no run is active. |
| `result.export(directory)` | Creates a new folder `directory` and writes standalone `report.md`, `sequences.fasta`, `summary.json`, `history.json`, `history.svg` (when evaluations completed), and `resolved.toml` (when `result.config_path` exists). Returns a new `RunResult` with `run_dir` set to `directory` and `resumable=False`. Raises `ValueError` if `result.status == "RUNNING"`. |

Saved run directories store state files directly in the run folder: `task.json` (identity and `run_id`), `.lock` (active writer lock), `checkpoint.npz` (latest resumable snapshot while unfinished; removed upon `COMPLETED`), `summary.json`, `history.json`, `report.md`, `history.svg`, `sequences.fasta`, `resolved.toml`, and optional `distograms-<step>.npz` files when `run.retain_distograms = true`.

## Callbacks and extensions

`loss` replaces the optimization loss. `extra_loss` adds to it. Both must minimize and term names cannot collide. `eval_loss` scores discrete sequences for ranking. Without a separate evaluation loss, scoring uses the optimization loss, including any added term.

| Interface | Contract |
| --- | --- |
| Loss callback | Receives a `Step` (`input`, `output`, `sequence`, `index`, `params`). Use state IDs to look up `input.states`, `output` and `sequence`. `index` and `params` are for optimization (`None` / empty during evaluation). Return a real scalar or `(scalar, {name: scalar})`. |
| `LossProtocol` | Exposes `LossMetadata` and `compute(LossInput) → LossOutput`. Match the configured identity, parameters, direction and comparability scope. Evaluation must work with discrete inputs and model outputs alone. |
| Optimizer object | Provides `init(params)` and `step(params, grads, state) → (new_params, new_state)`. If supplying serialization, implement both `serialize_state` and `deserialize_state`. A full `OptimizerProtocol` must also declare `OptimizerMetadata` and support state serialization. |

Live callbacks and instances are local to one process and make a saved run non-resumable (`resumable=False`). For a resumable extension, pass an importable `hl.ExtensionRef("package.module:factory")` (or `"package.module:factory"` string) matched to its configuration. The factory receives the configured `params` as keyword arguments. An `extra_loss` factory takes no arguments. Supply the same binding again on resume. Keep implementation paths out of TOML configuration files.

Configuration and contract errors raise `hl.HallucinationLabError`, which exposes `.diagnostic` (`code`, `phase`, `field`, `impact`, `message`, `related_ids`). Compact task input validation and control/export checks can also raise standard Python exceptions such as `ValueError` or `TypeError`.

## Sequential batches and `ResidentRuntime`

When running several tasks or scoring calls sequentially in one Python process, wrap them in `ResidentRuntime` and pass `runtime=runtime`. `hl run FILE1 FILE2 ...` creates and shares a `ResidentRuntime` automatically.

```python
import hallucination_lab as hl
from hallucination_lab.backends.resident_runtime import ResidentRuntime

with ResidentRuntime() as runtime:
    for path in ("trial-a.toml", "trial-b.toml"):
        result = hl.load(path).run(runtime=runtime)
        print(path, result.status, result.run_dir)
```

`ResidentRuntime` keeps one loaded weight set, one compatible CUDA runtime, and bounded adapter/compilation caches across tasks, while each task keeps independent random, optimizer, schedule, checkpoint, and output state.

Run `balanced_cuda` and `fast` in separate processes when both use the CUDA recycle forward library, because that library locks its FP8 setting on first use.

<details>
<summary>ResidentRuntime defaults and memory settings</summary>

`ResidentRuntime` is a context manager with `acquire_adapter`, `prepare_for_task`, `finish_task`, `stats`, and `close`. Default limits are `adapter_cache_maxsize=8`, `compiled_cache_maxsize=16`, `pack_cache_maxsize=8`, `large_token_threshold=384`, `trim_cuda_mempool=True`, and `release_fwd_on_r0_large=True`.

When mixing JAX and CUDA tasks in the same process, set `XLA_PYTHON_CLIENT_PREALLOCATE=false` (or `XLA_PYTHON_CLIENT_ALLOCATOR=platform`) before importing JAX so GPU memory is released between tasks.

</details>

To validate or inspect normalized `version = 1` engine settings directly in Python without constructing a `Task`, call `hallucination_lab.config.resolve_config(config=mapping, base_dir=...)`, which returns a `ResolvedConfig` with `effective` and `precision_policy`. See [parameters](parameters.md).
