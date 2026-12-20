# Python API

The examples use `import hallucination_lab as hl`. For built-in tasks, work with a `Task` and a `RunResult`. For lower-level engine operations, pass a `Request` and read the `Receipt`. In particular, `task.run()` and `hl.run(request)` take different arguments.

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
| `hl.load(path)` | Reads TOML once and resolves inputs relative to its directory, even after a directory change. Omit `base_dir` from the file. A recognized built-in `loss.id` can identify the task in a full engine file. |
| `hl.Task(task, name=None, *, base_dir=None, backend="auto", **options)` | Constructs a task directly. The default name is the task key. The default base is the working directory at construction. The name must be nonblank, with no path separators or line breaks. |
| `task.check(*, save=True, backend=None, resume=False, **kwargs)` | Returns a plan dictionary without loading weights or creating results. Accepts the same callbacks as execution. |

A plan contains `task`, `name`, `inputs`, `total_steps`, `backend`, `execution_preview`, `ready`, `message`, `output_dir`, `attempt`, `resumable`, `action` and `resume_from_step`. When `ready` is false, read `message`. A static check can succeed while execution dependencies are missing. A preview does not reserve the output directory.

## Execute a task

`task.run(*, save=True, backend=None, resume=False, loss=None, extra_loss=None, eval_loss=None, optimizer=None, adapter=None)` checks the task again before execution and returns a `RunResult`. This example uses the task above.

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

- `save=True` uses `runs/NAME` under the working directory at execution, adding a numeric suffix to avoid collisions. `save=False` keeps the result in memory and requires `resume=False`.
- `backend=None` uses the task's selection. Passing a name overrides it for that call. A supplied `adapter` implements `AF3AdapterProtocol` and remains owned by the caller.
- `resume=True` searches for a matching task identity. A string or `Path` selects one saved directory. Matching includes the source path, task, name, backend and identity digest. Inspect `action` before resuming. A task without a snapshot may restart. See [resume behavior](../user-guide/running.md).

## Read saved results

`hl.open_run(path)` reads the current attempt in an individual task directory, including progress before publication. Substitute the actual directory printed by the command or returned in `result.run_dir`.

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
| `task`, `name`, `run_id`, `attempt`, `software_version`, `input_checksums` | Task and attempt identity and recorded provenance. |
| `status`, `liveness`, `error`, `stopped_early`, `stop_reason`, `resumable` | Recorded state, process information and diagnostics. A resumable implementation can still lack a snapshot. |
| `backend`, `actual_backend`, `actual_implementation`, `fallback_reason` | Planned backend and available execution evidence. |
| `step`, `total_steps`, `history`, `opt_steps` | `step` is zero both before any evaluation and at the initial evaluation. Check `history` to distinguish them. `opt_steps` holds updates with `source_step`, `opt_loss` and `opt_terms`. |
| `final`, `best` | Optional `StepRecord` objects. Each record in `history` has `step`, `score`, `terms`, `direction`, `sequences` and `cache_hit`. Sequence keys are chain IDs for one state and `state:chain` for multiple states. |
| `run_dir`, `report_path`, `sequences_path`, `summary_path`, `history_path`, `config_path` | Paths may be `None`. The reader exposes published files only when all are present and the summary matches the current result. |

## Callbacks and extensions

`loss` replaces the optimization loss. `extra_loss` adds to it. Both must minimize and term names cannot collide. `eval_loss` scores discrete sequences for ranking. Without a separate evaluation loss, scoring uses the optimization loss, including any added term.

| Interface | Contract |
| --- | --- |
| Loss callback | Receives a `Step`. Use state IDs to look up `input.states`, `output` and `sequence`. `index` and `params` are for optimization. Return a real scalar or `(scalar, {name: scalar})`. |
| `LossProtocol` | Exposes `LossMetadata` and `compute(LossInput) → LossOutput`. Match the configured identity, parameters, direction and comparability scope. Evaluation must work with discrete inputs and model outputs alone. |
| Optimizer object | Provides `init(params)` and `step(params, grads, state) → (new_params, new_state)`. If supplying serialization, implement both `serialize_state` and `deserialize_state`. A full `OptimizerProtocol` must also declare `OptimizerMetadata` and support state serialization. |

Live callbacks and instances are local to one process. They make a saved run non-resumable. For a resumable extension use an importable `hl.ExtensionRef("package.module:factory")` matched to its configuration. The factory receives the configured parameters as keyword arguments. Supply the binding again on resume. Keep implementation paths out of configuration files and manifests.

## Engine requests

`hl.Request(operation=..., inputs=..., config=..., overrides=...)` defaults to version `1` and empty mappings. `inputs` holds operation arguments such as `run_dir`, `output_dir`, `config_path` or the `target_operation` of a check. For a single configuration choose either `inputs["config_path"]` or an inline `config`. `overrides` takes precedence. The [command reference](cli.md) lists the effects of all nine operations.

| Calls | Optional keyword arguments |
| --- | --- |
| `hl.status(req)`, `hl.checkpoint(req)`, `hl.stop(req)`, `hl.export(req)` | None |
| `hl.score(req)` | `extensions`, `adapter` |
| `hl.run(req)`, `hl.resume(req)` | `extensions`, `adapter`, `on_run_started` |
| `hl.check(req)`, `hl.batch(req)` | `extensions`, `adapter`, `task_extensions`, `named_extensions`. Batch also accepts `on_task_event`. |

`hl.execute(req, ...)` dispatches on `req.operation`. Bind extensions with `hl.ExtensionBindings(opt_loss=..., eval_loss=..., optimizer=...)`. `hl.load_toml_config(path)` returns the parsed mapping and its parent directory. `hl.resolve_config(config_path=...)` returns a `ResolvedConfig` with `raw`, `effective`, `sources`, `precision_policy` and `config_digest`. Look up individual fields in `hl.CONFIG_SCHEMA` or the [parameter reference](parameters.md).

A `Receipt` has `version`, `operation`, `request_id`, `run_id`, `request_status`, `run_status` and exactly one of `payload` or `error` populated. Catch `hl.HallucinationLabError` for its `diagnostic` and optional `receipt`. A diagnostic identifies the code, phase, field, impact, message and related IDs. `hl.receipt_to_dict` and `hl.diagnostic_to_dict` convert records to dictionaries. Task input errors can also raise ordinary Python exceptions such as `ValueError`.

## Engine batches

`hl.batch(req)` and `hallucination-lab batch` share a resident runtime. For multi-file `hl run`, see [running and batching](../user-guide/running.md). Engine queues reuse compatible weights, compiled graphs and buffers. Each task has independent random, optimizer and schedule state, snapshots and outputs.

| Queue field | Meaning |
| --- | --- |
| `version`, `defaults`, `tasks` | A version `1` TOML or JSON queue. Each `task_id` must match `[A-Za-z0-9][A-Za-z0-9._-]{0,127}` after any seed suffix. |
| `config_path`, `base_dir`, `overrides` | Relative base directories use the queue file's directory. Task settings precede defaults. Relative request overrides resolve per task. |
| `loss_ref`, `eval_loss_ref`, `optimizer_ref` | Bind aliases through `named_extensions` or use `task_extensions` keyed by task. CLI equivalents are `--bind-loss`, `--bind-eval-loss` and `--bind-optimizer`, each taking `ALIAS=MODULE:FACTORY`. |
| `batch.continue_on_error` | Defaults to `true`. A partial failure can return exit `0`, `request_status="DONE"`, `run_status="FAILED"` and `payload.batch_status="COMPLETED_WITH_FAILURES"`. False stops on the first error. |
| `batch.resume_mode` | `fresh` by default. `auto` and `skip_completed` verify and skip completed tasks. Only `auto` resumes stopped or interrupted tasks from a confirmed snapshot. Otherwise a runnable task starts a fresh attempt. |
| `batch.retry_failed`, `batch.max_retries` | Defaults are `false` and `0`. The retry limit accepts `0` through `10`. Enabling retries with a limit of zero permits one retry. |

Only one writer can own a batch directory. `batch_manifest.json` freezes the queue identity and original path, `batch_state.json` records attempts, and `batch_summary.json` reports outcomes, backend plans, allocation policy and timing. A changed queue or moved directory causes `DESTINATION`. A changed referenced file during manifest recovery causes `INTEGRITY`. An interrupt alone does not guarantee a snapshot.

<details>
<summary>Resident runtime and allocator defaults</summary>

`hl.ResidentRuntime` is a context manager. `acquire_adapter` supplies an adapter, `prepare_for_task` and `finish_task` bracket each task, `stats` reports reuse and `close` releases resources. Cache limits are `adapter_cache_maxsize=8`, `compiled_cache_maxsize=16` and `pack_cache_maxsize=8`. The other defaults are `large_token_threshold=384`, `trim_cuda_mempool=True` and `release_fwd_on_r0_large=True`.

For a mixed JAX/CUDA queue, a fresh process sets `XLA_PYTHON_CLIENT_ALLOCATOR=platform` before JAX loads if the caller left it unset. Pure queues, an existing caller setting or a prior JAX import leave the allocator unchanged. Check `jax_allocator` in the summary if memory remains allocated between tasks.

</details>
