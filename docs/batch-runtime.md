# Batch Runtime

[README](../README.md) · [Getting Started](getting-started.md) · [API & CLI](api-and-cli.md) · [Troubleshooting](known-limitations.md)

`hallucination-lab batch` runs a sequential queue of tasks in one GPU process. It reuses loaded weights, compiled graphs, and CUDA buffers across tasks while keeping each task's RNG, optimizer state, schedule, checkpoints, and outputs isolated.

For a quick multi-seed run from a single-task config (`--config ... --seeds 101,102,103`), see [Getting started](getting-started.md).

## Run a batch queue

### Heterogeneous queue (CLI)

Validate a queue on CPU with `check --operation batch`, then launch it on one GPU with `batch`.

```bash
# 1. Read-only preflight check (no GPU allocation)
PYTHONPATH="$PWD" hallucination-lab check --operation batch \
  --batch-config examples/engine/batch.toml \
  --output ./runs/batch_demo \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --bind-loss probe=examples.engine.probe_loss:build_distogram_bin_probe \
  --bind-loss contact=examples.engine.custom_extensions:build_contact_loss \
  --bind-optimizer rmsprop=examples.engine.custom_extensions:build_clipped_rmsprop

# 2. Run on GPU
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
PYTHONPATH="$PWD" hallucination-lab batch \
  --batch-config examples/engine/batch.toml \
  --output ./runs/batch_demo \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --bind-loss probe=examples.engine.probe_loss:build_distogram_bin_probe \
  --bind-loss contact=examples.engine.custom_extensions:build_contact_loss \
  --bind-optimizer rmsprop=examples.engine.custom_extensions:build_clipped_rmsprop
```

### Resume an interrupted or stopped batch

Pass `--output` with the original extension bindings and `--resume-mode auto` (or `skip_completed`).

```bash
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
PYTHONPATH="$PWD" hallucination-lab batch \
  --output ./runs/batch_demo \
  --resume-mode auto \
  --bind-loss probe=examples.engine.probe_loss:build_distogram_bin_probe \
  --bind-loss contact=examples.engine.custom_extensions:build_contact_loss \
  --bind-optimizer rmsprop=examples.engine.custom_extensions:build_clipped_rmsprop
```

Both `auto` and `skip_completed` skip verified `COMPLETED` tasks. Under `auto`, a `STOPPED` or `INTERRUPTED` task resumes from `latest_snapshot_id` when a confirmed snapshot exists. Without a confirmed snapshot, or under `skip_completed`, runnable tasks start a fresh attempt (`attempt_XXXX`).

Sending `SIGINT` or `SIGTERM` alone does not guarantee that a snapshot was written. `FAILED` tasks stay failed unless `retry_failed = true` (or `--retry-failed true`) and retries remain.

### Python API

```python
import hallucination_lab as hl

req = hl.Request(
    operation="batch",
    inputs={
        "batch_config_path": "examples/engine/batch.toml",
        "output_dir": "./runs/batch_demo",
        "resume_mode": "auto",
    },
    overrides={"model": {"weights_path": "/path/to/af3.bin"}},
)
receipt = hl.batch(
    req,
    named_extensions={
        "probe": hl.ExtensionBindings(
            opt_loss=hl.ExtensionRef("examples.engine.probe_loss:build_distogram_bin_probe"),
        ),
        "contact": hl.ExtensionBindings(
            opt_loss=hl.ExtensionRef("examples.engine.custom_extensions:build_contact_loss"),
        ),
        "rmsprop": hl.ExtensionBindings(
            optimizer=hl.ExtensionRef("examples.engine.custom_extensions:build_clipped_rmsprop"),
        ),
    },
)
```

For custom Python loops calling `hl.run` or `hl.resume`, reuse cached adapters and buffers through `hl.ResidentRuntime`.

```python
with hl.ResidentRuntime() as rt:
    adapter = rt.acquire_adapter(resolved_cfg)
    rt.prepare_for_task(adapter=adapter, max_token_bucket=272, max_recycles=10)
    try:
        ...
    finally:
        rt.finish_task(adapter=adapter, max_token_bucket=272, max_recycles=10)
```

## Batch config format and path rules

Batch TOML and JSON files (`version = 1`) and `batch_manifest.json` store data only. Putting `loss_impl`, `eval_loss_impl`, or `optimizer_impl` inside a file is rejected.

Instead, declare alias names (`loss_ref`, `eval_loss_ref`, `optimizer_ref`) in `[defaults]` or `[[tasks]]`. Bind them on the CLI with `--bind-loss`, `--bind-eval-loss`, and `--bind-optimizer`. In Python, bind them with `named_extensions` and `task_extensions`.

```toml
version = 1

[defaults]
config_path = "vhh_alfa.toml"              # optional base single-task config (examples/engine/vhh_alfa.toml)
loss_ref = "probe"                         # optional extension alias
overrides = { "model.execution_mode" = "auto" }

[batch]
continue_on_error = true                   # default: true; set false to stop on first error
resume_mode = "fresh"                      # fresh | auto | skip_completed
retry_failed = false                       # set true to retry failed tasks on resume
max_retries = 0                            # [0, 10]; 0 allows 1 retry when retry_failed = true
adapter_cache_maxsize = 8
compiled_cache_maxsize = 16
pack_cache_maxsize = 8
large_token_threshold = 384
trim_cuda_mempool = true
release_fwd_on_r0_large = true

# Multi-seed expansion (expands to vhh_s101, vhh_s102)
[[tasks]]
task_id = "vhh"
seeds = [101, 102]

# Variant override on the shared base config
[[tasks]]
task_id = "vhh_lr005"
overrides = { "run.root_seed" = 103, "optimizer.params.learning_rate" = 0.05 }

# Heterogeneous task with its own config and extension aliases
[[tasks]]
task_id = "custom_s104"
config_path = "custom_extensions.toml"
loss_ref = "contact"
optimizer_ref = "rmsprop"
overrides = { "run.root_seed" = 104 }
```

### Task IDs

Every `task_id` must match `[A-Za-z0-9][A-Za-z0-9._-]{0,127}` (at most 128 characters). This limit includes the `_s<seed>` or `_<seed>` suffix added by seed expansion. Longer IDs fail before execution with `CONFIG` (exit `2`).

### Relative paths

Inside a batch file, `base_dir` resolves against the batch file's directory. A `config_path` resolves against `tasks[].base_dir` or `defaults.base_dir` when set, and otherwise against the batch file's directory.

Relative paths in request-level overrides (`--set` or `Request.overrides`) resolve per task. Resolution checks `tasks[].base_dir`, then `defaults.base_dir`, then the batch or config directory, and finally `inputs["base_dir"]` or `cwd`. Prefer absolute paths for request-level path overrides.

## Outputs, statuses, and exit codes

### Output files

Each batch run writes these files and directories under `<batch_output_dir>/`.

- `batch_manifest.json` stores the frozen queue spec, each task's config SHA-256, `task_identity_digest`, and `queue_digest`.
- `batch_state.json` updates atomically after each task transition. It stores `attempts[]` for every failure (including failures before a run directory is created), interruption, stop, and retry.
- `batch_summary.json` records `batch_status` (`COMPLETED`, `STOPPED`, `COMPLETED_WITH_FAILURES`, `FAILED`, `INTERRUPTED`, or `INCOMPLETE`), task counts, wall-clock time, `throughput_newly_completed_tasks_per_hour`, and task wall-time P50/P95. It also stores `backend_plan`, `jax_allocator`, runtime stats, and per-task `final` and `best` summaries.
- `tasks/<task_id>/run` is a standard single-task run directory, as are `attempt_XXXX` and `attempt_XXXX_resume` for retries and resumes.

### Status and exit rules

- With `continue_on_error = true` (default), partial task failures still exit `0` and return `Receipt(request_status="DONE", run_status="FAILED", payload.batch_status="COMPLETED_WITH_FAILURES")`. Always check `payload.batch_status` or `run_status` in scripts.
- An early-stopped batch returns `Receipt(request_status="DONE", run_status="STOPPED", payload.batch_status="STOPPED")`.
- With `continue_on_error = false` (or `--continue-on-error false`), the batch stops on the first failure and exits with that task's error code.
- On `SIGINT` or `SIGTERM`, the batch saves interrupted state and exits `5` (`EXECUTION`).
- Manifest-only resume (`--output` without a batch config, task config, or seeds) preserves the saved config. Passing compute overrides (`--set`, `--precision`, `--implementation`, `--execution-mode`, `--cuda-grad-precision`) fails with `USAGE` (exit `2`).

## Resuming a batch

### One writer per directory

Only one `batch` writer can use a directory at a time. A second concurrent `batch` writer fails with `DESTINATION` (exit `3`) without modifying state. Read-only `check` remains available.

### Resume in place

`batch_manifest.json` records the original batch directory. Moving or copying the directory causes resume from the new path to fail with `DESTINATION` (exit `3`). Explicit per-task output directories remain valid when resuming from the original batch directory.

### Config changes

Resubmitting a modified queue or config into an existing batch directory changes `queue_digest` and fails with `DESTINATION` (exit `3`). Use a new output directory instead.

If a referenced `config_path` file changes on disk before a manifest-only resume or mid-batch, the batch stops with `INTEGRITY` (exit `4`) and preserves completed tasks.

### Completed-task checks

Both `auto` and `skip_completed` verify each completed task's identity, run ID, config digest, `current.json`, manifest SHA-256, status, and committed results. Missing or corrupt completion records stop the batch.

### Crashes and retries

If a process dies while a task is `RUNNING`, the next writer restores the last recorded attempt, or resets the task to `PENDING` if none exists. It leaves any unconfirmed directory untouched rather than adopting it.

Setting `retry_failed = true` with `max_retries = 0` allows one retry.

## Memory and mixed JAX + CUDA queues

### CUDA scratch release

After large tasks (`token_bucket >= large_token_threshold`, default `384`) or when switching backends, `libhl_af3_grad_r10.so` unmaps VMM scratch pages and trims the CUDA memory pool.

### Mixed JAX + CUDA queues

JAX's default BFC allocator keeps GPU memory pools until process exit, even when `XLA_PYTHON_CLIENT_PREALLOCATE=false`. A large JAX task (`native`, `balanced_jax`, or a CUDA fallback such as `num_msa > 1024`) followed by a large native CUDA task can trigger OOM.

Before importing JAX, `batch` inspects the queue on CPU and manages `XLA_PYTHON_CLIENT_ALLOCATOR` automatically.

- For pure CUDA or pure JAX/Native queues, `batch` keeps the default BFC allocator and leaves `XLA_PYTHON_CLIENT_ALLOCATOR` unchanged.
- For mixed JAX and CUDA queues in a clean process with `XLA_PYTHON_CLIENT_ALLOCATOR` unset, `batch` sets it to `platform` before `import jax`. This returns JAX memory to the CUDA driver between tasks. The setting is recorded in `jax_allocator` and `backend_plan`, including on resume.
- If the caller already set `XLA_PYTHON_CLIENT_ALLOCATOR`, `batch` keeps that value (`source = "caller_env"`) and never overwrites it. On a mixed queue, any value other than `platform` logs a warning.
- If `jax` or `jaxlib` was imported before `hl.batch`, `batch` leaves the allocator unchanged (`status = "jax_already_initialized_cannot_switch"`) and logs a warning. Use a fresh process or set `XLA_PYTHON_CLIENT_ALLOCATOR=platform` before importing `jax`.

Because `platform` allocates via the CUDA driver on demand, JAX-heavy steps can be slightly slower than under BFC. For peak JAX throughput, run pure-JAX and pure-CUDA queues in separate processes or place CUDA tasks before JAX tasks.
