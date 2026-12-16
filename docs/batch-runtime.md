# Batch Runtime

[README](../README.md) · [Getting Started](getting-started.md) · [API & CLI](api-and-cli.md) · [Troubleshooting](known-limitations.md)

`hallucination-lab batch` runs a sequential queue of tasks in one GPU process. It reuses loaded weights, compiled graphs, and CUDA buffers across tasks while keeping each task's RNG, optimizer state, schedule, checkpoints, and outputs isolated.

For a quick multi-seed run from a single-task config (`--config ... --seeds 101,102,103`), see [Getting started](getting-started.md).

## Run a batch queue

### Heterogeneous queue (CLI)

```bash
# 1. Read-only preflight check (no GPU allocation)
PYTHONPATH="$PWD" hallucination-lab check --operation batch \
  --batch-config examples/batch_example.toml \
  --output ./runs/batch_demo \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --bind-loss probe=examples.probe_loss:build_distogram_bin_probe \
  --bind-loss contact=examples.custom_extensions:build_contact_loss \
  --bind-optimizer rmsprop=examples.custom_extensions:build_clipped_rmsprop

# 2. Run on GPU
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
PYTHONPATH="$PWD" hallucination-lab batch \
  --batch-config examples/batch_example.toml \
  --output ./runs/batch_demo \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --bind-loss probe=examples.probe_loss:build_distogram_bin_probe \
  --bind-loss contact=examples.custom_extensions:build_contact_loss \
  --bind-optimizer rmsprop=examples.custom_extensions:build_clipped_rmsprop
```

### Resume an interrupted or stopped batch

Pass `--output` with the original extension bindings and `--resume-mode auto` (or `skip_completed`):

```bash
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
PYTHONPATH="$PWD" hallucination-lab batch \
  --output ./runs/batch_demo \
  --resume-mode auto \
  --bind-loss probe=examples.probe_loss:build_distogram_bin_probe \
  --bind-loss contact=examples.custom_extensions:build_contact_loss \
  --bind-optimizer rmsprop=examples.custom_extensions:build_clipped_rmsprop
```

Both `auto` and `skip_completed` skip verified `COMPLETED` tasks. Only `auto` resumes `STOPPED` or `INTERRUPTED` tasks from `latest_snapshot_id` when a confirmed snapshot exists; without a confirmed snapshot—or under `skip_completed`—runnable tasks start a fresh attempt (`attempt_XXXX`). Sending `SIGINT` or `SIGTERM` alone does not guarantee a snapshot was written. `FAILED` tasks stay failed unless `retry_failed = true` (or `--retry-failed true`) and retries remain.

### Python API

```python
import hallucination_lab as hl

req = hl.Request(
    operation="batch",
    inputs={
        "batch_config_path": "examples/batch_example.toml",
        "output_dir": "./runs/batch_demo",
        "resume_mode": "auto",
    },
    overrides={"model": {"weights_path": "/path/to/af3.bin"}},
)
receipt = hl.batch(
    req,
    named_extensions={
        "probe": hl.ExtensionBindings(
            opt_loss=hl.ExtensionRef("examples.probe_loss:build_distogram_bin_probe"),
        ),
        "contact": hl.ExtensionBindings(
            opt_loss=hl.ExtensionRef("examples.custom_extensions:build_contact_loss"),
        ),
        "rmsprop": hl.ExtensionBindings(
            optimizer=hl.ExtensionRef("examples.custom_extensions:build_clipped_rmsprop"),
        ),
    },
)
```

For custom Python loops calling `hl.run` or `hl.resume`, reuse cached adapters and buffers through `hl.ResidentRuntime`:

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

Batch TOML/JSON files (`version = 1`) and `batch_manifest.json` store data only; `loss_impl`, `eval_loss_impl`, and `optimizer_impl` are rejected inside files. Declare alias names (`loss_ref`, `eval_loss_ref`, `optimizer_ref`) in `[defaults]` or `[[tasks]]`, and bind them at runtime with `--bind-loss`, `--bind-eval-loss`, and `--bind-optimizer` (CLI) or `named_extensions` and `task_extensions` (Python).

```toml
version = 1

[defaults]
config_path = "vhh_alfa_probe.toml"        # optional base single-task config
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

- Task IDs: every `task_id`—including the `_s<seed>` or `_<seed>` suffix added by seed expansion—must match `[A-Za-z0-9][A-Za-z0-9._-]{0,127}` (at most 128 characters). Longer IDs fail before execution with `CONFIG` (exit `2`).
- Relative paths: `config_path` and `base_dir` inside a batch file resolve against the batch file's directory (or `defaults.base_dir` / `tasks[].base_dir` when set). Relative paths in request-level overrides (`--set` or `Request.overrides`) resolve per task against that task's `base_dir` (`tasks[].base_dir` → `defaults.base_dir` → batch or config directory, or `inputs["base_dir"]` / `cwd`). Prefer absolute paths for request-level path overrides.

## Outputs, statuses, and exit codes

Files created under `<batch_output_dir>/`:

- `batch_manifest.json` — frozen queue spec, per-task config SHA-256, `task_identity_digest`, and `queue_digest`.
- `batch_state.json` — updated atomically after each task transition; stores `attempts[]` for every failure (including pre-directory failures), interruption, stop, and retry.
- `batch_summary.json` — `batch_status` (`COMPLETED`, `STOPPED`, `COMPLETED_WITH_FAILURES`, `FAILED`, `INTERRUPTED`, `INCOMPLETE`), task counts, wall clock, throughput (`throughput_newly_completed_tasks_per_hour`), task wall P50/P95, `backend_plan`, `jax_allocator`, runtime stats, and per-task `final`/`best`.
- `tasks/<task_id>/run` (and `attempt_XXXX` / `attempt_XXXX_resume` for retries or resumes) — standard single-task run directories.

Status and exit rules:

- With `continue_on_error = true` (default), partial task failures still exit `0` with `Receipt(request_status="DONE", run_status="FAILED", payload.batch_status="COMPLETED_WITH_FAILURES")`. Always check `payload.batch_status` or `run_status` in scripts.
- An early-stopped batch returns `Receipt(request_status="DONE", run_status="STOPPED", payload.batch_status="STOPPED")`.
- With `continue_on_error = false` (or `--continue-on-error false`), the batch stops on the first failure and exits with that task's error code.
- On `SIGINT` or `SIGTERM`, the batch saves interrupted state and exits `5` (`EXECUTION`).
- Manifest-only resume (`--output` without a batch config, task config, or seeds) preserves the saved config and rejects compute overrides (`--set`, `--precision`, `--implementation`, `--execution-mode`, `--cuda-grad-precision`) with `USAGE` (exit `2`).

## Resuming a batch

- One writer per directory: a second concurrent `batch` writer fails with `DESTINATION` (exit `3`) without modifying state. Read-only `check` remains available.
- Resume in place: `batch_manifest.json` records the original batch directory. Moving or copying the directory causes resume there to fail with `DESTINATION` (exit `3`). Explicit per-task output directories remain valid when resuming from the original batch directory.
- Config changes: resubmitting a modified queue or config into an existing batch directory changes `queue_digest` and fails with `DESTINATION` (exit `3`); use a new output directory. If a referenced `config_path` file changes on disk before manifest-only resume or mid-batch, the batch stops with `INTEGRITY` (exit `4`) and preserves completed tasks.
- Completed-task checks: `auto` and `skip_completed` verify each completed task's identity, run ID, config digest, `current.json`, manifest SHA-256, status, and committed results. Missing or corrupt completion records stop the batch.
- Crashes and retries: if a process dies while a task is `RUNNING`, the next writer restores the last recorded attempt (or resets the task to `PENDING` if none exists) and leaves any unconfirmed directory untouched rather than adopting it. Setting `retry_failed = true` with `max_retries = 0` allows one retry.

## Memory and mixed JAX + CUDA queues

- CUDA scratch release: after large tasks (`token_bucket >= large_token_threshold`, default `384`) or when switching backends, `libsbp_af3_grad_r10.so` unmaps VMM scratch pages and trims the CUDA memory pool.
- Mixed JAX + CUDA queues: JAX's default BFC allocator retains GPU pools until process exit even when `XLA_PYTHON_CLIENT_PREALLOCATE=false`, which can trigger OOM when a large JAX task (`native`, `balanced_jax`, or a CUDA fallback such as `num_msa > 1024`) precedes a large native CUDA task. Before importing JAX, `batch` inspects the queue on CPU and manages `XLA_PYTHON_CLIENT_ALLOCATOR` automatically:

| Queue or process state | `XLA_PYTHON_CLIENT_ALLOCATOR` | Behavior |
|---|---|---|
| Pure CUDA or pure JAX/Native | Unchanged (BFC) | Default JAX allocator; no change. |
| Mixed JAX + CUDA (clean process, env unset) | Set to `platform` before `import jax` | Frees JAX memory back to the CUDA driver between tasks; recorded in `jax_allocator` and `backend_plan` (same on resume). |
| Caller set `XLA_PYTHON_CLIENT_ALLOCATOR` | Preserved (`source = "caller_env"`) | Never overwritten; logs a warning if non-`platform` on a mixed queue. |
| `jax` or `jaxlib` already imported before `hl.batch` | Unchanged (`status = "jax_already_initialized_cannot_switch"`) | Logs a warning; use a fresh process or set `XLA_PYTHON_CLIENT_ALLOCATOR=platform` before importing `jax`. |

Because `platform` allocates via the CUDA driver on demand, JAX-heavy steps can be slightly slower than under BFC. For peak JAX throughput, run pure-JAX and pure-CUDA queues in separate processes or place CUDA tasks before JAX tasks.
