# API & CLI

[README](../README.md) · [Getting Started](getting-started.md) · [Batch Runtime](batch-runtime.md) · [Parameter Reference](parameter-reference.md) · [Troubleshooting](known-limitations.md)

The Python package (`hallucination_lab`) and CLI (`hallucination-lab` or `python -m hallucination_lab`) expose the same 9 operations, `Request` and `Receipt` schemas, validation order, and exit codes. Built-in design applications provide dedicated CLIs (`hallucination-lab-sbp`, `hallucination-lab-vhh`, `hallucination-lab-binder`, `hallucination-lab-pocket`, `hallucination-lab-multichain`, `hallucination-lab-denovo`, `hallucination-lab-ligand-binder`) and matching Python modules under `hallucination_lab.applications`; see the [Examples index](../examples/README.md).

## Operations

Below, `hl` is the alias from `import hallucination_lab as hl`. Each function takes the request as its first argument, as in `hl.status(req)`. `check`, `score`, `run`, `resume`, and `batch` also accept optional arguments. Run CLI commands with `hallucination-lab <subcommand>` or `python -m hallucination_lab <subcommand>`.

| Python | Command line and behavior |
|---|---|
| `hl.check` | Checks inputs and settings without writing files or running model forward passes.<br>`check --operation <op> ...` |
| `hl.score` | Scores one discrete sequence without changing it. Creates no run directory and no `final` or `best`.<br>`score --config FILE (--candidate FILE \| --var-seq VAR=SEQ) ...` |
| `hl.run` | Creates a new directory and runs the job there.<br>`run --config FILE --output DIR ...` |
| `hl.status` | Reads an existing run without changing it. Reports run state, manifest digests, and indexed artifacts.<br>`status --run-dir DIR` |
| `hl.checkpoint` | Requests a snapshot of an active run and returns `ACCEPTED` when the request is queued.<br>`checkpoint --run-dir DIR` |
| `hl.resume` | Verifies snapshot hashes and compatibility without changing the source run, then resumes in a new directory.<br>`resume (--snapshot REF \| --run-dir DIR --snapshot-id ID) --output DIR ...` |
| `hl.stop` | Requests a graceful early stop on an active run. Leaves finished runs unchanged.<br>`stop --run-dir DIR` |
| `hl.export` | Reads an existing run without changing it and writes a verified export bundle.<br>`export --run-dir DIR --output DIR [--format json\|markdown]` |
| `hl.batch` | Runs a sequential queue on one GPU with per-task isolation and resume. See [Batch runtime](batch-runtime.md).<br>`batch (--batch-config FILE \| --config FILE --seeds ...) --output DIR ...` |

Use `hl.execute(req, ...)` when the operation is specified by the `Request`.

## Output format and exit codes

On exit `0`, the CLI writes one JSON `Receipt` to `stdout` and sends logs to `stderr`. The `--help` and `--version` flags print plain text to `stderr`. On exits `1`–`5`, the CLI writes one JSON error receipt to `stderr` and leaves `stdout` empty.

Check `request_status` for the request and `run_status` for the job. Two cases need extra care.

- For `checkpoint` and `stop`, `ACCEPTED` means the request is queued. Use `status` to inspect `payload.control_requests` and `payload.snapshots`. See [Snapshots, resume, control, and export](#snapshots-resume-control-and-export) for completion and rejection rules.
- For `batch` runs with `continue_on_error = true`, the command can exit `0` even when some tasks fail. Check `payload.batch_status` for the outcome.

| Exit code | Error codes and typical cause |
|---:|---|
| `0` | The command returned normally. For a job request, look for `DONE` or `ACCEPTED` in `request_status`. |
| `1` | `INTERNAL` — Unexpected internal error. |
| `2` | `USAGE`, `CONFIG` — Invalid CLI flags or compute overrides on manifest-only batch resume. TOML syntax or type errors, invalid schema versions, or unsupported AlphaFold 3 trunk precision profiles. |
| `3` | `READ`, `DESTINATION` — Missing or unreadable input, config, or weights file. Existing or unwritable destination directory, or a resubmitted batch config whose `queue_digest` conflicts with an existing `batch_manifest.json`. |
| `4` | `CONTRACT`, `INTEGRITY` — Extension metadata mismatch or a non-resumable live extension passed to `checkpoint` or `resume`. Mismatched snapshot or manifest digests, or incompatible version, backend, or precision settings on resume. |
| `5` | `EXECUTION` — Runtime failure, non-finite loss or gradient, or `SIGINT`/`SIGTERM` interruption. |

Validation runs in the fixed order `USAGE` → `READ` → `CONFIG` → `CONTRACT` → `INTEGRITY` → `DESTINATION` → `EXECUTION`. Errors within a stage are sorted by field path.

## Backends and precision

CLI flags map directly to `[precision]` and `[model]` config fields and share the same defaults in Python and the CLI.

**`--precision`** / **`precision.tier`**<br>
Values: `balanced`, `native`, `fast`. Default: `balanced`. Selects Balanced CUDA (`balanced`), the unaccelerated AlphaFold 3 JAX reference (`native`), or the FP8 prefix path (`fast`).

**`--implementation`** / **`model.implementation`**<br>
Values: `balanced_cuda`, `native`, `balanced_jax`, `fast`. Default: `balanced_cuda`. Explicit backend implementation.

**`--execution-mode`** / **`model.execution_mode`**<br>
Values: `auto`, `speed`, `memory`. Default: `auto`. Selects the VJP mode on accelerated tiers when `run.vjp_mode = "auto"` (metadata only under `native`).

**`--cuda-grad-precision`** / **`model.cuda_grad_precision`**<br>
Values: `tf32`, `bf16`, `fp32`. Default: `tf32` (`balanced_cuda`), `bf16` (`fast`). Forward and backward precision for the differentiable final CUDA recycle (`libhl_af3_grad_r10.so`). Rejected on `native` and `balanced_jax`.

### VJP mode selection

An explicit `run.vjp_mode` (`joint` or `two_pass`) overrides `model.execution_mode`.

When `run.vjp_mode = "auto"` on accelerated tiers, `model.execution_mode` selects the VJP mode.

- `auto` uses `joint` for 1–2 states and `two_pass` for `>= 3` states.
- `speed` uses `joint`.
- `memory` uses `joint` for 1 state and `two_pass` for `>= 2` states.

Under `native`, `run.vjp_mode = "auto"` uses `joint` for 1 state and `two_pass` for `>= 2` states, and `execution_mode` is recorded as metadata only.

### Runtime rules

- Omitting `recycle_grad_mode` in schedule phases resolves to `last_only` on `balanced_cuda` and `fast` and to `full` on JAX backends. Under `last_only`, the recycle prefix runs without gradients and only the final pass is differentiable.
- Explicit `recycle_grad_mode = "full"` falls back to JAX when `recycle_count > 0`. When `recycle_count = 0`, no recycle prefix exists.
- When `recycle_count > 0` and `model.num_msa > 1`, native CUDA requires `model.msa_sampling = "fixed"`. Leaving `model.msa_sampling = "af3"` falls back to JAX to preserve per-recycle MSA sampling.
- `check` previews the backend from configuration alone without checking whether CUDA `.so` files exist. It reports `payload.execution_preview` for single runs and `payload.batch_preview.backend_plan.tasks[task_id]` for batches.
- Run manifests (`revisions/manifest_*.json`) record the actual backend, precision, fallback status, and CUDA library SHA-256 digests in `provenance.fast_cuda_execution` and `provenance.model.effective_kernel_policy`.
- When execution stats are present, the `Execution Backend` section of exported `report.md` also reports the actual implementation, backend, precision, and fallback status.
- The AlphaFold 3 trunk rejects `float64` in `model_compute_dtype`, `model_weights_storage_dtype`, `param_dtype`, and `output_dtype` with `CONFIG` (exit `2`). Setting `loss_dtype = "float64"` is allowed when the other precision fields are supported.

## Configuration files

Configs are UTF-8 TOML (`version = 1`) files or equivalent Python mappings validated against `hallucination_lab.config.CONFIG_SCHEMA`. See [Parameter reference](parameter-reference.md) for field definitions.

- Overrides (`--set KEY=TOML_VAL`) take precedence over the config file, and the config file takes precedence over `version = 1` defaults.
- Relative paths inside a TOML file resolve against that file's directory.
- Relative paths in inline dicts or overrides resolve against `cwd` or `inputs["base_dir"]`.
- Config files and `batch_manifest.json` reject `loss_impl`, `eval_loss_impl`, and `optimizer_impl`. Supply extension locators at invocation time via CLI flags or `ExtensionBindings`.
- On `resume`, pass the original extension bindings again. The engine verifies them against the recorded `locator` and `identity_digest` instead of importing paths from disk.

## Custom losses and optimizers

You supply the task loss (and optionally a custom optimizer) while the engine runs differentiation, sequence updates, and checkpointing.

### Implementing a custom loss

Implement a `metadata` property returning `LossMetadata`, a `compute(loss_input: LossInput) -> LossOutput` method, and a factory function accepting `**params` from `[loss.params]`.

```python
import jax.numpy as jnp
from hallucination_lab.contracts import DiffDeclaration, LossInput, LossMetadata, LossOutput


class MyContactLoss:
    def __init__(self, *, weight: float = 1.0) -> None:
        self._weight = float(weight)
        self._metadata = LossMetadata(
            loss_id="mypkg.my_contact_loss",
            loss_version="1.0.0",
            params={"weight": self._weight},
            term_descriptions={"neg_contact": "Negative mean valid-pair contact probability."},
            direction="minimize",
            comparability_scope="mypkg.my_contact_v1",
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )

    @property
    def metadata(self) -> LossMetadata:
        return self._metadata

    def compute(self, loss_input: LossInput) -> LossOutput:
        vals = []
        for sid in sorted(loss_input.states):
            dgram = loss_input.states[sid].distogram
            mask = dgram.pair_valid_mask.astype(jnp.float32)
            vals.append(-jnp.sum(dgram.contact_probs * mask) / jnp.maximum(jnp.sum(mask), 1.0))
        neg_contact = sum(vals) / jnp.asarray(len(vals), dtype=jnp.float32)
        total = jnp.asarray(self._weight, dtype=jnp.float32) * neg_contact
        return LossOutput(total_loss=total, terms={"neg_contact": neg_contact}, metadata=self._metadata)


def build_my_loss(weight: float = 1.0) -> MyContactLoss:
    return MyContactLoss(weight=weight)
```

Declare the matching identity in your TOML config.

```toml
[loss]
id = "mypkg.my_contact_loss"
version = "1.0.0"
direction = "minimize"
comparability_scope = "mypkg.my_contact_v1"

[loss.params]
weight = 1.0
```

Bind the implementation at runtime.

- On the CLI, pass `--loss-impl mypkg.losses:build_my_loss` (and optionally `--eval-loss-impl` or `--optimizer-impl`).
- In Python, pass `extensions=hl.ExtensionBindings(opt_loss=hl.ExtensionRef("mypkg.losses:build_my_loss"), ...)`.

### Extension rules

- Optimization losses must set `direction = "minimize"`.
- Evaluation losses must read only discrete and distogram outputs, never continuous `design_vars`, soft probabilities, or schedule parameters. Both `score` and `EvalProtocol` use the evaluation loss to rank candidates for `best`, while `final` is always the last completed step.
- Built-in optimizers are `hallucination_lab.adam` (`1.0.0`) and `hallucination_lab.sgd` (`1.0.0`). See [`examples/engine/custom_extensions.py`](../examples/engine/custom_extensions.py) for a custom optimizer (`ClippedRMSPropOptimizer`) with reversible checkpoint state.
- Passing live Python instances in `ExtensionBindings` works for `check`, `score`, and `run`, but marks the run `resumable = false`. Calling `checkpoint` or `resume` on that run fails with `CONTRACT` (exit `4`). Pass an importable `ExtensionRef("pkg.mod:factory")` when you need checkpoints or resume.

## Snapshots, resume, control, and export

A plain `run` does not write snapshots automatically. Call `checkpoint` during an active run to request a snapshot under `snapshots/snap_XXXXXX/`.

The snapshot is written after evaluation through step `k` completes. It stores `design_vars.npz`, optimizer/schedule/RNG state, hard decisions, parent history `[0..k]`, and `snapshot.json`.

Both `checkpoint` and `stop` queue control requests on an active run and return `ACCEPTED`. Use `status` to inspect `payload.snapshots` and `payload.control_requests`.

- Duplicate pending requests of the same type share `payload.control_request_id`, while each call receives its own top-level `request_id`.
- When both `checkpoint` and `stop` are pending, `checkpoint` runs before `stop`.
- If the run finishes before a queued request runs, its entry in `payload.control_requests` can be recorded as `REJECTED`.
- After a run finishes, `stop` reads and returns the existing run state without changing it. Calling `checkpoint` on a finished run fails with `CONTRACT` (exit `4`).
- Stopping an active run before the first result is saved produces `STOPPED` with `final = null`, `best = null`, and `exportable = false`.

Before writing an export bundle, `export` verifies artifact hashes and `best` ranking. It writes `export_manifest.json`, `summary.json`, `resolved_config.json`, `history.json`, and `distograms/*.npz`, plus `report.md` when `--format markdown` is set.

The `export` operation refuses `RUNNING`, `INTERRUPTED`, and `FAILED` runs. It also refuses `STOPPED` runs that ended before the first result was saved.

### Resume

Keep the original environment with the same `hallucination-lab` version, identical installed source code, backend settings, and extension bindings. Any mismatch fails with `INTEGRITY` (exit `4`).

The `resume` operation always writes to a new `--output` directory. It copies parent history into the new directory and leaves the parent run directory unchanged.

### Checkpoint and resume example

This example uses the `examples/engine/vhh_alfa.toml` job from [Getting started](getting-started.md).

```bash
# 1. While ./runs/vhh_probe is running, request a checkpoint and stop from a second terminal
hallucination-lab checkpoint --run-dir ./runs/vhh_probe
hallucination-lab stop --run-dir ./runs/vhh_probe

# 2. Check the confirmed snapshot ID (for example, snap_000002) once the run exits
hallucination-lab status --run-dir ./runs/vhh_probe

# 3. Resume into a new output directory with the same extension bindings
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
PYTHONPATH="$PWD" hallucination-lab resume \
  --run-dir ./runs/vhh_probe \
  --snapshot-id snap_000002 \
  --output ./runs/vhh_probe_resumed \
  --loss-impl examples.engine.probe_loss:build_distogram_bin_probe
```
