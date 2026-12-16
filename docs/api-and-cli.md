# API & CLI

[README](../README.md) · [Getting Started](getting-started.md) · [Batch Runtime](batch-runtime.md) · [Parameter Reference](parameter-reference.md) · [Troubleshooting](known-limitations.md)

The Python package (`hallucination_lab`) and CLI (`hallucination-lab` or `python -m hallucination_lab`) expose the same 9 operations, `Request` and `Receipt` schemas, validation order, and exit codes.

## Operations

| Operation | Python API | CLI subcommand | Behavior |
|---|---|---|---|
| Preflight | `hl.check(req, ...)` | `hallucination-lab check --operation <op> ...` | Read-only check; writes no files and runs no model forward passes. |
| Score | `hl.score(req, ...)` | `hallucination-lab score --config FILE (--candidate FILE \| --var-seq VAR=SEQ) ...` | Pure-hard evaluation of one candidate; creates no run directory and no `final`/`best`. |
| Run | `hl.run(req, ...)` | `hallucination-lab run --config FILE --output DIR ...` | Creates a new output directory and runs optimization to a terminal state. |
| Status | `hl.status(req)` | `hallucination-lab status --run-dir DIR` | Read-only check of run state, manifest digests, and indexed artifacts. |
| Checkpoint | `hl.checkpoint(req)` | `hallucination-lab checkpoint --run-dir DIR` | Queues an idempotent `ACCEPTED` checkpoint request on an active run (`ACCEPTED` does not mean written yet). |
| Resume | `hl.resume(req, ...)` | `hallucination-lab resume (--snapshot REF \| --run-dir DIR --snapshot-id ID) --output DIR ...` | Verifies snapshot hashes and compatibility read-only, then resumes into a new directory without modifying the parent. |
| Stop | `hl.stop(req)` | `hallucination-lab stop --run-dir DIR` | Requests graceful early stop on an active run; terminal runs are left unchanged. |
| Export | `hl.export(req)` | `hallucination-lab export --run-dir DIR --output DIR [--format json\|markdown]` | Read-only on the source run; writes a verified bundle (`summary.json`, `history.json`, `distograms/`, optional `report.md`). |
| Batch | `hl.batch(req, ...)` | `hallucination-lab batch (--batch-config FILE \| --config FILE --seeds ...) --output DIR ...` | Runs a sequential queue on one GPU with per-task isolation and resume; see [Batch runtime](batch-runtime.md). |

Use `hl.execute(req, ...)` to dispatch any `Request` dynamically.

## Output format and exit codes

- Exit `0`: `stdout` contains one JSON `Receipt`; logs go to `stderr`.
- Exit `1`–`5`: `stdout` is empty; `stderr` contains one JSON error `Receipt`.

| Exit code | Error codes | Typical cause |
|---:|---|---|
| `0` | — | Request succeeded (`DONE`, `ACCEPTED`, or `REJECTED`). For `batch` with `continue_on_error = true`, also check `payload.batch_status` and `run_status`. |
| `1` | `INTERNAL` | Unexpected internal error. |
| `2` | `USAGE`, `CONFIG` | Invalid CLI flags, compute overrides on manifest-only batch resume, TOML syntax or type error, invalid schema version, or unsupported precision profile on the AlphaFold 3 trunk. |
| `3` | `READ`, `DESTINATION` | Missing or unreadable input, config, or weights file; existing or unwritable destination directory; or a resubmitted batch config whose `queue_digest` conflicts with an existing `batch_manifest.json`. |
| `4` | `CONTRACT`, `INTEGRITY` | Extension metadata mismatch, non-resumable live extension passed to `checkpoint` or `resume`, mismatched snapshot or manifest digest, or incompatible version, backend, or precision on resume. |
| `5` | `EXECUTION` | Runtime failure, non-finite loss or gradient, or `SIGINT`/`SIGTERM` interruption. |

Validation runs in fixed order: `USAGE` → `READ` → `CONFIG` → `CONTRACT` → `INTEGRITY` → `DESTINATION` → `EXECUTION`. Errors within a stage are sorted by field path.

## Backends and precision

CLI flags map directly to `[precision]` and `[model]` config fields and share the same defaults in Python and CLI:

| CLI flag / config key | Values | Default | Notes |
|---|---|---|---|
| `--precision` / `precision.tier` | `balanced`, `native`, `fast` | `balanced` | Compute tier: `balanced` (Balanced CUDA), `native` (unaccelerated AlphaFold 3 JAX reference), `fast` (FP8 prefix path). |
| `--implementation` / `model.implementation` | `balanced_cuda`, `native`, `balanced_jax`, `fast` | `balanced_cuda` | Explicit backend implementation. |
| `--execution-mode` / `model.execution_mode` | `auto`, `speed`, `memory` | `auto` | VJP selector on accelerated tiers when `run.vjp_mode = "auto"`: `auto` uses `joint` for 1–2 states and `two_pass` for `>= 3` states; `speed` uses `joint`; `memory` uses `joint` for 1 state and `two_pass` for `>= 2` states. Explicit `run.vjp_mode` (`joint` or `two_pass`) overrides it. Under `native`, `run.vjp_mode = "auto"` uses `joint` for 1 state and `two_pass` for `>= 2` states, and `execution_mode` is recorded as metadata only. |
| `--cuda-grad-precision` / `model.cuda_grad_precision` | `tf32`, `bf16`, `fp32` | `tf32` (`balanced_cuda`), `bf16` (`fast`) | Precision for both forward and backward passes of the differentiable final CUDA recycle (`libsbp_af3_grad_r10.so`). Rejected on `native` and `balanced_jax`. |

Runtime rules:

- Recycle differentiation: omitting `recycle_grad_mode` in schedule phases resolves to `last_only` on `balanced_cuda` and `fast` (FP16/BF16 non-differentiable prefix plus differentiable final pass) and `full` on JAX backends. Explicit `recycle_grad_mode = "full"` falls back to JAX when `recycle_count > 0` (when `recycle_count = 0`, no recycle prefix exists).
- Multi-recycle MSA: when `recycle_count > 0` and `model.num_msa > 1`, native CUDA requires `model.msa_sampling = "fixed"`. Leaving `model.msa_sampling = "af3"` falls back to JAX to preserve per-recycle MSA sampling.
- Preflight plan vs. actual backend: `check` previews the backend from configuration alone (`payload.execution_preview` for single runs, `payload.batch_preview.backend_plan.tasks[task_id]` for batches) and does not check whether CUDA `.so` files are present. Check `provenance.fast_cuda_execution` and `provenance.model.effective_kernel_policy` in `revisions/manifest_*.json` to see the actual runtime backend, precision, fallback status, and CUDA library SHA-256 digests. Exported `report.md` (`Execution Backend`) prints the actual implementation, backend, precision, and fallback status when execution stats are present.
- Float64 support: the AlphaFold 3 trunk rejects `float64` in `model_compute_dtype`, `model_weights_storage_dtype`, `param_dtype`, and `output_dtype` (`CONFIG`, exit `2`). `loss_dtype = "float64"` is allowed when the other precision fields are supported.

## Configuration files

Configs are UTF-8 TOML (`version = 1`) files or equivalent Python mappings validated against `hallucination_lab.config.CONFIG_SCHEMA` (see [Parameter reference](parameter-reference.md)).

- Precedence: overrides (`--set KEY=TOML_VAL`) > config file > `version = 1` defaults.
- Relative paths: paths inside a TOML file resolve against that file's directory; paths in inline dicts or overrides resolve against `cwd` (or `inputs["base_dir"]`).
- Extension bindings stay outside config files: `loss_impl`, `eval_loss_impl`, and `optimizer_impl` are rejected inside config files and `batch_manifest.json`. Supply extension locators at invocation time via CLI flags or `ExtensionBindings`. On `resume`, pass the original extension bindings again; the engine verifies them against the recorded `locator` and `identity_digest` instead of importing paths from disk.

## Custom losses and optimizers

You supply the task loss (and optionally a custom optimizer) while the engine runs differentiation, sequence updates, and checkpointing.

### Implementing a custom loss

Implement a `metadata` property returning `LossMetadata`, a `compute(loss_input: LossInput) -> LossOutput` method, and a factory function accepting `**params` from `[loss.params]`:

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

Declare the matching identity in your TOML config:

```toml
[loss]
id = "mypkg.my_contact_loss"
version = "1.0.0"
direction = "minimize"
comparability_scope = "mypkg.my_contact_v1"

[loss.params]
weight = 1.0
```

Bind the implementation at runtime:

- CLI: `--loss-impl mypkg.losses:build_my_loss` (and optionally `--eval-loss-impl`, `--optimizer-impl`).
- Python: `extensions=hl.ExtensionBindings(opt_loss=hl.ExtensionRef("mypkg.losses:build_my_loss"), ...)`.

### Extension rules

- Optimization losses must set `direction = "minimize"`.
- Evaluation losses (used by `score` and `EvalProtocol` to rank candidates for `best`; `final` is always the last completed step) must read only discrete and distogram outputs—never continuous `design_vars`, soft probabilities, or schedule parameters.
- Built-in optimizers are `hallucination_lab.adam` (`1.0.0`) and `hallucination_lab.sgd` (`1.0.0`). See [`examples/custom_extensions.py`](../examples/custom_extensions.py) for a custom optimizer (`ClippedRMSPropOptimizer`) with reversible checkpoint state.
- Passing live Python instances in `ExtensionBindings` works for `check`, `score`, and `run`, but marks the run `resumable = false` and fails `checkpoint` or `resume` with `CONTRACT` (exit `4`). Pass an importable `ExtensionRef("pkg.mod:factory")` when you need checkpoints or resume.

## Snapshots, resume, control, and export

- Snapshots (`snapshots/snap_XXXXXX/`): a plain `run` does not write snapshots automatically. Issue `checkpoint` during an active run; the snapshot is written once evaluation through step `k` completes and stores `design_vars.npz`, optimizer/schedule/RNG state, hard decisions, parent history `[0..k]`, and `snapshot.json`.
- Control requests (`checkpoint`, `stop`): duplicate pending requests reuse the same `request_id`. When both are pending, `checkpoint` runs before `stop`. Completed runs reject late control requests. Stopping before `commit 0` finishes produces `STOPPED` with `final = null`, `best = null`, and `exportable = false`.
- Export (`export`): writes `export_manifest.json`, `summary.json`, `resolved_config.json`, `history.json`, `distograms/*.npz`, and `report.md` (with `--format markdown`). Refuses `RUNNING`, `INTERRUPTED`, `FAILED`, and zero-commit `STOPPED` runs, and verifies artifact hashes and `best` ranking before writing.

### Resume

Keep the original environment with the same `hallucination-lab` version, identical installed source code, backend settings, and extension bindings (mismatches fail with `INTEGRITY`, exit `4`). `resume` always writes to a new `--output` directory, copies parent history into it, and leaves the parent run directory unchanged.

### Checkpoint and resume example

Using the `examples/vhh_alfa_probe.toml` job from [Getting started](getting-started.md):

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
  --loss-impl examples.probe_loss:build_distogram_bin_probe
```
