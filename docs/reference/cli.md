# Command line

Use `hl` for the seven built-in tasks. Use `hallucination-lab` for engine requests and JSON receipts. The two commands have different options, output directories and exit codes.

## Built-in tasks · `hl`

```bash
hl --version
hl --help
hl init --help
```

**AI prompt · Inspect the installation**

```text
Show the installed `hl` version and available commands. Stop before creating any files.
```

| Command | Arguments and behavior |
| --- | --- |
| `hl doctor` | Checks dependencies, local resources and GPU access. `--model-path PATH` checks a specific checkpoint. Prints human-readable output (`Ready`, `Check only` or `Missing`), or JSON with `--json` (`status`, `native`, `cuda`, `weights_path`, `message`). |
| `hl init` | Creates a TOML without overwriting. Omit `--task KEY` for a menu. `--name NAME` defaults to `demo-KEY`. `-o FILE` or `--output FILE` defaults to `NAME.toml`. |
| `hl check FILE` | Previews one task without creating results. Prints planned action, backend, steps, inputs, output directory and message, or JSON with `--json` (including boolean `ready` and `message`). |
| `hl run FILE [FILE ...]` | Checks each task before execution. Multiple files run in order, with a separate batch summary under the current directory's `runs/`. |
| `hl status DIR` | Reads one saved task directory or an `hl run` batch directory (`batch_summary.json`). Batch view shows per-task `liveness` when available. `--json` prints structured output (`status`, `liveness`, and paths/records for a run, or `status` and `tasks` for a batch). |

Task keys are `denovo`, `binder`, `vhh`, `ligand_binder`, `pocket`, `multichain` and `sbp`. For `init`, select one of `--example`, `--custom` or `--length N` (de novo only). Omitting the mode prompts for input, with the example selected on Enter. Custom file paths are relative to the output TOML. See [inputs](../user-guide/inputs.md).

### Options for `check` and `run`

- `--backend NAME` overrides the file for this invocation. The task default is `auto`. Choices include `native`, `cuda` (alias for `balanced_cuda`), `balanced_cuda`, `balanced_jax` and `fast`. See [backend selection](../developer-guide/architecture.md).
- `--resume` searches for a matching run. `--resume DIR` selects a specific directory for one task. The preview distinguishes a new `run`, a completed result to `skip`, a `resume` from a snapshot and a `restart` without one. If a completed run has missing files, `hl run` with the same `--resume` writes them without recomputing.
- A multi-file resume rejects duplicate file paths. Tasks with no previous matching run can start fresh. Ordinary failures allow later tasks to proceed. A stop or interruption ends the queue. See [running and resuming](../user-guide/running.md).

### JSON output and exit codes for `hl`

Add `--json` to read a single JSON object from stdout.

- `hl doctor --json` reports environment `status` and available backends.
- `hl check FILE --json` returns `ready` after validation. If false, read `message`.
- `hl status DIR --json` reports the run or batch `status`. For a batch, inspect each entry in `tasks`. A null `liveness` means no process information is available. Use `attempt` to identify the current run after a resume.

For command errors, read `error.message`. Invalid arguments print usage to stderr and exit with code `2`.

| Code | Meaning |
| --- | --- |
| `0` | Command completed. `hl doctor` may still report `status: "Check only"`, `hl check` may report `ready: false` (read `message`), and `hl status` may report a `FAILED`, `STOPPED`, `INTERRUPTED`, or `COMPLETED_WITH_FAILURES` run/batch or `liveness: "lost"`. |
| `1` | `hl doctor` reported `Missing`, a command or validation error, a stopped task, or failures in `hl run`. |
| `2` | Argument parser error. |
| `130` | Interruption. |

## Engine interface · `hallucination-lab`

`python -m hallucination_lab` invokes the same engine CLI. The table lists the main arguments after the executable. Use an engine run directory wherever `--run-dir` appears. For a saved task directory, use `hl status`.

| Operation | Main arguments | Effect |
| --- | --- | --- |
| `check` | `--operation OP` and arguments for one of the other eight operations | Read-only validation without a model forward pass. |
| `score` | `--config FILE` and either `--candidate FILE` or repeated `--var-seq VAR=SEQ` | Scores a discrete candidate. No job directory, Final or Best. |
| `run` | `--config FILE --output DIR` | Creates a new engine directory. |
| `status` | `--run-dir DIR` | Reads state, manifest digests, indexed files and control requests. |
| `checkpoint` | `--run-dir DIR` | Queues a snapshot request on an active run. |
| `stop` | `--run-dir DIR` | Requests a graceful stop or reads the terminal state. |
| `resume` | `--output NEW` plus `--snapshot REF` or `--run-dir DIR --snapshot-id ID` | Verifies and restores a snapshot into a new directory. |
| `export` | `--run-dir DIR --output NEW [--format FORMAT]` | Verifies and exports JSON by default. `markdown` adds `report.md`. |
| `batch` | `--output DIR` plus `--batch-config FILE` or `--config FILE --seeds S1,S2` for a new queue | Runs a sequential queue in one GPU process. |

### Engine options

For `run`, `score` and `batch`, `--set KEY=TOML_VALUE` may repeat. The flags `--precision`, `--implementation`, `--execution-mode` and `--cuda-grad-precision` correspond to `precision.tier`, `model.implementation`, `model.execution_mode` and `model.cuda_grad_precision`. See [parameters](parameters.md) for valid values. A manifest-only batch resume rejects compute overrides.

Bind implementations at invocation with `--loss-impl`, `--eval-loss-impl` or `--optimizer-impl` and an importable `package.module:factory`. `score` accepts only the two loss flags. Repeat the original bindings on resume. [Engine examples](../../examples/engine/README.md) show the configuration and extensions together.

### Receipts and exit codes

A normal engine command writes one JSON `Receipt` to stdout on exit `0` and sends logs to stderr. Exits `1` through `5` leave stdout empty and send the error receipt to stderr. Help and version are exceptions. They print plain text to stderr and exit `0`.

| Code | Category | Typical cause |
| --- | --- | --- |
| `0` | `DONE` or `ACCEPTED` | Read `request_status`, `run_status` and, for batches, `payload.batch_status` separately. |
| `1` | `INTERNAL` | Unexpected internal error. |
| `2` | `USAGE`, `CONFIG` | Arguments, TOML syntax, schema, type or precision error. |
| `3` | `READ`, `DESTINATION` | Unreadable input, unusable destination or conflicting queue. |
| `4` | `CONTRACT`, `INTEGRITY` | Incompatible extension, snapshot or manifest. |
| `5` | `EXECUTION` | Runtime error, non-finite values or signal interruption. |

Validation proceeds in the order `USAGE → READ → CONFIG → CONTRACT → INTEGRITY → DESTINATION → EXECUTION`. Within a stage, errors are ordered by field path.

### Snapshot and export rules

An ordinary engine `run` writes no automatic snapshots. `ACCEPTED` means a control request is queued. Inspect `payload.control_requests` and `payload.snapshots` with `status` for confirmation. Duplicate pending requests share a control ID but have distinct request IDs. A pending checkpoint precedes a pending stop. A request overtaken by completion may be `REJECTED`. A checkpoint on a finished run fails with `CONTRACT`.

A confirmed `snapshots/snap_XXXXXX/` contains the variables, optimizer, schedule, random state, discrete decisions and snapshot metadata after a completed evaluation. Resume verifies compatibility with the original code, backend, precision and extensions. It copies the parent history through that step and leaves the parent unchanged.

Export checks hashes and ranking. It accepts completed runs and stopped runs with exportable results. Stopping before the first saved result leaves Final and Best empty. A bundle contains `export_manifest.json`, `summary.json`, `resolved_config.json`, `history.json` and `distograms/*.npz`, plus the optional Markdown report.

### Engine queue options

| Option | Behavior |
| --- | --- |
| `--resume-mode MODE` | `fresh` starts a new queue. `auto` and `skip_completed` reuse the original output directory, with the original bindings. Only `auto` can continue from a confirmed snapshot. |
| `--continue-on-error BOOL` | Defaults to `true`. With `false`, the first failed task ends the batch. |
| `--retry-failed BOOL` | Defaults to `false`. Set to `true` to retry eligible failures on resume. |

For `hallucination-lab batch`, read `batch_status` and `tasks` directly in `batch_summary.json`. For queue fields, retry limits and partial failures, see [engine batches](api.md).
