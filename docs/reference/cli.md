# Command line

`hl` is the command-line entry point for Hallucination Lab. `python -m hallucination_lab` invokes the same CLI. It runs both compact task files for the seven built-in tasks and full `version = 1` engine TOML files.

## Commands · `hl`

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
| `hl run FILE [FILE ...]` | Checks each task before execution. Multiple files run in order while sharing one `ResidentRuntime`, with a live batch summary under the current directory's `runs/`. |
| `hl status DIR` | Reads one saved task directory (`summary.json`, `history.json`, `.lock`) or an `hl run` batch directory (`batch_summary.json`). Batch view refreshes active tasks and shows per-task `liveness` when available. `--json` prints structured output (`status`, `liveness`, and paths/records for a run, or `status` and `tasks` for a batch). |

Task keys are `denovo`, `binder`, `vhh`, `ligand_binder`, `pocket`, `multichain` and `sbp`. For `init`, select one of `--example`, `--custom` or `--length N` (de novo only). Omitting the mode prompts for input, with the example selected on Enter. Custom file paths are relative to the output TOML. See [inputs](../user-guide/inputs.md).

### Options for `check` and `run`

- `--backend NAME` overrides the file for this invocation. If you set only low-level backend options, remove conflicting `compute_backend` or `cuda_grad_precision` values before switching. The task default is `auto`. Choices include `native`, `cuda` (alias for `balanced_cuda`), `balanced_cuda`, `balanced_jax` and `fast`. See [backend selection](../developer-guide/architecture.md).
- `--resume` searches for a matching run by task identity (`task.json`). `--resume DIR` selects a specific directory for one task. The preview distinguishes a new `run`, a completed result to `skip`, a `resume` from `checkpoint.npz` and a `restart` without one. If a completed run is missing its report or FASTA file, `hl run` with the same `--resume` writes them without recomputing.
- A bare `--resume` may precede the input files (for example `hl run --resume a.toml b.toml`). Multi-file resume rejects duplicate file paths and rejects `--resume DIR`. Tasks with no previous matching run start fresh. Ordinary failures allow later tasks to proceed (`COMPLETED_WITH_FAILURES`). A stop or interruption ends the queue. See [running and resuming](../user-guide/running.md).

### JSON output and exit codes

Add `--json` to `hl doctor`, `hl check`, or `hl status` to read a single JSON object from stdout.

- `hl doctor --json` reports environment `status`, `native`, `cuda`, `weights_path`, and `message`.
- `hl check FILE --json` returns `file`, `task`, `name`, `backend`, `output_dir`, `total_steps`, `inputs`, `execution_preview`, `resumable`, `action`, `attempt`, `resume_from_step`, `ready`, and `message`. If `ready` is false, read `message`.
- `hl status DIR --json` reports the run or batch `status`. For a single run, `liveness` is `"alive"` or `"dead"` while `status` is `"RUNNING"`, and `null` otherwise. For a batch, inspect each entry in `tasks`, and use `attempt` to match the run directory after a resume.

For command errors with `--json`, read `error.message` (and optional `error.code`, `error.phase`, `error.field`). Invalid arguments print usage to stderr and exit with code `2`.

| Code | Meaning |
| --- | --- |
| `0` | Command completed. `hl doctor` may still report `status: "Check only"`, `hl check` may report `ready: false` (read `message`), and `hl status` may report a `FAILED`, `STOPPED`, `INTERRUPTED`, or `COMPLETED_WITH_FAILURES` run/batch or `liveness: "dead"`. |
| `1` | `hl doctor` reported `Missing`, a command or validation error, a stopped task, or failures in `hl run`. |
| `2` | Argument parser error. |
| `130` | Interruption. |

## Full `version = 1` files and Python operations

`hl check` and `hl run` also accept full `version = 1` engine TOML files directly. If `task` is omitted, `hl` recognizes built-in tasks from `loss.id` and otherwise treats the file as `task = "engine"`. See [parameters](parameters.md) for all `version = 1` fields.

Operations that take Python objects or act on a run directory—binding custom losses or optimizers (`loss`, `extra_loss`, `eval_loss`, `optimizer`), scoring discrete sequences (`Task.score`), exporting a finished run (`RunResult.export`), requesting a checkpoint (`hl.checkpoint`), or stopping an active run (`hl.stop`)—are available in the [Python API](api.md). See [Engine examples](../../examples/engine/README.md) for lower-level configurations and custom extensions.
