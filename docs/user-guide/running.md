# Running and batching

Use `hl check` to validate and preview, `hl run` for one task or a sequential batch, `--resume` to continue an unfinished run, and `hl status` to inspect live or saved progress.

## Check before running

```bash
hl check my-run.toml
```

**AI prompt · Check a task without running**

```text
Activate .venv in the repository root and run `hl check my-run.toml --json`. Report `action`, `inputs`, `backend`, `total_steps`, `output_dir`, `ready`, and `message`. Do not run the task or report this check as a run.
```

`hl check` is read-only. It prints one of four planned actions:

| Action | Meaning |
| --- | --- |
| `run` | Will start a new run in a fresh `runs/<name>` (or auto-numbered) folder. |
| `resume` | With `--resume`, will continue from the latest verified snapshot (`Resume from step <k>`). |
| `restart` | With `--resume`, no snapshot was saved before stopping; will start a fresh attempt inside the same folder. |
| `skip` | With `--resume`, the run is already `COMPLETED`. Running `hl run` with the same `--resume` writes a missing report or FASTA file without recomputing. |

Without a GPU or model weights, `hl check` still validates inputs and exits `0`. Confirm readiness before running—for scripts or agents, run `hl check my-run.toml --json` and check that `ready` is `true` (otherwise read `message`). `hl run` exits before execution if anything is missing.

## Run one task

```bash
hl run my-run.toml
```

<details>
<summary>AI prompt · Check and run one task</summary>

```text
Activate .venv in the Hallucination Lab repository root.
Run `hl check my-run.toml --json` first. Run `hl run my-run.toml` only if
`ready` is true.
If validation fails, report `error.message` and stop. If `ready` is false, report `message` and stop. Wait for completion, verify report.md and sequences.fasta in the printed
output directory, and report the final status, actual backend, and both paths.
Preserve previous run folders. If it fails, report the status and error.
```

</details>

The first run writes to `runs/<name>/`. Running the same file again without `--resume` never overwrites existing folders—it automatically creates `runs/<name>-1/`, `runs/<name>-2/`, and prints the actual `Output` directory before starting. Use distinct `name` values when you want separate experiments to stay easy to recognize.

## Choose a backend

By default (`--backend auto`), Hallucination Lab uses `cuda` (`balanced_cuda`) when the task config and local installation support it, and falls back to `native` (JAX) otherwise. Pin a backend with `--backend` (or set `backend` in the TOML file):

| Option | Behavior |
| --- | --- |
| `auto` | Default. Picks `cuda` if supported and installed; otherwise selects `native`. |
| `native` | Pins the reference Native JAX path. |
| `cuda` | Pins `balanced_cuda`. Fails during `hl check` / before starting if incompatible or unavailable, rather than falling back. |

Advanced engine backends (`balanced_cuda`, `balanced_jax`, `fast`) are also accepted; see [Parameter reference](../reference/parameters.md) and [CUDA setup](../../cuda/README.md).

```bash
hl run my-run.toml --backend native
```

**AI prompt · Run with Native**

```text
Activate .venv in the repository root and run `hl run my-run.toml --backend native`. Wait for completion and report the final status, actual backend, and paths to report.md and sequences.fasta. Preserve existing runs.
```

## Run multiple tasks in order

Pass several TOML files to `hl run` to execute them sequentially on one GPU. `hl run` automatically shares a single `ResidentRuntime` across the batch, reusing compatible model weights, CUDA runtime state, and compiled caches between tasks.

```bash
hl run trial-a.toml trial-b.toml
```

<details>
<summary>AI prompt · Run a batch of tasks</summary>

```text
Activate .venv in the Hallucination Lab repository root.
Check each TOML file with `hl check <file> --json`. Ask only for missing inputs.
Stop on a validation error (`error.message`) or a non-ready task (`message`).
Once all tasks are ready, run the batch in order (e.g. `hl run trial-a.toml trial-b.toml`). When done,
run `hl status <batch-dir> --json` and report batch `status` plus each item in
`tasks` (`status`, `liveness` when available, `output_dir`, `report_path`, `error`).
```

</details>

- Each task writes to its own `runs/<name>/` (auto-numbered if occupied).
- The batch writes a live summary to `runs/batch/batch_summary.json` (later batches auto-number to `runs/batch-1/`, `runs/batch-2/`, and the path is printed at startup as `Batch summary ...`).
- **Task or write error**: records the error separately, keeps any completed or partial task state, and continues with later tasks. The batch ends with status `COMPLETED_WITH_FAILURES` and exit code `1`.
- **Interrupt (`Ctrl-C` / signal)**: saves a checkpoint for the active task if possible and stops the batch with status `INTERRUPTED` (exit `130`); remaining tasks stay `NOT_STARTED`.
- **Early stop**: stops the batch with status `STOPPED` (exit `1`).

## Resume unfinished runs

Preview what `--resume` will match first:

```bash
hl check my-run.toml --resume
```

Then run the command that matches your case.

Auto-match one saved run:

```bash
hl run my-run.toml --resume
```

Specify a folder when multiple runs match:

```bash
hl run my-run.toml --resume runs/my-run-1
```

Resume a batch in order:

```bash
hl run --resume trial-a.toml trial-b.toml
```

<details>
<summary>AI prompt · Check and resume a run</summary>

```text
Activate .venv in the Hallucination Lab repository root.
Run `hl check <file> --resume --json` (or `--resume DIR --json`) and confirm
`output_dir`, `action`, `ready`, and `message`.
If `action` is `skip`, run `hl status <dir> --json` and verify `report_path`
and `sequences_path` match actual files there.
If I only asked to check, report what you found and stop.
Otherwise: for `skip`, stop once both files match, or run `hl run` with the
same `--resume` arguments to regenerate the report and FASTA file without recomputing. For
`resume` or `restart`, run `hl run` with the same `--resume` arguments only if
`ready` is true (else report `message` and stop). Report final status, step
progress, and verified file paths.
```

</details>

- Resume matches saved runs by task, name, backend, resolved configuration, prepared inputs, weights, and resumable extension references (stored in `task.json`). Editing inputs or settings breaks the match so incompatible runs are not mixed.
- On `skip`, check `report.md` and `sequences.fasta` in the matched folder alongside `hl status`. If computation finished without a report or FASTA file, run `hl run` with the same `--resume` to write them without recomputing.
- If multiple auto-numbered folders match the same task, pass `--resume runs/<name>-1` explicitly.
- For a batch, omit `DIR` and list each task file once. Each task looks for a matching run across batches. Completed runs are reused, unfinished runs resume or restart in place, and unmatched tasks start fresh. A new `runs/batch-N/batch_summary.json` is written while keeping earlier summaries intact.

## Check progress (`hl status`)

`hl status` is strictly read-only. You can run it while a job is active—it reads `summary.json`, `history.json`, and the `.lock` file in the run directory (or `batch_summary.json` for a batch) without touching the model or GPU.

```bash
hl status runs/my-run
hl status runs/batch
```

**AI prompt · Check run or batch status**

```text
Activate .venv in the repository root and run `hl status runs/my-run --json` (or the run/batch directory I specify) in read-only mode. Report `status`, `liveness` (or each item in `tasks`), step progress, actual backend, and any error without modifying files or resubmitting.
```

For a single run, `hl status` prints the status (`RUNNING`, `COMPLETED`, `INTERRUPTED`, `STOPPED`, `FAILED`), backend summary, step count (`Step k/N`), Final and Best steps and scores, and output paths once published. While `status` is `RUNNING`, it also reports `Liveness` (`alive` if the writer still holds `.lock`, or `dead` if the process exited unexpectedly; omitted / `null` once finished). For an `hl run` batch folder, it prints the batch status, refreshes any active task, and shows per-task `Liveness` when available. Pass `--json` after `hl status` for structured output (`status`, `liveness`, or batch `tasks`).

## Programmatic batches and runtime reuse

To run sequential tasks in Python with custom losses, optimizers, or `ExtensionRef` bindings while sharing weights, CUDA runtime state, and compiled caches, pass `runtime=ResidentRuntime()` to `task.run()` or `task.score()`. To request a checkpoint or graceful stop for an active saved run from Python, use `hl.checkpoint(path)` and `hl.stop(path)`. See [Python API](../reference/api.md) and [Engine examples](../../examples/engine/README.md).

---

[Read your results](results.md) · [Example output](report.md) · [Troubleshooting](faq.md) · [CLI reference](../reference/cli.md)
