# Running and batching

Use `hl check` to validate and preview, `hl run` for one task or a sequential batch, `--resume` to continue an unfinished run, and `hl status` to inspect live or saved progress.

## Check before running

```bash
hl check my-run.toml
```

**AI prompt · Check a task without running**

```text
Activate .venv in the repository root and run `hl check my-run.toml`. Report the planned action, resolved inputs, planned backend, step count, output directory, and readiness message. Do not run the task and do not report this check as a run.
```

`hl check` is read-only. It prints one of four planned actions:

| Action | Meaning |
| --- | --- |
| `run` | Will start a new run in a fresh `runs/<name>` (or auto-numbered) folder. |
| `resume` | With `--resume`, will continue from the latest verified snapshot (`Resume from step <k>`). |
| `restart` | With `--resume`, no snapshot was saved before stopping; will start a fresh attempt inside the same folder. |
| `skip` | With `--resume`, the run is already `COMPLETED`. Running `hl run` with the same `--resume` writes any missing files without recomputing. |

A new run is ready only when the final line of `hl check` starts with `Native available` or `Native and Balanced CUDA available`. Without a GPU or model weights, `hl check` still validates inputs and exits `0` with a message such as `Static checks only`. `hl run` exits before execution if anything is missing.

## Run one task

```bash
hl run my-run.toml
```

<details>
<summary>AI prompt · Check and run one task</summary>

```text
Activate .venv in the Hallucination Lab repository root.
Run `hl check my-run.toml` first. Run `hl run my-run.toml` only if the final
line starts with `Native available` or `Native and Balanced CUDA available`.
Stop and report any other message such as `Static checks only` without
running. Wait for completion, verify the actual printed output directory,
check that report.md and sequences.fasta exist, and report the final status,
actual backend, and both file paths. Preserve any previous run folders. If it
fails, report the status and error.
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

Pass several TOML files to `hl run` to execute them sequentially on one GPU.

```bash
hl run trial-a.toml trial-b.toml
```

<details>
<summary>AI prompt · Run a batch of tasks</summary>

```text
Activate .venv in the Hallucination Lab repository root.
Verify that each requested TOML file exists and passes `hl check` (ask me only
if files or settings are missing; never overwrite prior runs). Then run the
batch in order, for example:
hl run trial-a.toml trial-b.toml
Wait for the batch to finish, read the printed batch_summary.json, and report
the overall batch status plus each task's status, output directory, report path,
and any failure reason.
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
Run `hl check` with `--resume` or `--resume DIR` first.
Confirm the matched directory and planned action.
If the action is `skip`, run `hl status` on that directory and confirm the
listed `report.md` and `sequences.fasta` paths match the actual files there.
If I only asked to check, report what you found and stop for any action.
Otherwise take only the matched action.
For `skip`, report the results and stop when those listed paths match the
actual files.
If either path is unlisted or files are incomplete, run `hl run` with the same
`--resume` or `--resume DIR` arguments to write them without recomputing.
For `resume` or `restart`, run `hl run` with the same `--resume` or
`--resume DIR` arguments.
Wait for `hl run` to finish and report the final status, step progress, and
verified file paths.
```

</details>

- Resume matches saved runs by task, name, backend, source TOML path, and config/input digest. Editing inputs or settings breaks the match so incompatible runs are not mixed.
- On `skip`, check `report.md` and `sequences.fasta` in the matched folder alongside `hl status`. If computation finished with missing files, run `hl run` with the same `--resume` to write them without recomputing.
- If multiple auto-numbered folders match the same task, pass `--resume runs/<name>-1` explicitly.
- For a batch, omit `DIR` and do not list the same TOML file twice: completed tasks are skipped, incomplete or failed tasks resume or restart in place, and `NOT_STARTED` tasks run fresh. A new `runs/batch-N/batch_summary.json` is written while keeping earlier summaries intact.

## Check progress (`hl status`)

`hl status` is strictly read-only. You can run it while a job is active—it reads confirmed records from `.internal/` without touching the model or GPU.

```bash
hl status runs/my-run
hl status runs/batch
```

**AI prompt · Check run or batch status**

```text
Activate .venv in the repository root and run `hl status runs/my-run` (or the run or batch directory I specify) in read-only mode. For `hallucination-lab batch`, read `batch_status` and `tasks` directly in `batch_summary.json`. Report status, step progress, actual backend, liveness, and any error without modifying files or resubmitting the job.
```

For a single run, `hl status` prints the status (`RUNNING`, `COMPLETED`, `INTERRUPTED`, `STOPPED`, `FAILED`), backend summary, step count (`Step k/N`), Final and Best steps and scores, output paths once published, and `Liveness` (`alive`, `ended`, `lost`, or `unconfirmed`). For a batch folder, it prints the batch status and refreshes any currently active task. For `hallucination-lab batch`, read `batch_status` and `tasks` directly in `batch_summary.json`.

## Engine batch queues

For lower-level `version = 1` queues (`batch.toml`), multi-seed expansion (`--seeds`), custom extension bindings (`--bind-loss`, `--bind-optimizer`), or Python `ResidentRuntime` cache reuse via `hallucination-lab batch`, see [Engine examples](../../examples/engine/README.md), [CLI reference](../reference/cli.md), and [Python API](../reference/api.md).

---

[Read your results](results.md) · [Example output](report.md) · [Troubleshooting](faq.md) · [CLI reference](../reference/cli.md)
