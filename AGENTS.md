# Agent guide

Read only the guide needed for the current request. Use commands and field names from the installed version.

| Request | Start here | Report |
| --- | --- | --- |
| Install or check setup | [Installation](docs/getting-started/install.md) | Active environment, `hl doctor --json` `status` (`Ready`, `Check only`, or `Missing`), `native`/`cuda`, and `message` |
| Choose a task | [Task index](examples/README.md) | One recommended task and the inputs still needed |
| Prepare inputs | Task README and [Inputs](docs/user-guide/inputs.md) | Saved config path, `inputs`, `backend`, `output_dir`, and missing fields |
| Run or resume a task | [Running tasks](docs/user-guide/running.md) | `hl check <file> --json` `ready` and `message`, printed output directory, final `status`, and `report.md` / `sequences.fasta` paths |
| Check status or results | [Read results](docs/user-guide/results.md) | Read-only `status` and `liveness`, actual backend, files present, Final and Best steps, and unfinished items |
| Develop or test code | [Developer guide](docs/developer-guide/README.md) and [Python API](docs/reference/api.md) | Public interfaces, module boundaries, and test results |

## Working with the user

Use existing files and ask only for missing details. Check the active environment before reinstalling. Create new task files with `hl init` and preserve the original inputs and results. Keep development caches and test outputs in `.tmp/`. See [Architecture](docs/developer-guide/architecture.md) and [Contributing](docs/developer-guide/contributing.md).

## Check status with `--json`

Use [structured output](docs/reference/cli.md) to distinguish a successful check from a completed run.

- Read `status`, `native`, `cuda` and `message` from `hl doctor --json`.
- Check `action` and `ready` with `hl check <file> --json`. If validation fails, report `error.message`. If `ready` is false, report `message`. Proceed only when `ready` is true.
- Use `hl status <dir> --json` for read-only queries. For `RUNNING` tasks, check `liveness` to see whether the process is still active. For stopped or failed tasks, read `stop_reason` and `error`.
- For completed runs, verify `report_path` and `sequences_path` against the files on disk. A requested resume can restore missing files with `--resume`. Keep status checks read-only.
- For a batch, inspect each entry in `tasks` for its status, liveness and errors. Separate unfinished tasks from completed runs. A null `liveness` means no process information is available. Before reading a report, match the run’s `attempt` to the batch entry and use only paths returned for that attempt.
- For the lower-level `hallucination-lab` CLI, read `request_status`, `run_status` and `payload.batch_status` in the JSON receipt. For engine batches, read `batch_status` and `tasks` directly in `batch_summary.json`.

Cite verified file paths and the next action. Omit credentials, model weight contents, and private research data.
