# Agent guide

Read only the guide needed for the current request. Use commands and field names from the installed version.

| Request | Start here | Report |
| --- | --- | --- |
| Install or check setup | [Installation](docs/getting-started/install.md) | Active environment, `hl doctor` status (`Ready`, `Check only`, or `Missing`), available backends, and any gaps |
| Choose a task | [Task index](examples/README.md) | One recommended task and the inputs still needed |
| Prepare inputs | Task README and [Inputs](docs/user-guide/inputs.md) | Saved config path, resolved input files, missing fields, and planned output directory |
| Run or resume a task | [Running tasks](docs/user-guide/running.md) | `hl check` readiness, printed output directory, final status, and `report.md` / `sequences.fasta` paths |
| Check status or results | [Read results](docs/user-guide/results.md) | Read-only status, actual backend, files present, Final and Best steps, and unfinished items |
| Develop or test code | [Developer guide](docs/developer-guide/README.md) and [Python API](docs/reference/api.md) | Public interfaces, module boundaries, and test results |

## Working with the user

Start from the user's goal and existing files, and ask only for missing details. Check an existing `.venv` with `hl doctor` before reinstalling. When asked to run a task, create a new config without overwriting existing files (`hl init` writes `<name>.toml` unless `-o` is passed), run `hl check` to confirm readiness, run `hl run`, and verify outputs in the printed output directory (reruns with the same name number as `runs/<name>-1/`, etc.).

Keep original inputs and prior results intact. Keep temporary caches and test outputs in `.tmp/` when developing; see [Architecture](docs/developer-guide/architecture.md) and [Contributing](docs/developer-guide/contributing.md) for code boundaries and test commands.

## Check a run

Never report `hl doctor` or `hl check` as a completed run. Both are read-only checks; `hl check` exits `0` even when `ready` is false, so read its message before running.

Keep status checks and report inspection read-only. Use `hl status <dir>` for saved runs and `hl run` batches:

- `RUNNING`: job is in progress; check the reported `Liveness`.
- `COMPLETED` or `skip`: report finished results only when `hl status` lists `report.md` and `sequences.fasta` matching the files in that directory. If either path is unlisted or files are incomplete, run `hl run` with the same `--resume` or `--resume DIR` to write them without recomputing. If the user only asked to check, report and stop for any action.
- `STOPPED`, `INTERRUPTED`, or `FAILED`: report the stop reason or error and any available records.
- `hl run` batches: inspect every entry in `batch_summary.json` (batch status can be `RUNNING`, `COMPLETED`, `COMPLETED_WITH_FAILURES`, `STOPPED`, or `INTERRUPTED`, with per-task statuses including `NOT_STARTED` and `CHECKED`) and separate finished from unfinished runs. Write errors are recorded separately with batch status `COMPLETED_WITH_FAILURES`.
- Lower-level `hallucination-lab` CLI: exit `0` returns a JSON `Receipt` on `stdout`, not guaranteed task success; inspect `request_status`, `run_status`, and `payload.batch_status` ([CLI reference](docs/reference/cli.md)). For `hallucination-lab batch`, read `batch_status` and `tasks` directly in `batch_summary.json`.

Cite verified file paths and the next action. Omit credentials, model weight contents, and private research data.
