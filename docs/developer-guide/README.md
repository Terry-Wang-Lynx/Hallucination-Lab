# Developer guide

The seven built-in tasks and full `version = 1` engine configurations share one command-line tool (`hl`) and one Python interface (`Task`, `load`, `open_run`, `ExtensionRef`, `ResidentRuntime`).

## Choose an interface

| Goal | Start here | What you get |
| --- | --- | --- |
| Check a task file, run batches, or inspect saved runs | [`hl` commands](../reference/cli.md) | A readable plan, live status, or JSON output |
| Integrate tasks, custom losses, scoring, or exports in Python | [`hl.Task`, `hl.load`, `hl.open_run`](../reference/api.md) | A plan dictionary, `RunResult`, or `StepRecord` |
| Configure full `version = 1` engine settings directly | [Engine examples](../../examples/engine/README.md) and [configuration fields](../reference/parameters.md) | Full TOML files or `hl.Task("engine", ...)` mappings |

## Follow a result back to the code

- [Architecture](architecture.md) follows a task from the input file through validation, model execution, and storage. It also explains where to look for a backend fallback.
- The [mathematics guide](math.md) explains the axes, distance bins, gradients, and ranking rules behind [Final and Best](../user-guide/results.md).
- The [contributing guide](contributing.md) maps the source tree to the test suite and explains how to check changes in an isolated development environment.

[All documentation](../README.md)
