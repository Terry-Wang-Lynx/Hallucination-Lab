# Developer guide

The seven built-in tasks share a Python interface and a command-line tool. A separate engine interface handles versioned configuration, extensions, control requests and exports.

## Choose an interface

| Goal | Start here | What you get |
| --- | --- | --- |
| Check a task file or inspect a saved run | [`hl` commands](../reference/cli.md) | A readable plan or status |
| Integrate tasks with Python | [`hl.Task`, `hl.load`, `hl.open_run`](../reference/api.md) | A plan dictionary or a `RunResult` |
| Work with the engine directly | [Engine examples](../../examples/engine/README.md) and [configuration fields](../reference/parameters.md) | A `Receipt` for each `Request` |

The names can be easy to mix up in Python. With `import hallucination_lab as hl`, `task.check()` previews one task, while `hl.check(request)` validates a lower-level operation. The [Python reference](../reference/api.md) describes the return types, callbacks and errors for both.

## Follow a result back to the code

- [Architecture](architecture.md) follows a task from the input file through validation, model execution and storage. It also explains where to look for a backend fallback.
- The [mathematics guide](math.md) explains the axes, distance bins, gradients and ranking rules behind [Final and Best](../user-guide/results.md).
- The [contributing guide](contributing.md) maps the source tree to the test suite and explains how to check changes in an isolated development environment.

[All documentation](../README.md)
