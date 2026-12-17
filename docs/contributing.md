# Contributing and Testing

[Back to README](../README.md) · [Getting Started](getting-started.md) · [Core Math](core-math.md) · [Examples](../examples/README.md) · [Repository Rules](../AGENTS.md)

## Testing

The public test suite under `tests/` needs only Python 3.12, `pytest`, and `numpy`. It does not require a GPU, AlphaFold 3, or model weights.

In a Python 3.12 environment, install the package without heavy dependencies and add the test tools.

```bash
python -m pip install --no-deps -e .
python -m pip install "pytest>=8" "numpy>=2.4.1,<3"
```

Run the public test suite from the repository root.

```bash
python -m pytest -q
```

Continuous integration runs the same suite against the built wheel and checks packaging and isolated installation in [`.github/workflows/tests.yml`](../.github/workflows/tests.yml).

Maintainers keep the extended test suite and its run instructions in a separate archive, and it is not needed to run the public tests.

## Where to start

Source files below live under `src/hallucination_lab/`, and test files live under `tests/`.

| Area | Source files | Tests |
| --- | --- | --- |
| Config defaults | `config/schema.py`, `config/validation.py`, `config/resolve.py`, `contracts/base.py` | `test_cli_and_config.py`, `test_example_configs.py` |
| CLI errors | `cli.py`, `contracts/base.py`, `runtime/diagnostics.py`, `api/operations.py` | `test_cli_and_config.py`, `test_diagnostics.py` |
| Interrupt recovery | `runtime/lifecycle.py`, `storage/store.py`, `storage/io.py`, `runtime/batch.py` | `test_recovery_and_batch.py`, `test_interruption.py`, `test_results_selection.py` |
| Install and imports | `__init__.py`, `contracts/__init__.py` | `test_install_and_imports.py`, `release/verify_install.py` |

## Before opening a pull request

Follow the repository boundaries in [AGENTS.md](../AGENTS.md). Update [Parameter Reference](parameter-reference.md) when changing config fields, and rebuild with `bash cuda/build.sh --arch 89 build/cuda` if you change files under `cuda/` (see [CUDA setup](../cuda/README.md)).
