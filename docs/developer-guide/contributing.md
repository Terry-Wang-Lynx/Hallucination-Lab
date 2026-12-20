# Contributing and tests

Use a separate Python 3.12 environment for software tests. The lightweight suite checks configuration, imports and saved records without model weights. Tests that need JAX may skip in this environment. A passing run here says nothing about GPU availability or model output.

## Set up a development environment

From the repository root, use a fresh directory under `.tmp/` and keep the [user installation](../getting-started/install.md) separate. The commands below assume a POSIX shell.

```bash
mkdir -p .tmp/cache .tmp/tmp
export TMPDIR="$PWD/.tmp/tmp" XDG_CACHE_HOME="$PWD/.tmp/cache"
python3.12 -m venv .tmp/dev
. .tmp/dev/bin/activate
python -m pip install --no-deps -e .
python -m pip install "pytest>=8" "numpy>=2.4.1,<3" "tomli-w==1.2.0" "rdkit==2025.9.4"
```

<details>
<summary>AI prompt · Prepare the test environment</summary>

```text
Set up the lightweight Python 3.12 test environment from the contributing guide.
Keep it under .tmp and leave my user environment unchanged.
Report the interpreter path and any failed installations. Stop before tests.
```

</details>

## Run the software tests

Use the same shell. Keep FP64 tests in a separate process so JAX precision settings stay local. The `-ra` summary includes the reasons for skips.

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
python -m pytest -q -ra -o cache_dir=.tmp/pytest --ignore=tests/test_design_applications_fp64.py
python -m pytest -q -ra -o cache_dir=.tmp/pytest tests/test_design_applications_fp64.py
```

**AI prompt · Run the software tests**

```text
Run the two software test groups in the contributing guide separately in the development environment. Report passes, failures and skips for each, then stop.
```

CI (`.github/workflows/tests.yml`) also builds the source archive and wheel, checks versions and license files, verifies an isolated wheel installation and runs the public tests against that wheel. Local editable tests use the checkout.

## Where to make a change

Paths below are relative to `src/hallucination_lab/` and `tests/`.

| Area | Source | Tests |
| --- | --- | --- |
| Task CLI and setup | `commands.py`, `wizard.py`, `environment.py` | `test_commands.py`, `test_wizard.py`, `test_environment.py` |
| Tasks and callbacks | `api/task*.py`, `api/callbacks.py` | `test_task*.py`, `test_callbacks.py` |
| Defaults and diagnostics | `config/`, `contracts/`, `cli.py`, `api/operations.py` | `test_cli_and_config.py`, `test_example_configs.py`, `test_diagnostics.py` |
| Engine and applications | `engine/`, `applications/` | `test_engine_math.py`, `test_design_applications*.py` |
| Recovery and results | `runtime/`, `storage/`, `results/` | `test_recovery_and_batch.py`, `test_interruption.py`, `test_results_selection.py`, `test_run_files.py` |
| Packaging and imports | `__init__.py`, `contracts/__init__.py` | `test_install_and_imports.py`, `release/verify_install.py` |

## Before opening a pull request

Follow the [repository guide](../../AGENTS.md) and [module boundaries](architecture.md). Update both languages of the [parameter reference](../reference/parameters.md) when changing fields. Rebuild modified CUDA sources using the [CUDA guide](../../cuda/README.md). Include the commands, failing cases and skipped tests in your report. Keep local paths, weights, credentials and generated files out of the patch.
