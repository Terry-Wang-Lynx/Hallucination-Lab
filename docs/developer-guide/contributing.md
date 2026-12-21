# Contributing and tests

Use a separate Python 3.12 environment for software tests. The suite runs without a GPU or model weights; tests that require AlphaFold 3 (`alphafold3`) skip when it is not installed.

## Set up a development environment

Requires [`uv`](https://docs.astral.sh/uv/), Python 3.12, and a C++17 compiler (`g++` or `c++`, used by the CUDA host-header check). From the repository root, sync the locked development dependencies (including JAX and `pytest`) into `.tmp/dev` to keep the [user installation](../getting-started/install.md) separate. The commands below assume a POSIX shell.

```bash
mkdir -p .tmp/cache .tmp/tmp
export TMPDIR="$PWD/.tmp/tmp" XDG_CACHE_HOME="$PWD/.tmp/cache"
UV_PROJECT_ENVIRONMENT=.tmp/dev uv sync --locked --python 3.12
. .tmp/dev/bin/activate
```

<details>
<summary>AI prompt · Prepare the test environment</summary>

```text
Set up the Python 3.12 test environment from the contributing guide.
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

CI builds the source archive and wheel, installs the wheel and runs the CLI and test suite against it. Local editable installs use the checkout.

## Where to make a change

Paths below are relative to `src/hallucination_lab/` and `tests/`.

| Area | Source | Tests |
| --- | --- | --- |
| Task CLI and setup | `commands.py`, `wizard.py`, `environment.py` | `test_commands.py`, `test_wizard.py`, `test_environment.py` |
| Tasks, inputs, and callbacks | `api/task*.py`, `api/inputs.py`, `api/ligands.py`, `api/callbacks.py` | `test_task*.py`, `test_ligand_inputs.py`, `test_callbacks.py`, `test_application_flow.py` |
| Configuration and contracts | `config/`, `contracts/` | `test_config.py`, `test_types.py`, `test_example_configs.py` |
| Engine and applications | `engine/`, `applications/` | `test_engine_inputs.py`, `test_engine_math.py`, `test_design_applications*.py`, `test_denovo_and_ligand_binder.py`, `test_pocket_structure.py`, `test_multichain_application.py`, `test_sbp_application.py` |
| Runtime, recovery, and results | `runtime.py`, `storage.py`, `results.py`, `history_svg.py`, `backends/` | `test_task.py`, `test_commands.py`, `test_backend_cleanup.py` |
| Packaging and builds | `__init__.py`, `install.sh`, `cuda/` | `test_build.py` |

## Before opening a pull request

Follow the [repository guide](../../AGENTS.md) and [module boundaries](architecture.md). Update both languages of the [parameter reference](../reference/parameters.md) when changing fields. Rebuild modified CUDA sources using the [CUDA guide](../../cuda/README.md). Include the commands, failing cases and skipped tests in your report. Keep local paths, weights, credentials and generated files out of the patch.
