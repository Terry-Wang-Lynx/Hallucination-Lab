<h1 align="center">Hallucination Lab</h1>

<p align="center">Hallucination-based protein design with AlphaFold&nbsp;3</p>

<p align="center"><a href="#design-tasks">Design tasks</a> · <a href="#installation">Installation</a> · <a href="#usage">Usage</a> · <a href="#python-api">Python API</a> · <a href="https://terry-wang-lynx.github.io/Hallucination-Lab/">Documentation</a> · <a href="README.zh-CN.md">简体中文</a></p>

<p align="center"><img src="docs/assets/overview.svg" width="100%" alt="Sequence optimization through the AlphaFold 3 distogram and a differentiable loss."></p>

<p align="center"><img src="docs/assets/capabilities.png" width="100%" alt="Seven design tasks. The grey tile marks small molecule generation as planned."></p>

Hallucination Lab optimizes protein sequences by backpropagating through the distance distributions predicted by AlphaFold 3. Its applications range from *de novo* design of [small-molecule binders](examples/ligand_binder/README.md) to the design of proteins that undergo [ligand-induced conformational changes](examples/sbp/README.md).

## Design tasks

| Task | Description |
| --- | --- |
| [De novo Design](examples/denovo/README.md) | Design a single chain from scratch or redesign an existing sequence. |
| [Protein Binder Design](examples/binder/README.md) | Design a new binder for a protein target or redesign an existing binder. |
| [VHH Design](examples/vhh/README.md) | Redesign selected CDRs while keeping the nanobody framework fixed. |
| [Ligand Binder Design](examples/ligand_binder/README.md) | Design a new protein that binds a small molecule. |
| [Pocket Design](examples/pocket/README.md) | Create or reshape a pocket in an existing protein. |
| [Multi-chain Design](examples/multichain/README.md) | Design a protein complex by specifying which chains interact. |
| [Multi-state Design](examples/sbp/README.md) | Design a solute-binding protein for both its open and ligand-bound closed states. |

## Installation

All seven tasks and the Python API share one environment. Running designs requires Linux, Python 3.12, `uv`, an NVIDIA GPU, an AlphaFold 3 installation, and authorized model weights. Without a GPU or model weights, you can still run static `hl check` pre-checks (no design runs) or preview the simulated [example output](docs/user-guide/report.md).

Replace the example paths and run the commands below, or copy the **AI prompt** into an assistant with terminal access.

```bash
git clone https://github.com/Terry-Wang-Lynx/Hallucination-Lab.git
cd Hallucination-Lab
HL_AF3_ENV=/path/to/af3_venv \
  HL_WEIGHTS_PATH=/path/to/af3.bin \
  bash install.sh
source .venv/bin/activate
hl doctor
```

<details>
<summary>AI prompt · Install and verify</summary>

```text
Install Hallucination Lab and check readiness without running a design task.
First check Linux, uv, Python 3.12, the NVIDIA driver, and GPU availability.
Reuse an existing checkout or clone
https://github.com/Terry-Wang-Lynx/Hallucination-Lab.git

If .venv exists, activate it and run `hl doctor`. If it reports Ready, reuse
it and skip installation. For static checks only, skip both resource paths.
For a full setup, verify the GPU, HL_AF3_ENV and HL_WEIGHTS_PATH. Ask only for
missing paths and stop if the required resources are unavailable.

If installation is needed, run `bash install.sh` once from the repository root,
then `source .venv/bin/activate` and `hl doctor`. Fix project-local issues and re-check. Report the `hl doctor`
status (Ready, Check only, or Missing), install directory, available backends,
and any remaining issues.
```

</details>

If an AlphaFold 3 environment is already active, you can omit `HL_AF3_ENV`. For static config checks only, run `bash install.sh` from the repository root without either path. Once `hl doctor` reports **Ready**, run the example below; for other statuses or manual setup, see the [installation guide](docs/getting-started/install.md).

## Usage

<p align="center"><img src="docs/assets/workflow.png" width="100%" alt="Define the design task and loss, then run hallucination. Inverse folding and filtering are optional next steps."></p>

### Run an example

Try [De novo Design](examples/denovo/README.md) with the included example.

```bash
hl run examples/denovo/example.toml
```

<details>
<summary>AI prompt · Run the example and check results</summary>

```text
In the Hallucination Lab repository root, activate .venv.
Run `hl run examples/denovo/example.toml` and wait for completion.
Use the printed output directory (first run: runs/demo-denovo/; later runs
number sequentially), check that report.md and sequences.fasta exist, and
return the status, actual backend, and both paths. If the run fails or stops
early, report the status and error without modifying existing files.
```

</details>

Look at these two files in the printed output directory (`runs/demo-denovo/` on the first run; later runs add `-1`, `-2`, ...):

- [`report.md`](docs/user-guide/report.md) — run summary and the steps behind each sequence (link shows a simulated example).
- `sequences.fasta` — the last completed sequence (**Final**) and the lowest-scoring sequence (**Best**, earliest on a tie).

### Use your own inputs

Run `hl init --name my-run --custom` to choose a [design task](#design-tasks) and enter your own inputs. Without `-o`, `hl init` saves `my-run.toml` from `--name` (omit `--name` to enter one interactively).

```bash
hl init --name my-run --custom
hl check my-run.toml
```

Continue only if the final line starts with `Native available` or `Native and Balanced CUDA available`. Stop on any other message such as `Static checks only`.

```bash
hl run my-run.toml
```

<details>
<summary>AI prompt · Run with my inputs</summary>

```text
Run a Hallucination Lab task using my own inputs.
Use examples/README.md to choose a task, and ask only for the goal, input
files, or choices you still need. Activate .venv in the repository root.
Follow the task guide to create a new config file (for example my-run.toml)
with a fresh run name, without overwriting existing files.

Run `hl check my-run.toml` first (using the saved file path if different).
Do not treat `hl check` as a completed run. Run `hl run my-run.toml` only if
the final line starts with `Native available` or
`Native and Balanced CUDA available`. Stop and report any other message such
as `Static checks only` without running. If validation fails, resolve the
issues with me and check again. Wait for completion, report the final status,
actual backend, and the paths to report.md and
sequences.fasta in the printed output directory, and explain Final and Best.
If blocked or stopped, report which step failed and why.
```

</details>

See [task configuration](docs/user-guide/inputs.md) for input formats and file paths.

## Python API

Load the same task file in Python to check a task, run in memory, or [supply your own loss function](docs/developer-guide/README.md).

```python
import hallucination_lab as hl

task = hl.load("examples/denovo/example.toml")
result = task.run(save=False)
print(result.status)
```

<details>
<summary>AI prompt · Run in Python</summary>

```text
Use the Hallucination Lab Python API in the repository's .venv.
Load the task with `task = hl.load("examples/denovo/example.toml")`.
Check readiness with `plan = task.check(save=False)` first; if `plan["ready"]`
is false, stop and report `plan["message"]` without running. Otherwise run
`result = task.run(save=False)` and report `result.status`, `result.actual_backend`,
and the `result.final` and `result.best` steps. Keep `result` in the current
session for inspection.
```

</details>

## Documentation

- **[User guide](docs/README.md)** — Choose a task, prepare inputs, and read results ([documentation site](https://terry-wang-lynx.github.io/Hallucination-Lab/)).
- **[Developer guide](docs/developer-guide/README.md)** — Extend losses, read the architecture, and run software tests.
- **[CLI reference](docs/reference/cli.md)** — Look up commands, options, and exit codes.
- **[Python API](docs/reference/api.md)** — Load tasks, call the engine, and inspect results in Python.

## Citation and license

If you use Hallucination Lab in your research, report the version and cite [Abramson et al., Nature (2024)](https://doi.org/10.1038/s41586-024-07487-w).

[Apache 2.0](LICENSE) · [NOTICE](NOTICE) · [CITATION.cff](CITATION.cff)
