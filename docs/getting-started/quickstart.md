# Quick start

Install Hallucination Lab, preview a bundled example, run it on a GPU, and read the report. If `hl doctor` already reports **Ready**, start at step 2.

## 1. Install and check

Requires Linux, an NVIDIA GPU, a Python 3.12 AlphaFold 3 environment, and authorized weights. See [Installation](install.md) for prerequisites and manual options.

```bash
git clone https://github.com/Terry-Wang-Lynx/Hallucination-Lab.git
cd Hallucination-Lab
HL_AF3_ENV=/path/to/af3_venv HL_WEIGHTS_PATH=/path/to/af3.bin bash install.sh
source .venv/bin/activate
hl doctor
```

<details>
<summary>AI prompt · Install and verify</summary>

```text
Install Hallucination Lab without starting any design run.
Reuse an existing checkout or clone
https://github.com/Terry-Wang-Lynx/Hallucination-Lab.git

If .venv exists, activate it and run `hl doctor` first. Otherwise check
HL_AF3_ENV and HL_WEIGHTS_PATH against the installation guide, ask only for
missing paths, and run `bash install.sh`. Stop if the host or GPU is
incompatible. Activate .venv, run `hl doctor`, and report readiness, backend
availability, and any remaining blocker.
```

</details>

## 2. Preview the example

Before using a GPU, run a read-only check on the bundled De novo Design example ([`examples/denovo/example.toml`](../../examples/denovo/example.toml)).

```bash
hl check examples/denovo/example.toml
```

**AI prompt · Preview the example**

```text
Activate .venv in the repository root and run `hl check examples/denovo/example.toml`. Report the planned backend, step count, output directory, and readiness message. Do not run the task and do not report this check as a completed run.
```

`hl check` creates no files and loads no weights. It prints the task name (`demo-denovo`), planned action (`run`), planned backend (`cuda` or `native`), step count (`100`), and target output folder (`runs/demo-denovo`).

## 3. Run the example

Once `hl doctor` reports **Ready**, launch the run on your GPU node.

```bash
hl run examples/denovo/example.toml
```

<details>
<summary>AI prompt · Run the bundled example</summary>

```text
Activate .venv in the Hallucination Lab repository root.
Run `hl run examples/denovo/example.toml` and wait for it to finish.
Read the printed output path, verify that report.md and sequences.fasta exist,
and return the final status, actual backend, and both file paths. If the run
fails or stops early, report the status and first error without deleting any
files.
```

</details>

The first run writes under `runs/demo-denovo/`. Running the same file again does not overwrite previous results—it automatically creates `runs/demo-denovo-1/`, `runs/demo-denovo-2/`, and prints the actual `Output` path.

## 4. Read the results

When the run finishes, the terminal prints a summary with the actual backend, step count, Final and Best steps, and file paths under this run's `Output` directory:

```text
COMPLETED Actual backend hl_cuda_r10 · Implementation balanced_cuda · Planned backend cuda
Step 100/100
Final step 100 score <score>
Best step <step> score <score>
Report <output-dir>/report.md
Sequences <output-dir>/sequences.fasta
Liveness ended
```

On Native (JAX), the status line reports `Actual backend jax_xla_tokamax_triton_cublas · Implementation native`.

Open `report.md` and `sequences.fasta` in this run's printed `Output` directory:

- **Final** (`final_A`) is the sequence from the last completed step.
- **Best** (`best_A`) is the sequence from the earliest step with the lowest score.

**AI prompt · Read the finished report**

```text
Open this run's printed `Output` directory in read-only mode. If the path is missing, ask me only for the path. Read `report.md` and `sequences.fasta`, then report the status, actual backend, Final and Best steps, and whether their sequences match. Do not edit files or start another run.
```

For lower-level engine checks without a GPU or weights, see [Engine examples](../../examples/engine/README.md) and [CLI reference](../reference/cli.md).

---

[Example output](../user-guide/report.md) · [Use your own inputs](../user-guide/inputs.md) · [Choose another task](../../examples/README.md) · [Running tasks](../user-guide/running.md)
