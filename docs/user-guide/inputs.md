# Task configuration

Each run reads one UTF-8 TOML file. Set `task` to one of the seven built-in tasks (`denovo`, `binder`, `vhh`, `ligand_binder`, `pocket`, `multichain`, or `sbp`) and `name` to label the run and its default output folder (`runs/<name>/`). See [Examples](../../examples/README.md) for each task's specific fields.

## Create a task with `hl init`

Run `hl init` interactively to choose a task and inputs, or pass flags to write a file directly. `hl init` never overwrites an existing file.

```bash
hl init
# Or create a file without prompts
hl init --task denovo --length 120 --name my-run
hl init --task binder --example -o demo-binder.toml
```

<details>
<summary>AI prompt · Create and check a task file</summary>

```text
Activate .venv in the Hallucination Lab repository root.
Create a TOML task file for my goal and input files using `hl init` (or write a
new TOML file without overwriting any existing file). Ask only for missing
choices. Then run `hl check` on the saved file and report the saved path,
resolved inputs, planned backend, expected output directory, and any field that
needs attention. Do not start a run.
```

</details>

- Use `--custom` to have `hl init` prompt for your own sequences, files, and editable positions.
- `hl init` collects fields and prints the next command (`hl check <file>`). Full validation runs in `hl check`.

## Minimal configuration

A single-chain De novo Design task (`my-run.toml`) needs only three lines:

```toml
task = "denovo"
name = "my-run"
length = 120
```

| Common field | Meaning |
| --- | --- |
| `task` | One of `denovo`, `binder`, `vhh`, `ligand_binder`, `pocket`, `multichain`, `sbp`. |
| `name` | Run label and default output folder (`runs/<name>/`). Defaults to `task` if omitted. Must not contain `/`, `\`, or line breaks. |
| `input` | Set `input = "example"` to run a task's bundled demo. Cannot be combined with custom input fields. |
| `backend` | Optional override: `"auto"` (default), `"native"`, `"cuda"`, or an advanced engine backend (`"balanced_cuda"`, `"balanced_jax"`, `"fast"`). |

Do not put `base_dir` inside a task TOML—relative paths always resolve from the TOML file's directory, and `hl` rejects `base_dir`.

## Check before running

`hl check` reads the TOML file, resolves every input path, checks field names and ranges, and previews the planned backend, step count, and output directory without creating files or loading weights.

```bash
hl check my-run.toml
```

**AI prompt · Validate configuration only**

```text
Activate .venv in the repository root and run `hl check my-run.toml`. Report the resolved input files, planned backend, step count, output directory, and any validation error. Do not start a run and do not report this check as a completed run.
```

Unknown field names and incomplete custom inputs fail during `hl check` instead of falling back silently to bundled examples. `hl run` repeats the same check before starting.

## Input formats

| Input | Accepted format | Rules |
| --- | --- | --- |
| Protein sequence | FASTA file path or inline sequence | 20 standard unmodified amino acids (whitespace ignored). Strings containing `/` or `.`, or an existing file without an extension next to the TOML, are read as files first. |
| FASTA headers & chain IDs | Single- or multi-record FASTA | Every FASTA file must start with `>` and use unique record IDs. Single record: an uppercase letter header (`>A`) is kept as the chain ID; descriptive headers use the task default (`A`, or `B` for binder/VHH). Multi-record: the first word of each `>` header is the chain ID (no spaces, commas, or colons). |
| Small molecules (`ligands`) | List of `.sdf` files, `"ccd:CODE"`, `"smiles:..."`, or ligand tables | One connected molecule per `.sdf` file. Reads molecular graph and stereochemistry; 3D coordinates and SD properties are ignored. `sbp` accepts exactly one ligand. |
| Positions (`editable`, `hinge`) | 1-based inclusive range string, e.g. `"2-4,7"` or `"A:2-4,B:6-8"` | Includes both endpoints. A chain prefix carries across commas (`"A:2-4,7"` stays on chain `A`). Multi-chain inputs require chain prefixes; overlapping or out-of-range positions fail `hl check`. |

## Relative paths

- **Input paths** in a TOML file resolve relative to **the TOML file's directory**, even if you run `hl` from another directory.
- **Output directories** (`runs/<name>/`) resolve relative to **the directory where you run `hl`**.

For example, if `tasks/my-run.toml` sets `target = "data/target.fasta"` and you run `hl check tasks/my-run.toml` from the repository root, Hallucination Lab reads `tasks/data/target.fasta` and plans output under `./runs/my-run/`.

For full `version = 1` engine settings (schedules, MSAs, templates, precision, or custom `model.weights_path`), see [Parameter reference](../reference/parameters.md).

---

[Running tasks](running.md) · [Examples](../../examples/README.md) · [Parameter reference](../reference/parameters.md) · [Troubleshooting](faq.md)
