# Pocket Design

Create or reshape a small-molecule binding pocket in an existing single- or multi-chain protein scaffold. The built-in example redesigns 18 pocket positions on an NTF2-like scaffold (`8UQF`) bound to cortisol (`HCY`).

## Example

```bash
hl run examples/pocket/example.toml
```

<details>
<summary>AI prompt · Run the example</summary>

```text
In the Hallucination Lab repository, activate .venv.
Run the bundled Pocket Design example:
hl run examples/pocket/example.toml
Wait for completion, check report.md and sequences.fasta in the actual output directory printed by the command, and report the status, output directory, and both file paths.
If the run fails, report the error and stop without retrying.
```

</details>

[example.toml](example.toml) · First-run report `runs/demo-pocket/report.md`

## Use your own inputs

Run `hl init --task pocket --custom --name my-pocket` to create `my-pocket.toml` interactively, or save the file below.

```toml
task = "pocket"
name = "my-pocket"
protein = "data/protein.fasta"
ligands = ["data/ligand.sdf"]
editable = "A:25-31"
```

<details>
<summary>AI prompt · Check my inputs</summary>

```text
Read examples/pocket/README.md and activate .venv.
Inspect my existing configuration or prepare my-pocket.toml for Pocket Design using only the inputs and settings I provide.
Ask for any missing required fields or file paths without guessing values or changing task defaults.
Run `hl check my-pocket.toml --json` and report `inputs`, `backend`, `total_steps`, `output_dir`, `ready`, and `message`.
Stop after the check. Do not run the task or report it as completed.
```

</details>

| Field | Description |
| --- | --- |
| `protein` | Existing protein scaffold FASTA file (single- or multi-chain) or direct sequence |
| `ligands` | Ligand list accepting SDF paths (`"data/ligand.sdf"`), `"ccd:HCY"`, `"smiles:..."`, or ligand tables |
| `editable` | Pocket positions to edit |

Relative paths resolve from the TOML file, and outputs are written under the current directory. A single-entry FASTA keeps an uppercase chain letter such as `>A` and uses default chain `A` for ordinary titles, while a multi-entry FASTA uses the first word of each header as the chain ID.

Each SDF file holds one molecule and imports its molecular graph and stereochemistry while ignoring coordinates. Positions are 1-based and include both ends, such as `"25-31,40"` or `"A:25-31,B:6-8"`. See [Inputs](../../docs/user-guide/inputs.md) for format details.

Selected chains in a PDB reference structure must use 1-based integer residue numbers matching the sequence, without insertion codes (such as `10A`).

## Run and read results

```bash
hl check my-pocket.toml
```

Confirm the task is ready before running (for scripts or agents, run `hl check my-pocket.toml --json` and check `ready` is `true`, or read `message`).

```bash
hl run my-pocket.toml
```

<details>
<summary>AI prompt · Check and run</summary>

```text
Read examples/pocket/README.md and activate .venv.
Run `hl check my-pocket.toml --json` first. Continue to `hl run my-pocket.toml` only if `ready` is true.
If validation fails, report `error.message` and stop. If `ready` is false, report `message` and stop.
Wait for completion, verify report.md and sequences.fasta in the printed output directory, and report the status, output directory, and both paths. If it fails, report the error and stop.
```

</details>

The first run writes to `runs/my-pocket/`. Running the same name again without `--resume` creates `runs/my-pocket-1/`, `runs/my-pocket-2/`, and so on instead of overwriting earlier results; the terminal prints the actual directory. Use `hl status <dir>` to check progress or read a saved run.

- `report.md` shows run status, a **Final** (last step) and **Best** (best-scoring step) table, scores, sequences, and `history.svg`. See [Example output](../../docs/user-guide/report.md).
- `sequences.fasta` contains the **Final** and **Best** sequences.
- `history.svg` (omitted if no evaluations completed), `summary.json`, `history.json`, and `resolved.toml` store the score plot, structured metrics, step history, and resolved configuration.

> **AI prompt · Read results** Run `hl status <dir> --json` in read-only mode. Report `status` and `liveness`. Only if this attempt returns both `report_path` and `sequences_path`, open those files and compare Final and Best steps, scores and sequences.

For inverse folding, we recommend [LigandMPNN](https://github.com/dauparas/LigandMPNN) or [LASErMPNN](https://github.com/polizzilab/LASErMPNN).

## References

- Built-in NTF2-like scaffold (`hcy129_mpnn5`) and cortisol complex from RCSB PDB [8UQF](https://www.rcsb.org/structure/8UQF) ([Lee et al., *Nature Communications*, 2026](https://doi.org/10.1038/s41467-026-70953-8)), cortisol from RCSB CCD [HCY](https://www.rcsb.org/ligand/HCY).

[All tasks](../README.md) · [Installation](../../docs/getting-started/install.md) · [Inputs](../../docs/user-guide/inputs.md) · [Running](../../docs/user-guide/running.md) · [Results](../../docs/user-guide/results.md) · [简体中文](README.zh-CN.md)
