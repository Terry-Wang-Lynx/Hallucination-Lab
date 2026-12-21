# Ligand Binder Design

Design a new protein or redesign an existing single chain to bind one or more fixed small-molecule ligands without pre-specifying a pocket. The built-in example designs a 100-residue chain for caffeine (CCD `CFF`).

## Example

```bash
hl run examples/ligand_binder/example.toml
```

<details>
<summary>AI prompt · Run the example</summary>

```text
In the Hallucination Lab repository, activate .venv.
Run the bundled Ligand Binder Design example:
hl run examples/ligand_binder/example.toml
Wait for completion, check report.md and sequences.fasta in the actual output directory printed by the command, and report the status, output directory, and both file paths.
If the run fails, report the error and stop without retrying.
```

</details>

[example.toml](example.toml) · First-run report `runs/demo-ligand_binder/report.md`

## Use your own inputs

Run `hl init --task ligand_binder --custom --name my-ligand_binder` to create `my-ligand_binder.toml` interactively, or save the file below.

```toml
task = "ligand_binder"
name = "my-ligand_binder"
ligands = ["data/ligand.sdf"]
length = 120
```

<details>
<summary>AI prompt · Check my inputs</summary>

```text
Read examples/ligand_binder/README.md and activate .venv.
Inspect my existing configuration or prepare my-ligand_binder.toml for Ligand Binder Design using only the inputs and settings I provide.
Ask for any missing required fields or file paths without guessing values or changing task defaults.
Run `hl check my-ligand_binder.toml --json` and report `inputs`, `backend`, `total_steps`, `output_dir`, `ready`, and `message`.
Stop after the check. Do not run the task or report it as completed.
```

</details>

| Field | Description |
| --- | --- |
| `ligands` | Ligand list accepting SDF paths (`"data/ligand.sdf"`), `"ccd:CFF"`, `"smiles:..."`, or ligand tables |
| `length` / `protein` | New chain length (`length`) or existing single-chain protein FASTA/sequence (`protein`) |
| `editable` | Optional mutable positions when using `protein` |

Relative paths resolve from the TOML file, and outputs are written under the current directory. Compact `protein` takes a single chain. A single-entry FASTA keeps an uppercase chain letter such as `>A`, while an ordinary title uses default chain `A`.

Each SDF file holds one molecule and imports its molecular graph and stereochemistry while ignoring coordinates. Positions are 1-based and include both ends, such as `"2-4,7"` or `"A:2-4,7"`. See [Inputs](../../docs/user-guide/inputs.md) for format details.

## Run and read results

```bash
hl check my-ligand_binder.toml
```

Confirm the task is ready before running (for scripts or agents, run `hl check my-ligand_binder.toml --json` and check `ready` is `true`, or read `message`).

```bash
hl run my-ligand_binder.toml
```

<details>
<summary>AI prompt · Check and run</summary>

```text
Read examples/ligand_binder/README.md and activate .venv.
Run `hl check my-ligand_binder.toml --json` first. Continue to `hl run my-ligand_binder.toml` only if `ready` is true.
If validation fails, report `error.message` and stop. If `ready` is false, report `message` and stop.
Wait for completion, verify report.md and sequences.fasta in the printed output directory, and report the status, output directory, and both paths. If it fails, report the error and stop.
```

</details>

The first run writes to `runs/my-ligand_binder/`. Running the same name again without `--resume` creates `runs/my-ligand_binder-1/`, `runs/my-ligand_binder-2/`, and so on instead of overwriting earlier results; the terminal prints the actual directory. Use `hl status <dir>` to check progress or read a saved run.

- `report.md` shows run status, a **Final** (last step) and **Best** (best-scoring step) table, scores, sequences, and `history.svg`. See [Example output](../../docs/user-guide/report.md).
- `sequences.fasta` contains the **Final** and **Best** sequences.
- `history.svg` (omitted if no evaluations completed), `summary.json`, `history.json`, and `resolved.toml` store the score plot, structured metrics, step history, and resolved configuration.

> **AI prompt · Check status and explain report:** Run `hl status <dir> --json` on my output directory, then read `report.md` and `sequences.fasta`. Summarize `status`, `liveness`, the actual directory, **Final** and **Best** steps and scores, and whether their sequences match. Read-only. Do not start, resume, or modify any run.

For inverse folding, we recommend [LigandMPNN](https://github.com/dauparas/LigandMPNN) or [LASErMPNN](https://github.com/polizzilab/LASErMPNN).

## References

- Built-in caffeine ligand from RCSB CCD [CFF](https://www.rcsb.org/ligand/CFF).
- [Pocket Design](../pocket/README.md), [ColabDesign](https://github.com/sokrypton/ColabDesign/blob/main/colabdesign/af/loss.py#L283-L309), and [BindCraft](https://github.com/martinpacesa/BindCraft/blob/main/functions/colabdesign_utils.py#L352-L376) — distogram pocket, contact, entropy, and helix-bias conventions.

[All tasks](../README.md) · [Installation](../../docs/getting-started/install.md) · [Inputs](../../docs/user-guide/inputs.md) · [Running](../../docs/user-guide/running.md) · [Results](../../docs/user-guide/results.md) · [简体中文](README.zh-CN.md)
