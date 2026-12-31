# Multi-state Design

Design one sequence for both the open (`apo`) and ligand-bound closed (`holo`) states of a solute-binding protein (SBP) under task key `sbp`. The built-in example pairs *E. coli* RbsB with cortisol (`HCY`). For full background and external downstream stages, see [Method](method.md) and [Public statistics](data/README.md).

## Example

```bash
hl run examples/sbp/example.toml
```

<details>
<summary>AI prompt · Run the example</summary>

```text
In the Hallucination Lab repository, activate .venv.
Run the bundled Multi-state Design example:
hl run examples/sbp/example.toml
Wait for completion, check report.md and sequences.fasta in the actual output directory printed by the command, and report the status, output directory, and both file paths.
If the run fails, report the error and stop without retrying.
```

</details>

[example.toml](example.toml) · First-run report `runs/demo-sbp/report.md`

## Use your own inputs

Run `hl init --task sbp --custom --name my-sbp` to create `my-sbp.toml` interactively, or save the file below.

```toml
task = "sbp"
name = "my-sbp"
protein = "data/sbp.fasta"
ligands = ["data/ligand.sdf"]
editable = "A:32-35"

[[apo_layers]]
pairs_1based = [[1, 2]]
width_A = 1.0
ceiling = 0.5
coverage_scale = 1.0
weight = 1.0

[[holo_windows]]
sites = [{ residue_1based = 32, distance_cap_A = 6.0 }]
```

<details>
<summary>AI prompt · Check my inputs</summary>

```text
Read examples/sbp/README.md and activate .venv.
Inspect my existing configuration or prepare my-sbp.toml for Multi-state Design using only the inputs and settings I provide.
Ask for any missing required fields or file paths without guessing values or changing task defaults.
Run `hl check my-sbp.toml --json` and report `inputs`, `backend`, `total_steps`, `output_dir`, `ready`, and `message`.
Stop after the check. Do not run the task or report it as completed.
```

</details>

| Field | Description |
| --- | --- |
| `protein` | Existing single-chain SBP FASTA file or direct sequence |
| `ligands` | Single ligand accepting `["data/ligand.sdf"]`, `["ccd:HCY"]`, `["smiles:..."]`, or a ligand table |
| `editable` / `hinge` | `editable` lists the sites that can mutate. The optional `hinge` sites must be part of `editable` and can still mutate. |
| `apo_layers` / `holo_windows` | Required `apo` pair layers and `holo` contact windows (values above show format only, not defaults for other systems) |

Relative paths resolve from the TOML file, and outputs are written under the current directory. A single-entry FASTA keeps an uppercase chain letter such as `>A` and uses default chain `A` for ordinary titles.

Each SDF file holds one molecule and imports its molecular graph and stereochemistry while ignoring coordinates. All positions are 1-based and include both ends within the protein length, such as `"32-35,60"` or `"A:32-35"`. See [Inputs](../../docs/user-guide/inputs.md) for format details.

## Run and read results

```bash
hl check my-sbp.toml
```

Confirm the task is ready before running (for scripts or agents, run `hl check my-sbp.toml --json` and check `ready` is `true`, or read `message`).

```bash
hl run my-sbp.toml
```

<details>
<summary>AI prompt · Check and run</summary>

```text
Read examples/sbp/README.md and activate .venv.
Run `hl check my-sbp.toml --json` first. Continue to `hl run my-sbp.toml` only if `ready` is true.
If validation fails, report `error.message` and stop. If `ready` is false, report `message` and stop.
Wait for completion, verify report.md and sequences.fasta in the printed output directory, and report the status, output directory, and both paths. If it fails, report the error and stop.
```

</details>

The first run writes to `runs/my-sbp/`. Running the same name again without `--resume` creates `runs/my-sbp-1/`, `runs/my-sbp-2/`, and so on instead of overwriting earlier results; the terminal prints the actual directory. Use `hl status <dir>` to check progress or read a saved run.

- `report.md` shows run status, a **Final** (last step) and **Best** (best-scoring step) table, scores, sequences, and `history.svg`. See [Example output](../../docs/user-guide/report.md).
- `sequences.fasta` contains the **Final** and **Best** sequences.
- `history.svg` (omitted if no evaluations completed), `summary.json`, `history.json`, and `resolved.toml` store the score plot, structured metrics, step history, and resolved configuration.

> **AI prompt · Read results** Run `hl status <dir> --json` in read-only mode. Report `status` and `liveness`. Only if this attempt returns both `report_path` and `sequences_path`, open those files and compare Final and Best steps, scores and sequences.

The RbsB preset uses two structural loss terms, one for opening the apo cleft (A3) and one for contacts with cortisol in the holo pocket (W14). **Best** is the sequence with the lowest evaluation score. The study also ranked intermediate sequences by structural feasibility before AF3 prediction.

Full [AlphaFold 3](https://github.com/google-deepmind/alphafold3) prediction, inverse folding and filtering run outside `hl run`. The later protocol split samples equally between [LASErMPNN](https://github.com/polizzilab/LASErMPNN) and [LigandMPNN](https://github.com/dauparas/LigandMPNN), averaging the two states’ logits within each model. See [Method](method.md) for selection, decoding and verification, and [Public statistics](data/README.md) for site selection.

## References

- [AlphaFold 3](https://github.com/google-deepmind/alphafold3) ([Abramson et al., *Nature*, 2024](https://doi.org/10.1038/s41586-024-07487-w))
- [LASErMPNN](https://github.com/polizzilab/LASErMPNN) ([Fry et al., *Nature*, 2026](https://doi.org/10.1038/s41586-026-10670-w))
- [LigandMPNN](https://github.com/dauparas/LigandMPNN) ([Dauparas et al., *Nature Methods*, 2025](https://doi.org/10.1038/s41592-025-02626-1))
- Built-in RbsB references from RCSB PDB [1URP](https://www.rcsb.org/structure/1URP) (open), [2DRI](https://www.rcsb.org/structure/2DRI) (closed), and cortisol CCD [HCY](https://www.rcsb.org/ligand/HCY).

[All tasks](../README.md) · [Method](method.md) · [Public statistics](data/README.md) · [Installation](../../docs/getting-started/install.md) · [Inputs](../../docs/user-guide/inputs.md) · [Results](../../docs/user-guide/results.md) · [简体中文](README.zh-CN.md)
