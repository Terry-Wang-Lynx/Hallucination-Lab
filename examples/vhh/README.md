# VHH Design

Redesign manually annotated CDR positions on an existing nanobody (VHH) while keeping the framework and single- or multi-chain target fixed. The built-in example pairs HEL with the D3-L11 VHH. You can also consider [BindCraft2](https://www.pacesalab.com/bindcraft) for VHH design or [Germinal](https://github.com/SantiagoMille/germinal) for epitope-specific antibody design.

## Example

```bash
hl run examples/vhh/example.toml
```

<details>
<summary>AI prompt · Run the example</summary>

```text
In the Hallucination Lab repository, activate .venv.
Run the bundled VHH Design example:
hl run examples/vhh/example.toml
Wait for completion, check report.md and sequences.fasta in the actual output directory printed by the command, and report the status, output directory, and both file paths.
If the run fails, report the error and stop without retrying.
```

</details>

[example.toml](example.toml) · First-run report `runs/demo-vhh/report.md`

## Use your own inputs

Run `hl init --task vhh --custom --name my-vhh` to create `my-vhh.toml` interactively, or save the file below.

```toml
task = "vhh"
name = "my-vhh"
target = "data/target.fasta"
vhh = "data/vhh.fasta"
editable = "31-34"
```

<details>
<summary>AI prompt · Check my inputs</summary>

```text
Read examples/vhh/README.md and activate .venv.
Inspect my existing configuration or prepare my-vhh.toml for VHH Design using only the inputs and settings I provide.
Ask for any missing required fields or file paths without guessing values or changing task defaults.
Run `hl check my-vhh.toml --json` and report `inputs`, `backend`, `total_steps`, `output_dir`, `ready`, and `message`.
Stop after the check. Do not run the task or report it as completed.
```

</details>

| Field | Description |
| --- | --- |
| `target` | Fixed target protein FASTA file (single- or multi-chain) or direct sequence |
| `vhh` | Starting single-chain VHH FASTA file or direct sequence |
| `editable` | Manually annotated CDR positions to edit (no automatic CDR detection) |

Relative paths resolve from the TOML file, and outputs are written under the current directory. A single-entry FASTA keeps an uppercase chain letter such as `>A` and uses the default chain ID for ordinary titles, while a multi-entry FASTA uses the first word of each header as the chain ID.

Positions in `editable` are 1-based and include both ends on the VHH chain, such as `"31-34"` or `"B:31-34,52-56"`. See [Inputs](../../docs/user-guide/inputs.md) for format details.

## Run and read results

```bash
hl check my-vhh.toml
```

Confirm the task is ready before running (for scripts or agents, run `hl check my-vhh.toml --json` and check `ready` is `true`, or read `message`).

```bash
hl run my-vhh.toml
```

<details>
<summary>AI prompt · Check and run</summary>

```text
Read examples/vhh/README.md and activate .venv.
Run `hl check my-vhh.toml --json` first. Continue to `hl run my-vhh.toml` only if `ready` is true.
If validation fails, report `error.message` and stop. If `ready` is false, report `message` and stop.
Wait for completion, verify report.md and sequences.fasta in the printed output directory, and report the status, output directory, and both paths. If it fails, report the error and stop.
```

</details>

The first run writes to `runs/my-vhh/`. Running the same name again without `--resume` creates `runs/my-vhh-1/`, `runs/my-vhh-2/`, and so on instead of overwriting earlier results; the terminal prints the actual directory. Use `hl status <dir>` to check progress or read a saved run.

- `report.md` shows run status, a **Final** (last step) and **Best** (best-scoring step) table, scores, sequences, and `history.svg`. See [Example output](../../docs/user-guide/report.md).
- `sequences.fasta` contains the **Final** and **Best** sequences.
- `history.svg` (omitted if no evaluations completed), `summary.json`, `history.json`, and `resolved.toml` store the score plot, structured metrics, step history, and resolved configuration.

> **AI prompt · Check status and explain report:** Run `hl status <dir> --json` on my output directory, then read `report.md` and `sequences.fasta`. Summarize `status`, `liveness`, the actual directory, **Final** and **Best** steps and scores, and whether their sequences match. Read-only. Do not start, resume, or modify any run.

For inverse folding, we recommend [ProteinMPNN](https://github.com/dauparas/ProteinMPNN) or [AbMPNN](https://zenodo.org/records/8164693).

## References

- Built-in HEL and D3-L11 complex from RCSB PDB [6JB8](https://www.rcsb.org/structure/6JB8) ([Akiba et al., *Scientific Reports*, 2019](https://doi.org/10.1038/s41598-019-50722-y)), HEL corresponds to UniProt `P00698`.

[All tasks](../README.md) · [Installation](../../docs/getting-started/install.md) · [Inputs](../../docs/user-guide/inputs.md) · [Running](../../docs/user-guide/running.md) · [Results](../../docs/user-guide/results.md) · [简体中文](README.zh-CN.md)
