# Multi-chain Design

Jointly design a multi-chain protein complex from scratch or from existing chains by specifying interacting chain pairs. The built-in example designs an A₂B₂ heterotetramer of four 64-residue chains. Related frameworks include [ColabDesign](https://github.com/sokrypton/ColabDesign) and [AlphaDesign](https://pubmed.ncbi.nlm.nih.gov/40527958/).

## Example

```bash
hl run examples/multichain/example.toml
```

<details>
<summary>AI prompt · Run the example</summary>

```text
In the Hallucination Lab repository, activate .venv.
Run the bundled Multi-chain Design example:
hl run examples/multichain/example.toml
Wait for completion, check report.md and sequences.fasta in the actual output directory printed by the command, and report the status, output directory, and both file paths.
If the run fails, report the error and stop without retrying.
```

</details>

[example.toml](example.toml) · First-run report `runs/demo-multichain/report.md`

## Use your own inputs

Run `hl init --task multichain --custom --name my-multichain` to create `my-multichain.toml` interactively, or save the file below.

```toml
task = "multichain"
name = "my-multichain"
chains = { A = 80, B = 80 }
interfaces = ["A:B"]
```

<details>
<summary>AI prompt · Check my inputs</summary>

```text
Read examples/multichain/README.md and activate .venv.
Inspect my existing configuration or prepare my-multichain.toml for Multi-chain Design using only the inputs and settings I provide.
Ask for any missing required fields or file paths without guessing values or changing task defaults.
Run `hl check my-multichain.toml --json` and report `inputs`, `backend`, `total_steps`, `output_dir`, `ready`, and `message`.
Stop after the check. Do not run the task or report it as completed.
```

</details>

| Field | Description |
| --- | --- |
| `chains` / `protein` | Map of chain IDs to lengths, sequences, or single-entry FASTA files (`{ A = 80, B = 80 }`), or a multi-entry FASTA via `protein = "data/complex.fasta"` |
| `interfaces` | Interacting chain pairs by chain ID, such as `["A:B"]` |
| `chain_groups` | Optional TOML alternative to `chains`/`protein` for shared sequence copies using `chain_ids` |
| `symmetry` | Optional TOML cyclic symmetry setting with `type`, `units`, and `weight` |

Relative paths resolve from the TOML file, and outputs are written under the current directory. A multi-entry FASTA uses the first word of each header as the chain ID, while a single-entry FASTA keeps an uppercase chain letter such as `>A` or uses the default chain ID for ordinary titles.

List interacting pairs in `interfaces` by chain ID, such as `"A:B"`. See [Inputs](../../docs/user-guide/inputs.md) for format details.

## Run and read results

```bash
hl check my-multichain.toml
```

Confirm the task is ready before running (for scripts or agents, run `hl check my-multichain.toml --json` and check `ready` is `true`, or read `message`).

```bash
hl run my-multichain.toml
```

<details>
<summary>AI prompt · Check and run</summary>

```text
Read examples/multichain/README.md and activate .venv.
Run `hl check my-multichain.toml --json` first. Continue to `hl run my-multichain.toml` only if `ready` is true.
If validation fails, report `error.message` and stop. If `ready` is false, report `message` and stop.
Wait for completion, verify report.md and sequences.fasta in the printed output directory, and report the status, output directory, and both paths. If it fails, report the error and stop.
```

</details>

The first run writes to `runs/my-multichain/`. Running the same name again without `--resume` creates `runs/my-multichain-1/`, `runs/my-multichain-2/`, and so on instead of overwriting earlier results; the terminal prints the actual directory. Use `hl status <dir>` to check progress or read a saved run.

- `report.md` shows run status, a **Final** (last step) and **Best** (best-scoring step) table, scores, sequences, and `history.svg`. See [Example output](../../docs/user-guide/report.md).
- `sequences.fasta` contains the **Final** and **Best** sequences.
- `history.svg` (omitted if no evaluations completed), `summary.json`, `history.json`, and `resolved.toml` store the score plot, structured metrics, step history, and resolved configuration.

> **AI prompt · Check status and explain report:** Run `hl status <dir> --json` on my output directory, then read `report.md` and `sequences.fasta`. Summarize `status`, `liveness`, the actual directory, **Final** and **Best** steps and scores, and whether their sequences match. Read-only. Do not start, resume, or modify any run.

For inverse folding, we recommend [ProteinMPNN](https://github.com/dauparas/ProteinMPNN).

## References

- [ColabDesign](https://github.com/sokrypton/ColabDesign) (`colabdesign/af/loss.py`) — distogram contact and entropy loss conventions.
- [AlphaDesign](https://pubmed.ncbi.nlm.nih.gov/40527958/) — Jendrusch et al., *Molecular Systems Biology*, 2025.

[All tasks](../README.md) · [Installation](../../docs/getting-started/install.md) · [Inputs](../../docs/user-guide/inputs.md) · [Running](../../docs/user-guide/running.md) · [Results](../../docs/user-guide/results.md) · [简体中文](README.zh-CN.md)
