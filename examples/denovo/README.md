# De novo Design

Design a single protein chain from scratch by length, or redesign an existing chain in full or at selected positions. The built-in example designs a 100-residue chain.

## Example

```bash
hl run examples/denovo/example.toml
```

<details>
<summary>AI prompt · Run the example</summary>

```text
In the Hallucination Lab repository, activate .venv.
Run the bundled De novo Design example:
hl run examples/denovo/example.toml
Wait for completion, check report.md and sequences.fasta in the actual output directory printed by the command, and report the status, output directory, and both file paths.
If the run fails, report the error and stop without retrying.
```

</details>

[example.toml](example.toml) · First-run report `runs/demo-denovo/report.md`

## Use your own inputs

Run `hl init --task denovo --custom --name my-denovo` to create `my-denovo.toml` interactively, or save the file below.

```toml
task = "denovo"
name = "my-denovo"
length = 120
```

<details>
<summary>AI prompt · Check my inputs</summary>

```text
Read examples/denovo/README.md and activate .venv.
Inspect my existing configuration or prepare my-denovo.toml for De novo Design using only the inputs and settings I provide.
Ask for any missing required fields or file paths without guessing values or changing task defaults.
Run hl check my-denovo.toml and report the resolved inputs, planned backend, steps, and output directory.
Stop after the check; do not run the task or report this check as a completed run.
```

</details>

| Field | Description |
| --- | --- |
| `length` | Number of residues in a new chain (alternative to `protein`) |
| `protein` | Existing single-chain FASTA file (such as `data/protein.fasta`) or direct sequence |
| `editable` | Optional mutable positions when using `protein` |

Relative paths resolve from the TOML file, and outputs are written under the current directory. A single-entry FASTA keeps an uppercase chain letter such as `>A`, while an ordinary title uses default chain `A`.

Positions are 1-based and include both ends, such as `"2-4,7"` or `"A:2-4,7"`. See [Inputs](../../docs/user-guide/inputs.md) for format details.

## Run and read results

```bash
hl check my-denovo.toml
```

Continue only if the final line starts with `Native available` or `Native and Balanced CUDA available`. Stop on any other message such as `Static checks only`.

```bash
hl run my-denovo.toml
```

<details>
<summary>AI prompt · Check and run</summary>

```text
Read examples/denovo/README.md and activate .venv.
Run hl check my-denovo.toml first. Continue to hl run my-denovo.toml only if the final line starts with "Native available" or "Native and Balanced CUDA available".
If validation fails, resolve it with me first. On any other message such as "Static checks only", stop and report it without running.
Wait for completion, verify report.md and sequences.fasta in the actual output directory printed by the command, and report the status, output directory, and both paths. If it fails, report the error and stop.
```

</details>

The first run writes to `runs/my-denovo/`. Running the same name again without `--resume` creates `runs/my-denovo-1/`, `runs/my-denovo-2/`, and so on instead of overwriting earlier results; the terminal prints the actual directory. Use `hl status <dir>` to check progress or read a saved run.

- `report.md` shows run status, scores, **Final** (last step), and **Best** (best-scoring step). See [Example output](../../docs/user-guide/report.md).
- `sequences.fasta` contains the **Final** and **Best** sequences.
- `summary.json`, `history.json`, and `resolved.toml` store structured metrics, step history, and the resolved configuration.

> **AI prompt · Check status and explain report:** Run `hl status` on my output directory, then read `report.md` and `sequences.fasta`. Summarize the status, actual directory, **Final** and **Best** steps and scores, and whether their sequences match. Read-only; do not start, resume, or modify any run.

For inverse folding, we recommend [ProteinMPNN](https://github.com/dauparas/ProteinMPNN).

## References

- [ColabDesign](https://github.com/sokrypton/ColabDesign/blob/main/colabdesign/af/loss.py#L283-L309) and [BindCraft](https://github.com/martinpacesa/BindCraft/blob/main/functions/colabdesign_utils.py#L352-L376) — distogram contact, entropy, and helix-bias conventions.

[All tasks](../README.md) · [Installation](../../docs/getting-started/install.md) · [Inputs](../../docs/user-guide/inputs.md) · [Running](../../docs/user-guide/running.md) · [Results](../../docs/user-guide/results.md) · [简体中文](README.zh-CN.md)
