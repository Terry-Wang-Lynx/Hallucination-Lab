# Example output

Simulated output for [`examples/denovo/example.toml`](../../examples/denovo/example.toml).

**demo-denovo** · Completed · De novo Design · Step 100 of 100

| Record | Step | Score | FASTA record |
| --- | ---: | ---: | --- |
| **Final** | 100 | 0.42 | `final_A` |
| **Best** | 84 | 0.38 | `best_A` |

![Simulated score history across 100 steps](../assets/example-history.svg)

Lower scores are better in this simulated report: **Best** reached the lowest score at step 84, while **Final** is the result at step 100.

## Files in `runs/demo-denovo/`

- `report.md` — run status, backend used, scores, and sequences for **Final** and **Best**.
- `sequences.fasta` — designed sequences (`final_A` and `best_A`; multi-chain runs list each chain, and multi-state runs prefix each state).
- `summary.json` — structured metrics, software version, and backend record.
- `history.json` — per-step scores and sequences across all 100 steps.
- `resolved.toml` — full configuration used for the run.

Start with `report.md` to confirm the run completed and compare **Final** and **Best**, then take candidate sequences from `sequences.fasta`.

**AI prompt · Read a real run report**

```text
Open runs/demo-denovo/ (or the run directory I specify) in read-only mode. Read report.md and sequences.fasta, then report the status, the steps and scores for Final and Best, and whether their sequences match. Do not modify files or start a run.
```

---

[Read your results](results.md) · [Quick start](../getting-started/quickstart.md) · [Running tasks](running.md)
