# Example output

Simulated output for [`examples/denovo/example.toml`](../../examples/denovo/example.toml).

**demo-denovo** · Completed · De novo Design · Step 100 of 100

| Record | Step | Score | FASTA record |
| --- | ---: | ---: | --- |
| **Final** | 100 | 0.42 | `final_A` |
| **Best** | 84 | 0.38 | `best_A` |

![Simulated score history across 100 steps](../assets/example-history.svg)

In this example, the lowest score was 0.38 at step 84. The run ended at step 100 with a score of 0.42.

## Files in `runs/demo-denovo/`

- `report.md` — run status, backend used, **Final**/**Best** comparison table, embedded `history.svg` plot (when evaluations completed), detailed scores, and sequences.
- `history.svg` — score-history plot embedded in `report.md` (omitted if no evaluations completed).
- `sequences.fasta` — designed sequences (`final_A` and `best_A`; multi-chain runs list each chain, and multi-state runs prefix each state).
- `summary.json` — structured metrics, software version, and backend record.
- `history.json` — per-step scores and sequences across all 100 steps.
- `resolved.toml` — full configuration used for the run.

Start with `report.md` to confirm completion and compare **Final** and **Best**, then take candidate sequences from `sequences.fasta`.

**AI prompt · Read a real run report**

```text
Run `hl status runs/demo-denovo --json` in read-only mode. Substitute my output directory if provided.
Report `status` and `actual_backend`. Only if this attempt returns both `report_path`
and `sequences_path`, read those files and compare Final and Best steps, scores and sequences.
```

---

[Read your results](results.md) · [Quick start](../getting-started/quickstart.md) · [Running tasks](running.md)
