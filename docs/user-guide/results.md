# Read your results

Open **`report.md`** in the output folder (for example `runs/demo-denovo/`). Check the run status below the title, then compare **Final** and **Best**.

**AI prompt · Read and summarize results**

```text
Read the specified Hallucination Lab run or batch directory in read-only mode. Report each run's status, file paths, the steps and scores for Final and Best, and whether their sequences match. Do not modify files or start a run.
```

## Final and Best

| Record | Meaning |
| --- | --- |
| **Final** | The last completed step. |
| **Best** | The step with the best score (lowest for standard minimization tasks; ties pick the earliest step). |

The two records can be identical. For a multi-chain complex, each record keeps every chain from the same step; for a multi-state task (`sbp`), each chain is labeled with its state (`apo` or `holo`). **Best** compares steps within that run.

[Open the example output](report.md)

## Which file should I open?

| Goal | File |
| --- | --- |
| Check completion and compare **Final** and **Best** | `report.md` |
| Take candidate sequences for downstream work | `sequences.fasta` |
| Read results from a script | `summary.json` |
| Review the score trajectory across steps | `history.json` |
| Inspect or reuse the effective settings | `resolved.toml` |

## Incomplete runs and batches

While a job is still running, `report.md` is not written yet—check live progress with `hl status runs/<name>`. If a run stopped early or was interrupted, `report.md` covers completed steps only. For a batch, check `batch_summary.json` (or `hl status runs/batch`); finished runs remain usable even if another task failed.

<details>
<summary>Technical details and engine exports</summary>

- **Actual backend**: The status line in `report.md` and `summary.json` record which backend actually ran (and any fallback reason), separate from the planned backend shown by `hl check`.
- **Internal state**: Each run directory keeps a hidden `.internal/` folder used by `hl status` and `--resume`. Leave it in place if you plan to inspect or resume the run.
- **Scoring and engine exports**: For exact score and ranking definitions, see [Mathematical definitions](../developer-guide/math.md). For lower-level `hallucination-lab export` bundles, see [CLI reference](../reference/cli.md).

</details>

---

[Example output](report.md) · [Running tasks](running.md) · [Troubleshooting](faq.md)
