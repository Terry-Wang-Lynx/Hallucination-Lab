# Read your results

Open **`report.md`** in the output folder (for example `runs/demo-denovo/`). Check the run status below the title, review the **Final**/**Best** comparison table and embedded `history.svg` score plot (omitted if no evaluations completed), then inspect the sequences.

**AI prompt · Read and summarize results**

```text
Run `hl status <dir> --json` in read-only mode. Report status and progress.
For a batch, summarize each entry in `tasks`. For entries with a report, check
each `output_dir` with the same command and verify that `attempt` matches the batch.
Only read files when this attempt returns both `report_path` and `sequences_path`.
Compare Final and Best steps, scores and sequences when available.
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
| Check completion, **Final**/**Best** table, and score plot | `report.md` |
| View the score plot directly (omitted if no evaluations completed) | `history.svg` |
| Take candidate sequences for downstream work | `sequences.fasta` |
| Read results from a script | `summary.json` |
| Inspect per-step scores and sequences | `history.json` |
| Inspect or reuse the effective settings | `resolved.toml` |

## Incomplete runs and batches

Check progress with `hl status runs/<name>`. During a resume, files from a previous attempt may still be on disk. Add `--json` and wait for both `report_path` and `sequences_path` before reading the current results. Partial reports show completed evaluations only.

Use `hl status runs/batch` for a batch. Completed results remain available even if another task fails.

<details>
<summary>Technical details and exports</summary>

- **Actual backend**: The status line in `report.md` and `summary.json` record which backend actually ran (and any fallback reason), separate from the planned backend shown by `hl check`.
- **Run state files**: Each saved run directory keeps `task.json` (task identity and `run_id`), `.lock` (active process lock checked for `liveness`), `checkpoint.npz` (latest resumable snapshot while unfinished; removed after `COMPLETED`), and optional `distograms-<step>.npz` files (when `run.retain_distograms = true`). Leave `task.json` and `checkpoint.npz` in place if you plan to inspect or resume the run.
- **Scoring and standalone exports**: For exact score and ranking definitions, see [Mathematical definitions](../developer-guide/math.md). To export a standalone copy of a finished run to a new folder, use `RunResult.export(directory)` in the [Python API](../reference/api.md).

</details>

---

[Example output](report.md) · [Running tasks](running.md) · [Troubleshooting](faq.md)
