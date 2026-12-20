# Multi-chain Design

[Examples](../README.md) · [README](../../README.md) · [简体中文](README.zh-CN.md)

Use Multi-chain Design to design multi-chain protein complexes de novo, or to edit selected chains or positions in an existing complex. The built-in example is an A₂B₂ heterotetramer with four 64-residue chains.

**Recommended tools:** [ColabDesign](https://github.com/sokrypton/ColabDesign), [AlphaDesign](https://pubmed.ncbi.nlm.nih.gov/40527958/).

[Quick start](#quick-start) · [Default configuration](#default-configuration) · [Use your own inputs](#use-your-own-inputs) · [Loss and tunable defaults](#loss-and-tunable-defaults) · [Optional cyclic symmetry](#optional-cyclic-symmetry) · [Outputs](#outputs) · [Reference](#reference)

## Quick start

Follow the [installation guide](../../docs/getting-started.md#prerequisites), then set your local `af3.bin` weights path and disable JAX GPU memory preallocation once in the current Bash session:

```bash
AF3_WEIGHTS="/path/to/af3.bin"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
```

Run a read-only CPU preflight check, then run on a GPU and export results:

```bash
# 1. CPU preflight (confirm request_status="DONE" and payload.ok=true)
hallucination-lab-multichain check --operation run --weights "$AF3_WEIGHTS"

# 2. GPU run (default A2B2 100 steps, balanced_cuda)
hallucination-lab-multichain run --weights "$AF3_WEIGHTS" --output ./runs/multichain_a2b2_s0

# 3. Confirm completion (run_status="COMPLETED") and export
hallucination-lab-multichain status --run-dir ./runs/multichain_a2b2_s0
hallucination-lab-multichain export --run-dir ./runs/multichain_a2b2_s0 --output ./exports/multichain_a2b2_s0 --format markdown
```

Use a new `--output` directory for each run or export. Common extra commands (run from the repository root):

```bash
# Run directly from the bundled TOML config
hallucination-lab-multichain run --config examples/multichain/a2b2_denovo.toml --weights "$AF3_WEIGHTS" --output ./runs/multichain_a2b2_toml

# Score an explicit candidate pair of sequences on GPU (use --wt only when redesigning existing sequences)
hallucination-lab-multichain score --weights "$AF3_WEIGHTS" \
  --var-seq "group_a=REPLACE_WITH_64AA_GROUP_A" \
  --var-seq "group_b=REPLACE_WITH_64AA_GROUP_B"

# Switch compute implementation (native | balanced_jax | balanced_cuda | fast)
hallucination-lab-multichain run --weights "$AF3_WEIGHTS" --implementation native --output ./runs/multichain_native

# Multi-seed batch in one GPU process
hallucination-lab-multichain batch --seeds 0,1,2 --weights "$AF3_WEIGHTS" --output ./runs/multichain_batch
```

Single-run checkpoint/resume and batch resume follow the core engine workflow ([Batch runtime](../../docs/batch-runtime.md)).

## Default configuration

| Item | Built-in preset (`a2b2_denovo`) |
| --- | --- |
| Sequence group `group_a` | Chains `A` and `C` (64 aa each, de novo), sharing one sequence (`group_a`) |
| Sequence group `group_b` | Chains `B` and `D` (64 aa each, de novo), sharing one sequence (`group_b`) |
| Chain interactions | `(A, B)`, `(A, D)`, `(C, B)`, and `(C, D)` connect all four chains; `(A, C)` and `(B, D)` are left unconstrained |
| Initialization | `init_mode = "random"`, `init_std = 0.02`, `root_seed = 0`, `feature_seed = 101`, query-only (`num_msa = 2`) |
| Schedule and optimizer | `colabdesign_3stage` (`40` soft + `40` temp + `20` hard = 100 steps, `recycle_count = 1`), `Adam` (`learning_rate = 0.1`) |
| Backend | Default `balanced_cuda`; supports `native`, `balanced_jax`, `balanced_cuda`, and `fast` |

The static [`a2b2_denovo.toml`](a2b2_denovo.toml) file matches this preset. Copy and edit it for `--config`, or pass it to the core CLI (`hallucination-lab run --config examples/multichain/a2b2_denovo.toml --loss-impl hallucination_lab.applications.multichain.loss:build_multichain_loss ...`). Inspect the compiled JSON config with `hallucination-lab-multichain show-config`.

## Use your own inputs

Use `hallucination_lab.applications.multichain` in Python to set chain counts, lengths, which chains share a sequence (`chain_ids`), which chains stay fixed (`fixed=True`), and which pairs interact (`interactions`). List enough pairs in `interactions` to connect all chains into one complex; unlisted pairs stay unconstrained.

```python
from hallucination_lab.applications import multichain

# Example 1: De novo homotrimer (chains A, B, C share one 48-aa sequence)
cfg_homo = multichain.build_multichain_config(
    preset=None,
    chain_groups=[{"group_id": "subunit", "chain_ids": ["A", "B", "C"], "length": 48}],
    interactions=[["A", "B"], ["B", "C"], ["A", "C"]],
    weights_path="/path/to/af3.bin",
)

# Example 2: Fixed chain A + chains B and C sharing one partially redesigned sequence
cfg_partial = multichain.build_multichain_config(
    preset=None,
    chain_groups=[
        {
            "group_id": "scaffold",
            "chain_id": "A",
            "sequence": "REPLACE_WITH_FIXED_CHAIN_A",
            "fixed": True,
            "unpaired_msa_path": "/path/to/chain_a.a3m",  # optional
        },
        {
            "group_id": "partner",
            "chain_ids": ["B", "C"],
            "sequence": "REPLACE_WITH_EXISTING_PARTNER_SEQ",
            "editable_residues_1based": [5, 6, 7, 12, 13, 14],  # omit for full redesign
        },
    ],
    interactions=[["A", "B"], ["A", "C"]],  # (B, C) stays unconstrained
    init_mode="wt_noisy",                   # default when all designed groups start from given sequences
    weights_path="/path/to/af3.bin",
)

multichain.check(target_operation="run", config=cfg_partial)
multichain.run(output_dir="./runs/multichain_partial", config=cfg_partial)
multichain.export(run_dir="./runs/multichain_partial", output_dir="./exports/multichain_partial", format="markdown")
```

To adjust a few fields on the default preset or a custom TOML without writing Python, use repeatable `--set` overrides (see [Parameter reference](../../docs/parameter-reference.md)):

```bash
hallucination-lab-multichain run \
  --weights "$AF3_WEIGHTS" \
  --set 'run.root_seed=7' \
  --set 'loss.params.inter_cutoff_A=12.0' \
  --output ./runs/multichain_s7
```

## Loss and tunable defaults

`MultichainDesignLoss` (`hallucination_lab.applications.multichain.design_loss`) combines three distogram terms (`0.50 * inter_contact + 0.30 * intra_contact + 0.20 * interface_entropy`, lower is better):

| Term | Default weight | Tunable defaults | Meaning |
| --- | ---: | --- | --- |
| `inter_contact` | `0.50` | `inter_cutoff_A = 14.0`, `inter_top_k = 2`, `inter_patch_size = 12`, `interaction_weights = None` | Bidirectional contact NLL / `ln(64)` across each interacting pair (equal interface weights by default; explicit `interaction_weights` must be positive) |
| `intra_contact` | `0.30` | `intra_cutoff_A = 14.0`, `intra_top_k = 2`, `intra_seqsep = 9` | Per-chain long-range (`\|i - j\| >= intra_seqsep`) folding contact NLL / `ln(64)`, averaged across chains |
| `interface_entropy` | `0.20` | — | Normalized distogram entropy across each interacting pair |

All weights, cutoffs, top-k / patch sizes, and `intra_seqsep` can be tuned via `[loss.params]`, `--set 'loss.params.<key>=...'`, or `build_multichain_config(...)`. Optimization outputs discrete sequences and distograms; verify candidate complexes with independent 3D structure prediction.

## Optional cyclic symmetry

Add `loss.params.symmetry` to include an optional `C2`, `C3`, or `C4` cyclic symmetry term (off by default).

| Field | Value |
| --- | --- |
| `type` | `"C2"`, `"C3"`, or `"C4"` |
| `units` | `n` repeating units in order, each listing one or more chain IDs (for example `[["A"], ["B"], ["C"]]` for a C3 homotrimer, or `[["A", "B"], ["C", "D"]]` for A₂B₂). List each protein chain once; matching positions across units must have the same length, sequence variable, and fixed residues; replacing each unit with the next must keep the same interaction pairs. |
| `weight` | Non-negative finite float (`0` leaves the term inactive; the C3 example uses `0.1`). |

See [`c3_homotrimer_symmetry.toml`](c3_homotrimer_symmetry.toml) for a runnable C3 example:

```bash
hallucination-lab-multichain check --operation run --config examples/multichain/c3_homotrimer_symmetry.toml --weights "$AF3_WEIGHTS"
hallucination-lab-multichain run --config examples/multichain/c3_homotrimer_symmetry.toml --weights "$AF3_WEIGHTS" --output ./runs/multichain_c3_sym
```

When `weight > 0`, `summary.json` and `history.json` also record `base_loss` and `symmetry`.

## Outputs

After `export --format markdown`, open `./exports/multichain_a2b2_s0/report.md`. The same directory also contains:

- `summary.json`: run status plus `final` and `best`. Each result contains the sequences and scores for all chains from its step:
  - `final` comes from the last completed step (`commit 100` under the default 40+40+20 schedule).
  - `best` comes from the step with the lowest evaluation score across comparable steps (`0..N`), breaking ties by earliest step.
- `history.json`: per-step optimization and evaluation metrics, including total score and per-chain / per-interface terms.
- `resolved_config.json` and `distograms/`: effective resolved config and exported distogram arrays. Actual backend and fallback records are in `runs/multichain_a2b2_s0/revisions/manifest_*.json` and `report.md`.

## Reference

- [ColabDesign](https://github.com/sokrypton/ColabDesign) (`colabdesign/af/loss.py`) — distogram contact and entropy loss conventions.
- [AlphaDesign](https://pubmed.ncbi.nlm.nih.gov/40527958/) — *AlphaDesign: A de novo protein design framework based on AlphaFold* (Jendrusch et al., *Molecular Systems Biology*, 2025).
