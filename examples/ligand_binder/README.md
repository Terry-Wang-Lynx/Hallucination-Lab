# Ligand Binder Design

[Examples](../README.md) · [README](../../README.md) · [简体中文](README.zh-CN.md)

Ligand Binder Design builds single- or multi-chain proteins from scratch (or redesigns existing chains) to bind one or more fixed ligands (`ccd`, `smiles`, or `user_ccd`) without pre-specifying a pocket. The built-in example (`caffeine_binder_100`) designs a 100-residue single chain for caffeine (CCD `CFF`). To edit fixed pocket sites on an existing scaffold instead, use [Pocket Design](../pocket/README.md); for dual-state allosteric design, see [SBP Design](../sbp/README.md).

[Quick start](#quick-start) · [Default configuration](#default-configuration) · [Use your own inputs](#use-your-own-inputs) · [Loss and tunable defaults](#loss-and-tunable-defaults) · [Outputs](#outputs) · [Reference](#reference)

## Quick start

After [installation](../../docs/getting-started.md#prerequisites), set your local `af3.bin` path and run a CPU preflight, GPU job, and export:

```bash
AF3_WEIGHTS="/path/to/af3.bin"
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# 1. CPU preflight (confirm request_status="DONE" and payload.ok=true)
hallucination-lab-ligand-binder check --operation run --weights "$AF3_WEIGHTS"

# 2. GPU run (100-residue chain + caffeine CFF, 100 steps, balanced_cuda)
hallucination-lab-ligand-binder run --weights "$AF3_WEIGHTS" --output ./runs/ligand_binder_s0

# 3. Confirm completion (run_status="COMPLETED") and export
hallucination-lab-ligand-binder status --run-dir ./runs/ligand_binder_s0
hallucination-lab-ligand-binder export --run-dir ./runs/ligand_binder_s0 --output ./exports/ligand_binder_s0 --format markdown
```

Use a new `--output` directory for each run or export. Common extra commands (from the repository root):

```bash
# Run from the bundled TOML config
hallucination-lab-ligand-binder run --config examples/ligand_binder/caffeine_binder_100.toml --weights "$AF3_WEIGHTS" --output ./runs/ligand_binder_toml

# Score an explicit candidate sequence on GPU (use --wt only when redesigning existing sequences)
hallucination-lab-ligand-binder score --weights "$AF3_WEIGHTS" --var-seq "binder=REPLACE_WITH_100AA_SEQUENCE"

# Switch compute implementation (native | balanced_jax | balanced_cuda | fast) or run a multi-seed batch
hallucination-lab-ligand-binder run --weights "$AF3_WEIGHTS" --implementation native --output ./runs/ligand_binder_native
hallucination-lab-ligand-binder batch --seeds 0,1,2 --weights "$AF3_WEIGHTS" --output ./runs/ligand_binder_batch
```

Checkpoint/resume and batch resume follow the core workflow ([API and CLI](../../docs/api-and-cli.md#snapshots-resume-control-and-export), [Batch runtime](../../docs/batch-runtime.md)).

## Default configuration

| Item | Built-in preset (`caffeine_binder_100`) |
| --- | --- |
| Protein chain | Chain `A`: 100 aa, de novo (`var_id = "binder"`, query-only `num_msa = 2`, no templates) |
| Ligand (fixed) | Chain `L`: caffeine (CCD `CFF`, `copy_index = 1`) |
| Candidate pocket | Full protein; top `12` residues re-selected dynamically on each forward pass |
| Initialization | `init_mode = "random"`, `init_std = 0.02`, `root_seed = 0`, `feature_seed = 101`, `token_buckets = [128]` |
| Schedule and optimizer | `colabdesign_3stage` (`40` soft + `40` temp + `20` hard = 100 steps, `recycle_count = 1`), `Adam` (`learning_rate = 0.1`) |
| Backend | Default `balanced_cuda`; supports `native`, `balanced_jax`, `balanced_cuda`, and `fast` |

[`caffeine_binder_100.toml`](caffeine_binder_100.toml) matches this preset for file edits or the core CLI (`hallucination-lab run --config examples/ligand_binder/caffeine_binder_100.toml --loss-impl hallucination_lab.applications.ligand_binder.loss:build_ligand_binder_loss ...`). Inspect the compiled JSON config with `hallucination-lab-ligand-binder show-config`.

## Use your own inputs

Use `hallucination_lab.applications.ligand_binder` to customize ligands, pockets, or multi-chain complexes in Python. The two examples below are independent, and their example ligands work as written once you replace `/path/to/af3.bin`.

### Single-chain binder for two ligands

```python
from hallucination_lab.applications import ligand_binder

cfg_multi_lig = ligand_binder.build_ligand_binder_config(
    preset=None,
    length=120,
    ligands=[
        {"kind": "smiles", "chain_id": "L", "smiles": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"},
        {"kind": "ccd", "chain_id": "M", "ccd_ids": ["CFF"]},
    ],
    ligand_weights={"L": 1.0, "M": 1.0},  # optional; equal weights by default
    ligand_pockets={
        "L": {"residue_ranges_1based": {"A": [[10, 70]]}},
        "M": {"residue_ranges_1based": {"A": [[50, 115]]}},
    },
    weights_path="/path/to/af3.bin",
)

ligand_binder.check(target_operation="run", config=cfg_multi_lig)
ligand_binder.run(output_dir="./runs/ligand_binder_multi", config=cfg_multi_lig)
ligand_binder.export(run_dir="./runs/ligand_binder_multi", output_dir="./exports/ligand_binder_multi", format="markdown")
```

### Two chains sharing one pocket

```python
from hallucination_lab.applications import ligand_binder

cfg_dimer = ligand_binder.build_ligand_binder_config(
    preset=None,
    chain_groups=[{"group_id": "subunit", "chain_ids": ["A", "B"], "length": 80}],
    interactions=[["A", "B"]],  # required for >= 2 protein chains; must connect all protein chains
    ligand={"kind": "ccd", "chain_id": "L", "ccd_ids": ["CFF"]},
    ligand_pockets={"L": {"chain_ids": ["A", "B"], "shared_chains": True}},
    symmetry={"type": "C2", "units": [["A"], ["B"]], "weight": 0.1},  # protein chains only
    weights_path="/path/to/af3.bin",
)

ligand_binder.check(target_operation="run", config=cfg_dimer)
ligand_binder.run(output_dir="./runs/ligand_binder_dimer", config=cfg_dimer)
ligand_binder.export(run_dir="./runs/ligand_binder_dimer", output_dir="./exports/ligand_binder_dimer", format="markdown")
```

Each physical ligand copy needs a unique `chain_id`. Use `candidate_pocket` (shared default) or per-ligand `ligand_pockets` (`chain_ids`, `residues_1based`, `residue_ranges_1based`, `shared_chains=True`) to narrow candidate sites; ligands may share protein residues. Redesign, fixed positions/chains, MSA/templates, `helix_bias` / `helix_bias_regions`, and multi-chain `chain_groups` / `interactions` / `C2`–`C4` `symmetry` (protein chains only; ligands stay free, central, or per-subunit) follow [De novo Design](../denovo/README.md) and [Multi-chain Design](../multichain/README.md).

For quick CLI tweaks use repeatable `--set` overrides (see [Parameter reference](../../docs/parameter-reference.md)):

```bash
hallucination-lab-ligand-binder run \
  --weights "$AF3_WEIGHTS" \
  --set 'run.root_seed=7' \
  --set 'loss.params.pocket_size=16' \
  --set 'loss.params.helix_bias=0.5' \
  --output ./runs/ligand_binder_s7
```

## Loss and tunable defaults

`LigandBinderDesignLoss` (`hallucination_lab.applications.ligand_binder.design_loss`) minimizes a weighted base score (lower is better): `0.40 F + 0.60 B` for a single chain, or `0.30 F + 0.20 I + 0.50 B` for multi-chain complexes (`>= 2` protein chains).

| Group | Default weight | Tunable defaults | Meaning |
| --- | ---: | --- | --- |
| `folding` (`F`) | `0.40` (1 chain) / `0.30` (multi) | `intra_contact_weight = 0.80`, `intra_entropy_weight = 0.20`, `intra_cutoff_A = 14.0`, `intra_top_k = 2`, `intra_seqsep = 9` | Per-chain long-range contact NLL / `ln(64)` and entropy, equally averaged across protein chains |
| `assembly` (`I`) | `0.0` (1 chain) / `0.20` (multi) | `inter_contact_weight = 5.0`, `interface_entropy_weight = 2.0`, `inter_cutoff_A = 14.0`, `inter_top_k = 2`, `inter_patch_size = 12`, `interaction_weights = None` | Normalized `5:2` bidirectional interface contact and entropy across specified undirected edges |
| `ligand_binding` (`B`) | `0.60` (1 chain) / `0.50` (multi) | `pocket_contact_weight = 0.45`, `ligand_coverage_weight = 0.35`, `pocket_entropy_weight = 0.20`, `clash_cutoff_A = 2.3125`, `contact_cutoff_A = 8.0`, `pocket_top_k = 3`, `pocket_size = 12`, `ligand_top_k = 2`, `ligand_weights = None` | Scored per physical ligand and normalized weighted-averaged across ligands (no worst-ligand penalty) |
| `helix_bias` / `symmetry` | off | `helix_cutoff_A = 6.0`; `symmetry = {type, units, weight}` | Independent additive terms added to `base_loss` (`symmetry` applies to protein chains only) |

On each forward pass, contact bins use lower edges in `[2.3125, 8) Å` (`-log(P + 1e-8) / ln(64)`): each candidate residue averages its best `3` ligand heavy-atom contacts, and the top `12` residues are chosen (or up to `ceil(pocket_size / m)` per chain under `shared_chains = True`, averaged per chain then equally across the `m` chains; indices do not receive gradients while selected values do). `ligand_coverage` averages each heavy atom's best `2` selected residues, and `pocket_entropy` averages normalized Shannon entropy over valid selected–ligand pairs.

Compare `base_loss` when varying helix-bias or symmetry weights. Optimization outputs discrete sequences and distograms; evaluate candidates across multiple seeds with independent 3D structure prediction (fold, pocket continuity, ligand placement, clashes, assembly). Predicted structures are not experimental affinity evidence.

## Outputs

After `export --format markdown`, start with `./exports/ligand_binder_s0/report.md`:

- `summary.json`: run status and `final` (last completed step) and `best` (lowest comparable discrete evaluation score, earliest step on ties), each with the full chain group and score breakdown from that step.
- `history.json`: per-step `base_loss`, `folding` (`folding:<cid>`), multi-chain `assembly` (`assembly:<label>`), `ligand_binding`, `pocket_contact`, `ligand_coverage`, `pocket_entropy`, per-ligand metrics (`ligand_binding:<lcid>`, `selected_pocket_size:<lcid>`, etc.), and `helix_bias_loss` / `symmetry` when active.
- `resolved_config.json` and `distograms/`: effective config and exported distograms; actual backend and any JAX fallback are recorded in `runs/ligand_binder_s0/revisions/manifest_*.json` and `report.md`.

## Reference

- Caffeine ligand definition from RCSB CCD [CFF](https://www.rcsb.org/ligand/CFF).
- [Pocket Design](../pocket/README.md), [ColabDesign](https://github.com/sokrypton/ColabDesign/blob/main/colabdesign/af/loss.py#L283-L309), and [BindCraft](https://github.com/martinpacesa/BindCraft/blob/main/functions/colabdesign_utils.py#L352-L376) — distogram pocket, contact, entropy, and helix-bias conventions.
