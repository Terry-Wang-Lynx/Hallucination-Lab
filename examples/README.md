# Public Reproducible Examples

This directory contains minimal reproducible examples for the PR1 AlphaFold 3 Distogram Hallucination core engine (original AF3 trunk + Distogram head only; **zero Diffusion**).

## Scope & Neutral Probe Loss

All three M5 case examples use `examples.m5_probe_loss:build_distogram_bin_probe` (`bin_index = 31`), a bio-function-neutral, differentiable single-term numerical probe computing the mean probability of one middle Distogram bin (`31` out of `0..63`) over all valid token pairs (`pair_valid_mask`). It does **not** optimize contacts, affinity, specificity, or biological function; it exists solely to verify end-to-end forward/backward execution, variable updates, fixed-region invariance, pure-hard `EvalProtocol`/`score`, `final`/`best` recording, checkpoint/resume, and `export`.

Other files in this directory:
- `m3_reference_run.py`: compact M3 core engine reference script.
- `m4_custom_extensions.py`, `m4_example_config.toml`: M4 public custom Loss (`ContactEntropyLoss`) and custom Optimizer (`ClippedRMSPropOptimizer`) examples.
- `benchmark_summary.py`, `m6_baseline_metrics.json`: standalone stdlib tool and sanitized M6 pure numeric dataset (no sequences, paths, or private IDs) to recompute `docs/performance-baseline.md` tables offline, compare same-schema measurements, and time generic commands/stages.

## Three Formal Minimal Examples

| Case | Config | Public Reference (RCSB PDB) | Fixed / Editable Setup | Tokens (Bucket) |
|---|---|---|---|---|
| 1. GFP Binder | `m5_case1_gfp_binder_9f22.toml` | `9F22` (*Commun Biol* 2025, DOI `10.1038/s42003-025-08352-w`, rev. 2025-11-12) | Chain `A` eGFP fixed (`241` aa); chain `B` short `15`-aa random-start non-antibody demo chain fully editable (`init_mode="random"`, `init_std=0.02`; 9F22 DARPin chain `B` is **not** used). | `256` (`[256]`) |
| 2. ALFA-tag + NbALFA VHH | `m5_case2_vhh_alfa_6i2g.toml` | `6I2G` Biological Assembly 1 (`A+B`, *Nat Commun* 2019, DOI `10.1038/s41467-019-12301-7`, rev. 2024-01-24) | Chain `A` complete NbALFA VHH (`124` standard aa) with an arbitrary 4-position local software-test editable slice `A101–A104` (0-based `100..103`, WT `HVLE`, `init_mode="sequence"`) and remaining `120` residues fixed; chain `B` fixed linear unmodified ALFA-tag (`15` aa, `PSRLEEELRRRLTEP`). | `139` (`[144]`) |
| 3. Small-Molecule Pocket | `m5_case3_pocket_8uqf_cff.toml` | `8UQF` Biological Assembly 1 (`hcy129_mpnn5` chain `A`, *Nat Commun* 2026, DOI `10.1038/s41467-026-70953-8`, rev. 2026-07-08) + CCD `CFF` | Chain `A` (`135` standard aa) with `18` original `HCY` pocket residues editable (0-based `19,20,23,55,58,59,62,67,69,93,95,104,106,108,110,124,126,128`, WT `WYMFMIALVAMFVDYLSI`, `init_mode="sequence"`) and `117` fixed; fixed ligand chain `C` uses CCD `CFF` (caffeine, `C8H10N4O2`, `14` heavy atoms). Original `HCY` (cortisol) is **not** retained and no ligand is generated. | `149` (`[160]`) |

### Exact Sequence & Structure Conversions

- **9F22 mmCIF SHA-256**: `004a1a90d522b270b2879e79a2754208d29faf2d001eb3603e754a8ab9b4f0d3`.
  - Entity 1 (`A`) has `239` `_entity_poly_seq` entries with mature chromophore `CRO` at `_entity_poly_seq.num = 68` (`auth_seq_id = 66`, between `LEU 64` and `VAL 68`). Following `9F22.cif` `_entity_poly.pdbx_seq_one_letter_code_can`, `CRO` is explicitly represented as its standard linear precursor `TYG` at 1-based positions `68–70` (0-based `67–69`), yielding `241` standard amino acids. Non-polymers (`EDO`, `BR`, `HOH`) and DARPin chain `B` are omitted.
- **6I2G mmCIF SHA-256**: `2076eecb1471beaaee9191990ea8dd026a59ec4780d8e23938a17f6af03746fd`.
  - Biological Assembly 1 polymer chains `A` (entity 1, NbALFA VHH, `124` standard aa) and `B` (entity 2, ALFA-tag peptide, `15` positions); non-polymers (`SO4`, `HOH`) are omitted.
  - Chain `A` uses an arbitrary 4-position local editable slice (`A101–A104`, 0-based `100..103`, WT `HVLE`) purely to test local sequence editing and fixed-region invariance (no functional/binding site selection).
  - Chain `B` in `6I2G.cif` has chemically modified terminal prolines at positions 1 (`N7P`, 1-acetyl-L-proline) and 15 (`LPD`, L-prolinamide). Because PR1 supports only the 20 standard unmodified amino acids, both are represented by their unmodified standard parent `Pro` (`P`), yielding the linear sequence `PSRLEEELRRRLTEP` (matching `_entity_poly.pdbx_seq_one_letter_code_can` and the core ALFA-tag sequence in Gotzke et al., 2019, *Nat Commun* `10.1038/s41467-019-12301-7`). This representation does **not** claim to reproduce the N-terminal acetylation or C-terminal amidation chemical modifications.
- **8UQF mmCIF SHA-256**: `76a08cac395d0dd4b53cd1d9152701f0df52aafafca52230102223a9d709049a`.
  - Biological Assembly 1 protein chain `A` (`hcy129_mpnn5`, `135` standard aa; zero non-standard residues).
  - Original pocket selection: every chain `A` residue having at least one heavy atom within `<= 4.5 A` of any heavy atom of Assembly 1 cortisol `HCY` (`label_asym_id = C`, `26` heavy atoms) in `8UQF.cif` (`18` residues, max included distance `4.349 A`, min excluded distance `4.558 A`).
  - Original `HCY` and waters (`HOH`) are omitted; caffeine (`CFF`, verified present in the official AF3 CCD with `14` heavy atoms) is supplied as fixed ligand chain `C`.

### MSA Budget Note for Query-Only Examples

- Case 1 (`9F22`, 256 tokens) supplies query-only input (`1` active MSA row, `0` homologs) and explicitly sets `model.num_msa = 16` to cover all active input rows without truncation while eliminating blank MSA padding on 24 GB GPUs. This is **not** assumed numerically identical to `model.num_msa = 1024`; full `num_msa = 1024` backward VRAM scaling on larger complexes is tracked for PR2.
- Case 2 (`6I2G`, 139 tokens) and Case 3 (`8UQF + CFF`, 149 tokens) both run with default `model.num_msa = 1024` and default `max_templates = 4`.

## Quickstart Commands (CLI)

### Standalone Installed Package (Outside the Development Tree)

Extract `examples/` from the standard source distribution (`hallucination_lab-0.1.0.dev0.tar.gz`) into any clean working directory outside the repository checkout, and run the installed `hallucination-lab` CLI with `PYTHONPATH="$PWD"` (exposing only `./examples`, while `hallucination_lab` imports strictly from installed `site-packages`):

```sh
tar -xzf /path/to/dist/hallucination_lab-0.1.0.dev0.tar.gz \
  --strip-components=1 hallucination_lab-0.1.0.dev0/examples

# 1. Read-only preflight check (zero forwards, zero files created)
PYTHONPATH="$PWD" hallucination-lab check \
  --operation run \
  --config examples/m5_case1_gfp_binder_9f22.toml \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --loss-impl examples.m5_probe_loss:build_distogram_bin_probe

# 2. Standalone pure-hard evaluation (score)
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
PYTHONPATH="$PWD" hallucination-lab score \
  --config examples/m5_case2_vhh_alfa_6i2g.toml \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --var-seq vhh_local_demo=HVLE \
  --loss-impl examples.m5_probe_loss:build_distogram_bin_probe

# 3. Short optimization run + read-only export
#    (Optional: XLA_FLAGS="--xla_gpu_autotune_level=0" matched in two tested empty-cache
#     Case 1 runs on the same RTX 4090/env; not a general guarantee, and default Case 1
#     cold-compile remains FAIL — see docs/known-limitations.md)
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
PYTHONPATH="$PWD" hallucination-lab run \
  --config examples/m5_case3_pocket_8uqf_cff.toml \
  --output ./runs/case3_run \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --loss-impl examples.m5_probe_loss:build_distogram_bin_probe

hallucination-lab export \
  --run-dir ./runs/case3_run \
  --output ./exports/case3_json \
  --format json

# 4. M4 custom Loss + custom Optimizer preflight check
PYTHONPATH="$PWD" hallucination-lab check \
  --operation run \
  --config examples/m4_example_config.toml \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --loss-impl examples.m4_custom_extensions:build_contact_loss \
  --optimizer-impl examples.m4_custom_extensions:build_clipped_rmsprop
```

### Development Checkout Alternative

From the repository root (without installing the wheel), run with official AF3 weights (`/path/to/af3.bin`) and `PYTHONPATH=src:.`:

```sh
# 1. Read-only preflight check (zero forwards, zero files created)
PYTHONPATH=src:. python -m hallucination_lab check \
  --operation run \
  --config examples/m5_case1_gfp_binder_9f22.toml \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --loss-impl examples.m5_probe_loss:build_distogram_bin_probe

# 2. Standalone pure-hard evaluation (score)
PYTHONPATH=src:. python -m hallucination_lab score \
  --config examples/m5_case2_vhh_alfa_6i2g.toml \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --var-seq vhh_local_demo=HVLE \
  --loss-impl examples.m5_probe_loss:build_distogram_bin_probe

# 3. Short optimization run + read-only export
PYTHONPATH=src:. python -m hallucination_lab run \
  --config examples/m5_case3_pocket_8uqf_cff.toml \
  --output /path/to/new_run_dir \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --loss-impl examples.m5_probe_loss:build_distogram_bin_probe

PYTHONPATH=src:. python -m hallucination_lab export \
  --run-dir /path/to/new_run_dir \
  --output /path/to/new_export_dir \
  --format json

# 4. Independent custom Optimizer / custom Loss replacement (reusing M4 ClippedRMSPropOptimizer)
# Identity fields (loss.id, optimizer.id, optimizer.restore_compatibility) are immutable under
# --set; declare them in the base TOML (see examples/m4_example_config.toml) or Python Request:
PYTHONPATH=src:. python -m hallucination_lab check \
  --operation run \
  --config examples/m4_example_config.toml \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --loss-impl examples.m4_custom_extensions:build_contact_loss \
  --optimizer-impl examples.m4_custom_extensions:build_clipped_rmsprop
```
