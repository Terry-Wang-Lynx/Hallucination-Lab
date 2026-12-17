# Examples

[README](../README.md) · [Getting Started](../docs/getting-started.md) · [API & CLI](../docs/api-and-cli.md) · [Batch Runtime](../docs/batch-runtime.md) · [Troubleshooting](../docs/known-limitations.md)

New here? Follow the [minimal CPU example](../docs/getting-started.md#minimal-cpu-example) in Getting Started to verify a clean install without AlphaFold 3, a GPU, or model weights. If you already have the AlphaFold 3 Python package installed, [`in_memory_reference.py`](in_memory_reference.py) also provides a `--cpu-contract-demo` mode that exercises the in-memory Python API with a toy mock adapter on CPU without a GPU or model weights (AlphaFold 3 software is still required for input preparation).

When reading a configuration, use the [Parameter Reference](../docs/parameter-reference.md) to look up a field and [API & CLI](../docs/api-and-cli.md) to find its Python or command-line equivalent.

## Workflow examples

These four configurations demonstrate the software workflow. The first three use simple test objectives from [`probe_loss.py`](probe_loss.py); the SBP example uses the packaged `SbpDesignLoss`.

| Topic | Config |
|---|---|
| Local editing on a protein complex (NbALFA VHH + ALFA-tag) | [`vhh_alfa_probe.toml`](vhh_alfa_probe.toml) |
| Editable binder against a fixed target (eGFP) | [`gfp_binder_probe.toml`](gfp_binder_probe.toml) |
| Pocket redesign around a fixed ligand (NTF2 + caffeine) | [`pocket_redesign_probe.toml`](pocket_redesign_probe.toml) |
| SBP Design ([Method](../docs/sbp-design.md) · [Guide](../docs/sbp-guide.md)) | [`sbp_rbsb_cortisol.toml`](sbp_rbsb_cortisol.toml) |

## Custom extensions

The [extension guide](../docs/api-and-cli.md#custom-losses-and-optimizers) explains how to supply a loss or optimizer while keeping the engine unchanged.

- [`custom_extensions.py`](custom_extensions.py) implements a custom loss (`ContactEntropyLoss`) and a custom optimizer (`ClippedRMSPropOptimizer`) with checkpoint state serialization for resume.
- [`custom_extensions.toml`](custom_extensions.toml) pairs `ContactEntropyLoss` and `ClippedRMSPropOptimizer` in a single-task config.

## Batch execution

[`batch_example.toml`](batch_example.toml) groups independent tasks and illustrates per-task overrides. See [Batch Runtime](../docs/batch-runtime.md) for how to resume an interrupted queue.

## Python API

- [`in_memory_reference.py`](in_memory_reference.py) shows how Python returns results directly without creating a run directory. Its `--cpu-contract-demo` mode skips the GPU and `af3.bin` weights using a toy adapter, but still requires the AlphaFold 3 Python package to be installed.

## Quick check

Run the check from the repository root so Python can find the example modules.

```bash
PYTHONPATH="$PWD" hallucination-lab check --operation run \
  --config examples/custom_extensions.toml \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --loss-impl examples.custom_extensions:build_contact_loss \
  --optimizer-impl examples.custom_extensions:build_clipped_rmsprop
```

## Source structures

- [`vhh_alfa_probe.toml`](vhh_alfa_probe.toml) uses RCSB PDB [6I2G](https://www.rcsb.org/structure/6I2G) from [Götzke et al., Nature Communications (2019)](https://doi.org/10.1038/s41467-019-12301-7).
- [`gfp_binder_probe.toml`](gfp_binder_probe.toml) uses RCSB PDB [9F22](https://www.rcsb.org/structure/9F22) from [Winkelvoss et al., Communications Biology (2025)](https://doi.org/10.1038/s42003-025-08352-w).
- [`pocket_redesign_probe.toml`](pocket_redesign_probe.toml) uses the protein scaffold from RCSB PDB [8UQF](https://www.rcsb.org/structure/8UQF), originally a cortisol complex in [Lee et al., Nature Communications (2026)](https://doi.org/10.1038/s41467-026-70953-8).

In [`pocket_redesign_probe.toml`](pocket_redesign_probe.toml), caffeine (CCD [CFF](https://www.rcsb.org/ligand/CFF)) is supplied separately as the example ligand and is not part of 8UQF.

- [`sbp_rbsb_cortisol.toml`](sbp_rbsb_cortisol.toml) uses RbsB open/closed reference structures (RCSB PDB [1URP](https://www.rcsb.org/structure/1URP) and [2DRI](https://www.rcsb.org/structure/2DRI)) with cortisol (CCD [HCY](https://www.rcsb.org/ligand/HCY)).
