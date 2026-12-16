# Examples

[README](../README.md) · [Getting Started](../docs/getting-started.md) · [API & CLI](../docs/api-and-cli.md) · [Batch Runtime](../docs/batch-runtime.md) · [Troubleshooting](../docs/known-limitations.md)

New here? Follow [Getting Started](../docs/getting-started.md) for installation and a first run. You can also explore the Python API on a CPU with the mock backend in [`in_memory_reference.py`](in_memory_reference.py). Its `--cpu-contract-demo` mode needs no AlphaFold 3 weights.

When reading a configuration, use the [Parameter Reference](../docs/parameter-reference.md) to look up a field and [API & CLI](../docs/api-and-cli.md) to find its Python or command-line equivalent.

<a id="files"></a>

## Workflow examples

These three configurations demonstrate the software workflow. They use simple test objectives from [`probe_loss.py`](probe_loss.py).

| Topic | Config |
|---|---|
| Local editing on a protein complex (NbALFA VHH + ALFA-tag) | [`vhh_alfa_probe.toml`](vhh_alfa_probe.toml) |
| Editable binder against a fixed target (eGFP) | [`gfp_binder_probe.toml`](gfp_binder_probe.toml) |
| Pocket redesign around a fixed ligand (NTF2 + caffeine) | [`pocket_redesign_probe.toml`](pocket_redesign_probe.toml) |

## Custom extensions

The [extension guide](../docs/api-and-cli.md#custom-losses-and-optimizers) explains how to supply a loss or optimizer while keeping the engine unchanged.

- [`custom_extensions.py`](custom_extensions.py) implements a custom loss (`ContactEntropyLoss`) and a custom optimizer (`ClippedRMSPropOptimizer`) with checkpoint state serialization for resume.
- [`custom_extensions.toml`](custom_extensions.toml) pairs `ContactEntropyLoss` and `ClippedRMSPropOptimizer` in a single-task config.

## Batch execution

[`batch_example.toml`](batch_example.toml) groups independent tasks and illustrates per-task overrides. See [Batch Runtime](../docs/batch-runtime.md) for how to resume an interrupted queue.

## Python API and utilities

- [`in_memory_reference.py`](in_memory_reference.py) shows how Python returns results directly, without creating a run directory.
- [`benchmark_summary.py`](benchmark_summary.py) summarizes your own metrics files, compares two runs or times a command. It uses only the Python standard library.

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

- [`vhh_alfa_probe.toml`](vhh_alfa_probe.toml) — RCSB PDB `6I2G` (*Nat Commun* 2019, DOI `10.1038/s41467-019-12301-7`)
- [`gfp_binder_probe.toml`](gfp_binder_probe.toml) — RCSB PDB `9F22` (*Commun Biol* 2025, DOI `10.1038/s42003-025-08352-w`)
- [`pocket_redesign_probe.toml`](pocket_redesign_probe.toml) — RCSB PDB `8UQF` (*Nat Commun* 2026, DOI `10.1038/s41467-026-70953-8`) and CCD `CFF`

<details>
<summary>Renamed example files</summary>

| Previous path | Current path | Compatibility |
|---|---|---|
| `examples/m5_probe_loss.py` | `examples/probe_loss.py` | Compatibility shim retained |
| `examples/m4_custom_extensions.py` | `examples/custom_extensions.py` | Compatibility shim retained |
| `examples/m4_example_config.toml` | `examples/custom_extensions.toml` | Renamed |
| `examples/m5_case1_gfp_binder_9f22.toml` | `examples/gfp_binder_probe.toml` | Renamed |
| `examples/m5_case2_vhh_alfa_6i2g.toml` | `examples/vhh_alfa_probe.toml` | Renamed |
| `examples/m5_case3_pocket_8uqf_cff.toml` | `examples/pocket_redesign_probe.toml` | Renamed |
| `examples/m3_reference_run.py` | `examples/in_memory_reference.py` | Renamed |

</details>
