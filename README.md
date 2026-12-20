<h1 align="center">Hallucination Lab</h1>

<p align="center">Hallucination-based protein design with AlphaFold 3</p>

<p align="center"><a href="#installation">Installation</a> · <a href="#usage">Usage</a> · <a href="#examples">Examples</a> · <a href="docs/core-math.md">Method</a> · <a href="https://terry-wang-lynx.github.io/Hallucination-Lab/">Docs</a> · <a href="README.zh-CN.md">简体中文</a></p>

<p align="center"><img src="docs/assets/overview.svg" width="100%" alt="Hallucination Lab optimizes protein sequences using AlphaFold 3 distograms."></p>

<p align="center"><img src="docs/assets/capabilities.png" width="100%" alt="PyMOL renders of PDB reference structures and project-designed AlphaFold 3 predicted models (Ligand binders, Multi-chain, De novo design) illustrating Binder, VHH Design, Pocket design, Ligand binders, Multi-chain, Multi-state, De novo design, and planned Small molecules."><br><sub>Available (solid) · Planned (dashed)</sub></p>

## Installation

Hallucination Lab runs on Linux x86-64 with an NVIDIA GPU, Python 3.12 and an official AlphaFold 3 installation. Model weights require authorized access.

See the [installation guide](docs/getting-started.md#prerequisites) for prerequisites and setup, and the [CUDA guide](cuda/README.md) for the accelerated backend.

## Usage

General tasks use the `hallucination-lab` CLI and the `hallucination_lab` Python API with the same configuration options ([API and CLI guide](docs/api-and-cli.md)). Each built-in design task in [Examples](#examples) also provides its own `hallucination-lab-<task>` CLI and matching module under `hallucination_lab.applications` (see [Examples index](examples/README.md)).

Check the installed version and available commands:

```bash
hallucination-lab --version
hallucination-lab --help
```

Follow the [getting started guide](docs/getting-started.md#run-your-first-job) for a full run, or start with either CPU example below. Both run without a GPU or model weights. The [minimal CPU example](docs/getting-started.md#minimal-cpu-example) does not need AlphaFold 3. The [Python API example](examples/engine/README.md#in-memory-python-api) uses a mock backend and still requires AlphaFold 3.

## Examples

| Design task | Description |
| --- | --- |
| [SBP Design](examples/sbp/README.md) | Design dual-state allosteric proteins that respond to small-molecule binding |
| [VHH Design](examples/vhh/README.md) | Redesign selected CDRs on a nanobody (VHH) while keeping the framework fixed |
| [Protein Binder Design](examples/binder/README.md) | Design de novo binders or redesign existing binders against single- or multi-chain targets |
| [Pocket Design](examples/pocket/README.md) | Redesign an existing pocket or design a new small-molecule pocket on an existing scaffold |
| [Multi-chain Design](examples/multichain/README.md) | Jointly design multiple protein chains by specifying which chains interact; identical subunits can share one sequence |
| [De novo Design](examples/denovo/README.md) | Design a single-chain protein from scratch by length, or redesign an existing chain in full or in part |
| [Ligand Binder Design](examples/ligand_binder/README.md) | Design single- or multi-chain proteins from scratch (or redesign them) to bind one or more ligands without a pre-specified pocket |

For custom extensions, batch runs, and the in-memory Python API, see [Engine examples](examples/engine/README.md).

## Outputs

A completed run saves two results: `final` from the last step and `best` with the best score across the run, each containing all designed sequences for that step.

The [exported results](docs/getting-started.md#export-results) include `summary.json` for the run summary and `history.json` for the step-by-step history.

## Citation and license

If you use Hallucination Lab in your research, please cite the [software version you used](CITATION.cff) and the original [AlphaFold 3](https://doi.org/10.1038/s41586-024-07487-w) paper (Abramson et al., Nature, 2024).

Hallucination Lab is distributed under the [Apache 2.0 license](LICENSE). See [NOTICE](NOTICE) for third-party credits.

---

[Parameters](docs/parameter-reference.md) · [Troubleshooting](docs/known-limitations.md) · [Contributing](docs/contributing.md) · [Agent guide](AGENTS.md)
