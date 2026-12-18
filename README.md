<h1 align="center">Hallucination Lab</h1>

<p align="center">Hallucination-based protein design with AlphaFold 3</p>

<p align="center"><a href="#installation">Installation</a> · <a href="#usage">Usage</a> · <a href="#examples">Examples</a> · <a href="docs/core-math.md">Method</a> · <a href="https://terry-wang-lynx.github.io/Hallucination-Lab/">Docs</a> · <a href="README.zh-CN.md">简体中文</a></p>

<p align="center"><img src="docs/assets/overview.svg" width="100%" alt="Hallucination Lab optimizes protein sequences using AlphaFold 3 distograms."></p>

<p align="center"><img src="docs/assets/capabilities.png" width="100%" alt="Reference structures illustrate binder design, antibodies, pocket redesign, and multi-chain and multi-state design."><br><sub>Available (solid) · Planned (dashed)</sub></p>

## Installation

Hallucination Lab runs on Linux x86-64 with an NVIDIA GPU, Python 3.12 and an official AlphaFold 3 installation. Model weights require authorized access.

See the [installation guide](docs/getting-started.md#prerequisites) for prerequisites and setup, and the [CUDA guide](cuda/README.md) for the accelerated backend.

## Usage

General tasks use the `hallucination-lab` CLI and the `hallucination_lab` Python API with the same configuration options ([API and CLI guide](docs/api-and-cli.md)). SBP Design uses the `hallucination-lab-sbp` CLI and `hallucination_lab.applications.sbp` Python API ([SBP Design guide](examples/sbp/README.md)).

Check the installed version and list the available commands.

```bash
hallucination-lab --version
hallucination-lab --help
hallucination-lab-sbp --help
```

Follow the [getting started guide](docs/getting-started.md#run-your-first-job) for a full run, or start with either CPU example below. Both run without a GPU or model weights. The [minimal CPU example](docs/getting-started.md#minimal-cpu-example) does not need AlphaFold 3. The [offline Python example](examples/engine/README.md#in-memory-python-api) uses a mock backend and still requires AlphaFold 3.

## Examples

| Design task | Description |
| --- | --- |
| [SBP Design](examples/sbp/README.md) | Design dual-state allosteric proteins that respond to small-molecule binding |
| [Binder](examples/binder/README.md) | Example of editing a binder chain with the target held fixed |
| [Antibody](examples/antibody/README.md) | Example of editing selected residues in a nanobody (VHH) |
| [Pocket redesign](examples/pocket_redesign/README.md) | Example of editing pocket residues with the ligand held fixed |

## Outputs

A completed run saves two sequences. `final` is the sequence from the last step. `best` is the best-scoring sequence across the run.

The [exported results](docs/getting-started.md#export-results) include `summary.json` for the run summary and `history.json` for the step-by-step history.

## Citation and license

If you use Hallucination Lab in your research, please cite the [software version you used](CITATION.cff) and the original [AlphaFold 3](https://doi.org/10.1038/s41586-024-07487-w) paper (Abramson et al., Nature, 2024).

Hallucination Lab is distributed under the [Apache 2.0 license](LICENSE). See [NOTICE](NOTICE) for third-party credits.

---

[Parameters](docs/parameter-reference.md) · [Troubleshooting](docs/known-limitations.md) · [Contributing](docs/contributing.md) · [Agent guide](AGENTS.md)
