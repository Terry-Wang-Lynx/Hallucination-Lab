<h1 align="center">Hallucination Lab</h1>

<p align="center">Hallucination-based protein design with AlphaFold 3</p>

<p align="center"><a href="#installation">Installation</a> · <a href="#usage">Usage</a> · <a href="examples/sbp/README.md">SBP Design</a> · <a href="#examples">Examples</a> · <a href="docs/core-math.md">Method</a> · <a href="https://terry-wang-lynx.github.io/Hallucination-Lab/">Docs</a> · <a href="README.zh-CN.md">简体中文</a></p>

<p align="center"><img src="docs/assets/overview.svg" width="100%" alt="Hallucination Lab optimizes protein sequences using AlphaFold 3 distograms."></p>

<p align="center"><img src="docs/assets/capabilities.png" width="100%" alt="Reference structures illustrate binder design, antibodies, pocket redesign, and multi-chain and multi-state design. Dashed frames indicate planned features."></p>

## Installation

Hallucination Lab runs on Linux x86-64 with an NVIDIA GPU, Python 3.12 and an official AlphaFold 3 installation. You will also need authorized access to the AlphaFold 3 model weights.

See the [installation guide](docs/getting-started.md#prerequisites) for prerequisites and setup instructions, and the [CUDA guide](cuda/README.md) for the accelerated backend.

## Usage

General tasks use the `hallucination-lab` CLI and the `hallucination_lab` Python API with the same configuration options ([API and CLI guide](docs/api-and-cli.md)). SBP Design uses its own `hallucination-lab-sbp` CLI and `hallucination_lab.applications.sbp` Python API ([SBP Design guide](examples/sbp/README.md)).

Check the installed version and list the available commands.

```bash
hallucination-lab --version
hallucination-lab --help
hallucination-lab-sbp --help
```

Follow the [getting started guide](docs/getting-started.md#run-your-first-job) for a full run, or the [minimal CPU example](docs/getting-started.md#minimal-cpu-example) without AlphaFold 3, a GPU, or weights. The [offline Python example](examples/README.md#in-memory-python-api) uses a mock backend without a GPU or weights, but still requires AlphaFold 3.

## Examples

**[SBP Design](examples/sbp/README.md)** uses *E. coli* RbsB and cortisol as an example of dual-state protein design with a small-molecule ligand.

The binder, antibody, and pocket-redesign examples below use simple test objectives. See the [examples guide](examples/README.md) for files and source structures.

| Example | What it covers |
|---|---|
| [Binder](examples/README.md#binder) | A binder and a fixed protein target |
| [Antibody](examples/README.md#antibody) | Selected positions in a single-domain antibody (VHH) |
| [Pocket redesign](examples/README.md#pocket-redesign) | A protein pocket with a fixed ligand |
| [Custom loss and optimizer](examples/README.md#custom-extensions) | Python extensions and configuration |
| [Batch runs](examples/README.md#batch-runs) | Independent tasks on one GPU with [checkpoint and resume support](docs/batch-runtime.md) |

## Outputs

A completed run saves two sequences. `final` is the sequence from the last step. `best` is the best-scoring sequence across the run.

The [exported results](docs/getting-started.md#inspect-results) include `summary.json` for the run summary and `history.json` for the step-by-step history.

## Citation and license

If you use Hallucination Lab in your research, please cite the [software version you used](CITATION.cff) and the original [AlphaFold 3](https://doi.org/10.1038/s41586-024-07487-w) paper (Abramson et al., Nature, 2024).

Hallucination Lab is distributed under the [Apache 2.0 license](LICENSE). See [NOTICE](NOTICE) for third-party credits.

---

[Parameters](docs/parameter-reference.md) · [Troubleshooting](docs/known-limitations.md) · [Contributing](docs/contributing.md) · [Agent guide](AGENTS.md)
