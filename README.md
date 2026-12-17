<h1 align="center">Hallucination Lab</h1>

<p align="center">Hallucination-based protein design with AlphaFold 3</p>

<p align="center"><a href="#installation">Installation</a> · <a href="#usage">Usage</a> · <a href="#applications">Applications</a> · <a href="#examples">Examples</a> · <a href="docs/core-math.md">Method</a> · <a href="https://terry-wang-lynx.github.io/Hallucination-Lab/">Docs</a> · <a href="README.zh-CN.md">简体中文</a></p>

<p align="center"><img src="docs/assets/overview.svg" width="100%" alt="Hallucination Lab optimizes protein sequences using AlphaFold 3 distograms."></p>

<p align="center"><img src="docs/assets/capabilities.png" width="100%" alt="Reference structures illustrate binder design, antibodies, pocket redesign, and multi-chain and multi-state design. Dashed frames indicate planned features."></p>

## Installation

Hallucination Lab runs on Linux x86-64 with an NVIDIA GPU, Python 3.12 and an official AlphaFold 3 installation. You will also need authorized access to the AlphaFold 3 model weights.

See the [installation guide](docs/getting-started.md#install) for setup instructions and the [CUDA guide](cuda/README.md) for the accelerated backend.

## Usage

Hallucination Lab provides a [command-line interface and a Python API](docs/api-and-cli.md). Both use the same configuration options.

Check the installed version and list the available commands.

```bash
hallucination-lab --version
hallucination-lab --help
hallucination-lab-sbp --help
```

Follow the [getting started guide](docs/getting-started.md#run-your-first-job) for a full run, or the [minimal CPU example](docs/getting-started.md#minimal-cpu-example) without AlphaFold 3, a GPU, or weights. The [offline Python example](examples/in_memory_reference.py) uses a mock backend without a GPU or weights, but still requires AlphaFold 3.

## Applications

- **[SBP Design](docs/sbp-design.md)** models the same sequence with and without a ligand. The default example uses *E. coli* RbsB and cortisol. See the [user guide](docs/sbp-guide.md).

## Examples

| Example | What it covers |
|---|---|
| [SBP Design](examples/sbp_rbsb_cortisol.toml) | Small-molecule-guided dual-state design of allosteric proteins |
| [Binder](examples/gfp_binder_probe.toml) | A binder and a fixed protein target |
| [Antibody](examples/vhh_alfa_probe.toml) | Selected positions in a single-domain antibody (VHH) |
| [Pocket redesign](examples/pocket_redesign_probe.toml) | A protein pocket with a fixed ligand |
| [Custom loss and optimizer](examples/custom_extensions.py) | Python extensions and their [configuration](examples/custom_extensions.toml) |
| [Batch runs](examples/batch_example.toml) | Independent tasks on one GPU with [checkpoint and resume support](docs/batch-runtime.md) |

The [examples guide](examples/README.md) describes each file. The binder, antibody, and pocket-redesign examples use simple test objectives; the SBP example uses the packaged `SbpDesignLoss`.

## Outputs

A completed run saves two sequences. `final` is the sequence from the last step. `best` is the best-scoring sequence across the run.

The [exported results](docs/getting-started.md#inspect-results) include `summary.json` for the run summary and `history.json` for the step-by-step history.

## Citation and license

If you use Hallucination Lab in your research, please cite the [software version you used](CITATION.cff) and the original [AlphaFold 3](https://doi.org/10.1038/s41586-024-07487-w) paper (Abramson et al., Nature, 2024).

Hallucination Lab is distributed under the [Apache 2.0 license](LICENSE). See [NOTICE](NOTICE) for third-party credits.

---

[Parameters](docs/parameter-reference.md) · [Troubleshooting](docs/known-limitations.md) · [Contributing](docs/contributing.md) · [Agent guide](AGENTS.md)
