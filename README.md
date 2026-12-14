<h1 align="center">Hallucination Lab</h1>

<p align="center">Protein sequence design with AlphaFold 3 distograms</p>

<p align="center">
  <a href="docs/getting-started.md">Get started</a> ·
  <a href="examples/README.md">Examples</a> ·
  <a href="docs/M4-config-and-cli.md">API reference</a> ·
  <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center"><img src="docs/assets/overview.svg" width="100%" alt="Hallucination Lab architecture based on AlphaFold 3. The trunk predicts a distogram, backpropagation updates the sequence, and Diffusion and Confidence modules stay off."></p>
<p align="center"><img src="docs/assets/capabilities.png" width="100%" alt="Two-row, four-column grid of public reference structures. Solid frames show Binder, Antibodies, Pocket redesign, Multi-chain, and Multi-state with working examples or engine support. Dashed gray frames show planned Ligand binders, Small molecules, and De novo design."></p>

Hallucination Lab uses AlphaFold 3 distograms to refine protein sequences. You
can define your own [loss function and optimizer](docs/M4-config-and-cli.md).
Each run returns the final sequence (`final`) and the
[best-scoring sequence](docs/core-math.md) (`best`).

<details>
<summary>Figure credits</summary>

- Architecture redrawn from [Abramson et al., Nature (2024), Fig. 1d](https://www.nature.com/articles/s41586-024-07487-w) with the sequence backpropagation loop.
- Structure panels use public PDB references rendered in PyMOL and stand independent of the runnable examples. The Small molecules panel shows a 2D caffeine skeletal formula drawn with RDKit.
- First row shows Binder [9O8L](https://www.rcsb.org/structure/9O8L) (MRGPRX1 with the three-helix binder mM1_060), Antibodies [3OGO](https://www.rcsb.org/structure/3OGO) (single VHH nanobody only), Pocket redesign [8UQF](https://www.rcsb.org/structure/8UQF) (NTF2 scaffold with cortisol), and Ligand binders [1STP](https://www.rcsb.org/structure/1STP) (streptavidin with biotin).
- Second row shows Multi-chain [4HHB](https://www.rcsb.org/structure/4HHB) (protein only), Multi-state [1URP](https://www.rcsb.org/structure/1URP) and [2DRI](https://www.rcsb.org/structure/2DRI) (open and closed states of RbsB), Small molecules caffeine [CFF](https://www.rcsb.org/ligand/CFF), and De novo design [1QYS](https://www.rcsb.org/structure/1QYS) (Top7).

</details>

## Getting started

Model runs require Linux, Python 3.12, an NVIDIA GPU, and a separate AlphaFold 3
installation with authorized weights. See
[installation and quick start](docs/getting-started.md),
[testing](docs/getting-started.md#testing-source-checkout), and the
[performance baseline](docs/performance-baseline.md).

## Reproducibility

Recompiling can change the resulting sequences, as documented in
[known limitations](docs/known-limitations.md).

---

[Configuration](docs/parameter-reference.md) · [Mathematics](docs/core-math.md) · [Citation](CITATION.cff) · [Apache 2.0](LICENSE) · [Notices](NOTICE)
