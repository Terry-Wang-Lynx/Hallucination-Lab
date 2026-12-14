<h1 align="center">Hallucination Lab</h1>

<p align="center">基于 AlphaFold 3 距离分布的蛋白质序列设计</p>

<p align="center">
  <a href="docs/getting-started.md">快速开始</a> ·
  <a href="examples/README.md">示例</a> ·
  <a href="docs/M4-config-and-cli.md">API 参考</a> ·
  <a href="README.md">English</a>
</p>

<p align="center"><img src="docs/assets/overview.svg" width="100%" alt="参考 AlphaFold 3 架构重绘的 Hallucination Lab 流程图。主干网络预测距离分布图，经反向传播更新序列，扩散与置信度模块不运行。"></p>
<p align="center"><img src="docs/assets/capabilities.png" width="100%" alt="两行四列公开参考结构图。实线框展示已有示例或引擎支持的 Binder、抗体、口袋改造、多链和多态，灰色虚线框展示规划中的小分子结合蛋白、小分子生成和从头设计。"></p>

Hallucination Lab 根据 AlphaFold 3 预测的距离分布优化蛋白质序列。你可以自定义[损失函数和优化器](docs/M4-config-and-cli.md)。每次运行都会保留最终序列 `final` 和[全程最优序列](docs/core-math.md) `best`。

<details>
<summary>图示来源</summary>

- 架构图参考 [Abramson et al., Nature (2024), Fig. 1d](https://www.nature.com/articles/s41586-024-07487-w) 重绘，并加入序列反向传播回路。
- 分子图示采用 PyMOL 绘制的公开 PDB 参考结构，与运行示例相互独立。Small molecules 格使用 RDKit 绘制的咖啡因二维键线式。
- 第 1 行依次为 Binder [9O8L](https://www.rcsb.org/structure/9O8L)（GPCR 靶点 MRGPRX1 与三螺旋结合蛋白 mM1_060）、Antibodies [3OGO](https://www.rcsb.org/structure/3OGO)（仅单个纳米抗体 VHH）、Pocket redesign [8UQF](https://www.rcsb.org/structure/8UQF)（原始 NTF2 骨架与皮质醇）和 Ligand binders [1STP](https://www.rcsb.org/structure/1STP)（链霉亲和素与生物素）。
- 第 2 行依次为 Multi-chain [4HHB](https://www.rcsb.org/structure/4HHB)（仅蛋白）、Multi-state [1URP](https://www.rcsb.org/structure/1URP) 与 [2DRI](https://www.rcsb.org/structure/2DRI)（RbsB 开放态与闭合态）、Small molecules 咖啡因 [CFF](https://www.rcsb.org/ligand/CFF) 和 De novo design [1QYS](https://www.rcsb.org/structure/1QYS)（Top7）。

</details>

## 快速开始

运行模型需要 Linux、Python 3.12、NVIDIA GPU，以及单独安装的 AlphaFold 3 和获准使用的权重。详见[安装与入门](docs/getting-started.md)、[测试](docs/getting-started.md#testing-source-checkout)和[性能基准](docs/performance-baseline.md)。

## 可复现性

重新编译可能改变设计结果，详见[已知限制](docs/known-limitations.md)。

---

[参数配置](docs/parameter-reference.md) · [数学原理](docs/core-math.md) · [引用](CITATION.cff) · [Apache 2.0](LICENSE) · [署名](NOTICE)
