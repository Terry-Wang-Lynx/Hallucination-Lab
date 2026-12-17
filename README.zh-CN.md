<h1 align="center">Hallucination Lab</h1>

<p align="center">基于 AlphaFold 3 Hallucination 的蛋白质设计工具</p>

<p align="center"><a href="#安装">安装</a> · <a href="#使用">使用</a> · <a href="#应用">应用</a> · <a href="#示例">示例</a> · <a href="docs/core-math.md">方法原理</a> · <a href="https://terry-wang-lynx.github.io/Hallucination-Lab/index.zh-CN.html">文档</a> · <a href="README.md">English</a></p>

<p align="center"><img src="docs/assets/overview.svg" width="100%" alt="Hallucination Lab 基于 AlphaFold 3 预测的距离分布优化蛋白质序列。"></p>

<p align="center"><img src="docs/assets/capabilities.png" width="100%" alt="参考结构展示 Binder、抗体、口袋改造、多链和多态设计等功能。灰色虚线框表示规划中的功能。"></p>

## 安装

运行 Hallucination Lab 需要 Linux x86-64、NVIDIA GPU、Python 3.12 和官方 AlphaFold 3。模型权重需另行获取并获准使用。

安装步骤见[安装指南](docs/getting-started.md#install)。使用 CUDA 加速请参阅 [CUDA 配置指南](cuda/README.md)。

## 使用

Hallucination Lab 提供[命令行和 Python 接口](docs/api-and-cli.md)，两者使用相同的配置项。

安装后，运行以下命令查看版本和可用操作。

```bash
hallucination-lab --version
hallucination-lab --help
hallucination-lab-sbp --help
```

完整运行见[快速入门](docs/getting-started.md#run-your-first-job)，无需 AlphaFold 3、GPU 或权重的检查见[极简 CPU 示例](docs/getting-started.md#minimal-cpu-example)。[离线 Python 示例](examples/in_memory_reference.py)的模拟后端无需 GPU 或权重，但仍需安装 AlphaFold 3。

## 应用

- **[SBP Design](docs/sbp-design.zh-CN.md)** 用同一条序列同时考虑无配体（`apo`）和有配体（`holo`）两种状态。默认示例为大肠杆菌 RbsB 与皮质醇。见[使用指南](docs/sbp-guide.zh-CN.md)。

## 示例

| 示例 | 内容 |
|---|---|
| [SBP Design](examples/sbp_rbsb_cortisol.toml) | 小分子引导的双态变构蛋白设计 |
| [Binder](examples/gfp_binder_probe.toml) | 针对给定的蛋白质靶点设计结合蛋白 |
| [抗体](examples/vhh_alfa_probe.toml) | 编辑纳米抗体（VHH）的指定位置 |
| [口袋改造](examples/pocket_redesign_probe.toml) | 给定小分子，改造蛋白质结合口袋 |
| [自定义损失函数和优化器](examples/custom_extensions.py) | Python 实现及对应的[配置文件](examples/custom_extensions.toml) |
| [批量运行](examples/batch_example.toml) | 在单张 GPU 上依次运行独立任务，支持[断点续跑](docs/batch-runtime.md) |

Binder、抗体与口袋改造示例使用简单的测试目标；SBP 示例使用内置的 `SbpDesignLoss`。各文件的用途见[示例指南](examples/README.md)。

## 输出

任务完成后会保存两条序列。`final` 是最后一步得到的序列，`best` 是整个过程中评分最好的序列。

[导出结果](docs/getting-started.md#inspect-results)后，可在 `summary.json` 中查看结果摘要，在 `history.json` 中查看每一步的记录。

## 引用与许可

在研究中使用 Hallucination Lab 时，请引用[所用的软件版本](CITATION.cff)和原始 [AlphaFold 3](https://doi.org/10.1038/s41586-024-07487-w) 论文（Abramson et al., Nature, 2024）。

项目代码采用 [Apache 2.0 许可](LICENSE)，第三方贡献见 [NOTICE](NOTICE)。

---

[参数参考](docs/parameter-reference.md) · [常见问题](docs/known-limitations.md) · [参与开发](docs/contributing.md) · [Agent 指南](AGENTS.md)
