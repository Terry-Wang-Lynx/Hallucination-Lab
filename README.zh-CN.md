<h1 align="center">Hallucination Lab</h1>

<p align="center">基于 AlphaFold 3 Hallucination 的蛋白质设计工具</p>

<p align="center"><a href="#安装">安装</a> · <a href="#使用">使用</a> · <a href="examples/sbp/README.zh-CN.md">SBP Design</a> · <a href="#示例">示例</a> · <a href="docs/core-math.md">方法原理</a> · <a href="https://terry-wang-lynx.github.io/Hallucination-Lab/index.zh-CN.html">文档</a> · <a href="README.md">English</a></p>

<p align="center"><img src="docs/assets/overview.svg" width="100%" alt="Hallucination Lab 基于 AlphaFold 3 预测的距离分布优化蛋白质序列。"></p>

<p align="center"><img src="docs/assets/capabilities.png" width="100%" alt="参考结构展示 Binder、抗体、口袋改造、多链和多态设计等功能。灰色虚线框表示规划中的功能。"></p>

## 安装

运行 Hallucination Lab 需要 Linux x86-64、NVIDIA GPU、Python 3.12 和官方 AlphaFold 3。模型权重需另行获取并获准使用。

环境要求与安装步骤见[英文安装指南](docs/getting-started.md#prerequisites)。使用 CUDA 加速请参阅 [CUDA 配置指南](cuda/README.md)。

## 使用

通用任务使用 `hallucination-lab` 命令行和 `hallucination_lab` Python 接口，两者共用相同的配置项，详见 [API 与命令行文档](docs/api-and-cli.md)。SBP Design 提供专用的 `hallucination-lab-sbp` 命令行和 `hallucination_lab.applications.sbp` Python 接口，用法见 [SBP Design 指南](examples/sbp/README.zh-CN.md)。

安装后，运行以下命令查看版本和可用操作。

```bash
hallucination-lab --version
hallucination-lab --help
hallucination-lab-sbp --help
```

完整运行见[快速入门](docs/getting-started.md#run-your-first-job)，无需 AlphaFold 3、GPU 或权重的检查见[极简 CPU 示例](docs/getting-started.md#minimal-cpu-example)。[Python 内存示例](examples/README.zh-CN.md#python-内存示例)的模拟后端无需 GPU 或权重，但仍需安装 AlphaFold 3。

## 示例

**[SBP Design](examples/sbp/README.zh-CN.md)** 以大肠杆菌 RbsB 和皮质醇为例，介绍如何设计响应小分子结合的双态蛋白。

下方的 Binder、抗体与口袋改造示例使用简单的测试目标。各示例文件与参考结构见[示例指南](examples/README.zh-CN.md)。

| 示例 | 内容 |
|---|---|
| [Binder](examples/README.zh-CN.md#binder) | 针对给定的蛋白质靶点设计结合蛋白 |
| [抗体](examples/README.zh-CN.md#抗体) | 编辑纳米抗体（VHH）的指定位置 |
| [口袋改造](examples/README.zh-CN.md#口袋改造) | 给定小分子，改造蛋白质结合口袋 |
| [自定义损失函数和优化器](examples/README.zh-CN.md#自定义扩展) | Python 扩展实现及对应配置 |
| [批量运行](examples/README.zh-CN.md#批量运行) | 在单张 GPU 上依次运行独立任务，支持[断点续跑](docs/batch-runtime.md) |

## 输出

任务完成后会保存两条序列。`final` 是最后一步得到的序列，`best` 是整个过程中评分最好的序列。

[导出结果](docs/getting-started.md#inspect-results)后，可在 `summary.json` 中查看结果摘要，在 `history.json` 中查看每一步的记录。

## 引用与许可

在研究中使用 Hallucination Lab 时，请引用[所用的软件版本](CITATION.cff)和原始 [AlphaFold 3](https://doi.org/10.1038/s41586-024-07487-w) 论文（Abramson et al., Nature, 2024）。

项目代码采用 [Apache 2.0 许可](LICENSE)，第三方贡献见 [NOTICE](NOTICE)。

---

[参数参考](docs/parameter-reference.md) · [常见问题](docs/known-limitations.md) · [参与开发](docs/contributing.md) · [Agent 指南](AGENTS.md)
