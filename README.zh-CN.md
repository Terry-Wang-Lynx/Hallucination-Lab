<h1 align="center">Hallucination Lab</h1>

<p align="center">基于 AlphaFold 3 Hallucination 的蛋白质设计工具</p>

<p align="center"><a href="#安装">安装</a> · <a href="#使用">使用</a> · <a href="#示例">示例</a> · <a href="docs/core-math.md">方法原理</a> · <a href="https://terry-wang-lynx.github.io/Hallucination-Lab/index.zh-CN.html">文档</a> · <a href="README.md">English</a></p>

<p align="center"><img src="docs/assets/overview.svg" width="100%" alt="Hallucination Lab 基于 AlphaFold 3 预测的距离分布优化蛋白质序列。"></p>

<p align="center"><img src="docs/assets/capabilities.png" width="100%" alt="参考结构展示 Binder、抗体、口袋改造、多链和多态设计等功能。"><br><sub>已提供（实线框） · 规划中（虚线框）</sub></p>

## 安装

运行 Hallucination Lab 需要 Linux x86-64、NVIDIA GPU、Python 3.12 和官方 AlphaFold 3。模型权重需另行获取，并经授权使用。

环境要求与安装步骤见[安装指南](docs/getting-started.md#prerequisites)。CUDA 加速后端见 [CUDA 配置指南](cuda/README.md)。

## 使用

通用任务使用 `hallucination-lab` 命令行和 `hallucination_lab` Python 接口，两者共用相同的配置项，详见 [API 与命令行文档](docs/api-and-cli.md)。SBP Design 使用 `hallucination-lab-sbp` 命令行和 `hallucination_lab.applications.sbp` Python 接口，用法见 [SBP Design 指南](examples/sbp/README.zh-CN.md)。

查看版本和可用命令。

```bash
hallucination-lab --version
hallucination-lab --help
hallucination-lab-sbp --help
```

完整流程见[快速入门](docs/getting-started.md#run-your-first-job)，也可以从下面两个 CPU 示例入手。两者都能在无 GPU 和模型权重的条件下运行。[极简 CPU 示例](docs/getting-started.md#minimal-cpu-example)不需要 AlphaFold 3。[Python 内存示例](examples/engine/README.zh-CN.md#python-内存示例)使用模拟后端，需安装 AlphaFold 3。

## 示例

| 设计任务 | 说明 |
| --- | --- |
| [SBP Design](examples/sbp/README.zh-CN.md) | 设计响应小分子结合的双态变构蛋白 |
| [Binder](examples/binder/README.zh-CN.md) | 演示如何在靶蛋白固定时编辑结合链 |
| [抗体](examples/antibody/README.zh-CN.md) | 演示如何编辑纳米抗体（VHH）的指定位点 |
| [口袋改造](examples/pocket_redesign/README.zh-CN.md) | 演示如何在配体固定时编辑口袋残基 |

## 输出

任务完成后会保存两条序列。`final` 是最后一步得到的序列，`best` 是整个过程中评分最好的序列。

[导出结果](docs/getting-started.md#export-results)后，可在 `summary.json` 中查看结果摘要，在 `history.json` 中查看每一步的记录。

## 引用与许可

在研究中使用 Hallucination Lab 时，请引用[所用的软件版本](CITATION.cff)和原始 [AlphaFold 3](https://doi.org/10.1038/s41586-024-07487-w) 论文（Abramson et al., Nature, 2024）。

项目代码采用 [Apache 2.0 许可](LICENSE)，第三方贡献见 [NOTICE](NOTICE)。

---

[参数参考](docs/parameter-reference.md) · [常见问题](docs/known-limitations.md) · [参与开发](docs/contributing.md) · [Agent 指南](AGENTS.md)
