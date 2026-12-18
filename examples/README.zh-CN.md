# 示例

[项目主页](../README.zh-CN.md) · [安装与快速开始（英文）](../docs/getting-started.md) · [English](README.md)

本页中带 `examples/` 路径的命令都需从仓库根目录运行，导入 `examples.*` 模块时传入 `PYTHONPATH="$PWD"`。仅安装 wheel 不会附带 `examples/` 目录，如不在源码目录中，先按[运行首个任务（英文）](../docs/getting-started.md#run-your-first-job)从源码包提取示例文件。

如需在不安装 AlphaFold 3、不使用 GPU 和权重的情况下验证环境，请运行[极简 CPU 示例（英文）](../docs/getting-started.md#minimal-cpu-example)。若已安装 AlphaFold 3 且想在无 GPU、无权重时离线体验内存接口，请看[Python 内存示例](#python-内存示例)。

## 应用

### SBP Design

[SBP Design](sbp/README.zh-CN.md) 用同一条溶质结合蛋白序列兼顾无配体（`apo`）与结合小分子（`holo`）两种状态，使用内置 `SbpDesignLoss`，默认示例为大肠杆菌 RbsB 和皮质醇。

大肠杆菌 RbsB 开放态与闭合态参考结构来自 RCSB PDB [1URP](https://www.rcsb.org/structure/1URP) 和 [2DRI](https://www.rcsb.org/structure/2DRI)。皮质醇（CCD [HCY](https://www.rcsb.org/ligand/HCY)）为单独指定的示例配体，不包含在这两个结构中。

## 引擎示例

下面是一组最小配置和 Python 脚本，用于演示核心引擎能力。Binder、抗体和口袋改造示例使用 [`probe_loss.py`](probe_loss.py) 中的简单测试目标验证流程，并非成熟的设计目标。

### 如何阅读和运行测试示例

Binder、抗体和口袋改造共用同一套阅读与运行方式。

- 配置字段见[配置参数参考（英文）](../docs/parameter-reference.md)，`--loss-impl` 与 `--optimizer-impl` 等扩展绑定说明见[自定义损失函数和优化器（英文）](../docs/api-and-cli.md#custom-losses-and-optimizers)。
- 预检与 GPU 运行步骤见[预检（英文）](../docs/getting-started.md#preflight-check)和[在 GPU 上运行（英文）](../docs/getting-started.md#run-on-a-gpu)，其中默认使用 `examples/vhh_alfa_probe.toml`（抗体）与 `--loss-impl examples.probe_loss:build_distogram_bin_probe`。
- 运行 Binder 或口袋改造时，把命令里的 `examples/vhh_alfa_probe.toml` 分别换成 `examples/gfp_binder_probe.toml` 或 `examples/pocket_redesign_probe.toml`。
- 每次新建任务时，用 `--output` 指定一个尚不存在的目录。查看或导出结果时，把同一路径传给 `--run-dir`。
- 排查问题见[常见问题（英文）](../docs/known-limitations.md)。

### Binder

针对固定靶点 eGFP 编辑短结合链，使用 [`gfp_binder_probe.toml`](gfp_binder_probe.toml) 和 [`probe_loss.py`](probe_loss.py)（[运行这个示例](#如何阅读和运行测试示例)）。

参考结构来自 RCSB PDB [9F22](https://www.rcsb.org/structure/9F22)（[Winkelvoss et al., Communications Biology, 2025](https://doi.org/10.1038/s42003-025-08352-w)）。

### 抗体

局部编辑纳米抗体（NbALFA VHH + ALFA-tag）的指定位点，使用 [`vhh_alfa_probe.toml`](vhh_alfa_probe.toml) 和 [`probe_loss.py`](probe_loss.py)（[运行这个示例](#如何阅读和运行测试示例)）。

参考结构来自 RCSB PDB [6I2G](https://www.rcsb.org/structure/6I2G)（[Götzke et al., Nature Communications, 2019](https://doi.org/10.1038/s41467-019-12301-7)）。

### 口袋改造

在固定小分子咖啡因周围改造 NTF2 蛋白结合口袋，使用 [`pocket_redesign_probe.toml`](pocket_redesign_probe.toml) 和 [`probe_loss.py`](probe_loss.py)（[运行这个示例](#如何阅读和运行测试示例)）。

蛋白骨架来自 RCSB PDB [8UQF](https://www.rcsb.org/structure/8UQF)（[Lee et al., Nature Communications, 2026](https://doi.org/10.1038/s41467-026-70953-8)）。咖啡因（CCD [CFF](https://www.rcsb.org/ligand/CFF)）为单独指定的示例配体，并非 8UQF 原始配体。

### 自定义扩展

演示如何接入自定义损失函数（`ContactEntropyLoss`）与自定义优化器（`ClippedRMSPropOptimizer`），并支持检查点状态序列化与续跑，见 [`custom_extensions.py`](custom_extensions.py) 和 [`custom_extensions.toml`](custom_extensions.toml)（用法见[自定义损失函数和优化器（英文）](../docs/api-and-cli.md#custom-losses-and-optimizers)）。

```bash
PYTHONPATH="$PWD" hallucination-lab check --operation run \
  --config examples/custom_extensions.toml \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --loss-impl examples.custom_extensions:build_contact_loss \
  --optimizer-impl examples.custom_extensions:build_clipped_rmsprop
```

### 批量运行

在单张 GPU 上依次运行多个独立任务，支持按任务覆盖参数和断点续跑。配置见 [`batch_example.toml`](batch_example.toml)，预检、运行与续跑命令见[单卡批量运行（英文）](../docs/batch-runtime.md)。

### Python 内存示例

[`in_memory_reference.py`](in_memory_reference.py) 通过 `check_problem`、`score_candidate` 和 `run_in_memory` 直接在内存中返回结果，不创建运行目录（完整接口见 [API 与命令行（英文）](../docs/api-and-cli.md)）。它仍需要已安装 AlphaFold 3 的 Python 3.12 环境，传 `--cpu-contract-demo` 时用模拟后端在 CPU 上运行，无需 GPU 和 `af3.bin` 权重（真权重 GPU 命令见脚本文件头，无需 AlphaFold 3 的检查见[极简 CPU 示例（英文）](../docs/getting-started.md#minimal-cpu-example)）。

```bash
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" \
PYTHONPATH="$PWD" python examples/in_memory_reference.py --cpu-contract-demo
```
