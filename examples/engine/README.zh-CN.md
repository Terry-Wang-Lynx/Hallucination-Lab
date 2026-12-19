# 通用示例

[示例](../README.zh-CN.md) · [项目主页](../../README.zh-CN.md) · [安装与快速开始](../../docs/getting-started.md) · [English](README.md)

本目录提供演示核心引擎功能的最小配置和 Python 脚本。带 `examples/` 路径的命令需在仓库根目录运行，导入 `examples.*` 模块时设置 `PYTHONPATH="$PWD"`。

通过 wheel 安装的用户可按[运行首个任务](../../docs/getting-started.md#run-your-first-job)获取示例文件。

没有 AlphaFold 3、GPU 或权重时，可运行[极简 CPU 示例](../../docs/getting-started.md#minimal-cpu-example)检查安装。

## 测试目标

[`probe_loss.py`](probe_loss.py)（`examples.engine.probe_loss`）提供最小单区间距离分布测试目标，用来检查预检、更新、评分、批量队列和导出流程能否跑通。配套的三份流水线验证配置如下：

- [`vhh_alfa.toml`](vhh_alfa.toml)：固定靶点加 4 残基局部编辑片段（NbALFA + ALFA-tag，PDB `6I2G`），同时用作 [`batch.toml`](batch.toml) 的基础配置。
- [`gfp.toml`](gfp.toml)：固定靶点蛋白加 15 残基随机起始链（eGFP，PDB `9F22`）。
- [`ntf2_caffeine.toml`](ntf2_caffeine.toml)：固定骨架加 18 个可编辑位点与固定 CCD 配体（NTF2 + 咖啡因 `CFF`，PDB `8UQF`）。

正式设计任务指南见[示例](../README.zh-CN.md)，编写自定义损失函数见[自定义扩展](#自定义扩展)。

## 自定义扩展

使用 [`custom_extensions.py`](custom_extensions.py) 和 [`custom_extensions.toml`](custom_extensions.toml) 接入自定义损失函数（`ContactEntropyLoss`）与自定义优化器（`ClippedRMSPropOptimizer`），并支持检查点状态序列化与续跑。用法见[自定义损失函数和优化器](../../docs/api-and-cli.md#custom-losses-and-optimizers)。

```bash
PYTHONPATH="$PWD" hallucination-lab check --operation run \
  --config examples/engine/custom_extensions.toml \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --loss-impl examples.engine.custom_extensions:build_contact_loss \
  --optimizer-impl examples.engine.custom_extensions:build_clipped_rmsprop
```

## 批量运行

在单张 GPU 上依次运行多个独立任务，支持按任务覆盖参数和断点续跑。配置见 [`batch.toml`](batch.toml)，预检、运行与续跑命令见[单卡批量运行](../../docs/batch-runtime.md)。

## Python 内存示例

[`in_memory.py`](in_memory.py) 通过 `check_problem`、`score_candidate` 和 `run_in_memory` 直接在内存中返回结果，不创建运行目录（完整接口见 [API 与命令行](../../docs/api-and-cli.md)）。

运行该脚本需要已安装 AlphaFold 3 的 Python 3.12 环境。传入 `--cpu-contract-demo` 可用模拟后端在 CPU 上运行，无需 GPU 和 `af3.bin` 权重。使用真实权重在 GPU 上运行的命令见脚本文件头。

```bash
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" \
PYTHONPATH="$PWD" python examples/engine/in_memory.py --cpu-contract-demo
```
