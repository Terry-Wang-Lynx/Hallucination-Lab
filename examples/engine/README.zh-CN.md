# 引擎示例

本目录提供演示核心引擎功能的最小配置和 Python 脚本。带 `examples/` 路径的命令需在仓库根目录运行，导入 `examples.*` 模块时设置 `PYTHONPATH="$PWD"`。

在源码仓库外通过 wheel 安装时，可克隆仓库或从源码包（`hallucination_lab-*.tar.gz`）解压 `examples/`，详见[安装](../../docs/getting-started/install.zh-CN.md)。没有 AlphaFold 3、GPU 或权重时，可按[贡献与测试](../../docs/developer-guide/contributing.zh-CN.md)做轻量软件检查，或运行下方离线 CPU 演示。

## 测试目标

[`probe_loss.py`](probe_loss.py)（`examples.engine.probe_loss`）提供最小单区间距离分布测试目标，用于端到端验证预检、更新、评分、批量队列和导出流程。配套的三份流水线检查配置如下：

- [`vhh_alfa.toml`](vhh_alfa.toml)：固定靶点加 4 残基局部编辑片段（NbALFA + ALFA-tag，PDB `6I2G`），同时用作 [`batch.toml`](batch.toml) 的基础配置。
- [`gfp.toml`](gfp.toml)：固定靶点蛋白加 15 残基随机起始链（eGFP，PDB `9F22`）。
- [`ntf2_caffeine.toml`](ntf2_caffeine.toml)：固定骨架加 18 个可编辑位点与固定 CCD 配体（NTF2 + 咖啡因 `CFF`，PDB `8UQF`）。

内置设计任务指南见[选择设计任务](../README.zh-CN.md)，编写自定义损失函数见[自定义扩展](#自定义扩展)。

## 自定义扩展

[`custom_extensions.py`](custom_extensions.py) 和 [`custom_extensions.toml`](custom_extensions.toml) 演示如何接入自定义损失函数（`ContactEntropyLoss`）与自定义优化器（`ClippedRMSPropOptimizer`），包含检查点状态序列化与续跑。用法见 [Python API](../../docs/reference/api.zh-CN.md) 与[命令行](../../docs/reference/cli.zh-CN.md)。

```bash
PYTHONPATH="$PWD" hallucination-lab check --operation run   --config examples/engine/custom_extensions.toml   --set model.weights_path=/path/to/af3.bin   --loss-impl examples.engine.custom_extensions:build_contact_loss   --optimizer-impl examples.engine.custom_extensions:build_clipped_rmsprop
```

> **AI 提示词 · 检查自定义扩展：** 在仓库根目录激活 `.venv`，将 `/path/to/af3.bin` 替换为我的权重路径并运行上方 `hallucination-lab check --operation run` 命令。汇报校验结果和 `planned_backend` 后即停止，不启动运行，也不把检查结果报告为已完成运行。

## 批量运行

[`batch.toml`](batch.toml) 用于在单张 GPU 上依次运行多个独立任务，支持按任务覆盖参数和断点续跑。预检、运行与续跑命令见[命令行](../../docs/reference/cli.zh-CN.md)和[运行任务](../../docs/user-guide/running.zh-CN.md)。

## Python 内存接口

[`in_memory.py`](in_memory.py) 通过 `check_problem`、`score_candidate` 和 `run_in_memory` 直接在内存中返回结果，不创建运行目录（完整接口见 [Python API](../../docs/reference/api.zh-CN.md)）。

运行该脚本需要已安装 AlphaFold 3 的 Python 3.12 环境。传入 `--cpu-contract-demo` 可用模拟后端在 CPU 上运行，无需 GPU 和 `af3.bin` 权重。使用真实权重在 GPU 上运行的命令见脚本文件头。

```bash
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD" python examples/engine/in_memory.py --cpu-contract-demo
```

> **AI 提示词 · 运行 CPU 接口检查：** 在仓库根目录激活 `.venv`，使用上方 CPU 环境变量运行 `examples/engine/in_memory.py --cpu-contract-demo`。汇报模拟后端检查是否通过，并说明该演示不验证 GPU 或真实 AlphaFold 3 权重。

[全部任务](../README.zh-CN.md) · [开发指南](../../docs/developer-guide/README.zh-CN.md) · [命令行](../../docs/reference/cli.zh-CN.md) · [Python API](../../docs/reference/api.zh-CN.md) · [参数](../../docs/reference/parameters.zh-CN.md) · [English](README.md)
