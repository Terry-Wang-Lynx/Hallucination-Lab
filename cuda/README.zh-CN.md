# 原生 CUDA 运行时

本目录包含默认 `balanced_cuda` 后端和可选 `fast` 后端的 CUDA C++ 源码与构建脚本（`cuda/build.sh`）。

<details>
<summary>精度配置</summary>

`balanced_cuda` 后端采用 `auto` 执行模式：前几轮不可微 recycle 使用 FP16/BF16，最后一轮可微 recycle 使用 TF32；序列变量、损失函数和默认优化器保持 FP32。

</details>

## 环境要求

- Linux x86-64 与 NVIDIA GPU（已在 RTX 4090、`sm_89` 上测试）。
- CUDA 13 工具链（`nvcc`、`libcudart`、`libcublas`、`libcublasLt`）。若 `nvcc` 不在 `/usr/local/cuda-13.0/bin`、`/usr/local/cuda/bin` 或 `PATH` 中，请设置 `NVCC=/path/to/nvcc`。
- 已获授权的官方 AlphaFold 3 权重文件（未压缩的 `af3.bin`）。若为 `af3.bin.zst`，先用 `zstd -d af3.bin.zst -o af3.bin` 解压。
- 权重转换使用 Python 3.12 和 NumPy。请先安装 Hallucination Lab，或在仓库根目录设置 `export PYTHONPATH="$PWD/src"`。

## 构建 CUDA 库

构建原生库只需要 `cuda/` 目录下的源码。

```bash
# 默认目标架构为 sm_89（RTX 4090）；默认输出目录为 ./build/cuda
bash cuda/build.sh --arch 89 build/cuda
```

若计划在 NVIDIA 驱动 `>= 580` 但系统 CUDA 工具链较旧的主机上运行，可将 CUDA 13 运行时库（`libcudart`、`libcublas`、`libcublasLt`）一并打包到输出目录。

```bash
bash cuda/build.sh --arch 89 --bundle-cuda-runtime build/cuda
```

<details>
<summary>AI 提示词 · 构建原生 CUDA 库</summary>

```text
在 Hallucination Lab 仓库根目录检查 Linux x86-64、NVIDIA GPU 架构以及 CUDA 13 的 nvcc（或 NVCC 环境变量）。
若主机不兼容或缺少 nvcc，请停止并报告缺失项。
满足条件后，按匹配架构执行 bash cuda/build.sh --arch <sm_arch> build/cuda（仅在我明确要求时再加 --bundle-cuda-runtime）。
确认 build/cuda/libhl_af3_trunk_r10.so 和 build/cuda/libhl_af3_grad_r10.so 均已生成，并汇报输出目录和构建结果。
```

</details>

构建会生成以下文件：

- `build/cuda/libhl_af3_trunk_r10.so` — 前向 recycle 前缀运行时
- `build/cuda/libhl_af3_grad_r10.so` — 最后一轮可微前向/反向运行时

## 转换并核验 AF3 权重

安装后，运行以下命令转换权重。转换时会自动核验分片。如需单独检查已有目录，将 `export-weights` 换成 `verify-weights`。

```bash
python -m hallucination_lab.backends.cuda_weights export-weights /path/to/af3.bin /path/to/cuda_weights
```

> **AI 提示词 · 核验已转换权重：** 激活 `.venv`，对我的 `af3.bin` 和现有 CUDA 权重目录运行 `python -m hallucination_lab.backends.cuda_weights verify-weights`，不要重新导出或覆盖权重分片。汇报核验是否通过以及权重目录路径。

## 配置环境变量

运行前将 Hallucination Lab 指向构建好的 CUDA 目录，并关闭 JAX 的 GPU 显存预分配。

```bash
export HALLUCINATION_LAB_CUDA_DIR=/path/to/build/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# 可选：仅当权重不在 <HALLUCINATION_LAB_CUDA_DIR>/weights 时需要设置
export HALLUCINATION_LAB_CUDA_WEIGHTS_DIR=/path/to/cuda_weights
```

- 启用原生 CUDA 在 GPU 上运行时，设置 `JAX_PLATFORMS=cuda,cpu`。CUDA 仍为主设备，同时保留 JAX CPU 设备可见，以便在 `recycle_count = 0` 且有效 MSA 行数大于 1 时执行精确的 `af3` Gumbel MSA 行采样。
- 设置 `HALLUCINATION_LAB_DISABLE_CUDA=1` 可在不取消 `HALLUCINATION_LAB_CUDA_DIR` 的情况下禁用原生 CUDA 库并强制回退到 JAX。

当 `model.msa_sampling = "fixed"` 或有效 MSA 仅有一行时，不会调用 `jax.devices("cpu")`。多轮 recycle 且多行 `af3` 采样的输入会自动回退到 JAX。

## 多轮 recycle、MSA 与 JAX 回退规则

在 `balanced_cuda` 和 `fast` 下，省略 `recycle_grad_mode` 时默认为 `last_only`：前几轮 recycle 不求梯度，仅最后一轮可微。

使用多行 MSA 并运行多轮 recycle 时，CUDA 后端要求固定采样。
运行 `hl check FILE --json` 查看选中的后端和 `execution_preview`。
CUDA 不可用或配置不兼容时，自动模式选择 Native。显式指定 CUDA 时会提示冲突。
运行结束后，`summary.json` 和 `report.md` 会显示实际后端及回退原因。

## 仅输出距离分布的计算

AF3 的 Pairformer 中，单残基特征读取残基对特征，残基对的更新与单残基通路无关。距离分布只读取残基对。常规入口仍计算两条通路。可选的 `hl_trunk_run_pair_only` 入口在设备视图中留空两个 single 指针。缺少新符号的旧库沿用常规前缀。

在**创建运行时之前**设置 `HALLUCINATION_LAB_PARK_PAIRS=1`，可为确定性 TF32 联合求导额外保留一套残基对检查点。默认关闭。在同一设备上，额外占用最多 4 GiB，避免两态切换后再次执行整套 Pairformer 前向。仅限引擎自有计算流、最多 384 个 token、无额外尾层保留、显存余量充足的情形。前向输入应保持不变。离开求导作用域后清除 Python 引用，释放保存状态或工作区时释放额外显存。缓存未命中时按原流程回放。已受理的缓存请求若发现输入或掩码不匹配会报错，防止混合两态。更改开关后需重新创建运行时。循环次数和硬序列评分保持不变。

重建后可使用本地授权权重，在新进程运行可选 GPU 测试。测试使用合成张量和内置单体示例，核对不同填充、单残基输入、前置循环模式和检查点设置下的输出及梯度。

```bash
HL_TEST_PAIRFORMER_CUDA=1 python -m pytest -q tests/test_build.py -k pairformer
```

## 352 个 token 的 Ada 内核

在 sm_89 显卡上，可以将专用内核编译到独立目录。

```bash
HL_CUDA_ADA352=1 bash cuda/build.sh --arch 89 build/ada352
export HALLUCINATION_LAB_CUDA_DIR="$PWD/build/ada352"
HL_CUDA_ADA352=1 HL_TEST_PAIRFORMER_CUDA=1 python -m pytest -q tests/test_build.py -k pairformer
```

默认关闭。长度为 352 时，前置循环可以合并网格投影与注意力计算，还可以合并列输出与后续前馈层。确定性 TF32 Pairformer 在不保留尾层中间结果时对投影分块，并将归一化和布局变换合并。

其他长度沿用常规内核。比较时请使用同一桶长，额外填充的开销可能超过加速收益。分块可能改变 cuBLAS 的算法选择，使用前请在目标设备上核对距离分布和梯度。残基对检查点开关独立生效。

## 第三方代码

`cuda/upstream/` 包含来自 Sergey Ovchinnikov 的 ColabFold CUDA 与 `colabfold-cpp` 代码。具体版本见 [NOTICE](../NOTICE)，原始许可条款见 [Beer-Ware License](upstream/LICENSE)。

[安装](../docs/getting-started/install.zh-CN.md) · [架构](../docs/developer-guide/architecture.zh-CN.md) · [参数](../docs/reference/parameters.zh-CN.md) · [开发指南](../docs/developer-guide/README.zh-CN.md) · [English](README.md)
