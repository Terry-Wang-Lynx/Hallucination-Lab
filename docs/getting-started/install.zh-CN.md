# 安装与自检

运行设计需要 Linux（x86-64）、NVIDIA GPU、[`uv`](https://docs.astral.sh/uv/)、已有的 Python 3.12 AlphaFold 3 环境及已授权模型权重（`af3.bin`）。七项任务、`hl` 命令行和 Python API 共用同一个虚拟环境。未配齐 GPU 或模型权重时，仍可用 `hl check` 做静态预检（不执行计算）。

## 安装

已有本地仓库时，进入仓库根目录跳过前两行。已有 `.venv` 时，先运行最后两行检查。

```bash
git clone https://github.com/Terry-Wang-Lynx/Hallucination-Lab.git
cd Hallucination-Lab
HL_AF3_ENV=/path/to/af3_venv HL_WEIGHTS_PATH=/path/to/af3.bin bash install.sh
source .venv/bin/activate
hl doctor
```

<details>
<summary>AI 提示词 · 安装并自检</summary>

```text
安装 Hallucination Lab 并检查环境，不要启动设计任务。
检查 Linux、uv、Python 3.12、NVIDIA 驱动和 GPU。优先复用本地仓库，否则克隆
https://github.com/Terry-Wang-Lynx/Hallucination-Lab.git

已有 .venv 时先激活并运行 `hl doctor --json`，若 `status` 为 Ready 直接复用。
仅静态检查配置时跳过资源路径。完整安装时核对 GPU、HL_AF3_ENV 和 HL_WEIGHTS_PATH，
只问缺少的路径，资源不足则停止说明。

需要安装时在仓库根目录运行 `bash install.sh`，激活 .venv 后复跑 `hl doctor --json`，
汇报 `status`、安装目录、`native`/`cuda` 和 `message`。
```

</details>

`install.sh` 会在仓库根目录创建 `.venv`，并在 `.venv/hl-paths/` 中记住配置路径以便重装时复用。如果终端里已经激活了 AlphaFold 3 环境（`VIRTUAL_ENV` 或 `CONDA_PREFIX`），无需再设 `HL_AF3_ENV`。只检查配置时，在仓库根目录直接执行 `bash install.sh`，省略两个路径。检测到兼容 GPU 与 CUDA 13 工具链时，脚本会自动配置可选的原生 CUDA 后端；设置 `HALLUCINATION_LAB_DISABLE_CUDA=1` 可跳过 CUDA 并保持 Native（JAX）。

## 环境自检

`hl doctor` 只读运行，不会占用 GPU 显存。可用 `--model-path /path/to/af3.bin` 临时检查其他权重路径，加 `--json` 可输出结构化字段（`status`、`native`、`cuda`、`weights_path`、`message`）。在集群上，请在分配到的 GPU 计算节点运行。

```bash
source .venv/bin/activate
hl doctor
```

**AI 提示词 · 检查运行环境**

```text
在 Hallucination Lab 仓库根目录激活 .venv，只读执行 `hl doctor --json`。回报 `status`、`native`、`cuda`、`weights_path` 和 `message`，不修改文件也不启动任务。
```

| 状态 | 下一步 |
| --- | --- |
| `Ready` | 继续阅读[快速开始](quickstart.zh-CN.md)。 |
| `Check only` | 当前看不到 NVIDIA GPU，或驱动版本过旧、不满足 CUDA 12 要求（需要 525 或更高版本）。请查看 `message`。可先用 `hl check FILE` 检查输入，再到满足条件的 GPU 节点重新运行 `hl doctor`。 |
| `Missing` | 按 `message` 中的提示补齐依赖或修正路径，再重新运行 `bash install.sh`。仍可用 `hl check FILE` 检查输入。 |

## 附加说明

<details>
<summary>环境与版本细节</summary>

- 参考测试环境为 Python 3.12（`>=3.12,<3.13`）、官方 AlphaFold 3（`b2f3d45fbfcacc5183bd5345d15df93571b8437f`）、`alphafold3.cpp`、`jax==0.9.1`（CUDA 12 插件）、`tokamax` 及 `libcifpp` 的 `components.cif`。
- 若 AlphaFold 3 环境链接自其他虚拟环境，请确保 `alphafold3.cpp` 可通过 `share/libcifpp` 或 `LIBCIFPP_DATA_DIR` 找到 `components.cif`。
- Native（JAX）需要支持 CUDA 12 的 NVIDIA 驱动（`>= 525`）；可选原生 CUDA 后端需要驱动 `>= 580`、CUDA 13 工具链（`nvcc`）以及单个未压缩权重文件（`af3.bin`，不支持 `.zst` 或分片）。
- `.venv/hl-paths/` 保存 `HL_WEIGHTS_PATH`、`HALLUCINATION_LAB_CUDA_DIR` 和 `HALLUCINATION_LAB_CUDA_WEIGHTS_DIR`；当前终端的同名环境变量优先。

</details>

<details>
<summary>手动构建或离线安装 wheel</summary>

在源码仓库构建 wheel，直接安装到现有的 Python 3.12 AlphaFold 3 环境：

```bash
mkdir -p .tmp && DIST_DIR=$(mktemp -d .tmp/dist-XXXXXX)
uv build --sdist --wheel --out-dir "$DIST_DIR"
uv pip install --python /path/to/af3_venv/bin/python \
  "$DIST_DIR"/hallucination_lab-*.whl
source /path/to/af3_venv/bin/activate
```

离线安装请加上 `--offline --no-index`，无 GPU 下可这样验证：

```bash
hl doctor
python -c "import alphafold3, alphafold3.cpp; print('AF3 C++ OK')"
```

在源码仓库外解出随附示例：

```bash
mkdir -p ./hl-examples && cd ./hl-examples
tar -xzf /path/to/dist/hallucination_lab-*.tar.gz \
  --strip-components=1 --wildcards 'hallucination_lab-*/examples'
```

</details>

<details>
<summary>手动编译 CUDA 后端</summary>

按 [CUDA 配置指南](../../cuda/README.zh-CN.md)执行 `cuda/build.sh` 和 `python -m hallucination_lab.backends.cuda_weights export-weights`，然后设置 `HALLUCINATION_LAB_CUDA_DIR`（权重另放时再设 `HALLUCINATION_LAB_CUDA_WEIGHTS_DIR`）并运行 `hl doctor`。

</details>

---

[快速开始](quickstart.zh-CN.md) · [任务配置](../user-guide/inputs.zh-CN.md) · [CUDA 配置](../../cuda/README.zh-CN.md) · [常见问题](../user-guide/faq.zh-CN.md) · [全部文档](../README.zh-CN.md)
