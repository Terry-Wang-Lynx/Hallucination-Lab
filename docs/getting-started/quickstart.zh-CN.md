# 快速开始

安装 Hallucination Lab、预检并运行一个随附示例，然后查看结果。如果 `hl doctor` 已经显示 **Ready**，直接从第 2 步开始。

## 1. 安装与自检

需要 Linux、NVIDIA GPU、Python 3.12 的 AlphaFold 3 环境及已授权权重。前置要求和手动选项见[安装与自检](install.zh-CN.md)。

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
请安装并检查 Hallucination Lab，不要启动任何设计任务。
优先复用本地仓库；若没有，请克隆
https://github.com/Terry-Wang-Lynx/Hallucination-Lab.git

如已有 .venv，先激活并运行 `hl doctor`。否则按安装指南核对 HL_AF3_ENV 和
HL_WEIGHTS_PATH，只询问缺少的路径，再运行 `bash install.sh`。若主机或 GPU
不满足条件，停止并说明原因。最后激活 .venv 执行 `hl doctor`，回报就绪状态、
可用后端和剩余缺口。
```

</details>

## 2. 预检示例

占用 GPU 之前，先对随附的 De novo Design 示例（[`examples/denovo/example.toml`](../../examples/denovo/example.toml)）做一次只读检查。

```bash
hl check examples/denovo/example.toml
```

**AI 提示词 · 预检示例**

```text
在仓库根目录激活 .venv 并执行 `hl check examples/denovo/example.toml`。回报计划后端、步数、输出目录和就绪提示；不要启动计算，也不要把检查结果报成已完成运行。
```

`hl check` 不创建文件，也不加载权重。它会显示任务名（`demo-denovo`）、计划动作（`run`）、计划后端（`cuda` 或 `native`）、步数（`100`）和输出目录（`runs/demo-denovo`）。

## 3. 运行示例

`hl doctor` 显示 **Ready** 后，在 GPU 节点运行示例。

```bash
hl run examples/denovo/example.toml
```

<details>
<summary>AI 提示词 · 运行随附示例</summary>

```text
在 Hallucination Lab 仓库根目录激活 .venv。
运行 `hl run examples/denovo/example.toml` 并等待完成。
按终端打印的实际输出目录核对 report.md 和 sequences.fasta 是否存在，
返回最终状态、实际后端和两个文件路径。若失败或提前停止，回报状态和第一条错误，
保留已有文件。
```

</details>

首次运行会把结果写入 `runs/demo-denovo/`。再次运行同一配置不会覆盖旧结果，而是自动编号为 `runs/demo-denovo-1/`、`runs/demo-denovo-2/`，并在终端打印实际 `Output` 路径。

## 4. 查看结果

运行结束后，终端会打印实际后端、步数、Final/Best 步号以及本次 `Output` 目录下的文件路径：

```text
COMPLETED Actual backend hl_cuda_r10 · Implementation balanced_cuda · Planned backend cuda
Step 100/100
Final step 100 score <score>
Best step <step> score <score>
Report <output-dir>/report.md
Sequences <output-dir>/sequences.fasta
Liveness ended
```

使用 Native（JAX）时，状态行会显示 `Actual backend jax_xla_tokamax_triton_cublas · Implementation native`。

打开本次打印的 `Output` 目录下的 `report.md` 和 `sequences.fasta`：

- **Final**（`final_A`）是最后一个已完成步骤的序列。
- **Best**（`best_A`）是分数最低且最早出现的步骤的序列。

**AI 提示词 · 读取示例报告**

```text
以只读方式打开本次打印的 `Output` 目录。如缺少路径，只询问路径。读取 `report.md` 和 `sequences.fasta`，回报运行状态、实际后端、Final 与 Best 各自来自哪一步以及两条序列是否相同；不要修改文件或重新运行。
```

如果想在无 GPU 和权重的环境下验证底层引擎接口，请看[引擎示例](../../examples/engine/README.zh-CN.md)和[命令行参考](../reference/cli.zh-CN.md)。

---

[示例输出](../user-guide/report.zh-CN.md) · [换成自己的输入](../user-guide/inputs.zh-CN.md) · [选择其他任务](../../examples/README.zh-CN.md) · [运行与批处理](../user-guide/running.zh-CN.md)
