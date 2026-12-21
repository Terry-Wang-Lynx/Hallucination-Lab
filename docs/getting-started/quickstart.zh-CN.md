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
安装 Hallucination Lab，不要启动设计任务。优先复用本地仓库，否则克隆
https://github.com/Terry-Wang-Lynx/Hallucination-Lab.git
已有 .venv 时先激活并运行 `hl doctor --json`，若 `status` 为 Ready 直接复用。
否则核对 HL_AF3_ENV 和 HL_WEIGHTS_PATH，只问缺少的路径。不满足条件则停止说明，
满足则运行 `bash install.sh` 并复检，回报 `status`、`native`/`cuda` 和 `message`。
```

</details>

## 2. 预检示例

占用 GPU 之前，先对随附的 De novo Design 示例（[`examples/denovo/example.toml`](../../examples/denovo/example.toml)）做一次只读检查。

```bash
hl check examples/denovo/example.toml
```

**AI 提示词 · 预检示例**

```text
在仓库根目录激活 .venv 并执行 `hl check examples/denovo/example.toml --json`。回报 `backend`、`total_steps`、`output_dir`、`ready` 和 `message`。不要启动计算，也不要把检查报成已完成运行。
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

打开本次打印的 `Output` 目录下的 `report.md`（含 **Final**/**Best** 对照表和 `history.svg` 分数图）与 `sequences.fasta`：

- **Final**（`final_A`）是最后一个已完成步骤的序列。
- **Best**（`best_A`）是分数最低且最早出现的步骤的序列。

**AI 提示词 · 读取示例报告**

```text
对本次打印的 `Output` 目录只读运行 `hl status <目录> --json`（缺路径时只询问路径），再读取 `report.md` 和 `sequences.fasta`。回报 `status`、`actual_backend`、Final 与 Best 的步号及两条序列是否相同。不要修改文件或重新运行。
```

如果想在无 GPU 和权重的环境下验证底层引擎接口，请看[引擎示例](../../examples/engine/README.zh-CN.md)和[命令行参考](../reference/cli.zh-CN.md)。

---

[示例输出](../user-guide/report.zh-CN.md) · [换成自己的输入](../user-guide/inputs.zh-CN.md) · [选择其他任务](../../examples/README.zh-CN.md) · [运行与批处理](../user-guide/running.zh-CN.md)
