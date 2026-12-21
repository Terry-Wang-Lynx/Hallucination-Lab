<h1 align="center">Hallucination Lab</h1>

<p align="center">基于 AlphaFold&nbsp;3 Hallucination 的蛋白质设计工具</p>

<p align="center"><a href="#设计任务">设计任务</a> · <a href="#安装">安装</a> · <a href="#使用方法">使用方法</a> · <a href="#python-api">Python API</a> · <a href="https://terry-wang-lynx.github.io/Hallucination-Lab/zh-CN/">使用文档</a> · <a href="README.md">English</a></p>

<p align="center"><img src="docs/assets/overview.svg" width="100%" alt="从序列到距离分布，再用损失函数的梯度更新序列。"></p>

<p align="center"><img src="docs/assets/capabilities.png" width="100%" alt="七项可用的设计任务。右下角的灰色图标代表规划中的小分子生成。"></p>

Hallucination Lab 通过对 AlphaFold 3 预测的距离分布进行反向传播来优化蛋白质序列。例如，你可以从头设计[小分子结合蛋白](examples/ligand_binder/README.zh-CN.md)，也可以设计[结合配体后改变构象的蛋白质](examples/sbp/README.zh-CN.md)。

## 设计任务

| 任务 | 用途 |
| --- | --- |
| [De novo Design](examples/denovo/README.zh-CN.md) | 从头设计单链蛋白，或重设计已有序列。 |
| [Protein Binder Design](examples/binder/README.zh-CN.md) | 为指定的蛋白靶点从头设计结合蛋白，或改造已有的结合蛋白。 |
| [VHH Design](examples/vhh/README.zh-CN.md) | 保留纳米抗体框架，重设计选定的 CDR 位点。 |
| [Ligand Binder Design](examples/ligand_binder/README.zh-CN.md) | 为指定的小分子从头设计结合蛋白。 |
| [Pocket Design](examples/pocket/README.zh-CN.md) | 在已有蛋白上新建或改造小分子结合口袋。 |
| [Multi-chain Design](examples/multichain/README.zh-CN.md) | 指定哪些链相互接触，联合设计多条蛋白链。 |
| [Multi-state Design](examples/sbp/README.zh-CN.md) | 联合设计溶质结合蛋白的开放态和配体结合后的闭合态。 |

## 安装

所有任务和 Python API 共用一个环境。运行设计需要 Linux、Python 3.12、`uv`、NVIDIA GPU、官方 AlphaFold 3 环境和已获授权的模型权重。未配齐 GPU 或模型权重时，仍可用 `hl check` 做静态预检（不执行计算），也可查看模拟的[输出示例](docs/user-guide/report.zh-CN.md)。

将下方命令中的示意路径替换为本机路径后运行，或把折叠的 **AI 提示词**发给能操作终端的助手。

```bash
git clone https://github.com/Terry-Wang-Lynx/Hallucination-Lab.git
cd Hallucination-Lab
HL_AF3_ENV=/path/to/af3_venv \
  HL_WEIGHTS_PATH=/path/to/af3.bin \
  bash install.sh
source .venv/bin/activate
hl doctor
```

<details>
<summary>AI 提示词 · 安装并自检</summary>

```text
请在这台机器上安装 Hallucination Lab 并检查环境，不要运行设计任务。
先检查 Linux、uv、Python 3.12、NVIDIA 驱动和 GPU。优先复用本地仓库；若没有，请克隆
https://github.com/Terry-Wang-Lynx/Hallucination-Lab.git

如已有 .venv，先激活并运行 `hl doctor`。若显示 Ready，直接复用，跳过安装。
只做静态配置检查时跳过两个资源路径。完整安装时检查 GPU、HL_AF3_ENV 和
HL_WEIGHTS_PATH，只询问缺少的路径。必要资源不足时停下并说明原因。

需要安装时，在仓库根目录运行一次 `bash install.sh`，再运行
`source .venv/bin/activate` 和 `hl doctor`。
修复项目内的配置问题后复查，最后报告 `hl doctor` 状态（Ready、Check only 或 Missing）、
安装目录、可用后端和仍缺少的条件。
```

</details>

当前环境已激活 AlphaFold 3 时可省略 `HL_AF3_ENV`。只检查配置时，在仓库根目录直接执行 `bash install.sh`，省略两个路径。`hl doctor` 显示 **Ready** 即可运行下方示例；其他状态或手动安装见[安装指南](docs/getting-started/install.zh-CN.md)。

## 使用方法

<p align="center"><img src="docs/assets/workflow.png" width="100%" alt="确定设计目标和损失函数后，运行 Hallucination。之后可按需进行逆折叠和筛选。"></p>

### 运行示例

先用自带的 [De novo Design](examples/denovo/README.zh-CN.md) 示例试跑一次。

```bash
hl run examples/denovo/example.toml
```

<details>
<summary>AI 提示词 · 运行示例并查看结果</summary>

```text
进入 Hallucination Lab 仓库根目录，激活 .venv。
运行 `hl run examples/denovo/example.toml` 并等待完成。
按终端打印的输出目录（首次为 runs/demo-denovo/，同名重复运行会顺延编号）
检查 report.md 和 sequences.fasta 是否存在，返回最终状态、实际后端和两个文件路径。
如果失败或提前停止，报告状态和错误原因，不要覆盖已有文件。
```

</details>

运行结束后，查看终端打印目录里的这两个文件（首次为 `runs/demo-denovo/`，同名重复运行顺延 `-1`、`-2` 等）：

- [`report.md`](docs/user-guide/report.zh-CN.md) — 运行汇总和每条序列对应的步号（链接为模拟示例）。
- `sequences.fasta` — 最后一步的序列（**Final**）和评分最低的序列（**Best**，同分取最早一步）。

### 使用自己的数据

运行 `hl init --name my-run --custom`，按提示选择[设计任务](#设计任务)并输入自己的数据。未指定 `-o` 时，`hl init` 按 `--name` 保存为 `my-run.toml`（省略 `--name` 时会交互询问运行名）。

```bash
hl init --name my-run --custom
hl check my-run.toml
```

仅当最后一行以 `Native available` 或 `Native and Balanced CUDA available` 开头时再运行。出现 `Static checks only` 等其他提示请停止。

```bash
hl run my-run.toml
```

<details>
<summary>AI 提示词 · 用我的输入运行</summary>

```text
请根据我的目标，用 Hallucination Lab 完成一次设计。
先阅读 examples/README.zh-CN.md 选择合适的任务，只询问缺少的目标、输入文件和设置。
在仓库根目录激活 .venv，按对应指南新建配置文件（例如 my-run.toml）并使用新的运行名，
不覆盖已有文件。

先运行 `hl check my-run.toml`（如保存为其他文件名，替换为对应路径），不要把 `hl check`
当成已完成的运行。仅当最后一行以 `Native available` 或
`Native and Balanced CUDA available` 开头时再运行 `hl run my-run.toml` 并等待完成。
出现 `Static checks only` 等其他提示时停止并报告，不要运行。校验失败时先和我核对修正后再检查。报告最终状态、实际后端以及终端打印目录中的
report.md 和 sequences.fasta 路径，说明 Final 和 Best。若受阻或停止，说明停在
哪一步和原因。
```

</details>

输入格式和文件路径写法见[任务配置](docs/user-guide/inputs.zh-CN.md)。

## Python API

在 Python 中读取同一份配置，可检查任务、在内存中运行，或[自定义损失函数](docs/developer-guide/README.zh-CN.md)。

```python
import hallucination_lab as hl

task = hl.load("examples/denovo/example.toml")
result = task.run(save=False)
print(result.status)
```

<details>
<summary>AI 提示词 · 在 Python 中运行</summary>

```text
请在 Hallucination Lab 仓库的 .venv 中使用 Python API 运行单链示例。
用 `task = hl.load("examples/denovo/example.toml")` 加载任务。
先调用 `plan = task.check(save=False)` 检查就绪状态；若 `plan["ready"]` 为 False，
停止并报告 `plan["message"]`，不要运行。就绪后再执行 `result = task.run(save=False)`，
返回 `result.status`、`result.actual_backend` 以及 `result.final` 和 `result.best`
对应的步号，并将 `result` 保留在当前会话中供后续分析。
```

</details>

## 使用文档

- **[使用指南](docs/README.zh-CN.md)** — 选择任务、准备输入并查看结果（[在线文档站](https://terry-wang-lynx.github.io/Hallucination-Lab/zh-CN/)）。
- **[开发指南](docs/developer-guide/README.zh-CN.md)** — 自定义损失函数、了解架构和运行软件测试。
- **[命令行参考](docs/reference/cli.zh-CN.md)** — 查找命令、选项和退出码。
- **[Python API](docs/reference/api.zh-CN.md)** — 在 Python 中加载任务、调用引擎和读取结果。

## 引用与许可

研究中使用 Hallucination Lab 时，请注明软件版本并引用 [Abramson et al., Nature (2024)](https://doi.org/10.1038/s41586-024-07487-w)。

[Apache 2.0](LICENSE) · [NOTICE](NOTICE) · [CITATION.cff](CITATION.cff)
