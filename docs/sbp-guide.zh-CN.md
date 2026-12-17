# SBP Design 使用指南

[项目主页](../README.zh-CN.md) · [SBP Design 方法](sbp-design.zh-CN.md) · [API 与命令行](api-and-cli.md) · [单卡批量运行](batch-runtime.md) · [English](sbp-guide.md)

本指南说明如何用 `hallucination-lab-sbp` 命令行和 `hallucination_lab.applications.sbp` Python 接口运行、自定义、恢复和导出 **SBP Design** 任务。软件内置双态距离分布 Hallucination，默认预设为大肠杆菌 RbsB–皮质醇。下游三维结构预测、LASErMPNN 逆折叠和 AF3 筛选均由外部工具完成，详见 [SBP Design 方法](sbp-design.zh-CN.md)。

## 1. 环境与安装

按[安装指南](getting-started.md#install)与 [CUDA 配置指南](../cuda/README.md)安装 Hallucination Lab 及原生 CUDA 后端，然后核对 SBP 命令可用：

```bash
hallucination-lab-sbp --version
hallucination-lab-sbp --help
```

## 2. 快速上手（CPU 预检与 GPU 运行）

### 查看默认配置与 CPU 预检（不占 GPU）

`show-config` 会将内置 RbsB–皮质醇配置导出为**仅供查看的 JSON**（无需 GPU 或权重；`--config` 读取 TOML 文件，如需改配置文件，请复制编辑 [`examples/sbp_rbsb_cortisol.toml`](../examples/sbp_rbsb_cortisol.toml)）。`check` 在 CPU 上完成预检、不占用 GPU，但需填写**真实存在的** `--weights` 权重文件路径：

```bash
# 查看编译后的内置 RbsB-皮质醇配置（仅 JSON 查阅，不可直接传给 --config）
hallucination-lab-sbp show-config --output ./sbp_default.json

# CPU 预检内置默认入口（野生型加小扰动起点）
hallucination-lab-sbp check --operation run --weights /path/to/af3.bin

# CPU 预检静态 TOML 示例（固定野生型起点）
hallucination-lab-sbp check --operation run \
  --config examples/sbp_rbsb_cortisol.toml \
  --weights /path/to/af3.bin
```

**起点差异：** 省略 `--config` 时从**野生型加小扰动**起步（`wt_noisy`：float32 `N(0, 0.03)` 噪声且野生型位点加 `+1.0`）；传入 [`examples/sbp_rbsb_cortisol.toml`](../examples/sbp_rbsb_cortisol.toml) 则从**固定野生型起点**起步（`init_mode = "sequence"`、`init_sequence_logit = 1.0`，无高斯噪声）。

### 在 GPU 上评分并运行 RbsB–皮质醇

```bash
# 1. 对野生型 RbsB-皮质醇基线打分（不创建运行目录）
hallucination-lab-sbp score --wt --weights /path/to/af3.bin

# 2. 运行默认 100 步双态 Hallucination（种子 0）
hallucination-lab-sbp run --weights /path/to/af3.bin --output ./runs/rbsb_s0

# 3. 导出 summary.json、history.json、distograms/ 与 report.md
hallucination-lab-sbp export --run-dir ./runs/rbsb_s0 --output ./exports/rbsb_s0 --format markdown
```

也可以直接通过核心引擎命令行运行同一份静态 TOML：

```bash
hallucination-lab run \
  --config examples/sbp_rbsb_cortisol.toml \
  --loss-impl hallucination_lab.applications.sbp.loss:build_sbp_loss \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --output ./runs/rbsb_toml
```

正常命令会向 `stdout` 输出单条 JSON 状态回执（退出码 `0`），出错时向 `stderr` 输出单条 JSON 回执（退出码 `1–5`）；检查结果时请同时核对 `request_status`、`run_status` 与批量任务中的 `payload.batch_status`。

### 多种子单卡批量运行

在单进程常驻 GPU 中依次运行多个独立随机起点：

```bash
hallucination-lab-sbp batch \
  --seeds 0,1,2 \
  --weights /path/to/af3.bin \
  --output ./runs/rbsb_batch
```

## 3. Python 接口

`hallucination_lab.applications.sbp` 与命令行一一对应，共用标准 `version = 1` 配置字典：

```python
from hallucination_lab.applications import sbp

# 生成默认 v1 配置字典（请替换为真实权重路径）
cfg = sbp.build_sbp_config(
    weights_path="/path/to/af3.bin",
    root_seed=0,
    feature_seed=101,
)

# CPU 预检
check_rc = sbp.check(target_operation="run", config=cfg)

# GPU 评分野生型基线
wt_rc = sbp.score(config=cfg, wt=True)

# GPU 运行优化并导出结果
run_rc = sbp.run(output_dir="./runs/rbsb_py", config=cfg)
exp_rc = sbp.export(run_dir="./runs/rbsb_py", output_dir="./exports/rbsb_py", format="markdown")

# 多种子批量采样（每个种子独立生成野生型加小扰动起点）
batch_rc = sbp.batch(
    output_dir="./runs/rbsb_py_batch",
    seeds=[0, 1, 2],
    weights_path="/path/to/af3.bin",
)
```

## 4. 自定义骨架、配体、损失函数与精度

所有引擎字段均可通过 `--set`、编辑 TOML 文件或 `build_sbp_config(...)` 参数覆盖（字段定义见[配置参数参考](parameter-reference.md)）。

### 常用命令行覆盖

```bash
# 调整损失权重或关闭铰链先验
hallucination-lab-sbp run \
  --weights /path/to/af3.bin \
  --set 'run.root_seed=7' \
  --set 'loss.params.holo_weight=2.0' \
  --set 'loss.params.hinge_enabled=false' \
  --output ./runs/rbsb_custom_loss

# 将最后一轮求梯度的 CUDA 精度切为 BF16
hallucination-lab-sbp score --wt \
  --weights /path/to/af3.bin \
  --cuda-grad-precision bf16

# 切换优化器为 Adam（自动清理 SGD 专属字段）
hallucination-lab-sbp check --operation run \
  --weights /path/to/af3.bin \
  --set 'optimizer.id="hallucination_lab.adam"' \
  --set 'optimizer.params.learning_rate=0.05'
```

默认配置由引擎解析为 `balanced_cuda`（前几轮不求梯度用 `FP16/BF16`，最后一轮求梯度用 `TF32`）；`--cuda-grad-precision bf16` 仅改变最后一轮求梯度的精度。

### 在 Python 中更换配体或自定义骨架

示例 1 只替换 `ligand`。程序会沿用 RbsB–皮质醇的[可变区、铰链、接触窗口和距离设置](sbp-design.zh-CN.md#rbsb皮质醇的可变区互作窗口与分区定义)，不会为新配体自动重算。

```python
from hallucination_lab.applications import sbp

# 1. 保留 RbsB 预设，只替换配体
cfg_smiles = sbp.build_sbp_config(
    ligand={"kind": "smiles", "chain_id": "C", "smiles": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"},
    weights_path="/path/to/af3.bin",
)

# 2. 自定义 SBP 模板（preset=None）：运行前须替换 sequence、位点索引与 weights_path
cfg_custom = sbp.build_sbp_config(
    preset=None,
    sequence="REPLACE_WITH_YOUR_FULL_PROTEIN_SEQUENCE",  # 须替换为覆盖下列 1-based 位点的完整蛋白序列
    mutable_residues_1based=[10, 11, 12, 40, 41, 135, 136],
    hinge_residues_1based=[40, 41],  # 须为 mutable_residues_1based 的子集
    ligand={"kind": "ccd", "chain_id": "C", "ccd_ids": ["HCY"]},
    apo_layers=[
        {
            "name": "cleft",
            "width_A": 6.5,
            "ceiling": 0.05,
            "coverage_scale": 0.15,
            "weight": 1.0,
            "pairs_1based": [[10, 135], [11, 136]],
        }
    ],
    holo_windows=[
        {
            "name": "win_n",
            "lobe": "N",
            "sites": [{"residue_1based": 10, "distance_cap_A": 6.375}],
        },
        {
            "name": "win_c",
            "lobe": "C",
            "sites": [{"residue_1based": 135, "distance_cap_A": 5.4375}],
        },
    ],
    weights_path="/path/to/af3.bin",
)
```

配体支持 `ccd`（`ccd_ids`）、`smiles`（`smiles`）与 `user_ccd`（须同时提供 `ccd_ids` 与 `user_ccd_mmcif` 或 `user_ccd_path`）。如需替换自定义 `LossProtocol` 或 `OptimizerProtocol`，可通过 `--loss-impl` / `--optimizer-impl` 或 `ExtensionBindings` 绑定（见 [API 与命令行](api-and-cli.md#custom-losses-and-optimizers)）。

## 5. 检查点、停止与中断恢复

单任务与批量任务直接复用核心引擎生命周期（见[单卡批量运行](batch-runtime.md)），恢复 SBP 任务时会自动重新绑定 `SbpDesignLoss`：

```bash
# 运行中请求保存检查点、安全停止或查看状态
hallucination-lab-sbp checkpoint --run-dir ./runs/rbsb_s0
hallucination-lab-sbp stop --run-dir ./runs/rbsb_s0
hallucination-lab-sbp status --run-dir ./runs/rbsb_s0

# 从已确认快照恢复至新目录继续运行
hallucination-lab-sbp resume \
  --run-dir ./runs/rbsb_s0 \
  --output ./runs/rbsb_s0_resumed

# 直接按 batch_manifest.json 续跑中断的批量队列
hallucination-lab-sbp batch \
  --output ./runs/rbsb_batch \
  --resume-mode auto
```

在 `--resume-mode auto` 下，已校验完成的任务会跳过且不覆盖既有成果；带有已确认快照的 `STOPPED` 或 `INTERRUPTED` 任务从快照续跑；无快照的可运行任务另开新尝试；`FAILED` 任务默认保留失败状态（重试选项与完整规则见[单卡批量运行](batch-runtime.md)）。

## 6. 输出解读与外部工具衔接

### 导出文件与 `SbpDesignLoss` 指标

默认 JSON 导出（`--format json`）会写入 `summary.json`、`resolved_config.json`、`history.json`、`export_manifest.json` 与 `distograms/`，不附带 Markdown 报告；传入 `--format markdown`（Python `format="markdown"`）时会额外生成 `report.md`（原始 `run_dir/commits/` 保留全部提交步）：

- **`final`**：最后完成步（默认 40/40/20 日程下为 `commit 100`）的离散序列。
- **`best`**：所有可比较提交（`0..N`）中纯硬评估 `eval_score` 最低的离散序列，平局取最早提交。

| 指标项 | 含义 |
|---|---|
| `apo_loss` | 各启用 apo 开态层归一化超限平方的加权和 |
| `holo_loss` | 加权后的 holo 口袋窗口接触亏空均方值（`holo_weight * holo_unscaled`） |
| `holo_unscaled` | 未加权的窗口接触亏空均方值 |
| `hinge_prior` | 可变铰链位点的野生型保持先验项 |
| `apo_max_violation` | 各 apo 开态层中的最大归一化超限量（全部不超上限时为 `0`） |
| `holo_max_violation` | 各 holo 窗口中的最大归一化亏空量（`max_deficit / holo_tau`，全部达标时为 `0`） |
| `maximum_violation` | `max(apo_max_violation, holo_max_violation)` |

### 衔接外部 AF3、LASErMPNN 与筛选

Hallucination Lab 不内置结构预测包装脚本、逆折叠流水线或自动筛选器。从 `summary.json` 或 `commits/` 提取候选序列后，外部衔接顺序如下：

1. **预测三维 `apo` 与 `holo` 结构**：使用官方 [AlphaFold 3](https://github.com/google-deepmind/alphafold3)（含 Diffusion 与 Confidence 模块）。无额外 MSA 预测时将 `unpairedMsa`、`pairedMsa` 设为空且 `templates = []`；仅在 `holo` 输入中加入配体（如 `ccdCodes: ["HCY"]` 或 SMILES / user CCD）。
2. **筛选成对骨架并准备 LASErMPNN 输入**：确认预测结构两瓣完整、呈现开闭差异且配体位于裂隙后，导出 `apo`（仅蛋白）与 `holo`（蛋白 + **已质子化补氢**并带 CONECT 记录的配体）PDB 文件，通过 B 因子列（`1.0` 固定、`0.0` 可设计）设定核心保护或全可变掩码。
3. **运行双态逆折叠**：使用外部 [LASErMPNN](https://github.com/polizzilab/LASErMPNN) 的 `run_inference_tied.py` 传入两份 PDB 并加 `--fix_beta`，实现两态等权时须显式指定 `--tied_probability_interpolation_lambda 0.5`（脚本默认值为 `0.0`），随后按完整序列去重。
4. **两阶段 AF3 筛选与复核**：先在无额外 MSA 条件下初筛并做多种子复现，再在关闭模板、提供同源 MSA（query 与候选序列一致）的条件下对照开闭与姿势一致性，经人工结构检查后进入实验验证。

## 7. 外部工具、结构来源与许可

SBP 流程涉及的外部软件与公开结构需另行获取并遵守各自条款：

| 资源 | 在流程中的作用 | 官方来源 | 许可与条款 |
|---|---|---|---|
| AlphaFold 3 | 完整三维结构预测与两阶段筛选 | [google-deepmind/alphafold3](https://github.com/google-deepmind/alphafold3) · [论文](https://doi.org/10.1038/s41586-024-07487-w) | 代码 Apache-2.0；模型权重与输出另行受限 |
| LASErMPNN | 小分子感知的双态耦合逆折叠 | [polizzilab/LASErMPNN](https://github.com/polizzilab/LASErMPNN) · [论文](https://doi.org/10.1038/s41586-026-10670-w) | MIT 许可 |
| RCSB PDB `1URP` | 大肠杆菌 RbsB 开放态参考晶体 | [rcsb.org/structure/1URP](https://www.rcsb.org/structure/1URP) | PDB 公开归档（CC0 1.0） |
| RCSB PDB `2DRI` | 大肠杆菌 RbsB 闭合态参考晶体 | [rcsb.org/structure/2DRI](https://www.rcsb.org/structure/2DRI) | PDB 公开归档（CC0 1.0） |
| RCSB CCD `HCY` | 皮质醇配体标准化学定义 | [rcsb.org/ligand/HCY](https://www.rcsb.org/ligand/HCY) | PDB 公开归档（CC0 1.0） |

本仓库署名与第三方声明见 [NOTICE](../NOTICE) 与 [CITATION.cff](../CITATION.cff)。
