# VHH CDR Redesign

[示例](../README.zh-CN.md) · [项目主页](../../README.zh-CN.md) · [English](README.md)

VHH CDR Redesign 在已有纳米抗体（VHH）上重设计选定的 CDR 位点，框架区、未选中的 CDR 以及单链或多链靶蛋白保持不变。内置示例以鸡蛋清溶菌酶（HEL）为靶点、D3-L11 为 VHH 骨架，无需手写配置文件即可运行。

**推荐工具**　[BindCraft2](https://www.pacesalab.com/bindcraft) 支持 VHH 设计；[Germinal](https://github.com/SantiagoMille/germinal) 适合针对指定表位的抗体设计。

[快速开始](#快速开始) · [默认配置](#默认配置) · [替换为自己的输入](#替换为自己的输入) · [损失函数与可调默认值](#损失函数与可调默认值) · [输出说明](#输出说明) · [参考来源](#参考来源)

## 快速开始

环境安装见[安装指南](../../docs/getting-started.md#prerequisites)。在当前 Bash 会话中设置一次本地 `af3.bin` 权重路径，并关闭 JAX 显存预占：

```bash
AF3_WEIGHTS="/path/to/af3.bin"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
```

依次执行 CPU 预检、GPU 运行和结果导出：

```bash
# 1. CPU 预检（确认 request_status="DONE" 且 payload.ok=true）
hallucination-lab-vhh check --operation run --weights "$AF3_WEIGHTS"

# 2. GPU 运行（默认 100 步，balanced_cuda）
hallucination-lab-vhh run --weights "$AF3_WEIGHTS" --output ./runs/vhh_s0

# 3. 确认完成（run_status="COMPLETED"）并导出
hallucination-lab-vhh status --run-dir ./runs/vhh_s0
hallucination-lab-vhh export --run-dir ./runs/vhh_s0 --output ./exports/vhh_s0 --format markdown
```

每次重新运行或导出请使用新的 `--output` 目录。常用扩展命令：

```bash
# 在 GPU 上评分 D3-L11 野生型基线，不创建运行目录
hallucination-lab-vhh score --wt --weights "$AF3_WEIGHTS"

# 切换计算版本（native | balanced_jax | balanced_cuda | fast）
hallucination-lab-vhh run --weights "$AF3_WEIGHTS" --implementation native --output ./runs/vhh_native

# 单卡多种子批量运行
hallucination-lab-vhh batch --seeds 0,1,2 --weights "$AF3_WEIGHTS" --output ./runs/vhh_batch
```

单任务断点续跑与批量队列续跑沿用核心引擎流程（见[单卡批量运行](../../docs/batch-runtime.md)）。

## 默认配置

| 项目 | 内置预设（`hel_d3l11`） |
| --- | --- |
| 靶蛋白（固定） | 链 `A`：HEL（129 aa，PDB `6JB8` B 链），附带 64 条固定 MSA（[`hel_fixed64.a3m`](hel_fixed64.a3m)，`num_msa = 64`），热点 `A: [52, 61, 101, 103]` |
| VHH | 链 `B`：D3-L11 可变区（127 aa，PDB `6JB8` A 链第 1–127 位） |
| 可编辑区域 | IMGT CDR1（`26–33`）、CDR2（`51–58`）、CDR3（`97–116`），共 36 个残基（`vhh_cdr`）；其余 91 个框架残基保持固定 |
| 初始化 | `init_mode = "random"`，`init_std = 0.02`，`root_seed = 0`，`feature_seed = 101` |
| 日程与优化器 | `colabdesign_3stage`（`40` soft + `40` temp + `20` hard = 100 步，`recycle_count = 1`），`Adam`（`learning_rate = 0.1`） |
| 计算版本 | 默认 `balanced_cuda`；支持 `native`、`balanced_jax`、`balanced_cuda`、`fast` |

同目录静态配置 [`hel_d3l11.toml`](hel_d3l11.toml) 与内置预设一致，可复制修改后传给 `--config`，或用核心命令运行（`hallucination-lab run --config examples/vhh/hel_d3l11.toml --loss-impl hallucination_lab.applications.vhh.loss:build_vhh_loss ...`）。随时可用 `hallucination-lab-vhh show-config` 查看完整 JSON 配置。

## 替换为自己的输入

通过 Python 接口（`hallucination_lab.applications.vhh`）可替换为自定义靶蛋白、VHH 序列、CDR 区间或只编辑部分 CDR。声明 CDR 之外的框架残基始终锁定，配置校验会拒绝修改框架位点。

```python
from hallucination_lab.applications import vhh

# 示例 1：沿用内置 HEL + D3-L11，仅重设计 CDR3，从野生型加小扰动起步
cfg_cdr3 = vhh.build_vhh_config(
    editable_cdrs=["CDR3"],
    init_mode="wt_noisy",
    weights_path="/path/to/af3.bin",
)

# 示例 2：自定义多链靶蛋白 + 自定义 VHH（运行前替换为真实序列与位点）
cfg_custom = vhh.build_vhh_config(
    preset=None,
    target_chains=[
        {"chain_id": "A", "sequence": "REPLACE_WITH_TARGET_CHAIN_A", "unpaired_msa_path": "/path/to/target_a.a3m"},
        {"chain_id": "C", "sequence": "REPLACE_WITH_TARGET_CHAIN_C"},
    ],
    hotspot_residues_1based={"A": [30, 35, 42]},  # 可选；省略或设 None 则覆盖全部靶链残基
    vhh_sequence="REPLACE_WITH_YOUR_VHH_SEQUENCE",
    vhh_chain_id="B",
    cdr_spans_1based={"CDR1": [26, 33], "CDR2": [51, 58], "CDR3": [97, 110]},
    editable_cdrs=["CDR1", "CDR2", "CDR3"],
    weights_path="/path/to/af3.bin",
)

vhh.check(target_operation="run", config=cfg_custom)
vhh.run(output_dir="./runs/vhh_custom", config=cfg_custom)
vhh.export(run_dir="./runs/vhh_custom", output_dir="./exports/vhh_custom", format="markdown")
```

如果只微调默认预设或自定义 TOML 中的少量字段，可直接使用可重复的 `--set` 覆盖（字段见[配置参数参考](../../docs/parameter-reference.md)）：

```bash
hallucination-lab-vhh run \
  --weights "$AF3_WEIGHTS" \
  --set 'run.root_seed=7' \
  --set 'loss.params.cdr_localization_weight=0.4' \
  --output ./runs/vhh_s7
```

## 损失函数与可调默认值

`VhhDesignLoss`（`hallucination_lab.applications.vhh.hdc_loss`）组合三项无坐标 HDC 距离分布目标（`total = 0.50 * patch_contact + 0.30 * cdr_localization + 0.20 * intra_consistency`，各 NLL 项均除以 `ln(64)` 归一化）：

| 损失项 | 默认权重 | 关键可调默认值 | 含义 |
| --- | ---: | --- | --- |
| `patch_contact` | `0.50` | `hotspot_cutoff_A = 20.0`，`hotspot_top_k = 10` | 靶点热点（未指定时为全靶链）到 VHH CDR 的 top-k 接触 NLL / `ln(64)` |
| `cdr_localization` | `0.30` | `framework_cutoff_A = 20.0`，`framework_top_k = 10`，`framework_margin = 1.0` | 框架避免接触惩罚 `relu(margin - framework_contact_nll)` / `ln(64)` |
| `intra_consistency` | `0.20` | `intra_cutoff_A = 14.0`，`intra_top_k = 2`，`intra_seqsep = 9` | VHH 链内长程接触 NLL / `ln(64)` |

上述默认权重、截断距离、top-k 和 margin 均可在 `[loss.params]` 或 `--set 'loss.params.<key>=...'` 中调整（Python 中权重可直接传给 `build_vhh_config(...)`，其余项通过 `overrides` 传入）。优化输出离散序列与距离分布（distogram）预测。

## 输出说明

执行 `export --format markdown` 后，先查看 `./exports/vhh_s0/report.md`。同目录还保存结构化文件：

- `summary.json`：运行状态、链与固定区信息，以及 `final` 与 `best` 两条离散序列和评分。
  - `final`：最后一个已完成步骤的序列（默认 40+40+20 日程下为 `commit 100`）。
  - `best`：所有可比较步骤（`0..N`）中离散评估分最低的序列，分数相同时取最早一步。
- `history.json`：逐步优化与评估记录，包含 `patch_contact`、`cdr_localization`、`intra_consistency` 及未归一化诊断项（`hotspot_cdr_nll`、`framework_contact_nll`、`framework_avoid_nll`、`intra_nll`）。
- `resolved_config.json` 与 `distograms/`：实际生效配置和导出的距离分布数组。实际执行后端与 JAX 回退记录见 `runs/vhh_s0/revisions/manifest_*.json` 及 `report.md`。

## 参考来源

复合物与序列来自 RCSB PDB [6JB8](https://www.rcsb.org/structure/6JB8)（[Akiba et al., *Scientific Reports*, 2019](https://doi.org/10.1038/s41598-019-50722-y)）；HEL 对应 UniProt `P00698`。
