# Pocket Design

[示例](../README.zh-CN.md) · [项目主页](../../README.zh-CN.md) · [English](README.md)

Pocket Design 在已有的单链或多链蛋白骨架上改造原有结合口袋，或在起初不含配体的骨架上设计新口袋，支持一个或多个给定小分子配体（`ccd`、`smiles` 或 `user_ccd`），参考结构为可选项。内置示例以结合皮质醇（`HCY`）的 NTF2 折叠骨架（`8UQF`）为起点，重设计 18 个口袋位点。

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
hallucination-lab-pocket check --operation run --weights "$AF3_WEIGHTS"

# 2. GPU 运行（默认 100 步，balanced_cuda）
hallucination-lab-pocket run --weights "$AF3_WEIGHTS" --output ./runs/pocket_s0

# 3. 确认完成（run_status="COMPLETED"）并导出
hallucination-lab-pocket status --run-dir ./runs/pocket_s0
hallucination-lab-pocket export --run-dir ./runs/pocket_s0 --output ./exports/pocket_s0 --format markdown
```

每次重新运行或导出请使用新的 `--output` 目录。常用扩展命令：

```bash
# 在 GPU 上评分 8UQF 野生型口袋基线，不创建运行目录
hallucination-lab-pocket score --wt --weights "$AF3_WEIGHTS"

# 切换计算版本（native | balanced_jax | balanced_cuda | fast）
hallucination-lab-pocket run --weights "$AF3_WEIGHTS" --implementation native --output ./runs/pocket_native

# 单卡多种子批量运行
hallucination-lab-pocket batch --seeds 0,1,2 --weights "$AF3_WEIGHTS" --output ./runs/pocket_batch
```

单任务断点续跑与批量队列续跑沿用核心引擎流程（见[单卡批量运行](../../docs/batch-runtime.md)）。

## 默认配置

| 项目 | 内置预设（`ntf2_cortisol`） |
| --- | --- |
| 蛋白骨架 | 链 `A`：NTF2 折叠蛋白 `hcy129_mpnn5`（135 aa，PDB `8UQF` A 链，`num_msa = 2`） |
| 配体（固定） | 链 `C`：皮质醇（CCD `HCY`） |
| 可编辑区域 | 18 个口袋残基（1-based：`20, 21, 24, 56, 59, 60, 63, 68, 70, 94, 96, 105, 107, 109, 111, 125, 127, 129`）；其余 117 个骨架残基固定 |
| 骨架参考 | 取自 `8UQF` 的 1,102 对固定骨架 Cβ–Cβ（Gly 为 Cα）距离区间（`scaffold_weight = 0.25`） |
| 初始化 | `init_mode = "random"`，`init_std = 0.02`，`root_seed = 0`，`feature_seed = 101`，`token_buckets = [192]` |
| 日程与优化器 | `colabdesign_3stage`（`40` soft + `40` temp + `20` hard = 100 步，`recycle_count = 1`），`Adam`（`learning_rate = 0.1`） |
| 计算版本 | 默认 `balanced_cuda`；支持 `native`、`balanced_jax`、`balanced_cuda`、`fast` |

同目录静态配置 [`ntf2_cortisol.toml`](ntf2_cortisol.toml) 与内置预设一致，可复制修改后传给 `--config`，或用核心命令运行（`hallucination-lab run --config examples/pocket/ntf2_cortisol.toml --loss-impl hallucination_lab.applications.pocket.loss:build_pocket_loss ...`）。随时可用 `hallucination-lab-pocket show-config` 查看完整 JSON 配置。

## 替换为自己的输入

通过 Python 接口（`hallucination_lab.applications.pocket`）可更换配体、在无参考结构的骨架上设计新口袋，或配置多链口袋与多配体：

```python
from hallucination_lab.applications import pocket

# 示例 1：在已有蛋白骨架上无参考结构设计新口袋（使用 SMILES 配体）
cfg_new_pocket = pocket.build_pocket_config(
    preset=None,
    sequence="REPLACE_WITH_YOUR_SCAFFOLD_SEQUENCE",
    pocket_residues_1based=[15, 18, 22, 45, 48, 72, 75, 90],
    ligand={"kind": "smiles", "chain_id": "C", "smiles": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"},
    weights_path="/path/to/af3.bin",
)

# 示例 2：多链口袋 + 多配体 + 可选 mmCIF/PDB 骨架参考结构
cfg_multi = pocket.build_pocket_config(
    preset=None,
    protein_chains=[
        {"chain_id": "A", "sequence": "REPLACE_WITH_CHAIN_A"},
        {"chain_id": "B", "sequence": "REPLACE_WITH_CHAIN_B"},
    ],
    pocket_residues_1based={"A": [12, 16, 40], "B": [25, 29, 52]},
    ligands=[
        {"kind": "ccd", "chain_id": "C", "ccd_ids": ["HCY"]},
        {"kind": "smiles", "chain_id": "D", "smiles": "CCO"},
    ],
    ligand_pocket_map={"C": {"A": [12, 16], "B": [25]}, "D": {"A": [40], "B": [29, 52]}},  # 可选
    reference_structure="/path/to/scaffold.cif",  # 可选（.cif/.mmcif/.pdb）；省略则不启用骨架参考项
    weights_path="/path/to/af3.bin",
)

pocket.check(target_operation="run", config=cfg_new_pocket)
pocket.run(output_dir="./runs/pocket_new", config=cfg_new_pocket)
pocket.export(run_dir="./runs/pocket_new", output_dir="./exports/pocket_new", format="markdown")
```

配体支持 `ccd`（`ccd_ids`）、`smiles`（`smiles`）与 `user_ccd`（`ccd_ids` 配合 `user_ccd_mmcif` 或 `user_ccd_path`）。多模型文件使用首个模型。如要在内置预设中关闭骨架参考项，可在 Python 中传 `use_reference_scaffold=False`，或在命令行传 `--set 'loss.params.scaffold_weight=0.0'`。

## 损失函数与可调默认值

`PocketDesignLoss`（`hallucination_lab.applications.pocket.design_loss`）组合三项按配体平均的距离分布指标（`pocket_contact`、`ligand_coverage`、`pocket_entropy`）与一项仅计算一次的骨架参考项（`scaffold_preservation`）（`total = 0.45 * pocket_contact + 0.35 * ligand_coverage + 0.20 * pocket_entropy + 0.25 * scaffold_preservation`）：

| 损失项 | 默认权重 | 关键可调默认值 | 含义 |
| --- | ---: | --- | --- |
| `pocket_contact` | `0.45` | `clash_cutoff_A = 2.3125`，`contact_cutoff_A = 8.0`，`pocket_top_k = 3` | 口袋残基到配体原子的 top-k 接触 NLL / `ln(64)`，按 distogram bin 下边界筛选（`clash_cutoff_A <= 下边界 < contact_cutoff_A`，默认选 bin 1–19） |
| `ligand_coverage` | `0.35` | `clash_cutoff_A = 2.3125`，`contact_cutoff_A = 8.0`，`ligand_top_k = 2` | 配体原子到口袋残基的 top-k 接触 NLL / `ln(64)`，按 distogram bin 下边界筛选（`clash_cutoff_A <= 下边界 < contact_cutoff_A`，默认选 bin 1–19） |
| `pocket_entropy` | `0.20` | — | 口袋–配体残基/原子对的平均归一化距离分布香农熵 |
| `scaffold_preservation` | `0.25`（无参考时 `0.0`） | `reference_structure` / `reference_scaffold_pairs` | 固定骨架参考距离分布交叉熵 / `ln(64)`（Cβ，Gly 用 Cα；缺失位点跳过；无参考时为 `0`） |

上述默认权重、距离阈值与 top-k 参数均可在 `[loss.params]`、`--set 'loss.params.<key>=...'` 或 `build_pocket_config(...)` 中调整。优化输出离散序列与距离分布（distogram）预测。

## 输出说明

执行 `export --format markdown` 后，先查看 `./exports/pocket_s0/report.md`。同目录还保存结构化文件：

- `summary.json`：运行状态、链与配体对应关系，以及 `final` 与 `best` 两条离散序列和评分。
  - `final`：最后一个已完成步骤的序列（默认 40+40+20 日程下为 `commit 100`）。
  - `best`：所有可比较步骤（`0..N`）中离散评估分最低的序列，分数相同时取最早一步。
- `history.json`：逐步优化与评估记录，包含 `pocket_contact`、`ligand_coverage`、`pocket_entropy`、`scaffold_preservation` 及未归一化诊断项（`pocket_contact_nll`、`ligand_coverage_nll`、`scaffold_nll`）。
- `resolved_config.json` 与 `distograms/`：实际生效配置和导出的距离分布数组。实际执行后端与 JAX 回退记录见 `runs/pocket_s0/revisions/manifest_*.json` 及 `report.md`。

## 参考来源

NTF2 折叠皮质醇结合骨架（`hcy129_mpnn5`）与结合皮质醇的复合物来自 RCSB PDB [8UQF](https://www.rcsb.org/structure/8UQF)（[Lee et al., *Nature Communications*, 2026](https://doi.org/10.1038/s41467-026-70953-8)）；皮质醇配体化学定义来自 RCSB CCD [HCY](https://www.rcsb.org/ligand/HCY)。
