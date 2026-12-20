# Ligand Binder Design

[示例索引](../README.zh-CN.md) · [项目主页](../../README.zh-CN.md) · [English](README.md)

Ligand Binder Design 给定一个或多个固定小分子配体（`ccd`、`smiles` 或 `user_ccd`），从头设计或重设计单链或多链结合蛋白，无需预先指定口袋。内置示例（`caffeine_binder_100`）设计一条 100 残基单链结合咖啡因（CCD `CFF`）。在已有骨架上编辑固定口袋位点见 [Pocket Design](../pocket/README.zh-CN.md)，双态变构设计见 [SBP Design](../sbp/README.zh-CN.md)。

[快速开始](#快速开始) · [默认配置](#默认配置) · [替换为自己的输入](#替换为自己的输入) · [损失函数与可调默认值](#损失函数与可调默认值) · [输出说明](#输出说明) · [参考资料](#参考资料)

## 快速开始

完成[安装](../../docs/getting-started.md#prerequisites)后，设置本地 `af3.bin` 路径，依次执行 CPU 预检、GPU 运行和导出：

```bash
AF3_WEIGHTS="/path/to/af3.bin"
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# 1. CPU 预检（确认 request_status="DONE" 且 payload.ok=true）
hallucination-lab-ligand-binder check --operation run --weights "$AF3_WEIGHTS"

# 2. GPU 运行（100 残基单链 + 咖啡因 CFF，100 步，balanced_cuda）
hallucination-lab-ligand-binder run --weights "$AF3_WEIGHTS" --output ./runs/ligand_binder_s0

# 3. 确认完成（run_status="COMPLETED"）并导出
hallucination-lab-ligand-binder status --run-dir ./runs/ligand_binder_s0
hallucination-lab-ligand-binder export --run-dir ./runs/ligand_binder_s0 --output ./exports/ligand_binder_s0 --format markdown
```

每次运行或导出请使用新的 `--output` 目录。常用扩展命令（在仓库根目录运行）：

```bash
# 使用同目录静态 TOML 配置运行
hallucination-lab-ligand-binder run --config examples/ligand_binder/caffeine_binder_100.toml --weights "$AF3_WEIGHTS" --output ./runs/ligand_binder_toml

# 在 GPU 上评估指定候选序列（仅重设计已有序列时使用 --wt）
hallucination-lab-ligand-binder score --weights "$AF3_WEIGHTS" --var-seq "binder=REPLACE_WITH_100AA_SEQUENCE"

# 切换计算版本（native | balanced_jax | balanced_cuda | fast）或多种子批量运行
hallucination-lab-ligand-binder run --weights "$AF3_WEIGHTS" --implementation native --output ./runs/ligand_binder_native
hallucination-lab-ligand-binder batch --seeds 0,1,2 --weights "$AF3_WEIGHTS" --output ./runs/ligand_binder_batch
```

快照续跑与批量续跑沿用核心流程（见 [API 与命令行](../../docs/api-and-cli.md#snapshots-resume-control-and-export)、[单卡批量运行](../../docs/batch-runtime.md)）。

## 默认配置

| 项目 | 内置预设（`caffeine_binder_100`） |
| --- | --- |
| 蛋白链 | 链 `A`：100 aa，从头设计（`var_id = "binder"`，仅查询序列 `num_msa = 2`，无模板） |
| 配体（固定） | 链 `L`：咖啡因（CCD `CFF`，`copy_index = 1`） |
| 候选口袋 | 全蛋白候选，每次前向动态重选最佳 `12` 个残基 |
| 初始化 | `init_mode = "random"`、`init_std = 0.02`、`root_seed = 0`、`feature_seed = 101`、`token_buckets = [128]` |
| 日程与优化器 | `colabdesign_3stage`（`40` soft + `40` temp + `20` hard = 100 步，`recycle_count = 1`），`Adam`（`learning_rate = 0.1`） |
| 计算版本 | 默认 `balanced_cuda`；支持 `native`、`balanced_jax`、`balanced_cuda` 和 `fast` |

[`caffeine_binder_100.toml`](caffeine_binder_100.toml) 与内置预设一致，可复制编辑后传给 `--config`，或用核心命令运行（`hallucination-lab run --config examples/ligand_binder/caffeine_binder_100.toml --loss-impl hallucination_lab.applications.ligand_binder.loss:build_ligand_binder_loss ...`）。用 `hallucination-lab-ligand-binder show-config` 查看完整 JSON 配置。

## 替换为自己的输入

用 `hallucination_lab.applications.ligand_binder` 可在 Python 中自定义配体、口袋或多链复合物。下面两个示例彼此独立，原示例配体可直接运行，只需将 `/path/to/af3.bin` 替换为本地权重路径。

### 单链结合两个配体

```python
from hallucination_lab.applications import ligand_binder

cfg_multi_lig = ligand_binder.build_ligand_binder_config(
    preset=None,
    length=120,
    ligands=[
        {"kind": "smiles", "chain_id": "L", "smiles": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"},
        {"kind": "ccd", "chain_id": "M", "ccd_ids": ["CFF"]},
    ],
    ligand_weights={"L": 1.0, "M": 1.0},  # 可选；默认等权
    ligand_pockets={
        "L": {"residue_ranges_1based": {"A": [[10, 70]]}},
        "M": {"residue_ranges_1based": {"A": [[50, 115]]}},
    },
    weights_path="/path/to/af3.bin",
)

ligand_binder.check(target_operation="run", config=cfg_multi_lig)
ligand_binder.run(output_dir="./runs/ligand_binder_multi", config=cfg_multi_lig)
ligand_binder.export(run_dir="./runs/ligand_binder_multi", output_dir="./exports/ligand_binder_multi", format="markdown")
```

### 两条链共用一个口袋

```python
from hallucination_lab.applications import ligand_binder

cfg_dimer = ligand_binder.build_ligand_binder_config(
    preset=None,
    chain_groups=[{"group_id": "subunit", "chain_ids": ["A", "B"], "length": 80}],
    interactions=[["A", "B"]],  # 蛋白链 >= 2 时必填，且须连通全部蛋白链
    ligand={"kind": "ccd", "chain_id": "L", "ccd_ids": ["CFF"]},
    ligand_pockets={"L": {"chain_ids": ["A", "B"], "shared_chains": True}},
    symmetry={"type": "C2", "units": [["A"], ["B"]], "weight": 0.1},  # 仅约束蛋白链
    weights_path="/path/to/af3.bin",
)

ligand_binder.check(target_operation="run", config=cfg_dimer)
ligand_binder.run(output_dir="./runs/ligand_binder_dimer", config=cfg_dimer)
ligand_binder.export(run_dir="./runs/ligand_binder_dimer", output_dir="./exports/ligand_binder_dimer", format="markdown")
```

每个物理配体副本须分配唯一 `chain_id`。用 `candidate_pocket`（统一默认）或按配体设置的 `ligand_pockets`（`chain_ids`、`residues_1based`、`residue_ranges_1based`、`shared_chains=True`）可限定候选范围，不同配体允许共用蛋白残基。重设计、固定位点/链、MSA/模板、`helix_bias` / `helix_bias_regions` 及多链 `chain_groups` / `interactions` / `C2`–`C4` `symmetry`（仅约束蛋白链；配体可在中心、各亚基或自由分布）沿用 [De novo Design](../denovo/README.zh-CN.md) 与 [Multi-chain Design](../multichain/README.zh-CN.md)。

命令行微调可用可重复 `--set`（完整字段见[配置参数参考](../../docs/parameter-reference.md)）：

```bash
hallucination-lab-ligand-binder run \
  --weights "$AF3_WEIGHTS" \
  --set 'run.root_seed=7' \
  --set 'loss.params.pocket_size=16' \
  --set 'loss.params.helix_bias=0.5' \
  --output ./runs/ligand_binder_s7
```

## 损失函数与可调默认值

`LigandBinderDesignLoss`（`hallucination_lab.applications.ligand_binder.design_loss`）最小化加权基础分（越低越好）：单链默认 `0.40 F + 0.60 B`，多链（`>= 2` 条蛋白链）默认 `0.30 F + 0.20 I + 0.50 B`。

| 分组 | 默认权重 | 关键可调默认值 | 含义 |
| --- | ---: | --- | --- |
| `folding`（`F`） | `0.40`（单链）/ `0.30`（多链） | `intra_contact_weight = 0.80`，`intra_entropy_weight = 0.20`，`intra_cutoff_A = 14.0`，`intra_top_k = 2`，`intra_seqsep = 9` | 逐链计算长程链内接触 NLL / `ln(64)` 与链内熵，再跨链等权平均 |
| `assembly`（`I`） | `0.0`（单链）/ `0.20`（多链） | `inter_contact_weight = 5.0`，`interface_entropy_weight = 2.0`，`inter_cutoff_A = 14.0`，`inter_top_k = 2`，`inter_patch_size = 12`，`interaction_weights = None` | 仅对指定无向互作边按归一化 `5:2` 组合双向界面接触与界面熵 |
| `ligand_binding`（`B`） | `0.60`（单链）/ `0.50`（多链） | `pocket_contact_weight = 0.45`，`ligand_coverage_weight = 0.35`，`pocket_entropy_weight = 0.20`，`clash_cutoff_A = 2.3125`，`contact_cutoff_A = 8.0`，`pocket_top_k = 3`，`pocket_size = 12`，`ligand_top_k = 2`，`ligand_weights = None` | 逐物理配体独立计算后按权重归一化平均（无最差配体惩罚） |
| `helix_bias` / `symmetry` | 关闭 | `helix_cutoff_A = 6.0`；`symmetry = {type, units, weight}` | 独立加至 `base_loss` 的可选附加项（`symmetry` 仅约束蛋白链） |

每次前向动态重选候选口袋，接触区间按下边界取 `[2.3125, 8) Å`（`-log(P + 1e-8) / ln(64)`）：每个候选残基先取最佳 `3` 个配体重原子接触均值，再选最佳 `12` 个残基（若对 `m` 条链设 `shared_chains = True`，每链至多选 `ceil(pocket_size / m)` 个，先按链平均再等权平均；索引不求导，入选值保留梯度）。`ligand_coverage` 对每重原子在入选并集中取最佳 `2` 个残基求均值，`pocket_entropy` 为入选并集与配体有效交叉对的归一化香农熵。

比较不同螺旋偏好或对称权重时请同时对照 `base_loss`。优化输出离散序列与距离分布，候选复合物需结合多种子与独立 3D 结构预测复核折叠、口袋连续性、配体位置、碰撞与多链组装；预测结构不能作为实验亲和力证据。

## 输出说明

执行 `export --format markdown` 后，先查看 `./exports/ligand_binder_s0/report.md`：

- `summary.json`：运行状态，以及 `final`（最后完成步）和 `best`（可比较离散步中评估分最低一步，同分取最早），每组含该步完整链组与分项评分。
- `history.json`：逐步 `base_loss`、`folding`（`folding:<cid>`）、多链 `assembly`（`assembly:<label>`）、`ligand_binding`、`pocket_contact`、`ligand_coverage`、`pocket_entropy`、逐配体指标（`ligand_binding:<lcid>`、`selected_pocket_size:<lcid>` 等）及启用时的 `helix_bias_loss` / `symmetry`。
- `resolved_config.json` 与 `distograms/`：生效配置与距离分布数组；实际执行后端与 JAX 回退见 `runs/ligand_binder_s0/revisions/manifest_*.json` 及 `report.md`。

## 参考资料

- 咖啡因配体化学定义来自 RCSB CCD [CFF](https://www.rcsb.org/ligand/CFF)。
- [Pocket Design](../pocket/README.zh-CN.md)、[ColabDesign](https://github.com/sokrypton/ColabDesign/blob/main/colabdesign/af/loss.py#L283-L309) 与 [BindCraft](https://github.com/martinpacesa/BindCraft/blob/main/functions/colabdesign_utils.py#L352-L376) — 距离分布口袋、接触、熵与螺旋偏好损失约定。
