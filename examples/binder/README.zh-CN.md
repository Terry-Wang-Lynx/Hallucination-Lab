# Protein Binder Design

[示例](../README.zh-CN.md) · [项目主页](../../README.zh-CN.md) · [English](README.md)

Protein Binder Design 在单链或多链靶蛋白保持固定的前提下，从头设计蛋白结合剂，或对已有结合剂进行整体或局部重设计。输入直接接受普通蛋白序列，无需任何 CDR 或抗体标注。内置示例针对固定鸡蛋清溶菌酶（HEL）从头设计一条 80 残基的结合链。

**推荐工具**　蛋白结合剂设计可参考专门流程 [BindCraft2](https://www.pacesalab.com/bindcraft)。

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
hallucination-lab-binder check --operation run --weights "$AF3_WEIGHTS"

# 2. GPU 运行（默认 100 步，balanced_cuda）
hallucination-lab-binder run --weights "$AF3_WEIGHTS" --output ./runs/binder_s0

# 3. 确认完成（run_status="COMPLETED"）并导出
hallucination-lab-binder status --run-dir ./runs/binder_s0
hallucination-lab-binder export --run-dir ./runs/binder_s0 --output ./exports/binder_s0 --format markdown
```

每次重新运行或导出请使用新的 `--output` 目录。常用扩展命令：

```bash
# 在 GPU 上评分指定候选序列（从头设计预设无野生型起点；仅在重设计已有结合剂序列时使用 --wt）
hallucination-lab-binder score --weights "$AF3_WEIGHTS" --var-seq "binder=REPLACE_WITH_80AA_SEQUENCE"

# 切换计算版本（native | balanced_jax | balanced_cuda | fast）
hallucination-lab-binder run --weights "$AF3_WEIGHTS" --implementation native --output ./runs/binder_native

# 单卡多种子批量运行
hallucination-lab-binder batch --seeds 0,1,2 --weights "$AF3_WEIGHTS" --output ./runs/binder_batch
```

单任务断点续跑与批量队列续跑沿用核心引擎流程（见[单卡批量运行](../../docs/batch-runtime.md)）。

## 默认配置

| 项目 | 内置预设（`hel_binder`） |
| --- | --- |
| 靶蛋白（固定） | 链 `A`：HEL（129 aa，PDB `6JB8` B 链），附带 64 条固定 MSA（[`hel_fixed64.a3m`](hel_fixed64.a3m)，`num_msa = 64`），热点 `A: [52, 61, 101, 103]` |
| 结合链 | 链 `B`：80 残基从头设计链（`binder = 80`，全部 80 位可编辑） |
| 初始化 | `init_mode = "random"`，`init_std = 0.02`，`root_seed = 0`，`feature_seed = 101` |
| 日程与优化器 | `colabdesign_3stage`（`40` soft + `40` temp + `20` hard = 100 步，`recycle_count = 1`），`Adam`（`learning_rate = 0.1`） |
| 计算版本 | 默认 `balanced_cuda`；支持 `native`、`balanced_jax`、`balanced_cuda`、`fast` |

同目录静态配置 [`hel_binder.toml`](hel_binder.toml) 与内置预设一致，可复制修改后传给 `--config`，或用核心命令运行（`hallucination-lab run --config examples/binder/hel_binder.toml --loss-impl hallucination_lab.applications.binder.loss:build_binder_loss ...`）。随时可用 `hallucination-lab-binder show-config` 查看完整 JSON 配置。

## 替换为自己的输入

通过 Python 接口（`hallucination_lab.applications.binder`）可自由切换从头设计、已有结合剂整体/局部重设计，以及单链或多链固定靶蛋白：

```python
from hallucination_lab.applications import binder

# 示例 1：针对单链靶蛋白从头设计指定长度的结合链（热点可选）
cfg_denovo = binder.build_binder_config(
    preset=None,
    target_sequence="REPLACE_WITH_TARGET_SEQUENCE",
    target_unpaired_msa_path="/path/to/target.a3m",  # 可选
    hotspot_residues_1based=[18, 22, 45],            # 可选；省略时 Loss 评价当前预测中的最佳接触位点
    binder_length=70,
    weights_path="/path/to/af3.bin",
)

# 示例 2：针对多链固定靶蛋白，局部重设计已有结合剂
cfg_redesign = binder.build_binder_config(
    preset=None,
    target_chains=[
        {"chain_id": "A", "sequence": "REPLACE_WITH_TARGET_CHAIN_A"},
        {"chain_id": "C", "sequence": "REPLACE_WITH_TARGET_CHAIN_C"},
    ],
    hotspot_residues_1based={"A": [15, 19], "C": [40, 44]},
    binder_sequence="REPLACE_WITH_EXISTING_BINDER_SEQUENCE",
    binder_chain_id="B",
    editable_residues_1based=[10, 11, 12, 13, 14, 15],  # 省略则重设计整条结合链
    init_mode="wt_noisy",                                # 传入 binder_sequence 时的默认初始化方式
    weights_path="/path/to/af3.bin",
)

binder.check(target_operation="run", config=cfg_redesign)
binder.run(output_dir="./runs/binder_redesign", config=cfg_redesign)
binder.export(run_dir="./runs/binder_redesign", output_dir="./exports/binder_redesign", format="markdown")
```

如果只微调默认预设或自定义 TOML 中的少量字段，可直接使用可重复的 `--set` 覆盖（字段见[配置参数参考](../../docs/parameter-reference.md)）：

```bash
hallucination-lab-binder run \
  --weights "$AF3_WEIGHTS" \
  --set 'run.root_seed=7' \
  --set 'loss.params.interface_cutoff_A=12.0' \
  --output ./runs/binder_s7
```

## 损失函数与可调默认值

`BinderDesignLoss`（`hallucination_lab.applications.binder.design_loss`）是独立的无坐标距离分布结合目标（`total = 0.50 * interface_contact + 0.30 * binder_folding + 0.20 * interface_entropy`）：

| 损失项 | 默认权重 | 关键可调默认值 | 含义 |
| --- | ---: | --- | --- |
| `interface_contact` | `0.50` | `interface_cutoff_A = 14.0`，`interface_top_k = 8`，`binder_target_top_k = 2`，`interface_patch_size = 12` | 靶蛋白–结合链界面接触 NLL / `ln(64)`（指定热点时锚定热点；未指定时评价当前预测中最佳的 `interface_patch_size` 个接触位点） |
| `binder_folding` | `0.30` | `intra_cutoff_A = 14.0`，`intra_top_k = 2`，`intra_seqsep = 9` | 结合链内部长程接触 NLL / `ln(64)` |
| `interface_entropy` | `0.20` | — | 活跃靶蛋白–结合链残基对的平均归一化距离分布香农熵 |

上述默认权重、截断距离与 top-k / patch 参数均可在 `[loss.params]` 或 `--set 'loss.params.<key>=...'` 中调整（Python 中权重可直接传给 `build_binder_config(...)`，其余项通过 `overrides` 传入）。优化输出离散序列与距离分布（distogram）预测。

## 输出说明

执行 `export --format markdown` 后，先查看 `./exports/binder_s0/report.md`。同目录还保存结构化文件：

- `summary.json`：运行状态、链与固定区信息，以及 `final` 与 `best` 两条离散序列和评分。
  - `final`：最后一个已完成步骤的序列（默认 40+40+20 日程下为 `commit 100`）。
  - `best`：所有可比较步骤（`0..N`）中离散评估分最低的序列，分数相同时取最早一步。
- `history.json`：逐步优化与评估记录，包含 `interface_contact`、`binder_folding`、`interface_entropy` 及诊断项（`interface_contact_nll`、`binder_folding_nll`、`binder_entropy`）。
- `resolved_config.json` 与 `distograms/`：实际生效配置和导出的距离分布数组。实际执行后端与 JAX 回退记录见 `runs/binder_s0/revisions/manifest_*.json` 及 `report.md`。

## 参考来源

靶蛋白 HEL 序列来自 RCSB PDB [6JB8](https://www.rcsb.org/structure/6JB8) B 链（[Akiba et al., *Scientific Reports*, 2019](https://doi.org/10.1038/s41598-019-50722-y)），对应 UniProt `P00698`。
