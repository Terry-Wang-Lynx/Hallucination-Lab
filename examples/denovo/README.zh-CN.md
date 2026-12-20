# De novo Design

[示例索引](../README.zh-CN.md) · [项目主页](../../README.zh-CN.md) · [English](README.md)

De novo Design 按指定长度从头设计单链蛋白，或对已有单链执行整体或局部重设计，支持可选螺旋偏好。内置示例（`monomer_100`）从头设计一条 100 残基单链，默认不使用模板或额外同源 MSA。多链组装见 [Multi-chain Design](../multichain/README.zh-CN.md)，小分子结合见 [Ligand Binder Design](../ligand_binder/README.zh-CN.md) 或 [Pocket Design](../pocket/README.zh-CN.md)。

[快速开始](#快速开始) · [默认配置](#默认配置) · [替换为自己的输入](#替换为自己的输入) · [损失函数与可调默认值](#损失函数与可调默认值) · [输出说明](#输出说明) · [参考资料](#参考资料)

## 快速开始

完成[安装](../../docs/getting-started.md#prerequisites)后，设置本地 `af3.bin` 路径，依次执行 CPU 预检、GPU 运行和导出：

```bash
AF3_WEIGHTS="/path/to/af3.bin"
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# 1. CPU 预检（确认 request_status="DONE" 且 payload.ok=true）
hallucination-lab-denovo check --operation run --weights "$AF3_WEIGHTS"

# 2. GPU 运行（100 残基单链，100 步，balanced_cuda）
hallucination-lab-denovo run --weights "$AF3_WEIGHTS" --output ./runs/denovo_s0

# 3. 确认完成（run_status="COMPLETED"）并导出
hallucination-lab-denovo status --run-dir ./runs/denovo_s0
hallucination-lab-denovo export --run-dir ./runs/denovo_s0 --output ./exports/denovo_s0 --format markdown
```

每次运行或导出请使用新的 `--output` 目录。常用扩展命令（在仓库根目录运行）：

```bash
# 使用同目录静态 TOML 配置运行
hallucination-lab-denovo run --config examples/denovo/monomer_100.toml --weights "$AF3_WEIGHTS" --output ./runs/denovo_toml

# 在 GPU 上评估指定候选序列（仅重设计已有序列时使用 --wt）
hallucination-lab-denovo score --weights "$AF3_WEIGHTS" --var-seq "denovo=REPLACE_WITH_100AA_SEQUENCE"

# 可选螺旋偏好：正值鼓励螺旋、负值抑制螺旋，或按连续区间设置
hallucination-lab-denovo run --weights "$AF3_WEIGHTS" --set 'loss.params.helix_bias=0.5' --output ./runs/denovo_helix_pos
hallucination-lab-denovo run --weights "$AF3_WEIGHTS" --set 'loss.params.helix_bias=-0.5' --output ./runs/denovo_helix_neg
hallucination-lab-denovo run --weights "$AF3_WEIGHTS" \
  --set 'loss.params.helix_bias_regions=[{chain_id="A", start_1based=15, end_1based=45, bias=0.5}]' \
  --output ./runs/denovo_helix_local

# 切换计算版本（native | balanced_jax | balanced_cuda | fast）或多种子批量运行
hallucination-lab-denovo run --weights "$AF3_WEIGHTS" --implementation native --output ./runs/denovo_native
hallucination-lab-denovo batch --seeds 0,1,2 --weights "$AF3_WEIGHTS" --output ./runs/denovo_batch
```

快照续跑与批量续跑沿用核心流程（见 [API 与命令行](../../docs/api-and-cli.md#snapshots-resume-control-and-export)、[单卡批量运行](../../docs/batch-runtime.md)）。

## 默认配置

| 项目 | 内置预设（`monomer_100`） |
| --- | --- |
| 蛋白链 | 链 `A`：100 aa，从头设计（`var_id = "denovo"`，仅查询序列 `num_msa = 2`，无模板） |
| 初始化 | `init_mode = "random"`、`init_std = 0.02`、`root_seed = 0`、`feature_seed = 101`、`token_buckets = [128]` |
| 日程与优化器 | `colabdesign_3stage`（`40` soft + `40` temp + `20` hard = 100 步，`recycle_count = 1`），`Adam`（`learning_rate = 0.1`） |
| 计算版本 | 默认 `balanced_cuda`；支持 `native`、`balanced_jax`、`balanced_cuda` 和 `fast` |

[`monomer_100.toml`](monomer_100.toml) 与内置预设一致，可复制编辑后传给 `--config`，或用核心命令运行（`hallucination-lab run --config examples/denovo/monomer_100.toml --loss-impl hallucination_lab.applications.denovo.loss:build_denovo_loss ...`）。用 `hallucination-lab-denovo show-config` 查看完整 JSON 配置。

## 替换为自己的输入

用 `hallucination_lab.applications.denovo` 可在 Python 中自定义设计任务。下面两个示例彼此独立，将 `/path/to/af3.bin` 替换为本地权重路径即可运行，局部重设计示例另外需要填入自己的序列。

### 从头设计单链蛋白

```python
from hallucination_lab.applications import denovo

cfg_denovo = denovo.build_denovo_config(
    preset=None,
    length=120,
    fixed_residues_1based={10: "C", 25: "H"},  # 可选
    helix_bias_regions=[{"chain_id": "A", "start_1based": 15, "end_1based": 45, "bias": 0.5}],
    weights_path="/path/to/af3.bin",
)

denovo.check(target_operation="run", config=cfg_denovo)
denovo.run(output_dir="./runs/denovo_120", config=cfg_denovo)
denovo.export(run_dir="./runs/denovo_120", output_dir="./exports/denovo_120", format="markdown")
```

### 局部重设计已有序列

```python
from hallucination_lab.applications import denovo

cfg_redesign = denovo.build_denovo_config(
    preset=None,
    sequence="REPLACE_WITH_EXISTING_SEQUENCE",
    editable_residues_1based=[12, 13, 14, 15, 30, 31, 32],  # 省略则整链重设计
    # unpaired_msa_path="/path/to/query.a3m",               # 可选；同时支持 paired_msa_path 与 templates
    init_mode="wt_noisy",
    weights_path="/path/to/af3.bin",
)

denovo.check(target_operation="run", config=cfg_redesign)
denovo.run(output_dir="./runs/denovo_redesign", config=cfg_redesign)
denovo.export(run_dir="./runs/denovo_redesign", output_dir="./exports/denovo_redesign", format="markdown")
```

传入 `sequence` 时，可用 `fixed_residues_1based`（`[pos, ...]` 或 `{pos: aa}`）固定位点，或用 `editable_residues_1based` 指定可编辑位点。命令行微调可用可重复 `--set`（如 `--set 'run.root_seed=7' --set 'schedule.learning_rate=0.05'`，字段见[配置参数参考](../../docs/parameter-reference.md)），自定义 Loss/优化器见 `--loss-impl` 与 `--optimizer-impl`。

## 损失函数与可调默认值

`DenovoDesignLoss`（`hallucination_lab.applications.denovo.design_loss`）最小化 `F = 0.80 * intra_contact + 0.20 * intra_entropy`（越低越好），并支持可选独立螺旋偏好项：

| 损失项 | 默认权重 | 关键可调默认值 | 含义 |
| --- | ---: | --- | --- |
| `intra_contact` | `0.80` | `intra_cutoff_A = 14.0`，`intra_top_k = 2`，`intra_seqsep = 9` | 长程链内（`\|i - j\| >= intra_seqsep`）接触 NLL（`-log(P + 1e-8) / ln(64)`，按 AF3 distogram 分箱下边界）；每残基取最佳 `intra_top_k` 个有效接触求均值 |
| `intra_entropy` | `0.20` | — | 全部有效长程残基对的平均归一化香农熵（`/ ln(64)`） |
| `helix_bias` / `helix_bias_regions` | `0.0`（关闭） | `helix_cutoff_A = 6.0` | 可选独立附加项 `-bias * mean(P)`（同链同区间 `(i, i+3)` 距离 `< 6.0 Å`）；正值鼓励螺旋、负值抑制螺旋、`0` 不改变 `base_loss` |

`helix_bias_regions` 每项支持 `chain_id`（可选）、1-based 闭区间 `start_1based` / `end_1based`（`end - start >= 3`；同时省略覆盖整链）及 `bias`。负值抑制螺旋但不承诺特定 β 片层。比较不同偏好权重时请同时对照 `base_loss`，候选序列需结合多种子与独立 3D 结构预测复核。

## 输出说明

执行 `export --format markdown` 后，先查看 `./exports/denovo_s0/report.md`：

- `summary.json`：运行状态，以及 `final`（最后完成步）和 `best`（可比较离散步中评估分最低一步，同分取最早）的序列与评分。
- `history.json`：逐步记录，含 `base_loss`、`folding`、`intra_contact`、`intra_entropy`、`intra_contact_nll`、按链分项（`folding:A`、`intra_contact:A`、`intra_entropy:A`）与 `helix_bias_loss`（启用时另含 `helix_contact_prob` 或分区间指标）。
- `resolved_config.json` 与 `distograms/`：生效配置与距离分布数组；实际执行后端与 JAX 回退见 `runs/denovo_s0/revisions/manifest_*.json` 及 `report.md`。

## 参考资料

- [ColabDesign](https://github.com/sokrypton/ColabDesign/blob/main/colabdesign/af/loss.py#L283-L309) 与 [BindCraft](https://github.com/martinpacesa/BindCraft/blob/main/functions/colabdesign_utils.py#L352-L376) — 距离分布接触、熵与螺旋偏好损失约定。
