# Multi-chain Design

[示例索引](../README.zh-CN.md) · [项目主页](../../README.zh-CN.md) · [English](README.md)

用 Multi-chain Design 可以从头设计多链蛋白复合物，也可以只修改已有复合物中的部分链或位点。内置示例是 A₂B₂ 四聚体，每条链长 64 个残基。

**推荐工具**：[ColabDesign](https://github.com/sokrypton/ColabDesign)、[AlphaDesign](https://pubmed.ncbi.nlm.nih.gov/40527958/)。

[快速开始](#快速开始) · [默认配置](#默认配置) · [替换为自己的输入](#替换为自己的输入) · [损失函数与可调默认值](#损失函数与可调默认值) · [可选循环对称](#可选循环对称) · [输出说明](#输出说明) · [参考资料](#参考资料)

## 快速开始

先按[安装指南](../../docs/getting-started.md#prerequisites)完成环境配置，然后在当前 Bash 会话中设置本地 `af3.bin` 权重路径并关闭 JAX 显存预分配：

```bash
AF3_WEIGHTS="/path/to/af3.bin"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
```

先执行只读 CPU 预检，再在 GPU 上运行并导出结果：

```bash
# 1. CPU 预检（确认 request_status="DONE" 且 payload.ok=true）
hallucination-lab-multichain check --operation run --weights "$AF3_WEIGHTS"

# 2. GPU 运行（默认 A2B2 100 步，balanced_cuda）
hallucination-lab-multichain run --weights "$AF3_WEIGHTS" --output ./runs/multichain_a2b2_s0

# 3. 确认完成（run_status="COMPLETED"）并导出
hallucination-lab-multichain status --run-dir ./runs/multichain_a2b2_s0
hallucination-lab-multichain export --run-dir ./runs/multichain_a2b2_s0 --output ./exports/multichain_a2b2_s0 --format markdown
```

每次运行或导出请使用新的 `--output` 目录。常用扩展命令（在仓库根目录运行）：

```bash
# 直接使用内置静态 TOML 配置运行
hallucination-lab-multichain run --config examples/multichain/a2b2_denovo.toml --weights "$AF3_WEIGHTS" --output ./runs/multichain_a2b2_toml

# 在 GPU 上评估指定候选序列（仅在重设计已有序列时使用 --wt）
hallucination-lab-multichain score --weights "$AF3_WEIGHTS" \
  --var-seq "group_a=REPLACE_WITH_64AA_GROUP_A" \
  --var-seq "group_b=REPLACE_WITH_64AA_GROUP_B"

# 切换计算版本（native | balanced_jax | balanced_cuda | fast）
hallucination-lab-multichain run --weights "$AF3_WEIGHTS" --implementation native --output ./runs/multichain_native

# 单 GPU 进程内连续跑多个种子
hallucination-lab-multichain batch --seeds 0,1,2 --weights "$AF3_WEIGHTS" --output ./runs/multichain_batch
```

单任务快照续跑和批量续跑沿用核心引擎流程，详见[单卡批量运行](../../docs/batch-runtime.md)。

## 默认配置

| 项目 | 内置预设（`a2b2_denovo`） |
| --- | --- |
| 序列组 `group_a` | 链 `A` 和链 `C`（各 64 aa，从头设计），共用同一条序列 `group_a` |
| 序列组 `group_b` | 链 `B` 和链 `D`（各 64 aa，从头设计），共用同一条序列 `group_b` |
| 链间互作 | 指定 `(A, B)`、`(A, D)`、`(C, B)`、`(C, D)` 使 4 条链连成一个整体；未指定的 `(A, C)` 和 `(B, D)` 不加约束 |
| 初始化 | `init_mode = "random"`、`init_std = 0.02`、`root_seed = 0`、`feature_seed = 101`、query-only（`num_msa = 2`） |
| 日程与优化器 | `colabdesign_3stage`（`40` soft + `40` temp + `20` hard = 100 步，`recycle_count = 1`），`Adam`（`learning_rate = 0.1`） |
| 计算版本 | 默认 `balanced_cuda`；支持 `native`、`balanced_jax`、`balanced_cuda`、`fast` |

同目录 [`a2b2_denovo.toml`](a2b2_denovo.toml) 与默认预设一致，可复制修改后传给 `--config`，或用核心命令运行（`hallucination-lab run --config examples/multichain/a2b2_denovo.toml --loss-impl hallucination_lab.applications.multichain.loss:build_multichain_loss ...`）。随时可用 `hallucination-lab-multichain show-config` 查看完整 JSON 配置。

## 替换为自己的输入

通过 Python 接口（`hallucination_lab.applications.multichain`）可自由指定链数、链长、哪些链共用同一条序列（`chain_ids`）、哪些链保持固定（`fixed=True`），以及哪些链之间相互作用（`interactions`）。`interactions` 需写出足够的配对，将所有链连成一个整体；未列出的链对不加约束。

```python
from hallucination_lab.applications import multichain

# 示例 1：从头同源三聚体（链 A、B、C 共用同一条 48 aa 序列）
cfg_homo = multichain.build_multichain_config(
    preset=None,
    chain_groups=[{"group_id": "subunit", "chain_ids": ["A", "B", "C"], "length": 48}],
    interactions=[["A", "B"], ["B", "C"], ["A", "C"]],
    weights_path="/path/to/af3.bin",
)

# 示例 2：固定链 A + 链 B 和 C 共用同一条序列并只重设计部分位点
cfg_partial = multichain.build_multichain_config(
    preset=None,
    chain_groups=[
        {
            "group_id": "scaffold",
            "chain_id": "A",
            "sequence": "REPLACE_WITH_FIXED_CHAIN_A",
            "fixed": True,
            "unpaired_msa_path": "/path/to/chain_a.a3m",  # 可选
        },
        {
            "group_id": "partner",
            "chain_ids": ["B", "C"],
            "sequence": "REPLACE_WITH_EXISTING_PARTNER_SEQ",
            "editable_residues_1based": [5, 6, 7, 12, 13, 14],  # 省略则整链重设计
        },
    ],
    interactions=[["A", "B"], ["A", "C"]],  # 未指定的 (B, C) 不加约束
    init_mode="wt_noisy",                   # 所有待设计组都提供初始序列时的默认初始化
    weights_path="/path/to/af3.bin",
)

multichain.check(target_operation="run", config=cfg_partial)
multichain.run(output_dir="./runs/multichain_partial", config=cfg_partial)
multichain.export(run_dir="./runs/multichain_partial", output_dir="./exports/multichain_partial", format="markdown")
```

如果只微调默认预设或自定义 TOML 中的少量字段，可直接使用可重复的 `--set` 覆盖（字段见[配置参数参考](../../docs/parameter-reference.md)）：

```bash
hallucination-lab-multichain run \
  --weights "$AF3_WEIGHTS" \
  --set 'run.root_seed=7' \
  --set 'loss.params.inter_cutoff_A=12.0' \
  --output ./runs/multichain_s7
```

## 损失函数与可调默认值

`MultichainDesignLoss`（`hallucination_lab.applications.multichain.design_loss`）由三项距离分布目标组成（`0.50 * inter_contact + 0.30 * intra_contact + 0.20 * interface_entropy`，越低越好）：

| 损失项 | 默认权重 | 关键可调默认值 | 含义 |
| --- | ---: | --- | --- |
| `inter_contact` | `0.50` | `inter_cutoff_A = 14.0`，`inter_top_k = 2`，`inter_patch_size = 12`，`interaction_weights = None` | 每个指定互作链对的双向接触 NLL / `ln(64)`（各界面默认等权；显式 `interaction_weights` 必须为正） |
| `intra_contact` | `0.30` | `intra_cutoff_A = 14.0`，`intra_top_k = 2`，`intra_seqsep = 9` | 每条链各自的长程链内接触 NLL / `ln(64)`（`\|i - j\| >= intra_seqsep`），再跨链平均 |
| `interface_entropy` | `0.20` | — | 每个指定互作链对的归一化距离分布熵 |

上述权重、截断距离、top-k / patch 大小及 `intra_seqsep` 均可在 `[loss.params]`、`--set 'loss.params.<key>=...'` 或 `build_multichain_config(...)` 中调整。优化输出离散序列与距离分布预测；候选复合物需结合独立 3D 结构预测复核。

## 可选循环对称

配置 `loss.params.symmetry` 可加入可选的 `C2`、`C3` 或 `C4` 循环对称项（默认不启用）。

| 字段 | 说明 |
| --- | --- |
| `type` | `"C2"`、`"C3"` 或 `"C4"` |
| `units` | 按顺序列出 `n` 个重复单元，每个单元为一条或多条链的 ID 列表（如 C3 同源三聚体为 `[["A"], ["B"], ["C"]]`，A₂B₂ 为 `[["A", "B"], ["C", "D"]]`）。每条蛋白链只出现一次；各单元对应位置须有相同的链长、序列变量和固定位点；将每个单元换成下一个单元后，互作关系保持不变。 |
| `weight` | 非负有限实数；设为 `0` 时不启用，C3 示例使用 `0.1`。 |

可参考同目录 C3 示例 [`c3_homotrimer_symmetry.toml`](c3_homotrimer_symmetry.toml)：

```bash
hallucination-lab-multichain check --operation run --config examples/multichain/c3_homotrimer_symmetry.toml --weights "$AF3_WEIGHTS"
hallucination-lab-multichain run --config examples/multichain/c3_homotrimer_symmetry.toml --weights "$AF3_WEIGHTS" --output ./runs/multichain_c3_sym
```

启用后（`weight > 0`），`summary.json` 和 `history.json` 会额外记录 `base_loss` 与 `symmetry`。

## 输出说明

执行 `export --format markdown` 后，先查看 `./exports/multichain_a2b2_s0/report.md`。同目录还保存：

- `summary.json`：运行状态，以及 `final` 和 `best` 两组结果。`final` 和 `best` 各自包含该步所有链的序列和评分：
  - `final` 来自最后一个已完成步骤（默认 40+40+20 下为 `commit 100`）。
  - `best` 来自可比较步骤（`0..N`）中评估分最低的一步，分数相同时取最早一步。
- `history.json`：逐步优化与评估记录，包含总分以及链间接触、链内折叠和界面熵分项。
- `resolved_config.json` 与 `distograms/`：实际生效配置和导出的距离分布数组。实际后端与回退记录见 `runs/multichain_a2b2_s0/revisions/manifest_*.json` 及 `report.md`。

## 参考资料

- [ColabDesign](https://github.com/sokrypton/ColabDesign)（`colabdesign/af/loss.py`）— 距离分布接触与熵损失约定。
- [AlphaDesign](https://pubmed.ncbi.nlm.nih.gov/40527958/) — *AlphaDesign: A de novo protein design framework based on AlphaFold*（Jendrusch et al., *Molecular Systems Biology*, 2025）。
