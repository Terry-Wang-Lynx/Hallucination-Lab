# 数学定义

引擎使用 AlphaFold 3（AF3）的主干和距离分布预测头。离散序列评估与更新时的损失计算分开进行，所以同一步的 `history` 评分可能与 `opt_loss` 不同。

模块分工、精度和 AF3 源码版本见[架构](architecture.zh-CN.md)。默认值和可选范围见[配置参数](../reference/parameters.zh-CN.md)。

## 步数、Final 与 Best

第 `k` 步的状态为 `(V_k, O_k, S_k, K_k, H_k)`，依次表示可编辑变量、优化器状态、调度状态、随机状态和离散序列。完成 `N` 次更新时，`k` 的范围是从 `0` 到 `N`，包括两端。

1. 引擎先评估 `H_0`，写入 `commit_seq = 0`。完整运行因此有 `N + 1` 条评估记录和 `N` 条更新记录。
2. 第 `t` 次更新从 `V_t` 计算 `opt_loss_t` 和梯度 `g_t`。优化器和调度向前推进，产生计算 `H_(t+1)` 所需的输入。引擎评估该离散序列，写入 `commit_seq = t + 1`。
3. **Final** 取最后一条已确认的评估。**Best** 只比较 `eval_protocol_digest` 相同的记录。`minimize` 以严格小于 `<` 为准，`maximize` 以严格大于 `>` 为准。同分保留最早的记录，恢复后仍按原顺序。续跑时，评分协议必须一致，检查点及此前的评估记录必须完整。

在同一次运行中，如果评估使用固定种子（`eval.rng_policy = "fixed"`），重复出现的序列可以复用评估结果。每一步仍单独记录。

## 索引与绑定

20 种标准氨基酸的默认顺序是 `A R N D C Q E G H I L K M F P S T W Y V`（索引 `0..19`）。`problem.aa_alphabet` 可指定其他排列。引擎记录 `alphabet_digest`，通过互逆的索引重排 `π` 和 `π⁻¹` 转换顺序，不引入舍入误差。

| 状态 `s` 中的轴 | 含义 |
| --- | --- |
| `C_s` | 链。`StateTopologyMap` 在一次运行内固定链、残基与 token 三个轴。 |
| `R_s` | 只统计蛋白质残基。给定配体可使用 CCD、SMILES 或自定义 CCD。 |
| `T_s ≥ R_s` | 每个蛋白质残基对应一个 token。配体按 AF3 重原子规则划分 token，`token_to_residue = −1`。 |
| `A_s` | `StepAtomMap` 中的原子。映射包含 `atom_to_token`、token 和链的原子区间、填充分桶与 `atom_map_digest`。 |

每个变量 `v` 的长度 `L_v > 0`。`DesignBinding` 把变量槽位映射到蛋白质链内从零开始的位置。同一槽位可以对应多个位置或多个状态。绑定必须恰好覆盖每个可编辑残基一次，不能触及固定残基。运行时所有变量槽位都要用到。只有 `DesignVars` 是优化变量。

## 原子特征与模板

原子映射在 JAX 追踪之外构建。两种策略都不对原子特征求导，且可独立于序列表示选择。

- `dynamic_argmax` 将 `H_k` 与固定残基组合，按所得序列构建 AF3 特征。该分支记作 `atomic_features_dynamic_argmax`。特征种子默认由根种子和状态标识确定。
- `fixed_x` 在可编辑位置代入 CCD `UNK`（`X`），保持原子拓扑和坐标不变。非 C 末端位置由 AF3 提供主链重原子 `N`、`CA`、`C` 和 `O`。

`engine/features.py` 的缓存键包括静态输入、拓扑和外部环境的摘要，以及特征种子、模式、实际序列或固定占位序列的摘要。

AF3 模板按状态和链提供，可以指定残基映射。引擎不会自动搜索模板。损失函数可通过 `StateLossView.reference_structures` 读取 `ReferenceStructure`，它不会进入主干的模板通道。

## MSA 与序列频率

多序列比对（MSA）可用配对行或非配对行，覆盖范围可因链和状态而异。`homolog_site_mask` 独立于 `editable_residue_mask`。在统计频率、配对和去重之前，每个非查询行中被屏蔽的位置都会改为缺口索引 `21`，删除计数置零。

对于可编辑列 `t`，`N_c ≥ 1` 是原始非配对行数，`q` 是查询序列在 AF3 的 31 个通道中的表示，`H_hom` 是非查询行的计数。查询行的 `0..19` 通道接收 `msa_query_seq`。

```text
profile[t, :]    = (q[t, :] + H_hom[t, :]) / N_c
deletion_mean[t] = (1 / N_c) · ∑(m = 0..N_c−1) del[m, t]
```

配体列使用单位向量 `e_21`，删除计数均值为 `0`，行值为 `21`。MSA 行数预算 `B = model.num_msa`，默认 `1024`。

- `af3` 在每轮循环中使用 AF3 的 Gumbel 随机重排，再截取至多 `B` 行。
- `fixed` 要求 `msa_crop_size ≥ B`。合并后的有效行数不超过 `B` 时保留原顺序，否则用 `PCG64` 均匀无放回抽取 `B` 行。各步、各轮循环、评分、重算与恢复均复用同一选择。准备后的静态输入为每个状态记录 `msa_selection_digest`（并计入恢复时校验的问题摘要）。

<details>
<summary>固定采样的种子</summary>

`contracts/env.py` 将以下对象按键排序，用 ASCII 转义和无多余空格的 JSON 编码。取 SHA-256 摘要的前八个字节，按大端无符号整数解释为种子。

```text
{"derivation":"sha256_pcg64_fixed_msa_v1",
 "root_seed":root_seed,"state_id":state_id}
```

</details>

## 主干与距离分箱

参考路径沿用 AF3 版本 `b2f3d45`。`create_target_feat_embedding` 拼接氨基酸特征（31）、序列频率（31）、删除计数均值（1）和原子编码器输出（384），合计 447 个通道。主干从全零的 `prev_pair` 和 `prev_single` 开始，运行 `recycle_count + 1` 轮。参考实现包含 4 层 MSA 和 48 层 Pairformer。每轮边界处将 pair 和 single 激活转换为 FP32。

`full` 对所有循环求导。`last_only` 对前一轮的 pair 和 single 张量使用 `stop_gradient`，记录为 `recycle_prev`。CUDA 实现默认使用 `last_only`，JAX 实现默认使用 `full`。`use_glu_kernel` 控制 Pairformer、MSA 和模板处理中的开放开关。AF3 原子编码器保留其内部启用的 GLU 设置。

对 token 对 `(i, j)`，距离分布预测头通过无偏置投影将 128 个通道映射到 64 个分箱，对 logit 做对称化，再沿分箱轴归一化。`P` 裁剪至 `(T_s, T_s, 64)`。

```text
H          = Linear(128 → 64)(pair_act_fp32)
L[i, j, b] = H[i, j, b] + H[j, i, b]
P[i, j, b] = softmax_b(L[i, j, b])
```

63 条分箱边界为 `b_k = 2.3125 + 0.3125k` Å，其中 `k = 0..62`，最后一条为 `21.6875` Å。区间依次为 `(−∞, b_0]`、`(b_0, b_1]`、…、`(b_62, +∞)`。AF3 的 `distogram_head.py` 取上界不超过 `8.001` Å 的分箱计算接触概率，即第 `0..18` 箱，最后一个上界是 `7.9375` Å。

```text
pair_valid_mask[i, j] = token_valid[i] AND token_valid[j]
C[i, j] = pair_valid_mask[i, j] · ∑(b = 0..18) P[i, j, b]
```

有效性掩码包含对角线。镜像反射不会改变两两距离。

**距离窗口**　上式定义了 AF3 输出的 `contact_probs`。除多态设计外，六项任务按分箱**下界**选取整箱，首箱下界按 0 计。例如，口袋设计和小分子结合蛋白设计的默认窗口 `[2.3125, 8)` 包含第 1 至 19 箱。第 19 箱覆盖 `(7.9375, 8.25]` Å，计算时整箱计入。[多态设计](../../examples/sbp/method.zh-CN.md)在开态边界处做线性插值，闭态按分箱上界判断。

## 序列表示

设 `X` 为 `L_v × 20` 的变量，`α > 0` 为缩放因子，`τ > 0` 为温度，`b` 为可选偏置，`M` 为允许项掩码。软表示权重 `w_s` 和离散表示权重 `w_h` 都在 `[0, 1]` 内。下式对应 `engine/representation.py`。

```text
Z_pre  = (αX + b) / τ
Z_post = (αX) / τ + b
P_soft = softmax_M(Z)
P_pssm = softmax_M(αX + b)
S_cont = (1 − w_s) · X_eff + w_s · P_soft
pseudo = (1 − w_h) · S_cont + w_h · h_ste
```

`Z` 在 `pre_temp` 下取 `Z_pre`，在 `post_temp` 下取 `Z_post`。带掩码的 softmax 只在允许项中计算行最大值。`X_eff` 使用未缩放的 `X`。仅在提供掩码且 `logits_mask_zero` 为真时，才将禁用项清零。

| 模式 | 约束 |
| --- | --- |
| `logits` | `w_h = 0`, `w_s < 1` |
| `soft` | `w_s = 1`, `w_h = 0` |
| `hard` | `w_h > 0` |

直通估计器 `ste_one_hot` 使用 `jax.custom_jvp`。前向值严格等于 `one_hot(H_k)`。启用代理时，切向量沿用代理的切向量，`∂h_ste/∂g_src = I`。`softmax` 取 `g_src = P_soft`，`identity` 取 `g_src = X_eff`。该分支记作 `seq_rep_ste`。选择 `none` 时通过 `stop_gradient` 将切向量置零。

`token_seq_source`、`msa_query_source` 和 `profile_source` 可独立选择 `pseudo`、`soft`、`pssm`、`hard_ste` 或 `hard_stop`。纯离散评估使用 hard 模式，两个权重都为一，`ste_backend="none"`，三个通道均为 `hard_stop`。

## 调度进度与插值

长度为 `L` 的阶段中，局部索引满足 `0 ≤ j < L`。`engine/schedule.py` 定义了三种进度计算方式。在终点 `k = N`，`last_phase_end` 使用 `u = 1`，`explicit` 使用 `terminal_spec`。自适应调度只能看到截至当前更新的观测值。

```text
zero_to_one         u = 0 (L = 1), j / (L − 1) (L > 1)
colabdesign_1based  u = (j + 1) / L
switchcraft_0based  u = j / L
```

`ParamCurve` 起点为 `s`，终点 `e` 默认等于 `s`。指数曲线要求两端都为正数。`recycle_count` 的插值结果取最近整数，恰好在两个整数中间时取偶数。

```text
constant         s
linear           s + (e − s) · u
quadratic_decay  e + (s − e) · (1 − u)²
cosine           e + ½ · (s − e) · (1 + cos(πu))
exponential      s · (e / s)^u
```

## 损失与多状态梯度

`LossProtocol.compute` 接收只读的状态视图，优化时还可访问设计变量、序列表示、调度参数和损失配置。每个状态提供前向输出、距离分布、拓扑、原子映射、掩码、绑定、静态上下文和参考结构。结果包含 `loss_dtype` 类型的标量 `total_loss` 及声明的分项。离散评估时 `seq_rep` 为 `None`，损失不能使用连续变量或调度参数。

令 `θ` 表示变量，`R` 为序列表示，`B_s` 为状态 `s` 的绑定，`F_s` 为该状态输出，`L` 为状态集合 `S` 上的损失。向量与雅可比矩阵的乘积（VJP）包括各层对损失的直接贡献。上标 `T` 表示转置。

```text
dL/dθ = ∂L/∂θ + (∂R/∂θ)^T · [
    ∂L/∂R + ∑(s ∈ S) (∂B_s/∂R)^T · (
        ∂L/∂B_s + (∂F_s/∂B_s)^T · ∂L/∂F_s
    )
]
```

重复绑定的槽位通过 scatter-add 累加各处贡献。`joint` 对全部状态一起使用 `jax.value_and_grad`。`two_pass` 逐状态计算 VJP，同时保留非线性的跨状态损失项。它逐个释放各状态的自动微分中间量，但仍保留各状态的输出以计算总损失。显式指定 `run.vjp_mode` 时以该值为准。下表仅适用于 `auto`。

| 精度档位 | `model.execution_mode` | `joint` | `two_pass` |
| --- | --- | --- | --- |
| `balanced`、`fast` | `speed` | 全部 | 无 |
| `balanced`、`fast` | `auto` | 1–2 个状态 | ≥ 3 个状态 |
| `balanced`、`fast` | `memory` | 1 个状态 | ≥ 2 个状态 |
| `native` | 任意 | 1 个状态 | ≥ 2 个状态 |

## 优化器状态

`engine/optimizer.py` 中的 Adam 使用 `param_dtype`。给定生效梯度 `g_t`、学习率 `η_t` 和矩索引 `s = t + 1`，偏差校正后的更新量如下。

```text
m_s = β₁ · m_(s−1) + (1 − β₁) · g_t
v_s = β₂ · v_(s−1) + (1 − β₂) · g_t²
Δ_s = η_t · (m_s / (1 − β₁^s)) / (√(v_s / (1 − β₂^s)) + ε)
```

Adam 支持耦合或解耦的权重衰减。SGD 支持动量、Nesterov 和耦合的 L2 衰减。两者都可按变量或全局归一化梯度。精度检查会拒绝退化的参数组合，例如 `β₂ = 0.999` 在 BF16 中舍入为一，或 `ε` 舍入为零。损失、分项或梯度出现非有限值时，返回 `EXECUTION` 错误。
