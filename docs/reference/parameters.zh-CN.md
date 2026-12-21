# 引擎配置参数

本页覆盖 `hallucination_lab.config.resolve_config` 与 `hl.Task("engine", ...)` 接受的完整 `version = 1` 引擎配置字段。编写 `hl` 简版任务文件时，请先看[输入说明](../user-guide/inputs.zh-CN.md)和[任务指南](../README.zh-CN.md)。下表描述任务专用选项转换后的完整引擎配置。

[run](#run) · [model](#model) · [precision](#precision) · [problem](#problem) · [loss](#loss) · [eval](#eval) · [optimizer](#optimizer) · [schedule](#schedule)

## 如何查表

- 先找配置节，再查字段名。**必填**适用于正在使用的表或分支。
- 默认值为配置解析前的值。`None` 表示未设置，Python 可传 `None`，TOML 中应省略此字段。`[]` 和 `{}` 表示空列表和空表。TOML 字符串需加引号，布尔值写作 `true` 或 `false`。数值必须有限。
- 配置来自 UTF-8 TOML 文件（通过 `hl.load` / `hl check` / `hl run` 读取），或传给 `hl.Task("engine", ...)` / `resolve_config(config=..., base_dir=...)` 的 Python 映射。`ResolvedConfig.effective` 保存规范化后的生效值，`precision_policy` 保存生效精度策略。环境变量不会隐式覆盖引擎字段，但 `Task` 在未设 `model.weights_path` 时会使用 `HL_WEIGHTS_PATH`（或 `.venv/hl-paths/HL_WEIGHTS_PATH`）。
- TOML 中的相对路径以文件所在目录为基准；Python 映射以 `base_dir`（默认为当前工作目录）为基准。
- 下方路径中的 `[]` 表示数组元素。例如 `problem.states[].chains[]` 在 TOML 中写成 `[[problem.states.chains]]`。

## version

根字段需写在第一个 TOML 表之前。

| 字段 | 类型 | 默认值 | 含义与约束 |
| --- | --- | --- | --- |
| `version` | `int` | **必填** | 只接受整数 `1` |

## run

自动 VJP 采用联合计算或两遍计算的规则见[数学定义](../developer-guide/math.zh-CN.md)。

| 字段 | 类型 | 默认值 | 含义与约束 |
| --- | --- | --- | --- |
| `root_seed` | `int` | `0` | 初始化和优化的种子 |
| `eval_seed` | `int` | `None` | 评估种子，默认沿用 `root_seed` |
| `vjp_mode` | `str` | `'auto'` | 反向求导策略 · `auto`、`joint`、`two_pass` |
| `retain_distograms` | `bool` | `true` | 保存每步的距离分布（持久化运行时写为 `distograms-<step>.npz`） |
| `return_aux_embeddings` | `bool` | `false` | 向损失函数提供 single 和 pair 表征 |

## model

完整 `version = 1` 配置默认使用 `balanced_cuda`。任务层的 `backend="auto"` 还会检查本机安装环境，在 CUDA 不兼容或不可用时改选 `native`。如何核实实际后端见[架构指南](../developer-guide/architecture.zh-CN.md)。

| 字段 | 类型 | 默认值 | 含义与约束 |
| --- | --- | --- | --- |
| `backend` | `str` | `'af3'` | 仅支持 `af3` |
| `implementation` | `str` | `'balanced_cuda'` | 后端实现 · `native`、`balanced_jax`、`balanced_cuda`、`fast` |
| `execution_mode` | `str` | `'auto'` | 加速后端的自动 VJP 选择 · `auto`、`speed`、`memory` |
| `cuda_grad_precision` | `str` | `None` | 只用于 CUDA 最后一轮前向与反向 · `bf16`、`tf32`、`fp32` |
| `compute_backend` | `str` | `'cached_remat'` | 底层执行路径，通常自动推导 · `native`、`cached`、`cached_remat` |
| `weights_path` | `path` | `None` | 可读的 AF3 权重文件或目录 |
| `model_name` | `str` | `None` | 从权重目录选择模型时使用的非空名称 |
| `msa_sampling` | `str` | `'af3'` | 逐轮采样或固定 MSA 行 · `af3`、`fixed` |
| `num_msa` | `int` | `1024` | MSA 行数预算 ≥ 1，不超过分桶容量 |
| `remat_pairformer` | `bool` | `true` | 重新计算 Pairformer 中间量 |
| `remat_recycle` | `bool` | `true` | 重新计算循环中间量 |

省略 `cuda_grad_precision` 时，`balanced_cuda` 使用 `tf32`，`fast` 使用 `bf16`。`native` 与 `balanced_jax` 必须省略此项。CUDA 需要单个未压缩的权重文件。参考实现也可读取压缩权重。

## precision

配置支持各适配器可使用的以下数据类型。标准 AF3 主干的 `model_compute_dtype`、`model_weights_storage_dtype`、`param_dtype` 和 `output_dtype` 均不接受 `float64`。其余类型受支持时，损失可使用 `float64`。

| 字段 | 类型 | 默认值 | 含义与约束 |
| --- | --- | --- | --- |
| `tier` | `str` | `'balanced'` | 精度档位 · `native`、`balanced`、`fast` |
| `model_compute_dtype` | `str` | `'bfloat16'` | 主干计算 · `bfloat16`、`float32`、`float64` |
| `model_weights_storage_dtype` | `str` | `'native_mixed_bf16_fp32'` | 权重存储 · `native_mixed_bf16_fp32`、`float32`、`float64` |
| `output_dtype` | `str` | `'float32'` | 输出张量 · `float32`、`float64`、`bfloat16` |
| `param_dtype` | `str` | `'float32'` | 变量和优化器状态 · `float32`、`float64`、`bfloat16` |
| `loss_dtype` | `str` | `'float32'` | 损失及其分项的数据类型 · `float32`、`float64`、`bfloat16` |
| `index_dtype` | `str` | `'int32'` | 仅支持 `int32` |
| `mask_dtype` | `str` | `'bool'` | 仅支持 `bool` |
| `matmul_precision` | `str` | `'default'` | 矩阵乘法精度 · `default`、`highest` |
| `flash_attention_implementation` | `str` | `'triton'` | 注意力实现 · `triton`、`xla` |
| `use_glu_kernel` | `bool` | `true` | 使用开放的 GLU 内核开关 |

<details>
<summary>何时会改变默认精度档位</summary>

显式指定实现会决定精度档位。若同时省略 `precision.tier`、`model.implementation` 和 `model.cuda_grad_precision`，以下任一项会触发 `native` 默认值。显式指定 `model.compute_backend`，选择非 `bfloat16` 的 `model_compute_dtype`，或设置 `model_weights_storage_dtype="float64"`。底层路径 `cached` 缓存静态输入，`cached_remat` 还会重新计算 MSA 和模板中间量。

</details>

## problem

默认字母表依次为 `A R N D C Q E G H I L K M F P S T W Y V`。残基与变量槽位索引从零开始，成键原子的残基编号和副本序号从一开始。简版任务输入有[独立的编号规则](../user-guide/inputs.zh-CN.md)。

| 字段 | 类型 | 默认值 | 含义与约束 |
| --- | --- | --- | --- |
| `aa_alphabet` | `list[str]` | AF3 顺序 | 20 种标准氨基酸字母的一个排列 |
| `design_vars` | `table` | `{}` | 将各 `var_id` 映射到正整数长度 `L_v` |
| `init_mode` | `str` | `'random'` | 初始变量来源 · `random`、`sequence`、`explicit` |
| `init_sequence_logit` | `float` | `5.0` | 初始序列对应的 logit 值 |
| `init_sequences` | `table` | `None` | 将 `var_id` 映射到标准氨基酸字符串 |
| `init_std` | `float` | `0.01` | 随机 logit 标准差 ≥ 0 |
| `init_vars` | `table` | `None` | 将 `var_id` 映射到 `(L_v, 20)` 数组，与 `init_vars_path` 互斥 |
| `init_vars_path` | `path` | `None` | 可读的 `.npz` 或 `.json` 文件，与 `init_vars` 互斥 |
| `states` | `list[table]` | **必填** | 至少一个状态 |

### `problem.states[]`

| 字段 | 类型 | 默认值 | 含义与约束 |
| --- | --- | --- | --- |
| `state_id` | `str` | **必填** | 在 `problem.states` 中非空且唯一 |
| `chains` | `list[table]` | **必填** | 至少一条蛋白质链或配体链 |
| `design_bindings` | `list[table]` | `[]` | 变量到残基的映射 |
| `bonded_atom_pairs` | `list` | `[]` | 每对由两个 `[chain_id, res_id, atom_name]` 组成，`res_id ≥ 1` |
| `feature_seed` | `int` | `None` | 特征种子，范围 `[0, 2^32 − 1]` |
| `token_buckets` | `list[int]` | `None` | 严格递增的正整数分桶容量 |
| `msa_crop_size` | `int` | `16384` | MSA 裁剪行数 ≥ 1 |
| `max_paired_sequence_per_species` | `int` | `600` | 每个物种的配对 MSA 行数上限 ≥ 1 |
| `need_msa_pairing` | `bool` | `None` | 是否跨链配对 MSA，省略时自动推断 |
| `resolve_msa_overlaps` | `bool` | `true` | 处理重叠的 MSA 行 |
| `max_templates` | `int` | `4` | 每条蛋白质链的模板数上限 ≥ 0 |
| `reference_structures` | `table` | `{}` | 仅损失函数可见的命名参考结构 |
| `ref_max_modified_date` | `str` | `None` | 参考结构截止日期 `YYYY-MM-DD` |
| `conformer_max_iterations` | `int` | `None` | RDKit 构象迭代上限 ≥ 1 |
| `drop_ligand_leaving_atoms` | `bool` | `true` | 按 AF3 规则移除成键配体的离去原子 |
| `fix_standalone_glycans` | `bool` | `false` | 应用 AF3 的独立聚糖修正 |
| `user_ccd_mmcif` | `str` | `None` | 非空内联自定义 CCD 的 mmCIF，与 `user_ccd_path` 互斥 |
| `user_ccd_path` | `path` | `None` | 可读自定义 CCD 文件，与 `user_ccd_mmcif` 互斥 |

### `problem.states[].chains[]`

| 字段 | 类型 | 默认值 | 含义与约束 |
| --- | --- | --- | --- |
| `chain_id` | `str` | **必填** | 在状态内非空且唯一 |
| `kind` | `str` | **必填** | 链类型 · `protein`、`ligand` |
| `business_entity_id` | `str` | `None` | 用于归组相同副本的非空标识 |
| `copy_index` | `int` | `1` | 副本序号 ≥ 1 |
| `sequence` | `str` | `None` | 只含标准氨基酸。蛋白质须提供本项或 `length`。 |
| `length` | `int` | `None` | 残基数 ≥ 1，须与 `sequence` 长度相符 |
| `fixed_residues` | `table` | `None` | 将从零开始的残基索引映射到标准字母 |
| `homolog_site_mask` | `list[bool]` | `None` | 每个残基一个同源序列覆盖标志 |
| `paired_msa` | `str` | `''` | 内联 A3M 文本，与对应路径互斥 |
| `paired_msa_path` | `path` | `None` | 可读 A3M 路径，与内联文本互斥 |
| `unpaired_msa` | `str` | `''` | 内联 A3M 文本，与对应路径互斥 |
| `unpaired_msa_path` | `path` | `None` | 可读 A3M 路径，与内联文本互斥 |
| `templates` | `list[table]` | `[]` | 该链的自定义模板表 |
| `ptms` | `list` | `[]` | 必须为空 |
| `ligand_kind` | `str` | **必填** | 配体链必填 · `ccd`、`smiles`、`user_ccd` |
| `ccd_ids` | `list[str]` | `[]` | CCD 编号列表，`ccd` 或 `user_ccd` 时非空，`smiles` 时为空 |
| `smiles` | `str` | `None` | 类型为 `smiles` 时非空，`ccd` 时省略 |
| `user_ccd_mmcif` | `str` | `None` | 非空内联自定义 CCD 的 mmCIF，与 `user_ccd_path` 互斥 |
| `user_ccd_path` | `path` | `None` | 可读自定义 CCD 文件，与 `user_ccd_mmcif` 互斥 |
| `description` | `str` | `None` | 非空的配体说明 |

### `problem.states[].chains[].templates[]`

| 字段 | 类型 | 默认值 | 含义与约束 |
| --- | --- | --- | --- |
| `mmcif` | `str` | `None` | 非空内联 mmCIF，与 `mmcif_path` 互斥 |
| `mmcif_path` | `path` | `None` | 可读 mmCIF 文件，与 `mmcif` 互斥 |
| `query_indices` | `list[int]` | `None` | 从零开始且不重复的查询索引，与 `template_indices` 一一对应 |
| `query_to_template_map` | `table` | `None` | 从零开始的查询到模板映射，与索引列表互斥 |
| `template_indices` | `list[int]` | `None` | 从零开始的模板索引，与 `query_indices` 一一对应 |

### `problem.states[].design_bindings[]`

| 字段 | 类型 | 默认值 | 含义与约束 |
| --- | --- | --- | --- |
| `chain_id` | `str` | **必填** | 本状态已有的蛋白质链 |
| `residue_indices` | `list[int]` | **必填** | 非空且不重复的零基索引，与 `var_indices` 一一对应 |
| `var_id` | `str` | **必填** | `problem.design_vars` 中的键 |
| `var_indices` | `list[int]` | **必填** | 非空零基槽位索引，与 `residue_indices` 一一对应 |

### `problem.states[].reference_structures.<name>`

将 `<name>` 替换为参考结构的键名。参考结构与模型模板分别存放。

| 字段 | 类型 | 默认值 | 含义与约束 |
| --- | --- | --- | --- |
| `atom_mask` | `list` | `None` | 布尔或数值掩码，内联坐标时必填 |
| `coordinates` | `list` | `None` | 以 Å 为单位的嵌套坐标数组，与 `coordinates_path` 互斥 |
| `coordinates_path` | `path` | `None` | 可读坐标文件，与内联坐标互斥 |
| `metadata` | `table` | `{}` | 可用 JSON 表示的参考结构元数据 |
| `token_indices` | `list[int]` | `None` | 非负 token 索引 |

## loss

在此声明实现标识与参数。非内置损失需通过[回调与扩展](api.zh-CN.md)另行提供实现。

| 字段 | 类型 | 默认值 | 含义与约束 |
| --- | --- | --- | --- |
| `id` | `str` | **必填** | 非空损失标识 |
| `version` | `str` | **必填** | 非空损失版本 |
| `params` | `table` | `{}` | 与元数据一致的参数，须能用 JSON 表示 |
| `direction` | `str` | `None` | 优化要求 `minimize` · `minimize`、`maximize` |
| `comparability_scope` | `str` | `None` | 与 `LossMetadata` 一致的非空可比范围 |

## eval

| 字段 | 类型 | 默认值 | 含义与约束 |
| --- | --- | --- | --- |
| `atomic_feature_mode` | `str` | `'dynamic_argmax'` | 离散评估的原子特征 · `dynamic_argmax`、`fixed_x` |
| `recycle_count` | `int` | `0` | 评估循环次数 ≥ 0 |
| `rng_policy` | `str` | `'fixed'` | 评估种子策略 · `fixed`、`per_step` |
| `loss` | `table` | `None` | 独立评分损失，省略则使用 `[loss]` |

### `eval.loss`

| 字段 | 类型 | 默认值 | 含义与约束 |
| --- | --- | --- | --- |
| `id` | `str` | **必填** | 非空损失标识 |
| `version` | `str` | **必填** | 非空损失版本 |
| `params` | `table` | `{}` | 与元数据一致的参数，须能用 JSON 表示 |
| `direction` | `str` | `None` | 与元数据一致的评分方向 · `minimize`、`maximize` |
| `comparability_scope` | `str` | `None` | 与 `LossMetadata` 一致的非空可比范围 |

## optimizer

| 字段 | 类型 | 默认值 | 含义与约束 |
| --- | --- | --- | --- |
| `id` | `str` | `'hallucination_lab.adam'` | 非空优化器标识 |
| `version` | `str` | `'1.0.0'` | 非空实现版本，内置实现为 `1.0.0` |
| `params` | `table` | `{}` | 与元数据一致的参数，须能用 JSON 表示 |
| `state_version` | `int` | `None` | 状态版本 ≥ 1，内置实现只接受 1 |
| `restore_compatibility` | `str` | `None` | 非空恢复兼容性标识 |

选定 `optimizer.id` 后，将对应优化器的参数写在 `[optimizer.params]` 下（例如两种内置优化器均接受 `learning_rate`）。

### `hallucination_lab.adam`

| 字段 | 类型 | 默认值 | 含义与约束 |
| --- | --- | --- | --- |
| `b1` | `float` | `0.9` | 一阶矩衰减率，范围 `[0, 1)` |
| `b2` | `float` | `0.999` | 二阶矩衰减率，范围 `[0, 1)` |
| `decoupled_weight_decay` | `bool` | `false` | 将权重衰减与梯度更新分离 |
| `eps` | `float` | `1e-08` | 分母稳定项 > 0 |
| `grad_norm_eps` | `float` | `1e-07` | 梯度归一化稳定项 > 0 |
| `learning_rate` | `float` | `0.1` | 学习率 ≥ 0 |
| `norm_seq_grad` | `bool` | `false` | 归一化序列梯度 |
| `norm_seq_grad_scope` | `str` | `'per_var'` | 归一化范围 · `per_var`、`global` |
| `weight_decay` | `float` | `0.0` | 权重衰减系数 ≥ 0 |

### `hallucination_lab.sgd`

| 字段 | 类型 | 默认值 | 含义与约束 |
| --- | --- | --- | --- |
| `grad_norm_eps` | `float` | `1e-07` | 梯度归一化稳定项 > 0 |
| `learning_rate` | `float` | `0.1` | 学习率 ≥ 0 |
| `momentum` | `float` | `0.0` | 动量，范围 `[0, 1)` |
| `nesterov` | `bool` | `false` | Nesterov 更新要求动量为正 |
| `norm_seq_grad` | `bool` | `false` | 归一化序列梯度 |
| `norm_seq_grad_scope` | `str` | `'per_var'` | 归一化范围 · `per_var`、`global` |
| `weight_decay` | `float` | `0.0` | 权重衰减系数 ≥ 0 |

## schedule

`kind` 决定可用字段。`constant` 和三种预设的字段都直接写在 `[schedule]` 中（例如直接在 `[schedule]` 下写 `total_steps`）。使用 `phased` 时，每个阶段写在 `[[schedule.phases]]` 下。

| 字段 | 类型 | 默认值 | 含义与约束 |
| --- | --- | --- | --- |
| `kind` | `str` | `'phased'` | 调度类型 · `phased`、`constant`、`colabdesign_3stage`、`bindcraft2_3stage`、`switchcraft_4stage` |
| `phases` | `list[table]` | `[]` | `phased` 类型的阶段表列表 |
| `terminal_rule` | `str` | `'last_phase_end'` | 终点取值规则 · `last_phase_end`、`explicit` |
| `terminal_spec` | `table` | `None` | 选择 `explicit` 或 `phases` 为空时必填的阶段表 |
| `adaptive_plateau` | `table` | `None` | 可选的自适应学习率调度 |

### `schedule.phases[]`

类型中含 `curve` 的字段也接受参数曲线。整个阶段仍受同样的取值范围限制。`terminal_spec` 沿用此表的字段结构。

| 字段 | 类型 | 默认值 | 含义与约束 |
| --- | --- | --- | --- |
| `phase_id` | `str` | **必填** | 非空阶段标识 |
| `steps` | `int` | `1` | 本阶段更新次数 ≥ 1 |
| `mode` | `str` | `'auto'` | 序列表示 · `auto`、`logits`、`soft`、`hard` |
| `aa_bias` | `list / table` | `None` | 偏置向量 `(20,)` 或按变量提供的 `(L_v, 20)` 数组 |
| `allowed_aa_mask` | `table` | `None` | 各变量的布尔掩码 `(L_v, 20)`，每行至少一个真值 |
| `alpha` | `float / curve` | `2.0` | logit 缩放因子 > 0 |
| `atomic_feature_mode` | `str` | `'dynamic_argmax'` | 原子特征模式 · `dynamic_argmax`、`fixed_x` |
| `bias_placement` | `str` | `'pre_temp'` | 温度缩放前或后应用偏置 · `pre_temp`、`post_temp` |
| `discrete_projection_mode` | `str` | `'logits_argmax'` | 离散序列投影 · `logits_argmax`、`probs_argmax` |
| `hard_weight` | `float / curve` | `0.0` | 离散表示权重，范围 `[0, 1]` |
| `learning_rate` | `float / curve` | `None` | 学习率 ≥ 0，省略时沿用优化器设置 |
| `logits_mask_zero` | `bool` | `true` | 将被屏蔽的原始 logit 清零 |
| `loss_params` | `table` | `{}` | 可用 JSON 表示的阶段损失参数 |
| `msa_query_grad` | `bool` | `true` | 允许梯度通过 MSA 查询行 |
| `msa_query_source` | `str` | `'pseudo'` | MSA 查询行通道 · `pseudo`、`soft`、`pssm`、`hard_ste`、`hard_stop` |
| `opt_params` | `table` | `{}` | 可用 JSON 表示的阶段优化器参数 |
| `profile_grad` | `bool` | `true` | 允许梯度通过 profile |
| `profile_source` | `str` | `'pseudo'` | profile 通道 · `pseudo`、`soft`、`pssm`、`hard_ste`、`hard_stop` |
| `recycle_count` | `int / curve` | `0` | 循环次数 ≥ 0 |
| `recycle_grad_mode` | `str` | `'full'` | CUDA 在未指定时使用 `last_only` · `full`、`last_only` |
| `soft_weight` | `float / curve` | `1.0` | 软表示权重，范围 `[0, 1]` |
| `ste_backend` | `str` | `'softmax'` | 直通估计的梯度代理 · `softmax`、`identity`、`none` |
| `step_scale` | `float / curve` | `1.0` | 学习率乘数 ≥ 0 |
| `temp_lr_scaling` | `bool` | `false` | 按温度缩放学习率 |
| `temperature` | `float / curve` | `1.0` | Softmax 温度 > 0 |
| `token_seq_source` | `str` | `'pseudo'` | token 序列通道 · `pseudo`、`soft`、`pssm`、`hard_ste`、`hard_stop` |

### `schedule.curve`

此表描述阶段字段的内联曲线写法。例如，`{ curve = "linear", start = 1.0, end = 0.01 }` 是一个内联表。配置文件中无需单独写 `[schedule.curve]`。另见[进度与插值](../developer-guide/math.zh-CN.md)。

| 字段 | 类型 | 默认值 | 含义与约束 |
| --- | --- | --- | --- |
| `curve` | `str` | `'linear'` | 插值函数 · `constant`、`linear`、`quadratic_decay`、`cosine`、`exponential` |
| `start` | `float` | **必填** | 字段取值范围内的起始值 |
| `end` | `float` | `None` | 字段取值范围内的结束值，默认沿用 `start` |
| `endpoint_convention` | `str` | `'zero_to_one'` | 阶段内进度的计算方式 · `zero_to_one`、`colabdesign_1based`、`switchcraft_0based` |

### `schedule.adaptive_plateau`

| 字段 | 类型 | 默认值 | 含义与约束 |
| --- | --- | --- | --- |
| `enabled` | `bool` | `true` | 启用平台期检测 |
| `patience` | `int` | `3` | 连续未改善的步数 ≥ 1 |
| `min_delta` | `float` | `1e-06` | 重置计数器所需的最小改善幅度 ≥ 0 |
| `decay_factor` | `float` | `0.5` | 衰减乘数，范围 `(0, 1]` |
| `min_lr_multiplier` | `float` | `0.05` | 最小累积乘数，范围 `(0, 1]` |

### `constant`

| 字段 | 类型 | 默认值 | 含义与约束 |
| --- | --- | --- | --- |
| `total_steps` | `int` | **必填** | 更新次数 ≥ 0 |
| `phase_id` | `str` | `'constant'` | 非空阶段标识 |
| `mode` | `str` | `'soft'` | 序列表示 · `logits`、`soft`、`hard` |
| `aa_bias` | `list / table` | `None` | 偏置向量 `(20,)` 或按变量提供的 `(L_v, 20)` 数组 |
| `allowed_aa_mask` | `table` | `None` | 各变量的布尔掩码 `(L_v, 20)`，每行至少一个真值 |
| `alpha` | `float` | `2.0` | logit 缩放因子 > 0 |
| `atomic_feature_mode` | `str` | `'dynamic_argmax'` | 原子特征模式 · `dynamic_argmax`、`fixed_x` |
| `bias_placement` | `str` | `'pre_temp'` | 温度缩放前或后应用偏置 · `pre_temp`、`post_temp` |
| `discrete_projection_mode` | `str` | `'logits_argmax'` | 离散序列投影 · `logits_argmax`、`probs_argmax` |
| `hard_weight` | `float` | `0.0` | 离散表示权重，范围 `[0, 1]` |
| `learning_rate` | `float` | `None` | 学习率 ≥ 0，省略时沿用优化器设置 |
| `logits_mask_zero` | `bool` | `true` | 将被屏蔽的原始 logit 清零 |
| `loss_params` | `table` | `{}` | 可用 JSON 表示的阶段损失参数 |
| `msa_query_grad` | `bool` | `true` | 允许梯度通过 MSA 查询行 |
| `msa_query_source` | `str` | `'pseudo'` | MSA 查询行通道 · `pseudo`、`soft`、`pssm`、`hard_ste`、`hard_stop` |
| `opt_params` | `table` | `{}` | 可用 JSON 表示的阶段优化器参数 |
| `profile_grad` | `bool` | `true` | 允许梯度通过 profile |
| `profile_source` | `str` | `'pseudo'` | profile 通道 · `pseudo`、`soft`、`pssm`、`hard_ste`、`hard_stop` |
| `recycle_count` | `int` | `0` | 循环次数 ≥ 0 |
| `recycle_grad_mode` | `str` | `'full'` | CUDA 在未指定时使用 `last_only` · `full`、`last_only` |
| `soft_weight` | `float` | `1.0` | 软表示权重，范围 `[0, 1]` |
| `ste_backend` | `str` | `'softmax'` | 直通估计的梯度代理 · `softmax`、`identity`、`none` |
| `temperature` | `float` | `1.0` | Softmax 温度 > 0 |
| `token_seq_source` | `str` | `'pseudo'` | token 序列通道 · `pseudo`、`soft`、`pssm`、`hard_ste`、`hard_stop` |

### `colabdesign_3stage`

| 字段 | 类型 | 默认值 | 含义与约束 |
| --- | --- | --- | --- |
| `aa_bias` | `list / table` | `None` | 偏置向量 `(20,)` 或按变量提供的 `(L_v, 20)` 数组 |
| `allowed_aa_mask` | `table` | `None` | 各变量的布尔掩码 `(L_v, 20)`，每行至少一个真值 |
| `alpha` | `float` | `2.0` | logit 缩放因子 > 0 |
| `atomic_feature_mode` | `str` | `'dynamic_argmax'` | 原子特征模式 · `dynamic_argmax`、`fixed_x` |
| `end_temperature` | `float` | `0.01` | 结束温度 > 0 |
| `hard_iters` | `int` | `10` | 离散阶段步数 ≥ 0 |
| `learning_rate` | `float` | `0.1` | 学习率 ≥ 0 |
| `pssm_hard` | `bool` | `false` | profile 通道使用 `hard_ste` |
| `ramp_recycles` | `bool` | `false` | 第一阶段线性增加循环次数 |
| `recycle_count` | `int` | `0` | 循环次数 ≥ 0 |
| `recycle_grad_mode` | `str` | `'full'` | CUDA 在未指定时使用 `last_only` · `full`、`last_only` |
| `soft_iters` | `int` | `300` | 从 logit 到软表示的过渡步数 ≥ 0 |
| `temp_iters` | `int` | `100` | 温度退火步数 ≥ 0 |

### `bindcraft2_3stage`

| 字段 | 类型 | 默认值 | 含义与约束 |
| --- | --- | --- | --- |
| `aa_bias` | `list / table` | `None` | 偏置向量 `(20,)` 或按变量提供的 `(L_v, 20)` 数组 |
| `allowed_aa_mask` | `table` | `None` | 各变量的布尔掩码 `(L_v, 20)`，每行至少一个真值 |
| `alpha` | `float` | `2.0` | logit 缩放因子 > 0 |
| `anneal_iters` | `int` | `45` | 退火步数 ≥ 0 |
| `atomic_feature_mode` | `str` | `'dynamic_argmax'` | 原子特征模式 · `dynamic_argmax`、`fixed_x` |
| `end_temperature` | `float` | `0.01` | 结束温度 > 0 |
| `hard_iters` | `int` | `15` | 离散阶段步数 ≥ 0 |
| `learning_rate` | `float` | `0.1` | 学习率 ≥ 0 |
| `logit_iters` | `int` | `75` | logit 阶段步数 ≥ 0 |
| `recycle_count` | `int` | `0` | 循环次数 ≥ 0 |
| `recycle_grad_mode` | `str` | `'full'` | CUDA 在未指定时使用 `last_only` · `full`、`last_only` |

### `switchcraft_4stage`

| 字段 | 类型 | 默认值 | 含义与约束 |
| --- | --- | --- | --- |
| `aa_bias` | `list / table` | `None` | 偏置向量 `(20,)` 或按变量提供的 `(L_v, 20)` 数组 |
| `allowed_aa_mask` | `table` | `None` | 各变量的布尔掩码 `(L_v, 20)`，每行至少一个真值 |
| `alpha` | `float` | `2.0` | logit 缩放因子 > 0 |
| `anneal_iters` | `int` | `100` | 退火步数 ≥ 0 |
| `atomic_feature_mode` | `str` | `'fixed_x'` | 原子特征模式 · `dynamic_argmax`、`fixed_x` |
| `end_temperature` | `float` | `0.01` | 结束温度 > 0 |
| `explore_iters` | `int` | `100` | 探索步数 ≥ 0 |
| `hard_iters` | `int` | `10` | 离散阶段步数 ≥ 0 |
| `learning_rate` | `float` | `0.1` | 学习率 ≥ 0 |
| `recycle_count` | `int` | `0` | 循环次数 ≥ 0 |
| `recycle_grad_mode` | `str` | `'full'` | CUDA 在未指定时使用 `last_only` · `full`、`last_only` |
| `warmup_iters` | `int` | `30` | 预热步数 ≥ 0 |
| `warmup_lr` | `float` | `0.2` | 预热学习率 ≥ 0 |
