# SBP Design 方法

SBP Design 以溶质结合蛋白（SBP）为骨架，目标是让蛋白质响应小分子结合而改变构象。我们以大肠杆菌核糖结合蛋白（RbsB）和皮质醇（CCD `HCY`）为例，分别考虑无配体（`apo`）和有配体（`holo`）两种状态。

[内置示例](README.zh-CN.md)通过 `hl` 在两种状态下优化同一条序列。**A3 促进无配体时的双瓣张开，W14 促进有配体时的口袋接触。** 铰链位点另有保留野生型氨基酸的序列先验。下图还概括了 RbsB–皮质醇研究各阶段使用的外部工具。

<p align="center"><img src="figures/sbp-pipeline.svg" width="100%" alt="Hallucination Lab 在两态下优化同一条序列。后期批次对 AF3 预测的配对骨架做双态 logits 平均逆折叠和成熟链筛选。早期批次的入选候选另做带标签的 MSA 复验和物理检查。"></p>

## 1. 设计原理

许多溶质结合蛋白具有双瓣（捕蝇草型）折叠，N 端结构域（N 瓣）与 C 端结构域（C 瓣）由跨瓣铰链相连。在 RbsB 类骨架中，晶体结构呈现无配体开放态（`apo`，[1URP](https://www.rcsb.org/structure/1URP)）与结合天然 β-D-吡喃核糖的闭合态（`holo`，[2DRI](https://www.rcsb.org/structure/2DRI)）；在生物传感器设计中，目标是让新配体结合时同样触发这类开闭构象变化。

面向新小分子改造 RbsB 类骨架时，需要同时平衡口袋体积、口袋形状与开闭构象差异：

- **体积与形状。** 天然核糖仅有 10 个重原子，而皮质醇（[HCY](https://www.rcsb.org/ligand/HCY)）含 26 个重原子且骨架刚性更强；重塑口袋时需留出空间并在两瓣间分布合理接触，同时保持两瓣核心折叠完整。
- **开闭构象差异。** 若仅追求闭态配体接触，存在无配体时也趋于闭合的风险；若只强调开态分开，配体则可能定位不稳或脱离其中一瓣。

双态设计先提出候选序列。我们用完整的 [AlphaFold 3](https://github.com/google-deepmind/alphafold3) 预测两态结构，挑出能正常开闭且皮质醇入袋的骨架对，再用逆折叠重设计口袋序列。每条新序列都要重新预测两态，检验开闭和配体互作能否同时复现。

## 2. 可变区、互作窗口与结构等价位置

<p align="center"><img src="figures/sbp-rbsb-structure.png" width="100%" alt="大肠杆菌 RbsB A 链公开晶体结构示意图：图 A 将开放态 1URP 与闭合态 2DRI 按 N 瓣对齐以展示 C 瓣绕铰链的开闭运动；图 B 在闭合态 2DRI 上标注固定核心、外围可变壁、接触评价窗口、铰链先验及重叠位点 N105 与 Q235。"></p>

*图 1　大肠杆菌 RbsB（A 链）晶体结构。A 按 N 瓣对齐开放态 [1URP](https://www.rcsb.org/structure/1URP) 与结合天然核糖的闭合态 [2DRI](https://www.rcsb.org/structure/2DRI)，展示 C 瓣绕铰链的开闭摆动；B 在 2DRI 上标出 RbsB–皮质醇选区及铰链/接触重叠位点 `N105`、`Q235`。*

### 跨骨架结构等价位置与通用编号构想

结构分类研究按两瓣拓扑和铰链连接将 SBP 分为不同家族（Berntsson 等，2010 与 Scheepers 等，2016），比较研究也在细菌受体家族中讨论了结合位点的对应关系（Johnson & Church，2000）。我们借鉴 GPCRdb 通用编号（Isberg 等，2015）以结构位置作参照的思路，分别比较相关 SBP 两瓣中结构对应的位置。

### 不同大小的配体会接触哪些共同区域？

在 118 个 RbsB 型 SBP 复合物中，不同大小的配体反复接触两瓣上相同的区域。**有 9 个位置在小、中、大三组中都频繁接触配体。**

我们将两瓣分别对齐，逐一比较大肠杆菌 RbsB 的全部 271 个位置，事先没有指定热点。按配体重原子数分组后，小、中、大三组分别有 12、12、14 个高频接触位置。

<p align="center"><img src="figures/sbp-public-atlas-evidence.svg" width="100%" alt="N 瓣有 6 个位置、C 瓣有 3 个位置在三种配体大小下都频繁接触配体。"></p>

*图 2　左图在结合核糖的 RbsB（[2DRI](https://www.rcsb.org/structure/2DRI) A 链）上标出这 9 个位置，右图展示各位置在三组中的接触频率。图中 n 为组内不同蛋白序列的总数，各位置只用能可靠对应的序列计算频率。*

这 9 个位置为选区提供线索。去除近源同源物后，剩余 57 个复合物中只有 3 个位置仍在三组中都达到高频阈值。大配体组的 19 个复合物中有 17 个结合核苷。下文的 14 个窗口还结合了 RbsB 的口袋朝向和皮质醇的大小。

[查看全部 271 个位置的接触频率](data/ligand_size_contacts.tsv) · [数据与统计方法](data/README.zh-CN.md)

### RbsB–皮质醇的可变区、互作窗口与分区定义

内置 RbsB–皮质醇预设按成熟 RbsB A 链（`2DRI`，271 个残基，1-based 编号）将口袋可变区按用途分为接触评价、铰链先验和外围可变壳，详见图 3、图 4 和下表。

<p align="center"><img src="figures/sbp-rbsb-mutable-contact.png" width="100%" alt="闭合态 RbsB（2DRI A 链）可变区与接触评价位点双色结构图：171 个固定骨架核心位点为浅灰，67 个窗口外可变位点为钢蓝，14 个 holo 接触评价窗口覆盖的 33 个接触评价位点（N 瓣 18 位、C 瓣 15 位，全部位于 100 个可变位点内）为深墨蓝，天然核糖以暗红标出裂隙位置。"></p>

*图 3　闭合态 RbsB（[2DRI](https://www.rcsb.org/structure/2DRI) A 链）的 100 个可变位点中，深蓝色的 33 个位点分属 14 个接触评价窗口。A 为正面，N 瓣 18 个，C 瓣 15 个。B 为朝向口袋的视角。*

<p align="center"><img src="figures/sbp-rbsb-region-partition.png" width="100%" alt="闭合态 RbsB（2DRI A 链）可变区功能分区结构图：171 个固定核心位点为浅灰，60 个外围可变壳位点为钢蓝，31 个仅属中央接触评价的位点为深墨蓝，7 个仅属铰链先验的位点为暖赭，2 个铰链与接触评价重叠位点 N105 与 Q235 以青绿色突出并放大标注。"></p>

*图 4　[2DRI](https://www.rcsb.org/structure/2DRI) A 链的可变区全景（A）和铰链局部（B）。N105 和 Q235 同时属于铰链区和接触评价区。这套分区与无配体态的三层跨瓣配对独立。*

| 区域类别 | 残基数 | RbsB A 链位点（1-based） | 作用与重叠说明 |
|---|---:|---|---|
| 固定骨架核心 | 171 | 可变区之外全部位点 | 全程锁定野生型，维持 N/C 两瓣折叠与外层支撑 |
| 可变口袋区（总计） | 100 | `6–17`、`38–47`、`62–72`、`86–94`、`102–108`、`128–141`、`160–172`、`187–194`、`214–221`、`233–240` | 两瓣面向裂隙的连续可变口袋壁；由下述三类功能区组成（含 2 位重叠） |
| ↳ 外围可变壳 | 60 | `6–8`、`14`、`17`、`38–39`、`43–47`、`62–63`、`69–72`、`86–88`、`91–94`、`106–108`、`128–130`、`136`、`138–140`、`160–162`、`166–172`、`187–188`、`191–194`、`216–221`、`238–240` | 位于 100 位可变区内、接触窗口与铰链之外的口袋外缘可变壳，用于适配体积与侧链堆积（非全蛋白补集） |
| ↳ 中央接触评价位点（14 个窗口） | 33（含 2 位重叠） | N 瓣：`9–13`、`15`、`16`、`40–42`、`64–68`、`89–90`、`235`；C 瓣：`105`、`131–135`、`137`、`141`、`163–165`、`189–190`、`214–215` | 31 位仅属接触窗口 + **2 位与铰链重叠（`N105`、`Q235`）**；全部位于可变区内，用于评价两瓣配体可达性 |
| ↳ 铰链保持先验 | 9（含 2 位重叠） | `102–105`、`233–237` | 7 位仅属铰链先验（`102–104`、`233–234`、`236–237`）+ **2 位与接触窗口重叠（`N105`、`Q235`）**，优化时对这 9 位施加保留野生型氨基酸的软偏好，允许突变 |
| Apo 三层开态配对（独立） | 86 个端点残基 | `inner`（861 对）、`middle`（553 对）、`outer`（399 对）跨瓣残基对 | 仅用于无配体态抑制两瓣过早闭合（端点含 73 位可变与 13 位固定），与上述可变区功能分区相互独立 |

接触窗口依据 RbsB–皮质醇袋面朝向与支撑边界选取，排除背向口袋的内部支撑段，同时保留 `40–42`、`64–68`、`105`、`131–135` 等面向较大配体（26 重原子皮质醇）但天然小糖接触稀疏的窗口。每个窗口只需至少一对残基–配体原子达到接触概率要求即停止扣分，既能引导两瓣共同包埋，又避免强迫所有残基同时接触。每个窗口位点配有对齐至 AF3 距离档上缘的逐位距离上限。上述位点与上限均针对 RbsB–皮质醇案例设定，更换骨架或配体时须按目标结构重新定义。

## 3. 双态 Hallucination

### 在整体方法中的定位

Hallucination 通过 AlphaFold 3 主干网络与距离分布头（禁用 Diffusion 与 Confidence 模块）反传序列梯度，调节**局部口袋几何与开闭构象差异**。这一步输出候选序列与粗粒度 token 距离分布，随后由外部完整 AF3 预测根据候选序列生成三维骨架。

### 两个结构目标（`SbpDesignLoss`）

两态共享同一组可编辑序列变量。A3 和 W14 分别读取 `apo`（仅蛋白）和 `holo`（蛋白与配体）的 AF3 距离分布。两者都使用 64 个分箱，63 个边界从 2.3125 Å 到 21.6875 Å，间隔 0.3125 Å。

**A3 · 无配体开态（`apo_loss`）**

对每一跨瓣层 `l` 及其截断宽度 `width_A`，在 63 个边界上线性插值生成 `≤ width_A` 的累积权重 `cdf_l(b)`。每对残基 `(i, j)` 的近距概率为 `q_ij = ∑_b softmax(z_ij)_b · cdf_l(b)`，再在 N 侧与 C 侧端点上做双侧平滑 `logmeanexp` 聚合（`apo_tau = 0.02`）：

```text
obs_l    = 0.5 · mean_i( lme_tau({q_ij}_j) ) + 0.5 · mean_j( lme_tau({q_ij}_i) )
gap_l    = max(0, (obs_l - ceiling_l) / coverage_scale_l)
apo_loss = ∑_l weight_l · gap_l²
```

默认三层权重为 `0.10`（`inner`）、`0.45`（`middle`）与 `0.45`（`outer`）。

**W14 · 配体接触（`holo_loss`）**

对每个口袋窗口 `W_r`（`r = 1..14`）内的位点 `i` 及逐位距离上限 `D_i`，对全 64 档做 `softmax` 后仅累加 `1 ≤ k ≤ last_bin(D_i)` 档概率（首档 `k = 0`，即 `≤ 2.3125 Å`，保留在分母中但不计入接触求和，避免奖励严重原子碰撞）：

```text
q_ia          = ∑_{1 ≤ k ≤ last_bin(D_i)} softmax(z_ia)_k
s_r           = max_{i ∈ W_r, a ∈ ligand} q_ia
deficit_r     = max(0, holo_tau - s_r)
holo_unscaled = mean_r( deficit_r² )
holo_loss     = holo_weight · holo_unscaled
```

预设使用 `holo_tau = 0.50` 和 `holo_weight ≈ 2.7346`。每个窗口取残基与配体原子间的最大接触概率。距离按残基代表原子（通常为 Cβ，甘氨酸为 Cα）与配体重原子计算。W14 为零表示 14 个窗口均达到概率阈值，实际氢键、侧链堆积和碰撞仍需检查三维结构。

### 序列初始化与铰链先验

**初始化只做一次。** 100 个可变位点都从野生型（WT）起步。各氨基酸的初始 logit 加入均值为 0、标准差为 0.03 的独立高斯噪声，WT 通道额外加 1。其余 171 位保持 WT。

**优化时只有 9 个铰链位点持续偏好 WT。** 集合 `H` 包含 `102–105` 和 `233–237`。这些位点允许突变。`N105` 和 `Q235` 同时参与 W14 接触评价。先验在共享序列上每步只计算一次，直接作用于氨基酸概率。

```text
hinge_coefficient = 0.0075
hinge_prior = hinge_coefficient · mean_{h ∈ H} (1 - p_{h, wt})
total_loss  = apo_loss + holo_loss + hinge_prior
```

软阶段的 `p_{h, wt}` 为 WT 概率。硬阶段前向使用离散身份，梯度使用直通估计（STE）。离散评估时，先验等于 0.0075 乘以 9 位中发生突变的比例。

**结构是否达标只看 A3 和 W14。** 先验影响总损失和序列梯度，不计入最大结构违约量。即使铰链有突变，两项结构目标也可以同时达标。

```text
apo_max_violation  = max_l gap_l
holo_max_violation = max_r(deficit_r) / holo_tau
maximum_violation  = max(apo_max_violation, holo_max_violation)
```

### 优化日程

[RbsB–皮质醇预设](../../src/hallucination_lab/applications/sbp/data/rbsb_cortisol.json)和研究中的骨架采样采用相同的 100 步优化日程。两态均使用 `dynamic_argmax` 原子特征，各执行一次初始前向和 10 次 recycle，只对末轮反向传播。

优化采用归一化 SGD，实际学习率按温度缩放。

| 更新步数 | 阶段 | 温度 `T` | 基础学习率 | 实际学习率 |
|---|---|---|---:|---:|
| 1–40 | `raw_to_soft`，线性过渡 | 1.0 | 0.12 | 0.12 |
| 41–80 | `anneal`，阶段内 `j = 1, …, 40` | `0.2 + 0.8 × (1 − j/40)²` | 0.10 | `0.10 × T` |
| 81–100 | `hard_ste` | 0.2 | 0.05 | 0.01 |

### 计算精度与序列选择

| 项目 | Hallucination Lab 内置示例 | RbsB–皮质醇研究中的骨架采样 |
|---|---|---|
| 计算精度 | 自动选择可用的 `balanced_cuda`（前 10 次前向为 `FP16_BF16`，末轮为 TF32），否则使用 Native | 前 10 次前向为 `FP16_PAIR32`（FP16 矩阵运算，FP32 保留配对残差），末轮主干为 BF16，距离头为 FP32 |
| **Final** | 最后一步的离散序列 | 第 100 步的离散序列 |
| **Best** | 第 0–100 步中 `eval_score` 最低的离散序列，同分取最早一步 | 送 AF3 的中间候选取自第 10、20、…、80 步及第 81–99 步。在这些记录中排除野生型，重复序列仅保留首次记录。 |

研究中优先选取两项结构目标均达标的序列（`maximum_violation = 0`），再依次按 `maximum_violation`、总损失和序列的 SHA-256 值升序排列。优化器内部的 **Best** 还会考虑在第 100 步首次出现的非野生型序列。

每条轨迹都将 **Final** 送入 AF3 预测。有中间 **Best** 时，两条序列一起送验。若二者相同，则共用一组预测。

`hl run` 将 **Final** 和 **Best** 写入 `report.md` 与 `sequences.fasta`。如需按研究规则另选中间序列，可从 `history.json` 的 `history` 数组读取 `step`、`sequences`、`score` 和 `terms.maximum_violation`。预设默认保存逐步距离分布（`run.retain_distograms = true`）。详见[软件选优规则](../../docs/developer-guide/math.zh-CN.md)与[输出文件](../../docs/user-guide/results.zh-CN.md)。

## 4. 在配对骨架上做双态逆折叠

本节介绍 RbsB–皮质醇研究后期采用的口袋选区和两态 logits 平均方案。早期批次还比较过其他选区和概率平均方案。

**选择骨架。** 对每条轨迹选出的不同序列，用完整 AF3 预测两态结构。每个状态均执行 10 次 recycle，无额外 MSA 和模板，3 个种子各预测 5 次。选取两瓣折叠完整、充分张开的 `apo` 骨架和闭合且皮质醇位于口袋内的 `holo` 骨架。两者须来自同一条序列，可以来自不同种子。仅 `holo` 含配体。

**确定可编辑位点。** 仅重设计原有 100 个位点中未受保护的位置。保护位点及选区外的残基保留亲本氨基酸。核心接触指所选 `holo` 姿势中残基与配体的最近重原子距离 ≤3 Å。判定互作能否复现时，先确认所选姿势含有该互作，再逐个种子统计。至少 2 个种子须在各自的 5 个样本中有 3 个或更多出现该互作。统计芳香承托时，只计入同时通过双态结构检查的样本。

| 骨架情况 | 采样组 | 保护位点 |
|---|---|---|
| 无复现的芳香承托 | S | 核心接触及复现的侧链极性互作 |
| 有复现的芳香承托 | B | S 的保护位点加上芳香承托位点 |
| 同一有承托的骨架 | C | 只保护芳香承托位点 |

该批次每套选区实际开放 92–99 个位点。早期对照还测试过全部 100 位开放。

**两态共享一条序列。** 每套选区由 [LASErMPNN](https://github.com/polizzilab/LASErMPNN) 和 [LigandMPNN](https://github.com/dauparas/LigandMPNN) 独立采样，各占一半。每个模型在同一条已采样序列的基础上预测下一个位点，将自身的 `apo` 和 `holo` logits 等权平均，按温度 0.15 做一次 softmax，再将采到的同一个氨基酸回填到两态。

```text
z_shared = (z_apo + z_holo) / 2
p_shared = softmax(z_shared / 0.15)
```

开放位点排除 Cys 和未知类型 X，骨架噪声为零，不加额外氨基酸偏好。

准备 LASErMPNN 输入时，先按原子名将皮质醇 26 个重原子的预测坐标映射到 CCD `HCY` 分子图，再用 RDKit 补上 30 个氢原子，保持重原子坐标不变。LASErMPNN 读取配体原子的坐标和元素类型。

上述 logits 平均由外部解码器实现。[LASErMPNN 上游脚本](https://github.com/polizzilab/LASErMPNN/blob/main/run_inference_tied.py)的 `--tied_probability_interpolation_lambda 0.5` 对两态各自经过 softmax 后的概率取平均，两种算法得到的分布通常不同。

## 5. 结构复验与筛选

后期逆折叠方案采用 AF3 复核成熟链。带标签构建的复验和物理检查则用于较早批次中经过筛选的部分候选。

### 成熟链初筛和多种子复核

合并重复序列，剔除亲本和已筛过的序列。对新的无标签成熟链，用 AF3 做 10 次 recycle，不加额外 MSA 或模板。初筛用 1 个种子预测 2 对结构。根据初筛表现选取复核对象，兼顾不同亲本和处于判定边界的候选。

复核用 3 个种子，每个种子预测 5 对。**按相同的种子和采样编号配对 `apo` 与 `holo`。** 先检查基本结构和配体化学，再检查精细几何和双瓣互作。只有同一对预测满足下表全部条件才算通过。至少 2 个种子须各有 3 对或更多通过，才计为复现。无效样本仍计入分母。

| 检查项 | RbsB–皮质醇判据 |
|---|---|
| 两瓣折叠 | 各瓣独立对齐参考结构后 Cα RMSD ≤2.5 Å，二级结构保留率 ≥85%，136–140 位中至少 4 位保持螺旋 |
| 开闭方向 | 对齐 N 瓣，将 C 瓣的位移投影到天然开态（`q = 0`）至闭态（`q = 1`）方向。要求 `apo q ≤ 0.30`、`holo q ≥ 0.70`，偏轴 RMSD 上限为 `max(3 Å, 0.5 × 天然两态位移 RMSD)` |
| 入袋 | 两瓣口袋壁各至少一个残基距配体 ≤4.5 Å，至少 50% 的配体重原子距袋壁 ≤5 Å，配体质心距参考位置 ≤6 Å |
| 双瓣互作 | 排除铰链后，一瓣至少有一个严格氢键，另一瓣有严格氢键、芳香承托或非极性贴合。非极性贴合要求同一残基至少两个非极性侧链原子与至少两个甾体碳原子在 4 Å 内 |
| 配体几何 | 核对 26 个重原子映射和手性。相对皮质醇晶体参考中位数，29 个键长与 48 个键角的最大绝对偏差分别 ≤0.09 Å 和 ≤10°。C4=C5 为 1.27–1.40 Å，C19–C10–C5–C4 二面角为 90–115°，局部共面偏差 ≤12°，蛋白–配体最近重原子距离 ≥2.45 Å |

### 带标签构建复验和物理检查

人工选出候选后，按实际表达构建（起始 Met、271 个成熟残基和 C 端 His₆ 标签）重复预测，每个候选用 3 个种子，每个种子预测 5 对。用构建序列替换同长度共用 MSA 的查询行，两态使用同一份 MSA，AF3 执行 10 次 recycle，关闭模板。位点换算回成熟链编号。构建和 MSA 同时改变，两轮差异无法单独归因于其中一项。

带标签构建通过基础结构与化学复验后，再进行物理检查。对代表性 `holo` 姿势用 PLACER 重采样 50 次，计算配体重原子 RMSD 时考虑对称等价原子，再以 2 Å 为截断值做完全连接聚类。两个最大簇中，至少有一个簇包含 3 个或更多样本，且簇中心距原姿势的配体重原子 RMSD ≤2 Å。用 OpenMM 分别对原姿势和合格簇代表做两步松弛，两步均保留骨架约束，第二步放开配体。原姿势和合格簇代表在松弛后均须满足以下两项条件，候选才列为优先。

- 对齐口袋后，两种姿势的配体重原子 RMSD 相对各自松弛前的坐标均 ≤1 Å。每种姿势中，缺少极性互作补偿的埋藏皮质醇氧原子最多 1 个。
- 两种姿势均保留双瓣互作并符合配体几何要求。带标签的 AF3 预测也须在同一对结构中同时复现这两项。

PoseBusters、MMFF94s 张力与 Rosetta `beta_genpot` 评分用于提示复核。结合亲和力、选择性、真实开闭响应和表达性能仍需实验验证。

## 参考文献

- Abramson, J. et al. Accurate structure prediction of biomolecular interactions with AlphaFold 3. *Nature* **630**, 493–500 (2024). [doi:10.1038/s41586-024-07487-w](https://doi.org/10.1038/s41586-024-07487-w) · [GitHub](https://github.com/google-deepmind/alphafold3)
- Fry, B., Slaw, K. & Polizzi, N. F. Zero-shot design of drug-binding proteins via neural iterative selection–expansion. *Nature* **656**, 237–249 (2026). [doi:10.1038/s41586-026-10670-w](https://doi.org/10.1038/s41586-026-10670-w) · [GitHub](https://github.com/polizzilab/LASErMPNN)
- Bjorkman, A. J. & Mowbray, S. L. Multiple open forms of ribose-binding protein trace the path of its conformational change. *J. Mol. Biol.* **279**, 651–664 (1998). [RCSB 1URP](https://www.rcsb.org/structure/1URP) · [doi:10.1006/jmbi.1998.1785](https://doi.org/10.1006/jmbi.1998.1785)
- Bjorkman, A. J. et al. Probing protein-protein interactions: the ribose-binding protein in bacterial transport and chemotaxis. *J. Biol. Chem.* **269**, 30206–30211 (1994). [RCSB 2DRI](https://www.rcsb.org/structure/2DRI) · [PubMed 7982928](https://pubmed.ncbi.nlm.nih.gov/7982928/)
- Berntsson, R. P.-A., Smits, S. H. J., Schmitt, L., Slotboom, D.-J. & Poolman, B. A structural classification of substrate-binding proteins. *FEBS Lett.* **584**, 2606–2617 (2010). [doi:10.1016/j.febslet.2010.04.043](https://doi.org/10.1016/j.febslet.2010.04.043)
- Scheepers, G. H., Lycklama a Nijeholt, J. A. & Poolman, B. An updated structural classification of substrate-binding proteins. *FEBS Lett.* **590**, 4393–4401 (2016). [PubMed 27714801](https://pubmed.ncbi.nlm.nih.gov/27714801/)
- Johnson, J. M. & Church, G. M. Predicting ligand-binding function in families of bacterial receptors. *Proc. Natl. Acad. Sci. USA* **97**, 3965–3970 (2000). [PMC18125](https://pmc.ncbi.nlm.nih.gov/articles/PMC18125/)
- Isberg, V. et al. Generic GPCR residue numbers — aligning topology maps while minding the gaps. *Trends Pharmacol. Sci.* **36**, 22–31 (2015). [PubMed 25541108](https://pubmed.ncbi.nlm.nih.gov/25541108/)
- 图 2 对应的公开配体大小接触统计见 [ligand_size_contacts.tsv](data/ligand_size_contacts.tsv)（[2DRI](https://www.rcsb.org/structure/2DRI) A 链全部 271 位）和 [ligand_size_observations.tsv](data/ligand_size_observations.tsv)，可通过 `complex_id` 与 124 个公开复合物索引 [complexes.tsv](data/complexes.tsv) 关联。对齐口径、阈值说明与早期归档分析见[公开统计](data/README.zh-CN.md)。

[Multi-state Design](README.zh-CN.md) · [公开统计](data/README.zh-CN.md) · [数学定义](../../docs/developer-guide/math.zh-CN.md) · [English](method.md)
