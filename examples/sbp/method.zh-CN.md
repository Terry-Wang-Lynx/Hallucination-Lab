# SBP Design 方法

[SBP Design](README.zh-CN.md) · [项目主页](../../README.zh-CN.md) · [核心数学原理](../../docs/core-math.md) · [公开统计](data/README.md) · [English](method.md)

本页与 SBP Design、项目主页为中文，页内链接的核心数学原理文档和公开统计数据说明页为英文，`.tsv` 链接指向原始数据表。

SBP Design 以溶质结合蛋白（SBP）为骨架，目标是让蛋白质响应小分子结合而改变构象。我们以大肠杆菌核糖结合蛋白（RbsB）和皮质醇（CCD `HCY`）为例，分别考虑无配体（`apo`）和有配体（`holo`）两种状态。

Hallucination Lab 仅内置双态 Hallucination 步骤（`hallucination-lab-sbp`），输出候选序列和距离分布，不生成三维原子坐标。选区、完整 AlphaFold 3 结构预测、LASErMPNN 逆折叠和结构筛选均在外部工具中完成。命令行与 Python 用法见 [SBP Design](README.zh-CN.md)。

<p align="center"><img src="figures/sbp-pipeline.svg" width="100%" alt="SBP Design 六步流程图：先确定选区，在 Hallucination Lab 内完成双态 Hallucination 输出序列，随后经外部工具依次进行 AF3 三维结构预测、LASErMPNN 核心逆折叠、AF3 无额外 MSA 初筛与带 MSA 复核。"></p>

## 1. 设计原理

许多溶质结合蛋白具有双瓣（捕蝇草型）折叠，N 端结构域（N 瓣）与 C 端结构域（C 瓣）由跨瓣铰链相连。在 RbsB 类骨架中，晶体结构呈现无配体开放态（`apo`，[1URP](https://www.rcsb.org/structure/1URP)）与结合天然 β-D-吡喃核糖的闭合态（`holo`，[2DRI](https://www.rcsb.org/structure/2DRI)）；在生物传感器设计中，目标是让新配体同样偶联这类开闭构象变化（不同 SBP 家族的构象变化幅度与机制存在差异，并非所有 SBP 都呈现相同开闭行为）。

面向新小分子改造 RbsB 类骨架时，需要同时平衡口袋体积、口袋形状与开闭构象差异：

- **体积与形状。** 天然核糖仅有 10 个重原子，而皮质醇（[HCY](https://www.rcsb.org/ligand/HCY)）含 26 个重原子且骨架刚性更强；重塑口袋时需留出空间并在两瓣间分布合理接触，同时保持两瓣核心折叠完整。
- **开闭构象差异。** 若仅追求闭态配体接触，存在无配体时也趋于闭合的风险；若只强调开态分开，配体则可能定位不稳或脱离其中一瓣。

为此，本方法将粗粒度构象塑形与全原子序列重设计分开：双态距离分布 Hallucination 用于调节局部口袋几何，产出候选序列以供外部 AF3 预测成对开闭三维骨架；[LASErMPNN](https://github.com/polizzilab/LASErMPNN) 在成对三维骨架上执行核心序列重设计；最后经无额外 MSA 与带 MSA 两阶段 [AlphaFold 3](https://github.com/google-deepmind/alphafold3) 预测筛选与复核，再进入实验验证。

## 2. 可变区、互作窗口与结构等价位置

<p align="center"><img src="figures/sbp-rbsb-structure.png" width="100%" alt="大肠杆菌 RbsB A 链公开晶体结构示意图：图 A 将开放态 1URP 与闭合态 2DRI 按 N 瓣对齐以展示 C 瓣绕铰链的开闭运动；图 B 在闭合态 2DRI 上标注固定核心、外围可变壁、接触评价窗口、铰链先验及重叠位点 N105 与 Q235。"></p>

*图 1：大肠杆菌 RbsB（A 链）公开晶体结构示意。图 A 按 N 瓣对齐开放态 [1URP](https://www.rcsb.org/structure/1URP) 与闭合态 [2DRI](https://www.rcsb.org/structure/2DRI)，展示 C 瓣绕铰链的开闭摆动与天然核糖所在的结合裂隙；图 B 在闭合态 2DRI 上展示 RbsB–皮质醇整体选区与铰链/接触重叠位点 `N105`、`Q235`（天然核糖仅作裂隙位置参照，并非皮质醇复合物）。*

### 跨骨架结构等价位置与通用编号构想

SBP 按三维拓扑可划分为若干结构簇，同簇成员在两瓣核心二级结构与跨瓣铰链连接方式上高度一致（Berntsson 等，2010；Scheepers 等，2016；Johnson & Church，2000）。借鉴 GPCRdb 通用编号（Isberg 等，2015）以保守结构段为锚点的思路，面向近缘 SBP 的通用编号构想以瓣内稳定二级结构为基准、将短连接环按两端拓扑定位，并把配体接触频率作为下游注释而非编号依据。Hallucination Lab 不内置通用编号或自动选区工具。

### 公开结构统计证据

我们在来自 **117 个公开 PDB 条目的 124 个天然转运 SBP 主口袋复合物**（62 个 70% 序列簇、53 种配体；拆分为近缘 62 个 [35 簇，糖/多元醇为主] 与较远 62 个 [28 簇，含核苷/氨基酸/芳香酸等；1 簇跨组]）上核验了接触位置共识与逐位距离。残基对应仅基于全部覆写为 `ALA` 的 Cα 坐标执行正反向整链及独立分瓣对齐（`≤ 3.0 Å`），氨基酸身份、配体坐标与接触状态均不参与映射。原始观测、口径敏感性、留簇复核与复算脚本（`python3 examples/sbp/data/recompute.py --check`）见 [公开结构统计数据](data/README.md)。

<p align="center"><img src="figures/sbp-public-atlas-evidence.svg" width="100%" alt="124 个公开 SBP 复合物的结构统计图：图 A 对比近缘 62 与较远 62 在 13 个近缘高频位点、3 个弱接触窗口位点与 1 个远缘反例 P237 上的 70% 簇等权接触率及映射分母；图 B 区分全部可靠映射（未预筛）与直接接触子集的逐位 Cβ/Cα 配体距离分布及逐位 AF3 上限。"></p>

*图 2：124 个公开天然转运 SBP 复合物的结构等价接触与逐位距离统计。图 A 为纯几何对齐下的 70% 簇等权接触率（`≤ 4.5 Å`）与 `接触/映射` 分母（红 `!` 表示较远组映射不足 50%）；图 B 区分全部可靠映射的未筛选 `Cβ/Cα` 距离（近缘蓝圈、较远橙菱形）与直接接触子集（深蓝粗条）及逐位 AF3 上限 `D_i`（红竖线）。*

- **近缘糖类亚家族存在稳定的 13 对共享接触位点，但不构成跨全家族普适规律。** 近缘 62 复合物在未加权、70% 簇等权及 RbsB（[2DRI](https://www.rcsb.org/structure/2DRI)）/AlsB（[8WL7](https://www.rcsb.org/structure/8WL7)）单双参考口径下均稳定识别同一组 13 对高频位点；在额外引入的无配体开放态结构（`1URP`、[8WL5](https://www.rcsb.org/structure/8WL5)）与对应闭态构成的四种开闭组合中，独立分瓣对齐全部找回 `13/13`（整链一致则丢失局部对应）。骨架位置等价并不等同于侧链化学类型保守或结合亲和力可迁移。
- **扩展到较远 SBP 与非糖配体时，映射覆盖与接触位点显著分化。** 高频位点数在全部 124 复合物中随口径变动于 `11–13` 位，在较远 62 复合物单算时降至 `4–11` 位；如 `F164` 在较远组有 `54/62` 无法可靠映射，`N190` 与 `R141` 在氨基酸/芳香酸复合物中几乎退出接触，而 `P237/P272` 则反向从近缘 `0/62`（重原子簇等权中位 `7.53 Å`）升至较远 `31/47`（中位 `4.36 Å`，氨基酸 `16/16`、芳香酸 `14/14`）。
- **逐位距离呈位点特征而非统一尺度，且须区分未另按接触预筛的映射与条件接触。** 经 `≤ 4.5 Å` 筛选得到的窄重原子距离属于阈值截断，不构成距离保守的独立证据。在已纳入主口袋复合物的全部可靠映射（不另按逐位接触筛选）上，近缘核心位点的 `Cβ/Cα` 距离呈清晰分层（70% 簇等权中位如 `N190` `3.54 Å`、`D89` `4.77 Å`、`R141` `8.08 Å`），但在较远组及弱窗口位点（`N41`、`N64`、`N105`）明显展宽或远离；直接接触条件下，同位点 `rep_nearest_A` 亦受侧链影响（`141` 位簇等权中位：近缘 Arg `8.08 Å` vs 较远 Phe `7.01 Å`，对应 `rep_real_A` 为 `8.08 Å` vs `7.11 Å`）。因此逐位 AF3 上限仅作粗粒度可达性约束，不能替代全原子三维预测与筛选（纳入规则、口径敏感性与留簇检验详情见 [数据说明](data/README.md)）。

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
| ↳ 铰链保持先验 | 9（含 2 位重叠） | `102–105`、`233–237` | 7 位仅属铰链先验（`102–104`、`233–234`、`236–237`）+ **2 位与接触窗口重叠（`N105`、`Q235`）**，轻度约束铰链不发生不必要漂移 |
| Apo 三层开态配对（独立） | 86 个端点残基 | `inner`（861 对）、`middle`（553 对）、`outer`（399 对）跨瓣残基对 | 仅用于无配体态抑制两瓣过早闭合（端点含 73 位可变与 13 位固定），与上述可变区功能分区相互独立 |

接触窗口依据 RbsB–皮质醇袋面朝向与支撑边界选取，排除背向口袋的内部支撑段，同时保留 `40–42`、`64–68`、`105`、`131–135` 等面向较大配体（26 重原子皮质醇）但天然小糖接触稀疏的窗口。每个窗口只需至少一对残基–配体原子达到接触概率要求即停止扣分，既能引导两瓣共同包埋，又避免强迫所有残基同时接触。每个窗口位点配有对齐至 AF3 距离档上缘的逐位距离上限。上述位点与上限均针对 RbsB–皮质醇案例设定，更换骨架或配体时须按目标结构重新定义。

## 3. 双态 Hallucination

### 在整体方法中的定位

Hallucination 通过 AlphaFold 3 主干网络与距离分布头（禁用 Diffusion 与 Confidence 模块）反传序列梯度，微调**局部口袋几何与开闭构象差异**。由于距离分布刻画的是粗粒度 token 间距而非全原子侧链堆积或氢键几何，Hallucination 输出候选序列与距离分布——供外部完整 AF3 预测三维骨架——而不是直接产出最终序列或坐标。

### 数学目标（`SbpDesignLoss`）

共享的可编辑序列变量同时绑定到 `apo`（仅蛋白）与 `holo`（蛋白 + 配体）两个状态。内置损失在 AF3 64 档距离分布（63 个分档边界覆盖 `2.3125–21.6875 Å`，步长 `0.3125 Å`）上组合三个可微项：

1. **Apo 分层开态损失（`apo_loss`）。** 对每一跨瓣层 `l` 及其截断宽度 `width_A`，在 63 个边界上线性插值生成 `≤ width_A` 的累积权重 `cdf_l(b)`。每对残基 `(i, j)` 的近距概率为 `q_ij = ∑_b softmax(z_ij)_b · cdf_l(b)`，再在 N 侧与 C 侧端点上做双侧平滑 `logmeanexp` 聚合（`apo_tau = 0.02`）：

```text
obs_l    = 0.5 · mean_i( lme_tau({q_ij}_j) ) + 0.5 · mean_j( lme_tau({q_ij}_i) )
gap_l    = max(0, (obs_l - ceiling_l) / coverage_scale_l)
apo_loss = ∑_l weight_l · gap_l²
```

默认三层权重为 `0.10`（`inner`）、`0.45`（`middle`）与 `0.45`（`outer`）。

2. **Holo 口袋接触损失（`holo_loss`）。** 对每个口袋窗口 `W_r`（`r = 1..14`）内的位点 `i` 及逐位距离上限 `D_i`，对全 64 档做 `softmax` 后仅累加 `1 ≤ k ≤ last_bin(D_i)` 档概率（首档 `k = 0`，即 `≤ 2.3125 Å`，保留在分母中但不计入接触求和，避免奖励严重原子碰撞）：

```text
q_ia          = ∑_{1 ≤ k ≤ last_bin(D_i)} softmax(z_ia)_k
s_r           = max_{i ∈ W_r, a ∈ ligand} q_ia
deficit_r     = max(0, holo_tau - s_r)
holo_unscaled = mean_r( deficit_r² )
holo_loss     = holo_weight · holo_unscaled
```

默认参数为 `holo_tau = 0.50`、`holo_weight ≈ 2.7346`。

3. **铰链保持先验（`hinge_prior`）。** 在可变铰链位点集合 `H` 上惩罚偏离野生型氨基酸的概率（`hinge_coefficient = 0.0075`）：

```text
hinge_prior = hinge_coefficient · mean_{h ∈ H} (1 - p_{h, wt})
```

优化阶段按日程参数 `hard ∈ {0, 1}` 在软概率与直通估计（STE）硬独热间切换；纯硬评估阶段直接使用离散序列。

总目标为 `total_loss = apo_loss + holo_loss + hinge_prior`，同时输出归一化最大违约诊断项：`apo_max_violation = max_l gap_l`、`holo_max_violation = max_r(deficit_r) / holo_tau` 与 `maximum_violation = max(apo_max_violation, holo_max_violation)`。

### 日程、软件输出与三维结构衔接

默认采用 100 步三阶段日程（`40` 步线性 `raw_to_soft` → `40` 步二次退火 `anneal`，温度 `1.0 → 0.2` → `20` 步 `hard_ste`），配合 `R = 10` 轮 recycle（仅最后一轮求梯度，`last_only`）、`dynamic_argmax` 原子特征与归一化 `SGD`。默认使用引擎 `balanced_cuda` 后端（前几轮不求梯度用 `FP16/BF16`，最后一轮求梯度用 `TF32`，支持命令行按需切换精度）。

运行结束后，软件保存最后一步 `final` 与全程纯硬评分最低的 `best`（平局取最早步），并导出轨迹记录与距离分布。由于 Hallucination Lab 不运行 Diffusion 模块，**必须将导出的候选序列送入外部完整 AlphaFold 3**（通常在无额外 MSA、无模板条件下多随机种子预测），以获得三维 `apo` 与 `holo` 骨架及配体坐标；确认两瓣完整、具备开闭差异且配体位于裂隙后，再挑选成对骨架进入逆折叠。

## 4. 逆折叠（`LASErMPNN`）

序列重设计是整个 SBP Design 流程的核心环节。距离分布 Hallucination 只能调节粗粒度口袋形状与开闭倾向，缺少全原子侧链堆积和精细配体相互作用建模；[LASErMPNN](https://github.com/polizzilab/LASErMPNN)（Fry, Slaw & Polizzi, *Nature* 2026）基于蛋白主链与小分子原子环境联合采样氨基酸与侧链，目标是在给定三维骨架上设计化学互补、堆积更合理的口袋序列。

在双态 SBP 流程中，LASErMPNN 作为外部工具以双态耦合解码模式运行（`run_inference_tied.py`）：

- **双态输入与配体质子化。** 每条入选骨架提供外部 AF3 预测的 `apo`（仅蛋白）与 `holo`（蛋白 + 配体）两份三维 PDB 坐标。由于 LASErMPNN 训练于质子化复合物，输入配体须按目标质子化状态补全氢原子与成键连接（CONECT）信息。
- **双态耦合解码。** `run_inference_tied.py` 接受两个 PDB 位置参数并支持 `--fix_beta` 掩码，线性混合两态氨基酸概率以采样同一条共享序列，同时在两态各自适配侧链。注意该上游脚本默认 `--tied_probability_interpolation_lambda` 为 `0.0`，实现两态等权时须显式传入 `--tied_probability_interpolation_lambda 0.5`（例如配合低温 `0.15` 与零骨架噪声）。
- **两类互补选区策略。**
  - *核心保护组*：锁定亲本 `holo` 结构中形成核心近距接触或可重复侧链互作的关键残基，重设计其余可变位点，力求在保留既有识别基序的同时改善周边堆积。
  - *全可变组*：开放全部既定可变位点，在初始接触基序尚不理想时提供更宽的序列探索空间。

**结果解读。** 采样序列按完整序列去重（排除野生型与亲本），可按突变数与来源骨架追踪。需注意，逆折叠分数以固定输入骨架为前提，化学互补与开闭构象均属于**设计目标而非保证**；重设计序列必须经独立结构预测检验。

## 5. 双阶段结构预测筛选与复核

逆折叠产生的候选序列在外部完整 AlphaFold 3 中经历两个互补阶段。

### 阶段 A：AF3 无额外 MSA（query-only）初筛与多种子复现

在空 paired/unpaired MSA 且无模板条件下预测 `apo` 与 `holo`，在减少外部同源输入信息的情况下检查模型对两瓣折叠、开闭差异与入袋几何的预测。需注意，query-only 预测仍受 AF3 训练先验影响，不能视作脱离模型先验的物理证明。工程上通常先用少量种子初筛剔除明显折叠异常或无开闭差异的序列，再对入围序列做多种子重复预测以检查跨种子复现性。

筛选分为五项独立检查（具体阈值须结合目标骨架与配体单独校准，不可当作跨体系通用标准）：

1. **分瓣折叠完整性。** N 瓣与 C 瓣各自对齐参考晶体的 Cα RMSD 及二级结构保留率（DSSP），检查突变是否破坏局部折叠。
2. **开闭投影（`q`）与偏轴残差。** 固定对齐 N 瓣后，将 C 瓣位移投影到天然开态（`q = 0`）至闭态（`q = 1`）的运动方向上衡量开闭程度（`apo` 趋近 `0`，`holo` 趋近 `1`），并以垂直于主轴的偏轴 RMSD 识别扭转或非天然形变。
3. **口袋包埋与位置。** 两瓣袋壁是否同时接触配体、配体重原子受袋壁覆盖的比例，以及配体质心相对参考口袋的偏移。
4. **配体化学有效性。** 蛋白–配体间无严重原子碰撞、共价键长处于合理区间且配体手性与立体化学保持正确。
5. **可选物理诊断。** 配体姿势重采样、能量松弛、包埋未配对极性原子检查或独立共折叠预测模型可提供补充结构线索，服务于人工复核而非替代实验证明。

### 阶段 B：AF3 带 MSA 复核与人工综合判断

在关闭模板、提供同源 MSA（且 query 序列与候选序列完全一致）的条件下重新预测 `apo` 与 `holo`，将带同源信息的预测结果与 query-only 结果对照：

- **无额外 MSA（query-only）** 减少外部同源序列输入，主要观察候选序列在 AF3 自身先验下的预测表现。
- **带 MSA** 引入天然同源家族的共进化信息；视同源谱组成与突变程度不同，MSA 既可能提高折叠预测的置信度，也可能相对 query-only 预测改变构象偏好（在 `apo` 打开或 `holo` 闭合任一端产生偏移）。

带 MSA 预测结果须完整执行与阶段 A 相同的五项检查，再经**人工综合判断**筛选：

1. **分瓣折叠完整性。** 复核 N/C 两瓣各自对齐参考晶体的 Cα RMSD 与 DSSP 二级结构保留率，确认引入同源信息后未暴露局部塌陷或二级结构失稳。
2. **开闭投影（`q`）与偏轴残差。** 同样按 N 瓣对齐计算 `apo`/`holo` 的开闭投影 `q` 与偏轴 RMSD，并与阶段 A 对照，识别 MSA 引入的开态偏闭、闭态偏开或域间扭转偏移。
3. **口袋包埋与位置。** 复查两瓣同时接触、配体原子覆盖比例与质心偏移，检查带 MSA 后配体是否滑出主口袋或失去单侧瓣壁包埋。
4. **配体化学有效性。** 复查蛋白–配体原子碰撞、共价键长及手性/立体化学完整性。
5. **可选物理诊断。** 结合姿势重采样、能量松弛、包埋未配对极性原子检查或独立共折叠预测结果补充结构线索。
6. **人工综合判断。** 对照阶段 A 与阶段 B 的多种子三维结构及上述五项指标，逐条目视核查口袋接触模式、氢键与极性互补、配体朝向一致性与开闭运动方向，权衡两阶段一致性与潜在 MSA 偏移后，筛选优先进入湿实验验证的候选序列。

所有计算指标仅构成筛选假设；真实结合亲和力、选择性、构象响应幅度及蛋白表达纯化均需以实验结果为准。

## 参考文献

- Abramson, J. et al. Accurate structure prediction of biomolecular interactions with AlphaFold 3. *Nature* **630**, 493–500 (2024). [doi:10.1038/s41586-024-07487-w](https://doi.org/10.1038/s41586-024-07487-w) · [GitHub](https://github.com/google-deepmind/alphafold3)
- Fry, B., Slaw, K. & Polizzi, N. F. Zero-shot design of drug-binding proteins via neural iterative selection–expansion. *Nature* **656**, 237–249 (2026). [doi:10.1038/s41586-026-10670-w](https://doi.org/10.1038/s41586-026-10670-w) · [GitHub](https://github.com/polizzilab/LASErMPNN)
- Bjorkman, A. J. & Mowbray, S. L. Multiple open forms of ribose-binding protein trace the path of its conformational change. *J. Mol. Biol.* **279**, 651–664 (1998). [RCSB 1URP](https://www.rcsb.org/structure/1URP) · [doi:10.1006/jmbi.1998.1785](https://doi.org/10.1006/jmbi.1998.1785)
- Bjorkman, A. J. et al. Probing protein-protein interactions: the ribose-binding protein in bacterial transport and chemotaxis. *J. Biol. Chem.* **269**, 30206–30211 (1994). [RCSB 2DRI](https://www.rcsb.org/structure/2DRI) · [PubMed 7982928](https://pubmed.ncbi.nlm.nih.gov/7982928/)
- Berntsson, R. P.-A., Smits, S. H. J., Schmitt, L., Slotboom, D.-J. & Poolman, B. A structural classification of substrate-binding proteins. *FEBS Lett.* **584**, 2606–2617 (2010). [doi:10.1016/j.febslet.2010.04.043](https://doi.org/10.1016/j.febslet.2010.04.043)
- Scheepers, G. H., Lycklama a Nijeholt, J. A. & Poolman, B. An updated structural classification of substrate-binding proteins. *FEBS Lett.* **590**, 4393–4401 (2016). [PubMed 27714801](https://pubmed.ncbi.nlm.nih.gov/27714801/)
- Johnson, J. M. & Church, G. M. Predicting ligand-binding function in families of bacterial receptors. *Proc. Natl. Acad. Sci. USA* **97**, 3965–3970 (2000). [PMC18125](https://pmc.ncbi.nlm.nih.gov/articles/PMC18125/)
- Isberg, V. et al. Generic GPCR residue numbers — aligning topology maps while minding the gaps. *Trends Pharmacol. Sci.* **36**, 22–31 (2015). [PubMed 25541108](https://pubmed.ncbi.nlm.nih.gov/25541108/)
- 公开 SBP 主口袋统计所用的 124 个复合物（来自 117 个公开 RCSB PDB 条目，含闭态参考 [2DRI](https://www.rcsb.org/structure/2DRI) 与 [8WL7](https://www.rcsb.org/structure/8WL7)）完整索引见 [complexes.tsv](data/complexes.tsv)；开闭态跨构象转移对照另使用无配体开放态结构 [1URP](https://www.rcsb.org/structure/1URP) 与 [8WL5](https://www.rcsb.org/structure/8WL5)（不属于上述 117 个 PDB / 124 个复合物清单，见 [open_closed_transfer.tsv](data/open_closed_transfer.tsv) 与 [数据说明](data/README.md)）。
