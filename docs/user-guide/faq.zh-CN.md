# 常见问题

<details>
<summary>AI 提示词 · 排查并修复错误</summary>

```text
结合当前文档、任务配置和运行状态/日志定位我提供的 Hallucination Lab 错误。
修复项目内配置或依赖问题并保留已有运行，随后仅重跑失败的只读检查
（`hl doctor --json`、`hl check <文件> --json` 或 `hl status <目录> --json`），
未经要求不启动 GPU 运行。汇报原因、改动、验证输出和未决问题。
```

</details>

## 终端提示找不到 `hl`

在仓库根目录激活 `.venv` 并自检：

```bash
source .venv/bin/activate
hl doctor
```

**AI 提示词 · 激活环境并自检**

```text
在 Hallucination Lab 仓库根目录激活 .venv，只读执行 `hl doctor --json`。回报 `status`、`native`、`cuda`、`weights_path` 和 `message`，不要修改文件或启动运行。
```

如果 `.venv` 不存在，确认当前在仓库根目录，并先完成[安装与自检](../getting-started/install.zh-CN.md)。

## `hl doctor` 显示 `Check only` 或看不到 GPU

- 在集群上，请进入分配到的 GPU 计算节点后再运行 `hl doctor`，不要停留在登录节点。
- 检查 `CUDA_VISIBLE_DEVICES`（空值或 `-1` 会屏蔽 GPU）和 `JAX_PLATFORMS`（首位设为 `cpu` 会跳过 GPU 检测）。
- 核对 NVIDIA 驱动版本（Native JAX 需要 `>= 525`，可选原生 CUDA 需要 `>= 580`）。

## 找不到输入文件，或 `hl check` 报配置错误

运行 `hl check my-run.toml`，按提示核对实际解析的路径和报错字段。

**AI 提示词 · 仅检查配置**

```text
在仓库根目录激活 .venv 并执行 `hl check my-run.toml --json`。回报 `inputs`、`backend`、`output_dir`、`ready` 和 `message`（或全部校验错误），不要启动运行。
```

常见原因：

- **相对路径基准**：输入文件路径相对于 **TOML 文件所在目录**，不是当前终端目录。
- **无扩展名文件**：TOML 同目录下若已存在同名无扩展名文件，会优先按文件读取，而非直接当作序列。
- **字段冲突或不完整**：未知字段、`base_dir`、混用 `input = "example"` 与自定义输入，或缺少必填自定义输入都会被 `hl check` 拦截。见[任务配置](inputs.zh-CN.md)。

## 重名运行生成了 `runs/<name>-1`，或 `hl init` 提示文件已存在

- `hl run` 不会覆盖已有结果目录。不带 `--resume` 重复运行同名任务会自动编号为 `runs/<name>-1/`、`runs/<name>-2/`。想区分不同实验时请复制配置并修改 `name`；想继续未完成的运行请加 `--resume`。
- `hl init` 不会覆盖已存在的 `.toml` 文件，请更换 `--name` 或用 `-o new-name.toml`。

<details>
<summary>AI 提示词 · 保留旧结果并另存配置</summary>

```text
检查我指定的任务 TOML 和已有输出目录，不修改原有运行。将其复制为使用未占用 `name`
的新 TOML，激活 .venv 并运行 `hl check <新文件> --json` 确认 `inputs` 一致。返回新配置
路径和 `output_dir`，暂不运行。
```

</details>

## 还没看到 `report.md`，或任务提前停止

`report.md` 在一次尝试结束时写出。运行中或刚中断/失败时，用 `hl status` 查询实时进度：

```bash
hl status runs/my-run
```

**AI 提示词 · 只读查询进度**

```text
在仓库根目录激活 .venv，只读执行 `hl status runs/my-run --json`（或我指定的目录）。回报 `status`、步数进度、`liveness` 及失败时的 `error`，不要重新提交或启动任务。
```

## `--resume` 拒绝续跑

| 原因 | 处理方式 |
| --- | --- |
| 存在多个同名目录（如 `runs/my-run`、`runs/my-run-1`） | 显式指定目录：`hl run my-run.toml --resume runs/my-run-1`。 |
| TOML 设置、输入文件或后端被修改 | 恢复原配置/输入，或不带 `--resume` 开启一次新运行。 |
| 仍有进程在写入该目录（`Liveness alive`） | 等待当前进程结束。 |
| 原运行使用了内存中的 Python 回调 | 续跑要求可导入的 `ExtensionRef` 扩展，见 [Python API](../reference/api.zh-CN.md)。 |
| 底层 `hallucination-lab` / 批处理报错（`INTEGRITY` 退出 `4`、`DESTINATION` 退出 `3`、`CONFIG` 退出 `2`） | 在原目录路径续跑（不要移动目录）、保持同一批次目录只有一个写入进程、核对快照哈希，并保证展开后的 `task_id` 不超过 128 字符。见[命令行参考](../reference/cli.zh-CN.md)。 |

## Final 和 Best 完全一样正常吗？

正常。最后一步也可以刚好拿到最优分，分数并列时取最早出现的步骤。先对照 `report.md` 中的步号，再比较序列。

## 运行回退到 JAX 而未使用原生 CUDA

满足以下任一条件时，原生 CUDA 会回退到 JAX（若固定了 `--backend cuda`，则在 `hl check` / 启动前直接报错）：

- 可选 CUDA 库或经校验的导出权重缺失/被禁用（`HALLUCINATION_LAB_CUDA_DIR`、`HALLUCINATION_LAB_DISABLE_CUDA=1`）、驱动 `< 580`、GPU `sm_*` 与编译目标不一致，或权重为压缩（`.zst`）/分片文件而非单个未压缩 `af3.bin`。
- `model.num_msa > 1024`
- `run.return_aux_embeddings = true`
- `recycle_count > 0` 且 `recycle_grad_mode = "full"`
- `recycle_count > 0`、`model.num_msa > 1` 且 `model.msa_sampling = "af3"`（在 CUDA 上使用多轮多行 MSA 时需设为 `model.msa_sampling = "fixed"`）

可在 `report.md` 或 `summary.json` 中查看 `Actual backend` 和 `Fallback reason` 核对实际后端。详见 [CUDA 配置](../../cuda/README.zh-CN.md)。

## 只设置 `JAX_PLATFORMS=cuda` 时原生 CUDA 报错

当 `recycle_count = 0`、`model.msa_sampling = "af3"` 且激活多行 MSA 时，AF3 Gumbel MSA 行采样会调用 JAX 的 CPU 设备（`jax.devices("cpu")[0]`）。单行 MSA 和 `model.msa_sampling = "fixed"` 不走该路径。

请改为 `JAX_PLATFORMS=cuda,cpu`，保持 CUDA 为主后端同时让 CPU 设备可见。见 [CUDA 配置](../../cuda/README.zh-CN.md)。

## GPU 显存不足（OOM）

- **单次运行**：在较大复合物上，Native JAX（`--backend native`）即使开启 `remat_pairformer = true` 和 `remat_recycle = true` 也可能显存不足；可用时优先使用默认 `auto` / `cuda` 后端，见[参数参考](../reference/parameters.zh-CN.md)。
- **混合 JAX 与 CUDA 的底层批处理**（`hallucination-lab batch`）：若进程尚未导入 `jax` 且未设置 `XLA_PYTHON_CLIENT_ALLOCATOR`，`batch` 会自动将其设为 `platform` 以便任务间归还显存。若已提前导入 `jax` 或设置了其他分配器，请在新进程中运行或提前设置 `XLA_PYTHON_CLIENT_ALLOCATOR=platform`，或将纯 CUDA 与纯 JAX 队列分开运行。见[命令行参考](../reference/cli.zh-CN.md)。

## 相同种子在不同缓存或后端下结果略有差异

- 默认 XLA 自动调优在空的编译缓存之间可能产生细微的 FP32 差异，在第 0 步附近翻转离散 `argmax`。复用同一编译缓存或设置 `XLA_FLAGS="--xla_gpu_autotune_level=0"` 可保持一致。
- `balanced_cuda` 在循环前缀使用 FP16/BF16、最终可微步使用 TF32，因此与 Native JAX 不会逐位一致。详见[数学定义](../developer-guide/math.zh-CN.md)。

## 不支持的输入

任务配置支持 20 种标准未修饰氨基酸、单分子 `.sdf` 文件（仅读取分子图与立体信息，不支持多记录 SDF、断开片段、三维坐标和附加属性）、`ccd:代码`、`smiles:...`、`user_ccd`，以及在完整 `version = 1` 配置中提供用户 MSA 和模板。见[任务配置](inputs.zh-CN.md)和[参数参考](../reference/parameters.zh-CN.md)。

---

[安装与自检](../getting-started/install.zh-CN.md) · [任务配置](inputs.zh-CN.md) · [运行与批处理](running.zh-CN.md) · [读懂结果](results.zh-CN.md)
