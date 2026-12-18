# 口袋改造

[示例](../README.zh-CN.md) · [项目主页](../../README.zh-CN.md) · [English](README.md)

示例 [`ntf2_caffeine.toml`](ntf2_caffeine.toml) 以 NTF2 蛋白为骨架并固定小分子咖啡因，只编辑口袋区域的指定位点。它使用简单的[测试目标](../engine/README.zh-CN.md#测试目标)检查流程能否跑通，不用于验证实际设计效果。

## 前置要求

请先在配有 NVIDIA GPU 的 Linux x86-64 机器上，按[安装指南（英文）](../../docs/getting-started.md#prerequisites)配置 Python 3.12、AlphaFold 3 和 Hallucination Lab，并准备好获准使用的权重文件。

激活环境后，在包含 `examples/` 的源码根目录打开 Bash。以下命令在同一终端中依次执行。

## 运行示例

先把 `model.weights_path` 中的路径替换为本地权重文件的绝对路径，再运行预检。

```bash
args=(
  --config examples/pocket_redesign/ntf2_caffeine.toml
  --set 'model.weights_path="/path/to/af3.bin"'
  --loss-impl examples.engine.probe_loss:build_distogram_bin_probe
)

PYTHONPATH="$PWD" hallucination-lab check --operation run "${args[@]}"
```

预检通过后，输出的 JSON 中 `request_status` 为 `"DONE"` 且 `payload.ok` 为 `true`。

接下来在 GPU 上运行示例。重复运行时请改用新的 `--output` 目录，并在下一步把同一路径传给 `--run-dir`。

```bash
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
PYTHONPATH="$PWD" hallucination-lab run \
  "${args[@]}" \
  --output ./runs/ntf2_caffeine
```

运行完成后，用 `status` 确认 `run_status` 为 `"COMPLETED"`，再用 `--format markdown` 导出到新的 `--output` 目录。

```bash
hallucination-lab status --run-dir ./runs/ntf2_caffeine

hallucination-lab export \
  --run-dir ./runs/ntf2_caffeine \
  --output ./exports/ntf2_caffeine \
  --format markdown
```

## 查看结果

导出完成后，可直接打开 `./exports/ntf2_caffeine/report.md` 阅读摘要报告。结构化结果保存在 `./exports/ntf2_caffeine/summary.json`（含 `final` 与 `best`）和 `./exports/ntf2_caffeine/history.json`（每一步的记录）。

- `final` 是最后一个已完成步骤得到的序列。
- `best` 是已完成步骤中评估分数最低的序列，分数相同时取最早一步。

## 参考来源

蛋白骨架来自 RCSB PDB [8UQF](https://www.rcsb.org/structure/8UQF)（[Lee et al., Nature Communications, 2026](https://doi.org/10.1038/s41467-026-70953-8)）。咖啡因（CCD [CFF](https://www.rcsb.org/ligand/CFF)）作为示例配体单独提供，不包含在 8UQF 原始结构中。
