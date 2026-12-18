# 抗体

[示例](../README.zh-CN.md) · [项目主页](../../README.zh-CN.md) · [English](README.md)

示例 [`vhh_alfa.toml`](vhh_alfa.toml) 在 NbALFA 纳米抗体（VHH）与 ALFA-tag 的复合物中只编辑 VHH 的指定位点。它使用简单的[测试目标](../engine/README.zh-CN.md#测试目标)检查流程能否跑通，不用于验证实际设计效果。

## 前置要求

请先在配有 NVIDIA GPU 的 Linux x86-64 机器上，按[安装指南（英文）](../../docs/getting-started.md#prerequisites)配置 Python 3.12、AlphaFold 3 和 Hallucination Lab，并准备好获准使用的权重文件。

激活环境后，在包含 `examples/` 的源码根目录打开 Bash。以下命令在同一终端中依次执行。

## 运行示例

先把 `model.weights_path` 中的路径替换为本地权重文件的绝对路径，再运行预检。

```bash
args=(
  --config examples/antibody/vhh_alfa.toml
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
  --output ./runs/vhh_alfa
```

运行完成后，用 `status` 确认 `run_status` 为 `"COMPLETED"`，再用 `--format markdown` 导出到新的 `--output` 目录。

```bash
hallucination-lab status --run-dir ./runs/vhh_alfa

hallucination-lab export \
  --run-dir ./runs/vhh_alfa \
  --output ./exports/vhh_alfa \
  --format markdown
```

## 查看结果

导出完成后，可直接打开 `./exports/vhh_alfa/report.md` 阅读摘要报告。结构化结果保存在 `./exports/vhh_alfa/summary.json`（含 `final` 与 `best`）和 `./exports/vhh_alfa/history.json`（每一步的记录）。

- `final` 是最后一个已完成步骤得到的序列。
- `best` 是已完成步骤中评估分数最低的序列，分数相同时取最早一步。

## 参考来源

参考结构来自 RCSB PDB [6I2G](https://www.rcsb.org/structure/6I2G)（[Götzke et al., Nature Communications, 2019](https://doi.org/10.1038/s41467-019-12301-7)）。
