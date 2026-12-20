# 贡献与测试

请在独立的 Python 3.12 环境中运行软件测试。轻量测试可在没有模型权重的情况下检查配置、导入和存储记录。依赖 JAX 的测试可能跳过，因此通过这些测试无法证明 GPU 可用或模型输出正确。

## 准备开发环境

在仓库根目录操作，使用 `.tmp/` 下的新目录，与[用户安装环境](../getting-started/install.zh-CN.md)分开。下列命令适用于 POSIX shell。

```bash
mkdir -p .tmp/cache .tmp/tmp
export TMPDIR="$PWD/.tmp/tmp" XDG_CACHE_HOME="$PWD/.tmp/cache"
python3.12 -m venv .tmp/dev
. .tmp/dev/bin/activate
python -m pip install --no-deps -e .
python -m pip install "pytest>=8" "numpy>=2.4.1,<3" "tomli-w==1.2.0" "rdkit==2025.9.4"
```

<details>
<summary>AI 提示词 · 准备测试环境</summary>

```text
按贡献指南创建轻量的 Python 3.12 测试环境。
放在 .tmp 目录中，保留现有用户环境。
报告解释器路径和安装失败项。先不要运行测试。
```

</details>

## 运行软件测试

沿用上面的 shell。用独立进程运行 FP64 测试，避免 JAX 精度设置影响其他用例。`-ra` 摘要会列出跳过原因。

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
python -m pytest -q -ra -o cache_dir=.tmp/pytest --ignore=tests/test_design_applications_fp64.py
python -m pytest -q -ra -o cache_dir=.tmp/pytest tests/test_design_applications_fp64.py
```

**AI 提示词 · 运行软件测试**

```text
按贡献指南在开发环境中分开运行两组软件测试，分别报告通过、失败和跳过的用例数，到此停止。
```

CI（`.github/workflows/tests.yml`）还会构建源码包和 wheel，核对版本与许可文件，验证隔离安装，并对装好的 wheel 运行公开测试。本地可编辑安装的测试使用当前源码。

## 定位改动

下表中的路径分别相对 `src/hallucination_lab/` 和 `tests/`。

| 范围 | 源码 | 测试 |
| --- | --- | --- |
| 任务命令与环境 | `commands.py`、`wizard.py`、`environment.py` | `test_commands.py`、`test_wizard.py`、`test_environment.py` |
| 任务与回调 | `api/task*.py`、`api/callbacks.py` | `test_task*.py`、`test_callbacks.py` |
| 默认值与诊断 | `config/`、`contracts/`、`cli.py`、`api/operations.py` | `test_cli_and_config.py`、`test_example_configs.py`、`test_diagnostics.py` |
| 引擎与应用 | `engine/`、`applications/` | `test_engine_math.py`、`test_design_applications*.py` |
| 恢复与结果 | `runtime/`、`storage/`、`results/` | `test_recovery_and_batch.py`、`test_interruption.py`、`test_results_selection.py`、`test_run_files.py` |
| 打包与导入 | `__init__.py`、`contracts/__init__.py` | `test_install_and_imports.py`、`release/verify_install.py` |

## 提交合并请求前

遵守[仓库指南](../../AGENTS.zh-CN.md)和[模块边界](architecture.zh-CN.md)。修改字段时同步更新中英文[参数参考](../reference/parameters.zh-CN.md)。改动 CUDA 源码后按 [CUDA 指南](../../cuda/README.zh-CN.md)重新构建。说明执行过的命令、失败项和跳过项。补丁中不要包含本机路径、模型权重、凭据或生成文件。
