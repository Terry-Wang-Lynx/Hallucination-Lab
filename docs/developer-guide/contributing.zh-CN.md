# 贡献与测试

请在独立的 Python 3.12 环境中运行软件测试。该套件可在没有 GPU 和模型权重的情况下运行；未安装 AlphaFold 3（`alphafold3`）时，相关用例会跳过。

## 准备开发环境

需要 [`uv`](https://docs.astral.sh/uv/)、Python 3.12 和 C++17 编译器（`g++` 或 `c++`，用于检查 CUDA 宿主头文件）。在仓库根目录操作，将锁定依赖（含 JAX 与 `pytest`）同步到 `.tmp/dev`，与[用户安装环境](../getting-started/install.zh-CN.md)分开。下列命令适用于 POSIX shell。

```bash
mkdir -p .tmp/cache .tmp/tmp
export TMPDIR="$PWD/.tmp/tmp" XDG_CACHE_HOME="$PWD/.tmp/cache"
UV_PROJECT_ENVIRONMENT=.tmp/dev uv sync --locked --python 3.12
. .tmp/dev/bin/activate
```

<details>
<summary>AI 提示词 · 准备测试环境</summary>

```text
按贡献指南创建独立的 Python 3.12 测试环境。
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

CI 构建源码包和 wheel，安装 wheel 后运行命令行和公开测试。本地可编辑安装直接使用当前源码。

## 定位改动

下表中的路径分别相对 `src/hallucination_lab/` 和 `tests/`。

| 范围 | 源码 | 测试 |
| --- | --- | --- |
| 任务命令与环境 | `commands.py`、`wizard.py`、`environment.py` | `test_commands.py`、`test_wizard.py`、`test_environment.py` |
| 任务、输入与回调 | `api/task*.py`、`api/inputs.py`、`api/ligands.py`、`api/callbacks.py` | `test_task*.py`、`test_ligand_inputs.py`、`test_callbacks.py`、`test_application_flow.py` |
| 配置与契约 | `config/`、`contracts/` | `test_config.py`、`test_types.py`、`test_example_configs.py` |
| 引擎与应用 | `engine/`、`applications/` | `test_engine_inputs.py`、`test_engine_math.py`、`test_design_applications*.py`、`test_denovo_and_ligand_binder.py`、`test_pocket_structure.py`、`test_multichain_application.py`、`test_sbp_application.py` |
| 运行时、恢复与结果 | `runtime.py`、`storage.py`、`results.py`、`history_svg.py`、`backends/` | `test_task.py`、`test_commands.py`、`test_backend_cleanup.py` |
| 打包与构建 | `__init__.py`、`install.sh`、`cuda/` | `test_build.py` |

## 提交合并请求前

遵守[仓库指南](../../AGENTS.zh-CN.md)和[模块边界](architecture.zh-CN.md)。修改字段时同步更新中英文[参数参考](../reference/parameters.zh-CN.md)。改动 CUDA 源码后按 [CUDA 指南](../../cuda/README.zh-CN.md)重新构建。说明执行过的命令、失败项和跳过项。补丁中不要包含本机路径、模型权重、凭据或生成文件。
