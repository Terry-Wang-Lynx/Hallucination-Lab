# 任务配置

每次运行读取一份 UTF-8 编码的 TOML 文件。`task` 选择七项内置任务之一（`denovo`、`binder`、`vhh`、`ligand_binder`、`pocket`、`multichain`、`sbp`），`name` 决定任务名称和默认输出目录（`runs/<name>/`）。各项任务的专用字段见[示例指南](../../examples/README.zh-CN.md)。

## 用 `hl init` 创建配置

可以直接运行 `hl init` 按提示选择任务和输入，也可以通过参数一步生成。`hl init` 不会覆盖已有文件。

```bash
hl init
# 或直接生成，不进入交互问答
hl init --task denovo --length 120 --name my-run
hl init --task binder --example -o demo-binder.toml
```

<details>
<summary>AI 提示词 · 创建并检查任务配置</summary>

```text
在 Hallucination Lab 仓库根目录激活 .venv。
按我的目标和输入用 `hl init` 新建任务 TOML（不覆盖已有文件），只问缺少的选择。
保存后运行 `hl check <文件> --json`，回报保存路径、`inputs`、`backend`、`output_dir`、
`ready` 和 `message`（或校验错误）。不要启动运行。
```

</details>

- 加上 `--custom` 后，`hl init` 会依次询问你自己的序列、文件路径和可编辑位点。
- `hl init` 只收集配置并提示下一步（`hl check <文件>`），完整校验在 `hl check` 中执行。

## 最小配置

以单链 De novo Design（`my-run.toml`）为例，只需三行：

```toml
task = "denovo"
name = "my-run"
length = 120
```

| 常用字段 | 说明 |
| --- | --- |
| `task` | 七项任务之一：`denovo`、`binder`、`vhh`、`ligand_binder`、`pocket`、`multichain`、`sbp`。 |
| `name` | 任务名和默认输出目录（`runs/<name>/`）；省略时默认使用 `task` 名。不能包含 `/`、`\` 或换行符。 |
| `input` | 设为 `input = "example"` 可运行内置示例；不能与自定义输入混用。 |
| `backend` | 可选覆盖：`"auto"`（默认）、`"native"`、`"cuda"`，或底层后端（`"balanced_cuda"`、`"balanced_jax"`、`"fast"`）。 |

不要在任务 TOML 中填写 `base_dir`——相对路径始终以 TOML 文件所在目录为基准，`hl` 会拒绝 `base_dir` 字段。

## 运行前先检查

`hl check` 会读取 TOML、解析所有输入路径、检查字段和位点范围，并预览计划后端、总步数和输出目录，不创建目录也不加载权重。

```bash
hl check my-run.toml
```

**AI 提示词 · 仅检查配置**

```text
在仓库根目录激活 .venv 并执行 `hl check my-run.toml --json`。回报 `inputs`、`backend`、`total_steps`、`output_dir`、`ready` 和 `message`（或校验错误）。不要启动运行，也不要把检查报成已完成运行。
```

未知字段和不完整的自定义输入会在 `hl check` 直接报错，不会静默回退到内置示例。`hl run` 启动前也会执行同样的检查。

## 输入格式

| 输入 | 支持的格式 | 规则 |
| --- | --- | --- |
| 蛋白序列 | FASTA 文件路径或直接写序列 | 仅支持 20 种标准未修饰氨基酸（忽略空白符）。含 `/` 或 `.` 的字符串，或 TOML 同目录下已存在的无扩展名文件，优先按文件读取。 |
| FASTA 标题与链名 | 单条或多条记录的 FASTA | 文件必须以 `>` 开头且记录名不重复。单条记录时，单个大写字母标题（如 `>A`）保留为链名，普通描述标题使用任务默认链名（如 `A`，binder/VHH 为 `B`）。多条记录时，取每条 `>` 后的第一个词作为链名（不含空格、逗号或冒号）。 |
| 小分子（`ligands`） | 包含 `.sdf` 路径、`"ccd:代码"`、`"smiles:..."` 或配体表的列表 | 每个 `.sdf` 文件只含一个连通分子，读取分子图和立体信息，忽略三维坐标和附加属性。`sbp` 仅接受一个配体。 |
| 位点（`editable`、`hinge`） | 从 1 开始、含两端的范围字符串，如 `"2-4,7"` 或 `"A:2-4,B:6-8"` | 链名前缀会延续到逗号后的项（`"A:2-4,7"` 均在 A 链）。多链输入必须写明链名；重叠或越界位点会在 `hl check` 报错。 |

## 相对路径规则

- TOML 中的**输入文件路径**始终相对于 **TOML 文件所在目录**解析，与执行命令时的目录无关。
- **输出目录**（`runs/<name>/`）始终相对于**执行 `hl` 命令的当前目录**创建。

例如，在仓库根目录运行 `hl check tasks/my-run.toml`，而 `tasks/my-run.toml` 里写了 `target = "data/target.fasta"`，程序会读取 `tasks/data/target.fasta`，并计划输出到 `./runs/my-run/`。

如需调整底层 `version = 1` 参数（步数计划、MSA、模板、精度或单次 `model.weights_path`），见[参数参考](../reference/parameters.zh-CN.md)。

---

[运行与批处理](running.zh-CN.md) · [示例指南](../../examples/README.zh-CN.md) · [参数参考](../reference/parameters.zh-CN.md) · [常见问题](faq.zh-CN.md)
