# Python 扩展

[English](README.md)

[示例脚本](in_memory.py)把[任务配置](custom_extensions.toml)和[自定义损失函数、优化器](custom_extensions.py)放在一起使用。在仓库根目录运行第一条命令检查输入。第二条命令在内存里运行任务，打印评分最好的一步。

```bash
python -m examples.engine.in_memory
python -m examples.engine.in_memory --run
```

将 `save` 设为 `True` 即可保存结果。续跑时传入相同的扩展，再加上 `resume=True`。详见 [Python 接口](../../docs/reference/api.zh-CN.md)。

[GFP](gfp.toml)、[VHH](vhh_alfa.toml) 和[口袋](ntf2_caffeine.toml)配置用[一个距离区间的概率](probe_loss.py)检查引擎。加载其中任一文件后，传入 `loss=hl.ExtensionRef("examples.engine.probe_loss:build_distogram_bin_probe")`，沿用内置优化器。
