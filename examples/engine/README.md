# Python extensions

[中文](README.zh-CN.md)

[This example](in_memory.py) pairs a [task file](custom_extensions.toml) with a
[loss and optimizer](custom_extensions.py). From the repository root, check the
inputs first. The second command runs in memory and prints the best step.

```bash
python -m examples.engine.in_memory
python -m examples.engine.in_memory --run
```

To save a run, set `save=True`. Pass the same factories and `resume=True` to
resume it. See the [Python API](../../docs/reference/api.md).

The [GFP](gfp.toml), [VHH](vhh_alfa.toml) and [pocket](ntf2_caffeine.toml) files
use a [single-bin probe](probe_loss.py) to check the engine. To try one, load
its file and pass `loss=hl.ExtensionRef("examples.engine.probe_loss:build_distogram_bin_probe")`
with the built-in optimizer.
