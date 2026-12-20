# Architecture

A built-in task becomes a versioned configuration and a set of extension bindings. The engine evaluates the initial sequence, applies updates and scores each resulting discrete sequence. The results reader uses confirmed records, so it can show progress without loading the model.

## From a file to a result

Paths are relative to `src/hallucination_lab/`. The two entry points meet at the engine. They have different conventions for directories and return values.

| Stage | Modules | Responsibility |
| --- | --- | --- |
| Built-in task | `commands.py`, `api/task.py`, `api/task_config.py`, `applications/` | Read the task, normalize its inputs, select a backend and bind the application defaults. |
| Engine request | `cli.py`, `api/operations.py` | Validate the request and dispatch one of nine operations. |
| Preparation | `config/`, `api/inputs.py`, `api/extensions.py` | Resolve paths and defaults, check identifiers and build the schedule. |
| Forward pass | `engine/features.py`, `engine/representation.py`, `backends/` | Combine static inputs and per-step features, then evaluate the AF3 trunk and distogram head. |
| Update | `engine/loss.py`, `engine/backward.py`, `engine/multistate.py`, `engine/optimizer.py` | Compute the loss and gradient and update only editable variables. |
| Evaluation | `engine/schedule.py`, `engine/loop.py`, `results/tracker.py` | Advance the schedule, score the discrete sequence and compare results. |
| Persistence | `runtime/lifecycle.py`, `storage/`, `results/run.py` | Store commits, verify artifacts and publish the [task results](../user-guide/results.md). |

A saved `Task` keeps its public directory across resume attempts. `.internal/task.json` points to the current attempt under `.internal/`. A new attempt becomes current only when its engine run starts. Each engine attempt has its own directory, and a resumed attempt includes the verified prefix of its parent history.

## Model boundary

The AF3 reference is Google DeepMind's AlphaFold 3 revision `b2f3d45fbfcacc5183bd5345d15df93571b8437f`, as recorded in `NOTICE`. Only the trunk and distogram parameters are loaded. The engine omits diffusion and confidence heads. Its distance output has no 3D coordinates. See [mathematical definitions](math.md) for shapes, feature channels, masking and gradients.

| Implementation | Execution |
| --- | --- |
| `native` | Reference JAX/XLA path. By default the trunk uses BF16 and weights retain mixed BF16/FP32 storage. |
| `balanced_jax` | Accelerated JAX/XLA with static input caching and recomputation of MSA and template intermediates. |
| `balanced_cuda` | Engine default. FP16/BF16 recycle prefix, TF32 final forward and backward pass. Variables, loss and default optimizer use FP32. |
| `fast` | FP8 recycle prefix and BF16 final pass by default. |

Both CUDA implementations use `libhl_af3_trunk_r10.so` for the prefix and `libhl_af3_grad_r10.so` for the final pass. With `recycle_count = 0` only the final pass runs. `model.cuda_grad_precision` sets its forward and backward precision. See [CUDA setup](../../cuda/README.md) and [configuration fields](../reference/parameters.md).

## Planned and actual backends

At the task level, `backend="auto"` can select `native` if the default CUDA implementation is incompatible or unavailable. An explicit CUDA request fails this check. The lower-level engine preview uses configuration alone. It can report a JAX fallback even before it inspects any local CUDA libraries.

The configuration checks cover `num_msa > 1024`, `return_aux_embeddings = true`, full differentiation with a nonempty recycle prefix, and per-recycle `af3` sampling when there are recycles and `num_msa > 1`. See `contracts/env.py` for the exact checks.

| Evidence | Where to look |
| --- | --- |
| Task preview and execution | `task.check()["execution_preview"]` and the returned `RunResult.actual_backend`, `actual_implementation` and `fallback_reason` |
| Engine preview | `payload.execution_preview` or `payload.batch_preview.backend_plan.tasks[task_id]` |
| Engine execution | In `revisions/manifest_*.json`, inspect `provenance.fast_cuda_execution` and `provenance.model.effective_kernel_policy` for the actual policy, fallback and available library digests. Markdown exports include an execution section when statistics are available. |

## Module boundaries

- `contracts/` and `engine/alphabet.py` use the standard library. Keep imports inside `contracts/` acyclic. Public names load lazily, so importing configuration, storage or reporting code does not start an accelerator.
- `engine/` depends on contracts and other engine modules. `backends/` can also import the engine. Neither imports the command layer, API, runtime, storage, results or applications.
- Application-specific losses belong in `applications/` or explicit extensions. Configuration files contain data. The [Python API](../reference/api.md) binds executable code at invocation time.
