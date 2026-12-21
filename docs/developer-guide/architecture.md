# Architecture

Both compact built-in tasks and full `version = 1` engine configurations flow through the same `Task` pipeline into a normalized configuration and extension bindings. The engine evaluates the initial discrete sequence, applies gradient updates, and scores each resulting discrete sequence. The results reader uses saved summary and history files, so it can inspect progress without loading the model.

## From a file to a result

Paths are relative to `src/hallucination_lab/`. The CLI (`hl`) and Python API (`Task`, `load`, `open_run`) execute the same implementation.

| Stage | Modules | Responsibility |
| --- | --- | --- |
| Entry points & tasks | `commands.py`, `wizard.py`, `environment.py`, `api/task.py`, `api/task_config.py`, `api/task_inputs.py`, `api/ligands.py`, `applications/` | Parse CLI arguments, discover local resources, normalize compact task inputs, select a backend, and bind application defaults. |
| Preparation & bindings | `config/`, `api/inputs.py`, `api/callbacks.py` | Resolve paths and `version = 1` defaults, validate constraints, build the schedule, and adapt Python callbacks or `ExtensionRef` factories. |
| Forward pass | `engine/features.py`, `engine/representation.py`, `backends/` | Combine static inputs and per-step features, manage shared `ResidentRuntime` resources, and evaluate the AF3 trunk and distogram head. |
| Update | `engine/loss.py`, `engine/backward.py`, `engine/multistate.py`, `engine/optimizer.py` | Compute the loss and gradient and update only editable variables. |
| Evaluation & loop | `engine/schedule.py`, `engine/loop.py`, `contracts/selection.py` | Advance the schedule, score each discrete sequence, deduplicate fixed-seed evaluations in-run, and rank candidates. |
| Execution & persistence | `runtime.py`, `storage.py`, `results.py`, `history_svg.py` | Manage run locks, checkpoints, control markers, live `summary.json` updates, and published [task results](../user-guide/results.md). |

Each saved `Task` writes directly to its run directory (`runs/<name>/`, auto-numbered on collision). `task.json` stores the task identity digest and `run_id`; `.lock` holds an exclusive kernel lock while an attempt is active; `checkpoint.npz` stores the latest resumable state (removed once `COMPLETED`); `.checkpoint` and `.stop` coordinate out-of-band control requests (`hl.checkpoint`, `hl.stop`); and `summary.json` records live progress before `publish()` writes `report.md`, `history.svg`, `sequences.fasta`, `history.json`, and `resolved.toml` at attempt end. Resuming reuses the same run directory, verifies `task.json`, and restores `checkpoint.npz` (or restarts in place if no checkpoint exists).

## Model boundary

The AF3 reference is Google DeepMind's AlphaFold 3 revision `b2f3d45fbfcacc5183bd5345d15df93571b8437f`, as recorded in `NOTICE`. Only the trunk and distogram parameters are loaded. The engine omits diffusion and confidence heads. Its distance output has no 3D coordinates. See [mathematical definitions](math.md) for shapes, feature channels, masking, and gradients.

| Implementation | Execution |
| --- | --- |
| `native` | Reference JAX/XLA path. By default the trunk uses BF16 and weights retain mixed BF16/FP32 storage. |
| `balanced_jax` | Accelerated JAX/XLA with static input caching and recomputation of MSA and template intermediates. |
| `balanced_cuda` | Default CUDA implementation (`backend="cuda"`). FP16/BF16 recycle prefix, TF32 final forward and backward pass. Variables, loss, and default optimizer use FP32. |
| `fast` | FP8 recycle prefix and BF16 final pass by default. |

Both CUDA implementations use `libhl_af3_trunk_r10.so` for the prefix and `libhl_af3_grad_r10.so` for the final pass. With `recycle_count = 0` only the final pass runs. `model.cuda_grad_precision` sets its forward and backward precision. See [CUDA setup](../../cuda/README.md) and [configuration fields](../reference/parameters.md).

## Planned and actual backends

At task preparation, `backend="auto"` selects `native` if the default CUDA implementation is incompatible with the configuration or unavailable in the local installation. An explicit CUDA request (`cuda`, `balanced_cuda`, or `fast`) fails during `check` rather than falling back.

Configuration compatibility checks cover `num_msa > 1024`, `return_aux_embeddings = true`, full differentiation with a nonempty recycle prefix (`recycle_count > 0` and `recycle_grad_mode = "full"`), and per-recycle `af3` sampling when there are recycles and `num_msa > 1`. See `contracts/env.py` for the exact checks.

| Evidence | Where to look |
| --- | --- |
| Task preview | `hl check FILE --json` or `task.check()` (`backend` and `execution_preview`: `requested_implementation`, `planned_backend`, `config_fallback_reason`) |
| Execution & saved run | `RunResult` (`actual_backend`, `actual_implementation`, `fallback_reason`), `hl status DIR --json`, `summary.json`, and the header line in `report.md` |

## Module boundaries

- `contracts/` and `engine/alphabet.py` use the standard library. Keep imports inside `contracts/` acyclic. Top-level imports in `hallucination_lab` stay lightweight so inspecting configuration, storage, or results does not start JAX or an accelerator.
- `engine/` depends on `contracts/` and other engine modules. `backends/` can also import `engine/`. Neither imports `commands.py`, `api/`, `runtime.py`, `storage.py`, `results.py`, or `applications/`.
- Application-specific losses belong in `applications/` or explicit extensions. Configuration files contain data only; the [Python API](../reference/api.md) binds executable code at invocation time.
