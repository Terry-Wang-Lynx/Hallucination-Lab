"""Own the shared resources of one sequential batch.

acquire_adapter returns a view that borrows the weights and CUDA runtime.
prepare_for_task uses actual input dimensions to free idle buffers before
execution. finish_task drops task-specific activations and contexts while
keeping compatible weights and compiled work available. close releases the
views first, then the shared runtime and weights. Imports are lazy so the
caller can configure the JAX allocator before any device starts.
"""
from __future__ import annotations

from collections import OrderedDict
import gc
import os
from pathlib import Path
from typing import Any, Mapping

from hallucination_lab.contracts import (
    CUDA_IMPLEMENTATIONS,
    LEGACY_DEFAULT_CUDA_GRAD_PRECISION,
    Diagnostic,
    ErrorCode,
    HallucinationLabError,
    default_implementation_for_tier,
    find_fast_cuda_config_incompatibility,
)


def _config_err(field: str, message: str, *, phase: str = "resident.config") -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(code=ErrorCode.CONFIG, phase=phase, field=field, impact=message, message=message)
    )


def resolve_model_impl_and_cgp(
    effective_cfg: Mapping[str, Any],
    precision_tier: str,
    *,
    from_saved_snapshot: bool = False,
) -> tuple[str, str | None]:
    model_cfg = effective_cfg["model"]
    raw_impl = model_cfg.get("implementation")
    impl = str(raw_impl) if raw_impl is not None else default_implementation_for_tier(precision_tier)
    if impl not in CUDA_IMPLEMENTATIONS:
        return impl, None
    raw_cgp = model_cfg.get("cuda_grad_precision")
    if raw_cgp is None and from_saved_snapshot:
        return impl, LEGACY_DEFAULT_CUDA_GRAD_PRECISION
    return impl, (None if raw_cgp is None else str(raw_cgp))


def is_oom_exception(exc: BaseException | None) -> bool:
    if exc is None:
        return False
    cur: BaseException | None = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        msg = f"{type(cur).__name__}: {cur}".lower()
        if any(
            tok in msg
            for tok in (
                "out of memory",
                "oom",
                "resource_exhausted",
                "cudaerroroutofmemory",
                "sbp_grad_err_oom",
                "sbp_trunk_err_oom",
            )
        ):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


class ResidentRuntime:
    """Cache one weight set, one CUDA runtime and a bounded set of adapter views.

    The adapter key includes the execution settings. The CUDA runtime key
    is narrower, so compatible adapters can share device allocations.
    """

    def __init__(
        self,
        *,
        adapter_cache_maxsize: int = 8,
        compiled_cache_maxsize: int = 16,
        pack_cache_maxsize: int = 8,
        large_token_threshold: int = 384,
        trim_cuda_mempool: bool = True,
        release_fwd_on_r0_large: bool = True,
    ) -> None:
        self.adapter_cache_maxsize = max(1, int(adapter_cache_maxsize))
        self.compiled_cache_maxsize = max(1, int(compiled_cache_maxsize))
        self.pack_cache_maxsize = max(1, int(pack_cache_maxsize))
        self.large_token_threshold = max(1, int(large_token_threshold))
        self.trim_cuda_mempool = bool(trim_cuda_mempool)
        self.release_fwd_on_r0_large = bool(release_fwd_on_r0_large)

        self._loaded_params: Any = None
        self._loaded_params_key: tuple[Any, ...] | None = None
        self._cuda_runtime: Any = None
        self._cuda_runtime_key: tuple[Any, ...] | None = None
        self._adapters: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._last_task_max_tokens: int = 0
        self._last_task_max_recycles: int = 0
        self._closed: bool = False

        self._stats: dict[str, int] = {
            "adapter_hits": 0,
            "adapter_misses": 0,
            "weights_loads": 0,
            "cuda_engine_creates": 0,
            "cuda_engine_reuses": 0,
            "scratch_releases": 0,
            "fwd_engine_releases": 0,
            "oom_recoveries": 0,
            "tasks_prepared": 0,
            "tasks_finished": 0,
        }

    def __enter__(self) -> "ResidentRuntime":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def stats(self) -> dict[str, Any]:
        return {
            **self._stats,
            "active_adapter_views": len(self._adapters),
            "cuda_runtime_active": self._cuda_runtime is not None,
            "cuda_fwd_engine_active": bool(
                self._cuda_runtime is not None and getattr(self._cuda_runtime, "has_fwd_engine", False)
            ),
            "closed": self._closed,
        }

    def _clear_all_view_device_packs(self) -> None:
        for adp in self._adapters.values():
            fn = getattr(adp, "clear_task_caches", None)
            if callable(fn):
                fn(clear_device_packs=True, clear_compiled=False)

    def _evict_all_views(self) -> None:
        for adp in list(self._adapters.values()):
            fn = getattr(adp, "close", None)
            if callable(fn):
                fn()
        self._adapters.clear()

    def _close_cuda_runtime(self) -> None:
        if self._cuda_runtime is not None:
            for k, adp in list(self._adapters.items()):
                if getattr(adp, "_fast_cuda_runtime", None) is self._cuda_runtime:
                    adp.close()
                    self._adapters.pop(k, None)
            try:
                self._cuda_runtime.close()
            finally:
                self._cuda_runtime = None
                self._cuda_runtime_key = None

    def acquire_adapter(
        self,
        resolved_config: Any,
        *,
        from_saved_snapshot: bool = False,
    ) -> Any:
        """Acquire or construct a compatible lightweight AF3Adapter view sharing resident resources.

        Accepts any resolved-config object exposing ``.effective``, ``.precision_policy``,
        and ``.sources`` (duck-typed so ``core/`` never imports ``config.py``).
        """
        if self._closed:
            raise RuntimeError("ResidentRuntime is closed.")

        from hallucination_lab.core.af3_adapter import AF3Adapter, load_af3_distogram_params  # noqa: PLC0415
        from hallucination_lab.core.sbp_cuda_fast import (  # noqa: PLC0415
            SbpCudaFastRuntime,
            cuda_profile_for_implementation,
            resolve_cuda_weights_dir,
            resolve_fast_cuda_dir,
        )

        effective = resolved_config.effective
        precision_policy = resolved_config.precision_policy
        sources = getattr(resolved_config, "sources", {}) or {}

        model_cfg = effective["model"]
        wpath = model_cfg.get("weights_path")
        if wpath is None:
            raise _config_err(
                "model.weights_path",
                "Official AF3 weights_path is required when no adapter instance is provided.",
            )
        wpath_resolved = str(Path(os.fspath(wpath)).resolve())
        model_name = model_cfg.get("model_name")
        cfg_num_msa = int(model_cfg["num_msa"])
        cfg_msa_sampling = str(model_cfg.get("msa_sampling", "af3"))
        cfg_compute_backend = str(model_cfg.get("compute_backend", "native"))
        cfg_execution_mode = str(model_cfg.get("execution_mode", "auto"))
        cfg_remat_pf = bool(model_cfg["remat_pairformer"])
        cfg_remat_rc = bool(model_cfg["remat_recycle"])
        cfg_impl, cfg_cgp = resolve_model_impl_and_cgp(
            effective, precision_policy.tier, from_saved_snapshot=from_saved_snapshot
        )
        cfg_explicit_tier = sources.get("precision.tier", "default") in ("config", "override")
        cfg_explicit_impl = sources.get("model.implementation", "default") in ("config", "override")

        fast_cuda_disable_reason: str | None = None
        if cfg_impl in CUDA_IMPLEMENTATIONS and cfg_compute_backend == "pr2_m2":
            fast_cuda_disable_reason = find_fast_cuda_config_incompatibility(effective)

        cuda_dir = resolve_fast_cuda_dir(None) if cfg_impl in CUDA_IMPLEMENTATIONS else None
        cuda_weights_dir = (
            str(resolve_cuda_weights_dir(cuda_dir)) if cuda_dir is not None else None
        )
        cuda_dir_str = None if cuda_dir is None else str(cuda_dir)

        params_key = (
            wpath_resolved,
            model_name,
            precision_policy.policy_digest,
            cfg_impl,
            cuda_dir_str,
            cuda_weights_dir,
            fast_cuda_disable_reason,
        )
        adapter_key = (
            params_key,
            cfg_num_msa,
            cfg_msa_sampling,
            cfg_remat_pf,
            cfg_remat_rc,
            cfg_compute_backend,
            cfg_execution_mode,
            cfg_cgp,
            cfg_explicit_tier,
            cfg_explicit_impl,
        )

        hit = self._adapters.get(adapter_key)
        if hit is not None:
            self._adapters.move_to_end(adapter_key)
            self._stats["adapter_hits"] += 1
            return hit

        self._stats["adapter_misses"] += 1

        # 1. Load or reuse LoadedAF3Params (at most 1 active weight set; unconditionally
        #    release prior LoadedAF3Params including any lazy JAX fallback box first).
        if self._loaded_params is None or self._loaded_params_key != params_key:
            if self._loaded_params is not None:
                self._evict_all_views()
                self._loaded_params = None
                self._loaded_params_key = None
                gc.collect()
            if cfg_impl not in CUDA_IMPLEMENTATIONS or fast_cuda_disable_reason is not None:
                self._close_cuda_runtime()
                gc.collect()
            self._loaded_params = load_af3_distogram_params(
                model_path=wpath_resolved,
                precision_policy=precision_policy,
                model_name=model_name,
                implementation=cfg_impl,  # type: ignore[arg-type]
                fast_cuda_disable_reason=fast_cuda_disable_reason,
            )
            self._loaded_params_key = params_key
            self._stats["weights_loads"] += 1

        # 2. Acquire or reuse single resident SbpCudaFastRuntime when eligible
        shared_rt: Any = None
        bundle = getattr(self._loaded_params, "fast_cuda_bundle", None)
        if (
            cfg_impl in CUDA_IMPLEMENTATIONS
            and cfg_compute_backend == "pr2_m2"
            and fast_cuda_disable_reason is None
            and bundle is not None
            and cfg_num_msa <= 1024
        ):
            profile = cuda_profile_for_implementation(
                cfg_impl,
                grad_precision=cfg_cgp,
                deterministic=True,
            )
            msa_cap = max(1024, cfg_num_msa)
            desired_rt_key = (
                bundle.checkpoint_sha256,
                bundle.manifest_sha256,
                bundle.grad_lib_sha256,
                bundle.fwd_lib_sha256,
                0,
                int(msa_cap),
                bool(profile.deterministic),
                profile.fwd_precision.name,
                profile.grad_precision.name,
                bool(profile.allow_cuda_graph),
                bool(profile.template_gradient),
            )
            if self._cuda_runtime is not None and self._cuda_runtime_key == desired_rt_key:
                shared_rt = self._cuda_runtime
                self._stats["cuda_engine_reuses"] += 1
            else:
                self._close_cuda_runtime()
                shared_rt = SbpCudaFastRuntime(
                    bundle,
                    msa_cap=msa_cap,
                    deterministic=profile.deterministic,
                    fwd_precision=profile.fwd_precision,
                    grad_precision=profile.grad_precision,
                    allow_cuda_graph=profile.allow_cuda_graph,
                    template_gradient=profile.template_gradient,
                )
                self._cuda_runtime = shared_rt
                self._cuda_runtime_key = desired_rt_key
                self._stats["cuda_engine_creates"] += 1
        elif self._cuda_runtime is not None:
            self._close_cuda_runtime()
            gc.collect()

        # 3. Build lightweight AF3Adapter view (never closes shared_rt on eviction)
        view = AF3Adapter(
            self._loaded_params,
            num_msa=cfg_num_msa,
            msa_sampling=cfg_msa_sampling,  # type: ignore[arg-type]
            remat_pairformer=cfg_remat_pf,
            remat_recycle=cfg_remat_rc,
            compute_backend=cfg_compute_backend,  # type: ignore[arg-type]
            execution_mode=cfg_execution_mode,  # type: ignore[arg-type]
            implementation=cfg_impl,  # type: ignore[arg-type]
            fast_cuda_disable_reason=fast_cuda_disable_reason,
            cuda_grad_precision=cfg_cgp,
            _explicit_precision_tier=cfg_explicit_tier,
            _explicit_implementation=cfg_explicit_impl,
            _shared_fast_cuda_runtime=shared_rt,
            _owns_fast_cuda_runtime=False,
            _compiled_cache_maxsize=self.compiled_cache_maxsize,
            _device_pack_cache_maxsize=self.pack_cache_maxsize,
        )
        self._adapters[adapter_key] = view
        self._adapters.move_to_end(adapter_key)
        while len(self._adapters) > self.adapter_cache_maxsize:
            _, evicted = self._adapters.popitem(last=False)
            evicted.close()
        return view

    def clear_pre_task_caches(self, adapter: Any) -> None:
        """Clear transient per-task caches before task config/problem preparation."""
        clr = getattr(adapter, "clear_detached_prefix_cache", None)
        if callable(clr):
            clr()
        rt = self._cuda_runtime
        if rt is not None:
            rt.release_all_traced_ctx()

    def prepare_for_task(
        self,
        *,
        adapter: Any,
        max_token_bucket: int,
        max_recycles: int,
    ) -> None:
        """Isolate pre-task caches and apply capacity guards using the task's actual shape."""
        self._stats["tasks_prepared"] += 1
        self.clear_pre_task_caches(adapter)

        rt = self._cuda_runtime
        if rt is None:
            return

        # A large zero-recycle task can use memory held by the idle prefix engine.
        if (
            self.release_fwd_on_r0_large
            and max_token_bucket >= self.large_token_threshold
            and max_recycles == 0
            and rt.has_fwd_engine
        ):
            self._clear_all_view_device_packs()
            rt.release_scratch(release_fwd=True, trim_mempool=self.trim_cuda_mempool)
            gc.collect()
            self._stats["fwd_engine_releases"] += 1
            self._stats["scratch_releases"] += 1
            return

        # Release the previous large task’s scratch allocation before switching
        # bucket or reactivating the prefix engine. Keep the weights resident.
        if (
            self._last_task_max_tokens >= self.large_token_threshold
            and (
                max_token_bucket != self._last_task_max_tokens
                or (max_recycles > 0 and self._last_task_max_recycles == 0)
            )
        ):
            self._clear_all_view_device_packs()
            rt.release_scratch(release_fwd=False, trim_mempool=self.trim_cuda_mempool)
            gc.collect()
            self._stats["scratch_releases"] += 1

    def finish_task(
        self,
        *,
        adapter: Any,
        max_token_bucket: int,
        max_recycles: int,
        failed: bool = False,
        exc: BaseException | None = None,
    ) -> None:
        """Release per-task transient state after task completion, stop, or failure."""
        self._stats["tasks_finished"] += 1
        clr = getattr(adapter, "clear_detached_prefix_cache", None)
        if callable(clr):
            clr()

        rt = self._cuda_runtime
        if rt is not None:
            rt.release_all_traced_ctx()
            if failed and is_oom_exception(exc):
                self._clear_all_view_device_packs()
                rt.release_scratch(
                    release_fwd=True,
                    clear_host_caches=True,
                    trim_mempool=self.trim_cuda_mempool,
                )
                gc.collect()
                self._stats["oom_recoveries"] += 1
                self._stats["scratch_releases"] += 1
                self._last_task_max_tokens = 0
                self._last_task_max_recycles = 0
                return
            try:
                rt.release_saved()
            except Exception:
                pass
            if failed:
                self._clear_all_view_device_packs()
                try:
                    rt.release_scratch(release_fwd=False, trim_mempool=self.trim_cuda_mempool)
                    self._stats["scratch_releases"] += 1
                except Exception:
                    pass
                gc.collect()
                self._last_task_max_tokens = 0
                self._last_task_max_recycles = 0
                return

        self._last_task_max_tokens = int(max_token_bucket)
        self._last_task_max_recycles = int(max_recycles)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._evict_all_views()
        finally:
            self._close_cuda_runtime()
            self._loaded_params = None
            self._loaded_params_key = None
            gc.collect()
