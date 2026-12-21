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
from dataclasses import asdict
from pathlib import Path
from typing import Any

from hallucination_lab.contracts import (
    CUDA_IMPLEMENTATIONS,
    ErrorCode,
    default_implementation_for_tier,
    find_fast_cuda_config_incompatibility,
    make_error,
)


def is_oom_exception(exc: BaseException | None) -> bool:
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        message = f"{type(exc).__name__}: {exc}".lower()
        if isinstance(exc, MemoryError) or any(term in message for term in (
            "out of memory", "outofmemory", "resource_exhausted", "err_oom", "cuda oom",
        )):
            return True
        exc = exc.__cause__ or exc.__context__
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

    def _evict_all_views(self) -> None:
        for adapter in self._adapters.values():
            adapter.close()
        self._adapters.clear()

    def _close_cuda_runtime(self) -> None:
        runtime = self._cuda_runtime
        if runtime is None:
            return
        for key, adapter in list(self._adapters.items()):
            if adapter._fast_cuda_runtime is runtime:
                self._adapters.pop(key).close()
        self._cuda_runtime = None
        runtime.close()

    def _borrow_runtime(self, impl, grad_precision):
        from .cuda_runtime import CudaRuntime, cuda_profile_for_implementation

        bundle = self._loaded_params.fast_cuda_bundle
        if bundle is None:
            self._close_cuda_runtime()
            return None
        profile = cuda_profile_for_implementation(impl, grad_precision=grad_precision)
        if self._cuda_runtime is not None and self._cuda_runtime.matches(bundle, profile):
            self._stats["cuda_engine_reuses"] += 1
        else:
            self._close_cuda_runtime()
            self._cuda_runtime = CudaRuntime(bundle, **asdict(profile))
            self._stats["cuda_engine_creates"] += 1
        return self._cuda_runtime

    def acquire_adapter(self, resolved_config: Any) -> Any:
        """Reuse compatible resources across tasks. Only one weight set is resident."""
        if self._closed:
            raise RuntimeError("ResidentRuntime is closed.")
        cfg = resolved_config.effective
        policy = resolved_config.precision_policy
        model = cfg["model"]
        if not model.get("weights_path"):
            raise make_error(ErrorCode.CONFIG, "resident.config", "model.weights_path",
                             "An AF3 weights path is required without an adapter.")
        from .af3_adapter import AF3Adapter, load_af3_distogram_params
        from .cuda_runtime import resolve_cuda_weights_dir, resolve_fast_cuda_dir

        path = Path(model["weights_path"]).resolve()
        name = model.get("model_name")
        impl = model.get("implementation") or default_implementation_for_tier(policy.tier)
        grad = model.get("cuda_grad_precision")
        cuda = impl in CUDA_IMPLEMENTATIONS
        disabled = find_fast_cuda_config_incompatibility(cfg) if cuda else None
        directory = resolve_fast_cuda_dir() if cuda else None
        weights = resolve_cuda_weights_dir(directory) if directory else None
        from ..environment import weight_key
        params_key = (path, weight_key(model), name, policy, impl, directory, weights, disabled)
        options = dict(
            num_msa=model["num_msa"],
            msa_sampling=model.get("msa_sampling", "af3"),
            remat_pairformer=model["remat_pairformer"],
            remat_recycle=model["remat_recycle"],
            compute_backend=model.get("compute_backend"),
            execution_mode=model.get("execution_mode", "auto"),
            implementation=impl,
            cuda_grad_precision=grad,
        )
        adapter_key = (params_key, tuple(options.items()))
        if adapter_key in self._adapters:
            self._stats["adapter_hits"] += 1
            self._adapters.move_to_end(adapter_key)
            return self._adapters[adapter_key]

        self._stats["adapter_misses"] += 1
        if self._loaded_params_key != params_key:
            if self._loaded_params is not None:
                self._evict_all_views()
                self._loaded_params = self._loaded_params_key = None
                if not cuda or disabled is not None:
                    self._close_cuda_runtime()
                gc.collect()
            self._loaded_params = load_af3_distogram_params(
                path, policy, model_name=name, implementation=impl,
                fast_cuda_disable_reason=disabled,
            )
            self._loaded_params_key = params_key
            self._stats["weights_loads"] += 1

        # The resolved config already checked explicit tier/backend conflicts.
        view = AF3Adapter(
            self._loaded_params,
            **options,
            _explicit_implementation=False,
            _shared_fast_cuda_runtime=self._borrow_runtime(impl, grad),
            _compiled_cache_maxsize=self.compiled_cache_maxsize,
            _device_pack_cache_maxsize=self.pack_cache_maxsize,
        )
        self._adapters[adapter_key] = view
        if len(self._adapters) > self.adapter_cache_maxsize:
            _, evicted = self._adapters.popitem(last=False)
            evicted.close()
        return view

    def _release_scratch(self, *, release_fwd: bool, clear_host_caches: bool = False) -> None:
        for view in self._adapters.values():
            view.clear_task_caches(clear_device_packs=True)
        self._cuda_runtime.release_scratch(
            release_fwd=release_fwd, clear_host_caches=clear_host_caches,
            trim_mempool=self.trim_cuda_mempool,
        )
        gc.collect()
        self._stats["scratch_releases"] += 1

    def _clear_detached_prefix_caches(self) -> None:
        for view in self._adapters.values():
            if hasattr(view, "clear_detached_prefix_cache"):
                view.clear_detached_prefix_cache()

    def prepare_for_task(self, *, max_token_bucket: int, max_recycles: int) -> None:
        """Release idle buffers before switching to another task shape."""
        self._stats["tasks_prepared"] += 1
        self._clear_detached_prefix_caches()
        if self._cuda_runtime is None:
            return
        self._cuda_runtime.release_all_traced_ctx()
        if (
            self.release_fwd_on_r0_large and max_token_bucket >= self.large_token_threshold
            and max_recycles == 0 and self._cuda_runtime.has_fwd_engine
        ):
            self._release_scratch(release_fwd=True)
            self._stats["fwd_engine_releases"] += 1
        elif self._last_task_max_tokens >= self.large_token_threshold and (
            max_token_bucket != self._last_task_max_tokens
            or (max_recycles > 0 and self._last_task_max_recycles == 0)
        ):
            self._release_scratch(release_fwd=False)

    def finish_task(
        self,
        *,
        max_token_bucket: int,
        max_recycles: int,
        failed: bool = False,
        exc: BaseException | None = None,
    ) -> None:
        """Discard transient contexts while retaining compatible weights and compiled graphs."""
        self._stats["tasks_finished"] += 1
        self._clear_detached_prefix_caches()
        self._last_task_max_tokens = 0 if failed else max_token_bucket
        self._last_task_max_recycles = 0 if failed else max_recycles
        if self._cuda_runtime is None:
            return
        self._cuda_runtime.release_all_traced_ctx()
        if failed and is_oom_exception(exc):
            self._release_scratch(release_fwd=True, clear_host_caches=True)
            self._stats["oom_recoveries"] += 1
            return
        try:
            self._cuda_runtime.release_saved()
        finally:
            if failed:
                self._release_scratch(release_fwd=False)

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
