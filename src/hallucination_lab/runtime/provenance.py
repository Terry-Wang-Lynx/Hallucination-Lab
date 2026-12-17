"""Runtime provenance, environment/code identity, Fast CUDA execution summaries,
and snapshot compatibility building/verification.

Dependencies: stdlib, ``hallucination_lab.__version__``, ``contracts``, and
``storage.io`` (pure stdlib). ``jax`` and ``numpy`` are imported lazily inside
functions only.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import platform
import re
import resource
import subprocess
import sys
import tomllib
from typing import Any, Callable, Final, Mapping

import hallucination_lab
from hallucination_lab.storage.io import thaw_json_value
from hallucination_lab.contracts import (
    AF3AdapterProtocol,
    CUDA_IMPLEMENTATIONS,
    Diagnostic,
    ErrorCode,
    EvalProtocol,
    ExtensionIdentity,
    HallucinationLabError,
    LEGACY_DEFAULT_CUDA_GRAD_PRECISION,
    PreparedProblem,
    ResolvedConfig,
    SCHEMA_VERSION,
    ScheduleProtocol,
    VALID_CUDA_GRAD_PRECISIONS,
    VALID_IMPLEMENTATIONS,
    canonical_typed_json_equal,
    default_cuda_grad_precision_for_implementation,
    default_implementation_for_tier,
    extract_msa_selection_digests,
    inspect_xla_determinism_state,
    legacy_default_implementation_for_tier,
    resolve_adapter_cuda_grad_precision,
    sha256_canonical_json,
    summarize_prepared_msa_selection,
    validate_canonical_json_mapping,
    validate_compatibility_scalars_strict,
)


_GIT_SHA40_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{40}$")
_GIT_TIMEOUT_SECONDS: Final[float] = 5.0
_GIT_PROD_PATHS: Final[tuple[str, ...]] = ("src/hallucination_lab", "pyproject.toml")
_GIT_GAP_NOT_CHECKOUT: Final[str] = (
    "Installed package is not in a verified source git checkout; use source_tree_digest for code identity."
)
_GIT_GAP_UNAVAILABLE: Final[str] = (
    "Git commit could not be verified (git unavailable, timed out, or no valid HEAD); "
    "use source_tree_digest for code identity."
)
_GIT_GAP_DIRTY: Final[str] = (
    "Source git checkout has uncommitted production changes; git_commit omitted; "
    "use source_tree_digest for code identity."
)


def _thaw_json(value: Any) -> Any:
    """Recursively convert frozen mappings/tuples/dataclasses into finite JSON structures."""
    try:
        return thaw_json_value(
            value,
            field="value",
            phase="runtime.serialize",
            require_str_keys=False,
            allow_enum=False,
            allow_dataclass=True,
        )
    except HallucinationLabError as exc:
        # Re-raise from this trusted diagnostic module without an untrusted storage.io cause.
        raise HallucinationLabError(exc.diagnostic) from None


def _is_non_empty_str(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip())


def _extension_identity_to_dict(ext: ExtensionIdentity) -> dict[str, Any]:
    ext.verify_digest()
    return ext.to_mapping()


def _detect_git_commit(package_root: Path | None = None) -> tuple[str | None, str | None]:
    """Return verified git HEAD SHA only for a clean checkout of this package."""
    try:
        pkg_root = Path(__file__).resolve().parent.parent if package_root is None else Path(package_root).resolve()
        repo_root = pkg_root.parent.parent
        pyproject_path = repo_root / "pyproject.toml"
        if (
            pkg_root.name != "hallucination_lab"
            or pkg_root.parent.name != "src"
            or not pyproject_path.is_file()
            or not (repo_root / ".git").exists()
        ):
            return None, _GIT_GAP_NOT_CHECKOUT
        project = tomllib.loads(pyproject_path.read_text(encoding="utf-8")).get("project")
        if not isinstance(project, Mapping) or project.get("name") != "hallucination-lab":
            return None, _GIT_GAP_NOT_CHECKOUT
    except (OSError, ValueError):
        return None, _GIT_GAP_NOT_CHECKOUT

    git_env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    git_env.update({"LC_ALL": "C", "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0"})
    if repo_root.parent != repo_root:
        git_env["GIT_CEILING_DIRECTORIES"] = str(repo_root.parent)

    def _git(*args: str) -> subprocess.CompletedProcess[str] | None:
        try:
            return subprocess.run(
                ["git", "--no-optional-locks", "-C", str(repo_root), *args],
                capture_output=True,
                text=True,
                env=git_env,
                timeout=_GIT_TIMEOUT_SECONDS,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None

    rev = _git("rev-parse", "--show-toplevel", "HEAD^{commit}")
    rev_lines = rev.stdout.splitlines() if rev and rev.returncode == 0 else []
    if len(rev_lines) != 2 or not _GIT_SHA40_RE.fullmatch(commit := rev_lines[1].strip().lower()):
        return None, _GIT_GAP_UNAVAILABLE
    try:
        if Path(rev_lines[0]).resolve() != repo_root:
            return None, _GIT_GAP_NOT_CHECKOUT
    except OSError:
        return None, _GIT_GAP_NOT_CHECKOUT

    tree = _git("ls-tree", "-r", "--name-only", "-z", commit, "--", *_GIT_PROD_PATHS)
    if tree is None or tree.returncode != 0:
        return None, _GIT_GAP_UNAVAILABLE
    head_files = {item for item in tree.stdout.split("\0") if item}
    if "src/hallucination_lab/__init__.py" not in head_files or "pyproject.toml" not in head_files:
        return None, _GIT_GAP_NOT_CHECKOUT

    try:
        disk_py = {
            f"src/hallucination_lab/{p.relative_to(pkg_root).as_posix()}"
            for p in pkg_root.rglob("*.py")
            if "__pycache__" not in p.parts
        }
    except OSError:
        return None, _GIT_GAP_UNAVAILABLE
    if disk_py != {p for p in head_files if p.startswith("src/hallucination_lab/") and p.endswith(".py")}:
        return None, _GIT_GAP_DIRTY

    diff = _git("diff", "--quiet", "--no-ext-diff", commit, "--", *_GIT_PROD_PATHS)
    if diff is None or diff.returncode not in (0, 1):
        return None, _GIT_GAP_UNAVAILABLE
    return (None, _GIT_GAP_DIRTY) if diff.returncode == 1 else (commit, None)


def compute_package_source_digest() -> str:
    """Compute path-independent SHA-256 over all installed ``hallucination_lab`` Python sources."""
    pkg_root = Path(__file__).resolve().parent.parent
    file_hashes: dict[str, str] = {}
    for py_path in sorted(pkg_root.rglob("*.py")):
        if "__pycache__" in py_path.parts:
            continue
        rel_posix = py_path.relative_to(pkg_root).as_posix()
        try:
            file_hashes[rel_posix] = hashlib.sha256(py_path.read_bytes()).hexdigest()
        except OSError as exc:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.identity",
                    field="code_digest",
                    impact="Cannot compute authoritative package source identity.",
                    message=f"Failed reading package source file for code identity: {type(exc).__name__}.",
                )
            ) from exc
    if not file_hashes:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.identity",
                field="code_digest",
                impact="No Python source files found for package code identity.",
                message="Unable to compute non-empty package source_tree_digest.",
            )
        )
    return sha256_canonical_json(file_hashes)


def collect_required_environment_identity() -> dict[str, Any]:
    """Collect required numerical runtime environment identity (lazy JAX/NumPy import)."""
    try:
        import jax  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415

        devices = list(jax.devices())
        env = {
            "python_major_minor": f"{sys.version_info.major}.{sys.version_info.minor}",
            "jax_version": str(getattr(jax, "__version__", "") or "").strip(),
            "numpy_version": str(getattr(np, "__version__", "") or "").strip(),
            "jax_enable_x64": bool(jax.config.jax_enable_x64),
            "device_platform": str(devices[0].platform).strip() if devices else "",
        }
    except (ImportError, OSError, RuntimeError) as exc:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.identity",
                field="environment",
                impact="Cannot determine required runtime environment identity.",
                message=f"Failed to inspect required runtime environment: {type(exc).__name__}.",
            )
        ) from exc

    for req_k in ("python_major_minor", "jax_version", "numpy_version", "device_platform"):
        if not _is_non_empty_str(env.get(req_k)):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.identity",
                    field=f"environment.{req_k}",
                    impact="Required environment identity field is empty; refusing unverified compatibility.",
                    message=f"Missing required environment identity field {req_k!r}.",
                )
            )
    return env


def _collect_adapter_identity(adapter: AF3AdapterProtocol) -> dict[str, Any]:
    """Extract model/weights digests and optional effective kernel policy from ``adapter``."""
    loaded = getattr(adapter, "loaded_params", None)
    raw_model = getattr(loaded, "model_digest", None) if loaded is not None else None
    if not _is_non_empty_str(raw_model):
        raw_model = getattr(adapter, "model_digest", None)
    raw_weights = getattr(loaded, "weights_digest", None) if loaded is not None else None
    if not _is_non_empty_str(raw_weights):
        raw_weights = getattr(adapter, "weights_digest", None)
    ident_hex = getattr(loaded, "identifier_hex", None) if loaded is not None else None
    out: dict[str, Any] = {
        "adapter_class": f"{type(adapter).__module__}.{type(adapter).__qualname__}",
        "model_digest": str(raw_model).strip() if _is_non_empty_str(raw_model) else "",
        "weights_digest": str(raw_weights).strip() if _is_non_empty_str(raw_weights) else "",
        "identifier_hex": str(ident_hex).strip() if _is_non_empty_str(ident_hex) else None,
    }
    raw_tier = getattr(adapter, "precision_tier", None)
    if raw_tier is None:
        raw_pol = getattr(adapter, "precision_policy", None)
        raw_tier = getattr(raw_pol, "tier", None)
    if isinstance(raw_tier, str) and raw_tier != "native":
        out["precision_tier"] = raw_tier
    raw_impl = getattr(adapter, "implementation", None)
    if isinstance(raw_impl, str) and raw_impl != "native":
        out["implementation"] = raw_impl
    raw_em = getattr(adapter, "execution_mode", None)
    if isinstance(raw_em, str) and raw_em != "auto":
        out["execution_mode"] = raw_em
    raw_cb = getattr(adapter, "compute_backend", None)
    if isinstance(raw_cb, str) and raw_cb != "native":
        out["compute_backend"] = raw_cb
    try:
        resolved_cgp = resolve_adapter_cuda_grad_precision(adapter)
    except ValueError as exc:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.identity",
                field="model.cuda_grad_precision",
                impact="Adapter exposed invalid or inconsistent cuda_grad_precision metadata.",
                message="Adapter model.cuda_grad_precision must be one of ['bf16', 'fp32', 'tf32'] or null.",
            )
        ) from exc
    if isinstance(resolved_cgp, str):
        out["cuda_grad_precision"] = resolved_cgp
    raw_ekp = getattr(adapter, "effective_kernel_policy", None)
    if raw_ekp is not None:
        try:
            out["effective_kernel_policy"] = validate_canonical_json_mapping(
                raw_ekp,
                field="model.effective_kernel_policy",
            )
        except (TypeError, ValueError) as exc:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.identity",
                    field="model.effective_kernel_policy",
                    impact="Adapter exposed malformed or non-canonical effective_kernel_policy metadata.",
                    message=f"Adapter effective_kernel_policy must be a finite canonical JSON mapping ({type(exc).__name__}).",
                )
            ) from exc
    return out


def resolve_effective_model_options(
    resolved_config: ResolvedConfig,
    *,
    adapter: Any | None = None,
    from_saved_snapshot: bool = False,
    prefer_adapter_defaults: bool = False,
    default_fresh_cgp: bool = False,
) -> tuple[str, str | None]:
    """Resolve effective ``(implementation, cuda_grad_precision)`` for fresh or resumed runs."""
    model_cfg = resolved_config.effective.get("model", {})
    tier = resolved_config.precision_policy.tier
    raw_impl = model_cfg.get("implementation")
    if raw_impl is not None:
        eff_impl = str(raw_impl)
    elif prefer_adapter_defaults and adapter is not None:
        ad_impl = getattr(adapter, "implementation", None)
        if isinstance(ad_impl, str) and ad_impl in VALID_IMPLEMENTATIONS:
            eff_impl = ad_impl
        else:
            eff_impl = legacy_default_implementation_for_tier(tier)
    elif from_saved_snapshot:
        eff_impl = legacy_default_implementation_for_tier(tier)
    else:
        eff_impl = default_implementation_for_tier(tier)

    if eff_impl not in CUDA_IMPLEMENTATIONS:
        return eff_impl, None

    raw_cgp = model_cfg.get("cuda_grad_precision")
    if raw_cgp is not None:
        return eff_impl, str(raw_cgp)
    if prefer_adapter_defaults and adapter is not None:
        ad_cgp = getattr(adapter, "cuda_grad_precision", None)
        if isinstance(ad_cgp, str) and ad_cgp in VALID_CUDA_GRAD_PRECISIONS:
            return eff_impl, ad_cgp
        return eff_impl, LEGACY_DEFAULT_CUDA_GRAD_PRECISION
    if from_saved_snapshot:
        return eff_impl, LEGACY_DEFAULT_CUDA_GRAD_PRECISION
    if default_fresh_cgp:
        return eff_impl, default_cuda_grad_precision_for_implementation(eff_impl)
    return eff_impl, None


def _derive_actual_cuda_grad_precision(
    *,
    eff_backend: str,
    configured: bool,
    cuda_calls: int,
    base_cgp: str | None,
) -> str | None:
    """Derive actual observed CUDA gradient precision from runtime execution counters."""
    if (
        eff_backend in ("jax_fallback", "configured_cuda_no_calls")
        or not configured
        or cuda_calls == 0
    ):
        return None
    if eff_backend == "mixed_cuda_and_jax_fallback":
        return f"mixed_{str(base_cgp).lower()}_and_jax_fallback"
    return None if base_cgp is None else str(base_cgp).lower()


def _apply_fast_cuda_runtime_overlay(
    fce: Mapping[str, Any],
    *,
    default_actual_impl: str,
    default_actual_backend: str,
    default_fallback_occurred: bool,
    default_fallback_reason: str | None,
) -> tuple[str, bool, str, str | None]:
    """Derive ``(actual_impl, fallback_occurred, actual_backend, fallback_reason)`` from runtime stats."""
    act_impl = str(fce.get("actual_implementation", default_actual_impl))
    fb_occurred = bool(fce.get("fallback_occurred", default_fallback_occurred))
    eff_rt_backend = str(fce.get("effective_runtime_backend", default_actual_backend))
    act_backend = default_actual_backend
    fb_reason = default_fallback_reason

    if fb_occurred:
        if eff_rt_backend:
            act_backend = eff_rt_backend
        reasons = fce.get("runtime_fallback_reasons")
        if isinstance(reasons, (list, tuple)) and len(reasons) > 0:
            fb_reason = str(reasons[0])
        elif fce.get("init_fallback_reason") is not None:
            fb_reason = str(fce["init_fallback_reason"])
    else:
        if eff_rt_backend == "hl_cuda_r10" or (
            eff_rt_backend == "configured_cuda_no_calls"
            and bool(fce.get("fast_cuda_configured", False))
        ):
            act_backend = "hl_cuda_r10"
        fb_reason = None
    return act_impl, fb_occurred, act_backend, fb_reason


def collect_runtime_provenance(
    *,
    resolved_config: ResolvedConfig,
    prepared: PreparedProblem,
    eval_protocol: EvalProtocol,
    schedule_spec_digest: str,
    adapter: AF3AdapterProtocol,
    extensions_identities: Mapping[str, ExtensionIdentity],
    root_seed: int,
    eval_seed: int,
    include_jax_devices: bool = True,
    from_saved_snapshot: bool = False,
    detect_git_commit_fn: Callable[[], tuple[str | None, str | None]] | None = None,
    compute_source_digest_fn: Callable[[], str] | None = None,
    collect_env_identity_fn: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Collect honest provenance and explicit evidence gaps."""
    evidence_gaps: dict[str, str] = {}
    git_fn = _detect_git_commit if detect_git_commit_fn is None else detect_git_commit_fn
    digest_fn = compute_package_source_digest if compute_source_digest_fn is None else compute_source_digest_fn
    env_fn = collect_required_environment_identity if collect_env_identity_fn is None else collect_env_identity_fn

    git_commit, git_gap = git_fn()
    if git_gap is not None:
        evidence_gaps["git_commit"] = git_gap

    jax_info: dict[str, Any] = {
        "jax_version": None,
        "platform": None,
        "device_count": None,
        "device_kinds": [],
        "xla_determinism": inspect_xla_determinism_state(),
    }
    peak_gpu_bytes: int | None = None

    if include_jax_devices:
        try:
            import jax  # noqa: PLC0415

            devices = list(jax.devices())
            jax_info["jax_version"] = str(getattr(jax, "__version__", "unknown"))
            jax_info["platform"] = str(devices[0].platform) if devices else None
            jax_info["device_count"] = len(devices)
            jax_info["device_kinds"] = [str(getattr(d, "device_kind", d.platform)) for d in devices]
            if devices and devices[0].platform in ("gpu", "cuda", "rocm"):
                try:
                    mstats = devices[0].memory_stats()
                    if isinstance(mstats, Mapping) and "peak_bytes_in_use" in mstats:
                        peak_gpu_bytes = int(mstats["peak_bytes_in_use"])
                    else:
                        evidence_gaps["peak_gpu_memory_bytes"] = "Device memory_stats did not report peak_bytes_in_use."
                except Exception:
                    evidence_gaps["peak_gpu_memory_bytes"] = "Device memory_stats unavailable."
            else:
                evidence_gaps["peak_gpu_memory_bytes"] = "Not applicable on non-GPU backend."
        except Exception:
            evidence_gaps["jax_runtime"] = "JAX device metadata unavailable."
    else:
        evidence_gaps["jax_runtime"] = "Deferred in read-only preflight check."
        evidence_gaps["peak_gpu_memory_bytes"] = "Not executed in preflight check."

    model_cfg = resolved_config.effective.get("model", {})
    adapter_id = _collect_adapter_identity(adapter)
    if not adapter_id["model_digest"]:
        evidence_gaps["model_digest"] = "Adapter did not expose a non-empty model_digest."
    if not adapter_id["weights_digest"]:
        evidence_gaps["weights_digest"] = "Adapter did not expose a non-empty weights_digest."

    eff_req_impl, eff_req_cgp = resolve_effective_model_options(
        resolved_config,
        from_saved_snapshot=from_saved_snapshot,
        default_fresh_cgp=True,
    )
    ekp_exec = (adapter_id.get("effective_kernel_policy") or {}).get("execution", {})

    code_digest = digest_fn()
    env_identity = env_fn() if include_jax_devices else None
    return {
        "package_version": hallucination_lab.__version__,
        "source_tree_digest": code_digest,
        "environment": env_identity,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "git_commit": git_commit,
        "jax": jax_info,
        "model": {
            "backend": str(model_cfg.get("backend", "af3")),
            "model_name": model_cfg.get("model_name"),
            "num_msa": int(model_cfg.get("num_msa", 1024)),
            "msa_sampling": str(model_cfg.get("msa_sampling", "af3")),
            "precision_tier": resolved_config.precision_policy.tier,
            "requested_tier": resolved_config.precision_policy.tier,
            "actual_tier": resolved_config.precision_policy.tier,
            "implementation": eff_req_impl,
            "requested_implementation": eff_req_impl,
            "actual_implementation": str(ekp_exec.get("actual_implementation", eff_req_impl)),
            "execution_mode": str(model_cfg.get("execution_mode", "auto")),
            "requested_execution_mode": str(model_cfg.get("execution_mode", "auto")),
            "actual_execution_mode": str(model_cfg.get("execution_mode", "auto")),
            "requested_backend": str(
                ekp_exec.get(
                    "requested_backend",
                    "hl_cuda_r10"
                    if eff_req_impl in CUDA_IMPLEMENTATIONS
                    else "jax_xla_tokamax_triton_cublas",
                )
            ),
            "actual_backend": str(ekp_exec.get("actual_backend", "jax_xla_tokamax_triton_cublas")),
            "fallback_occurred": bool(ekp_exec.get("fallback_occurred", False)),
            "fallback_reason": ekp_exec.get("fallback_reason", None),
            "requested_cuda_grad_precision": eff_req_cgp,
            # Actual execution precision starts as None until observed CUDA calls run
            # (synced by _finalize_provenance_metrics; configured precision lives in effective_kernel_policy).
            "actual_cuda_grad_precision": None,
            "msa_selection": summarize_prepared_msa_selection(
                prepared,
                num_msa=int(model_cfg.get("num_msa", 1024)),
            ),
            **adapter_id,
        },
        "extensions": {
            k: _extension_identity_to_dict(v)
            for k, v in sorted(extensions_identities.items())
        },
        "digests": {
            "config_digest": resolved_config.config_digest,
            "problem_digest": prepared.problem_digest,
            "space_digest": prepared.design_space.space_digest,
            "alphabet_digest": prepared.design_space.alphabet_digest,
            "precision_policy_digest": resolved_config.precision_policy.policy_digest,
            "eval_protocol_digest": eval_protocol.eval_protocol_digest,
            "schedule_spec_digest": schedule_spec_digest,
        },
        "randomness": {
            "root_seed": int(root_seed),
            "eval_seed": int(eval_seed),
            "eval_rng_policy": eval_protocol.eval_rng_policy,
        },
        "resource_metrics": {
            "wall_seconds": None,
            "max_rss_kb": None,
            "peak_gpu_memory_bytes": peak_gpu_bytes,
        },
        "evidence_gaps": evidence_gaps,
    }


def snapshot_fast_cuda_execution(adapter: Any) -> dict[str, Any] | None:
    """Capture pre-run Fast CUDA call counters so reused adapters emit exact per-run deltas."""
    fn = getattr(adapter, "fast_cuda_execution_stats", None)
    if not callable(fn):
        return None
    raw = fn()
    if not isinstance(raw, Mapping):
        return None
    out_snap: dict[str, Any] = {
        "fast_cuda_configured": bool(raw.get("fast_cuda_configured", False)),
        "requested_implementation": str(
            raw.get("requested_implementation")
            or getattr(adapter, "implementation", "native")
        ),
        "init_fallback_reason": raw.get("init_fallback_reason"),
        "cuda_calls": int(raw.get("cuda_calls", 0)),
        "runtime_jax_fallback_calls": int(raw.get("runtime_jax_fallback_calls", 0)),
        "runtime_fallback_counts": {
            str(k): int(v) for k, v in (raw.get("runtime_fallback_counts") or {}).items()
        },
    }
    if "cuda_backward_calls" in raw:
        out_snap["cuda_backward_calls"] = int(raw["cuda_backward_calls"])
    if "cuda_template_backward_ran_calls" in raw:
        out_snap["cuda_template_backward_ran_calls"] = int(raw["cuda_template_backward_ran_calls"])
    for k in (
        "requested_cuda_grad_precision",
        "cuda_prefix_precision",
        "cuda_grad_precision",
        "cuda_allow_graph",
        "cuda_template_gradient",
    ):
        if k in raw:
            out_snap[k] = raw[k]
    return out_snap


def summarize_fast_cuda_execution(
    adapter: Any,
    start_snapshot: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Summarize actual per-run CUDA vs JAX fallback execution without mutating model identity."""
    end = snapshot_fast_cuda_execution(adapter)
    if end is None:
        return None
    s_cuda = int(start_snapshot.get("cuda_calls", 0)) if isinstance(start_snapshot, Mapping) else 0
    s_fb = int(start_snapshot.get("runtime_jax_fallback_calls", 0)) if isinstance(start_snapshot, Mapping) else 0
    s_counts = (
        dict(start_snapshot.get("runtime_fallback_counts") or {})
        if isinstance(start_snapshot, Mapping)
        else {}
    )
    cuda_calls = max(0, int(end["cuda_calls"]) - s_cuda)
    fb_calls = max(0, int(end["runtime_jax_fallback_calls"]) - s_fb)
    delta_counts: dict[str, int] = {}
    for reason, cnt in sorted(end["runtime_fallback_counts"].items()):
        d = int(cnt) - int(s_counts.get(reason, 0))
        if d > 0:
            delta_counts[reason] = d
    configured = bool(end["fast_cuda_configured"])
    req_impl = str(end.get("requested_implementation") or "native")
    init_fb = end.get("init_fallback_reason")
    if not configured and cuda_calls == 0 and fb_calls == 0 and req_impl not in CUDA_IMPLEMENTATIONS:
        return None
    if not configured:
        eff_backend = "jax_fallback"
    elif cuda_calls > 0 and fb_calls == 0:
        eff_backend = "hl_cuda_r10"
    elif cuda_calls == 0 and fb_calls > 0:
        eff_backend = "jax_fallback"
    elif cuda_calls > 0 and fb_calls > 0:
        eff_backend = "mixed_cuda_and_jax_fallback"
    else:
        eff_backend = "configured_cuda_no_calls"
    fallback_occurred = bool((not configured) or fb_calls > 0)
    if req_impl == "balanced_cuda":
        actual_impl = "balanced_jax" if fallback_occurred else "balanced_cuda"
    elif req_impl == "fast":
        actual_impl = "fast_jax_fallback" if fallback_occurred else "fast"
    else:
        actual_impl = req_impl
    all_reasons = list(delta_counts.keys())
    if init_fb is not None and str(init_fb) not in all_reasons:
        all_reasons.insert(0, str(init_fb))
    summary: dict[str, Any] = {
        "fast_cuda_configured": configured,
        "requested_implementation": req_impl,
        "actual_implementation": actual_impl,
        "fallback_occurred": fallback_occurred,
        "init_fallback_reason": None if init_fb is None else str(init_fb),
        "effective_runtime_backend": eff_backend,
        "cuda_calls": cuda_calls,
        "runtime_jax_fallback_calls": fb_calls,
        "runtime_fallback_reasons": all_reasons,
        "runtime_fallback_counts": delta_counts,
    }
    if "cuda_backward_calls" in end:
        s_bwd = int(start_snapshot.get("cuda_backward_calls", 0)) if isinstance(start_snapshot, Mapping) else 0
        summary["cuda_backward_calls"] = max(0, int(end["cuda_backward_calls"]) - s_bwd)
    if "cuda_template_backward_ran_calls" in end:
        s_tbwd = int(start_snapshot.get("cuda_template_backward_ran_calls", 0)) if isinstance(start_snapshot, Mapping) else 0
        summary["cuda_template_backward_ran_calls"] = max(0, int(end["cuda_template_backward_ran_calls"]) - s_tbwd)
    raw_req_cgp = end.get("requested_cuda_grad_precision")
    if raw_req_cgp is None and req_impl in CUDA_IMPLEMENTATIONS:
        try:
            raw_req_cgp = resolve_adapter_cuda_grad_precision(
                adapter,
                implementation=req_impl,  # type: ignore[arg-type]
            )
        except ValueError:
            raw_req_cgp = None
    if raw_req_cgp is None and req_impl in CUDA_IMPLEMENTATIONS:
        raw_req_cgp = (
            str(end["cuda_grad_precision"]).lower()
            if end.get("cuda_grad_precision") is not None
            else default_cuda_grad_precision_for_implementation(req_impl)
        )
    req_cgp_norm = None if raw_req_cgp is None else str(raw_req_cgp).lower()
    raw_end_cgp = end.get("cuda_grad_precision")
    end_cgp_norm = None if raw_end_cgp is None else str(raw_end_cgp).lower()
    base_cgp = end_cgp_norm or req_cgp_norm or (
        default_cuda_grad_precision_for_implementation(req_impl)
        if eff_backend == "mixed_cuda_and_jax_fallback"
        else None
    )
    actual_cgp = _derive_actual_cuda_grad_precision(
        eff_backend=eff_backend,
        configured=configured,
        cuda_calls=cuda_calls,
        base_cgp=base_cgp,
    )
    summary["requested_cuda_grad_precision"] = req_cgp_norm
    summary["actual_cuda_grad_precision"] = actual_cgp
    for k in ("cuda_prefix_precision", "cuda_grad_precision", "cuda_allow_graph", "cuda_template_gradient"):
        if k in end:
            # Never claim an actual CUDA grad precision when zero CUDA calls executed.
            if k == "cuda_grad_precision" and (
                eff_backend in ("jax_fallback", "configured_cuda_no_calls") or cuda_calls == 0
            ):
                continue
            summary[k] = end[k]
    return summary


def build_execution_summary(
    *,
    precision_tier: str,
    requested_implementation: str,
    execution_mode: str,
    adapter: Any,
    fast_cuda_execution: Mapping[str, Any] | None = None,
    requested_cuda_grad_precision: str | None = None,
) -> dict[str, Any]:
    """Build unified requested/actual tier, implementation, mode, backend, and fallback summary."""
    ekp_exec: Mapping[str, Any] = {}
    ekp_cb: Mapping[str, Any] = {}
    raw_ekp = getattr(adapter, "effective_kernel_policy", None)
    if callable(raw_ekp):
        raw_ekp = raw_ekp()
    if isinstance(raw_ekp, Mapping):
        if isinstance(raw_ekp.get("execution"), Mapping):
            ekp_exec = raw_ekp["execution"]
        if isinstance(raw_ekp.get("compute_backend"), Mapping):
            ekp_cb = raw_ekp["compute_backend"]

    req_tier = str(precision_tier)
    req_impl = str(requested_implementation)
    req_mode = str(execution_mode)
    req_backend = str(
        ekp_exec.get(
            "requested_backend",
            "hl_cuda_r10" if req_impl in CUDA_IMPLEMENTATIONS else "jax_xla_tokamax_triton_cublas",
        )
    )
    act_impl = str(ekp_exec.get("actual_implementation", req_impl))
    act_backend = str(ekp_exec.get("actual_backend", "jax_xla_tokamax_triton_cublas"))
    fb_occurred = bool(ekp_exec.get("fallback_occurred", False))
    fb_reason = ekp_exec.get("fallback_reason", None)
    fb_reason_str = None if fb_reason is None else str(fb_reason)

    if fast_cuda_execution is not None:
        act_impl, fb_occurred, act_backend, fb_reason_str = _apply_fast_cuda_runtime_overlay(
            fast_cuda_execution,
            default_actual_impl=act_impl,
            default_actual_backend=act_backend,
            default_fallback_occurred=fb_occurred,
            default_fallback_reason=fb_reason_str,
        )

    req_cgp: str | None = None
    act_cgp: str | None = None
    if req_impl in CUDA_IMPLEMENTATIONS:
        raw_req_cgp = requested_cuda_grad_precision
        if raw_req_cgp is None and fast_cuda_execution is not None:
            raw_req_cgp = fast_cuda_execution.get("requested_cuda_grad_precision")
        if raw_req_cgp is None:
            try:
                raw_req_cgp = resolve_adapter_cuda_grad_precision(
                    adapter,
                    implementation=req_impl,  # type: ignore[arg-type]
                )
            except ValueError:
                raw_req_cgp = None
        if raw_req_cgp is None and ekp_cb.get("cuda_grad_precision") is not None:
            raw_req_cgp = str(ekp_cb["cuda_grad_precision"]).lower()
        req_cgp = (
            default_cuda_grad_precision_for_implementation(req_impl)
            if raw_req_cgp is None
            else str(raw_req_cgp).lower()
        )
        if fast_cuda_execution is not None and "actual_cuda_grad_precision" in fast_cuda_execution:
            raw_act_cgp = fast_cuda_execution["actual_cuda_grad_precision"]
            act_cgp = None if raw_act_cgp is None else str(raw_act_cgp).lower()
        elif fast_cuda_execution is not None:
            eff_rt_backend = str(fast_cuda_execution.get("effective_runtime_backend", act_backend))
            obs_cuda_calls = int(fast_cuda_execution.get("cuda_calls", 0))
            raw_base = fast_cuda_execution.get("cuda_grad_precision") or ekp_cb.get("cuda_grad_precision") or req_cgp
            act_cgp = _derive_actual_cuda_grad_precision(
                eff_backend=eff_rt_backend,
                configured=bool(fast_cuda_execution.get("fast_cuda_configured", False)),
                cuda_calls=obs_cuda_calls,
                base_cgp=raw_base,
            )
        else:
            # Without runtime call counters, zero CUDA calls are proven; keep actual precision None.
            act_cgp = None

    return {
        "requested_tier": req_tier,
        "actual_tier": req_tier,
        "requested_implementation": req_impl,
        "actual_implementation": act_impl,
        "requested_execution_mode": req_mode,
        "actual_execution_mode": req_mode,
        "requested_backend": req_backend,
        "actual_backend": act_backend,
        "requested_cuda_grad_precision": req_cgp,
        "actual_cuda_grad_precision": act_cgp,
        "fallback_occurred": fb_occurred,
        "fallback_reason": fb_reason_str,
    }


def _finalize_provenance_metrics(
    provenance: dict[str, Any],
    *,
    elapsed_seconds: float,
    fast_cuda_execution: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    out = _thaw_json(provenance)
    rm = dict(out.get("resource_metrics", {}))
    rm["wall_seconds"] = float(elapsed_seconds)
    try:
        # On Linux ru_maxrss is in KiB; on macOS it is bytes.
        rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        rm["max_rss_kb"] = rss if sys.platform != "darwin" else rss // 1024
    except Exception:
        rm["max_rss_kb"] = None
        out.setdefault("evidence_gaps", {})["max_rss_kb"] = "OS rusage unavailable."
    try:
        if "jax" in sys.modules:
            import jax  # noqa: PLC0415

            devices = list(jax.devices())
            if devices and devices[0].platform in ("gpu", "cuda", "rocm"):
                mstats = devices[0].memory_stats()
                if isinstance(mstats, Mapping) and "peak_bytes_in_use" in mstats:
                    rm["peak_gpu_memory_bytes"] = int(mstats["peak_bytes_in_use"])
                    out.get("evidence_gaps", {}).pop("peak_gpu_memory_bytes", None)
    except Exception:
        pass
    out["resource_metrics"] = rm
    if fast_cuda_execution is not None:
        fce = _thaw_json(fast_cuda_execution)
        out["fast_cuda_execution"] = fce
        # Sync top-level provenance.model actual execution fields from real runtime counts
        # while keeping static model.effective_kernel_policy untouched for resume identity.
        model_meta = out.get("model")
        if isinstance(model_meta, dict):
            act_impl, fb_occ, act_backend, fb_reason = _apply_fast_cuda_runtime_overlay(
                fce,
                default_actual_impl=str(model_meta.get("actual_implementation", "")),
                default_actual_backend=str(model_meta.get("actual_backend", "")),
                default_fallback_occurred=False,
                default_fallback_reason=model_meta.get("fallback_reason"),
            )
            model_meta["actual_implementation"] = act_impl
            model_meta["fallback_occurred"] = fb_occ
            if act_backend:
                model_meta["actual_backend"] = act_backend
            model_meta["fallback_reason"] = fb_reason
            if "requested_cuda_grad_precision" in fce:
                model_meta["requested_cuda_grad_precision"] = fce["requested_cuda_grad_precision"]
            if "actual_cuda_grad_precision" in fce:
                model_meta["actual_cuda_grad_precision"] = fce["actual_cuda_grad_precision"]
    return out


def build_snapshot_compatibility(
    *,
    resolved_config: ResolvedConfig,
    prepared: PreparedProblem,
    eval_protocol: EvalProtocol,
    schedule: ScheduleProtocol,
    schedule_spec_digest: str,
    adapter: AF3AdapterProtocol,
    extensions_identities: Mapping[str, ExtensionIdentity],
    root_seed: int,
    eval_seed: int,
    compute_source_digest_fn: Callable[[], str] | None = None,
    collect_env_identity_fn: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build strict compatibility metadata stored in every confirmed Snapshot."""
    digest_fn = compute_package_source_digest if compute_source_digest_fn is None else compute_source_digest_fn
    env_fn = collect_required_environment_identity if collect_env_identity_fn is None else collect_env_identity_fn

    model_cfg = resolved_config.effective.get("model", {})
    adapter_id = _collect_adapter_identity(adapter)
    pkg_ver = hallucination_lab.__version__.strip()
    if not pkg_ver:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.identity",
                field="package_version",
                impact="Cannot establish package version identity.",
                message="Missing non-empty package_version.",
            )
        )
    if not _is_non_empty_str(adapter_id.get("model_digest")):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.identity",
                field="model.model_digest",
                impact="Adapter did not provide a verifiable non-empty model_digest.",
                message="Adapter model_digest is missing or empty; refusing unverified compatibility identity.",
            )
        )
    if not _is_non_empty_str(adapter_id.get("weights_digest")):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.identity",
                field="model.weights_digest",
                impact="Adapter did not provide a verifiable non-empty weights_digest.",
                message="Adapter weights_digest is missing or empty; refusing unverified compatibility identity.",
            )
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "package_version": pkg_ver,
        "code_digest": digest_fn(),
        "environment": env_fn(),
        "config_digest": resolved_config.config_digest,
        "problem_digest": prepared.problem_digest,
        "space_digest": prepared.design_space.space_digest,
        "alphabet_digest": prepared.design_space.alphabet_digest,
        "precision_policy_digest": resolved_config.precision_policy.policy_digest,
        "eval_protocol_digest": eval_protocol.eval_protocol_digest,
        "schedule_spec_digest": schedule_spec_digest,
        "total_steps": int(schedule.total_steps),
        "root_seed": int(root_seed),
        "eval_seed": int(eval_seed),
        "model": {
            "backend": str(model_cfg.get("backend", "af3")),
            "model_name": model_cfg.get("model_name"),
            "num_msa": (
                int(getattr(adapter, "num_msa"))
                if getattr(adapter, "msa_sampling", None) is not None
                and isinstance(getattr(adapter, "num_msa", None), int)
                and not isinstance(getattr(adapter, "num_msa", None), bool)
                else int(model_cfg.get("num_msa", 1024))
            ),
            # Adapters without msa_sampling default strictly to "af3" so they cannot
            # silently resume a "fixed" snapshot.
            "msa_sampling": (
                getattr(adapter, "msa_sampling")
                if getattr(adapter, "msa_sampling", None) is not None
                else "af3"
            ),
            "msa_selection_digests": extract_msa_selection_digests(prepared),
            **(
                {"implementation": str(model_cfg["implementation"])}
                if isinstance(model_cfg.get("implementation"), str)
                and model_cfg.get("implementation") != "native"
                else {}
            ),
            **adapter_id,
        },
        "extensions": {
            k: _extension_identity_to_dict(v)
            for k, v in sorted(extensions_identities.items())
        },
    }


def _compat_error(
    field: str,
    impact: str,
    message: str,
    *,
    code: ErrorCode = ErrorCode.INTEGRITY,
) -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=code,
            phase="runtime.resume.compatibility",
            field=field,
            impact=impact,
            message=message,
        )
    )


def _verify_compatibility_dict(
    saved: Mapping[str, Any],
    active: Mapping[str, Any],
    *,
    field_prefix: str = "snapshot.compatibility",
) -> None:
    """Verify every required business/model/extension compatibility field matches strictly."""
    validate_compatibility_scalars_strict(
        saved,
        field_prefix=field_prefix,
        phase="runtime.resume.compatibility",
    )
    validate_compatibility_scalars_strict(
        active,
        field_prefix="active.compatibility",
        phase="runtime.resume.compatibility",
    )
    scalar_keys = (
        "schema_version",
        "package_version",
        "code_digest",
        "config_digest",
        "problem_digest",
        "space_digest",
        "alphabet_digest",
        "precision_policy_digest",
        "eval_protocol_digest",
        "schedule_spec_digest",
        "total_steps",
        "root_seed",
        "eval_seed",
    )
    non_empty_str_keys = frozenset({
        "package_version",
        "code_digest",
        "config_digest",
        "problem_digest",
        "space_digest",
        "alphabet_digest",
        "precision_policy_digest",
        "eval_protocol_digest",
        "schedule_spec_digest",
    })
    int_scalar_keys = frozenset({"schema_version", "total_steps", "root_seed", "eval_seed"})
    for k in scalar_keys:
        sv = saved.get(k)
        av = active.get(k)
        if k in int_scalar_keys and (type(sv) is not int or type(av) is not int):
            raise _compat_error(
                f"{field_prefix}.{k}",
                "Declared integer compatibility field has invalid non-integer type.",
                f"Compatibility field {k!r} must be an integer (not bool or float).",
            )
        if k in non_empty_str_keys and (not _is_non_empty_str(sv) or not _is_non_empty_str(av)):
            raise _compat_error(
                f"{field_prefix}.{k}",
                "Required compatibility identity field is missing or empty.",
                f"Missing or empty required compatibility field {k!r}; refusing unverified resume.",
            )
        if not canonical_typed_json_equal(sv, av):
            raise _compat_error(
                f"{field_prefix}.{k}",
                "Snapshot compatibility identity disagrees with active resume configuration.",
                f"Snapshot {k} mismatch; cannot resume incompatible run.",
            )

    saved_env = saved.get("environment")
    active_env = active.get("environment")
    if not isinstance(saved_env, Mapping) or not isinstance(active_env, Mapping):
        raise _compat_error(
            f"{field_prefix}.environment",
            "Snapshot is missing required runtime environment identity.",
            "Snapshot missing required environment identity block.",
        )
    for ek in ("python_major_minor", "jax_version", "numpy_version", "jax_enable_x64", "device_platform"):
        sv = saved_env.get(ek)
        av = active_env.get(ek)
        if ek == "jax_enable_x64":
            if not isinstance(sv, bool) or not isinstance(av, bool):
                raise _compat_error(
                    f"{field_prefix}.environment.{ek}",
                    "Malformed boolean environment identity field.",
                    "Snapshot environment.jax_enable_x64 must be bool.",
                )
        elif not _is_non_empty_str(sv) or not _is_non_empty_str(av):
            raise _compat_error(
                f"{field_prefix}.environment.{ek}",
                "Required environment identity field is missing or empty.",
                f"Missing or empty environment.{ek}; refusing unverified resume.",
            )
        if not canonical_typed_json_equal(sv, av):
            raise _compat_error(
                f"{field_prefix}.environment.{ek}",
                "Active runtime environment disagrees with snapshot environment.",
                f"Runtime environment.{ek} mismatch; cannot resume across incompatible runtime.",
            )

    saved_model = saved.get("model") if isinstance(saved.get("model"), Mapping) else {}
    active_model = active.get("model") if isinstance(active.get("model"), Mapping) else {}
    for mk in ("backend", "model_digest", "weights_digest"):
        if not _is_non_empty_str(saved_model.get(mk)) or not _is_non_empty_str(active_model.get(mk)):
            raise _compat_error(
                f"{field_prefix}.model.{mk}",
                "Model or weights identity is missing or empty; cannot verify resume identity.",
                f"Missing or empty model.{mk}; refusing unverified resume.",
            )
    for mk in ("backend", "model_name", "model_digest", "weights_digest"):
        sm_v = saved_model.get(mk)
        am_v = active_model.get(mk)
        if mk == "model_name" and (
            (sm_v is not None and not isinstance(sm_v, str))
            or (am_v is not None and not isinstance(am_v, str))
        ):
            raise _compat_error(
                f"{field_prefix}.model.model_name",
                "Snapshot model_name must be a string or null.",
                "Malformed model.model_name in snapshot compatibility.",
            )
        if not canonical_typed_json_equal(sm_v, am_v):
            raise _compat_error(
                f"{field_prefix}.model.{mk}",
                "Snapshot model or weights identity disagrees with active adapter.",
                f"Snapshot model.{mk} mismatch; cannot resume under different model/weights.",
            )

    # Enforce MSA sampling strategy & fixed-selection compatibility strictly on resume.
    saved_msa_sampling = saved_model.get("msa_sampling", "af3")
    active_msa_sampling = active_model.get("msa_sampling", "af3")
    if saved_msa_sampling != active_msa_sampling:
        raise _compat_error(
            f"{field_prefix}.model.msa_sampling",
            "Snapshot MSA sampling strategy disagrees with active resume configuration/adapter.",
            f"Snapshot model.msa_sampling ({saved_msa_sampling!r}) disagrees with "
            f"active ({active_msa_sampling!r}); refusing silent strategy switch on resume.",
        )
    if ("num_msa" in saved_model and "num_msa" in active_model) or active_msa_sampling == "fixed":
        sm_nmsa, am_nmsa = saved_model.get("num_msa"), active_model.get("num_msa")
        if sm_nmsa is None or am_nmsa is None or sm_nmsa != am_nmsa:
            raise _compat_error(
                f"{field_prefix}.model.num_msa",
                "Snapshot model.num_msa disagrees with active resume configuration/adapter.",
                f"Snapshot model.num_msa ({sm_nmsa!r}) disagrees with active ({am_nmsa!r}); "
                "cannot resume under different MSA budget.",
            )
    if ("msa_selection_digests" in saved_model and "msa_selection_digests" in active_model) or active_msa_sampling == "fixed":
        sm_seld, am_seld = saved_model.get("msa_selection_digests"), active_model.get("msa_selection_digests")
        fixed_incomplete = active_msa_sampling == "fixed" and (
            not sm_seld
            or not am_seld
            or any(v is None for v in sm_seld.values())
            or any(v is None for v in am_seld.values())
        )
        if sm_seld is None or am_seld is None or fixed_incomplete or not canonical_typed_json_equal(sm_seld, am_seld):
            raise _compat_error(
                f"{field_prefix}.model.msa_selection_digests",
                "Snapshot fixed-MSA row selection is incomplete or disagrees with reconstructed problem.",
                "Snapshot model.msa_selection_digests missing or mismatched; cannot resume.",
            )

    # Enforce precision_tier, implementation, execution_mode, and compute_backend strictly even
    # when custom/test adapters omit optional effective_kernel_policy metadata.
    saved_tier = saved_model.get("precision_tier", "native")
    active_tier = active_model.get("precision_tier", "native")
    saved_impl_default = (
        legacy_default_implementation_for_tier(saved_tier)
        if saved_tier in ("native", "balanced", "fast")
        else "native"
    )
    active_impl_default = (
        legacy_default_implementation_for_tier(active_tier)
        if active_tier in ("native", "balanced", "fast")
        else "native"
    )
    policy_checks = (
        ("precision_tier", saved_tier, active_tier, "precision tier"),
        (
            "implementation",
            saved_model.get("implementation", saved_impl_default),
            active_model.get("implementation", active_impl_default),
            "implementation",
        ),
        (
            "execution_mode",
            saved_model.get("execution_mode", "auto"),
            active_model.get("execution_mode", "auto"),
            "execution mode",
        ),
        (
            "compute_backend",
            saved_model.get("compute_backend", "native"),
            active_model.get("compute_backend", "native"),
            "backend",
        ),
    )
    saved_impl = policy_checks[1][1]
    for field_name, sv, av, switch_label in policy_checks:
        if not isinstance(sv, str) or not isinstance(av, str) or sv != av:
            raise _compat_error(
                f"{field_prefix}.model.{field_name}",
                f"Snapshot {field_name} disagrees with active resume configuration/adapter.",
                f"Snapshot model.{field_name} ({sv!r}) disagrees with "
                f"active ({av!r}); refusing silent {switch_label} switch on resume.",
            )

    saved_ekp = saved_model.get("effective_kernel_policy")
    active_ekp = active_model.get("effective_kernel_policy")
    if saved_ekp is not None:
        if active_ekp is None:
            raise _compat_error(
                f"{field_prefix}.model.effective_kernel_policy",
                "Snapshot declares effective_kernel_policy, but active adapter omitted it.",
                "Missing active model.effective_kernel_policy; refusing unverified resume against snapshot.",
            )
        if not canonical_typed_json_equal(saved_ekp, active_ekp):
            raise _compat_error(
                f"{field_prefix}.model.effective_kernel_policy",
                "Snapshot effective kernel policy disagrees with active adapter.",
                "Snapshot model.effective_kernel_policy mismatch; cannot resume under different kernel policy.",
            )

    def _parse_compat_cuda_grad_precision(
        model_meta: Mapping[str, Any],
        *,
        is_cuda_impl: bool,
    ) -> str | None:
        if "cuda_grad_precision" not in model_meta or model_meta["cuda_grad_precision"] is None:
            if not is_cuda_impl:
                return None
            # Older snapshots omitted or nulled model.cuda_grad_precision to mean BF16.
            ekp = model_meta.get("effective_kernel_policy")
            if isinstance(ekp, Mapping):
                ekp_cb = ekp.get("compute_backend")
                if isinstance(ekp_cb, Mapping) and ekp_cb.get("cuda_grad_precision") is not None:
                    ekp_cgp = str(ekp_cb["cuda_grad_precision"]).strip().lower()
                    if ekp_cgp in VALID_CUDA_GRAD_PRECISIONS and ekp_cgp != LEGACY_DEFAULT_CUDA_GRAD_PRECISION:
                        raise _compat_error(
                            f"{field_prefix}.model.cuda_grad_precision",
                            "Compatibility metadata omitted model.cuda_grad_precision while effective_kernel_policy declared non-legacy precision.",
                            "Inconsistent omitted model.cuda_grad_precision vs effective_kernel_policy; refusing ambiguous resume.",
                        )
            return LEGACY_DEFAULT_CUDA_GRAD_PRECISION
        raw_val = model_meta["cuda_grad_precision"]
        if type(raw_val) is not str or raw_val not in VALID_CUDA_GRAD_PRECISIONS:
            raise _compat_error(
                f"{field_prefix}.model.cuda_grad_precision",
                "Compatibility metadata contains an invalid model.cuda_grad_precision value.",
                "Malformed model.cuda_grad_precision; expected one of ['bf16', 'fp32', 'tf32'] or null.",
            )
        if not is_cuda_impl:
            raise _compat_error(
                f"{field_prefix}.model.cuda_grad_precision",
                "Non-CUDA compatibility metadata cannot specify model.cuda_grad_precision.",
                "Snapshot model.cuda_grad_precision is only valid for CUDA implementations.",
            )
        return raw_val

    is_cuda_impl = saved_impl in CUDA_IMPLEMENTATIONS
    saved_cgp = _parse_compat_cuda_grad_precision(saved_model, is_cuda_impl=is_cuda_impl)
    active_cgp = _parse_compat_cuda_grad_precision(active_model, is_cuda_impl=is_cuda_impl)
    if saved_cgp != active_cgp:
        raise _compat_error(
            f"{field_prefix}.model.cuda_grad_precision",
            "Snapshot cuda_grad_precision disagrees with active resume configuration/adapter.",
            "Snapshot model.cuda_grad_precision disagrees with active configuration; refusing silent CUDA precision switch on resume.",
        )

    saved_exts = saved.get("extensions") if isinstance(saved.get("extensions"), Mapping) else {}
    active_exts = active.get("extensions") if isinstance(active.get("extensions"), Mapping) else {}
    if any(not isinstance(k, str) for k in saved_exts.keys()) or set(saved_exts.keys()) != set(active_exts.keys()):
        raise _compat_error(
            f"{field_prefix}.extensions",
            "Snapshot extension set disagrees with active resume extensions.",
            "Extension roles mismatch between snapshot and active resume request.",
        )
    for role in sorted(saved_exts.keys()):
        se = saved_exts[role]
        ae = active_exts[role]
        if not isinstance(se, Mapping) or not isinstance(ae, Mapping):
            raise _compat_error(
                f"{field_prefix}.extensions.{role}",
                "Malformed extension identity in snapshot.",
                f"Malformed extension identity for {role!r}.",
            )
        se_loc = se.get("locator")
        se_is_main = isinstance(se_loc, str) and (
            se_loc.split(":", 1)[0] == "__main__" or se_loc.split(":", 1)[0].startswith("__main__.")
        )
        if se.get("cross_process_locatable") is not True or se_is_main:
            raise _compat_error(
                f"{field_prefix}.extensions.{role}",
                "Snapshot references an in-process-only extension that cannot be resumed cross-process.",
                f"Extension {role!r} in snapshot is not cross-process locatable.",
                code=ErrorCode.CONTRACT,
            )
        if ae.get("cross_process_locatable") is not True:
            raise _compat_error(
                f"{field_prefix}.extensions.{role}",
                "Resume requires cross-process locatable extension implementations.",
                f"Active extension {role!r} is not cross-process locatable.",
                code=ErrorCode.CONTRACT,
            )
        for ek in (
            "role",
            "id",
            "extension_version",
            "params",
            "locator",
            "direction",
            "comparability_scope",
            "term_descriptions",
            "state_version",
            "restore_compatibility",
            "identity_digest",
        ):
            sv = se.get(ek)
            av = ae.get(ek)
            if ek in ("params", "term_descriptions"):
                same = canonical_typed_json_equal(sv, av)
            else:
                same = (type(sv) is type(av)) and (sv == av)
            if not same:
                raise _compat_error(
                    f"{field_prefix}.extensions.{role}.{ek}",
                    "Active extension identity disagrees with snapshot extension identity.",
                    f"Extension {role!r} field {ek!r} mismatch on resume.",
                )
