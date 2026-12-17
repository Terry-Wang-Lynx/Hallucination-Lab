"""Bridge the two CUDA profiles to the native trunk and gradient libraries.

cuda_profile_for_implementation selects FP16/BF16 prefix passes and a TF32
final pass for balanced_cuda, or FP8 and BF16 for fast. The final precision
applies to forward and backward and can be overridden in the config.
Startup checks both libraries. With zero recycles the runtime executes
only the differentiable pass and skips the prefix computation.

CudaRuntime owns the native handles. forward_and_save returns logits
of shape (tokens, tokens, 64) and a generation number. backward_three_channel
uses saved activations only for that generation. If another state has
replaced them, it rebinds the inputs and recomputes the required pass.
The adapter records any fallback to JAX.
"""

from __future__ import annotations

import contextlib
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
from collections import OrderedDict
from dataclasses import dataclass
from enum import IntEnum
import hashlib
import json
import os
from pathlib import Path
import struct
import threading
from typing import Any, Mapping

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from alphafold3.model import protein_data_processing as af3_pdp
from alphafold3.model.network import featurization as af3_featurization
from alphafold3.model import params as af3_params
from alphafold3.model.network import template_modules as af3_template_modules
from alphafold3.model.scoring import scoring as af3_scoring

CUDA_DIR_ENV = "HALLUCINATION_LAB_CUDA_DIR"
CUDA_WEIGHTS_DIR_ENV = "HALLUCINATION_LAB_CUDA_WEIGHTS_DIR"
FAST_CUDA_DIR_ENV = "HALLUCINATION_LAB_FAST_CUDA_DIR"
FAST_CUDA_ALT_DIR_ENV = "SBP_AF3_CUDA_DIR"
CUDA_DISABLE_ENV = "HALLUCINATION_LAB_DISABLE_CUDA"
FAST_CUDA_DISABLE_ENV = "HALLUCINATION_LAB_DISABLE_FAST_CUDA"

ABI_VERSION = 1
PSEUDO20_WIDTH = 20
RESTYPE_WIDTH = 31
MSA_FEAT_WIDTH = 34
TARGET_TOKEN_WIDTH = 63
ATOM_ACT_WIDTH = 384
TARGET_FEAT_WIDTH = 447

_c_f32_p = C.POINTER(C.c_float)
_c_i32_p = C.POINTER(C.c_int32)
_c_u8_p = C.POINTER(C.c_uint8)


class FwdPrecision(IntEnum):
    FP32 = 0
    TF32 = 1
    FP16_BF16 = 2
    FAST_FP8 = 3
    FP16_PAIR32 = 4


class GradPrecision(IntEnum):
    FP32 = 0
    TF32 = 1
    BF16 = 2
    FP64 = 3


class GradSoftKind(IntEnum):
    FROM_HYBRID_DIR = 0
    DENSE_HYBRID = 1
    RAW_SEQ = 2


class MemorySpace(IntEnum):
    HOST = 0
    DEVICE = 1


class PairDtype(IntEnum):
    NONE = 0
    F32 = 1
    BF16 = 2


class ProfileMode(IntEnum):
    NATIVE = 0
    REPLACE = 1
    QUERY_ONLY = 2


class MsaDrawMode(IntEnum):
    PREFIX = 0
    PASS = 1
    SLOT = 2


class _CGather(C.Structure):
    _fields_ = [("indices", _c_i32_p), ("mask", _c_f32_p)]


class _CTemplatePass(C.Structure):
    _fields_ = [
        ("repeat", C.c_int32),
        ("distogram_bins", C.c_int32),
        ("has_geometry", C.c_uint8),
        ("reserved", C.c_uint8 * 7),
        ("aatype", _c_i32_p),
        ("distogram_bin", _c_i32_p),
        ("pseudo_beta_mask_2d", _c_f32_p),
        ("unit_vector", _c_f32_p),
        ("backbone_mask_2d", _c_f32_p),
    ]


class _CCarrier(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("memory_space", C.c_int32),
        ("tokens", C.c_int32),
        ("dense", C.c_int32),
        ("subsets", C.c_int32),
        ("queries", C.c_int32),
        ("keys", C.c_int32),
        ("msa_rows", C.c_int32),
        ("template_total_slots", C.c_int32),
        ("template_pass_count", C.c_int32),
        ("aatype", _c_i32_p),
        ("profile", _c_f32_p),
        ("deletion_mean", _c_f32_p),
        ("msa_rows_data", _c_i32_p),
        ("deletion_matrix", _c_f32_p),
        ("msa_mask", _c_f32_p),
        ("residue_index", _c_i32_p),
        ("token_index", _c_i32_p),
        ("asym_id", _c_i32_p),
        ("entity_id", _c_i32_p),
        ("sym_id", _c_i32_p),
        ("seq_mask", _c_f32_p),
        ("bond_matrix", _c_f32_p),
        ("ref_pos", _c_f32_p),
        ("ref_mask", _c_f32_p),
        ("ref_element", _c_i32_p),
        ("ref_charge", _c_f32_p),
        ("ref_atom_name_chars", _c_i32_p),
        ("ref_space_uid", _c_i32_p),
        ("token_atoms_to_queries", _CGather),
        ("queries_to_keys", _CGather),
        ("queries_to_token_atoms", _CGather),
        ("tokens_to_queries", _CGather),
        ("tokens_to_keys", _CGather),
        ("template_passes", C.POINTER(_CTemplatePass)),
        ("has_atom_content_key", C.c_uint8),
        ("validate_gather_bounds", C.c_uint8),
        ("reserved", C.c_uint8 * 6),
        ("atom_content_key", C.c_uint8 * 32),
        ("stream", C.c_void_p),
    ]


class _CFwdConfig(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("bundle_dir", C.c_char_p),
        ("device_id", C.c_int32),
        ("precision", C.c_int32),
        ("msa_cap", C.c_int32),
        ("atom_cache_capacity", C.c_int32),
        ("warm_half_weights", C.c_uint8),
        ("warm_cublas", C.c_uint8),
        ("allow_non_af3_family", C.c_uint8),
        ("reserved", C.c_uint8 * 5),
        ("memory_budget_gb", C.c_double),
    ]


class _CFwdModelInfo(C.Structure):
    _fields_ = [
        ("pair_channels", C.c_int32),
        ("single_channels", C.c_int32),
        ("msa_channels", C.c_int32),
        ("target_feat_width", C.c_int32),
        ("distogram_bins", C.c_int32),
        ("msa_blocks", C.c_int32),
        ("pairformer_blocks", C.c_int32),
        ("template_blocks", C.c_int32),
        ("template_channels", C.c_int32),
        ("precision", C.c_int32),
        ("device_id", C.c_int32),
        ("compute_capability", C.c_int32),
        ("fp8_enabled", C.c_uint8),
        ("reserved", C.c_uint8 * 3),
        ("weight_device_bytes", C.c_uint64),
    ]


class _CFwdSoftSeq(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("memory_space", C.c_int32),
        ("tokens", C.c_int32),
        ("profile_mode", C.c_int32),
        ("pseudo_seq", _c_f32_p),
        ("profile_seq", _c_f32_p),
        ("design_mask", _c_u8_p),
    ]


class _CFwdRunOptions(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("recycles", C.c_int32),
        ("msa_draw_mode", C.c_int32),
        ("init_memory_space", C.c_int32),
        ("msa_seed", C.c_uint64),
        ("init_prev_pair", _c_f32_p),
        ("init_prev_single", _c_f32_p),
        ("allow_cuda_graph", C.c_uint8),
        ("check_finite", C.c_uint8),
        ("compute_distogram_even_if_null", C.c_uint8),
        ("preserve_prev_in_device_view", C.c_uint8),
        ("sync_device_outputs", C.c_uint8),
        ("strict_distogram_f32", C.c_uint8),
        ("reserved", C.c_uint8 * 2),
        ("stream", C.c_void_p),
    ]


class _CFwdOutputs(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("memory_space", C.c_int32),
        ("distogram_logits", _c_f32_p),
        ("pair", _c_f32_p),
        ("single", _c_f32_p),
        ("prev_pair", _c_f32_p),
        ("prev_single", _c_f32_p),
        ("target_feat", _c_f32_p),
    ]


class _CFwdStats(C.Structure):
    _fields_ = [
        ("passes_run", C.c_int32),
        ("tokens", C.c_int32),
        ("msa_rows_used", C.c_int32),
        ("pair_channels", C.c_int32),
        ("single_channels", C.c_int32),
        ("distogram_bins", C.c_int32),
        ("target_feat_width", C.c_int32),
        ("pair_is_bf16_internal", C.c_uint8),
        ("in_place_recycle", C.c_uint8),
        ("fp8_enabled", C.c_uint8),
        ("mask_all_ones", C.c_uint8),
        ("atom_encoder_cache_hit", C.c_uint8),
        ("cuda_graph_captured", C.c_uint8),
        ("cuda_graph_replayed", C.c_uint8),
        ("soft_seq_active", C.c_uint8),
        ("timing_synchronized", C.c_uint8),
        ("reserved", C.c_uint8 * 7),
        ("atom_encoder_ms", C.c_double),
        ("trunk_ms", C.c_double),
        ("head_and_copy_ms", C.c_double),
        ("total_ms", C.c_double),
    ]


class _CFwdDeviceView(C.Structure):
    _fields_ = [
        ("tokens", C.c_int32),
        ("msa_rows_used", C.c_int32),
        ("pair_channels", C.c_int32),
        ("single_channels", C.c_int32),
        ("distogram_bins", C.c_int32),
        ("target_feat_width", C.c_int32),
        ("pair_dtype", C.c_int32),
        ("prev_pair_dtype", C.c_int32),
        ("run_generation", C.c_uint64),
        ("pair", C.c_void_p),
        ("single", _c_f32_p),
        ("prev_pair", C.c_void_p),
        ("prev_single", _c_f32_p),
        ("target_feat", _c_f32_p),
        ("distogram_logits", _c_f32_p),
    ]


class _CGradConfig(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("bundle_dir", C.c_char_p),
        ("device_id", C.c_int32),
        ("precision", C.c_int32),
        ("msa_cap", C.c_int32),
        ("atom_cache_capacity", C.c_int32),
        ("keep_pf_saves", C.c_int32),
        ("transition_chunk_elems", C.c_uint64),
        ("enable_flash", C.c_uint8),
        ("deterministic", C.c_uint8),
        ("use_growable_arena", C.c_uint8),
        ("allow_non_af3_family", C.c_uint8),
        ("reserved", C.c_uint8 * 4),
    ]


class _CGradCarrierAux(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("memory_space", C.c_int32),
        ("has_pseudo_beta", C.c_uint8),
        ("allow_cross_token_pseudo_beta", C.c_uint8),
        ("reserved", C.c_uint8 * 6),
        ("token_atoms_to_pseudo_beta", _CGather),
        ("is_ligand", _c_i32_p),
        ("is_dna", _c_i32_p),
        ("is_rna", _c_i32_p),
        ("is_modified", _c_i32_p),
    ]


class _CGradPrevState(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("memory_space", C.c_int32),
        ("tokens", C.c_int32),
        ("prev_pair_dtype", C.c_int32),
        ("prev_pair", C.c_void_p),
        ("prev_single", _c_f32_p),
        ("atom_token_act", _c_f32_p),
        ("atom_act_stride", C.c_int32),
        ("atom_act_col_offset", C.c_int32),
    ]


class _CGradSoftInput(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("memory_space", C.c_int32),
        ("kind", C.c_int32),
        ("tokens", C.c_int32),
        ("msa_rows", C.c_int32),
        ("profile_mode", C.c_int32),
        ("query_only_msa", C.c_int32),
        ("template_gradient", C.c_int8),
        ("tie_profile_to_pseudo", C.c_uint8),
        ("reserved", C.c_uint8 * 2),
        ("design_count", C.c_int32),
        ("design_mask_i32", _c_i32_p),
        ("design_mask_u8", _c_u8_p),
        ("design_tokens", _c_i32_p),
        ("pseudo_seq", _c_f32_p),
        ("pseudo20", _c_f32_p),
        ("profile_seq", _c_f32_p),
        ("target_token_feat", _c_f32_p),
        ("msa_feat", _c_f32_p),
        ("msa_mask", _c_f32_p),
        ("msa_soft_mask", _c_f32_p),
    ]


class _CGradRunOptions(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("precision_override", C.c_int32),
        ("keep_pf_saves_override", C.c_int32),
        ("strict_distogram_f32", C.c_uint8),
        ("check_finite", C.c_uint8),
        ("sync_device_outputs", C.c_uint8),
        ("reserved", C.c_uint8 * 5),
        ("stream", C.c_void_p),
    ]


class _CGradOutputs(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("memory_space", C.c_int32),
        ("design_count", C.c_int32),
        ("reserved", C.c_int32),
        ("distogram_logits", _c_f32_p),
        ("grad_pseudo20", _c_f32_p),
        ("grad_pseudo_full", _c_f32_p),
        ("grad_profile_full", _c_f32_p),
        ("grad_target_feat", _c_f32_p),
        ("grad_prev_pair", _c_f32_p),
        ("grad_prev_single", _c_f32_p),
    ]


class _CGradReadiness(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("abi_version", C.c_uint32),
        ("compiled_real_bytes", C.c_uint32),
        ("ready_flags", C.c_uint32),
        ("cuda_device_count", C.c_int32),
        ("device_id", C.c_int32),
        ("compute_capability", C.c_int32),
        ("precision", C.c_int32),
        ("flash_enabled", C.c_uint8),
        ("deterministic", C.c_uint8),
        ("growable_arena", C.c_uint8),
        ("weights_frozen", C.c_uint8),
        ("carrier_loaded", C.c_uint8),
        ("pseudo_beta_loaded", C.c_uint8),
        ("hybrid_overlay_loaded", C.c_uint8),
        ("saved_forward_valid", C.c_uint8),
        ("pair_channels", C.c_int32),
        ("single_channels", C.c_int32),
        ("msa_channels", C.c_int32),
        ("target_feat_width", C.c_int32),
        ("distogram_bins", C.c_int32),
        ("msa_blocks", C.c_int32),
        ("pairformer_blocks", C.c_int32),
        ("template_blocks", C.c_int32),
        ("template_channels", C.c_int32),
        ("template_bins", C.c_int32),
        ("distogram_sym_scale", C.c_float),
        ("tokens", C.c_int32),
        ("dense", C.c_int32),
        ("msa_rows", C.c_int32),
        ("pseudo_beta_valid_count", C.c_int32),
        ("hybrid_design_count", C.c_int32),
        ("hybrid_profile_mode", C.c_int32),
        ("hybrid_template_gradient", C.c_uint8),
        ("saved_template_gradient", C.c_uint8),
        ("reserved", C.c_uint8 * 2),
        ("saved_design_count", C.c_int32),
        ("loaded_param_count", C.c_uint32),
        ("nonzero_weight_grad_ptrs", C.c_uint32),
        ("weight_device_bytes", C.c_uint64),
        ("arena_held_bytes", C.c_uint64),
        ("saved_generation", C.c_uint64),
    ]


class _CGradStats(C.Structure):
    _fields_ = [
        ("tokens", C.c_int32),
        ("msa_rows_used", C.c_int32),
        ("design_count", C.c_int32),
        ("precision_used", C.c_int32),
        ("keep_pf_saves_used", C.c_int32),
        ("distogram_bins", C.c_int32),
        ("atom_act_reused_external", C.c_uint8),
        ("atom_encoder_cache_hit", C.c_uint8),
        ("template_backward_ran", C.c_uint8),
        ("template_geom_scratch_sink", C.c_uint8),
        ("bf16_trunk_active", C.c_uint8),
        ("strict_distogram_f32", C.c_uint8),
        ("timing_synchronized", C.c_uint8),
        ("reserved", C.c_uint8),
        ("arena_high_bytes", C.c_uint64),
        ("arena_held_bytes", C.c_uint64),
        ("atom_encoder_ms", C.c_double),
        ("forward_ms", C.c_double),
        ("backward_ms", C.c_double),
        ("total_ms", C.c_double),
    ]


def _f32_p(arr: np.ndarray | None):
    return None if arr is None else arr.ctypes.data_as(_c_f32_p)


def _i32_p(arr: np.ndarray | None):
    return None if arr is None else arr.ctypes.data_as(_c_i32_p)


def _u8_p(arr: np.ndarray | None):
    return None if arr is None else arr.ctypes.data_as(_c_u8_p)


def _as_f32(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float32)


def _as_i32(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.int32)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class VerifiedFastCudaBundle:
    cuda_dir: Path
    grad_lib_path: Path
    fwd_lib_path: Path
    weight_bundle_dir: Path
    checkpoint_sha256: str
    manifest_sha256: str
    grad_lib_sha256: str
    fwd_lib_sha256: str


_BUNDLE_LOCK = threading.Lock()
_PRELOADED_DIRS: set[str] = set()
_FILE_SHA_CACHE: dict[tuple[str, int, int, int, int], str] = {}
_PROBE_ERROR_CACHE: dict[str, str | None] = {}


def _sha256_file_fast(path: Path) -> str:
    with path.open("rb") as f:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(f, "sha256").hexdigest()
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def _file_stat_key(path: Path) -> tuple[str, int, int, int, int]:
    st = path.stat()
    return (
        str(path.resolve()),
        int(st.st_ino),
        int(st.st_size),
        int(st.st_mtime_ns),
        int(st.st_ctime_ns),
    )


def _cached_sha256_file(path: Path) -> str:
    key = _file_stat_key(path)
    val = _FILE_SHA_CACHE.get(key)
    if val is None:
        val = _sha256_file_fast(path)
        _FILE_SHA_CACHE[key] = val
    return val


def _cached_sha256_files_parallel(paths: list[Path] | tuple[Path, ...]) -> dict[Path, str]:
    out: dict[Path, str] = {}
    missing: list[tuple[Path, tuple[str, int, int, int, int]]] = []
    seen_keys: dict[tuple[str, int, int, int, int], list[Path]] = {}
    for p in paths:
        key = _file_stat_key(p)
        val = _FILE_SHA_CACHE.get(key)
        if val is not None:
            out[p] = val
            continue
        if key not in seen_keys:
            seen_keys[key] = [p]
            missing.append((p, key))
        else:
            seen_keys[key].append(p)
    if len(missing) == 1:
        p, key = missing[0]
        val = _sha256_file_fast(p)
        _FILE_SHA_CACHE[key] = val
        for dst in seen_keys[key]:
            out[dst] = val
    elif len(missing) > 1:
        max_workers = min(8, len(missing))
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            digests = list(ex.map(_sha256_file_fast, [p for p, _ in missing]))
        for (_, key), val in zip(missing, digests):
            _FILE_SHA_CACHE[key] = val
            for dst in seen_keys[key]:
                out[dst] = val
    return out


def resolve_fast_cuda_dir(fast_cuda_dir: str | Path | None = None) -> Path | None:
    """Resolve native CUDA runtime directory strictly from explicit arg or environment variable."""
    if (
        os.environ.get(CUDA_DISABLE_ENV, "").strip().lower() in ("1", "true", "yes")
        or os.environ.get(FAST_CUDA_DISABLE_ENV, "").strip().lower() in ("1", "true", "yes")
    ):
        return None
    raw = str(fast_cuda_dir).strip() if fast_cuda_dir is not None else ""
    if not raw:
        raw = os.environ.get(CUDA_DIR_ENV, "").strip()
    if not raw:
        raw = os.environ.get(FAST_CUDA_DIR_ENV, "").strip()
    if not raw:
        raw = os.environ.get(FAST_CUDA_ALT_DIR_ENV, "").strip()
    if not raw:
        return None
    cand = Path(raw)
    if not cand.is_dir():
        return None
    return cand.resolve()


@dataclass(frozen=True)
class CudaRuntimeProfile:
    """Concrete CUDA runtime precision and execution settings for a CUDA implementation."""

    fwd_precision: FwdPrecision
    grad_precision: GradPrecision
    allow_cuda_graph: bool
    template_gradient: bool
    deterministic: bool = True


def _parse_fwd_precision(raw: FwdPrecision | str) -> FwdPrecision:
    if isinstance(raw, FwdPrecision):
        return raw
    key = str(raw).strip().upper()
    try:
        return FwdPrecision[key]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported CUDA prefix precision {raw!r}; expected one of {[e.name for e in FwdPrecision]}."
        ) from exc


def _parse_grad_precision(raw: GradPrecision | str) -> GradPrecision:
    if isinstance(raw, GradPrecision):
        return raw
    key = str(raw).strip().upper()
    try:
        gp = GradPrecision[key]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported CUDA grad precision {raw!r}; expected one of {[e.name for e in GradPrecision if e != GradPrecision.FP64]}."
        ) from exc
    if gp == GradPrecision.FP64:
        raise ValueError("CUDA runtime gradient library rejects FP64 precision.")
    return gp


def cuda_profile_for_implementation(
    implementation: str,
    *,
    fwd_precision: FwdPrecision | str | None = None,
    grad_precision: GradPrecision | str | None = None,
    allow_cuda_graph: bool | None = None,
    template_gradient: bool | None = None,
    deterministic: bool = True,
) -> CudaRuntimeProfile:
    """Return the canonical CUDA runtime profile for ``balanced_cuda`` or ``fast``."""
    if implementation == "balanced_cuda":
        default_fwd = FwdPrecision.FP16_BF16
        default_grad = GradPrecision.TF32
        default_graph = True
        default_tg = True
    elif implementation == "fast":
        default_fwd = FwdPrecision.FAST_FP8
        default_grad = GradPrecision.BF16
        default_graph = True
        default_tg = True
    else:
        raise ValueError(f"Implementation {implementation!r} does not use the CUDA runtime.")
    return CudaRuntimeProfile(
        fwd_precision=default_fwd if fwd_precision is None else _parse_fwd_precision(fwd_precision),
        grad_precision=default_grad if grad_precision is None else _parse_grad_precision(grad_precision),
        allow_cuda_graph=default_graph if allow_cuda_graph is None else bool(allow_cuda_graph),
        template_gradient=default_tg if template_gradient is None else bool(template_gradient),
        deterministic=bool(deterministic),
    )


_PRELOADED_CUDART: dict[str, C.CDLL] = {}


def _preload_cuda13_runtime(cuda_dir: Path) -> None:
    """Preload bundled CUDA 13 shared libraries with RTLD_GLOBAL without requiring LD_LIBRARY_PATH."""
    key = str(cuda_dir)
    if key in _PRELOADED_DIRS:
        return
    for name in ("libcudart.so.13", "libcublasLt.so.13", "libcublas.so.13"):
        p = cuda_dir / name
        if p.is_file():
            lib = C.CDLL(str(p), mode=C.RTLD_GLOBAL)
            if name == "libcudart.so.13":
                _PRELOADED_CUDART[key] = lib
    _PRELOADED_DIRS.add(key)


def trim_cuda_mempool(cuda_dir: Path, device_id: int = 0) -> bool:
    """Return whether the CUDA driver accepted the request to trim the default memory pool."""
    key = str(cuda_dir)
    lib = _PRELOADED_CUDART.get(key)
    if lib is None:
        p = cuda_dir / "libcudart.so.13"
        if p.is_file():
            try:
                lib = C.CDLL(str(p), mode=C.RTLD_GLOBAL)
                _PRELOADED_CUDART[key] = lib
            except Exception:
                return False
        else:
            return False
    try:
        lib.cudaSetDevice.argtypes = [C.c_int]
        lib.cudaSetDevice.restype = C.c_int
        lib.cudaDeviceSynchronize.argtypes = []
        lib.cudaDeviceSynchronize.restype = C.c_int
        lib.cudaDeviceGetDefaultMemPool.argtypes = [C.POINTER(C.c_void_p), C.c_int]
        lib.cudaDeviceGetDefaultMemPool.restype = C.c_int
        lib.cudaMemPoolTrimTo.argtypes = [C.c_void_p, C.c_size_t]
        lib.cudaMemPoolTrimTo.restype = C.c_int
        if int(lib.cudaSetDevice(int(device_id))) != 0:
            return False
        lib.cudaDeviceSynchronize()
        pool = C.c_void_p()
        if int(lib.cudaDeviceGetDefaultMemPool(C.byref(pool), int(device_id))) != 0 or not pool.value:
            return False
        return int(lib.cudaMemPoolTrimTo(pool, C.c_size_t(0))) == 0
    except Exception:
        return False


def _probe_grad_lib_ready(cuda_dir: Path) -> tuple[bool, str | None]:
    """Check whether GPU + Driver >= 580 can actually run libsbp_af3_grad_r10.so."""
    key = str(cuda_dir)
    if key in _PROBE_ERROR_CACHE:
        err = _PROBE_ERROR_CACHE[key]
        return (err is None), err
    try:
        devs = jax.devices()
        if not devs or devs[0].platform != "gpu":
            _PROBE_ERROR_CACHE[key] = "no_gpu_device"
            return False, "no_gpu_device"
        _preload_cuda13_runtime(cuda_dir)
        grad_so = cuda_dir / "libsbp_af3_grad_r10.so"
        lib = C.CDLL(str(grad_so))
        lib.sbp_grad_abi_version.restype = C.c_uint32
        lib.sbp_grad_probe_readiness.argtypes = [C.c_void_p, C.POINTER(_CGradReadiness)]
        lib.sbp_grad_probe_readiness.restype = C.c_int32
        if int(lib.sbp_grad_abi_version()) != ABI_VERSION:
            _PROBE_ERROR_CACHE[key] = "abi_mismatch"
            return False, "abi_mismatch"
        r = _CGradReadiness(struct_size=C.sizeof(_CGradReadiness))
        rc = int(lib.sbp_grad_probe_readiness(None, C.byref(r)))
        if rc != 0 or int(r.cuda_device_count) <= 0:
            _PROBE_ERROR_CACHE[key] = f"cuda_probe_failed_rc={rc}_devs={int(r.cuda_device_count)}"
            return False, _PROBE_ERROR_CACHE[key]
        _PROBE_ERROR_CACHE[key] = None
        return True, None
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        _PROBE_ERROR_CACHE[key] = msg
        return False, msg


def resolve_af3_model_files(
    model_path: str | Path,
    *,
    model_name: str | None = None,
) -> tuple[list[Path], bool]:
    """Select AF3 model file(s) using the exact same rules for JAX and CUDA."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"AF3 weights path does not exist: {path}")
    if path.is_file():
        return [path], path.name.endswith(".zst")
    if path.is_dir():
        return af3_params.select_model_files(path, model_name=model_name)
    raise FileNotFoundError(f"AF3 weights path is neither a file nor directory: {path}")


def resolve_cuda_weights_dir(
    cuda_dir: Path,
    *,
    cuda_weights_dir: str | Path | None = None,
) -> Path:
    """Resolve CUDA FP32 weight bundle directory from explicit arg, env var, or <cuda_dir>/weights."""
    raw = str(cuda_weights_dir).strip() if cuda_weights_dir is not None else ""
    if not raw:
        raw = os.environ.get(CUDA_WEIGHTS_DIR_ENV, "").strip()
    if raw:
        return Path(raw).resolve()
    return cuda_dir / "weights"


# Re-exported from core.cuda_weights for backward-compatible imports.
from hallucination_lab.core.cuda_weights import (
    export_cuda_weight_bundle as export_cuda_weight_bundle,
    verify_cuda_weight_bundle as verify_cuda_weight_bundle,
)


def try_resolve_verified_bundle(
    model_path: str | Path | None,
    *,
    model_name: str | None = None,
    fast_cuda_dir: str | Path | None = None,
    cuda_weights_dir: str | Path | None = None,
) -> tuple[VerifiedFastCudaBundle | None, str | None]:
    """Verify CUDA 13 libraries + GPU readiness + exact AF3 weight bundle match."""
    with _BUNDLE_LOCK:
        cuda_dir = resolve_fast_cuda_dir(fast_cuda_dir)
        if cuda_dir is None:
            if (
                os.environ.get(CUDA_DISABLE_ENV, "").strip().lower() in ("1", "true", "yes")
                or os.environ.get(FAST_CUDA_DISABLE_ENV, "").strip().lower() in ("1", "true", "yes")
            ):
                return None, "fast_cuda_disabled_by_env"
            return None, "fast_cuda_dir_not_configured"
        grad_lib = cuda_dir / "libsbp_af3_grad_r10.so"
        fwd_lib = cuda_dir / "libsbp_af3_trunk_r10.so"
        wdir = resolve_cuda_weights_dir(cuda_dir, cuda_weights_dir=cuda_weights_dir)
        if not (grad_lib.is_file() and fwd_lib.is_file() and wdir.is_dir()):
            return None, "fast_cuda_artifacts_incomplete"
        ok_probe, probe_err = _probe_grad_lib_ready(cuda_dir)
        if not ok_probe:
            return None, f"cuda13_driver_or_device_unavailable:{probe_err}"
        if model_path is None:
            return None, "model_path_missing"
        mp_in = Path(model_path)
        if not mp_in.exists():
            return None, "model_path_not_file"
        try:
            model_files, is_compressed = resolve_af3_model_files(mp_in, model_name=model_name)
        except FileNotFoundError:
            return None, ("model_name_not_found" if model_name is not None else "model_path_not_file")
        except RuntimeError:
            return None, "model_selection_ambiguous"
        if is_compressed or len(model_files) != 1 or not model_files[0].is_file():
            return None, "model_path_not_single_uncompressed_file"
        mp = model_files[0]
        try:
            manifest_p = wdir / "manifest.json"
            receipt_p = wdir / "receipt.json"
            proof_p = wdir / "weight_verification.json"
            if not (manifest_p.is_file() and receipt_p.is_file() and proof_p.is_file()):
                return None, "bundle_receipt_files_missing"
            manifest_obj = json.loads(manifest_p.read_text(encoding="utf-8"))
            receipt_obj = json.loads(receipt_p.read_text(encoding="utf-8"))
            proof_obj = json.loads(proof_p.read_text(encoding="utf-8"))
            manifest_sha = _cached_sha256_file(manifest_p)
            if (
                manifest_sha != receipt_obj.get("manifest_sha256")
                or proof_obj.get("manifest_sha256") != manifest_sha
                or proof_obj.get("checkpoint_sha256") != receipt_obj.get("sha256")
            ):
                return None, "bundle_receipt_manifest_mismatch"
            shards = proof_obj.get("shards", {})
            hash_targets: list[Path] = [mp, grad_lib, fwd_lib]
            if isinstance(shards, dict):
                for sname in shards:
                    sp = wdir / str(sname)
                    if sp.is_file():
                        hash_targets.append(sp)
            shas = _cached_sha256_files_parallel(hash_targets)
            model_sha = shas[mp]
            if model_sha != proof_obj.get("checkpoint_sha256"):
                return None, "weights_sha256_mismatch_with_cuda_bundle"
            expected_shards = {f"weights-{i:03d}.bin" for i in range(1, len(shards) + 1)}
            if not expected_shards or set(shards) != expected_shards:
                return None, "bundle_shards_invalid"
            if {x["file"] for x in manifest_obj["tensors"].values()} != expected_shards:
                return None, "bundle_manifest_shards_mismatch"
            for sname, expected_hex in shards.items():
                sp = wdir / sname
                if not sp.is_file() or shas.get(sp) != expected_hex:
                    return None, f"bundle_shard_checksum_mismatch:{sname}"
            bundle = VerifiedFastCudaBundle(
                cuda_dir=cuda_dir,
                grad_lib_path=grad_lib,
                fwd_lib_path=fwd_lib,
                weight_bundle_dir=wdir,
                checkpoint_sha256=model_sha,
                manifest_sha256=manifest_sha,
                grad_lib_sha256=shas[grad_lib],
                fwd_lib_sha256=shas[fwd_lib],
            )
            return bundle, None
        except Exception as exc:
            return None, f"bundle_verify_error:{type(exc).__name__}:{exc}"


def build_fast_cuda_policy_info(
    bundle: VerifiedFastCudaBundle | None,
    *,
    fallback_reason: str | None = None,
    deterministic: bool = True,
    profile: CudaRuntimeProfile | None = None,
) -> dict[str, Any]:
    """Build pure-host canonical JSON disclosure payload for effective_kernel_policy."""
    if bundle is not None:
        out: dict[str, Any] = {
            "active": True,
            "deterministic": bool(profile.deterministic if profile is not None else deterministic),
            "manifest_sha256": bundle.manifest_sha256,
            "grad_lib_sha256": bundle.grad_lib_sha256,
            "fwd_lib_sha256": bundle.fwd_lib_sha256,
        }
        if profile is not None:
            out["fwd_precision"] = profile.fwd_precision.name
            out["grad_precision"] = profile.grad_precision.name
            out["allow_cuda_graph"] = bool(profile.allow_cuda_graph)
            out["template_gradient"] = bool(profile.template_gradient)
        return out
    return {
        "active": False,
        "fallback_reason": str(fallback_reason or "fast_cuda_unavailable"),
    }


def resolve_fast_cuda_policy_info(
    model_path: str | Path | None,
    *,
    model_name: str | None = None,
    fast_cuda_dir: str | Path | None = None,
    deterministic: bool = True,
    profile: CudaRuntimeProfile | None = None,
) -> dict[str, Any]:
    """Resolve truthful effective_kernel_policy fast_cuda_info without creating CUDA handles."""
    bundle, reason = try_resolve_verified_bundle(
        model_path, model_name=model_name, fast_cuda_dir=fast_cuda_dir
    )
    return build_fast_cuda_policy_info(
        bundle, fallback_reason=reason, deterministic=deterministic, profile=profile
    )


# Re-exported from contracts for backward-compatible imports.
from hallucination_lab.contracts import (  # noqa: E402
    find_fast_cuda_config_incompatibility as find_fast_cuda_config_incompatibility,
)


@dataclass(frozen=True)
class PackedTemplatePass:
    repeat: int
    aatype: np.ndarray
    has_geometry: bool = False
    distogram_bins: int = 0
    distogram_bin: np.ndarray | None = None
    pseudo_beta_mask_2d: np.ndarray | None = None
    unit_vector: np.ndarray | None = None
    backbone_mask_2d: np.ndarray | None = None


@dataclass(frozen=True)
class PackedCarrier:
    tokens: int
    dense: int
    subsets: int
    queries: int
    keys: int
    msa_rows: int
    template_total_slots: int
    aatype: np.ndarray
    profile: np.ndarray
    deletion_mean: np.ndarray
    msa_rows_data: np.ndarray
    deletion_matrix: np.ndarray
    msa_mask: np.ndarray
    residue_index: np.ndarray
    token_index: np.ndarray
    asym_id: np.ndarray
    entity_id: np.ndarray
    sym_id: np.ndarray
    seq_mask: np.ndarray
    bond_matrix: np.ndarray
    ref_pos: np.ndarray
    ref_mask: np.ndarray
    ref_element: np.ndarray
    ref_charge: np.ndarray
    ref_atom_name_chars: np.ndarray
    ref_space_uid: np.ndarray
    token_atoms_to_queries: tuple[np.ndarray, np.ndarray]
    queries_to_keys: tuple[np.ndarray, np.ndarray]
    queries_to_token_atoms: tuple[np.ndarray, np.ndarray]
    tokens_to_queries: tuple[np.ndarray, np.ndarray]
    tokens_to_keys: tuple[np.ndarray, np.ndarray]
    template_passes: tuple[PackedTemplatePass, ...]
    atom_key_bytes: bytes

    def to_c_carrier(self, *, validate_gather_bounds: bool = True) -> tuple[_CCarrier, list[Any]]:
        keep: list[Any] = []
        tpasses = (_CTemplatePass * len(self.template_passes))()
        for k, tp in enumerate(self.template_passes):
            has_g = 1 if tp.has_geometry else 0
            tpasses[k] = _CTemplatePass(
                repeat=int(tp.repeat),
                distogram_bins=int(tp.distogram_bins) if has_g else 0,
                has_geometry=has_g,
                aatype=_i32_p(tp.aatype),
                distogram_bin=_i32_p(tp.distogram_bin) if has_g else None,
                pseudo_beta_mask_2d=_f32_p(tp.pseudo_beta_mask_2d) if has_g else None,
                unit_vector=_f32_p(tp.unit_vector) if has_g else None,
                backbone_mask_2d=_f32_p(tp.backbone_mask_2d) if has_g else None,
            )
        keep.append(tpasses)
        key_arr = (C.c_uint8 * 32)()
        for i, b in enumerate(self.atom_key_bytes):
            key_arr[i] = b

        def gath(pair: tuple[np.ndarray, np.ndarray]) -> _CGather:
            return _CGather(indices=_i32_p(pair[0]), mask=_f32_p(pair[1]))

        c_obj = _CCarrier(
            struct_size=C.sizeof(_CCarrier),
            memory_space=int(MemorySpace.HOST),
            tokens=int(self.tokens),
            dense=int(self.dense),
            subsets=int(self.subsets),
            queries=int(self.queries),
            keys=int(self.keys),
            msa_rows=int(self.msa_rows),
            template_total_slots=int(self.template_total_slots),
            template_pass_count=len(self.template_passes),
            aatype=_i32_p(self.aatype),
            profile=_f32_p(self.profile),
            deletion_mean=_f32_p(self.deletion_mean),
            msa_rows_data=_i32_p(self.msa_rows_data),
            deletion_matrix=_f32_p(self.deletion_matrix),
            msa_mask=_f32_p(self.msa_mask),
            residue_index=_i32_p(self.residue_index),
            token_index=_i32_p(self.token_index),
            asym_id=_i32_p(self.asym_id),
            entity_id=_i32_p(self.entity_id),
            sym_id=_i32_p(self.sym_id),
            seq_mask=_f32_p(self.seq_mask),
            bond_matrix=_f32_p(self.bond_matrix),
            ref_pos=_f32_p(self.ref_pos),
            ref_mask=_f32_p(self.ref_mask),
            ref_element=_i32_p(self.ref_element),
            ref_charge=_f32_p(self.ref_charge),
            ref_atom_name_chars=_i32_p(self.ref_atom_name_chars),
            ref_space_uid=_i32_p(self.ref_space_uid),
            token_atoms_to_queries=gath(self.token_atoms_to_queries),
            queries_to_keys=gath(self.queries_to_keys),
            queries_to_token_atoms=gath(self.queries_to_token_atoms),
            tokens_to_queries=gath(self.tokens_to_queries),
            tokens_to_keys=gath(self.tokens_to_keys),
            template_passes=tpasses,
            has_atom_content_key=1,
            validate_gather_bounds=1 if validate_gather_bounds else 0,
            atom_content_key=key_arr,
        )
        return c_obj, keep


def pack_template_passes_from_aux(
    template_aatype: np.ndarray,
    template_atom_positions: np.ndarray,
    template_atom_mask: np.ndarray,
    asym_id: np.ndarray,
    token_mask: np.ndarray,
) -> tuple[PackedTemplatePass, ...]:
    """Pack AF3 template geometry matching official SingleTemplateEmbedding + CUDA ABI."""
    aa = _as_i32(template_aatype)
    pos = _as_f32(template_atom_positions)
    msk = _as_f32(template_atom_mask)
    asym = _as_i32(asym_id)
    seq_mask = _as_f32(token_mask)
    multichain_2d = (
        (asym[:, None] == asym[None, :]) & (seq_mask[:, None] > 0.0) & (seq_mask[None, :] > 0.0)
    ).astype(np.float32)
    T = int(aa.shape[0])
    if T == 0:
        # Zero-contribution ABI adaptation for true max_templates == 0:
        # Native CUDA runtime libraries enforce template_total_slots >= 1 and
        # template_pass_count >= 1 with a valid non-null aatype pointer, while
        # accumulating each pass `repeat` times scaled by `1 / template_total_slots`.
        # Returning one valid repeat=0 pass (AF3 gap token 21, has_geometry=False)
        # preserves exact zero template contribution in forward and backward without
        # mutating external T=0 inputs or metadata.
        return (
            PackedTemplatePass(
                repeat=0,
                aatype=_as_i32(np.full((int(seq_mask.shape[0]),), 21, dtype=np.int32)),
                has_geometry=False,
            ),
        )
    dgram_cfg = af3_template_modules.TemplateEmbedding.Config().dgram_features
    passes: list[PackedTemplatePass] = []
    for t in range(T):
        if not np.any(msk[t] > 0.0):
            passes.append(PackedTemplatePass(repeat=1, aatype=_as_i32(aa[t]), has_geometry=False))
        else:
            p_t = pos[t] * msk[t][..., None]
            # Exact pure-NumPy AF3 template geometry (avoids ~4.4s CPU XLA compile on startup)
            pb_pos_np, pb_msk_np = af3_scoring.pseudo_beta_fn(
                aa[t], p_t, msk[t], use_jax=False
            )
            pb_pos_np = np.asarray(pb_pos_np, dtype=np.float32)
            pb_msk_np = np.asarray(pb_msk_np, dtype=np.float32)
            pb_msk_2d = (pb_msk_np[:, None] * pb_msk_np[None, :]) * multichain_2d

            lower_breaks = np.square(
                np.linspace(dgram_cfg.min_bin, dgram_cfg.max_bin, dgram_cfg.num_bins, dtype=np.float32)
            )
            upper_breaks = np.concatenate([lower_breaks[1:], np.array([1e8], dtype=np.float32)], axis=-1)
            diff_pb = pb_pos_np[:, None, :] - pb_pos_np[None, :, :]
            dist2 = np.sum(np.square(diff_pb), axis=-1, keepdims=True)
            dgram = ((dist2 > lower_breaks) & (dist2 < upper_breaks)).astype(np.float32)
            dgram_masked = dgram * pb_msk_2d[..., None]
            dgram_present = np.any(dgram_masked > 0.5, axis=-1)
            dbin = np.where(dgram_present, np.argmax(dgram_masked, axis=-1), -1).astype(np.int32)

            # Backbone rigid matching af3_template_modules.make_backbone_rigid & Rot3Array.from_two_vectors
            tgi = np.take(af3_pdp.RESTYPE_RIGIDGROUP_DENSE_ATOM_IDX, aa[t], axis=0)
            bb_idx = tgi[:, 0]  # (N, 3): (c, b, a) = (C, CA, N)
            c_idx, b_idx, a_idx = bb_idx[:, 0], bb_idx[:, 1], bb_idx[:, 2]
            row_ar = np.arange(aa[t].shape[0])
            bb_msk_np = (msk[t][row_ar, a_idx] * msk[t][row_ar, b_idx] * msk[t][row_ar, c_idx]).astype(np.float32)
            pos_a = p_t[row_ar, a_idx]
            pos_b = p_t[row_ar, b_idx]
            pos_c = p_t[row_ar, c_idx]
            v0 = pos_c - pos_b
            v1 = pos_a - pos_b
            eps_n = np.float32(1e-6)
            n0 = np.maximum(np.linalg.norm(v0, axis=-1, keepdims=True), eps_n)
            e0 = v0 / n0
            c_proj = np.sum(v1 * e0, axis=-1, keepdims=True)
            u1 = v1 - c_proj * e0
            n1 = np.maximum(np.linalg.norm(u1, axis=-1, keepdims=True), eps_n)
            e1 = u1 / n1
            e2 = np.cross(e0, e1)
            rel = pos_b[None, :, :] - pos_b[:, None, :]
            rx = np.sum(rel * e0[:, None, :], axis=-1)
            ry = np.sum(rel * e1[:, None, :], axis=-1)
            rz = np.sum(rel * e2[:, None, :], axis=-1)
            rvec = np.stack([rx, ry, rz], axis=-1).astype(np.float32)
            rnorm = np.maximum(np.linalg.norm(rvec, axis=-1, keepdims=True), eps_n)
            bb_msk_2d = (bb_msk_np[:, None] * bb_msk_np[None, :]) * multichain_2d
            uv_arr = np.nan_to_num(rvec / rnorm, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32) * bb_msk_2d[..., None]
            passes.append(
                PackedTemplatePass(
                    repeat=1,
                    aatype=_as_i32(aa[t]),
                    has_geometry=True,
                    distogram_bins=int(dgram.shape[-1]),
                    distogram_bin=_as_i32(dbin),
                    pseudo_beta_mask_2d=_as_f32(pb_msk_2d),
                    unit_vector=_as_f32(uv_arr),
                    backbone_mask_2d=_as_f32(bb_msk_2d),
                )
            )
    collapsed: list[PackedTemplatePass] = []
    for p in passes:
        if (
            collapsed
            and (not p.has_geometry)
            and (not collapsed[-1].has_geometry)
            and np.array_equal(p.aatype, collapsed[-1].aatype)
        ):
            prev = collapsed[-1]
            collapsed[-1] = PackedTemplatePass(
                repeat=prev.repeat + p.repeat, aatype=prev.aatype, has_geometry=False
            )
        else:
            collapsed.append(p)
    return tuple(collapsed)


def _compute_atom_content_key(
    tokens: int,
    dense: int,
    subsets: int,
    queries: int,
    keys: int,
    arrays: tuple[np.ndarray, ...],
) -> bytes:
    h = hashlib.sha256()
    h.update(struct.pack("<5i", tokens, dense, subsets, queries, keys))
    for a in arrays:
        h.update(memoryview(np.ascontiguousarray(a)).cast("B"))
    return h.digest()


def select_msa_indices_exact(
    msa_mask: np.ndarray,
    *,
    num_msa: int,
    msa_sampling: str,
    rng_key: Any,
    recycle_index: int = 0,
) -> np.ndarray:
    """Select active MSA row indices with exact AF3Adapter RNG chain & full-bucket Gumbel logits.

    Matches ``af3_adapter.py`` lines 1031-1054, 1257, 1316, and 991 verbatim:
    - ``fixed``: takes prefix ``[:num_msa]`` with zero-row compaction.
    - ``af3``: advances ``hk.PRNGSequence(rng_key)`` -> ``recycle_index`` recycle splits
      -> template split -> MSA ``sample_key`` split, computes full-bucket mask logits
      ``(clip(sum(msa_mask, -1), 0, 1) - 1) * 1e6``, runs official
      ``af3_featurization.gumbel_argsort_sample_idx(sample_key, logits)[:num_msa]``
      (without pinning query row 0), then drops all-zero padded rows (mathematically
      invariant under AF3 MSA stack masking).
    """
    msa_bucket = int(msa_mask.shape[0])
    if msa_bucket < int(num_msa):
        raise ValueError(f"msa_bucket={msa_bucket} < num_msa={num_msa}")
    if msa_sampling == "fixed":
        trunc_idx = np.arange(int(num_msa), dtype=np.int32)
    elif msa_sampling == "af3":
        active_all = np.flatnonzero(np.any(msa_mask > 0.0, axis=1)).astype(np.int32)
        if active_all.size == 1 and int(num_msa) >= 1:
            return active_all
        if active_all.size == 0:
            return np.array([0], dtype=np.int32)
        # Exact AF3Adapter RNG chain: hk.next_rng_key() -> per-recycle split -> template split -> MSA split
        with jax.default_device(jax.devices("cpu")[0]):
            key = next(hk.PRNGSequence(rng_key))
            subkey = key
            for _ in range(int(recycle_index) + 1):
                key, subkey = jax.random.split(key)
            # _embed_template_pair consumes one split before _embed_process_msa
            subkey, _tpl_key = jax.random.split(subkey)
            _subkey2, sample_key = jax.random.split(subkey)
            mask_j = jnp.asarray(msa_mask, dtype=jnp.float32)
            logits = (jnp.clip(jnp.sum(mask_j, axis=-1), 0.0, 1.0) - 1.0) * 1e6
            order = af3_featurization.gumbel_argsort_sample_idx(sample_key, logits)
            trunc_idx = np.asarray(order[: int(num_msa)], dtype=np.int32)
    else:
        raise ValueError(f"Unsupported msa_sampling: {msa_sampling!r}.")

    row_active = np.any(msa_mask[trunc_idx] > 0.0, axis=1)
    active = trunc_idx[row_active].astype(np.int32)
    if active.size == 0:
        return np.array([int(trunc_idx[0])], dtype=np.int32)
    return active


def check_fast_cuda_recycle_msa_compatibility(
    *,
    msa_mask: np.ndarray,
    is_query_cell: np.ndarray,
    editable_token_mask: np.ndarray,
    aatype_f32: np.ndarray,
    msa_query_f32: np.ndarray,
    num_msa: int,
    msa_sampling: str,
    recycles: int,
    profile_f32: np.ndarray | None = None,
) -> tuple[bool, str | None]:
    """Check whether CUDA recycle prefix matches AF3Adapter MSA/query semantics.

    For ``recycles == 0``, ``libsbp_af3_grad_r10.so`` accepts explicit ``msa_feat`` and
    ``msa_soft_mask`` built directly from ``select_msa_indices_exact``, so all valid
    ``msa_sampling`` and ``is_query_cell`` configurations are supported.

    For ``recycles > 0``, ``libsbp_af3_trunk_r10.so`` runs ``MsaDrawMode.PREFIX`` using
    ``pseudo_seq`` on active query rows (either all active rows or row 0). Refuse to
    silently alter multi-recycle random MSA resampling or non-matching query tensors.
    """
    if int(recycles) <= 0:
        return True, None
    active_rows = np.flatnonzero(np.any(msa_mask > 0.0, axis=1))
    if msa_sampling == "af3" and active_rows.size > 1:
        return False, "fast_cuda_recycles_gt0_af3_multi_row_msa_sampling_requires_jax_fallback"
    sub_mask = msa_mask[: int(num_msa)] if msa_sampling == "fixed" else msa_mask[active_rows]
    sub_iq = is_query_cell[: int(num_msa)] if msa_sampling == "fixed" else is_query_cell[active_rows]
    act = np.flatnonzero(np.any(sub_mask > 0.0, axis=1))
    edit_bool = np.asarray(editable_token_mask) != 0
    all_active_q = False
    row0_only_q = False
    if act.size > 0 and np.any(edit_bool):
        iq_act = np.asarray(sub_iq[act], dtype=bool)
        mask_act = (np.asarray(sub_mask[act] > 0.5, dtype=bool)) & edit_bool[None, :]
        all_active_q = bool(np.all(iq_act | (~mask_act)))
        row0_only_q = bool(
            np.all(iq_act[0] | (~mask_act[0]))
            and (act.size == 1 or not np.any(iq_act[1:] & mask_act[1:]))
        )
        if not (all_active_q or row0_only_q):
            return False, "fast_cuda_recycles_gt0_custom_is_query_cell_requires_jax_fallback"
    dtoks = np.flatnonzero(np.asarray(editable_token_mask) != 0)
    if dtoks.size > 0:
        if not np.allclose(msa_query_f32[dtoks, :RESTYPE_WIDTH], aatype_f32[dtoks, :RESTYPE_WIDTH], atol=0.0, rtol=0.0):
            return False, "fast_cuda_recycles_gt0_distinct_msa_query_requires_jax_fallback"
        if (
            profile_f32 is not None
            and act.size > 1
            and all_active_q
            and (not row0_only_q)
            and not np.allclose(profile_f32[dtoks, :RESTYPE_WIDTH], aatype_f32[dtoks, :RESTYPE_WIDTH], atol=0.0, rtol=0.0)
        ):
            return False, "fast_cuda_recycles_gt0_query_only_distinct_profile_requires_jax_fallback"
    return True, None


def build_packed_carrier(
    *,
    aux_np: Mapping[str, np.ndarray],
    atoms_np: Mapping[str, np.ndarray],
    identity_np: Mapping[str, np.ndarray],
    aatype_int: np.ndarray,
    profile_f32: np.ndarray,
    msa_indices: np.ndarray,
    template_passes: tuple[PackedTemplatePass, ...],
) -> PackedCarrier:
    N = int(aux_np["token_mask"].shape[0])
    ref_mask = _as_f32(atoms_np["ref_mask"]).reshape(N, -1)
    dense = int(ref_mask.shape[1])
    t2q = (_as_i32(atoms_np["t2q_i"]).reshape(-1), _as_f32(atoms_np["t2q_m"]).reshape(-1))
    q2k = (_as_i32(atoms_np["q2k_i"]).reshape(-1), _as_f32(atoms_np["q2k_m"]).reshape(-1))
    q2t = (_as_i32(atoms_np["q2t_i"]).reshape(-1), _as_f32(atoms_np["q2t_m"]).reshape(-1))
    tok2q = (_as_i32(atoms_np["tok2q_i"]).reshape(-1), _as_f32(atoms_np["tok2q_m"]).reshape(-1))
    tok2k = (_as_i32(atoms_np["tok2k_i"]).reshape(-1), _as_f32(atoms_np["tok2k_m"]).reshape(-1))
    queries = 32
    subsets = int(t2q[0].size) // queries
    keys = int(q2k[0].size) // subsets

    ref_pos = _as_f32(atoms_np["ref_pos"]).reshape(N, dense, 3)
    ref_element = _as_i32(atoms_np["ref_element"]).reshape(N, dense)
    ref_charge = _as_f32(atoms_np["ref_charge"]).reshape(N, dense)
    ref_atom_name_chars = _as_i32(atoms_np["ref_atom_name_chars"]).reshape(N, dense, 4)
    ref_space_uid = _as_i32(atoms_np["ref_space_uid"]).reshape(N, dense)

    atom_key = _compute_atom_content_key(
        N, dense, subsets, queries, keys,
        (
            ref_pos, ref_mask, ref_element, ref_charge, ref_atom_name_chars, ref_space_uid,
            t2q[0], t2q[1], q2k[0], q2k[1], q2t[0], q2t[1], tok2q[0], tok2q[1], tok2k[0], tok2k[1],
        ),
    )

    msa_rows_data = _as_i32(aux_np["msa_static_rows"][msa_indices]).reshape(-1, N)
    msa_mask = _as_f32(aux_np["msa_mask"][msa_indices]).reshape(-1, N)
    deletion_matrix = _as_f32(aux_np["deletion_matrix"][msa_indices]).reshape(-1, N)

    raw_tpl_slots = int(aux_np["template_aatype"].shape[0])
    if raw_tpl_slots == 0:
        if not (
            len(template_passes) == 1
            and int(template_passes[0].repeat) == 0
            and not template_passes[0].has_geometry
        ):
            raise ValueError(
                "Zero-template Fast CUDA ABI adaptation requires exactly one "
                "zero-contribution PackedTemplatePass(repeat=0, has_geometry=False)."
            )
        # ABI adaptation: carrier slot count >= 1 paired with repeat=0 maintains 0/1 template weight.
        tpl_total_slots = 1
    else:
        tpl_total_slots = raw_tpl_slots

    return PackedCarrier(
        tokens=N,
        dense=dense,
        subsets=subsets,
        queries=queries,
        keys=keys,
        msa_rows=int(msa_rows_data.shape[0]),
        template_total_slots=tpl_total_slots,
        aatype=_as_i32(aatype_int).reshape(N),
        profile=_as_f32(profile_f32).reshape(N, RESTYPE_WIDTH),
        deletion_mean=_as_f32(aux_np["deletion_mean"]).reshape(N),
        msa_rows_data=msa_rows_data,
        deletion_matrix=deletion_matrix,
        msa_mask=msa_mask,
        residue_index=_as_i32(aux_np["residue_index"]).reshape(N),
        token_index=_as_i32(aux_np["token_index"]).reshape(N),
        asym_id=_as_i32(identity_np["asym_id"]).reshape(N),
        entity_id=_as_i32(identity_np["entity_id"]).reshape(N),
        sym_id=_as_i32(identity_np["sym_id"]).reshape(N),
        seq_mask=_as_f32(aux_np["token_mask"]).reshape(N),
        bond_matrix=_as_f32(aux_np["bond_contact_matrix"]).reshape(N, N),
        ref_pos=ref_pos,
        ref_mask=ref_mask,
        ref_element=ref_element,
        ref_charge=ref_charge,
        ref_atom_name_chars=ref_atom_name_chars,
        ref_space_uid=ref_space_uid,
        token_atoms_to_queries=t2q,
        queries_to_keys=q2k,
        queries_to_token_atoms=q2t,
        tokens_to_queries=tok2q,
        tokens_to_keys=tok2k,
        template_passes=template_passes,
        atom_key_bytes=atom_key,
    )


def _bind_grad_lib(path: Path) -> C.CDLL:
    lib = C.CDLL(str(path))
    lib.sbp_grad_abi_version.restype = C.c_uint32
    lib.sbp_grad_last_error.restype = C.c_char_p
    lib.sbp_grad_probe_readiness.argtypes = [C.c_void_p, C.POINTER(_CGradReadiness)]
    lib.sbp_grad_probe_readiness.restype = C.c_int32
    lib.sbp_grad_create.argtypes = [C.POINTER(_CGradConfig), C.POINTER(C.c_void_p)]
    lib.sbp_grad_create.restype = C.c_int32
    lib.sbp_grad_destroy.argtypes = [C.c_void_p]
    lib.sbp_grad_set_carrier.argtypes = [C.c_void_p, C.POINTER(_CCarrier), C.POINTER(_CGradCarrierAux)]
    lib.sbp_grad_set_carrier.restype = C.c_int32
    lib.sbp_grad_forward_save.argtypes = [
        C.c_void_p, C.POINTER(_CGradPrevState), C.POINTER(_CGradSoftInput),
        C.POINTER(_CGradRunOptions), _c_f32_p, C.c_int32, C.POINTER(_CGradStats),
    ]
    lib.sbp_grad_forward_save.restype = C.c_int32
    lib.sbp_grad_backward.argtypes = [
        C.c_void_p, _c_f32_p, C.c_int32, C.POINTER(_CGradRunOptions),
        C.POINTER(_CGradOutputs), C.POINTER(_CGradStats),
    ]
    lib.sbp_grad_backward.restype = C.c_int32
    lib.sbp_grad_vjp.argtypes = [
        C.c_void_p, C.POINTER(_CGradPrevState), C.POINTER(_CGradSoftInput),
        _c_f32_p, C.c_int32, C.POINTER(_CGradRunOptions),
        C.POINTER(_CGradOutputs), C.POINTER(_CGradStats),
    ]
    lib.sbp_grad_vjp.restype = C.c_int32
    lib.sbp_grad_invalidate_atom_cache.argtypes = [C.c_void_p]
    lib.sbp_grad_invalidate_atom_cache.restype = C.c_int32
    lib.sbp_grad_release_saved.argtypes = [C.c_void_p]
    lib.sbp_grad_release_saved.restype = C.c_int32
    lib.sbp_grad_release_scratch.argtypes = [C.c_void_p]
    lib.sbp_grad_release_scratch.restype = C.c_int32
    return lib


def _bind_fwd_lib(path: Path) -> C.CDLL:
    lib = C.CDLL(str(path))
    lib.sbp_trunk_abi_version.restype = C.c_uint32
    lib.sbp_trunk_last_error.restype = C.c_char_p
    lib.sbp_trunk_create.argtypes = [C.POINTER(_CFwdConfig), C.POINTER(C.c_void_p)]
    lib.sbp_trunk_create.restype = C.c_int32
    lib.sbp_trunk_destroy.argtypes = [C.c_void_p]
    lib.sbp_trunk_model_info.argtypes = [C.c_void_p, C.POINTER(_CFwdModelInfo)]
    lib.sbp_trunk_model_info.restype = C.c_int32
    lib.sbp_trunk_set_carrier.argtypes = [C.c_void_p, C.POINTER(_CCarrier)]
    lib.sbp_trunk_set_carrier.restype = C.c_int32
    lib.sbp_trunk_run.argtypes = [
        C.c_void_p, C.POINTER(_CFwdSoftSeq), C.POINTER(_CFwdRunOptions),
        C.POINTER(_CFwdOutputs), C.POINTER(_CFwdStats),
    ]
    lib.sbp_trunk_run.restype = C.c_int32
    lib.sbp_trunk_last_device_view.argtypes = [C.c_void_p, C.POINTER(_CFwdDeviceView)]
    lib.sbp_trunk_last_device_view.restype = C.c_int32
    lib.sbp_trunk_invalidate_atom_cache.argtypes = [C.c_void_p]
    lib.sbp_trunk_invalidate_atom_cache.restype = C.c_int32
    lib.sbp_trunk_invalidate_graph.argtypes = [C.c_void_p]
    lib.sbp_trunk_invalidate_graph.restype = C.c_int32
    lib.sbp_trunk_release_scratch.argtypes = [C.c_void_p]
    lib.sbp_trunk_release_scratch.restype = C.c_int32
    return lib


@dataclass(frozen=True)
class _SoftHybridSpec:
    tokens: int
    msa_rows: int
    design_mask: np.ndarray      # [N] int32
    design_tokens: np.ndarray    # [K] int32
    tf63: np.ndarray             # [N, 63] float32
    msa_feat: np.ndarray         # [M, N, 34] float32
    msa_mask: np.ndarray         # [M, N] float32
    msa_soft_mask: np.ndarray    # [M, N] float32
    msa_query_grad: bool
    all_active_query: bool
    row0_only_query: bool
    aatype_f32: np.ndarray       # [N, 31] float32
    profile_f32: np.ndarray      # [N, 31] float32


@dataclass(frozen=True)
class _PrefixBoundaryCacheEntry:
    config_key: tuple[Any, ...]
    diff_bytes: tuple[bytes, bytes, bytes]
    rng_bytes: bytes
    prev_pair: np.ndarray        # [N, N, 128] float32
    prev_single: np.ndarray      # [N, 384] float32


class CudaRuntime:
    """Run either CUDA profile and load the prefix engine on demand."""

    def __init__(
        self,
        bundle: VerifiedFastCudaBundle,
        *,
        device_id: int = 0,
        msa_cap: int = 1024,
        deterministic: bool = True,
        fwd_precision: FwdPrecision | str = FwdPrecision.FAST_FP8,
        grad_precision: GradPrecision | str = GradPrecision.BF16,
        allow_cuda_graph: bool = True,
        template_gradient: bool = True,
    ) -> None:
        self.bundle = bundle
        self.device_id = int(device_id)
        self.msa_cap = int(msa_cap)
        self.deterministic = bool(deterministic)
        self.fwd_precision: FwdPrecision = _parse_fwd_precision(fwd_precision)
        self.grad_precision: GradPrecision = _parse_grad_precision(grad_precision)
        self.allow_cuda_graph: bool = bool(allow_cuda_graph)
        self.template_gradient: bool = bool(template_gradient)
        self._backward_calls: int = 0
        self._template_backward_ran_calls: int = 0
        self._lock = threading.RLock()
        self._closed = False
        _preload_cuda13_runtime(bundle.cuda_dir)
        self._grad_lib = _bind_grad_lib(bundle.grad_lib_path)
        self._grad_handle = C.c_void_p()
        gcfg = _CGradConfig(
            struct_size=C.sizeof(_CGradConfig),
            bundle_dir=str(bundle.weight_bundle_dir).encode("utf-8"),
            device_id=self.device_id,
            precision=int(self.grad_precision),
            msa_cap=self.msa_cap,
            atom_cache_capacity=8,
            keep_pf_saves=0,
            transition_chunk_elems=0,
            enable_flash=1,
            deterministic=1 if self.deterministic else 0,
            use_growable_arena=1,
            allow_non_af3_family=0,
        )
        self._check_grad(self._grad_lib.sbp_grad_create(C.byref(gcfg), C.byref(self._grad_handle)), "sbp_grad_create")
        r = self._grad_readiness()
        if not r.weights_frozen or r.nonzero_weight_grad_ptrs != 0:
            self.close()
            raise RuntimeError("Fast CUDA grad engine must keep AF3 weights frozen.")
        self._fwd_lib: C.CDLL | None = None
        self._fwd_handle = C.c_void_p()
        self._bound_grad_carrier: PackedCarrier | None = None
        self._bound_fwd_carrier: PackedCarrier | None = None

        self._tpl_cache: OrderedDict[Any, tuple[PackedTemplatePass, ...]] = OrderedDict()
        self._carrier_cache: OrderedDict[Any, PackedCarrier] = OrderedDict()
        self._prefix_cache: dict[str, _PrefixBoundaryCacheEntry] = {}
        self._traced_ctx: dict[int, Any] = {}
        self._next_traced_call_id: int = 1
        self._traced_ctx_scopes: list[set[int]] = []

    def _check_grad(self, rc: int, name: str) -> None:
        if rc != 0:
            msg = self._grad_lib.sbp_grad_last_error()
            raise RuntimeError(f"{name} failed ({rc}): {msg.decode() if msg else 'unknown'}")

    def _check_fwd(self, rc: int, name: str) -> None:
        if rc != 0:
            msg = self._fwd_lib.sbp_trunk_last_error() if self._fwd_lib is not None else None
            raise RuntimeError(f"{name} failed ({rc}): {msg.decode() if msg else 'unknown'}")

    def _grad_readiness(self) -> _CGradReadiness:
        r = _CGradReadiness(struct_size=C.sizeof(_CGradReadiness))
        self._check_grad(
            self._grad_lib.sbp_grad_probe_readiness(self._grad_handle, C.byref(r)),
            "sbp_grad_probe_readiness",
        )
        return r

    def _ensure_fwd_engine(self) -> None:
        """Lazily create TrunkForwardEngine with configured prefix precision ONLY when recycles > 0."""
        if self._fwd_handle.value:
            return
        self._fwd_lib = _bind_fwd_lib(self.bundle.fwd_lib_path)
        fcfg = _CFwdConfig(
            struct_size=C.sizeof(_CFwdConfig),
            bundle_dir=str(self.bundle.weight_bundle_dir).encode("utf-8"),
            device_id=self.device_id,
            precision=int(self.fwd_precision),
            msa_cap=self.msa_cap,
            atom_cache_capacity=8,
            warm_half_weights=1,
            warm_cublas=1,
            allow_non_af3_family=0,
            memory_budget_gb=0.0,
        )
        self._check_fwd(
            self._fwd_lib.sbp_trunk_create(C.byref(fcfg), C.byref(self._fwd_handle)),
            "sbp_trunk_create",
        )

    def _bind_grad_carrier(self, carrier: PackedCarrier) -> None:
        if self._bound_grad_carrier is carrier:
            return
        c_obj, keep = carrier.to_c_carrier(validate_gather_bounds=True)
        aux = _CGradCarrierAux(struct_size=C.sizeof(_CGradCarrierAux), memory_space=int(MemorySpace.HOST))
        self._check_grad(
            self._grad_lib.sbp_grad_set_carrier(self._grad_handle, C.byref(c_obj), C.byref(aux)),
            "sbp_grad_set_carrier",
        )
        _ = keep
        self._bound_grad_carrier = carrier

    def _bind_fwd_carrier(self, carrier: PackedCarrier) -> None:
        self._ensure_fwd_engine()
        if self._bound_fwd_carrier is carrier:
            return
        c_obj, keep = carrier.to_c_carrier(validate_gather_bounds=True)
        assert self._fwd_lib is not None
        self._check_fwd(
            self._fwd_lib.sbp_trunk_set_carrier(self._fwd_handle, C.byref(c_obj)),
            "sbp_trunk_set_carrier",
        )
        _ = keep
        self._bound_fwd_carrier = carrier

    def _build_soft_struct(self, hyb: _SoftHybridSpec) -> _CGradSoftInput:
        return _CGradSoftInput(
            struct_size=C.sizeof(_CGradSoftInput),
            memory_space=int(MemorySpace.HOST),
            kind=int(GradSoftKind.DENSE_HYBRID),
            tokens=hyb.tokens,
            msa_rows=hyb.msa_rows,
            profile_mode=int(ProfileMode.REPLACE),
            query_only_msa=1 if hyb.all_active_query else 0,
            template_gradient=1 if self.template_gradient else 0,
            tie_profile_to_pseudo=0,
            design_count=int(hyb.design_tokens.size),
            design_mask_i32=_i32_p(hyb.design_mask),
            design_tokens=_i32_p(hyb.design_tokens),
            target_token_feat=_f32_p(hyb.tf63),
            msa_feat=_f32_p(hyb.msa_feat),
            msa_mask=_f32_p(hyb.msa_mask),
            msa_soft_mask=_f32_p(hyb.msa_soft_mask),
        )

    def _run_prefix_recycles(
        self,
        carrier: PackedCarrier,
        hyb: _SoftHybridSpec,
        *,
        recycles: int,
        rng_seed_u64: int,
        want_host_copy: bool,
    ) -> tuple[_CFwdDeviceView, np.ndarray | None, np.ndarray | None]:
        """Run R detached prefix passes at the selected prefix precision."""
        self._bind_fwd_carrier(carrier)
        assert self._fwd_lib is not None
        N = carrier.tokens
        dmask_u8 = np.ascontiguousarray(hyb.design_mask != 0, dtype=np.uint8)
        # sbp_trunk_run forbids non-NULL profile_seq under QUERY_ONLY (which forces
        # target_feat.profile[designed] = pseudo_seq), while REPLACE injects pseudo_seq
        # into MSA row 0 only. Never silently drop a distinct design profile under QUERY_ONLY.
        profile_matches_aatype = (hyb.design_tokens.size == 0) or bool(
            np.allclose(
                hyb.profile_f32[hyb.design_tokens, :RESTYPE_WIDTH],
                hyb.aatype_f32[hyb.design_tokens, :RESTYPE_WIDTH],
                atol=0.0,
                rtol=0.0,
            )
        )
        if hyb.all_active_query and carrier.msa_rows > 1 and (not hyb.row0_only_query) and (not profile_matches_aatype):
            raise ValueError(
                "Fast CUDA prefix QUERY_ONLY cannot preserve design profile != aatype across multiple active "
                "query MSA rows; route through JAX fallback."
            )
        use_query_only = bool(hyb.all_active_query and carrier.msa_rows > 1 and profile_matches_aatype)
        soft_seq = _CFwdSoftSeq(
            struct_size=C.sizeof(_CFwdSoftSeq),
            memory_space=int(MemorySpace.HOST),
            tokens=N,
            profile_mode=int(ProfileMode.QUERY_ONLY if use_query_only else ProfileMode.REPLACE),
            pseudo_seq=_f32_p(hyb.aatype_f32),
            profile_seq=None if use_query_only else _f32_p(hyb.profile_f32),
            design_mask=_u8_p(dmask_u8),
        )
        opts = _CFwdRunOptions(
            struct_size=C.sizeof(_CFwdRunOptions),
            recycles=int(recycles - 1),
            msa_draw_mode=int(MsaDrawMode.PREFIX),
            init_memory_space=int(MemorySpace.HOST),
            msa_seed=int(rng_seed_u64) & 0xFFFFFFFFFFFFFFFF,
            allow_cuda_graph=1 if self.allow_cuda_graph else 0,
            check_finite=1,
            compute_distogram_even_if_null=0,
            preserve_prev_in_device_view=0,
            sync_device_outputs=1 if want_host_copy else 0,
            strict_distogram_f32=1,
        )
        host_pair = np.empty((N, N, 128), dtype=np.float32) if want_host_copy else None
        host_single = np.empty((N, 384), dtype=np.float32) if want_host_copy else None
        outs = _CFwdOutputs(
            struct_size=C.sizeof(_CFwdOutputs),
            memory_space=int(MemorySpace.HOST),
            pair=_f32_p(host_pair),
            single=_f32_p(host_single),
        )
        st = _CFwdStats()
        self._check_fwd(
            self._fwd_lib.sbp_trunk_run(
                self._fwd_handle, C.byref(soft_seq), C.byref(opts), C.byref(outs), C.byref(st)
            ),
            "sbp_trunk_run",
        )
        if int(st.passes_run) != int(recycles):
            raise RuntimeError(f"Expected {recycles} CUDA prefix passes, got {st.passes_run}")
        dv = _CFwdDeviceView()
        self._check_fwd(
            self._fwd_lib.sbp_trunk_last_device_view(self._fwd_handle, C.byref(dv)),
            "sbp_trunk_last_device_view",
        )
        return dv, host_pair, host_single

    def get_or_build_carrier_and_hybrid(
        self,
        *,
        aux_key: Any,
        atom_map_digest: str,
        identity_digest: str,
        aux_np: Mapping[str, np.ndarray],
        atoms_np: Mapping[str, np.ndarray],
        identity_np: Mapping[str, np.ndarray],
        aatype_f32: np.ndarray,
        msa_query_f32: np.ndarray,
        profile_f32: np.ndarray,
        num_msa: int,
        msa_sampling: str,
        msa_query_grad: bool,
        rng_key: Any,
        recycles: int = 0,
    ) -> tuple[PackedCarrier, _SoftHybridSpec]:
        with self._lock:
            tpl_cache_key = (aux_key, identity_digest)
            tpasses = self._tpl_cache.get(tpl_cache_key)
            if tpasses is None:
                tpasses = pack_template_passes_from_aux(
                    aux_np["template_aatype"],
                    aux_np["template_atom_positions"],
                    aux_np["template_atom_mask"],
                    identity_np["asym_id"],
                    aux_np["token_mask"],
                )
                self._tpl_cache[tpl_cache_key] = tpasses
                if len(self._tpl_cache) > 16:
                    self._tpl_cache.popitem(last=False)

            msa_indices = select_msa_indices_exact(
                aux_np["msa_mask"],
                num_msa=num_msa,
                msa_sampling=msa_sampling,
                rng_key=rng_key,
                recycle_index=recycles,
            )
            msa_sel_bytes = msa_indices.tobytes()
            N = int(aux_np["token_mask"].shape[0])
            dmask = _as_i32(aux_np["editable_token_mask"]).reshape(N)
            aatype_int = _as_i32(aatype_f32.argmax(axis=-1)).reshape(N)
            profile_arr = _as_f32(profile_f32).reshape(N, RESTYPE_WIDTH)
            fixed_mask = dmask == 0
            fixed_h = hashlib.sha256()
            fixed_h.update(np.ascontiguousarray(fixed_mask, dtype=np.uint8).tobytes())
            fixed_h.update(np.ascontiguousarray(aatype_int[fixed_mask], dtype=np.int32).tobytes())
            fixed_h.update(np.ascontiguousarray(profile_arr[fixed_mask], dtype=np.float32).tobytes())
            fixed_carrier_digest = fixed_h.digest()
            ckey = (aux_key, atom_map_digest, identity_digest, msa_sel_bytes, fixed_carrier_digest)
            carrier = self._carrier_cache.get(ckey)
            if carrier is None:
                carrier = build_packed_carrier(
                    aux_np=aux_np,
                    atoms_np=atoms_np,
                    identity_np=identity_np,
                    aatype_int=aatype_int,
                    profile_f32=profile_arr,
                    msa_indices=msa_indices,
                    template_passes=tpasses,
                )
                self._carrier_cache[ckey] = carrier
                if len(self._carrier_cache) > 16:
                    self._carrier_cache.popitem(last=False)
            else:
                self._carrier_cache.move_to_end(ckey)

            M = carrier.msa_rows
            dtoks = np.flatnonzero(dmask).astype(np.int32)
            tf63 = _as_f32(np.concatenate([aatype_f32, profile_f32, carrier.deletion_mean[:, None]], axis=-1))

            is_q_sel = np.asarray(aux_np["is_query_cell"][msa_indices], dtype=bool).reshape(M, N)
            inject_mask = is_q_sel & (dmask[None, :] != 0)
            msa_oh = np.eye(32, dtype=np.float32)[carrier.msa_rows_data]
            if inject_mask.any():
                msa_oh = np.where(inject_mask[..., None], msa_query_f32[None, :, :], msa_oh)
            del_m = carrier.deletion_matrix
            msa_feat = _as_f32(
                np.concatenate(
                    [
                        msa_oh,
                        np.clip(del_m, 0.0, 1.0)[..., None],
                        ((2.0 / np.pi) * np.arctan(del_m / 3.0))[..., None],
                    ],
                    axis=-1,
                )
            )
            msa_soft_mask = (
                inject_mask.astype(np.float32) if msa_query_grad else np.zeros((M, N), dtype=np.float32)
            )
            all_active_query = bool(np.all(is_q_sel | (carrier.msa_mask <= 0.5) | (dmask[None, :] == 0)))
            row0_only_query = bool(
                np.all(is_q_sel[0] | (carrier.msa_mask[0] <= 0.5) | (dmask == 0))
                and (M <= 1 or not np.any(is_q_sel[1:] & (carrier.msa_mask[1:] > 0.5) & (dmask[None, :] != 0)))
            )

            hyb = _SoftHybridSpec(
                tokens=N,
                msa_rows=M,
                design_mask=dmask,
                design_tokens=dtoks,
                tf63=tf63,
                msa_feat=msa_feat,
                msa_mask=carrier.msa_mask,
                msa_soft_mask=np.ascontiguousarray(msa_soft_mask, dtype=np.float32),
                msa_query_grad=bool(msa_query_grad),
                all_active_query=all_active_query,
                row0_only_query=row0_only_query,
                aatype_f32=_as_f32(aatype_f32),
                profile_f32=_as_f32(profile_f32),
            )
            return carrier, hyb

    def forward_and_save(
        self,
        carrier: PackedCarrier,
        hyb: _SoftHybridSpec,
        *,
        recycles: int,
        state_id: str,
        prefix_config_key: tuple[Any, ...],
        diff_bytes: tuple[bytes, bytes, bytes],
        rng_bytes: bytes,
        rng_seed_u64: int,
        enable_cross_step_prefix: bool,
        prefix_stats: dict[str, int] | None,
        detached_prefix_in: tuple[np.ndarray, np.ndarray] | None = None,
        detached_prefix_out: list[Any] | None = None,
    ) -> tuple[np.ndarray, int, tuple[np.ndarray, np.ndarray] | None]:
        """Run any prefix recycles and save activations for the final pass.

        The selected final-pass precision also applies to the backward pass.

        Returns ``(logits_full [N,N,64], saved_generation, cached_prev_host_or_none)``.
        """
        with self._lock:
            N = carrier.tokens
            prev_c = _CGradPrevState(
                struct_size=C.sizeof(_CGradPrevState),
                memory_space=int(MemorySpace.HOST),
                tokens=N,
                prev_pair_dtype=int(PairDtype.NONE),
            )
            used_prev_host: tuple[np.ndarray, np.ndarray] | None = None
            keep_prev: list[Any] = []

            if recycles > 0:
                if detached_prefix_in is not None:
                    if prefix_stats is not None:
                        prefix_stats["same_step_bypasses"] += 1
                    pp, ps = detached_prefix_in
                    used_prev_host = (pp, ps)
                else:
                    diff_finite = bool(
                        np.all(np.isfinite(hyb.aatype_f32))
                        and np.all(np.isfinite(hyb.profile_f32))
                        and np.all(np.isfinite(hyb.msa_feat))
                    )
                    hit_entry: _PrefixBoundaryCacheEntry | None = None
                    if enable_cross_step_prefix and diff_finite:
                        ent = self._prefix_cache.get(state_id)
                        if (
                            ent is not None
                            and ent.config_key == prefix_config_key
                            and ent.diff_bytes == diff_bytes
                            and ent.rng_bytes == rng_bytes
                        ):
                            hit_entry = ent
                    elif enable_cross_step_prefix and not diff_finite:
                        self._prefix_cache.pop(state_id, None)
                        if prefix_stats is not None:
                            prefix_stats["non_finite_rejects"] += 1
                    if hit_entry is not None:
                        if prefix_stats is not None:
                            prefix_stats["hits"] += 1
                        used_prev_host = (hit_entry.prev_pair, hit_entry.prev_single)
                        if detached_prefix_out is not None:
                            detached_prefix_out.clear()
                            detached_prefix_out.append(used_prev_host)
                    else:
                        if prefix_stats is not None:
                            prefix_stats["misses"] += 1
                        # Always fetch host copy on recycles > 0 so joint-mode fallback
                        # and cross-step/same-step reuse always see the exact same prefix.
                        want_host = True
                        dv, hp, hs = self._run_prefix_recycles(
                            carrier,
                            hyb,
                            recycles=recycles,
                            rng_seed_u64=rng_seed_u64,
                            want_host_copy=want_host,
                        )
                        prev_c = _CGradPrevState(
                            struct_size=C.sizeof(_CGradPrevState),
                            memory_space=int(MemorySpace.DEVICE),
                            tokens=N,
                            prev_pair_dtype=int(dv.pair_dtype),
                            prev_pair=dv.pair,
                            prev_single=dv.single,
                        )
                        if want_host and hp is not None and hs is not None:
                            used_prev_host = (hp, hs)
                            if enable_cross_step_prefix and diff_finite and np.all(np.isfinite(hp)) and np.all(np.isfinite(hs)):
                                self._prefix_cache[state_id] = _PrefixBoundaryCacheEntry(
                                    config_key=prefix_config_key,
                                    diff_bytes=diff_bytes,
                                    rng_bytes=rng_bytes,
                                    prev_pair=hp,
                                    prev_single=hs,
                                )
                                if prefix_stats is not None:
                                    prefix_stats["stores"] += 1
                            if detached_prefix_out is not None:
                                detached_prefix_out.clear()
                                detached_prefix_out.append(used_prev_host)

                if used_prev_host is not None and prev_c.prev_pair_dtype == int(PairDtype.NONE):
                    pp, ps = used_prev_host
                    keep_prev.extend((pp, ps))
                    prev_c = _CGradPrevState(
                        struct_size=C.sizeof(_CGradPrevState),
                        memory_space=int(MemorySpace.HOST),
                        tokens=N,
                        prev_pair_dtype=int(PairDtype.F32),
                        prev_pair=pp.ctypes.data,
                        prev_single=_f32_p(ps),
                    )

            self._bind_grad_carrier(carrier)
            soft = self._build_soft_struct(hyb)
            opts = _CGradRunOptions(
                struct_size=C.sizeof(_CGradRunOptions),
                precision_override=-1,
                keep_pf_saves_override=-1,
                strict_distogram_f32=1,
                check_finite=1,
                sync_device_outputs=0,
            )
            logits = np.empty((N, N, 64), dtype=np.float32)
            st = _CGradStats()
            self._check_grad(
                self._grad_lib.sbp_grad_forward_save(
                    self._grad_handle,
                    C.byref(prev_c),
                    C.byref(soft),
                    C.byref(opts),
                    _f32_p(logits),
                    int(MemorySpace.HOST),
                    C.byref(st),
                ),
                "sbp_grad_forward_save",
            )
            _ = keep_prev
            gen = int(self._grad_readiness().saved_generation)
            return logits, gen, used_prev_host

    def backward_three_channel(
        self,
        d_logits_full: np.ndarray,
        *,
        carrier: PackedCarrier,
        hyb: _SoftHybridSpec,
        saved_generation: int,
        prev_host_fallback: tuple[np.ndarray, np.ndarray] | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute exact (d_aatype_feat [N,31], d_msa_query_32 [N,32], d_profile [N,31])."""
        N = hyb.tokens
        if not np.any(d_logits_full != 0.0):
            return (
                np.zeros((N, RESTYPE_WIDTH), dtype=np.float32),
                np.zeros((N, 32), dtype=np.float32),
                np.zeros((N, RESTYPE_WIDTH), dtype=np.float32),
            )
        with self._lock:
            dl = _as_f32(d_logits_full)
            K = int(hyb.design_tokens.size)
            g_p20 = np.empty((K, PSEUDO20_WIDTH), dtype=np.float32) if K > 0 else None
            g_pseudo = np.empty((N, RESTYPE_WIDTH), dtype=np.float32)
            g_prof = np.empty((N, RESTYPE_WIDTH), dtype=np.float32)
            g_tf = np.empty((N, TARGET_FEAT_WIDTH), dtype=np.float32)
            out = _CGradOutputs(
                struct_size=C.sizeof(_CGradOutputs),
                memory_space=int(MemorySpace.HOST),
                design_count=K,
                grad_pseudo20=_f32_p(g_p20),
                grad_pseudo_full=_f32_p(g_pseudo),
                grad_profile_full=_f32_p(g_prof),
                grad_target_feat=_f32_p(g_tf),
            )
            opts = _CGradRunOptions(
                struct_size=C.sizeof(_CGradRunOptions),
                precision_override=-1,
                keep_pf_saves_override=-1,
                strict_distogram_f32=1,
                check_finite=1,
                sync_device_outputs=0,
            )
            st = _CGradStats()
            r = self._grad_readiness()
            if r.saved_forward_valid and int(r.saved_generation) == int(saved_generation):
                self._check_grad(
                    self._grad_lib.sbp_grad_backward(
                        self._grad_handle,
                        _f32_p(dl),
                        int(MemorySpace.HOST),
                        C.byref(opts),
                        C.byref(out),
                        C.byref(st),
                    ),
                    "sbp_grad_backward",
                )
            else:
                # Joint-mode / multi-state fallback: re-bind carrier & run atomic sbp_grad_vjp!
                self._bind_grad_carrier(carrier)
                prev_c = _CGradPrevState(
                    struct_size=C.sizeof(_CGradPrevState),
                    memory_space=int(MemorySpace.HOST),
                    tokens=N,
                    prev_pair_dtype=int(PairDtype.NONE),
                )
                keep_p: list[Any] = []
                if prev_host_fallback is not None:
                    pp, ps = prev_host_fallback
                    keep_p.extend((pp, ps))
                    prev_c = _CGradPrevState(
                        struct_size=C.sizeof(_CGradPrevState),
                        memory_space=int(MemorySpace.HOST),
                        tokens=N,
                        prev_pair_dtype=int(PairDtype.F32),
                        prev_pair=pp.ctypes.data,
                        prev_single=_f32_p(ps),
                    )
                soft = self._build_soft_struct(hyb)
                self._check_grad(
                    self._grad_lib.sbp_grad_vjp(
                        self._grad_handle,
                        C.byref(prev_c),
                        C.byref(soft),
                        _f32_p(dl),
                        int(MemorySpace.HOST),
                        C.byref(opts),
                        C.byref(out),
                        C.byref(st),
                    ),
                    "sbp_grad_vjp",
                )
                _ = keep_p

            self._backward_calls += 1
            if int(st.template_backward_ran) != 0:
                self._template_backward_ran_calls += 1

            d_aa = np.ascontiguousarray(g_tf[:, :RESTYPE_WIDTH], dtype=np.float32)
            d_prof = np.ascontiguousarray(g_tf[:, RESTYPE_WIDTH : 2 * RESTYPE_WIDTH], dtype=np.float32)
            d_msa = np.zeros((N, 32), dtype=np.float32)
            if hyb.msa_query_grad and hyb.design_tokens.size > 0:
                dt = hyb.design_tokens
                d_msa[dt, :RESTYPE_WIDTH] = g_pseudo[dt, :RESTYPE_WIDTH] - d_aa[dt, :RESTYPE_WIDTH]
            return d_aa, d_msa, d_prof

    def cached_prefix_states(self) -> list[str]:
        with self._lock:
            return sorted(self._prefix_cache.keys())

    def register_traced_ctx(self, record: Any) -> int:
        with self._lock:
            cid = self._next_traced_call_id
            self._next_traced_call_id += 1
            self._traced_ctx[cid] = record
            if self._traced_ctx_scopes:
                self._traced_ctx_scopes[-1].add(cid)
        return cid

    def release_traced_ctx_ids(self, cids: Any) -> int:
        released = 0
        with self._lock:
            for cid in tuple(cids):
                if self._traced_ctx.pop(int(cid), None) is not None:
                    released += 1
        return released

    @contextlib.contextmanager
    def track_traced_ctx_scope(self):
        scoped_cids: set[int] = set()
        with self._lock:
            self._traced_ctx_scopes.append(scoped_cids)
        try:
            yield scoped_cids
        finally:
            with self._lock:
                if self._traced_ctx_scopes and self._traced_ctx_scopes[-1] is scoped_cids:
                    self._traced_ctx_scopes.pop()
                else:
                    for idx in range(len(self._traced_ctx_scopes) - 1, -1, -1):
                        if self._traced_ctx_scopes[idx] is scoped_cids:
                            del self._traced_ctx_scopes[idx]
                            break

    @property
    def runtime_key(self) -> tuple[Any, ...]:
        return (
            self.bundle.checkpoint_sha256,
            self.bundle.manifest_sha256,
            self.bundle.grad_lib_sha256,
            self.bundle.fwd_lib_sha256,
            int(self.device_id),
            int(self.msa_cap),
            bool(self.deterministic),
            self.fwd_precision.name,
            self.grad_precision.name,
            bool(self.allow_cuda_graph),
            bool(self.template_gradient),
        )

    @property
    def has_fwd_engine(self) -> bool:
        with self._lock:
            return bool((not self._closed) and self._fwd_lib is not None and self._fwd_handle.value)

    def clear_prefix_cache(self) -> None:
        with self._lock:
            self._prefix_cache.clear()

    def release_all_traced_ctx(self) -> int:
        with self._lock:
            n = len(self._traced_ctx)
            self._traced_ctx.clear()
            self._traced_ctx_scopes.clear()
            return n

    def release_saved(self) -> None:
        """Release saved backward activations from the last step while keeping weights/scratch warm."""
        with self._lock:
            if self._closed:
                return
            if self._grad_handle.value:
                self._check_grad(
                    self._grad_lib.sbp_grad_release_saved(self._grad_handle),
                    "sbp_grad_release_saved",
                )

    def release_fwd_engine(self, *, trim_mempool: bool = True) -> bool:
        """Destroy the lazy prefix TrunkForwardEngine while keeping grad weights resident."""
        with self._lock:
            if self._closed:
                return False
            released = False
            self._prefix_cache.clear()
            self._bound_fwd_carrier = None
            if self._fwd_lib is not None and self._fwd_handle.value:
                self._fwd_lib.sbp_trunk_destroy(self._fwd_handle)
                self._fwd_handle = C.c_void_p()
                released = True
            if released and trim_mempool:
                trim_cuda_mempool(self.bundle.cuda_dir, self.device_id)
            return released

    def release_scratch(
        self,
        *,
        release_fwd: bool = False,
        clear_host_caches: bool = False,
        invalidate_atom_cache: bool = False,
        trim_mempool: bool = True,
    ) -> None:
        """Release high-watermark CUDA scratch/arena buffers while keeping AF3 weights resident."""
        with self._lock:
            if self._closed:
                return
            self._prefix_cache.clear()
            if self._grad_handle.value:
                self._check_grad(
                    self._grad_lib.sbp_grad_release_scratch(self._grad_handle),
                    "sbp_grad_release_scratch",
                )
                if invalidate_atom_cache:
                    self._check_grad(
                        self._grad_lib.sbp_grad_invalidate_atom_cache(self._grad_handle),
                        "sbp_grad_invalidate_atom_cache",
                    )
            self._bound_grad_carrier = None
            if release_fwd:
                if self._fwd_lib is not None and self._fwd_handle.value:
                    self._fwd_lib.sbp_trunk_destroy(self._fwd_handle)
                    self._fwd_handle = C.c_void_p()
                self._bound_fwd_carrier = None
            elif self._fwd_lib is not None and self._fwd_handle.value:
                self._check_fwd(
                    self._fwd_lib.sbp_trunk_release_scratch(self._fwd_handle),
                    "sbp_trunk_release_scratch",
                )
                if invalidate_atom_cache:
                    self._check_fwd(
                        self._fwd_lib.sbp_trunk_invalidate_atom_cache(self._fwd_handle),
                        "sbp_trunk_invalidate_atom_cache",
                    )
                self._bound_fwd_carrier = None
            if clear_host_caches:
                self._carrier_cache.clear()
                self._tpl_cache.clear()
            if trim_mempool:
                trim_cuda_mempool(self.bundle.cuda_dir, self.device_id)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._traced_ctx.clear()
            self._traced_ctx_scopes.clear()
            self._prefix_cache.clear()
            self._carrier_cache.clear()
            self._tpl_cache.clear()
            self._bound_grad_carrier = None
            self._bound_fwd_carrier = None
            if self._grad_handle.value:
                self._grad_lib.sbp_grad_destroy(self._grad_handle)
                self._grad_handle = C.c_void_p()
            if self._fwd_lib is not None and self._fwd_handle.value:
                self._fwd_lib.sbp_trunk_destroy(self._fwd_handle)
                self._fwd_handle = C.c_void_p()
            trim_cuda_mempool(self.bundle.cuda_dir, self.device_id)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

