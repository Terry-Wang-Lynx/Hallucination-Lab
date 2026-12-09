"""Thin ctypes binding for native_cuda_r10/gradient/libsbp_af3_grad_r10.so.

Zero JAX or CUDA-Python dependency. Interoperates with PackedTrunkCarrier /
SbpTrunkDeviceView from native_cuda_r10/forward/trunk_forward.py and packed
carrier/hybrid directories emitted by native_cuda_r10/packing/.
"""

from __future__ import annotations

import ctypes as C
from enum import IntEnum
from pathlib import Path
from typing import Any

import numpy as np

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


class ReadyBits(IntEnum):
    CUDA = 1 << 0
    WEIGHTS = 1 << 1
    FROZEN = 1 << 2
    CARRIER = 1 << 3
    PSEUDO_BETA = 1 << 4
    HYBRID = 1 << 5
    PAIRFORMER = 1 << 6
    FULL_VJP = 1 << 7
    BACKWARD = 1 << 8


class _SbpTrunkGather(C.Structure):
    _fields_ = [("indices", _c_i32_p), ("mask", _c_f32_p)]


class _SbpTrunkTemplatePass(C.Structure):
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


class _SbpTrunkCarrier(C.Structure):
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
        ("token_atoms_to_queries", _SbpTrunkGather),
        ("queries_to_keys", _SbpTrunkGather),
        ("queries_to_token_atoms", _SbpTrunkGather),
        ("tokens_to_queries", _SbpTrunkGather),
        ("tokens_to_keys", _SbpTrunkGather),
        ("template_passes", C.POINTER(_SbpTrunkTemplatePass)),
        ("has_atom_content_key", C.c_uint8),
        ("validate_gather_bounds", C.c_uint8),
        ("reserved", C.c_uint8 * 6),
        ("atom_content_key", C.c_uint8 * 32),
        ("stream", C.c_void_p),
    ]


class _SbpGradConfig(C.Structure):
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


class _SbpGradCarrierAux(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("memory_space", C.c_int32),
        ("has_pseudo_beta", C.c_uint8),
        ("allow_cross_token_pseudo_beta", C.c_uint8),
        ("reserved", C.c_uint8 * 6),
        ("token_atoms_to_pseudo_beta", _SbpTrunkGather),
        ("is_ligand", _c_i32_p),
        ("is_dna", _c_i32_p),
        ("is_rna", _c_i32_p),
        ("is_modified", _c_i32_p),
    ]


class _SbpGradPrevState(C.Structure):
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


class _SbpGradSoftInput(C.Structure):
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


class _SbpGradRunOptions(C.Structure):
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


class _SbpGradOutputs(C.Structure):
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


class _SbpGradReadiness(C.Structure):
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


class _SbpGradStats(C.Structure):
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


def _struct_to_dict(obj: C.Structure) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, _ in obj._fields_:
        if name == "reserved":
            continue
        out[name] = getattr(obj, name)
    return out


def _as_f32(arr: np.ndarray, shape: tuple[int, ...] | None = None) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if shape is not None and a.shape != shape:
        raise ValueError(f"Expected float32 shape {shape}, got {a.shape}")
    return a


def _as_i32(arr: np.ndarray, shape: tuple[int, ...] | None = None) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.int32)
    if shape is not None and a.shape != shape:
        raise ValueError(f"Expected int32 shape {shape}, got {a.shape}")
    return a


def _f32_p(arr: np.ndarray | None):
    return None if arr is None else arr.ctypes.data_as(_c_f32_p)


def _i32_p(arr: np.ndarray | None):
    return None if arr is None else arr.ctypes.data_as(_c_i32_p)


def _bind_lib(library: str | Path) -> C.CDLL:
    lib = C.CDLL(str(Path(library)))
    lib.sbp_grad_abi_version.restype = C.c_uint32
    lib.sbp_grad_compiled_real_bytes.restype = C.c_uint32
    lib.sbp_grad_last_error.restype = C.c_char_p
    lib.sbp_grad_probe_readiness.argtypes = [C.c_void_p, C.POINTER(_SbpGradReadiness)]
    lib.sbp_grad_probe_readiness.restype = C.c_int32
    lib.sbp_grad_create.argtypes = [C.POINTER(_SbpGradConfig), C.POINTER(C.c_void_p)]
    lib.sbp_grad_create.restype = C.c_int32
    lib.sbp_grad_destroy.argtypes = [C.c_void_p]
    lib.sbp_grad_set_carrier.argtypes = [C.c_void_p, C.POINTER(_SbpTrunkCarrier), C.POINTER(_SbpGradCarrierAux)]
    lib.sbp_grad_set_carrier.restype = C.c_int32
    lib.sbp_grad_load_carrier_dir.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p, C.c_int32]
    lib.sbp_grad_load_carrier_dir.restype = C.c_int32
    lib.sbp_grad_get_pseudo_beta.argtypes = [C.c_void_p, C.c_int32, _c_i32_p, _c_i32_p, _c_f32_p]
    lib.sbp_grad_get_pseudo_beta.restype = C.c_int32
    lib.sbp_grad_forward_save.argtypes = [
        C.c_void_p, C.POINTER(_SbpGradPrevState), C.POINTER(_SbpGradSoftInput),
        C.POINTER(_SbpGradRunOptions), _c_f32_p, C.c_int32, C.POINTER(_SbpGradStats),
    ]
    lib.sbp_grad_forward_save.restype = C.c_int32
    lib.sbp_grad_backward.argtypes = [
        C.c_void_p, _c_f32_p, C.c_int32, C.POINTER(_SbpGradRunOptions),
        C.POINTER(_SbpGradOutputs), C.POINTER(_SbpGradStats),
    ]
    lib.sbp_grad_backward.restype = C.c_int32
    lib.sbp_grad_vjp.argtypes = [
        C.c_void_p, C.POINTER(_SbpGradPrevState), C.POINTER(_SbpGradSoftInput),
        _c_f32_p, C.c_int32, C.POINTER(_SbpGradRunOptions),
        C.POINTER(_SbpGradOutputs), C.POINTER(_SbpGradStats),
    ]
    lib.sbp_grad_vjp.restype = C.c_int32
    lib.sbp_grad_pairformer_vjp.argtypes = [
        C.c_void_p, C.c_int32, C.c_void_p, C.c_int32, _c_f32_p, _c_f32_p, _c_f32_p,
        C.c_int32, C.POINTER(_SbpGradRunOptions), _c_f32_p, _c_f32_p, _c_f32_p,
        C.c_int32, C.POINTER(_SbpGradStats),
    ]
    lib.sbp_grad_pairformer_vjp.restype = C.c_int32
    lib.sbp_grad_release_saved.argtypes = [C.c_void_p]
    lib.sbp_grad_release_saved.restype = C.c_int32
    lib.sbp_grad_release_scratch.argtypes = [C.c_void_p]
    lib.sbp_grad_release_scratch.restype = C.c_int32
    got = int(lib.sbp_grad_abi_version())
    if got != ABI_VERSION:
        raise RuntimeError(f"ABI mismatch for {library}: got {got}, expected {ABI_VERSION}")
    return lib


def probe_library(library: str | Path) -> dict[str, Any]:
    lib = _bind_lib(library)
    r = _SbpGradReadiness(struct_size=C.sizeof(_SbpGradReadiness))
    rc = lib.sbp_grad_probe_readiness(None, C.byref(r))
    if rc != 0:
        raise RuntimeError(f"sbp_grad_probe_readiness failed ({rc}): {lib.sbp_grad_last_error().decode()}")
    return _struct_to_dict(r)


class TrunkGradEngine:
    """Resident frozen-weight AF3 last-recycle distogram input VJP engine."""

    def __init__(
        self,
        library: str | Path,
        bundle_dir: str | Path,
        *,
        device_id: int = -1,
        precision: GradPrecision = GradPrecision.BF16,
        msa_cap: int = 1024,
        atom_cache_capacity: int = 8,
        keep_pf_saves: int = 0,
        transition_chunk_elems: int = 0,
        enable_flash: bool = True,
        deterministic: bool = False,
        use_growable_arena: bool = False,
    ) -> None:
        self._lib = _bind_lib(library)
        self._handle = C.c_void_p()
        cfg = _SbpGradConfig(
            struct_size=C.sizeof(_SbpGradConfig),
            bundle_dir=str(Path(bundle_dir)).encode(),
            device_id=device_id,
            precision=int(precision),
            msa_cap=msa_cap,
            atom_cache_capacity=atom_cache_capacity,
            keep_pf_saves=keep_pf_saves,
            transition_chunk_elems=transition_chunk_elems,
            enable_flash=1 if enable_flash else 0,
            deterministic=1 if deterministic else 0,
            use_growable_arena=1 if use_growable_arena else 0,
            allow_non_af3_family=0,
        )
        self._check(self._lib.sbp_grad_create(C.byref(cfg), C.byref(self._handle)), "sbp_grad_create")
        self.info = self.readiness()

    def _check(self, rc: int, name: str) -> None:
        if rc != 0:
            msg = self._lib.sbp_grad_last_error()
            raise RuntimeError(f"{name} failed (status={rc}): {msg.decode() if msg else 'unknown error'}")

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.sbp_grad_destroy(self._handle)
            self._handle = C.c_void_p()

    def __enter__(self) -> "TrunkGradEngine":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def readiness(self) -> dict[str, Any]:
        r = _SbpGradReadiness(struct_size=C.sizeof(_SbpGradReadiness))
        self._check(self._lib.sbp_grad_probe_readiness(self._handle, C.byref(r)), "sbp_grad_probe_readiness")
        return _struct_to_dict(r)

    def load_carrier_dir(
        self, carrier_dir: str | Path, hybrid_dir: str | Path | None = None, *, msa_cap_override: int = 0
    ) -> None:
        h = None if hybrid_dir is None else str(Path(hybrid_dir)).encode()
        self._check(
            self._lib.sbp_grad_load_carrier_dir(self._handle, str(Path(carrier_dir)).encode(), h, msa_cap_override),
            "sbp_grad_load_carrier_dir",
        )

    def get_pseudo_beta(self) -> dict[str, np.ndarray]:
        r = self.readiness()
        n = int(r["tokens"])
        idx = np.empty((n,), dtype=np.int32)
        slots = np.empty((n,), dtype=np.int32)
        mask = np.empty((n,), dtype=np.float32)
        self._check(
            self._lib.sbp_grad_get_pseudo_beta(self._handle, n, _i32_p(idx), _i32_p(slots), _f32_p(mask)),
            "sbp_grad_get_pseudo_beta",
        )
        return {"indices": idx, "slots": slots, "mask": mask}

    def set_carrier(
        self,
        carrier: Any,
        *,
        pseudo_beta: tuple[np.ndarray, np.ndarray] | None = None,
        is_ligand: np.ndarray | None = None,
        is_dna: np.ndarray | None = None,
        is_rna: np.ndarray | None = None,
        is_modified: np.ndarray | None = None,
        validate_gather_bounds: bool = True,
    ) -> None:
        """Bind a PackedTrunkCarrier (from forward.trunk_forward.pack_af3_batch)."""
        keep: list[Any] = []
        n = int(carrier.tokens)

        def i32(x: np.ndarray) -> _c_i32_p:
            a = _as_i32(x)
            keep.append(a)
            return _i32_p(a)

        def f32(x: np.ndarray) -> _c_f32_p:
            a = _as_f32(x)
            keep.append(a)
            return _f32_p(a)

        def gath(pair: tuple[np.ndarray, np.ndarray]) -> _SbpTrunkGather:
            return _SbpTrunkGather(indices=i32(pair[0]), mask=f32(pair[1]))

        tpasses = (_SbpTrunkTemplatePass * len(carrier.template_passes))()
        for k, tp in enumerate(carrier.template_passes):
            has_g = 1 if tp.has_geometry else 0
            tpasses[k] = _SbpTrunkTemplatePass(
                repeat=int(tp.repeat),
                distogram_bins=int(tp.distogram_bins) if has_g else 0,
                has_geometry=has_g,
                aatype=i32(tp.aatype),
                distogram_bin=i32(tp.distogram_bin) if has_g else None,
                pseudo_beta_mask_2d=f32(tp.pseudo_beta_mask_2d) if has_g else None,
                unit_vector=f32(tp.unit_vector) if has_g else None,
                backbone_mask_2d=f32(tp.backbone_mask_2d) if has_g else None,
            )
        keep.append(tpasses)
        c_obj = _SbpTrunkCarrier(
            struct_size=C.sizeof(_SbpTrunkCarrier),
            memory_space=MemorySpace.HOST,
            tokens=n,
            dense=int(carrier.dense),
            subsets=int(carrier.subsets),
            queries=int(carrier.queries),
            keys=int(carrier.keys),
            msa_rows=int(carrier.msa_rows),
            template_total_slots=int(carrier.template_total_slots),
            template_pass_count=len(carrier.template_passes),
            aatype=i32(carrier.aatype),
            profile=f32(carrier.profile),
            deletion_mean=f32(carrier.deletion_mean),
            msa_rows_data=i32(carrier.msa_rows_data),
            deletion_matrix=f32(carrier.deletion_matrix),
            msa_mask=f32(carrier.msa_mask),
            residue_index=i32(carrier.residue_index),
            token_index=i32(carrier.token_index),
            asym_id=i32(carrier.asym_id),
            entity_id=i32(carrier.entity_id),
            sym_id=i32(carrier.sym_id),
            seq_mask=f32(carrier.seq_mask),
            bond_matrix=f32(carrier.bond_matrix) if carrier.bond_matrix is not None else None,
            ref_pos=f32(carrier.ref_pos),
            ref_mask=f32(carrier.ref_mask),
            ref_element=i32(carrier.ref_element),
            ref_charge=f32(carrier.ref_charge),
            ref_atom_name_chars=i32(carrier.ref_atom_name_chars),
            ref_space_uid=i32(carrier.ref_space_uid),
            token_atoms_to_queries=gath(carrier.token_atoms_to_queries),
            queries_to_keys=gath(carrier.queries_to_keys),
            queries_to_token_atoms=gath(carrier.queries_to_token_atoms),
            tokens_to_queries=gath(carrier.tokens_to_queries),
            tokens_to_keys=gath(carrier.tokens_to_keys),
            template_passes=tpasses,
            validate_gather_bounds=1 if validate_gather_bounds else 0,
        )
        aux = _SbpGradCarrierAux(struct_size=C.sizeof(_SbpGradCarrierAux), memory_space=MemorySpace.HOST)
        if pseudo_beta is not None:
            aux.has_pseudo_beta = 1
            aux.token_atoms_to_pseudo_beta = gath((_as_i32(pseudo_beta[0], (n,)), _as_f32(pseudo_beta[1], (n,))))
        if is_ligand is not None:
            aux.is_ligand = i32(_as_i32(is_ligand, (n,)))
        if is_dna is not None:
            aux.is_dna = i32(_as_i32(is_dna, (n,)))
        if is_rna is not None:
            aux.is_rna = i32(_as_i32(is_rna, (n,)))
        if is_modified is not None:
            aux.is_modified = i32(_as_i32(is_modified, (n,)))
        self._check(self._lib.sbp_grad_set_carrier(self._handle, C.byref(c_obj), C.byref(aux)), "sbp_grad_set_carrier")

    def _build_prev(
        self,
        n: int,
        prev_pair: np.ndarray | None,
        prev_single: np.ndarray | None,
        atom_token_act: np.ndarray | None,
        keep: list[Any],
        *,
        device_view: dict[str, Any] | None = None,
        device_view_is_prefix: bool = True,
        reuse_target_feat_atoms: bool = True,
    ) -> _SbpGradPrevState:
        if device_view is not None:
            if prev_pair is not None or prev_single is not None or atom_token_act is not None:
                raise ValueError("Pass either device_view or explicit host prev_pair/prev_single/atom_token_act")
            if int(device_view["tokens"]) != n:
                raise ValueError(f"device_view.tokens ({device_view['tokens']}) != carrier tokens ({n})")
            pair_dtype = int(device_view["pair_dtype" if device_view_is_prefix else "prev_pair_dtype"])
            pair_ptr = device_view["pair" if device_view_is_prefix else "prev_pair"]
            single_ptr = device_view["single" if device_view_is_prefix else "prev_single"]
            if pair_dtype == PairDtype.NONE or not pair_ptr or not single_ptr:
                raise ValueError("device_view lacks required pair/single device pointers")
            p = _SbpGradPrevState(
                struct_size=C.sizeof(_SbpGradPrevState),
                memory_space=MemorySpace.DEVICE,
                tokens=n,
                prev_pair_dtype=pair_dtype,
                prev_pair=pair_ptr,
                prev_single=C.cast(single_ptr, _c_f32_p),
            )
            tf_ptr = device_view.get("target_feat")
            if reuse_target_feat_atoms and tf_ptr and int(device_view.get("target_feat_width", 0)) == TARGET_FEAT_WIDTH:
                p.atom_token_act = C.cast(tf_ptr, _c_f32_p)
                p.atom_act_stride = TARGET_FEAT_WIDTH
                p.atom_act_col_offset = TARGET_TOKEN_WIDTH
            return p
        p = _SbpGradPrevState(
            struct_size=C.sizeof(_SbpGradPrevState),
            memory_space=MemorySpace.HOST,
            tokens=n,
            prev_pair_dtype=PairDtype.NONE,
        )
        if prev_pair is not None:
            a = _as_f32(prev_pair, (n, n, int(self.info["pair_channels"])))
            keep.append(a)
            p.prev_pair_dtype = PairDtype.F32
            p.prev_pair = a.ctypes.data
        if prev_single is not None:
            s = _as_f32(prev_single, (n, int(self.info["single_channels"])))
            keep.append(s)
            p.prev_single = _f32_p(s)
        if atom_token_act is not None:
            at = _as_f32(atom_token_act)
            if at.ndim != 2 or at.shape[0] != n or at.shape[1] not in (ATOM_ACT_WIDTH, TARGET_FEAT_WIDTH):
                raise ValueError(f"atom_token_act must have shape ({n}, 384|447), got {at.shape}")
            keep.append(at)
            p.atom_token_act = _f32_p(at)
            p.atom_act_stride = at.shape[1]
            p.atom_act_col_offset = TARGET_TOKEN_WIDTH if at.shape[1] == TARGET_FEAT_WIDTH else 0
        return p

    def _build_soft(
        self,
        r: dict[str, Any],
        *,
        pseudo20: np.ndarray | None = None,
        pseudo_seq: np.ndarray | None = None,
        profile_seq: np.ndarray | None = None,
        design_tokens: np.ndarray | None = None,
        design_mask: np.ndarray | None = None,
        hybrid: Any | None = None,
        profile_mode: ProfileMode = ProfileMode.QUERY_ONLY,
        query_only_msa: bool | None = None,
        template_gradient: bool | None = None,
        tie_profile_to_pseudo: bool = False,
        keep: list[Any],
    ) -> tuple[_SbpGradSoftInput, int]:
        n = int(r["tokens"])
        s = int(r["msa_rows"])
        soft = _SbpGradSoftInput(
            struct_size=C.sizeof(_SbpGradSoftInput),
            memory_space=MemorySpace.HOST,
            tokens=n,
            profile_mode=int(profile_mode),
            query_only_msa=-1 if query_only_msa is None else (1 if query_only_msa else 0),
            template_gradient=-1 if template_gradient is None else (1 if template_gradient else 0),
            tie_profile_to_pseudo=1 if tie_profile_to_pseudo else 0,
        )
        if hybrid is not None:
            mode_map = {"native": ProfileMode.NATIVE, "replace": ProfileMode.REPLACE, "query_only": ProfileMode.QUERY_ONLY}
            dt = _as_i32(hybrid.design_tokens if design_tokens is None else design_tokens)
            dm = _as_i32(hybrid.design_mask, (n,))
            tf63 = _as_f32(hybrid.target_token_feat, (n, TARGET_TOKEN_WIDTH))
            mf = _as_f32(hybrid.msa_feat, (s, n, MSA_FEAT_WIDTH))
            mm = _as_f32(hybrid.msa_mask, (s, n))
            msm = _as_f32(hybrid.msa_soft_mask, (s, n))
            keep.extend((dt, dm, tf63, mf, mm, msm))
            soft.kind = GradSoftKind.DENSE_HYBRID
            soft.msa_rows = s
            soft.profile_mode = int(mode_map[hybrid.profile_mode])
            soft.query_only_msa = 1 if hybrid.query_only_msa else 0
            soft.template_gradient = (1 if hybrid.template_gradient else 0) if template_gradient is None else soft.template_gradient
            soft.design_count = int(dt.size)
            soft.design_mask_i32 = _i32_p(dm)
            soft.design_tokens = _i32_p(dt)
            soft.target_token_feat = _f32_p(tf63)
            soft.msa_feat = _f32_p(mf)
            soft.msa_mask = _f32_p(mm)
            soft.msa_soft_mask = _f32_p(msm)
            return soft, int(dt.size)
        if pseudo20 is None and pseudo_seq is None:
            soft.kind = GradSoftKind.FROM_HYBRID_DIR
            if design_tokens is not None:
                dt = _as_i32(design_tokens)
                keep.append(dt)
                soft.design_tokens = _i32_p(dt)
                soft.design_count = int(dt.size)
                return soft, int(dt.size)
            return soft, int(r["hybrid_design_count"])
        soft.kind = GradSoftKind.RAW_SEQ
        k_count = 0
        if design_tokens is not None:
            dt = _as_i32(design_tokens)
            keep.append(dt)
            soft.design_tokens = _i32_p(dt)
            soft.design_count = int(dt.size)
            k_count = int(dt.size)
        if design_mask is not None:
            dm = _as_i32(np.asarray(design_mask) != 0, (n,))
            keep.append(dm)
            soft.design_mask_i32 = _i32_p(dm)
            if design_tokens is None:
                k_count = int(dm.sum())
                soft.design_count = k_count
        if pseudo20 is not None:
            p20 = _as_f32(pseudo20, (k_count, PSEUDO20_WIDTH))
            keep.append(p20)
            soft.pseudo20 = _f32_p(p20)
        else:
            pf = _as_f32(pseudo_seq, (n, RESTYPE_WIDTH))  # type: ignore[arg-type]
            keep.append(pf)
            soft.pseudo_seq = _f32_p(pf)
        if profile_seq is not None:
            pr = _as_f32(profile_seq, (n, RESTYPE_WIDTH))
            keep.append(pr)
            soft.profile_seq = _f32_p(pr)
        return soft, k_count

    def _run_opts(
        self,
        *,
        precision_override: GradPrecision | None = None,
        keep_pf_saves_override: int | None = None,
        strict_distogram_f32: bool = True,
        check_finite: bool = True,
    ) -> _SbpGradRunOptions:
        return _SbpGradRunOptions(
            struct_size=C.sizeof(_SbpGradRunOptions),
            precision_override=-1 if precision_override is None else int(precision_override),
            keep_pf_saves_override=-1 if keep_pf_saves_override is None else int(keep_pf_saves_override),
            strict_distogram_f32=1 if strict_distogram_f32 else 0,
            check_finite=1 if check_finite else 0,
        )

    def forward_save(
        self,
        *,
        prev_pair: np.ndarray | None = None,
        prev_single: np.ndarray | None = None,
        atom_token_act: np.ndarray | None = None,
        device_view: dict[str, Any] | None = None,
        device_view_is_prefix: bool = True,
        reuse_target_feat_atoms: bool = True,
        pseudo20: np.ndarray | None = None,
        pseudo_seq: np.ndarray | None = None,
        profile_seq: np.ndarray | None = None,
        design_tokens: np.ndarray | None = None,
        design_mask: np.ndarray | None = None,
        hybrid: Any | None = None,
        profile_mode: ProfileMode = ProfileMode.QUERY_ONLY,
        query_only_msa: bool | None = None,
        template_gradient: bool | None = None,
        tie_profile_to_pseudo: bool = False,
        strict_distogram_f32: bool = True,
        check_finite: bool = True,
        stream: int = 0,
    ) -> dict[str, Any]:
        r = self.readiness()
        n = int(r["tokens"])
        bins = int(r["distogram_bins"])
        keep: list[Any] = []
        prev = self._build_prev(
            n, prev_pair, prev_single, atom_token_act, keep,
            device_view=device_view, device_view_is_prefix=device_view_is_prefix,
            reuse_target_feat_atoms=reuse_target_feat_atoms,
        )
        soft, _ = self._build_soft(
            r, pseudo20=pseudo20, pseudo_seq=pseudo_seq, profile_seq=profile_seq,
            design_tokens=design_tokens, design_mask=design_mask, hybrid=hybrid,
            profile_mode=profile_mode, query_only_msa=query_only_msa,
            template_gradient=template_gradient, tie_profile_to_pseudo=tie_profile_to_pseudo, keep=keep,
        )
        logits = np.empty((n, n, bins), dtype=np.float32)
        opts = self._run_opts(strict_distogram_f32=strict_distogram_f32, check_finite=check_finite)
        opts.stream = C.c_void_p(stream) if stream else None
        st = _SbpGradStats()
        self._check(
            self._lib.sbp_grad_forward_save(
                self._handle, C.byref(prev), C.byref(soft), C.byref(opts),
                _f32_p(logits), MemorySpace.HOST, C.byref(st),
            ),
            "sbp_grad_forward_save",
        )
        return {"distogram_logits": logits, "stats": _struct_to_dict(st)}

    def backward(
        self,
        d_logits: np.ndarray,
        *,
        return_full: bool = False,
        return_prev_grads: bool = False,
        strict_distogram_f32: bool = True,
        check_finite: bool = True,
        stream: int = 0,
    ) -> dict[str, Any]:
        r = self.readiness()
        if not r["saved_forward_valid"]:
            raise RuntimeError("No saved forward pass; call forward_save() first")
        n = int(r["tokens"])
        k = int(r["saved_design_count"])
        bins = int(r["distogram_bins"])
        dl = _as_f32(d_logits, (n, n, bins))
        g_p20 = np.empty((k, PSEUDO20_WIDTH), dtype=np.float32)
        g_full = np.empty((n, RESTYPE_WIDTH), dtype=np.float32) if return_full else None
        g_prof = np.empty((n, RESTYPE_WIDTH), dtype=np.float32) if return_full else None
        g_pp = np.empty((n, n, int(r["pair_channels"])), dtype=np.float32) if return_prev_grads else None
        g_ps = np.empty((n, int(r["single_channels"])), dtype=np.float32) if return_prev_grads else None
        out = _SbpGradOutputs(
            struct_size=C.sizeof(_SbpGradOutputs),
            memory_space=MemorySpace.HOST,
            design_count=k,
            grad_pseudo20=_f32_p(g_p20) if k > 0 else None,
            grad_pseudo_full=_f32_p(g_full),
            grad_profile_full=_f32_p(g_prof),
            grad_prev_pair=_f32_p(g_pp),
            grad_prev_single=_f32_p(g_ps),
        )
        opts = self._run_opts(strict_distogram_f32=strict_distogram_f32, check_finite=check_finite)
        opts.stream = C.c_void_p(stream) if stream else None
        st = _SbpGradStats()
        self._check(
            self._lib.sbp_grad_backward(
                self._handle, _f32_p(dl), MemorySpace.HOST, C.byref(opts), C.byref(out), C.byref(st),
            ),
            "sbp_grad_backward",
        )
        res: dict[str, Any] = {"grad_pseudo20": g_p20, "stats": _struct_to_dict(st)}
        if return_full:
            res["grad_pseudo_full"] = g_full
            res["grad_profile_full"] = g_prof
        if return_prev_grads:
            res["grad_prev_pair"] = g_pp
            res["grad_prev_single"] = g_ps
        return res

    def vjp(
        self,
        d_logits: np.ndarray,
        *,
        prev_pair: np.ndarray | None = None,
        prev_single: np.ndarray | None = None,
        atom_token_act: np.ndarray | None = None,
        device_view: dict[str, Any] | None = None,
        device_view_is_prefix: bool = True,
        reuse_target_feat_atoms: bool = True,
        pseudo20: np.ndarray | None = None,
        pseudo_seq: np.ndarray | None = None,
        profile_seq: np.ndarray | None = None,
        design_tokens: np.ndarray | None = None,
        design_mask: np.ndarray | None = None,
        hybrid: Any | None = None,
        profile_mode: ProfileMode = ProfileMode.QUERY_ONLY,
        query_only_msa: bool | None = None,
        template_gradient: bool | None = None,
        tie_profile_to_pseudo: bool = False,
        return_logits: bool = True,
        return_full: bool = False,
        return_prev_grads: bool = False,
        strict_distogram_f32: bool = True,
        check_finite: bool = True,
    ) -> dict[str, Any]:
        r = self.readiness()
        n = int(r["tokens"])
        bins = int(r["distogram_bins"])
        dl = _as_f32(d_logits, (n, n, bins))
        keep: list[Any] = [dl]
        prev = self._build_prev(
            n, prev_pair, prev_single, atom_token_act, keep,
            device_view=device_view, device_view_is_prefix=device_view_is_prefix,
            reuse_target_feat_atoms=reuse_target_feat_atoms,
        )
        soft, k = self._build_soft(
            r,
            pseudo20=pseudo20,
            pseudo_seq=pseudo_seq,
            profile_seq=profile_seq,
            design_tokens=design_tokens,
            design_mask=design_mask,
            hybrid=hybrid,
            profile_mode=profile_mode,
            query_only_msa=query_only_msa,
            template_gradient=template_gradient,
            tie_profile_to_pseudo=tie_profile_to_pseudo,
            keep=keep,
        )
        logits = np.empty((n, n, bins), dtype=np.float32) if return_logits else None
        g_p20 = np.empty((k, PSEUDO20_WIDTH), dtype=np.float32)
        g_full = np.empty((n, RESTYPE_WIDTH), dtype=np.float32) if return_full else None
        g_prof = np.empty((n, RESTYPE_WIDTH), dtype=np.float32) if return_full else None
        g_pp = np.empty((n, n, int(r["pair_channels"])), dtype=np.float32) if return_prev_grads else None
        g_ps = np.empty((n, int(r["single_channels"])), dtype=np.float32) if return_prev_grads else None
        out = _SbpGradOutputs(
            struct_size=C.sizeof(_SbpGradOutputs),
            memory_space=MemorySpace.HOST,
            design_count=k,
            distogram_logits=_f32_p(logits),
            grad_pseudo20=_f32_p(g_p20) if k > 0 else None,
            grad_pseudo_full=_f32_p(g_full),
            grad_profile_full=_f32_p(g_prof),
            grad_prev_pair=_f32_p(g_pp),
            grad_prev_single=_f32_p(g_ps),
        )
        opts = self._run_opts(strict_distogram_f32=strict_distogram_f32, check_finite=check_finite)
        st = _SbpGradStats()
        self._check(
            self._lib.sbp_grad_vjp(
                self._handle, C.byref(prev), C.byref(soft), _f32_p(dl), MemorySpace.HOST,
                C.byref(opts), C.byref(out), C.byref(st),
            ),
            "sbp_grad_vjp",
        )
        res: dict[str, Any] = {"grad_pseudo20": g_p20, "stats": _struct_to_dict(st)}
        if logits is not None:
            res["distogram_logits"] = logits
        if return_full:
            res["grad_pseudo_full"] = g_full
            res["grad_profile_full"] = g_prof
        if return_prev_grads:
            res["grad_prev_pair"] = g_pp
            res["grad_prev_single"] = g_ps
        return res

    def pairformer_vjp(
        self,
        pair_in: np.ndarray,
        single_in: np.ndarray,
        seq_mask: np.ndarray,
        d_logits: np.ndarray,
        *,
        strict_distogram_f32: bool = True,
        check_finite: bool = True,
    ) -> dict[str, Any]:
        cz = int(self.info["pair_channels"])
        cs = int(self.info["single_channels"])
        bins = int(self.info["distogram_bins"])
        sm = _as_f32(seq_mask)
        if sm.ndim != 1:
            raise ValueError(f"seq_mask must be 1D, got {sm.shape}")
        n = int(sm.shape[0])
        pi = _as_f32(pair_in, (n, n, cz))
        si = _as_f32(single_in, (n, cs))
        dl = _as_f32(d_logits, (n, n, bins))
        logits = np.empty((n, n, bins), dtype=np.float32)
        gp = np.empty((n, n, cz), dtype=np.float32)
        gs = np.empty((n, cs), dtype=np.float32)
        opts = self._run_opts(strict_distogram_f32=strict_distogram_f32, check_finite=check_finite)
        st = _SbpGradStats()
        self._check(
            self._lib.sbp_grad_pairformer_vjp(
                self._handle, n, pi.ctypes.data, PairDtype.F32, _f32_p(si), _f32_p(sm), _f32_p(dl),
                MemorySpace.HOST, C.byref(opts), _f32_p(logits), _f32_p(gp), _f32_p(gs),
                MemorySpace.HOST, C.byref(st),
            ),
            "sbp_grad_pairformer_vjp",
        )
        return {"distogram_logits": logits, "grad_pair": gp, "grad_single": gs, "stats": _struct_to_dict(st)}
