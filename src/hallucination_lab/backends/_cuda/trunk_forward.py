"""ctypes bridge and numpy batch packer for libsbp_af3_trunk_r10.so."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from enum import IntEnum
import hashlib
from pathlib import Path
from typing import Any, Mapping, Sequence
import struct

import numpy as np

ABI_VERSION = 1
RESTYPE_WIDTH = 31
ATOM_ACT_WIDTH = 384
TARGET_FEAT_WIDTH = 447

_c_float_p = ctypes.POINTER(ctypes.c_float)
_c_int32_p = ctypes.POINTER(ctypes.c_int32)
_c_uint8_p = ctypes.POINTER(ctypes.c_uint8)


class Status(IntEnum):
    OK = 0
    ERR_INVALID_ARG = 1
    ERR_STATE = 2
    ERR_IO = 3
    ERR_BUNDLE = 4
    ERR_CUDA = 5
    ERR_CUBLAS = 6
    ERR_NONFINITE = 7
    ERR_OOM = 8


class Precision(IntEnum):
    FP32 = 0
    TF32 = 1
    FP16_BF16 = 2
    FAST_FP8 = 3
    FP16_PAIR32 = 4


class ProfileMode(IntEnum):
    NATIVE = 0
    REPLACE = 1
    QUERY_ONLY = 2


class MemorySpace(IntEnum):
    HOST = 0
    DEVICE = 1


class Dtype(IntEnum):
    NONE = 0
    F32 = 1
    BF16 = 2


class MsaDrawMode(IntEnum):
    PREFIX = 0
    PASS = 1
    SLOT = 2


class CConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("bundle_dir", ctypes.c_char_p),
        ("device_id", ctypes.c_int32),
        ("precision", ctypes.c_int32),
        ("msa_cap", ctypes.c_int32),
        ("atom_cache_capacity", ctypes.c_int32),
        ("warm_half_weights", ctypes.c_uint8),
        ("warm_cublas", ctypes.c_uint8),
        ("allow_non_af3_family", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 5),
        ("memory_budget_gb", ctypes.c_double),
    ]


class CModelInfo(ctypes.Structure):
    _fields_ = [
        ("pair_channels", ctypes.c_int32),
        ("single_channels", ctypes.c_int32),
        ("msa_channels", ctypes.c_int32),
        ("target_feat_width", ctypes.c_int32),
        ("distogram_bins", ctypes.c_int32),
        ("msa_blocks", ctypes.c_int32),
        ("pairformer_blocks", ctypes.c_int32),
        ("template_blocks", ctypes.c_int32),
        ("template_channels", ctypes.c_int32),
        ("precision", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
        ("compute_capability", ctypes.c_int32),
        ("fp8_enabled", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 3),
        ("weight_device_bytes", ctypes.c_uint64),
    ]


class CGather(ctypes.Structure):
    _fields_ = [
        ("indices", _c_int32_p),
        ("mask", _c_float_p),
    ]


class CTemplatePass(ctypes.Structure):
    _fields_ = [
        ("repeat", ctypes.c_int32),
        ("distogram_bins", ctypes.c_int32),
        ("has_geometry", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 7),
        ("aatype", _c_int32_p),
        ("distogram_bin", _c_int32_p),
        ("pseudo_beta_mask_2d", _c_float_p),
        ("unit_vector", _c_float_p),
        ("backbone_mask_2d", _c_float_p),
    ]


class CCarrier(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("memory_space", ctypes.c_int32),
        ("tokens", ctypes.c_int32),
        ("dense", ctypes.c_int32),
        ("subsets", ctypes.c_int32),
        ("queries", ctypes.c_int32),
        ("keys", ctypes.c_int32),
        ("msa_rows", ctypes.c_int32),
        ("template_total_slots", ctypes.c_int32),
        ("template_pass_count", ctypes.c_int32),
        ("aatype", _c_int32_p),
        ("profile", _c_float_p),
        ("deletion_mean", _c_float_p),
        ("msa_rows_data", _c_int32_p),
        ("deletion_matrix", _c_float_p),
        ("msa_mask", _c_float_p),
        ("residue_index", _c_int32_p),
        ("token_index", _c_int32_p),
        ("asym_id", _c_int32_p),
        ("entity_id", _c_int32_p),
        ("sym_id", _c_int32_p),
        ("seq_mask", _c_float_p),
        ("bond_matrix", _c_float_p),
        ("ref_pos", _c_float_p),
        ("ref_mask", _c_float_p),
        ("ref_element", _c_int32_p),
        ("ref_charge", _c_float_p),
        ("ref_atom_name_chars", _c_int32_p),
        ("ref_space_uid", _c_int32_p),
        ("token_atoms_to_queries", CGather),
        ("queries_to_keys", CGather),
        ("queries_to_token_atoms", CGather),
        ("tokens_to_queries", CGather),
        ("tokens_to_keys", CGather),
        ("template_passes", ctypes.POINTER(CTemplatePass)),
        ("has_atom_content_key", ctypes.c_uint8),
        ("validate_gather_bounds", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 6),
        ("atom_content_key", ctypes.c_uint8 * 32),
        ("stream", ctypes.c_void_p),
    ]


class CSoftSeq(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("memory_space", ctypes.c_int32),
        ("tokens", ctypes.c_int32),
        ("profile_mode", ctypes.c_int32),
        ("pseudo_seq", _c_float_p),
        ("profile_seq", _c_float_p),
        ("design_mask", _c_uint8_p),
    ]


class CRunOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("recycles", ctypes.c_int32),
        ("msa_draw_mode", ctypes.c_int32),
        ("init_memory_space", ctypes.c_int32),
        ("msa_seed", ctypes.c_uint64),
        ("init_prev_pair", _c_float_p),
        ("init_prev_single", _c_float_p),
        ("allow_cuda_graph", ctypes.c_uint8),
        ("check_finite", ctypes.c_uint8),
        ("compute_distogram_even_if_null", ctypes.c_uint8),
        ("preserve_prev_in_device_view", ctypes.c_uint8),
        ("sync_device_outputs", ctypes.c_uint8),
        ("strict_distogram_f32", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 2),
        ("stream", ctypes.c_void_p),
    ]


class COutputs(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("memory_space", ctypes.c_int32),
        ("distogram_logits", _c_float_p),
        ("pair", _c_float_p),
        ("single", _c_float_p),
        ("prev_pair", _c_float_p),
        ("prev_single", _c_float_p),
        ("target_feat", _c_float_p),
    ]


class CRunStats(ctypes.Structure):
    _fields_ = [
        ("passes_run", ctypes.c_int32),
        ("tokens", ctypes.c_int32),
        ("msa_rows_used", ctypes.c_int32),
        ("pair_channels", ctypes.c_int32),
        ("single_channels", ctypes.c_int32),
        ("distogram_bins", ctypes.c_int32),
        ("target_feat_width", ctypes.c_int32),
        ("pair_is_bf16_internal", ctypes.c_uint8),
        ("in_place_recycle", ctypes.c_uint8),
        ("fp8_enabled", ctypes.c_uint8),
        ("mask_all_ones", ctypes.c_uint8),
        ("atom_encoder_cache_hit", ctypes.c_uint8),
        ("cuda_graph_captured", ctypes.c_uint8),
        ("cuda_graph_replayed", ctypes.c_uint8),
        ("soft_seq_active", ctypes.c_uint8),
        ("timing_synchronized", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 7),
        ("atom_encoder_ms", ctypes.c_double),
        ("trunk_ms", ctypes.c_double),
        ("head_and_copy_ms", ctypes.c_double),
        ("total_ms", ctypes.c_double),
    ]


class CDeviceView(ctypes.Structure):
    _fields_ = [
        ("tokens", ctypes.c_int32),
        ("msa_rows_used", ctypes.c_int32),
        ("pair_channels", ctypes.c_int32),
        ("single_channels", ctypes.c_int32),
        ("distogram_bins", ctypes.c_int32),
        ("target_feat_width", ctypes.c_int32),
        ("pair_dtype", ctypes.c_int32),
        ("prev_pair_dtype", ctypes.c_int32),
        ("run_generation", ctypes.c_uint64),
        ("pair", ctypes.c_void_p),
        ("single", ctypes.c_void_p),
        ("prev_pair", ctypes.c_void_p),
        ("prev_single", ctypes.c_void_p),
        ("target_feat", ctypes.c_void_p),
        ("distogram_logits", ctypes.c_void_p),
    ]


def _as_i32(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.int32)


def _as_f32(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float32)


def _f32_ptr(arr: np.ndarray | None):
    return None if arr is None else arr.ctypes.data_as(_c_float_p)


def _i32_ptr(arr: np.ndarray | None):
    return None if arr is None else arr.ctypes.data_as(_c_int32_p)


def _u8_ptr(arr: np.ndarray | None):
    return None if arr is None else arr.ctypes.data_as(_c_uint8_p)


def _decode_index_or_onehot(arr: Any, expected_classes: int, name: str) -> np.ndarray:
    raw = np.asarray(arr)
    if raw.ndim >= 2 and raw.shape[-1] == expected_classes:
        present = raw.any(axis=-1)
        return np.ascontiguousarray(np.where(present, raw.argmax(axis=-1), -1), dtype=np.int32)
    if np.issubdtype(raw.dtype, np.integer):
        return _as_i32(raw)
    raise ValueError(f"{name}: expected integer indices or trailing one-hot width {expected_classes}, got {raw.shape} {raw.dtype}")


def derive_af3_atom_gathers(ref_mask: np.ndarray, queries: int = 32, max_keys: int = 128) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build stock AF3 sequential atom attention gathers matching cpp/featurise/featurise.h:121-154."""
    mask_2d = np.asarray(ref_mask, dtype=np.float32)
    if mask_2d.ndim != 2:
        raise ValueError(f"ref_mask must be 2-D [tokens, dense], got {mask_2d.shape}")
    tokens, dense = mask_2d.shape
    atoms = tokens * dense
    real_atoms = np.flatnonzero(mask_2d.reshape(-1) > 0.0).astype(np.int32)
    atom_count = int(real_atoms.size)
    subsets = max(1, (atom_count + queries - 1) // queries)
    keys = min(max_keys, max(1, atom_count))

    t2q_idx = np.zeros(subsets * queries, dtype=np.int32)
    t2q_msk = np.zeros(subsets * queries, dtype=np.float32)
    t2q_idx[:atom_count] = real_atoms
    t2q_msk[:atom_count] = 1.0

    q2t_idx = np.zeros(atoms, dtype=np.int32)
    q2t_msk = np.zeros(atoms, dtype=np.float32)
    if atom_count:
        q2t_idx[real_atoms] = np.arange(atom_count, dtype=np.int32)
        q2t_msk[real_atoms] = 1.0

    tok_of_q = real_atoms // dense
    tok2q_idx = np.zeros(subsets * queries, dtype=np.int32)
    tok2q_msk = np.zeros(subsets * queries, dtype=np.float32)
    tok2q_idx[:atom_count] = tok_of_q
    tok2q_msk[:atom_count] = 1.0

    q2k_idx = np.zeros(subsets * keys, dtype=np.int32)
    q2k_msk = np.zeros(subsets * keys, dtype=np.float32)
    tok2k_idx = np.zeros(subsets * keys, dtype=np.int32)
    tok2k_msk = np.zeros(subsets * keys, dtype=np.float32)
    last_start = max(0, atom_count - keys)
    for s in range(subsets):
        start_d = min(max(s * queries - (keys - queries) / 2.0, 0.0), float(last_start))
        for k in range(keys):
            qd = start_d + k
            at = s * keys + k
            if 0.0 <= qd < atom_count and qd.is_integer():
                qi = int(qd)
                q2k_idx[at] = qi
                q2k_msk[at] = 1.0
                tok2k_idx[at] = int(tok_of_q[qi])
                tok2k_msk[at] = 1.0

    return {
        "token_atoms_to_queries": (t2q_idx, t2q_msk),
        "queries_to_keys": (q2k_idx, q2k_msk),
        "queries_to_token_atoms": (q2t_idx, q2t_msk),
        "tokens_to_queries": (tok2q_idx, tok2q_msk),
        "tokens_to_keys": (tok2k_idx, tok2k_msk),
    }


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
    bond_matrix: np.ndarray | None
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

    def atom_content_key(self) -> bytes:
        """SHA-256 digest byte-identical to sbp_trunk::computeHostAtomCacheKey."""
        h = hashlib.sha256()
        h.update(struct.pack("<5i", self.tokens, self.dense, self.subsets, self.queries, self.keys))
        for arr in (
            self.ref_pos,
            self.ref_mask,
            self.ref_element,
            self.ref_charge,
            self.ref_atom_name_chars,
            self.ref_space_uid,
            self.token_atoms_to_queries[0],
            self.token_atoms_to_queries[1],
            self.queries_to_keys[0],
            self.queries_to_keys[1],
            self.queries_to_token_atoms[0],
            self.queries_to_token_atoms[1],
            self.tokens_to_queries[0],
            self.tokens_to_queries[1],
            self.tokens_to_keys[0],
            self.tokens_to_keys[1],
        ):
            h.update(memoryview(np.ascontiguousarray(arr)).cast("B"))
        return h.digest()

    def to_ctypes(
        self,
        *,
        include_atom_key: bool = True,
        validate_gather_bounds: bool = True,
        stream: int = 0,
    ) -> tuple[CCarrier, Any]:
        c_passes = (CTemplatePass * len(self.template_passes))()
        for idx, tp in enumerate(self.template_passes):
            c_passes[idx] = CTemplatePass(
                repeat=int(tp.repeat),
                distogram_bins=int(tp.distogram_bins),
                has_geometry=1 if tp.has_geometry else 0,
                aatype=_i32_ptr(tp.aatype),
                distogram_bin=_i32_ptr(tp.distogram_bin),
                pseudo_beta_mask_2d=_f32_ptr(tp.pseudo_beta_mask_2d),
                unit_vector=_f32_ptr(tp.unit_vector),
                backbone_mask_2d=_f32_ptr(tp.backbone_mask_2d),
            )
        key_arr = (ctypes.c_uint8 * 32)()
        if include_atom_key:
            digest = self.atom_content_key()
            for i, b in enumerate(digest):
                key_arr[i] = b
        struct_val = CCarrier(
            struct_size=ctypes.sizeof(CCarrier),
            memory_space=int(MemorySpace.HOST),
            tokens=self.tokens,
            dense=self.dense,
            subsets=self.subsets,
            queries=self.queries,
            keys=self.keys,
            msa_rows=self.msa_rows,
            template_total_slots=self.template_total_slots,
            template_pass_count=len(self.template_passes),
            aatype=_i32_ptr(self.aatype),
            profile=_f32_ptr(self.profile),
            deletion_mean=_f32_ptr(self.deletion_mean),
            msa_rows_data=_i32_ptr(self.msa_rows_data),
            deletion_matrix=_f32_ptr(self.deletion_matrix),
            msa_mask=_f32_ptr(self.msa_mask),
            residue_index=_i32_ptr(self.residue_index),
            token_index=_i32_ptr(self.token_index),
            asym_id=_i32_ptr(self.asym_id),
            entity_id=_i32_ptr(self.entity_id),
            sym_id=_i32_ptr(self.sym_id),
            seq_mask=_f32_ptr(self.seq_mask),
            bond_matrix=_f32_ptr(self.bond_matrix),
            ref_pos=_f32_ptr(self.ref_pos),
            ref_mask=_f32_ptr(self.ref_mask),
            ref_element=_i32_ptr(self.ref_element),
            ref_charge=_f32_ptr(self.ref_charge),
            ref_atom_name_chars=_i32_ptr(self.ref_atom_name_chars),
            ref_space_uid=_i32_ptr(self.ref_space_uid),
            token_atoms_to_queries=CGather(_i32_ptr(self.token_atoms_to_queries[0]), _f32_ptr(self.token_atoms_to_queries[1])),
            queries_to_keys=CGather(_i32_ptr(self.queries_to_keys[0]), _f32_ptr(self.queries_to_keys[1])),
            queries_to_token_atoms=CGather(_i32_ptr(self.queries_to_token_atoms[0]), _f32_ptr(self.queries_to_token_atoms[1])),
            tokens_to_queries=CGather(_i32_ptr(self.tokens_to_queries[0]), _f32_ptr(self.tokens_to_queries[1])),
            tokens_to_keys=CGather(_i32_ptr(self.tokens_to_keys[0]), _f32_ptr(self.tokens_to_keys[1])),
            template_passes=c_passes,
            has_atom_content_key=1 if include_atom_key else 0,
            validate_gather_bounds=1 if validate_gather_bounds else 0,
            atom_content_key=key_arr,
            stream=ctypes.c_void_p(stream) if stream else None,
        )
        return struct_val, (self, c_passes, key_arr)


def pack_af3_batch(
    batch: Mapping[str, Any],
    *,
    gathers: Mapping[str, tuple[Any, Any]] | None = None,
    derive_gathers: bool = False,
    msa_rows_limit: int = 1024,
    compact_query_only_msa: bool = False,
    collapse_blank_templates: bool = True,
    always_include_bond_matrix: bool = False,
    queries: int = 32,
    keys: int | None = None,
) -> PackedCarrier:
    """Pack a stock AF3 numeric feature mapping into contiguous C-ABI buffers.

    When `gathers` is omitted and `derive_gathers=True`, sequential AF3 atom
    attention gathers are built from `ref_mask` (matching cpp/featurise).
    For strict parity checks against an official JAX AF3 `feat_batch`, supply
    the five `(gather_idxs, gather_mask)` pairs via `gathers`.
    """
    aatype = _as_i32(batch["aatype"]).reshape(-1)
    tokens = int(aatype.shape[0])
    profile = _as_f32(batch["profile"]).reshape(tokens, RESTYPE_WIDTH)
    deletion_mean = _as_f32(batch["deletion_mean"]).reshape(tokens)

    msa_all = _as_i32(batch["msa"])
    del_all = _as_f32(batch["deletion_matrix"])
    msk_all = _as_f32(batch["msa_mask"])
    if compact_query_only_msa:
        active = np.flatnonzero(msk_all.astype(bool).any(axis=1))
        if not np.array_equal(active, np.array([0, 1])):
            raise ValueError(f"compact_query_only_msa expects active rows [0, 1], got {active.tolist()}")
        for name, arr in (("msa", msa_all), ("msa_mask", msk_all), ("deletion_matrix", del_all)):
            if not np.array_equal(arr[0], arr[1]):
                raise ValueError(f"compact_query_only_msa requires identical rows 0 and 1 for {name}")
        keep = 2
    else:
        keep = min(int(msa_all.shape[0]), int(msa_rows_limit))
    if keep < 1:
        raise ValueError("MSA must contain at least one row")
    msa_rows_data = _as_i32(msa_all[:keep]).reshape(keep, tokens)
    deletion_matrix = _as_f32(del_all[:keep]).reshape(keep, tokens)
    msa_mask = _as_f32(msk_all[:keep]).reshape(keep, tokens)

    residue_index = _as_i32(batch["residue_index"]).reshape(tokens)
    token_index = _as_i32(batch["token_index"]).reshape(tokens)
    asym_id = _as_i32(batch["asym_id"]).reshape(tokens)
    entity_id = _as_i32(batch["entity_id"]).reshape(tokens)
    sym_id = _as_i32(batch["sym_id"]).reshape(tokens)
    seq_mask = _as_f32(batch["seq_mask"]).reshape(tokens)

    bond_matrix = None
    if "token_bonds" in batch and batch["token_bonds"] is not None:
        raw_bonds = _as_f32(batch["token_bonds"]).reshape(tokens, tokens)
        if always_include_bond_matrix or np.any(raw_bonds != 0.0):
            bond_matrix = raw_bonds
    elif always_include_bond_matrix:
        bond_matrix = np.zeros((tokens, tokens), dtype=np.float32)

    ref_mask_2d = _as_f32(batch["ref_mask"])
    if ref_mask_2d.shape[0] != tokens:
        raise ValueError(f"ref_mask leading dim {ref_mask_2d.shape[0]} != tokens {tokens}")
    dense = int(ref_mask_2d.shape[1])
    ref_pos = _as_f32(batch["ref_pos"]).reshape(tokens, dense, 3)
    ref_mask = _as_f32(ref_mask_2d).reshape(tokens, dense)
    ref_element = _decode_index_or_onehot(batch["ref_element"], 128, "ref_element").reshape(tokens, dense)
    ref_charge = _as_f32(batch["ref_charge"]).reshape(tokens, dense)
    ref_atom_name_chars = _decode_index_or_onehot(
        batch["ref_atom_name_chars"], 64, "ref_atom_name_chars"
    ).reshape(tokens, dense, 4)
    ref_space_uid = _as_i32(batch["ref_space_uid"]).reshape(tokens, dense)

    if gathers is None:
        if not derive_gathers:
            raise ValueError("Provide explicit AF3 `gathers` or opt into `derive_gathers=True`")
        gmap = derive_af3_atom_gathers(ref_mask, queries=queries, max_keys=128 if keys is None else keys)
    else:
        gmap = {
            k: (_as_i32(gathers[k][0]).reshape(-1), _as_f32(gathers[k][1]).reshape(-1))
            for k in (
                "token_atoms_to_queries",
                "queries_to_keys",
                "queries_to_token_atoms",
                "tokens_to_queries",
                "tokens_to_keys",
            )
        }
    q_rows = int(gmap["token_atoms_to_queries"][0].size)
    if q_rows % queries != 0:
        raise ValueError(f"token_atoms_to_queries length {q_rows} is not divisible by queries={queries}")
    subsets = q_rows // queries
    k_rows = int(gmap["queries_to_keys"][0].size)
    if k_rows % subsets != 0:
        raise ValueError(f"queries_to_keys length {k_rows} is not divisible by subsets={subsets}")
    resolved_keys = k_rows // subsets

    tmpl_aa = _as_i32(batch["template_aatype"])
    if tmpl_aa.ndim != 2 or tmpl_aa.shape[1] != tokens:
        raise ValueError(f"template_aatype must have shape [slots, {tokens}], got {tmpl_aa.shape}")
    total_slots = int(tmpl_aa.shape[0])
    if "template_atom_mask" in batch and np.asarray(batch["template_atom_mask"]).any():
        raise ValueError("pack_af3_batch only handles blank template slots directly; pass PackedTemplatePass with geometry for real templates")
    if collapse_blank_templates and np.all(tmpl_aa == tmpl_aa[:1]):
        tpasses = (PackedTemplatePass(repeat=total_slots, aatype=_as_i32(tmpl_aa[0])),)
    else:
        tpasses = tuple(PackedTemplatePass(repeat=1, aatype=_as_i32(tmpl_aa[i])) for i in range(total_slots))

    return PackedCarrier(
        tokens=tokens,
        dense=dense,
        subsets=subsets,
        queries=queries,
        keys=resolved_keys,
        msa_rows=keep,
        template_total_slots=total_slots,
        aatype=aatype,
        profile=profile,
        deletion_mean=deletion_mean,
        msa_rows_data=msa_rows_data,
        deletion_matrix=deletion_matrix,
        msa_mask=msa_mask,
        residue_index=residue_index,
        token_index=token_index,
        asym_id=asym_id,
        entity_id=entity_id,
        sym_id=sym_id,
        seq_mask=seq_mask,
        bond_matrix=bond_matrix,
        ref_pos=ref_pos,
        ref_mask=ref_mask,
        ref_element=ref_element,
        ref_charge=ref_charge,
        ref_atom_name_chars=ref_atom_name_chars,
        ref_space_uid=ref_space_uid,
        token_atoms_to_queries=gmap["token_atoms_to_queries"],
        queries_to_keys=gmap["queries_to_keys"],
        queries_to_token_atoms=gmap["queries_to_token_atoms"],
        tokens_to_queries=gmap["tokens_to_queries"],
        tokens_to_keys=gmap["tokens_to_keys"],
        template_passes=tpasses,
    )


def build_soft_sequence(
    tokens: int,
    design_tokens: Sequence[int] | np.ndarray,
    pseudo_20: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Scatter [L_design, 20] relaxed amino-acid weights into ([tokens, 31], [tokens] uint8)."""
    indices = np.asarray(design_tokens, dtype=np.int64).reshape(-1)
    values = np.ascontiguousarray(pseudo_20, dtype=np.float32)
    if values.shape != (indices.size, 20):
        raise ValueError(f"pseudo_20 shape {values.shape} does not match ({indices.size}, 20)")
    if indices.size and (indices.min() < 0 or indices.max() >= tokens):
        raise ValueError("design_tokens index out of range")
    if np.unique(indices).size != indices.size:
        raise ValueError("design_tokens contains duplicate entries")
    pseudo_full = np.zeros((tokens, RESTYPE_WIDTH), dtype=np.float32)
    design_mask = np.zeros(tokens, dtype=np.uint8)
    pseudo_full[indices, :20] = values
    design_mask[indices] = 1
    return pseudo_full, design_mask


def _bind_library(path: str | Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.sbp_trunk_abi_version.argtypes = []
    lib.sbp_trunk_abi_version.restype = ctypes.c_uint32
    lib.sbp_trunk_last_error.argtypes = []
    lib.sbp_trunk_last_error.restype = ctypes.c_char_p
    lib.sbp_trunk_create.argtypes = [ctypes.POINTER(CConfig), ctypes.POINTER(ctypes.c_void_p)]
    lib.sbp_trunk_create.restype = ctypes.c_int32
    lib.sbp_trunk_destroy.argtypes = [ctypes.c_void_p]
    lib.sbp_trunk_destroy.restype = None
    lib.sbp_trunk_model_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(CModelInfo)]
    lib.sbp_trunk_model_info.restype = ctypes.c_int32
    lib.sbp_trunk_set_carrier.argtypes = [ctypes.c_void_p, ctypes.POINTER(CCarrier)]
    lib.sbp_trunk_set_carrier.restype = ctypes.c_int32
    lib.sbp_trunk_load_carrier_dir.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
    lib.sbp_trunk_load_carrier_dir.restype = ctypes.c_int32
    lib.sbp_trunk_run.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(CSoftSeq),
        ctypes.POINTER(CRunOptions),
        ctypes.POINTER(COutputs),
        ctypes.POINTER(CRunStats),
    ]
    lib.sbp_trunk_run.restype = ctypes.c_int32
    lib.sbp_trunk_last_device_view.argtypes = [ctypes.c_void_p, ctypes.POINTER(CDeviceView)]
    lib.sbp_trunk_last_device_view.restype = ctypes.c_int32
    lib.sbp_trunk_distogram_from_pair.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint8,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.sbp_trunk_distogram_from_pair.restype = ctypes.c_int32
    for name in ("sbp_trunk_invalidate_atom_cache", "sbp_trunk_invalidate_graph", "sbp_trunk_release_scratch"):
        fn = getattr(lib, name)
        fn.argtypes = [ctypes.c_void_p]
        fn.restype = ctypes.c_int32
    return lib


class TrunkForwardEngine:
    """Resident native CUDA AF3 trunk-only forward wrapper."""

    def __init__(
        self,
        library_path: str | Path,
        bundle_dir: str | Path,
        *,
        precision: Precision = Precision.FP16_BF16,
        device_id: int = -1,
        msa_cap: int = 1024,
        atom_cache_capacity: int = 8,
        warm_half_weights: bool = True,
        warm_cublas: bool = True,
        memory_budget_gb: float = 0.0,
    ) -> None:
        self._lib = _bind_library(library_path)
        ver = int(self._lib.sbp_trunk_abi_version())
        if ver != ABI_VERSION:
            raise RuntimeError(f"ABI version mismatch: library={ver}, wrapper={ABI_VERSION}")
        self._handle = ctypes.c_void_p()
        self._active_tokens = 0
        encoded = str(Path(bundle_dir)).encode("utf-8")
        cfg = CConfig(
            struct_size=ctypes.sizeof(CConfig),
            bundle_dir=encoded,
            device_id=int(device_id),
            precision=int(precision),
            msa_cap=int(msa_cap),
            atom_cache_capacity=int(atom_cache_capacity),
            warm_half_weights=1 if warm_half_weights else 0,
            warm_cublas=1 if warm_cublas else 0,
            allow_non_af3_family=0,
            memory_budget_gb=float(memory_budget_gb),
        )
        self._check(self._lib.sbp_trunk_create(ctypes.byref(cfg), ctypes.byref(self._handle)))
        info = CModelInfo()
        self._check(self._lib.sbp_trunk_model_info(self._handle, ctypes.byref(info)))
        self.info = {field: getattr(info, field) for field, _ in CModelInfo._fields_ if field != "reserved"}

    def _check(self, code: int) -> None:
        if code != Status.OK:
            raw = self._lib.sbp_trunk_last_error()
            msg = raw.decode("utf-8", errors="replace") if raw else f"status {code}"
            raise RuntimeError(f"sbp_trunk error {code}: {msg}")

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.sbp_trunk_destroy(self._handle)
            self._handle = ctypes.c_void_p()
            self._active_tokens = 0

    def __enter__(self) -> TrunkForwardEngine:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def set_carrier(
        self,
        carrier: PackedCarrier,
        *,
        include_atom_key: bool = True,
        validate_gather_bounds: bool = True,
        stream: int = 0,
    ) -> None:
        c_carrier, keepalive = carrier.to_ctypes(
            include_atom_key=include_atom_key,
            validate_gather_bounds=validate_gather_bounds,
            stream=stream,
        )
        try:
            self._check(self._lib.sbp_trunk_set_carrier(self._handle, ctypes.byref(c_carrier)))
        finally:
            del keepalive
        self._active_tokens = carrier.tokens

    def load_carrier_dir(self, model_dir: str | Path, *, tokens: int | None = None, msa_cap_override: int = 0) -> None:
        path = Path(model_dir)
        if tokens is None:
            for line in (path / "model.idx").read_text().splitlines():
                parts = line.split()
                if len(parts) >= 3 and parts[0] == "m" and parts[1] == "batch.tokens":
                    tokens = int(float(parts[2]))
                    break
            if tokens is None:
                raise ValueError(f"batch.tokens missing in {path / 'model.idx'}")
        self._check(self._lib.sbp_trunk_load_carrier_dir(self._handle, str(path).encode("utf-8"), int(msa_cap_override)))
        self._active_tokens = int(tokens)

    def run(
        self,
        *,
        pseudo_seq: np.ndarray | None = None,
        design_mask: np.ndarray | None = None,
        profile_seq: np.ndarray | None = None,
        profile_mode: ProfileMode = ProfileMode.QUERY_ONLY,
        recycles: int = 10,
        msa_draw_mode: MsaDrawMode = MsaDrawMode.PREFIX,
        msa_seed: int = 42,
        init_prev_pair: np.ndarray | None = None,
        init_prev_single: np.ndarray | None = None,
        allow_cuda_graph: bool = True,
        check_finite: bool = True,
        strict_distogram_f32: bool = True,
        return_distogram: bool = True,
        return_pair: bool = False,
        return_single: bool = False,
        return_prev: bool = False,
        return_target_feat: bool = False,
        preserve_prev_in_device_view: bool = False,
        stream: int = 0,
    ) -> dict[str, Any]:
        n = self._active_tokens
        if n <= 0:
            raise RuntimeError("No carrier loaded")
        c_dim = int(self.info["pair_channels"])
        cs_dim = int(self.info["single_channels"])
        f_dim = int(self.info["target_feat_width"])
        bins = int(self.info["distogram_bins"])

        soft_ref = None
        keep: list[Any] = []
        if pseudo_seq is not None:
            if design_mask is None:
                raise ValueError("design_mask is required when pseudo_seq is supplied")
            ps = _as_f32(pseudo_seq)
            dm = np.ascontiguousarray(design_mask, dtype=np.uint8)
            if ps.shape != (n, RESTYPE_WIDTH) or dm.shape != (n,):
                raise ValueError(f"Expected pseudo_seq ({n}, {RESTYPE_WIDTH}) and design_mask ({n},)")
            pr = None
            if profile_seq is not None:
                pr = _as_f32(profile_seq)
                if pr.shape != (n, RESTYPE_WIDTH):
                    raise ValueError(f"Expected profile_seq ({n}, {RESTYPE_WIDTH})")
            keep.extend([ps, dm, pr])
            c_soft = CSoftSeq(
                struct_size=ctypes.sizeof(CSoftSeq),
                memory_space=int(MemorySpace.HOST),
                tokens=n,
                profile_mode=int(profile_mode),
                pseudo_seq=_f32_ptr(ps),
                profile_seq=_f32_ptr(pr),
                design_mask=_u8_ptr(dm),
            )
            soft_ref = ctypes.byref(c_soft)
            keep.append(c_soft)

        ip_pair = None
        if init_prev_pair is not None:
            ip_pair = _as_f32(init_prev_pair)
            if ip_pair.shape != (n, n, c_dim):
                raise ValueError(f"Expected init_prev_pair ({n}, {n}, {c_dim})")
            keep.append(ip_pair)
        ip_single = None
        if init_prev_single is not None:
            ip_single = _as_f32(init_prev_single)
            if ip_single.shape != (n, cs_dim):
                raise ValueError(f"Expected init_prev_single ({n}, {cs_dim})")
            keep.append(ip_single)

        c_opts = CRunOptions(
            struct_size=ctypes.sizeof(CRunOptions),
            recycles=int(recycles),
            msa_draw_mode=int(msa_draw_mode),
            init_memory_space=int(MemorySpace.HOST),
            msa_seed=int(msa_seed),
            init_prev_pair=_f32_ptr(ip_pair),
            init_prev_single=_f32_ptr(ip_single),
            allow_cuda_graph=1 if allow_cuda_graph else 0,
            check_finite=1 if check_finite else 0,
            compute_distogram_even_if_null=0,
            preserve_prev_in_device_view=1 if preserve_prev_in_device_view else 0,
            sync_device_outputs=0,
            strict_distogram_f32=1 if strict_distogram_f32 else 0,
            stream=ctypes.c_void_p(stream) if stream else None,
        )

        result: dict[str, Any] = {}
        disto = np.empty((n, n, bins), dtype=np.float32) if return_distogram else None
        pair = np.empty((n, n, c_dim), dtype=np.float32) if return_pair else None
        single = np.empty((n, cs_dim), dtype=np.float32) if return_single else None
        prev_pair = np.empty((n, n, c_dim), dtype=np.float32) if return_prev else None
        prev_single = np.empty((n, cs_dim), dtype=np.float32) if return_prev else None
        target_feat = np.empty((n, f_dim), dtype=np.float32) if return_target_feat else None
        c_out = COutputs(
            struct_size=ctypes.sizeof(COutputs),
            memory_space=int(MemorySpace.HOST),
            distogram_logits=_f32_ptr(disto),
            pair=_f32_ptr(pair),
            single=_f32_ptr(single),
            prev_pair=_f32_ptr(prev_pair),
            prev_single=_f32_ptr(prev_single),
            target_feat=_f32_ptr(target_feat),
        )
        c_stats = CRunStats()
        self._check(self._lib.sbp_trunk_run(self._handle, soft_ref, ctypes.byref(c_opts), ctypes.byref(c_out), ctypes.byref(c_stats)))
        if disto is not None:
            result["distogram_logits"] = disto
        if pair is not None:
            result["pair"] = pair
        if single is not None:
            result["single"] = single
        if prev_pair is not None:
            result["prev_pair"] = prev_pair
            result["prev_single"] = prev_single
        if target_feat is not None:
            result["target_feat"] = target_feat
        result["stats"] = {field: getattr(c_stats, field) for field, _ in CRunStats._fields_ if field != "reserved"}
        return result

    def last_device_view(self) -> dict[str, Any]:
        view = CDeviceView()
        self._check(self._lib.sbp_trunk_last_device_view(self._handle, ctypes.byref(view)))
        return {field: getattr(view, field) for field, _ in CDeviceView._fields_}

    def distogram_from_pair(self, pair_f32: np.ndarray, *, strict_f32: bool = True, stream: int = 0) -> np.ndarray:
        arr = _as_f32(pair_f32)
        c_dim = int(self.info["pair_channels"])
        bins = int(self.info["distogram_bins"])
        if arr.ndim != 3 or arr.shape[0] != arr.shape[1] or arr.shape[2] != c_dim:
            raise ValueError(f"Expected pair_f32 [N, N, {c_dim}], got {arr.shape}")
        n = int(arr.shape[0])
        out = np.empty((n, n, bins), dtype=np.float32)
        self._check(
            self._lib.sbp_trunk_distogram_from_pair(
                self._handle,
                arr.ctypes.data_as(ctypes.c_void_p),
                n,
                int(MemorySpace.HOST),
                1 if strict_f32 else 0,
                ctypes.c_void_p(stream) if stream else None,
                out.ctypes.data_as(ctypes.c_void_p),
            )
        )
        return out

    def invalidate_atom_cache(self) -> None:
        self._check(self._lib.sbp_trunk_invalidate_atom_cache(self._handle))

    def invalidate_graph(self) -> None:
        self._check(self._lib.sbp_trunk_invalidate_graph(self._handle))

    def release_scratch(self) -> None:
        self._check(self._lib.sbp_trunk_release_scratch(self._handle))
