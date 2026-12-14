"""Unified pure-numeric JAX PyTree packing/unpacking & pre-trace validation.

Shared pure-numeric PyTree interface for the AF3 adapter and backward passes.

Architectural invariants:
1. ``contracts.py`` stays pure Python stdlib (zero JAX import).
2. Every JAX-registered numeric PyTree container in this module has
   ``meta_fields = ()``: ONLY numeric array leaves enter ``jax.jit`` / ``jax.vjp``
   / ``jax.jvp`` traces.
3. Dynamic per-step provenance digests (``atom_map_digest``, ``identity_digest``,
   ``seq_digest``, ``decision_digest``, ``topology_digest``, ``model_digest``,
   ``weights_digest``, ``diff_declaration``) live strictly in host-side ``*Meta``
   records and are NEVER placed in JAX static fields or Tier 1b compile keys.
4. ``ForwardOutputNumeric`` captures ALL differentiable leaves visible to Loss
   (``distogram.{logits,probs,contact_probs}`` plus every inexact array leaf in
   ``aux_outputs``) so Two-Pass VJP never drops auxiliary cotangents (r1a #3).
"""

from __future__ import annotations

import dataclasses
from types import MappingProxyType
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from hallucination_lab.contracts import (
    AF3AtomFeatures,
    AF3BondArrays,
    AF3TemplateArrays,
    AtomicFeatureMode,
    BoolArray,
    DesignSpace,
    DesignVars,
    DiffDeclaration,
    DistogramOutput,
    FloatArray,
    GatherInfoArrays,
    ModelIdentityFeatures,
    MsaSamplingMode,
    RecycleGradMode,
    SCHEMA_VERSION,
    SeqRepMode,
    SeqRepresentation,
    StateForwardOutput,
    StateId,
    StateSeqBinding,
    StateStepFeatures,
    StepAtomMap,
    VarId,
    validate_aa_bias_shapes,
    validate_allowed_aa_mask_shapes,
)


# ---------------------------------------------------------------------------
# Dtype & PyTree leaf helpers
# ---------------------------------------------------------------------------

def dtype_from_name(name: str) -> jnp.dtype:
    """Resolve canonical PrecisionPolicy dtype string into a JAX dtype."""
    if name == "float32":
        return jnp.float32
    if name == "bfloat16":
        return jnp.bfloat16
    if name == "float64":
        if not jax.config.jax_enable_x64:
            raise ValueError(
                "PrecisionPolicy requested 'float64' but jax_enable_x64 is False. "
                "Enable JAX x64 (JAX_ENABLE_X64=1) before running float64 paths."
            )
        return jnp.float64
    if name == "int32":
        return jnp.int32
    if name == "bool":
        return jnp.bool_
    raise ValueError(f"Unsupported dtype name: {name!r}.")


def _is_tracer(x: Any) -> bool:
    return isinstance(x, jax.core.Tracer)


def _is_inexact_array(x: Any) -> bool:
    """Return True iff ``x`` is a floating/complex array or JAX tracer leaf."""
    if isinstance(x, (jax.Array, jax.core.Tracer, np.ndarray, np.generic)):
        dtype = getattr(x, "dtype", None)
        if dtype is None:
            return False
        return bool(jnp.issubdtype(dtype, jnp.inexact))
    return False


def _to_jax_flattenable(obj: Any) -> Any:
    """Convert MappingProxyType containers to plain dicts for JAX tree flattening."""
    if isinstance(obj, MappingProxyType):
        return {k: _to_jax_flattenable(v) for k, v in obj.items()}
    if isinstance(obj, dict):
        return {k: _to_jax_flattenable(v) for k, v in obj.items()}
    if isinstance(obj, tuple) and type(obj) is tuple:
        return tuple(_to_jax_flattenable(v) for v in obj)
    if isinstance(obj, list):
        return [_to_jax_flattenable(v) for v in obj]
    return obj


def zeros_like_pytree(tree: Any) -> Any:
    """Create a zero-filled PyTree matching ``tree`` leaf shapes and dtypes."""
    return jax.tree_util.tree_map(jnp.zeros_like, tree)


def add_pytrees(a: Any, b: Any) -> Any:
    """Elementwise sum of two identically structured numeric PyTrees."""
    return jax.tree_util.tree_map(lambda x, y: x + y, a, b)


def is_pytree_finite(tree: Any) -> jax.Array:
    """Return scalar bool JAX array indicating all leaves in ``tree`` are finite."""
    leaves = jax.tree_util.tree_leaves(tree)
    if not leaves:
        return jnp.asarray(True, dtype=jnp.bool_)
    flags = [jnp.all(jnp.isfinite(jnp.asarray(leaf))) for leaf in leaves]
    out = flags[0]
    for flag in flags[1:]:
        out = out & flag
    return out


# ---------------------------------------------------------------------------
# Pre-trace validation & normalization
# ---------------------------------------------------------------------------

def validate_design_vars(
    design_vars: DesignVars,
    design_space: DesignSpace,
    expected_dtype: jnp.dtype | None = None,
) -> dict[VarId, jax.Array]:
    """Validate keys, shapes ``(L_v, 20)``, and floating dtype of ``design_vars``."""
    expected_keys = set(design_space.vars.keys())
    actual_keys = set(design_vars.keys())
    if actual_keys != expected_keys:
        raise ValueError(
            f"design_vars keys mismatch: got {sorted(actual_keys)}, expected {sorted(expected_keys)}."
        )
    out: dict[VarId, jax.Array] = {}
    for var_id in sorted(design_space.vars):
        arr = jnp.asarray(design_vars[var_id])
        expected_shape = (design_space.vars[var_id], 20)
        if tuple(arr.shape) != expected_shape:
            raise ValueError(
                f"design_vars[{var_id!r}] must have shape {expected_shape}, got {tuple(arr.shape)}."
            )
        if not jnp.issubdtype(arr.dtype, jnp.floating):
            raise ValueError(
                f"design_vars[{var_id!r}] must have floating dtype, got {arr.dtype}."
            )
        if expected_dtype is not None and arr.dtype != expected_dtype:
            raise ValueError(
                f"design_vars[{var_id!r}] dtype mismatch: got {arr.dtype}, expected {expected_dtype}."
            )
        out[var_id] = arr
    return out


def normalize_aa_bias(
    aa_bias: FloatArray | Mapping[VarId, FloatArray] | None,
    design_space: DesignSpace,
    dtype: jnp.dtype,
) -> dict[VarId, jax.Array] | None:
    """Validate and normalize global ``(20,)`` or per-var ``(L_v, 20)`` bias pre-trace.

    Explicitly forbids implicit broadcasting of bare ``(L, 20)`` or malformed
    shapes. Returns ``None`` if ``aa_bias is None``, else a canonical
    ``dict[VarId, jax.Array[(L_v, 20)]]`` in ``dtype`` covering every ``VarId``
    in ``design_space`` (unmentioned vars receive exact zeros).
    """
    if aa_bias is None:
        return None
    validate_aa_bias_shapes(aa_bias, design_space)
    normalized: dict[VarId, jax.Array] = {}
    if isinstance(aa_bias, Mapping):
        for var_id in sorted(design_space.vars):
            length = design_space.vars[var_id]
            if var_id in aa_bias:
                raw = jnp.asarray(aa_bias[var_id])
                if not jnp.issubdtype(raw.dtype, jnp.floating) and not jnp.issubdtype(raw.dtype, jnp.integer):
                    raise ValueError(
                        f"aa_bias[{var_id!r}] must be numeric, got dtype {raw.dtype}."
                    )
                arr = raw.astype(dtype)
                if not _is_tracer(arr) and not bool(jnp.all(jnp.isfinite(arr))):
                    raise ValueError(f"aa_bias[{var_id!r}] contains non-finite values.")
                normalized[var_id] = arr
            else:
                normalized[var_id] = jnp.zeros((length, 20), dtype=dtype)
        return normalized

    raw_global = jnp.asarray(aa_bias)
    if not jnp.issubdtype(raw_global.dtype, jnp.floating) and not jnp.issubdtype(raw_global.dtype, jnp.integer):
        raise ValueError(f"Global aa_bias must be numeric, got dtype {raw_global.dtype}.")
    global_arr = raw_global.astype(dtype)
    if not _is_tracer(global_arr) and not bool(jnp.all(jnp.isfinite(global_arr))):
        raise ValueError("Global aa_bias contains non-finite values.")
    for var_id in sorted(design_space.vars):
        length = design_space.vars[var_id]
        normalized[var_id] = jnp.broadcast_to(global_arr[None, :], (length, 20))
    return normalized


def normalize_allowed_aa_mask(
    allowed_aa_mask: Mapping[VarId, BoolArray] | None,
    design_space: DesignSpace,
) -> dict[VarId, jax.Array] | None:
    """Validate and normalize per-var ``allowed_aa_mask`` ``(L_v, 20)`` bool arrays."""
    if allowed_aa_mask is None:
        return None
    validate_allowed_aa_mask_shapes(allowed_aa_mask, design_space)
    normalized: dict[VarId, jax.Array] = {}
    for var_id in sorted(design_space.vars):
        length = design_space.vars[var_id]
        if var_id in allowed_aa_mask:
            raw = jnp.asarray(allowed_aa_mask[var_id])
            if raw.dtype != jnp.bool_:
                raise ValueError(
                    f"allowed_aa_mask[{var_id!r}] must have bool dtype, got {raw.dtype}."
                )
            if not _is_tracer(raw) and not bool(jnp.all(jnp.any(raw, axis=-1))):
                raise ValueError(
                    f"allowed_aa_mask[{var_id!r}] has at least one position with zero allowed AAs."
                )
            normalized[var_id] = raw
        else:
            normalized[var_id] = jnp.ones((length, 20), dtype=jnp.bool_)
    return normalized


# ---------------------------------------------------------------------------
# Pure-numeric registered JAX PyTrees (meta_fields=() everywhere!)
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class GatherInfoNumeric:
    gather_idxs: Any
    gather_mask: Any
    input_shape: Any


jax.tree_util.register_dataclass(
    GatherInfoNumeric,
    data_fields=["gather_idxs", "gather_mask", "input_shape"],
    meta_fields=[],
)


def pack_gather_info(g: GatherInfoArrays) -> GatherInfoNumeric:
    return GatherInfoNumeric(
        gather_idxs=jnp.asarray(g.gather_idxs),
        gather_mask=jnp.asarray(g.gather_mask),
        input_shape=jnp.asarray(g.input_shape),
    )


def unpack_gather_info(n: GatherInfoNumeric) -> GatherInfoArrays:
    return GatherInfoArrays(
        gather_idxs=n.gather_idxs,
        gather_mask=n.gather_mask,
        input_shape=n.input_shape,
    )


@dataclasses.dataclass(frozen=True)
class AtomFeaturesNumeric:
    ref_pos: Any
    ref_mask: Any
    ref_element: Any
    ref_charge: Any
    ref_atom_name_chars: Any
    ref_space_uid: Any
    pred_dense_atom_mask: Any
    token_atoms_to_queries: GatherInfoNumeric
    tokens_to_queries: GatherInfoNumeric
    tokens_to_keys: GatherInfoNumeric
    queries_to_keys: GatherInfoNumeric
    queries_to_token_atoms: GatherInfoNumeric


jax.tree_util.register_dataclass(
    AtomFeaturesNumeric,
    data_fields=[f.name for f in dataclasses.fields(AtomFeaturesNumeric)],
    meta_fields=[],
)


def pack_atom_features(atom_map: StepAtomMap) -> AtomFeaturesNumeric:
    af = atom_map.af3_atom_features
    return AtomFeaturesNumeric(
        ref_pos=jnp.asarray(af.ref_pos),
        ref_mask=jnp.asarray(af.ref_mask),
        ref_element=jnp.asarray(af.ref_element),
        ref_charge=jnp.asarray(af.ref_charge),
        ref_atom_name_chars=jnp.asarray(af.ref_atom_name_chars),
        ref_space_uid=jnp.asarray(af.ref_space_uid),
        pred_dense_atom_mask=jnp.asarray(af.pred_dense_atom_mask),
        token_atoms_to_queries=pack_gather_info(af.token_atoms_to_queries),
        tokens_to_queries=pack_gather_info(af.tokens_to_queries),
        tokens_to_keys=pack_gather_info(af.tokens_to_keys),
        queries_to_keys=pack_gather_info(af.queries_to_keys),
        queries_to_token_atoms=pack_gather_info(af.queries_to_token_atoms),
    )


@dataclasses.dataclass(frozen=True)
class IdentityNumeric:
    asym_id: Any
    entity_id: Any
    sym_id: Any


jax.tree_util.register_dataclass(
    IdentityNumeric,
    data_fields=["asym_id", "entity_id", "sym_id"],
    meta_fields=[],
)


def pack_identity(identity: ModelIdentityFeatures) -> IdentityNumeric:
    return IdentityNumeric(
        asym_id=jnp.asarray(identity.asym_id),
        entity_id=jnp.asarray(identity.entity_id),
        sym_id=jnp.asarray(identity.sym_id),
    )


# --- StateStepFeatures: Differentiable + Non-Diff Aux + Host Meta ---

@dataclasses.dataclass(frozen=True)
class StepFeaturesDiff:
    """All continuous differentiable input tensors of ``StateStepFeatures``."""

    aatype_feat: Any       # Float[(token_bucket, 31)]
    msa_query_seq_32: Any  # Float[(token_bucket, 32)]
    profile: Any           # Float[(token_bucket, 31)]


jax.tree_util.register_dataclass(
    StepFeaturesDiff,
    data_fields=["aatype_feat", "msa_query_seq_32", "profile"],
    meta_fields=[],
)


@dataclasses.dataclass(frozen=True)
class StepFeaturesAux:
    """All discrete/static numeric tensors of ``StateStepFeatures`` (non-diff)."""

    residue_index: Any
    token_index: Any
    token_mask: Any
    editable_token_mask: Any
    msa_static_rows: Any
    msa_mask: Any
    deletion_matrix: Any
    is_query_cell: Any
    deletion_mean: Any
    num_alignments: Any
    template_aatype: Any
    template_atom_positions: Any
    template_atom_mask: Any
    tokens_to_polymer_ligand_bonds: GatherInfoNumeric
    tokens_to_ligand_ligand_bonds: GatherInfoNumeric


jax.tree_util.register_dataclass(
    StepFeaturesAux,
    data_fields=[f.name for f in dataclasses.fields(StepFeaturesAux)],
    meta_fields=[],
)


@dataclasses.dataclass(frozen=True, kw_only=True)
class StepFeaturesMeta:
    """Host-only metadata for ``StateStepFeatures`` (NEVER passed as JIT static digests)."""

    state_id: StateId
    num_tokens: int
    token_bucket: int
    topology_digest: str
    atom_map_digest: str
    identity_digest: str
    atomic_feature_mode: AtomicFeatureMode
    seq_rep_mode: SeqRepMode
    msa_query_grad: bool
    profile_grad: bool
    msa_sampling: MsaSamplingMode = "af3"
    msa_selection_digest: str | None = None
    diff_declaration: DiffDeclaration
    version: int = SCHEMA_VERSION


def pack_step_features(
    feats: StateStepFeatures,
) -> tuple[StepFeaturesDiff, StepFeaturesAux, StepFeaturesMeta]:
    """Split ``StateStepFeatures`` into differentiable PyTree, non-diff PyTree, and host meta."""
    diff = StepFeaturesDiff(
        aatype_feat=jnp.asarray(feats.aatype_feat),
        msa_query_seq_32=jnp.asarray(feats.msa_query_seq_32),
        profile=jnp.asarray(feats.profile),
    )
    aux = StepFeaturesAux(
        residue_index=jnp.asarray(feats.residue_index),
        token_index=jnp.asarray(feats.token_index),
        token_mask=jnp.asarray(feats.token_mask),
        editable_token_mask=jnp.asarray(feats.editable_token_mask),
        msa_static_rows=jnp.asarray(feats.msa_static_rows),
        msa_mask=jnp.asarray(feats.msa_mask),
        deletion_matrix=jnp.asarray(feats.deletion_matrix),
        is_query_cell=jnp.asarray(feats.is_query_cell),
        deletion_mean=jnp.asarray(feats.deletion_mean),
        num_alignments=jnp.asarray(feats.num_alignments),
        template_aatype=jnp.asarray(feats.templates.aatype),
        template_atom_positions=jnp.asarray(feats.templates.atom_positions),
        template_atom_mask=jnp.asarray(feats.templates.atom_mask),
        tokens_to_polymer_ligand_bonds=pack_gather_info(
            feats.bonds.tokens_to_polymer_ligand_bonds
        ),
        tokens_to_ligand_ligand_bonds=pack_gather_info(
            feats.bonds.tokens_to_ligand_ligand_bonds
        ),
    )
    meta = StepFeaturesMeta(
        state_id=feats.state_id,
        num_tokens=feats.num_tokens,
        token_bucket=feats.token_bucket,
        topology_digest=feats.topology_digest,
        atom_map_digest=feats.atom_map_digest,
        identity_digest=feats.identity_digest,
        atomic_feature_mode=feats.atomic_feature_mode,
        seq_rep_mode=feats.seq_rep_mode,
        msa_query_grad=feats.msa_query_grad,
        profile_grad=feats.profile_grad,
        msa_sampling=feats.msa_sampling,
        msa_selection_digest=feats.msa_selection_digest,
        diff_declaration=feats.diff_declaration,
        version=feats.version,
    )
    return diff, aux, meta


def unpack_step_features(
    diff: StepFeaturesDiff,
    aux: StepFeaturesAux,
    meta: StepFeaturesMeta,
) -> StateStepFeatures:
    """Reassemble ``StateStepFeatures`` from packed numeric PyTrees and host meta."""
    return StateStepFeatures(
        state_id=meta.state_id,
        aatype_feat=diff.aatype_feat,
        residue_index=aux.residue_index,
        token_index=aux.token_index,
        token_mask=aux.token_mask,
        editable_token_mask=aux.editable_token_mask,
        num_tokens=meta.num_tokens,
        token_bucket=meta.token_bucket,
        msa_static_rows=aux.msa_static_rows,
        msa_mask=aux.msa_mask,
        deletion_matrix=aux.deletion_matrix,
        is_query_cell=aux.is_query_cell,
        msa_query_seq_32=diff.msa_query_seq_32,
        profile=diff.profile,
        deletion_mean=aux.deletion_mean,
        num_alignments=aux.num_alignments,
        templates=AF3TemplateArrays(
            aatype=aux.template_aatype,
            atom_positions=aux.template_atom_positions,
            atom_mask=aux.template_atom_mask,
        ),
        bonds=AF3BondArrays(
            tokens_to_polymer_ligand_bonds=unpack_gather_info(
                aux.tokens_to_polymer_ligand_bonds
            ),
            tokens_to_ligand_ligand_bonds=unpack_gather_info(
                aux.tokens_to_ligand_ligand_bonds
            ),
        ),
        topology_digest=meta.topology_digest,
        atom_map_digest=meta.atom_map_digest,
        identity_digest=meta.identity_digest,
        atomic_feature_mode=meta.atomic_feature_mode,
        seq_rep_mode=meta.seq_rep_mode,
        msa_query_grad=meta.msa_query_grad,
        profile_grad=meta.profile_grad,
        msa_sampling=meta.msa_sampling,
        msa_selection_digest=meta.msa_selection_digest,
        diff_declaration=meta.diff_declaration,
        version=meta.version,
    )


# --- StateForwardOutput: Complete differentiable Y_s (r1a #3) + NonDiff + Meta ---

@dataclasses.dataclass(frozen=True)
class AuxOutputSkeleton:
    """Structural skeleton separating differentiable vs non-diff leaves in ``aux_outputs``."""

    treedef: Any
    is_diff_mask: tuple[bool, ...]
    static_leaves: tuple[Any, ...]


def split_aux_outputs(
    aux_outputs: Mapping[str, Any],
) -> tuple[tuple[Any, ...], AuxOutputSkeleton]:
    """Extract EVERY floating/inexact leaf from ``aux_outputs`` into a flat tuple."""
    plain = _to_jax_flattenable(aux_outputs) if aux_outputs else {}
    leaves, treedef = jax.tree_util.tree_flatten(plain)
    diff_leaves: list[Any] = []
    static_leaves: list[Any] = []
    is_diff_mask: list[bool] = []
    for leaf in leaves:
        if _is_inexact_array(leaf):
            diff_leaves.append(leaf)
            is_diff_mask.append(True)
        else:
            static_leaves.append(leaf)
            is_diff_mask.append(False)
    return tuple(diff_leaves), AuxOutputSkeleton(
        treedef=treedef,
        is_diff_mask=tuple(is_diff_mask),
        static_leaves=tuple(static_leaves),
    )


def merge_aux_outputs(
    diff_leaves: tuple[Any, ...],
    skeleton: AuxOutputSkeleton,
) -> Mapping[str, Any]:
    """Reconstruct ``aux_outputs`` from differentiable leaves and ``AuxOutputSkeleton``."""
    reconstructed: list[Any] = []
    di = 0
    si = 0
    for is_diff in skeleton.is_diff_mask:
        if is_diff:
            reconstructed.append(diff_leaves[di])
            di += 1
        else:
            reconstructed.append(skeleton.static_leaves[si])
            si += 1
    if di != len(diff_leaves) or si != len(skeleton.static_leaves):
        raise ValueError("Mismatched leaf count when merging aux_outputs.")
    return jax.tree_util.tree_unflatten(skeleton.treedef, reconstructed)


@dataclasses.dataclass(frozen=True)
class ForwardOutputNumeric:
    """Complete differentiable output PyTree ``Y_s`` visible to Loss (r1a #3).

    Includes ``logits``, ``probs``, ``contact_probs``, AND every differentiable
    array leaf inside ``aux_outputs`` so Two-Pass VJP never drops cotangents.
    """

    logits: Any
    probs: Any
    contact_probs: Any
    aux_diff: tuple[Any, ...] = ()


jax.tree_util.register_dataclass(
    ForwardOutputNumeric,
    data_fields=["logits", "probs", "contact_probs", "aux_diff"],
    meta_fields=[],
)


@dataclasses.dataclass(frozen=True)
class ForwardOutputNonDiff:
    """Non-differentiable numeric outputs of ``StateForwardOutput``."""

    bin_edges: Any
    pair_valid_mask: Any
    finite_ok: Any


jax.tree_util.register_dataclass(
    ForwardOutputNonDiff,
    data_fields=["bin_edges", "pair_valid_mask", "finite_ok"],
    meta_fields=[],
)


@dataclasses.dataclass(frozen=True, kw_only=True)
class ForwardOutputMeta:
    """Host-only metadata for ``StateForwardOutput`` (reattached outside trace)."""

    state_id: StateId
    recycle_count: int
    recycle_grad_mode: RecycleGradMode
    model_digest: str
    weights_digest: str
    topology_digest: str
    atom_map_digest: str
    identity_digest: str
    precision_policy_digest: str
    bin_endpoint_convention: str
    diff_declaration: DiffDeclaration
    aux_skeleton: AuxOutputSkeleton
    version: int = SCHEMA_VERSION


def pack_forward_output(
    out: StateForwardOutput,
) -> tuple[ForwardOutputNumeric, ForwardOutputNonDiff, ForwardOutputMeta]:
    """Split ``StateForwardOutput`` into complete differentiable ``Y_s``, non-diff arrays, and meta."""
    aux_diff, aux_skeleton = split_aux_outputs(out.aux_outputs)
    diff = ForwardOutputNumeric(
        logits=out.distogram.logits,
        probs=out.distogram.probs,
        contact_probs=out.distogram.contact_probs,
        aux_diff=aux_diff,
    )
    non_diff = ForwardOutputNonDiff(
        bin_edges=out.distogram.bin_edges,
        pair_valid_mask=out.distogram.pair_valid_mask,
        finite_ok=out.finite_ok,
    )
    meta = ForwardOutputMeta(
        state_id=out.state_id,
        recycle_count=out.recycle_count,
        recycle_grad_mode=out.recycle_grad_mode,
        model_digest=out.model_digest,
        weights_digest=out.weights_digest,
        topology_digest=out.topology_digest,
        atom_map_digest=out.atom_map_digest,
        identity_digest=out.identity_digest,
        precision_policy_digest=out.precision_policy_digest,
        bin_endpoint_convention=out.distogram.bin_endpoint_convention,
        diff_declaration=out.diff_declaration,
        aux_skeleton=aux_skeleton,
        version=out.version,
    )
    return diff, non_diff, meta


def unpack_forward_output(
    diff: ForwardOutputNumeric,
    non_diff: ForwardOutputNonDiff,
    meta: ForwardOutputMeta,
) -> StateForwardOutput:
    """Reassemble ``StateForwardOutput`` with exact ``aux_outputs`` and host digests."""
    dgram = DistogramOutput(
        logits=diff.logits,
        probs=diff.probs,
        bin_edges=non_diff.bin_edges,
        contact_probs=diff.contact_probs,
        pair_valid_mask=non_diff.pair_valid_mask,
        topology_digest=meta.topology_digest,
        atom_map_digest=meta.atom_map_digest,
        identity_digest=meta.identity_digest,
        bin_endpoint_convention=meta.bin_endpoint_convention,
        version=meta.version,
    )
    return StateForwardOutput(
        state_id=meta.state_id,
        distogram=dgram,
        aux_outputs=merge_aux_outputs(diff.aux_diff, meta.aux_skeleton),
        recycle_count=meta.recycle_count,
        recycle_grad_mode=meta.recycle_grad_mode,
        model_digest=meta.model_digest,
        weights_digest=meta.weights_digest,
        topology_digest=meta.topology_digest,
        atom_map_digest=meta.atom_map_digest,
        identity_digest=meta.identity_digest,
        precision_policy_digest=meta.precision_policy_digest,
        finite_ok=non_diff.finite_ok,
        diff_declaration=meta.diff_declaration,
        version=meta.version,
    )


# --- SeqRepresentation & StateSeqBinding (for Joint & Two-Pass Backward VJP) ---

@dataclasses.dataclass(frozen=True)
class SeqRepNumeric:
    """All differentiable tensor maps of ``SeqRepresentation``."""

    continuous_seq: dict[VarId, Any]
    probs: dict[VarId, Any]
    pssm: dict[VarId, Any]
    hard_one_hot: dict[VarId, Any]
    token_seq: dict[VarId, Any]
    msa_query_seq: dict[VarId, Any]
    profile_seq: dict[VarId, Any]


jax.tree_util.register_dataclass(
    SeqRepNumeric,
    data_fields=[f.name for f in dataclasses.fields(SeqRepNumeric)],
    meta_fields=[],
)


@dataclasses.dataclass(frozen=True, kw_only=True)
class SeqRepMeta:
    mode: SeqRepMode
    hard_aa_ids: Mapping[VarId, Any]
    diff_declaration: DiffDeclaration
    version: int = SCHEMA_VERSION


def pack_seq_rep(rep: SeqRepresentation) -> tuple[SeqRepNumeric, SeqRepMeta]:
    num = SeqRepNumeric(
        continuous_seq=dict(rep.continuous_seq),
        probs=dict(rep.probs),
        pssm=dict(rep.pssm),
        hard_one_hot=dict(rep.hard_one_hot),
        token_seq=dict(rep.token_seq),
        msa_query_seq=dict(rep.msa_query_seq),
        profile_seq=dict(rep.profile_seq),
    )
    meta = SeqRepMeta(
        mode=rep.mode,
        hard_aa_ids=MappingProxyType(dict(rep.hard_aa_ids)),
        diff_declaration=rep.diff_declaration,
        version=rep.version,
    )
    return num, meta


def unpack_seq_rep(num: SeqRepNumeric, meta: SeqRepMeta) -> SeqRepresentation:
    return SeqRepresentation(
        mode=meta.mode,
        continuous_seq=num.continuous_seq,
        probs=num.probs,
        pssm=num.pssm,
        hard_one_hot=num.hard_one_hot,
        hard_aa_ids=meta.hard_aa_ids,
        token_seq=num.token_seq,
        msa_query_seq=num.msa_query_seq,
        profile_seq=num.profile_seq,
        diff_declaration=meta.diff_declaration,
        version=meta.version,
    )


@dataclasses.dataclass(frozen=True)
class SeqBindingNumeric:
    """All differentiable residue-axis tensors of ``StateSeqBinding``."""

    continuous_seq: Any
    probs: Any
    pssm: Any
    token_seq: Any
    msa_query_seq: Any
    profile_seq: Any


jax.tree_util.register_dataclass(
    SeqBindingNumeric,
    data_fields=[f.name for f in dataclasses.fields(SeqBindingNumeric)],
    meta_fields=[],
)


@dataclasses.dataclass(frozen=True, kw_only=True)
class SeqBindingMeta:
    state_id: StateId
    hard_aa_ids: Any
    diff_declaration: DiffDeclaration
    version: int = SCHEMA_VERSION


def pack_seq_binding(binding: StateSeqBinding) -> tuple[SeqBindingNumeric, SeqBindingMeta]:
    num = SeqBindingNumeric(
        continuous_seq=binding.continuous_seq,
        probs=binding.probs,
        pssm=binding.pssm,
        token_seq=binding.token_seq,
        msa_query_seq=binding.msa_query_seq,
        profile_seq=binding.profile_seq,
    )
    meta = SeqBindingMeta(
        state_id=binding.state_id,
        hard_aa_ids=binding.hard_aa_ids,
        diff_declaration=binding.diff_declaration,
        version=binding.version,
    )
    return num, meta


def unpack_seq_binding(num: SeqBindingNumeric, meta: SeqBindingMeta) -> StateSeqBinding:
    return StateSeqBinding(
        state_id=meta.state_id,
        continuous_seq=num.continuous_seq,
        probs=num.probs,
        pssm=num.pssm,
        token_seq=num.token_seq,
        msa_query_seq=num.msa_query_seq,
        profile_seq=num.profile_seq,
        hard_aa_ids=meta.hard_aa_ids,
        diff_declaration=meta.diff_declaration,
        version=meta.version,
    )
