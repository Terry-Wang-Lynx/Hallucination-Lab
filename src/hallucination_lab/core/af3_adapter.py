"""Run the AlphaFold 3 trunk and distogram head through JAX or CUDA.

AF3Adapter.forward packs inputs and _forward_prepacked_diff chooses the
execution path. Both CUDA profiles use _try_run_fast_cuda_prepacked.
Unsupported calls record the reason for falling back to JAX. The configured
kernel policy and actual execution counters describe different things.

The native path follows AF3 commit b2f3d45. Loading selects 173 parameter
scopes and excludes the diffusion and confidence heads. A verified CUDA
bundle can defer JAX weights until a fallback needs them. The adapter
caches compiled functions by static shape and policy. Per-step inputs and
identity digests do not belong in the compile key.

full differentiates through all recycles. last_only treats prefix outputs
as constants in the final pass. Sequence features, optional auxiliary
embeddings and their derivatives pass through numeric PyTrees. The model
accepts float32 or bfloat16 compute, with independent kernel fusion settings.
The atom encoder keeps its upstream gated linear unit dispatch.
"""

from __future__ import annotations

from collections import OrderedDict
import copy
import dataclasses
import hashlib
from pathlib import Path
import sys
from typing import Any, Final, Mapping

from hallucination_lab.contracts import configure_deterministic_xla_flags

# Configure verified deterministic XLA flags before alphafold3/jax first import.
configure_deterministic_xla_flags()

from absl import flags as absl_flags

from alphafold3.common import base_config
from alphafold3.constants import residue_names as af3_residue_names
from alphafold3.jax import geometry as af3_geometry
from alphafold3.model import features as af3_features
from alphafold3.model import model_config as af3_model_config
from alphafold3.model import params as af3_params
from alphafold3.model import protein_data_processing as af3_protein_data_processing
from alphafold3.model.atom_layout import atom_layout as af3_atom_layout
from alphafold3.model.components import haiku_modules as hm
from alphafold3.model.components import utils as af3_utils
from alphafold3.model.network import atom_cross_attention
from alphafold3.model.network import distogram_head
from alphafold3.model.network import evoformer as af3_evoformer
from alphafold3.model.network import featurization as af3_featurization
from alphafold3.model.network import modules as af3_modules
from alphafold3.model.network import template_modules
from alphafold3.model.scoring import scoring as af3_scoring
import haiku as hk
import jax
import jax.numpy as jnp
from jax.experimental import layout as jax_layout
import numpy as np

from hallucination_lab.contracts import (
    ACCELERATED_COMPUTE_BACKENDS,
    AF3_EVOFORMER_USE_GLU_KERNEL_CONFIG_FIELDS,
    BALANCED_PAIR_ATTENTION_CHUNK_SIZE,
    CUDA_IMPLEMENTATIONS,
    DISTOGRAM_BIN_ENDPOINT_CONVENTION,
    DiffDeclaration,
    Implementation,
    ModelIdentityFeatures,
    ComputeBackend,
    CudaGradPrecision,
    ExecutionMode,
    MsaSamplingMode,
    PrecisionPolicy,
    PrecisionTier,
    RecycleGradMode,
    StateForwardOutput,
    StateStepFeatures,
    StepAtomMap,
    VALID_COMPUTE_BACKENDS,
    VALID_EXECUTION_MODES,
    VALID_IMPLEMENTATIONS,
    VALID_MSA_SAMPLING_MODES,
    aggregate_diff_declarations,
    build_af3_effective_kernel_policy_from_precision,
    resolve_default_precision_tier,
    resolve_execution_plan,
    resolve_tier_and_implementation,
    sha256_canonical_json,
    validate_af3_precision_policy_contract,
)
from hallucination_lab.core.alphabet import AF3_MSA_ONEHOT_DIM
from hallucination_lab.core.pytree import (
    AtomFeaturesNumeric,
    ForwardOutputMeta,
    ForwardOutputNonDiff,
    ForwardOutputNumeric,
    GatherInfoNumeric,
    IdentityNumeric,
    StepFeaturesAux,
    StepFeaturesDiff,
    dtype_from_name,
    pack_atom_features,
    pack_identity,
    pack_step_features,
    split_aux_outputs,
    unpack_forward_output,
)

EXPECTED_TRUNK_DISTOGRAM_SCOPE_COUNT: Final[int] = 173
AF3_REFERENCE_COMMIT: Final[str] = "b2f3d45fbfcacc5183bd5345d15df93571b8437f"


# ---------------------------------------------------------------------------
# Strict AF3 precision policy validation
# ---------------------------------------------------------------------------

def validate_af3_precision_policy(precision_policy: PrecisionPolicy) -> None:
    """Strictly validate that ``precision_policy`` is genuinely executable on AF3 trunk.

    Rejects ``float64`` storage/compute/output/param configs so AF3Adapter never
    accepts ``fp64_unit`` while silently computing in ``float32``.
    """
    validate_af3_precision_policy_contract(precision_policy)


# ---------------------------------------------------------------------------
# Parameter loading & strict 173-scope zero-Diffusion pruning
# ---------------------------------------------------------------------------

def _is_trunk_or_distogram_scope(scope: str) -> bool:
    """Return True iff ``scope`` belongs strictly to AF3 Trunk or DistogramHead."""
    if scope == "diffuser/distogram_head/half_logits" or scope.startswith("diffuser/distogram_head/"):
        return True
    if scope.startswith("diffuser/evoformer_conditioning"):
        return True
    if scope == "diffuser/evoformer" or scope.startswith("diffuser/evoformer/"):
        return True
    return False


@dataclasses.dataclass(frozen=True, kw_only=True)
class LoadedAF3Params:
    """Pruned 173-scope AF3 Trunk + Distogram parameters and provenance digests."""

    params: hk.Params
    scope_count: int
    tensor_count: int
    dtype_histogram: Mapping[str, int]
    identifier_hex: str
    weights_digest: str
    model_digest: str
    precision_policy: PrecisionPolicy
    source_model_path: str | None = None
    source_model_name: str | None = None
    fast_cuda_bundle: Any = None
    fast_cuda_fallback_reason: str | None = None
    _lazy_params_box: list[Any] | None = dataclasses.field(default=None, compare=False, repr=False)


def _stream_af3_jax_params(
    model_path: str | Path,
    precision_policy: PrecisionPolicy,
    *,
    model_name: str | None = None,
) -> tuple[dict[str, dict[str, jax.Array]], int, int, dict[str, int], str, str, str]:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"AF3 weights path does not exist: {path}")

    from hallucination_lab.core.sbp_cuda_fast import resolve_af3_model_files  # noqa: PLC0415

    model_files, is_compressed = resolve_af3_model_files(path, model_name=model_name)

    raw_params: dict[str, dict[str, np.ndarray]] = {}
    identifier_bytes = b""

    with af3_params.open_for_reading(model_files, is_compressed) as stream:
        for scope, name, arr in af3_params.read_records(stream):
            if scope == "__meta__" and name == "__identifier__":
                identifier_bytes = np.asarray(arr).tobytes()
                continue
            if _is_trunk_or_distogram_scope(scope):
                raw_params.setdefault(scope, {})[name] = arr

    if not raw_params:
        raise FileNotFoundError(f"No AF3 Trunk/Distogram parameters found in {path}.")

    for scope in raw_params:
        if "diffusion" in scope or "confidence" in scope or scope.startswith("diffuser/~"):
            raise RuntimeError(f"Forbidden non-trunk scope leaked into pruned params: {scope!r}")

    scope_count = len(raw_params)
    if scope_count != EXPECTED_TRUNK_DISTOGRAM_SCOPE_COUNT:
        raise RuntimeError(
            f"Expected exactly {EXPECTED_TRUNK_DISTOGRAM_SCOPE_COUNT} AF3 Trunk+Distogram "
            f"scopes, got {scope_count} from {path}."
        )

    storage_mode = precision_policy.model_weights_storage_dtype
    target_upcast_dtype = jnp.float32 if storage_mode == "float32" else None

    hasher = hashlib.sha256()
    hasher.update(identifier_bytes)
    jax_params: dict[str, dict[str, jax.Array]] = {}
    dtype_counts: dict[str, int] = {}
    tensor_count = 0

    for scope in sorted(raw_params):
        inner: dict[str, jax.Array] = {}
        for name in sorted(raw_params[scope]):
            arr_np = raw_params[scope][name]
            jarr = jnp.asarray(arr_np)
            if target_upcast_dtype is not None and jarr.dtype != target_upcast_dtype:
                jarr = jarr.astype(target_upcast_dtype)

            raw_cpu = np.asarray(arr_np)
            if target_upcast_dtype == jnp.float32 and raw_cpu.dtype != np.float32:
                raw_cpu = raw_cpu.astype(np.float32)
            hasher.update(scope.encode("utf-8"))
            hasher.update(b"\x00")
            hasher.update(name.encode("utf-8"))
            hasher.update(b"\x00")
            hasher.update(str(raw_cpu.shape).encode("utf-8"))
            hasher.update(str(raw_cpu.dtype).encode("utf-8"))
            hasher.update(np.ascontiguousarray(raw_cpu).view(np.uint8).tobytes())

            dname = str(jarr.dtype)
            dtype_counts[dname] = dtype_counts.get(dname, 0) + 1
            tensor_count += 1
            inner[name] = jarr
        jax_params[scope] = inner

    identifier_hex = identifier_bytes.hex()
    weights_digest = hasher.hexdigest()
    model_digest = sha256_canonical_json({
        "af3_reference_commit": AF3_REFERENCE_COMMIT,
        "identifier_hex": identifier_hex,
        "scope_count": scope_count,
        "tensor_count": tensor_count,
        "dtype_histogram": dtype_counts,
        "weights_storage_dtype": storage_mode,
        "weights_digest": weights_digest,
    })
    return (
        jax_params,
        scope_count,
        tensor_count,
        dtype_counts,
        identifier_hex,
        weights_digest,
        model_digest,
    )


def ensure_jax_params(loaded_params: LoadedAF3Params) -> hk.Params:
    """Return JAX Haiku params, streaming lazily from ``source_model_path`` only on fallback."""
    if loaded_params.params:
        return loaded_params.params
    box = loaded_params._lazy_params_box
    if box is not None and len(box) > 0:
        return box[0]
    if not loaded_params.source_model_path:
        raise RuntimeError(
            "LoadedAF3Params has empty JAX params and no source_model_path for lazy fallback."
        )
    jax_params, *_ = _stream_af3_jax_params(
        loaded_params.source_model_path,
        loaded_params.precision_policy,
        model_name=loaded_params.source_model_name,
    )
    if box is not None:
        box.append(jax_params)
    return jax_params


def load_af3_distogram_params(
    model_path: str | Path,
    precision_policy: PrecisionPolicy,
    *,
    model_name: str | None = None,
    implementation: Implementation | None = None,
    fast_cuda_dir: str | Path | None = None,
    fast_cuda_disable_reason: str | None = None,
) -> LoadedAF3Params:
    """Stream AF3 weights and keep ONLY the 173 Trunk + Distogram Haiku scopes.

    Args:
      model_path: Path to an ``af3.bin`` / ``af3.bin.zst`` file OR a model
        directory containing AF3 weights.
      precision_policy: Explicit supported AF3 storage & compute precision contract.
      model_name: Optional model name when ``model_path`` is a directory with
        multiple models.
      implementation: Optional implementation (defaults from ``precision_policy.tier``).
    """
    validate_af3_precision_policy(precision_policy)
    _, eff_impl = resolve_tier_and_implementation(
        precision_tier=precision_policy.tier,
        implementation=implementation,
    )
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"AF3 weights path does not exist: {path}")

    from hallucination_lab.core.sbp_cuda_fast import (  # noqa: PLC0415
        resolve_af3_model_files,
        try_resolve_verified_bundle,
    )

    # Validate & select the actual model file(s) up front so explicit/invalid model_name
    # behaves identically across CUDA and JAX paths (never silently loads default af3.bin).
    resolve_af3_model_files(path, model_name=model_name)

    fast_fallback_reason: str | None = None
    if eff_impl in CUDA_IMPLEMENTATIONS:
        if fast_cuda_disable_reason is not None:
            bundle, reason = None, str(fast_cuda_disable_reason)
        else:
            bundle, reason = try_resolve_verified_bundle(
                path, model_name=model_name, fast_cuda_dir=fast_cuda_dir
            )
        if bundle is not None:
            weights_digest = sha256_canonical_json({
                "backend": "sbp_cuda_r10",
                "checkpoint_sha256": bundle.checkpoint_sha256,
                "manifest_sha256": bundle.manifest_sha256,
            })
            model_digest = sha256_canonical_json({
                "af3_reference_commit": AF3_REFERENCE_COMMIT,
                "backend": "sbp_cuda_r10",
                "checkpoint_sha256": bundle.checkpoint_sha256,
                "manifest_sha256": bundle.manifest_sha256,
                "grad_lib_sha256": bundle.grad_lib_sha256,
                "fwd_lib_sha256": bundle.fwd_lib_sha256,
            })
            return LoadedAF3Params(
                params={},
                scope_count=EXPECTED_TRUNK_DISTOGRAM_SCOPE_COUNT,
                tensor_count=0,
                dtype_histogram={"cuda_sbp_r10_bundle": 1},
                identifier_hex=bundle.checkpoint_sha256[:32],
                weights_digest=weights_digest,
                model_digest=model_digest,
                precision_policy=precision_policy,
                source_model_path=str(path),
                source_model_name=model_name,
                fast_cuda_bundle=bundle,
                fast_cuda_fallback_reason=None,
                _lazy_params_box=[],
            )
        fast_fallback_reason = reason

    (
        jax_params,
        scope_count,
        tensor_count,
        dtype_counts,
        identifier_hex,
        weights_digest,
        model_digest,
    ) = _stream_af3_jax_params(path, precision_policy, model_name=model_name)
    return LoadedAF3Params(
        params=jax_params,
        scope_count=scope_count,
        tensor_count=tensor_count,
        dtype_histogram=dtype_counts,
        identifier_hex=identifier_hex,
        weights_digest=weights_digest,
        model_digest=model_digest,
        precision_policy=precision_policy,
        source_model_path=str(path),
        source_model_name=model_name,
        fast_cuda_bundle=None,
        fast_cuda_fallback_reason=fast_fallback_reason,
        _lazy_params_box=None,
    )


# ---------------------------------------------------------------------------
# Lightweight official-compatible views for AF3 trunk submodules
# ---------------------------------------------------------------------------

def _to_af3_gather_info(g: GatherInfoNumeric) -> af3_atom_layout.GatherInfo:
    return af3_atom_layout.GatherInfo(
        gather_idxs=g.gather_idxs,
        gather_mask=g.gather_mask,
        input_shape=g.input_shape,
    )


@dataclasses.dataclass(frozen=True)
class _TokenFeaturesShim:
    residue_index: jax.Array
    token_index: jax.Array
    mask: jax.Array
    asym_id: jax.Array
    entity_id: jax.Array
    sym_id: jax.Array


@dataclasses.dataclass(frozen=True)
class _TrunkBatchShim:
    """Minimal batch shim providing ONLY fields read by AF3 Trunk & DistogramHead."""

    token_features: _TokenFeaturesShim
    ref_structure: af3_features.RefStructure | None
    predicted_structure_info: af3_features.PredictedStructureInfo | None
    atom_cross_att: af3_features.AtomCrossAtt | None
    templates: af3_features.Templates
    polymer_ligand_bond_info: af3_features.PolymerLigandBondInfo
    ligand_ligand_bond_info: af3_features.LigandLigandBondInfo


def _build_trunk_batch_shim(
    aux: StepFeaturesAux,
    atoms: AtomFeaturesNumeric | None,
    identity: IdentityNumeric,
) -> _TrunkBatchShim:
    return _TrunkBatchShim(
        token_features=_TokenFeaturesShim(
            residue_index=aux.residue_index,
            token_index=aux.token_index,
            mask=aux.token_mask,
            asym_id=identity.asym_id,
            entity_id=identity.entity_id,
            sym_id=identity.sym_id,
        ),
        ref_structure=(
            af3_features.RefStructure(
                positions=atoms.ref_pos,
                mask=atoms.ref_mask,
                element=atoms.ref_element,
                charge=atoms.ref_charge,
                atom_name_chars=atoms.ref_atom_name_chars,
                ref_space_uid=atoms.ref_space_uid,
            )
            if atoms is not None
            else None
        ),
        predicted_structure_info=(
            af3_features.PredictedStructureInfo(
                atom_mask=atoms.pred_dense_atom_mask,
                residue_center_index=None,  # Unused by atom_cross_att_encoder
            )
            if atoms is not None
            else None
        ),
        atom_cross_att=(
            af3_features.AtomCrossAtt(
                token_atoms_to_queries=_to_af3_gather_info(atoms.token_atoms_to_queries),
                tokens_to_queries=_to_af3_gather_info(atoms.tokens_to_queries),
                tokens_to_keys=_to_af3_gather_info(atoms.tokens_to_keys),
                queries_to_keys=_to_af3_gather_info(atoms.queries_to_keys),
                queries_to_token_atoms=_to_af3_gather_info(atoms.queries_to_token_atoms),
            )
            if atoms is not None
            else None
        ),
        templates=af3_features.Templates(
            aatype=aux.template_aatype,
            atom_positions=aux.template_atom_positions,
            atom_mask=aux.template_atom_mask,
        ),
        polymer_ligand_bond_info=af3_features.PolymerLigandBondInfo(
            tokens_to_polymer_ligand_bonds=_to_af3_gather_info(
                aux.tokens_to_polymer_ligand_bonds
            ),
            token_atoms_to_bonds=None,  # Unused by _embed_bonds
        ),
        # Official b2f3d45 features.py:1246 LigandLigandBondInfo has ONLY tokens_to_ligand_ligand_bonds.
        ligand_ligand_bond_info=af3_features.LigandLigandBondInfo(
            tokens_to_ligand_ligand_bonds=_to_af3_gather_info(
                aux.tokens_to_ligand_ligand_bonds
            ),
        ),
    )


def _set_use_glu_kernel_recursive(cfg: Any, use_glu_kernel: bool) -> None:
    """Recursively set exposed ``use_glu_kernel`` fields on nested AF3 BaseConfig nodes.

    Applies to ``Evoformer.Config`` submodules (``pairformer``, ``msa_stack``,
    ``template``); does NOT modify official ``diffusion_transformer.transition_block``
    used by ``atom_cross_att_encoder``, whose default ``use_glu_kernel=True`` is not
    exposed as a ``BaseConfig`` field.
    """
    if not isinstance(cfg, base_config.BaseConfig):
        return
    for field in dataclasses.fields(cfg):
        if field.name == "use_glu_kernel":
            setattr(cfg, "use_glu_kernel", use_glu_kernel)
        else:
            val = getattr(cfg, field.name)
            if isinstance(val, base_config.BaseConfig):
                _set_use_glu_kernel_recursive(val, use_glu_kernel)


def _collect_use_glu_kernel_fields(cfg: Any, prefix: str = "evoformer") -> dict[str, bool]:
    """Collect all exposed ``use_glu_kernel`` boolean settings on nested AF3 BaseConfig nodes."""
    found: dict[str, bool] = {}

    def _walk(node: Any, path: str) -> None:
        if not isinstance(node, base_config.BaseConfig):
            return
        for field in dataclasses.fields(node):
            val = getattr(node, field.name)
            child_path = f"{path}.{field.name}"
            if field.name == "use_glu_kernel":
                found[child_path] = bool(val)
            elif isinstance(val, base_config.BaseConfig):
                _walk(val, child_path)

    _walk(cfg, prefix)
    return dict(sorted(found.items()))


def _row_major_linear_interceptor(next_f, args, kwargs, context):
    """Constrain ``hm.Linear.__call__`` floating outputs (>=2D) to canonical row-major layout.

    Eliminates XLA cuBLAS GEMM output layout flips ({1,0} vs {0,1}) between plain forward,
    VJP forward, and rematerialized-backward graphs without altering math, dtype, or RNG.
    """
    out = next_f(*args, **kwargs)
    if (
        context.method_name == "__call__"
        and isinstance(context.module, hm.Linear)
        and hasattr(out, "ndim")
        and out.ndim >= 2
        and jnp.issubdtype(out.dtype, jnp.floating)
    ):
        return jax_layout.with_layout_constraint(
            out, jax_layout.Layout(major_to_minor=tuple(range(out.ndim)))
        )
    return out


def _wrap_compiled_with_canonical_vjp(raw_jit):
    """Wrap compiled ``raw_jit(diff, aux, atoms, identity, rng_key)`` with shared-VJP forward.

    Both plain forward (scoring) and reverse-mode AD (``value_and_grad`` / ``vjp``) execute the
    exact same ``jax.vjp`` linearization over ``diff``, and backward invokes the exact pullback
    from that same linearization (zero stop_gradient, zero value splicing, zero algorithm,
    weight, dtype, GLU, or RNG modification). Requires eager outer dispatch (as in
    ``AF3Adapter.forward`` and ``BackwardEngine``); outer ``jax.jit`` can DCE unused residuals.
    """
    def _shared_vjp_fwd(diff, aux, atoms, identity, rng_key):
        def _only_diff(d):
            return raw_jit(d, aux, atoms, identity, rng_key)

        out_diff, vjp_fn, out_nondiff = jax.vjp(_only_diff, diff, has_aux=True)
        return (out_diff, out_nondiff), vjp_fn

    @jax.custom_vjp
    def _canonical(diff, aux, atoms, identity, rng_key):
        out, _vjp_fn = _shared_vjp_fwd(diff, aux, atoms, identity, rng_key)
        return out

    def _canonical_fwd(diff, aux, atoms, identity, rng_key):
        out, vjp_fn = _shared_vjp_fwd(diff, aux, atoms, identity, rng_key)
        return out, vjp_fn

    def _canonical_bwd(vjp_fn, ct_out):
        ct_diff_out, _ct_nondiff_out = ct_out
        (ct_diff,) = vjp_fn(ct_diff_out)
        return (ct_diff, None, None, None, None)

    _canonical.defvjp(_canonical_fwd, _canonical_bwd)
    return _canonical


def _wrap_init_with_canonical_vjp(raw_init_jit):
    """Canonical shared-VJP wrapper for ``_AF3InitModule`` (diff -> (target_feat, key))."""
    def _shared_vjp_fwd(diff, aux, atoms, identity, rng_key):
        def _only_diff(d):
            return raw_init_jit(d, aux, atoms, identity, rng_key)

        target_feat, vjp_fn, key = jax.vjp(_only_diff, diff, has_aux=True)
        return (target_feat, key), vjp_fn

    @jax.custom_vjp
    def _canonical(diff, aux, atoms, identity, rng_key):
        out, _vjp_fn = _shared_vjp_fwd(diff, aux, atoms, identity, rng_key)
        return out

    def _canonical_fwd(diff, aux, atoms, identity, rng_key):
        return _shared_vjp_fwd(diff, aux, atoms, identity, rng_key)

    def _canonical_bwd(vjp_fn, ct_out):
        ct_tf, _ct_key = ct_out
        (ct_diff,) = vjp_fn(ct_tf)
        return (ct_diff, None, None, None, None)

    _canonical.defvjp(_canonical_fwd, _canonical_bwd)
    return _canonical


def _wrap_one_recycle_with_canonical_vjp(raw_recycle_jit):
    """Canonical shared-VJP wrappers for one Evoformer recycle iteration.

    Returns ``(save_res_fn, remat_fn)`` that execute the EXACT same compiled
    ``jax.vjp`` primal linearization over ``(prev_pair, prev_single, msa_q_in, tf_in)``:
    - ``save_res_fn`` saves VJP residuals for backward (used on r=0, last_only final
      recycle, full final recycle, remat_recycle=False, and primal-only prefix/scoring).
    - ``remat_fn`` discards heavy inner residuals in forward and recomputes from the
      recycle boundary inputs during backward (used on prefix recycles in full mode
      when ``remat_recycle=True``), matching ``hk.remat`` VRAM while keeping bit-exact
      primal parity across ``eval_forward``, ``value_and_grad``, ``full`` vs ``last_only``,
      and ``remat_recycle=True`` vs ``False``.
    """
    def _shared_vjp_fwd(prev_pair, prev_single, msa_q_in, tf_in, aux, atoms, identity, subkey):
        def _only_diff(pp, ps, mq, tf):
            return raw_recycle_jit(pp, ps, mq, tf, aux, atoms, identity, subkey)

        out, vjp_fn = jax.vjp(_only_diff, prev_pair, prev_single, msa_q_in, tf_in)
        return out, vjp_fn

    @jax.custom_vjp
    def _save_res(prev_pair, prev_single, msa_q_in, tf_in, aux, atoms, identity, subkey):
        out, _vjp_fn = _shared_vjp_fwd(prev_pair, prev_single, msa_q_in, tf_in, aux, atoms, identity, subkey)
        return out

    def _save_res_fwd(prev_pair, prev_single, msa_q_in, tf_in, aux, atoms, identity, subkey):
        return _shared_vjp_fwd(prev_pair, prev_single, msa_q_in, tf_in, aux, atoms, identity, subkey)

    def _save_res_bwd(vjp_fn, ct_out):
        ct_pp, ct_ps, ct_mq, ct_tf = vjp_fn(ct_out)
        return (ct_pp, ct_ps, ct_mq, ct_tf, None, None, None, None)

    _save_res.defvjp(_save_res_fwd, _save_res_bwd)

    @jax.custom_vjp
    def _remat(prev_pair, prev_single, msa_q_in, tf_in, aux, atoms, identity, subkey):
        out, _vjp_fn = _shared_vjp_fwd(prev_pair, prev_single, msa_q_in, tf_in, aux, atoms, identity, subkey)
        return out

    def _remat_fwd(prev_pair, prev_single, msa_q_in, tf_in, aux, atoms, identity, subkey):
        out, _vjp_fn = _shared_vjp_fwd(prev_pair, prev_single, msa_q_in, tf_in, aux, atoms, identity, subkey)
        return out, (prev_pair, prev_single, msa_q_in, tf_in, aux, atoms, identity, subkey)

    def _remat_bwd(saved, ct_out):
        _out, vjp_fn = _shared_vjp_fwd(*saved)
        ct_pp, ct_ps, ct_mq, ct_tf = vjp_fn(ct_out)
        return (ct_pp, ct_ps, ct_mq, ct_tf, None, None, None, None)

    _remat.defvjp(_remat_fwd, _remat_bwd)
    return _save_res, _remat


def _wrap_head_with_canonical_vjp(raw_head_jit):
    """Canonical shared-VJP wrapper for ``_AF3HeadModule`` ((emb_pair, emb_single) -> outputs)."""
    def _shared_vjp_fwd(emb_pair, emb_single, aux, atoms, identity):
        def _only_diff(ep, es):
            return raw_head_jit(ep, es, aux, atoms, identity)

        out_diff, vjp_fn, out_nondiff = jax.vjp(_only_diff, emb_pair, emb_single, has_aux=True)
        return (out_diff, out_nondiff), vjp_fn

    @jax.custom_vjp
    def _canonical(emb_pair, emb_single, aux, atoms, identity):
        out, _vjp_fn = _shared_vjp_fwd(emb_pair, emb_single, aux, atoms, identity)
        return out

    def _canonical_fwd(emb_pair, emb_single, aux, atoms, identity):
        return _shared_vjp_fwd(emb_pair, emb_single, aux, atoms, identity)

    def _canonical_bwd(vjp_fn, ct_out):
        ct_diff_out, _ct_nondiff_out = ct_out
        ct_ep, ct_es = vjp_fn(ct_diff_out)
        return (ct_ep, ct_es, None, None, None)

    _canonical.defvjp(_canonical_fwd, _canonical_bwd)
    return _canonical


def _wrap_one_recycle_no_atoms_with_canonical_vjp(raw_recycle_jit):
    """Canonical shared-VJP wrappers for one Evoformer recycle without unused atom inputs."""
    def _shared_vjp_fwd(prev_pair, prev_single, msa_q_in, tf_in, aux, identity, subkey):
        def _only_diff(pp, ps, mq, tf):
            return raw_recycle_jit(pp, ps, mq, tf, aux, identity, subkey)

        out, vjp_fn = jax.vjp(_only_diff, prev_pair, prev_single, msa_q_in, tf_in)
        return out, vjp_fn

    @jax.custom_vjp
    def _save_res(prev_pair, prev_single, msa_q_in, tf_in, aux, identity, subkey):
        out, _vjp_fn = _shared_vjp_fwd(prev_pair, prev_single, msa_q_in, tf_in, aux, identity, subkey)
        return out

    def _save_res_fwd(prev_pair, prev_single, msa_q_in, tf_in, aux, identity, subkey):
        return _shared_vjp_fwd(prev_pair, prev_single, msa_q_in, tf_in, aux, identity, subkey)

    def _save_res_bwd(vjp_fn, ct_out):
        ct_pp, ct_ps, ct_mq, ct_tf = vjp_fn(ct_out)
        return (ct_pp, ct_ps, ct_mq, ct_tf, None, None, None)

    _save_res.defvjp(_save_res_fwd, _save_res_bwd)

    @jax.custom_vjp
    def _remat(prev_pair, prev_single, msa_q_in, tf_in, aux, identity, subkey):
        out, _vjp_fn = _shared_vjp_fwd(prev_pair, prev_single, msa_q_in, tf_in, aux, identity, subkey)
        return out

    def _remat_fwd(prev_pair, prev_single, msa_q_in, tf_in, aux, identity, subkey):
        out, _vjp_fn = _shared_vjp_fwd(prev_pair, prev_single, msa_q_in, tf_in, aux, identity, subkey)
        return out, (prev_pair, prev_single, msa_q_in, tf_in, aux, identity, subkey)

    def _remat_bwd(saved, ct_out):
        _out, vjp_fn = _shared_vjp_fwd(*saved)
        ct_pp, ct_ps, ct_mq, ct_tf = vjp_fn(ct_out)
        return (ct_pp, ct_ps, ct_mq, ct_tf, None, None, None)

    _remat.defvjp(_remat_fwd, _remat_bwd)
    return _save_res, _remat


def _wrap_head_no_atoms_with_canonical_vjp(raw_head_jit):
    """Canonical shared-VJP wrapper for ``_AF3HeadModule`` without unused atom inputs."""
    def _shared_vjp_fwd(emb_pair, emb_single, aux, identity):
        def _only_diff(ep, es):
            return raw_head_jit(ep, es, aux, identity)

        out_diff, vjp_fn, out_nondiff = jax.vjp(_only_diff, emb_pair, emb_single, has_aux=True)
        return (out_diff, out_nondiff), vjp_fn

    @jax.custom_vjp
    def _canonical(emb_pair, emb_single, aux, identity):
        out, _vjp_fn = _shared_vjp_fwd(emb_pair, emb_single, aux, identity)
        return out

    def _canonical_fwd(emb_pair, emb_single, aux, identity):
        return _shared_vjp_fwd(emb_pair, emb_single, aux, identity)

    def _canonical_bwd(vjp_fn, ct_out):
        ct_diff_out, _ct_nondiff_out = ct_out
        ct_ep, ct_es = vjp_fn(ct_diff_out)
        return (ct_ep, ct_es, None, None)

    _canonical.defvjp(_canonical_fwd, _canonical_bwd)
    return _canonical


def build_effective_kernel_policy(
    precision_policy: PrecisionPolicy,
    *,
    evo_cfg: af3_evoformer.Evoformer.Config | None = None,
    compute_backend: ComputeBackend = "native",
    execution_mode: ExecutionMode = "auto",
    implementation: Implementation | None = None,
    use_canonical_vjp_forward: bool = True,
    fast_cuda_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build pure-host metadata describing effective AF3 trunk kernel & precision configuration.

    Separates compute dtype from kernel fusion and records the exact configuration scope:
    ``PrecisionPolicy.use_glu_kernel`` controls AF3 ``Evoformer.Config`` exposed switches
    only, while official unmodified ``atom_cross_att_encoder`` retains
    ``diffusion_transformer.transition_block(use_glu_kernel=True)`` with
    ``tokamax.gated_linear_unit`` default dispatch (``implementation=None``). Never
    fabricates which concrete runtime kernel backend tokamax dispatches on a device.
    """
    validate_af3_precision_policy(precision_policy)
    if evo_cfg is None:
        evo_cfg, _, _ = _build_af3_configs(precision_policy, compute_backend=compute_backend)
    evo_glu_fields = _collect_use_glu_kernel_fields(evo_cfg)
    if tuple(evo_glu_fields.keys()) != AF3_EVOFORMER_USE_GLU_KERNEL_CONFIG_FIELDS:
        raise RuntimeError(
            "Live AF3 Evoformer.Config use_glu_kernel fields drifted from locked "
            "AF3_EVOFORMER_USE_GLU_KERNEL_CONFIG_FIELDS."
        )
    return build_af3_effective_kernel_policy_from_precision(
        precision_policy,
        evoformer_config_fields=evo_glu_fields,
        compute_backend=compute_backend,
        execution_mode=execution_mode,
        implementation=implementation,
        use_canonical_vjp_forward=use_canonical_vjp_forward,
        fast_cuda_info=fast_cuda_info,
    )


def _build_af3_configs(
    precision_policy: PrecisionPolicy,
    *,
    num_msa: int = 1024,
    compute_backend: ComputeBackend = "native",
) -> tuple[af3_evoformer.Evoformer.Config, distogram_head.DistogramHead.Config, af3_model_config.GlobalConfig]:
    """Build official AF3 Trunk & Distogram configs matching ``PrecisionPolicy``."""
    validate_af3_precision_policy(precision_policy)
    if not isinstance(num_msa, int) or isinstance(num_msa, bool) or num_msa <= 0:
        raise ValueError(f"num_msa must be a positive int, got {num_msa!r}.")
    bfloat16_mode = "all" if precision_policy.model_compute_dtype == "bfloat16" else "none"
    global_cfg_kwargs: dict[str, Any] = {
        "bfloat16": bfloat16_mode,
        "flash_attention_implementation": precision_policy.flash_attention_implementation,
    }
    if precision_policy.tier == "balanced" and compute_backend != "native":
        global_cfg_kwargs["pair_attention_chunk_size"] = BALANCED_PAIR_ATTENTION_CHUNK_SIZE
    global_cfg = af3_model_config.GlobalConfig(**global_cfg_kwargs)
    evo_cfg = af3_evoformer.Evoformer.Config(num_msa=num_msa)
    _set_use_glu_kernel_recursive(evo_cfg, precision_policy.use_glu_kernel)
    disto_cfg = distogram_head.DistogramHead.Config()
    return evo_cfg, disto_cfg, global_cfg


# ---------------------------------------------------------------------------
# Differentiable Trunk + Distogram Haiku Modules (exact 173 parameter scopes)
# ---------------------------------------------------------------------------

class _DifferentiableSingleTemplateEmbedding(hk.Module):
    """Exact mirror of AF3 ``SingleTemplateEmbedding`` with optional per-layer remat."""

    def __init__(
        self,
        config: template_modules.TemplateEmbedding.Config,
        global_config: af3_model_config.GlobalConfig,
        *,
        remat_template: bool = False,
        name: str = "single_template_embedding",
    ):
        super().__init__(name=name)
        self.config = config
        self.global_config = global_config
        self.remat_template = remat_template

    def __call__(
        self,
        query_embedding: jnp.ndarray,
        templates: af3_features.Templates,
        padding_mask_2d: jnp.ndarray,
        multichain_mask_2d: jnp.ndarray,
        key: jnp.ndarray,
    ) -> jnp.ndarray:
        del key  # Matches official SingleTemplateEmbedding signature.
        gc = self.global_config
        c = self.config
        assert padding_mask_2d.dtype == query_embedding.dtype
        dtype = query_embedding.dtype
        num_channels = c.num_channels

        def construct_input(
            qe: jnp.ndarray,
            tpl: af3_features.Templates,
            mc_mask_2d: jnp.ndarray,
        ) -> jnp.ndarray:
            aatype = tpl.aatype
            dense_atom_mask = tpl.atom_mask
            dense_atom_positions = tpl.atom_positions * dense_atom_mask[..., None]

            pseudo_beta_positions, pseudo_beta_mask = af3_scoring.pseudo_beta_fn(
                tpl.aatype, dense_atom_positions, dense_atom_mask
            )
            pseudo_beta_mask_2d = (
                pseudo_beta_mask[:, None] * pseudo_beta_mask[None, :]
            ) * mc_mask_2d
            dgram = template_modules.dgram_from_positions(
                pseudo_beta_positions, c.dgram_features
            )
            dgram = (dgram * pseudo_beta_mask_2d[..., None]).astype(dtype)
            pseudo_beta_mask_2d = pseudo_beta_mask_2d.astype(dtype)
            to_concat: list[tuple[jnp.ndarray, int]] = [
                (dgram, 1),
                (pseudo_beta_mask_2d, 0),
            ]

            aatype_1h = jax.nn.one_hot(
                aatype,
                af3_residue_names.POLYMER_TYPES_NUM_WITH_UNKNOWN_AND_GAP,
                axis=-1,
                dtype=dtype,
            )
            to_concat.append((aatype_1h[None, :, :], 1))
            to_concat.append((aatype_1h[:, None, :], 1))

            template_group_indices = jnp.take(
                af3_protein_data_processing.RESTYPE_RIGIDGROUP_DENSE_ATOM_IDX,
                tpl.aatype,
                axis=0,
            )
            rigid, backbone_mask = template_modules.make_backbone_rigid(
                af3_geometry.Vec3Array.from_array(dense_atom_positions),
                dense_atom_mask,
                template_group_indices.astype(jnp.int32),
            )
            points = rigid.translation
            rigid_vec = rigid[:, None].inverse().apply_to_point(points)
            unit_vector = rigid_vec.normalized()
            unit_vecs = [
                unit_vector.x.astype(dtype),
                unit_vector.y.astype(dtype),
                unit_vector.z.astype(dtype),
            ]
            backbone_mask = backbone_mask.astype(dtype)
            backbone_mask_2d = (
                backbone_mask[:, None] * backbone_mask[None, :]
            ) * mc_mask_2d
            unit_vecs = [x * backbone_mask_2d for x in unit_vecs]

            to_concat.extend([(x, 0) for x in unit_vecs])
            to_concat.append((backbone_mask_2d, 0))

            qe_norm = hm.LayerNorm(name="query_embedding_norm")(qe)
            to_concat.append((qe_norm, 1))

            act: Any = 0
            for i, (x, n_input_dims) in enumerate(to_concat):
                act = act + hm.Linear(
                    num_channels,
                    num_input_dims=n_input_dims,
                    initializer="relu",
                    name=f"template_pair_embedding_{i}",
                )(x)
            return act

        act = construct_input(query_embedding, templates, multichain_mask_2d)

        if c.template_stack.num_layer:

            def template_iteration_fn(x: jnp.ndarray) -> jnp.ndarray:
                return af3_modules.PairFormerIteration(
                    c.template_stack, gc, name="template_embedding_iteration"
                )(act=x, pair_mask=padding_mask_2d)

            step_fn = (
                hk.remat(template_iteration_fn)
                if self.remat_template
                else template_iteration_fn
            )
            template_stack = hk.experimental.layer_stack(c.template_stack.num_layer)(
                step_fn
            )
            act = template_stack(act)

        act = hm.LayerNorm(name="output_layer_norm")(act)
        return act


class _DifferentiableTemplateEmbedding(hk.Module):
    """Exact mirror of AF3 ``TemplateEmbedding`` with per-template & per-layer remat.

    Preserves the exact Haiku parameter scope layout of official ``TemplateEmbedding``
    without touching external read-only ``alphafold3`` sources. Rematerializing both
    each template scan step and each inner template PairFormer layer avoids retaining
    ``(num_templates, 2, N, N, ...)`` residuals across the 48-layer main PairFormer.
    """

    def __init__(
        self,
        config: template_modules.TemplateEmbedding.Config,
        global_config: af3_model_config.GlobalConfig,
        *,
        remat_template: bool = True,
        name: str = "template_embedding",
    ):
        super().__init__(name=name)
        self.config = config
        self.global_config = global_config
        self.remat_template = remat_template

    def __call__(
        self,
        query_embedding: jnp.ndarray,
        templates: af3_features.Templates,
        padding_mask_2d: jnp.ndarray,
        multichain_mask_2d: jnp.ndarray,
        key: jnp.ndarray,
    ) -> jnp.ndarray:
        c = self.config
        num_res, _, query_num_channels = query_embedding.shape
        num_templates = templates.aatype.shape[0]

        # Rematerialize only the outer template scan. Nesting another remat
        # inside layer_stack changed the logits across JAX compilation graphs.
        template_embedder = _DifferentiableSingleTemplateEmbedding(
            c, self.global_config, remat_template=False
        )
        subkeys = jnp.array(jax.random.split(key, num_templates))

        def scan_fn(carry: jnp.ndarray, x: tuple[af3_features.Templates, jnp.ndarray]):
            tpl_i, key_i = x
            emb = template_embedder(
                query_embedding, tpl_i, padding_mask_2d, multichain_mask_2d, key_i
            )
            return carry + emb, None

        step_scan = hk.remat(scan_fn) if self.remat_template else scan_fn
        scan_init = jnp.zeros((num_res, num_res, c.num_channels), dtype=query_embedding.dtype)
        summed_template_embeddings, _ = hk.scan(step_scan, scan_init, (templates, subkeys))

        embedding = summed_template_embeddings / (1e-7 + num_templates)
        embedding = jax.nn.relu(embedding)
        embedding = hm.Linear(
            query_num_channels, initializer="relu", name="output_linear"
        )(embedding)
        return embedding


class _DifferentiableEvoformer(hk.Module):
    """Exact mirror of AF3 ``Evoformer`` with differentiable query-MSA injection and remat."""

    def __init__(
        self,
        config: af3_evoformer.Evoformer.Config,
        global_config: af3_model_config.GlobalConfig,
        *,
        msa_query_grad: bool,
        remat_pairformer: bool,
        remat_msa_stack: bool = False,
        remat_template: bool = False,
        msa_sampling: MsaSamplingMode = "af3",
        name: str = "evoformer",
    ):
        super().__init__(name=name)
        if not isinstance(msa_sampling, str) or msa_sampling not in VALID_MSA_SAMPLING_MODES:
            raise ValueError(
                f"msa_sampling must be one of {sorted(VALID_MSA_SAMPLING_MODES)}, got {msa_sampling!r}."
            )
        self.config = config
        self.global_config = global_config
        self.msa_query_grad = msa_query_grad
        self.remat_pairformer = remat_pairformer
        self.remat_msa_stack = bool(remat_msa_stack)
        self.remat_template = bool(remat_template)
        self.msa_sampling: MsaSamplingMode = msa_sampling

    def _relative_encoding(
        self,
        batch: _TrunkBatchShim,
        pair_activations: jnp.ndarray,
    ) -> jnp.ndarray:
        rel_feat = af3_featurization.create_relative_encoding(
            seq_features=batch.token_features,  # type: ignore[arg-type]
            max_relative_idx=self.config.max_relative_idx,
            max_relative_chain=self.config.max_relative_chain,
        )
        rel_feat = rel_feat.astype(pair_activations.dtype)
        return pair_activations + hm.Linear(
            self.config.pair_channel, name="position_activations"
        )(rel_feat)

    @hk.transparent
    def _seq_pair_embedding(
        self,
        token_mask: jnp.ndarray,
        target_feat: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        left_single = hm.Linear(self.config.pair_channel, name="left_single")(
            target_feat
        )[:, None]
        right_single = hm.Linear(self.config.pair_channel, name="right_single")(
            target_feat
        )[None]
        dtype = left_single.dtype
        pair_activations = left_single + right_single
        pair_mask = (token_mask[:, None] * token_mask[None, :]).astype(dtype)
        return pair_activations, pair_mask

    @hk.transparent
    def _embed_bonds(
        self,
        batch: _TrunkBatchShim,
        pair_activations: jnp.ndarray,
        *,
        precomputed_contact_matrix: jnp.ndarray | None = None,
    ) -> jnp.ndarray:
        if precomputed_contact_matrix is not None:
            contact_matrix = precomputed_contact_matrix
        else:
            num_tokens = batch.token_features.token_index.shape[0]
            contact_matrix = jnp.zeros((num_tokens, num_tokens), dtype=jnp.float32)

            poly = batch.polymer_ligand_bond_info.tokens_to_polymer_ligand_bonds
            gather_idxs_pl = poly.gather_idxs * (
                poly.gather_mask.prod(axis=1).astype(poly.gather_idxs.dtype)[:, None]
            )

            lig = batch.ligand_ligand_bond_info.tokens_to_ligand_ligand_bonds
            gather_idxs_ll = lig.gather_idxs * (
                lig.gather_mask.prod(axis=1).astype(lig.gather_idxs.dtype)[:, None]
            )

            gather_idxs = jnp.concatenate([gather_idxs_pl, gather_idxs_ll])
            contact_matrix = contact_matrix.at[
                gather_idxs[:, 0], gather_idxs[:, 1]
            ].set(1.0)
            contact_matrix = contact_matrix.at[0, 0].set(0.0)

        bonds_act = hm.Linear(self.config.pair_channel, name="bond_embedding")(
            contact_matrix[:, :, None].astype(pair_activations.dtype)
        )
        return pair_activations + bonds_act

    @hk.transparent
    def _embed_template_pair(
        self,
        batch: _TrunkBatchShim,
        pair_activations: jnp.ndarray,
        pair_mask: jnp.ndarray,
        key: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        dtype = pair_activations.dtype
        key, subkey = jax.random.split(key)
        template_module = (
            _DifferentiableTemplateEmbedding(
                self.config.template, self.global_config, remat_template=True
            )
            if self.remat_template
            else template_modules.TemplateEmbedding(
                self.config.template, self.global_config
            )
        )
        asym_id = batch.token_features.asym_id
        multichain_mask = (asym_id[:, None] == asym_id[None, :]).astype(dtype)
        template_act = template_module(
            query_embedding=pair_activations,
            templates=batch.templates,
            multichain_mask_2d=multichain_mask,
            padding_mask_2d=pair_mask,
            key=subkey,
        )
        return pair_activations + template_act, key

    @hk.transparent
    def _embed_process_msa(
        self,
        aux: StepFeaturesAux,
        msa_query_seq_32: jnp.ndarray,
        pair_activations: jnp.ndarray,
        pair_mask: jnp.ndarray,
        key: jnp.ndarray,
        target_feat: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        dtype = pair_activations.dtype
        # Strict MSA bucket check (never silently shorten num_msa).
        msa_bucket = int(aux.msa_static_rows.shape[0])
        if msa_bucket < int(self.config.num_msa):
            raise ValueError(
                f"msa_bucket={msa_bucket} is smaller than configured num_msa={self.config.num_msa}; "
                "official AF3 padding requires msa_bucket >= num_msa."
            )

        if self.msa_sampling == "af3":
            # Exact AF3 shuffle_msa RNG consumption and logits (featurization.py:259-277).
            key, sample_key = jax.random.split(key)
            logits = (jnp.clip(jnp.sum(aux.msa_mask, axis=-1), 0.0, 1.0) - 1.0) * 1e6
            index_order = af3_featurization.gumbel_argsort_sample_idx(sample_key, logits)
            trunc_idx = index_order[: self.config.num_msa]

            rows_trunc = aux.msa_static_rows[trunc_idx]
            del_trunc = aux.deletion_matrix[trunc_idx]
            mask_trunc = aux.msa_mask[trunc_idx]
            is_query_trunc = aux.is_query_cell[trunc_idx]
        elif self.msa_sampling == "fixed":
            # Fixed-MSA mode: background MSA rows were deterministically selected ONCE at
            # Tier 0 per (root_seed, state_id) with valid rows packed contiguously before
            # trailing padding. Reuse the exact prefix [:num_msa] across steps, recycles,
            # scoring, forward/backward recomputation, and resume without per-recycle
            # shuffle_msa resampling, while keeping dynamic query injection & other RNG intact.
            rows_trunc = aux.msa_static_rows[: self.config.num_msa]
            del_trunc = aux.deletion_matrix[: self.config.num_msa]
            mask_trunc = aux.msa_mask[: self.config.num_msa]
            is_query_trunc = aux.is_query_cell[: self.config.num_msa]
        else:
            raise ValueError(f"Unsupported msa_sampling: {self.msa_sampling!r}.")

        # Build static one-hot and inject differentiable query sequence ONLY on
        # (is_query_cell & editable_token_mask[None, :]).
        msa_1hot = jax.nn.one_hot(
            rows_trunc, AF3_MSA_ONEHOT_DIM, dtype=msa_query_seq_32.dtype
        )
        query_32 = (
            msa_query_seq_32
            if self.msa_query_grad
            else jax.lax.stop_gradient(msa_query_seq_32)
        )
        inject_mask = is_query_trunc & aux.editable_token_mask[None, :]
        msa_1hot = jnp.where(inject_mask[..., None], query_32[None, :, :], msa_1hot)

        has_deletion = jnp.clip(del_trunc, 0.0, 1.0)[..., None].astype(msa_1hot.dtype)
        deletion_value = (jnp.arctan(del_trunc / 3.0) * (2.0 / jnp.pi))[..., None].astype(
            msa_1hot.dtype
        )
        msa_feat = jnp.concatenate([msa_1hot, has_deletion, deletion_value], axis=-1).astype(
            dtype
        )

        msa_activations = hm.Linear(self.config.msa_channel, name="msa_activations")(
            msa_feat
        )
        msa_activations += hm.Linear(
            self.config.msa_channel, name="extra_msa_target_feat"
        )(target_feat)[None]
        msa_mask = mask_trunc.astype(dtype)

        evoformer_input = {"msa": msa_activations, "pair": pair_activations}
        masks = {"msa": msa_mask, "pair": pair_mask}

        def evoformer_fn(x):
            return af3_modules.EvoformerIteration(
                self.config.msa_stack, self.global_config, name="msa_stack"
            )(activations=x, masks=masks)

        msa_step_fn = hk.remat(evoformer_fn) if self.remat_msa_stack else evoformer_fn
        evoformer_stack = hk.experimental.layer_stack(self.config.msa_stack.num_layer)(
            msa_step_fn
        )
        evoformer_output = evoformer_stack(evoformer_input)
        return evoformer_output["pair"], key

    def __call__(
        self,
        batch: _TrunkBatchShim,
        aux: StepFeaturesAux,
        msa_query_seq_32: jnp.ndarray,
        prev: dict[str, jnp.ndarray],
        target_feat: jnp.ndarray,
        key: jnp.ndarray,
    ) -> dict[str, jnp.ndarray]:
        dtype = jnp.bfloat16 if self.global_config.bfloat16 == "all" else jnp.float32
        seq_mask = batch.token_features.mask.astype(dtype)

        with af3_utils.bfloat16_context():
            pair_activations, pair_mask = self._seq_pair_embedding(
                batch.token_features.mask, target_feat
            )
            pair_activations += hm.Linear(
                pair_activations.shape[-1],
                name="prev_embedding",
                initializer=self.global_config.final_init,
            )(
                hm.LayerNorm(name="prev_embedding_layer_norm")(
                    prev["pair"].astype(pair_activations.dtype)
                )
            )
            pair_activations = self._relative_encoding(batch, pair_activations)
            pair_activations = self._embed_bonds(
                batch,
                pair_activations,
                precomputed_contact_matrix=aux.bond_contact_matrix,
            )
            pair_activations, key = self._embed_template_pair(
                batch=batch,
                pair_activations=pair_activations,
                pair_mask=pair_mask,
                key=key,
            )
            pair_activations, key = self._embed_process_msa(
                aux=aux,
                msa_query_seq_32=msa_query_seq_32,
                pair_activations=pair_activations,
                pair_mask=pair_mask,
                key=key,
                target_feat=target_feat,
            )
            del key

            single_activations = hm.Linear(
                self.config.seq_channel, name="single_activations"
            )(target_feat)
            single_activations += hm.Linear(
                single_activations.shape[-1],
                name="prev_single_embedding",
                initializer=self.global_config.final_init,
            )(
                hm.LayerNorm(name="prev_single_embedding_layer_norm")(
                    prev["single"].astype(single_activations.dtype)
                )
            )

            def pairformer_fn(x):
                pairformer_iteration = af3_modules.PairFormerIteration(
                    self.config.pairformer,
                    self.global_config,
                    with_single=True,
                    name="trunk_pairformer",
                )
                pair_act, single_act = x
                return pairformer_iteration(
                    act=pair_act,
                    single_act=single_act,
                    pair_mask=pair_mask,
                    seq_mask=seq_mask,
                )

            step_fn = hk.remat(pairformer_fn) if self.remat_pairformer else pairformer_fn
            pairformer_stack = hk.experimental.layer_stack(
                self.config.pairformer.num_layer
            )(step_fn)
            pair_activations, single_activations = pairformer_stack(
                (pair_activations, single_activations)
            )
            return {
                "single": single_activations,
                "pair": pair_activations,
                "target_feat": target_feat,
            }


def _finalize_distogram_outputs(
    dgram_raw: Mapping[str, jax.Array],
    *,
    num_tokens: int,
    output_dtype: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute distogram probabilities from raw FP32 logits before explicit output cast.

    Official ``DistogramHead`` computes both ``probs`` and ``contact_probs`` from
    raw FP32 logits; computing ``probs`` in FP32 prior to casting ``logits`` and
    ``probs`` to ``output_dtype`` prevents softmaxing pre-rounded ``bfloat16``
    logits under optional ``output_dtype='bfloat16'``, while leaving default
    ``output_dtype='float32'`` bit-identical.
    """
    logits_fp32 = dgram_raw["distogram"][:num_tokens, :num_tokens, :].astype(jnp.float32)
    probs_fp32 = jax.nn.softmax(logits_fp32, axis=-1)
    logits = logits_fp32.astype(output_dtype)
    probs = probs_fp32.astype(output_dtype)
    bin_edges = dgram_raw["bin_edges"].astype(output_dtype)
    contact_probs = dgram_raw["contact_probs"][:num_tokens, :num_tokens].astype(output_dtype)
    return logits, probs, bin_edges, contact_probs


class _AF3DistogramModule(hk.Module):
    """Zero-Diffusion AF3 Trunk + Distogram Haiku module (scope root: ``diffuser``)."""

    def __init__(
        self,
        evo_config: af3_evoformer.Evoformer.Config,
        disto_config: distogram_head.DistogramHead.Config,
        global_config: af3_model_config.GlobalConfig,
        *,
        num_tokens: int,
        recycles: int,
        recycle_grad_mode: RecycleGradMode,
        msa_query_grad: bool,
        remat_pairformer: bool,
        remat_recycle: bool,
        remat_msa_stack: bool = False,
        remat_template: bool = False,
        output_dtype: jnp.dtype,
        return_aux_embeddings: bool,
        msa_sampling: MsaSamplingMode = "af3",
        name: str = "diffuser",
    ):
        super().__init__(name=name)
        self.evo_config = evo_config
        self.disto_config = disto_config
        self.global_config = global_config
        self.num_tokens = num_tokens
        self.recycles = recycles
        self.recycle_grad_mode = recycle_grad_mode
        self.msa_query_grad = msa_query_grad
        self.remat_pairformer = remat_pairformer
        self.remat_recycle = remat_recycle
        self.remat_msa_stack = bool(remat_msa_stack)
        self.remat_template = bool(remat_template)
        self.output_dtype = output_dtype
        self.return_aux_embeddings = return_aux_embeddings
        self.msa_sampling: MsaSamplingMode = msa_sampling

    def __call__(
        self,
        diff: StepFeaturesDiff,
        aux: StepFeaturesAux,
        atoms: AtomFeaturesNumeric,
        identity: IdentityNumeric,
    ) -> tuple[ForwardOutputNumeric, ForwardOutputNonDiff]:
        # Exact entry RNG draw matching official Model.__call__ (model.py:275-276).
        key = hk.next_rng_key()
        batch = _build_trunk_batch_shim(aux, atoms, identity)
        dtype = jnp.bfloat16 if self.global_config.bfloat16 == "all" else jnp.float32

        # Differentiable target_feat + deterministic atom_cross_att_encoder
        # (direct child of 'diffuser' -> exact 'diffuser/evoformer_conditioning_*' scopes).
        with af3_utils.bfloat16_context():
            seq_target_feat = jnp.concatenate(
                [
                    diff.aatype_feat,
                    diff.profile,
                    aux.deletion_mean[..., None].astype(diff.aatype_feat.dtype),
                ],
                axis=-1,
            ).astype(dtype)

            enc = atom_cross_attention.atom_cross_att_encoder(
                token_atoms_act=None,
                trunk_single_cond=None,
                trunk_pair_cond=None,
                config=self.evo_config.per_atom_conditioning,
                global_config=self.global_config,
                batch=batch,  # type: ignore[arg-type]
                name="evoformer_conditioning",
            )
            target_feat = jnp.concatenate([seq_target_feat, enc.token_act], axis=-1).astype(
                dtype
            )

        evoformer = _DifferentiableEvoformer(
            self.evo_config,
            self.global_config,
            msa_query_grad=self.msa_query_grad,
            remat_pairformer=self.remat_pairformer,
            remat_msa_stack=self.remat_msa_stack,
            remat_template=self.remat_template,
            msa_sampling=self.msa_sampling,
            name="evoformer",
        )

        token_bucket = int(diff.aatype_feat.shape[0])
        init_prev = {
            "pair": jnp.zeros(
                (token_bucket, token_bucket, self.evo_config.pair_channel),
                dtype=jnp.float32,
            ),
            "single": jnp.zeros(
                (token_bucket, self.evo_config.seq_channel),
                dtype=jnp.float32,
            ),
            "target_feat": target_feat,
        }

        def run_one_iteration(
            prev_in: dict[str, jnp.ndarray],
            rng_in: jnp.ndarray,
            msa_q_in: jnp.ndarray,
            tf_in: jnp.ndarray,
        ) -> tuple[dict[str, jnp.ndarray], jnp.ndarray]:
            rng_next, subkey = jax.random.split(rng_in)
            emb = evoformer(
                batch=batch,
                aux=aux,
                msa_query_seq_32=msa_q_in,
                prev=prev_in,
                target_feat=tf_in,
                key=subkey,
            )
            emb_fp32 = {
                "pair": emb["pair"].astype(jnp.float32),
                "single": emb["single"].astype(jnp.float32),
                "target_feat": emb["target_feat"],
            }
            return emb_fp32, rng_next

        if self.recycles == 0:
            embeddings, _ = run_one_iteration(
                init_prev, key, diff.msa_query_seq_32, target_feat
            )
        elif self.recycle_grad_mode == "full":
            def scan_body(carry, _):
                prev_c, rng_c = carry
                next_prev, next_rng = run_one_iteration(
                    prev_c, rng_c, diff.msa_query_seq_32, target_feat
                )
                return (next_prev, next_rng), None

            body_fn = hk.remat(scan_body) if self.remat_recycle else scan_body
            (embeddings, _), _ = hk.scan(
                body_fn, (init_prev, key), xs=None, length=self.recycles + 1
            )
        elif self.recycle_grad_mode == "last_only":
            msa_q_detached = jax.lax.stop_gradient(diff.msa_query_seq_32)
            tf_detached = jax.lax.stop_gradient(target_feat)
            init_prev_detached = jax.lax.stop_gradient(init_prev)

            def prefix_body(carry, _):
                prev_c, rng_c = carry
                next_prev, next_rng = run_one_iteration(
                    prev_c, rng_c, msa_q_detached, tf_detached
                )
                return (jax.lax.stop_gradient(next_prev), next_rng), None

            (prev_after_prefix, key_after_prefix), _ = hk.scan(
                prefix_body,
                (init_prev_detached, key),
                xs=None,
                length=self.recycles,
            )
            frozen_prev = jax.lax.stop_gradient(prev_after_prefix)
            embeddings, _ = run_one_iteration(
                frozen_prev, key_after_prefix, diff.msa_query_seq_32, target_feat
            )
        else:
            raise ValueError(f"Unsupported recycle_grad_mode: {self.recycle_grad_mode!r}")

        # Official DistogramHead (zero DiffusionHead, zero ConfidenceHead).
        dgram_raw = distogram_head.DistogramHead(
            self.disto_config, self.global_config, name="distogram_head"
        )(batch, embeddings, return_distogram=True)  # type: ignore[arg-type]

        t = self.num_tokens
        logits, probs, bin_edges, contact_probs = _finalize_distogram_outputs(
            dgram_raw,
            num_tokens=t,
            output_dtype=self.output_dtype,
        )

        seq_mask_t = aux.token_mask[:t].astype(jnp.bool_)
        pair_valid_mask = seq_mask_t[:, None] & seq_mask_t[None, :]
        finite_ok = (
            jnp.all(jnp.isfinite(logits))
            & jnp.all(jnp.isfinite(probs))
            & jnp.all(jnp.isfinite(contact_probs))
        )

        if self.return_aux_embeddings:
            single_emb = embeddings["single"][:t, :].astype(self.output_dtype)
            pair_emb = embeddings["pair"][:t, :t, :].astype(self.output_dtype)
            finite_ok = finite_ok & jnp.all(jnp.isfinite(single_emb)) & jnp.all(jnp.isfinite(pair_emb))
            aux_diff: tuple[Any, ...] = (pair_emb, single_emb)
        else:
            aux_diff = ()

        return (
            ForwardOutputNumeric(
                logits=logits,
                probs=probs,
                contact_probs=contact_probs,
                aux_diff=aux_diff,
            ),
            ForwardOutputNonDiff(
                bin_edges=bin_edges,
                pair_valid_mask=pair_valid_mask,
                finite_ok=finite_ok,
            ),
        )


class _AF3InitModule(hk.Module):
    """Entry RNG draw + differentiable ``target_feat`` + ``atom_cross_att_encoder`` (scope ``diffuser``)."""

    def __init__(
        self,
        evo_config: af3_evoformer.Evoformer.Config,
        global_config: af3_model_config.GlobalConfig,
        name: str = "diffuser",
    ):
        super().__init__(name=name)
        self.evo_config = evo_config
        self.global_config = global_config

    def __call__(
        self,
        diff: StepFeaturesDiff,
        aux: StepFeaturesAux,
        atoms: AtomFeaturesNumeric,
        identity: IdentityNumeric,
    ) -> tuple[jax.Array, jax.Array]:
        key = hk.next_rng_key()
        batch = _build_trunk_batch_shim(aux, atoms, identity)
        dtype = jnp.bfloat16 if self.global_config.bfloat16 == "all" else jnp.float32
        with af3_utils.bfloat16_context():
            seq_target_feat = jnp.concatenate(
                [
                    diff.aatype_feat,
                    diff.profile,
                    aux.deletion_mean[..., None].astype(diff.aatype_feat.dtype),
                ],
                axis=-1,
            ).astype(dtype)
            enc = atom_cross_attention.atom_cross_att_encoder(
                token_atoms_act=None,
                trunk_single_cond=None,
                trunk_pair_cond=None,
                config=self.evo_config.per_atom_conditioning,
                global_config=self.global_config,
                batch=batch,  # type: ignore[arg-type]
                name="evoformer_conditioning",
            )
            target_feat = jnp.concatenate([seq_target_feat, enc.token_act], axis=-1).astype(dtype)
        return target_feat, key


class _AF3OneRecycleModule(hk.Module):
    """Single Evoformer recycle body (scope ``diffuser/evoformer``; explicit ``subkey``, zero ``hk.next_rng_key``)."""

    def __init__(
        self,
        evo_config: af3_evoformer.Evoformer.Config,
        global_config: af3_model_config.GlobalConfig,
        *,
        msa_query_grad: bool,
        remat_pairformer: bool,
        remat_msa_stack: bool = False,
        remat_template: bool = False,
        msa_sampling: MsaSamplingMode = "af3",
        name: str = "diffuser",
    ):
        super().__init__(name=name)
        self.evo_config = evo_config
        self.global_config = global_config
        self.msa_query_grad = msa_query_grad
        self.remat_pairformer = remat_pairformer
        self.remat_msa_stack = bool(remat_msa_stack)
        self.remat_template = bool(remat_template)
        self.msa_sampling: MsaSamplingMode = msa_sampling

    def __call__(
        self,
        prev_pair: jax.Array,
        prev_single: jax.Array,
        msa_query_seq_32: jax.Array,
        target_feat: jax.Array,
        aux: StepFeaturesAux,
        atoms: AtomFeaturesNumeric | None,
        identity: IdentityNumeric,
        subkey: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        batch = _build_trunk_batch_shim(aux, atoms, identity)
        evoformer = _DifferentiableEvoformer(
            self.evo_config,
            self.global_config,
            msa_query_grad=self.msa_query_grad,
            remat_pairformer=self.remat_pairformer,
            remat_msa_stack=self.remat_msa_stack,
            remat_template=self.remat_template,
            msa_sampling=self.msa_sampling,
            name="evoformer",
        )
        emb = evoformer(
            batch=batch,
            aux=aux,
            msa_query_seq_32=msa_query_seq_32,
            prev={"pair": prev_pair, "single": prev_single, "target_feat": target_feat},
            target_feat=target_feat,
            key=subkey,
        )
        return emb["pair"].astype(jnp.float32), emb["single"].astype(jnp.float32)


class _AF3HeadModule(hk.Module):
    """Official ``DistogramHead`` + output finalization (scope ``diffuser/distogram_head``)."""

    def __init__(
        self,
        disto_config: distogram_head.DistogramHead.Config,
        global_config: af3_model_config.GlobalConfig,
        *,
        num_tokens: int,
        output_dtype: jnp.dtype,
        return_aux_embeddings: bool,
        name: str = "diffuser",
    ):
        super().__init__(name=name)
        self.disto_config = disto_config
        self.global_config = global_config
        self.num_tokens = num_tokens
        self.output_dtype = output_dtype
        self.return_aux_embeddings = return_aux_embeddings

    def __call__(
        self,
        emb_pair: jax.Array,
        emb_single: jax.Array,
        aux: StepFeaturesAux,
        atoms: AtomFeaturesNumeric | None,
        identity: IdentityNumeric,
    ) -> tuple[ForwardOutputNumeric, ForwardOutputNonDiff]:
        batch = _build_trunk_batch_shim(aux, atoms, identity)
        embeddings = {"pair": emb_pair, "single": emb_single}
        dgram_raw = distogram_head.DistogramHead(
            self.disto_config, self.global_config, name="distogram_head"
        )(batch, embeddings, return_distogram=True)  # type: ignore[arg-type]

        t = self.num_tokens
        logits, probs, bin_edges, contact_probs = _finalize_distogram_outputs(
            dgram_raw,
            num_tokens=t,
            output_dtype=self.output_dtype,
        )

        seq_mask_t = aux.token_mask[:t].astype(jnp.bool_)
        pair_valid_mask = seq_mask_t[:, None] & seq_mask_t[None, :]
        finite_ok = (
            jnp.all(jnp.isfinite(logits))
            & jnp.all(jnp.isfinite(probs))
            & jnp.all(jnp.isfinite(contact_probs))
        )

        if self.return_aux_embeddings:
            single_emb = emb_single[:t, :].astype(self.output_dtype)
            pair_emb = emb_pair[:t, :t, :].astype(self.output_dtype)
            finite_ok = finite_ok & jnp.all(jnp.isfinite(single_emb)) & jnp.all(jnp.isfinite(pair_emb))
            aux_diff: tuple[Any, ...] = (pair_emb, single_emb)
        else:
            aux_diff = ()

        return (
            ForwardOutputNumeric(
                logits=logits,
                probs=probs,
                contact_probs=contact_probs,
                aux_diff=aux_diff,
            ),
            ForwardOutputNonDiff(
                bin_edges=bin_edges,
                pair_valid_mask=pair_valid_mask,
                finite_ok=finite_ok,
            ),
        )


# ---------------------------------------------------------------------------
# Public AF3Adapter with Tier 1b Compilation Cache (zero dynamic digests in key)
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class _CrossStepDetachedPrefixEntry:
    """Single-slot per-state detached-prefix cache entry for strict identical-input last_only reuse."""

    config_key: tuple[Any, ...]
    diff_primal: StepFeaturesDiff
    aux: StepFeaturesAux
    atoms: AtomFeaturesNumeric
    identity: IdentityNumeric
    rng_key_dtype: str
    rng_key_data: jax.Array
    prefix: tuple[jax.Array, jax.Array, jax.Array]


def _unwrap_concrete_pytree(tree: Any) -> tuple[Any, bool]:
    """Return ``(concrete_tree, is_concrete)`` without allocating a new wrapper if already concrete."""
    leaves = jax.tree_util.tree_leaves(tree)
    if not any(isinstance(x, jax.core.Tracer) for x in leaves):
        return tree, True
    unwrapped = jax.tree_util.tree_map(jax.lax.stop_gradient, tree)
    if any(isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves(unwrapped)):
        return unwrapped, False
    return unwrapped, True


def _leaf_bit_equal_expr(a: jax.Array, b: jax.Array) -> jax.Array:
    dt = a.dtype
    if dt in (jnp.float16, jnp.bfloat16):
        return jnp.all(
            jnp.equal(
                jax.lax.bitcast_convert_type(a, jnp.uint16),
                jax.lax.bitcast_convert_type(b, jnp.uint16),
            )
        )
    if dt == jnp.float32:
        return jnp.all(
            jnp.equal(
                jax.lax.bitcast_convert_type(a, jnp.uint32),
                jax.lax.bitcast_convert_type(b, jnp.uint32),
            )
        )
    if dt == jnp.float64:
        return jnp.all(
            jnp.equal(
                jax.lax.bitcast_convert_type(a, jnp.uint64),
                jax.lax.bitcast_convert_type(b, jnp.uint64),
            )
        )
    return jnp.all(jnp.equal(a, b))


def _leaf_finite_and_bit_equal_expr(a: jax.Array, b: jax.Array) -> jax.Array:
    dt = a.dtype
    if jnp.issubdtype(dt, jnp.floating):
        return jnp.all(jnp.isfinite(a)) & _leaf_bit_equal_expr(a, b)
    return jnp.all(jnp.equal(a, b))


@jax.jit
def _diff_and_rng_strict_finite_and_bit_equal(
    cur_diff: StepFeaturesDiff,
    prev_diff: StepFeaturesDiff,
    cur_rng: jax.Array,
    prev_rng: jax.Array,
) -> jax.Array:
    return (
        _leaf_finite_and_bit_equal_expr(cur_diff.aatype_feat, prev_diff.aatype_feat)
        & _leaf_finite_and_bit_equal_expr(cur_diff.profile, prev_diff.profile)
        & _leaf_finite_and_bit_equal_expr(cur_diff.msa_query_seq_32, prev_diff.msa_query_seq_32)
        & _leaf_finite_and_bit_equal_expr(cur_rng, prev_rng)
    )


@jax.jit
def _check_diff_rng_hit_and_finite(
    cur_diff: StepFeaturesDiff,
    prev_diff: StepFeaturesDiff,
    cur_rng: jax.Array,
    prev_rng: jax.Array,
) -> jax.Array:
    """Return bool[2] = [hit_ok, cur_diff_finite] in ONE fused device launch and ONE sync."""
    cur_diff_fin = (
        jnp.all(jnp.isfinite(cur_diff.aatype_feat))
        & jnp.all(jnp.isfinite(cur_diff.profile))
        & jnp.all(jnp.isfinite(cur_diff.msa_query_seq_32))
    )
    hit_ok = (
        cur_diff_fin
        & _leaf_bit_equal_expr(cur_diff.aatype_feat, prev_diff.aatype_feat)
        & _leaf_bit_equal_expr(cur_diff.profile, prev_diff.profile)
        & _leaf_bit_equal_expr(cur_diff.msa_query_seq_32, prev_diff.msa_query_seq_32)
        & _leaf_finite_and_bit_equal_expr(cur_rng, prev_rng)
    )
    return jnp.stack([hit_ok, cur_diff_fin])


@jax.jit
def _pytree_floating_leaves_all_finite_jit(tree: Any) -> jax.Array:
    """Fused single-kernel finiteness check across all floating leaves of an arbitrary PyTree."""
    flags = [
        jnp.all(jnp.isfinite(leaf))
        for leaf in jax.tree_util.tree_leaves(tree)
        if getattr(leaf, "dtype", None) is not None and jnp.issubdtype(leaf.dtype, jnp.floating)
    ]
    if not flags:
        return jnp.asarray(True)
    acc = flags[0]
    for f in flags[1:]:
        acc = acc & f
    return acc


@jax.jit
def _pytrees_array_leaves_finite_and_bit_equal_jit(
    cur_arrs: tuple[jax.Array, ...],
    prev_arrs: tuple[jax.Array, ...],
) -> jax.Array:
    """Fused single-kernel finite + IEEE-754 bit-exact equality across all array leaves."""
    if not cur_arrs:
        return jnp.asarray(True)
    acc = _leaf_finite_and_bit_equal_expr(cur_arrs[0], prev_arrs[0])
    for a, b in zip(cur_arrs[1:], prev_arrs[1:]):
        acc = acc & _leaf_finite_and_bit_equal_expr(a, b)
    return acc


def _pytree_all_leaves_immutable_jax(tree: Any) -> bool:
    return all(isinstance(x, jax.Array) for x in jax.tree_util.tree_leaves(tree))


def _pytrees_strict_finite_and_bit_equal(
    cur: Any, prev: Any, *, prev_verified_finite: bool = False
) -> bool:
    # Fast-path O(1) identity check is valid ONLY when caller certifies prev was already
    # verified finite and holds a strong reference to an immutable jax.Array PyTree.
    if cur is prev and _pytree_all_leaves_immutable_jax(cur):
        return True if prev_verified_finite else _pytree_all_floating_leaves_finite(cur)
    cur_leaves, cur_def = jax.tree_util.tree_flatten(cur)
    prev_leaves, prev_def = jax.tree_util.tree_flatten(prev)
    if cur_def != prev_def or len(cur_leaves) != len(prev_leaves):
        return False
    cur_arrs: list[jax.Array] = []
    prev_arrs: list[jax.Array] = []
    for a, b in zip(cur_leaves, prev_leaves):
        if getattr(a, "shape", None) != getattr(b, "shape", None) or getattr(a, "dtype", None) != getattr(b, "dtype", None):
            return False
        if isinstance(a, (jax.Array, np.ndarray)) and isinstance(b, (jax.Array, np.ndarray)):
            cur_arrs.append(jnp.asarray(a))
            prev_arrs.append(jnp.asarray(b))
        elif type(a) is not type(b) or a != b:
            return False
    if not cur_arrs:
        return True
    return bool(_pytrees_array_leaves_finite_and_bit_equal_jit(tuple(cur_arrs), tuple(prev_arrs)))


def _pytree_all_floating_leaves_finite(tree: Any) -> bool:
    float_leaves = [
        jnp.asarray(leaf)
        for leaf in jax.tree_util.tree_leaves(tree)
        if getattr(leaf, "dtype", None) is not None and jnp.issubdtype(leaf.dtype, jnp.floating)
    ]
    if not float_leaves:
        return True
    return bool(_pytree_floating_leaves_all_finite_jit(tuple(float_leaves)))


_FAST_CUDA_POSTPROC_JIT_CACHE: dict[tuple[float, float, int, str], Any] = {}


def _get_fast_cuda_distogram_postprocess_jit(
    *,
    first_break: float,
    last_break: float,
    num_bins: int,
    output_dtype: Any,
) -> Any:
    """Return cached JIT-compiled distogram post-processing for Fast CUDA logits."""
    out_dt = jnp.dtype(output_dtype)
    key = (float(first_break), float(last_break), int(num_bins), str(out_dt))
    fn = _FAST_CUDA_POSTPROC_JIT_CACHE.get(key)
    if fn is not None:
        return fn
    fb = float(first_break)
    lb = float(last_break)
    nb = int(num_bins)
    contact_limit = float(distogram_head._CONTACT_THRESHOLD + distogram_head._CONTACT_EPSILON)

    @jax.jit
    def _postproc(logits_fp32: jax.Array, seq_mask_t: jax.Array):
        probs_fp32 = jax.nn.softmax(logits_fp32, axis=-1)
        breaks = jnp.linspace(fb, lb, nb - 1, dtype=jnp.float32)
        bin_tops = jnp.append(breaks, breaks[-1] + (breaks[-1] - breaks[-2]))
        is_contact_bin = (bin_tops <= contact_limit).astype(jnp.float32)
        pair_valid_mask = seq_mask_t[:, None] & seq_mask_t[None, :]
        contact_probs_fp32 = (
            jnp.einsum("ijk,k->ij", probs_fp32, is_contact_bin, precision=jax.lax.Precision.HIGHEST)
            * pair_valid_mask.astype(jnp.float32)
        )
        logits = logits_fp32.astype(out_dt)
        probs = probs_fp32.astype(out_dt)
        bin_edges = breaks.astype(out_dt)
        contact_probs = contact_probs_fp32.astype(out_dt)
        finite_ok = (
            jnp.all(jnp.isfinite(logits))
            & jnp.all(jnp.isfinite(probs))
            & jnp.all(jnp.isfinite(contact_probs))
        )
        return logits, probs, contact_probs, bin_edges, pair_valid_mask, finite_ok

    _FAST_CUDA_POSTPROC_JIT_CACHE[key] = _postproc
    return _postproc


class AF3Adapter:
    """Locked AF3 ``b2f3d45`` Trunk + Distogram differentiable adapter (``AF3AdapterProtocol``)."""

    def __init__(
        self,
        loaded_params: LoadedAF3Params,
        *,
        num_msa: int = 1024,
        msa_sampling: MsaSamplingMode = "af3",
        remat_pairformer: bool = True,
        remat_recycle: bool = True,
        remat_msa_stack: bool | None = None,
        remat_template: bool | None = None,
        compute_backend: ComputeBackend | None = None,
        execution_mode: ExecutionMode = "auto",
        implementation: Implementation | None = None,
        use_canonical_vjp_forward: bool = True,
        fast_cuda_disable_reason: str | None = None,
        cuda_prefix_precision: str | None = None,
        # Forward and backward use the same final-pass precision. If omitted,
        # balanced_cuda selects TF32 and fast selects BF16. Only CUDA paths
        # accept an explicit value (tf32, bf16 or fp32).
        cuda_grad_precision: str | None = None,
        cuda_allow_graph: bool | None = None,
        cuda_template_gradient: bool | None = None,
        _explicit_precision_tier: bool = False,
        _explicit_implementation: bool | None = None,
        _shared_fast_cuda_runtime: Any = None,
        _owns_fast_cuda_runtime: bool = True,
        _compiled_cache_maxsize: int = 16,
        _device_pack_cache_maxsize: int = 16,
    ):
        if not absl_flags.FLAGS.is_parsed():
            # Prevent tokamax lazy config from crashing on non-absl CLI/pytest argv (e.g. -v -o).
            absl_flags.FLAGS([sys.argv[0] if sys.argv else "hallucination_lab"], known_only=True)
        validate_af3_precision_policy(loaded_params.precision_policy)
        if not isinstance(msa_sampling, str) or msa_sampling not in VALID_MSA_SAMPLING_MODES:
            raise ValueError(
                f"msa_sampling must be one of {sorted(VALID_MSA_SAMPLING_MODES)}, got {msa_sampling!r}."
            )
        if not isinstance(execution_mode, str) or execution_mode not in VALID_EXECUTION_MODES:
            raise ValueError(
                f"execution_mode must be one of {sorted(VALID_EXECUTION_MODES)}, got {execution_mode!r}."
            )
        explicit_impl = (
            (implementation is not None)
            if _explicit_implementation is None
            else bool(_explicit_implementation)
        )
        plan = resolve_execution_plan(
            precision_tier=loaded_params.precision_policy.tier,
            execution_mode=execution_mode,
            implementation=implementation,
            explicit_compute_backend=compute_backend,
            explicit_precision_tier=bool(_explicit_precision_tier),
            explicit_implementation=explicit_impl,
            cuda_grad_precision=cuda_grad_precision,
        )
        eff_compute_backend: ComputeBackend = plan["effective_compute_backend"]
        default_m2_remat = eff_compute_backend == "pr2_m2"
        eff_remat_msa = default_m2_remat if remat_msa_stack is None else bool(remat_msa_stack)
        eff_remat_tpl = default_m2_remat if remat_template is None else bool(remat_template)
        if eff_compute_backend != "pr2_m2" and (eff_remat_msa or eff_remat_tpl):
            raise ValueError(
                f"compute_backend={eff_compute_backend!r} keeps the non-rematerialized MSA/template trunk "
                "path unchanged and does not allow enabling remat_msa_stack or remat_template; "
                "use compute_backend='pr2_m2'."
            )
        self.loaded_params = loaded_params
        self.precision_policy = loaded_params.precision_policy
        self.precision_tier: PrecisionTier = loaded_params.precision_policy.tier
        self.implementation: Implementation = plan["implementation"]
        self.cuda_grad_precision: CudaGradPrecision | None = plan["effective_cuda_grad_precision"]
        self.execution_mode: ExecutionMode = execution_mode
        self.num_msa = int(num_msa)
        self.msa_sampling: MsaSamplingMode = msa_sampling
        self.remat_pairformer = bool(remat_pairformer)
        self.remat_recycle = bool(remat_recycle)
        self.remat_msa_stack: bool = eff_remat_msa
        self.remat_template: bool = eff_remat_tpl
        self.compute_backend: ComputeBackend = eff_compute_backend
        self.use_canonical_vjp_forward: bool = bool(use_canonical_vjp_forward)
        self._evo_cfg, self._disto_cfg, self._global_cfg = _build_af3_configs(
            self.precision_policy,
            num_msa=self.num_msa,
            compute_backend=self.compute_backend,
        )
        self._fast_cuda_runtime: Any = None
        self._owns_fast_cuda_runtime: bool = bool(_owns_fast_cuda_runtime)
        self._cuda_init_fallback_reason: str | None = None
        self._cuda_profile: Any = None
        fast_cuda_info: dict[str, Any] | None = None
        if self.implementation in CUDA_IMPLEMENTATIONS and self.compute_backend == "pr2_m2":
            from hallucination_lab.core.sbp_cuda_fast import (  # noqa: PLC0415
                SbpCudaFastRuntime,
                build_fast_cuda_policy_info,
                cuda_profile_for_implementation,
            )

            profile = cuda_profile_for_implementation(
                self.implementation,
                fwd_precision=cuda_prefix_precision,
                grad_precision=self.cuda_grad_precision,
                allow_cuda_graph=cuda_allow_graph,
                template_gradient=cuda_template_gradient,
                deterministic=True,
            )
            self._cuda_profile = profile
            bundle = getattr(loaded_params, "fast_cuda_bundle", None)
            if fast_cuda_disable_reason is not None:
                self._cuda_init_fallback_reason = str(fast_cuda_disable_reason)
                fast_cuda_info = build_fast_cuda_policy_info(
                    None, fallback_reason=self._cuda_init_fallback_reason
                )
            elif bundle is not None and self.num_msa <= 1024:
                if _shared_fast_cuda_runtime is not None:
                    expected_rt_key = (
                        bundle.checkpoint_sha256,
                        bundle.manifest_sha256,
                        bundle.grad_lib_sha256,
                        bundle.fwd_lib_sha256,
                        int(getattr(_shared_fast_cuda_runtime, "device_id", 0)),
                        int(max(1024, self.num_msa)),
                        bool(profile.deterministic),
                        profile.fwd_precision.name,
                        profile.grad_precision.name,
                        bool(profile.allow_cuda_graph),
                        bool(profile.template_gradient),
                    )
                    if getattr(_shared_fast_cuda_runtime, "runtime_key", None) != expected_rt_key:
                        raise ValueError(
                            "Shared SbpCudaFastRuntime key mismatch for AF3Adapter view."
                        )
                    self._fast_cuda_runtime = _shared_fast_cuda_runtime
                else:
                    self._fast_cuda_runtime = SbpCudaFastRuntime(
                        bundle,
                        msa_cap=max(1024, self.num_msa),
                        deterministic=profile.deterministic,
                        fwd_precision=profile.fwd_precision,
                        grad_precision=profile.grad_precision,
                        allow_cuda_graph=profile.allow_cuda_graph,
                        template_gradient=profile.template_gradient,
                    )
                    self._owns_fast_cuda_runtime = True
                fast_cuda_info = build_fast_cuda_policy_info(
                    bundle,
                    deterministic=profile.deterministic,
                    profile=profile,
                )
            else:
                reason = (
                    f"num_msa_{self.num_msa}_exceeds_fast_cuda_cap_1024"
                    if (bundle is not None and self.num_msa > 1024)
                    else (
                        getattr(loaded_params, "fast_cuda_fallback_reason", None)
                        or "fast_cuda_bundle_unavailable"
                    )
                )
                self._cuda_init_fallback_reason = str(reason)
                fast_cuda_info = build_fast_cuda_policy_info(None, fallback_reason=reason)
        self.fast_cuda_active: bool = self._fast_cuda_runtime is not None
        # This adapter owns its host arrays, device packs and compiled functions.
        # In a batch, ResidentRuntime lends it weights and a shared CUDA runtime,
        # then clears detached prefixes and callback contexts at task boundaries.
        # close() releases native handles only when this adapter owns the runtime.
        self._fast_cuda_aux_np_cache: OrderedDict[int, tuple[Any, dict[str, np.ndarray], str, bool]] = OrderedDict()
        self._fast_cuda_atoms_np_cache: OrderedDict[int, tuple[Any, dict[str, np.ndarray], str, bool]] = OrderedDict()
        self._fast_cuda_ident_np_cache: OrderedDict[int, tuple[Any, dict[str, np.ndarray], str, bool]] = OrderedDict()
        self._fast_cuda_cuda_calls: int = 0
        self._fast_cuda_runtime_fallback_calls: int = 0
        self._fast_cuda_runtime_fallback_counts: dict[str, int] = {}
        self._fast_cuda_runtime_fallback_reasons: list[str] = []
        self._effective_kernel_policy = build_effective_kernel_policy(
            self.precision_policy,
            evo_cfg=self._evo_cfg,
            compute_backend=self.compute_backend,
            execution_mode=self.execution_mode,
            implementation=self.implementation,
            use_canonical_vjp_forward=self.use_canonical_vjp_forward,
            fast_cuda_info=fast_cuda_info,
        )
        if self.compute_backend == "pr2_m2":
            self._effective_kernel_policy["compute_backend"]["remat_msa_stack"] = self.remat_msa_stack
            self._effective_kernel_policy["compute_backend"]["remat_template"] = self.remat_template
        self._output_dtype = dtype_from_name(self.precision_policy.output_dtype)
        self._compiled_cache_maxsize: int = max(1, int(_compiled_cache_maxsize))
        self._raw_compiled_fns: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._stage_init_fns: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._stage_recycle_fns: OrderedDict[tuple[Any, ...], tuple[Any, Any]] = OrderedDict()
        self._stage_head_fns: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._compiled_fns: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._trace_counts: dict[tuple[Any, ...], int] = {}
        self._device_pack_cache_maxsize: int = max(1, int(_device_pack_cache_maxsize))
        self._dynamic_pack_cache_maxsize: int = 2
        self._atom_pack_cache: OrderedDict[str, AtomFeaturesNumeric] = OrderedDict()
        self._ident_pack_cache: OrderedDict[str, IdentityNumeric] = OrderedDict()
        self._aux_pack_cache: OrderedDict[tuple[Any, ...], tuple[StepFeaturesAux, tuple[Any, ...]]] = OrderedDict()
        self.enable_cross_step_detached_prefix_reuse: bool = (
            self.compute_backend in ACCELERATED_COMPUTE_BACKENDS and self.use_canonical_vjp_forward
        )
        self._last_detached_prefix_cache: dict[StateId, _CrossStepDetachedPrefixEntry] = {}
        self._detached_prefix_stats: dict[str, int] = {
            "hits": 0,
            "misses": 0,
            "stores": 0,
            "same_step_bypasses": 0,
            "non_concrete_bypasses": 0,
            "non_finite_rejects": 0,
        }

        # Pre-compute AuxOutputSkeleton for the two static aux shapes (empty vs single+pair).
        _, self._empty_aux_skeleton = split_aux_outputs({})
        _, self._emb_aux_skeleton = split_aux_outputs({
            "pair": np.zeros((1,), dtype=np.float32),
            "single": np.zeros((1,), dtype=np.float32),
        })

    @classmethod
    def from_weights(
        cls,
        model_path: str | Path,
        precision_policy: PrecisionPolicy | None = None,
        *,
        model_name: str | None = None,
        num_msa: int = 1024,
        msa_sampling: MsaSamplingMode = "af3",
        remat_pairformer: bool = True,
        remat_recycle: bool = True,
        remat_msa_stack: bool | None = None,
        remat_template: bool | None = None,
        compute_backend: ComputeBackend | None = None,
        execution_mode: ExecutionMode = "auto",
        implementation: Implementation | None = None,
        use_canonical_vjp_forward: bool = True,
        fast_cuda_dir: str | Path | None = None,
        fast_cuda_disable_reason: str | None = None,
        cuda_prefix_precision: str | None = None,
        cuda_grad_precision: str | None = None,
        cuda_allow_graph: bool | None = None,
        cuda_template_gradient: bool | None = None,
        _explicit_precision_tier: bool | None = None,
        _explicit_implementation: bool | None = None,
    ) -> AF3Adapter:
        explicit_tier = (
            (precision_policy is not None)
            if _explicit_precision_tier is None
            else bool(_explicit_precision_tier)
        )
        explicit_impl = (
            (implementation is not None)
            if _explicit_implementation is None
            else bool(_explicit_implementation)
        )
        if precision_policy is None:
            if implementation == "native":
                policy = PrecisionPolicy.native_af3()
            elif implementation == "fast":
                policy = PrecisionPolicy.fast_af3()
            elif implementation in ("balanced_cuda", "balanced_jax"):
                policy = PrecisionPolicy.balanced_af3()
            else:
                default_fw_tier = resolve_default_precision_tier(
                    explicit_precision_tier=explicit_tier,
                    explicit_implementation=explicit_impl,
                    explicit_cuda_grad_precision=(cuda_grad_precision is not None),
                    explicit_compute_backend=compute_backend,
                )
                policy = (
                    PrecisionPolicy.native_af3()
                    if default_fw_tier == "native"
                    else PrecisionPolicy.balanced_af3()
                )
        else:
            policy = precision_policy
        validate_af3_precision_policy(policy)
        _, eff_impl = resolve_tier_and_implementation(
            precision_tier=policy.tier,
            implementation=implementation,
        )
        # Validate execution-plan conflicts before loading multi-GB weights.
        resolve_execution_plan(
            precision_tier=policy.tier,
            execution_mode=execution_mode,
            implementation=eff_impl,
            explicit_compute_backend=compute_backend,
            explicit_precision_tier=explicit_tier,
            explicit_implementation=explicit_impl,
            cuda_grad_precision=cuda_grad_precision,
        )
        eff_disable = fast_cuda_disable_reason
        if eff_disable is None and eff_impl in CUDA_IMPLEMENTATIONS and int(num_msa) > 1024:
            eff_disable = f"num_msa_{int(num_msa)}_exceeds_fast_cuda_cap_1024"
        loaded = load_af3_distogram_params(
            model_path=model_path,
            precision_policy=policy,
            model_name=model_name,
            implementation=eff_impl,
            fast_cuda_dir=fast_cuda_dir,
            fast_cuda_disable_reason=eff_disable,
        )
        return cls(
            loaded,
            num_msa=num_msa,
            msa_sampling=msa_sampling,
            remat_pairformer=remat_pairformer,
            remat_recycle=remat_recycle,
            remat_msa_stack=remat_msa_stack,
            remat_template=remat_template,
            compute_backend=compute_backend,
            execution_mode=execution_mode,
            implementation=eff_impl,
            use_canonical_vjp_forward=use_canonical_vjp_forward,
            fast_cuda_disable_reason=eff_disable,
            cuda_prefix_precision=cuda_prefix_precision,
            cuda_grad_precision=cuda_grad_precision,
            cuda_allow_graph=cuda_allow_graph,
            cuda_template_gradient=cuda_template_gradient,
            _explicit_precision_tier=explicit_tier,
            _explicit_implementation=explicit_impl,
        )

    @property
    def effective_kernel_policy(self) -> dict[str, Any]:
        """Pure-host copy of effective AF3 trunk kernel & precision configuration."""
        return copy.deepcopy(self._effective_kernel_policy)

    @property
    def compile_key_count(self) -> int:
        """Number of distinct Tier 1b compiled buckets/configurations cached."""
        return len(self._compiled_fns)

    @property
    def total_trace_count(self) -> int:
        """Total number of JAX JIT traces executed across all Tier 1b keys."""
        return sum(self._trace_counts.values())

    @property
    def trace_counts_by_key(self) -> Mapping[tuple[Any, ...], int]:
        return dict(self._trace_counts)

    @property
    def detached_prefix_cache_stats(self) -> dict[str, Any]:
        """Telemetry for single-slot per-state cross-step detached-prefix reuse (separate from ExactReplay)."""
        states = set(self._last_detached_prefix_cache.keys())
        if getattr(self, "_fast_cuda_runtime", None) is not None:
            states.update(self._fast_cuda_runtime.cached_prefix_states())
        return {
            **self._detached_prefix_stats,
            "cached_states": sorted(states),
        }

    def clear_detached_prefix_cache(self) -> None:
        """Drop all cached cross-step detached prefix boundaries (e.g. on param/task/cold-compile reset)."""
        self._last_detached_prefix_cache.clear()
        if getattr(self, "_fast_cuda_runtime", None) is not None:
            self._fast_cuda_runtime.clear_prefix_cache()

    def clear_task_caches(
        self,
        *,
        clear_device_packs: bool = False,
        clear_compiled: bool = False,
    ) -> None:
        """Drop per-task transient caches while preserving resident weights and compatible graphs."""
        self.clear_detached_prefix_cache()
        if clear_device_packs:
            self._atom_pack_cache.clear()
            self._ident_pack_cache.clear()
            self._aux_pack_cache.clear()
            self._fast_cuda_aux_np_cache.clear()
            self._fast_cuda_atoms_np_cache.clear()
            self._fast_cuda_ident_np_cache.clear()
        if clear_compiled:
            self._compiled_fns.clear()
            self._raw_compiled_fns.clear()
            self._stage_init_fns.clear()
            self._stage_recycle_fns.clear()
            self._stage_head_fns.clear()
            pr2_caches = getattr(self, "_pr2_bwd_caches", None)
            if isinstance(pr2_caches, tuple):
                for c in pr2_caches:
                    if hasattr(c, "clear"):
                        c.clear()

    def close(self) -> None:
        """Drop transient caches and close the CUDA runtime if this adapter owns it."""
        self.clear_task_caches(clear_device_packs=True, clear_compiled=False)
        rt = getattr(self, "_fast_cuda_runtime", None)
        if rt is not None:
            if getattr(self, "_owns_fast_cuda_runtime", True):
                rt.close()
            self._fast_cuda_runtime = None
            self.fast_cuda_active = False

    def _build_compile_key(
        self,
        *,
        token_bucket: int,
        atom_bucket: int,
        msa_bucket: int,
        num_tpl: int,
        num_tokens: int,
        recycles: int,
        recycle_grad_mode: RecycleGradMode,
        msa_query_grad: bool,
        return_aux_embeddings: bool,
    ) -> tuple[Any, ...]:
        """Unified Tier 1b JIT compile key shared by forward() and forward_prepacked()."""
        return (
            self.precision_policy.policy_digest,
            str(self.precision_tier),
            str(self.execution_mode),
            str(self.compute_backend),
            int(self.num_msa),
            str(self.msa_sampling),
            int(token_bucket),
            int(atom_bucket),
            int(msa_bucket),
            int(num_tpl),
            int(num_tokens),
            int(recycles),
            str(recycle_grad_mode),
            bool(msa_query_grad),
            bool(self.remat_pairformer),
            bool(self.remat_recycle),
            bool(self.remat_msa_stack),
            bool(self.remat_template),
            bool(return_aux_embeddings),
            str(self.implementation),
        )

    def _compile_key(
        self,
        feats_s: StateStepFeatures,
        atom_map_s: StepAtomMap,
        recycles: int,
        recycle_grad_mode: RecycleGradMode,
        return_aux_embeddings: bool,
    ) -> tuple[Any, ...]:
        """Tier 1b JIT compile key (NEVER includes dynamic digests or num_active_atoms)."""
        return self._build_compile_key(
            token_bucket=int(feats_s.token_bucket),
            atom_bucket=int(atom_map_s.atom_bucket),
            msa_bucket=int(feats_s.msa_static_rows.shape[0]),
            num_tpl=int(feats_s.templates.aatype.shape[0]),
            num_tokens=int(feats_s.num_tokens),
            recycles=int(recycles),
            recycle_grad_mode=recycle_grad_mode,
            msa_query_grad=bool(feats_s.msa_query_grad),
            return_aux_embeddings=bool(return_aux_embeddings),
        )

    def _build_monolithic_raw_compiled(
        self,
        key: tuple[Any, ...],
        *,
        num_tokens: int,
        recycles: int,
        recycle_grad_mode: RecycleGradMode,
        msa_query_grad: bool,
        return_aux_embeddings: bool,
        count_traces: bool = True,
    ):
        """Compile the original monolithic ``_AF3DistogramModule`` executable."""
        evo_cfg = self._evo_cfg
        disto_cfg = self._disto_cfg
        global_cfg = self._global_cfg
        remat_pf = self.remat_pairformer
        remat_rc = self.remat_recycle
        remat_msa = self.remat_msa_stack
        remat_tpl = self.remat_template
        msa_sampling_mode = self.msa_sampling
        output_dtype = self._output_dtype
        matmul_prec = self.precision_policy.matmul_precision
        params = ensure_jax_params(self.loaded_params)
        trace_counts = self._trace_counts

        def _haiku_fn(
            diff: StepFeaturesDiff,
            aux: StepFeaturesAux,
            atoms: AtomFeaturesNumeric,
            identity: IdentityNumeric,
        ):
            mod = _AF3DistogramModule(
                evo_config=evo_cfg,
                disto_config=disto_cfg,
                global_config=global_cfg,
                num_tokens=num_tokens,
                recycles=recycles,
                recycle_grad_mode=recycle_grad_mode,
                msa_query_grad=msa_query_grad,
                remat_pairformer=remat_pf,
                remat_recycle=remat_rc,
                remat_msa_stack=remat_msa,
                remat_template=remat_tpl,
                output_dtype=output_dtype,
                return_aux_embeddings=return_aux_embeddings,
                msa_sampling=msa_sampling_mode,
                name="diffuser",
            )
            return mod(diff, aux, atoms, identity)

        transformed = hk.transform(_haiku_fn)

        @jax.jit
        def _compiled(
            diff: StepFeaturesDiff,
            aux: StepFeaturesAux,
            atoms: AtomFeaturesNumeric,
            identity: IdentityNumeric,
            rng_key: jax.Array,
        ):
            if count_traces:
                trace_counts[key] = trace_counts.get(key, 0) + 1
            with jax.default_matmul_precision(matmul_prec):
                return transformed.apply(params, rng_key, diff, aux, atoms, identity)

        return _compiled

    def _get_or_compile(
        self,
        key: tuple[Any, ...],
        *,
        num_tokens: int,
        recycles: int,
        recycle_grad_mode: RecycleGradMode,
        msa_query_grad: bool,
        return_aux_embeddings: bool,
    ):
        if not self._compiled_fns:
            # Respect explicit cache clears (e.g. cold-recompile tests calling _compiled_fns.clear()).
            self._raw_compiled_fns.clear()
            self._stage_init_fns.clear()
            self._stage_recycle_fns.clear()
            self._stage_head_fns.clear()
            self._last_detached_prefix_cache.clear()

        fn = self._compiled_fns.get(key)
        if fn is not None:
            self._compiled_fns.move_to_end(key)
            return fn

        if not self.use_canonical_vjp_forward:
            compiled = self._build_monolithic_raw_compiled(
                key,
                num_tokens=num_tokens,
                recycles=recycles,
                recycle_grad_mode=recycle_grad_mode,
                msa_query_grad=msa_query_grad,
                return_aux_embeddings=return_aux_embeddings,
                count_traces=True,
            )
            self._lru_put(self._raw_compiled_fns, key, compiled, self._compiled_cache_maxsize)
            self._lru_put(self._compiled_fns, key, compiled, self._compiled_cache_maxsize)
            return compiled

        # Per-recycle canonical shared-VJP decomposition:
        # 1) _AF3InitModule: entry RNG draw + target_feat + atom_cross_att_encoder
        # 2) _AF3OneRecycleModule: one Evoformer iteration (shared across recycles,
        #    recycle_grad_mode full/last_only, remat_recycle True/False, return_aux_embeddings)
        # 3) _AF3HeadModule: DistogramHead + finalization
        evo_cfg = self._evo_cfg
        disto_cfg = self._disto_cfg
        global_cfg = self._global_cfg
        remat_pf = self.remat_pairformer
        remat_rc = self.remat_recycle
        remat_msa = self.remat_msa_stack
        remat_tpl = self.remat_template
        msa_sampling_mode = self.msa_sampling
        output_dtype = self._output_dtype
        matmul_prec = self.precision_policy.matmul_precision
        params = ensure_jax_params(self.loaded_params)
        trace_counts = self._trace_counts

        # Unpack unified 20-element compile key by name so sub-keys can never drift by index.
        (
            k_policy_digest,
            k_tier,
            k_exec_mode,
            k_backend,
            k_num_msa,
            k_msa_sampling,
            k_token_bucket,
            k_atom_bucket,
            k_msa_bucket,
            k_num_tpl,
            k_num_tokens,
            _k_recycles,
            _k_recycle_grad_mode,
            k_msa_query_grad,
            k_remat_pf,
            _k_remat_rc,
            k_remat_msa,
            k_remat_tpl,
            k_return_aux,
            k_impl,
        ) = key
        share_no_atoms_stages = self.compute_backend in ACCELERATED_COMPUTE_BACKENDS
        init_key = (
            k_policy_digest, k_tier, k_exec_mode, k_backend, k_impl,
            k_token_bucket, k_atom_bucket,
        )
        if share_no_atoms_stages:
            # _AF3OneRecycleModule and _AF3HeadModule do not read atom_cross_att/ref_structure;
            # applying msa_query_grad via stop_gradient at callsite lets eval (msa_query_grad=False),
            # opt (msa_query_grad=True), and multistate tasks with different atom_buckets share one
            # bit-exact compiled Evoformer executable.
            recycle_key = (
                "no_atoms",
                k_policy_digest, k_tier, k_exec_mode, k_backend, k_impl,
                k_num_msa, k_msa_sampling, k_token_bucket, k_msa_bucket, k_num_tpl,
                k_remat_pf, k_remat_msa, k_remat_tpl,
            )
            head_key = (
                "no_atoms",
                k_policy_digest, k_tier, k_exec_mode, k_backend, k_impl,
                k_token_bucket, k_num_tokens, k_return_aux,
            )
        else:
            recycle_key = (
                k_policy_digest, k_tier, k_exec_mode, k_backend, k_impl,
                k_num_msa, k_msa_sampling, k_token_bucket, k_atom_bucket, k_msa_bucket, k_num_tpl,
                k_msa_query_grad, k_remat_pf, k_remat_msa, k_remat_tpl,
            )
            head_key = (
                k_policy_digest, k_tier, k_exec_mode, k_backend, k_impl,
                k_token_bucket, k_num_tokens, k_return_aux,
            )

        init_fn = self._stage_init_fns.get(init_key)
        if init_fn is None:
            def _init_haiku(diff, aux, atoms, identity):
                with hk.experimental.intercept_methods(_row_major_linear_interceptor):
                    return _AF3InitModule(evo_cfg, global_cfg, name="diffuser")(diff, aux, atoms, identity)

            init_t = hk.transform(_init_haiku)

            if share_no_atoms_stages:
                @jax.jit
                def _init_jit_dyn(p, diff, aux, atoms, identity, rng_key):
                    with jax.default_matmul_precision(matmul_prec):
                        return init_t.apply(p, rng_key, diff, aux, atoms, identity)

                def _init_jit(diff, aux, atoms, identity, rng_key):
                    return _init_jit_dyn(params, diff, aux, atoms, identity, rng_key)
            else:
                @jax.jit
                def _init_jit(diff, aux, atoms, identity, rng_key):
                    with jax.default_matmul_precision(matmul_prec):
                        return init_t.apply(params, rng_key, diff, aux, atoms, identity)

            init_fn = _wrap_init_with_canonical_vjp(_init_jit)
            self._lru_put(self._stage_init_fns, init_key, init_fn, self._compiled_cache_maxsize)
        else:
            self._stage_init_fns.move_to_end(init_key)

        recycle_pair = self._stage_recycle_fns.get(recycle_key)
        if recycle_pair is None:
            if share_no_atoms_stages:
                def _rec_haiku_no_atoms(prev_pair, prev_single, msa_q_in, tf_in, aux, identity, subkey):
                    with hk.experimental.intercept_methods(_row_major_linear_interceptor):
                        return _AF3OneRecycleModule(
                            evo_cfg,
                            global_cfg,
                            msa_query_grad=True,
                            remat_pairformer=remat_pf,
                            remat_msa_stack=remat_msa,
                            remat_template=remat_tpl,
                            msa_sampling=msa_sampling_mode,
                            name="diffuser",
                        )(prev_pair, prev_single, msa_q_in, tf_in, aux, None, identity, subkey)

                rec_t_na = hk.without_apply_rng(hk.transform(_rec_haiku_no_atoms))

                @jax.jit
                def _rec_jit_na_dyn(p, prev_pair, prev_single, msa_q_in, tf_in, aux, identity, subkey):
                    trace_counts[recycle_key] = trace_counts.get(recycle_key, 0) + 1
                    with jax.default_matmul_precision(matmul_prec):
                        return rec_t_na.apply(p, prev_pair, prev_single, msa_q_in, tf_in, aux, identity, subkey)

                def _rec_jit_na(prev_pair, prev_single, msa_q_in, tf_in, aux, identity, subkey):
                    return _rec_jit_na_dyn(params, prev_pair, prev_single, msa_q_in, tf_in, aux, identity, subkey)

                recycle_pair = _wrap_one_recycle_no_atoms_with_canonical_vjp(_rec_jit_na)
            else:
                def _rec_haiku(prev_pair, prev_single, msa_q_in, tf_in, aux, atoms, identity, subkey):
                    with hk.experimental.intercept_methods(_row_major_linear_interceptor):
                        return _AF3OneRecycleModule(
                            evo_cfg,
                            global_cfg,
                            msa_query_grad=msa_query_grad,
                            remat_pairformer=remat_pf,
                            remat_msa_stack=remat_msa,
                            remat_template=remat_tpl,
                            msa_sampling=msa_sampling_mode,
                            name="diffuser",
                        )(prev_pair, prev_single, msa_q_in, tf_in, aux, atoms, identity, subkey)

                rec_t = hk.without_apply_rng(hk.transform(_rec_haiku))

                @jax.jit
                def _rec_jit(prev_pair, prev_single, msa_q_in, tf_in, aux, atoms, identity, subkey):
                    trace_counts[recycle_key] = trace_counts.get(recycle_key, 0) + 1
                    with jax.default_matmul_precision(matmul_prec):
                        return rec_t.apply(params, prev_pair, prev_single, msa_q_in, tf_in, aux, atoms, identity, subkey)

                recycle_pair = _wrap_one_recycle_with_canonical_vjp(_rec_jit)
            self._lru_put(self._stage_recycle_fns, recycle_key, recycle_pair, self._compiled_cache_maxsize)
        else:
            self._stage_recycle_fns.move_to_end(recycle_key)

        one_recycle_save_res, one_recycle_remat = recycle_pair

        head_fn = self._stage_head_fns.get(head_key)
        if head_fn is None:
            if share_no_atoms_stages:
                def _head_haiku_no_atoms(emb_pair, emb_single, aux, identity):
                    with hk.experimental.intercept_methods(_row_major_linear_interceptor):
                        return _AF3HeadModule(
                            disto_cfg,
                            global_cfg,
                            num_tokens=num_tokens,
                            output_dtype=output_dtype,
                            return_aux_embeddings=return_aux_embeddings,
                            name="diffuser",
                        )(emb_pair, emb_single, aux, None, identity)

                head_t_na = hk.without_apply_rng(hk.transform(_head_haiku_no_atoms))

                @jax.jit
                def _head_jit_na_dyn(p, emb_pair, emb_single, aux, identity):
                    with jax.default_matmul_precision(matmul_prec):
                        return head_t_na.apply(p, emb_pair, emb_single, aux, identity)

                def _head_jit_na(emb_pair, emb_single, aux, identity):
                    return _head_jit_na_dyn(params, emb_pair, emb_single, aux, identity)

                head_fn = _wrap_head_no_atoms_with_canonical_vjp(_head_jit_na)
            else:
                def _head_haiku(emb_pair, emb_single, aux, atoms, identity):
                    with hk.experimental.intercept_methods(_row_major_linear_interceptor):
                        return _AF3HeadModule(
                            disto_cfg,
                            global_cfg,
                            num_tokens=num_tokens,
                            output_dtype=output_dtype,
                            return_aux_embeddings=return_aux_embeddings,
                            name="diffuser",
                        )(emb_pair, emb_single, aux, atoms, identity)

                head_t = hk.without_apply_rng(hk.transform(_head_haiku))

                @jax.jit
                def _head_jit(emb_pair, emb_single, aux, atoms, identity):
                    with jax.default_matmul_precision(matmul_prec):
                        return head_t.apply(params, emb_pair, emb_single, aux, atoms, identity)

                head_fn = _wrap_head_with_canonical_vjp(_head_jit)
            self._lru_put(self._stage_head_fns, head_key, head_fn, self._compiled_cache_maxsize)
        else:
            self._stage_head_fns.move_to_end(head_key)

        pair_ch = int(evo_cfg.pair_channel)
        seq_ch = int(evo_cfg.seq_channel)

        def _active_fn(
            diff: StepFeaturesDiff,
            aux: StepFeaturesAux,
            atoms: AtomFeaturesNumeric,
            identity: IdentityNumeric,
            rng_key: jax.Array,
            *,
            detached_prefix_in: tuple[jax.Array, jax.Array, jax.Array] | None = None,
            detached_prefix_out: dict[str, Any] | None = None,
        ):
            target_feat, key_state = init_fn(diff, aux, atoms, identity, rng_key)
            token_bucket = int(diff.aatype_feat.shape[0])
            pair_c = jnp.zeros((token_bucket, token_bucket, pair_ch), dtype=jnp.float32)
            single_c = jnp.zeros((token_bucket, seq_ch), dtype=jnp.float32)
            msa_q_eff = (
                diff.msa_query_seq_32
                if (msa_query_grad or not share_no_atoms_stages)
                else jax.lax.stop_gradient(diff.msa_query_seq_32)
            )

            def _call_rec(step_fn, pp, ps, mq, tf, sk):
                if share_no_atoms_stages:
                    return step_fn(pp, ps, mq, tf, aux, identity, sk)
                return step_fn(pp, ps, mq, tf, aux, atoms, identity, sk)

            if recycles == 0:
                key_state, subkey = jax.random.split(key_state)
                pair_c, single_c = _call_rec(
                    one_recycle_save_res, pair_c, single_c, msa_q_eff, target_feat, subkey
                )
            elif recycle_grad_mode == "full":
                for idx in range(recycles + 1):
                    key_state, subkey = jax.random.split(key_state)
                    step_fn = one_recycle_remat if (remat_rc and idx < recycles) else one_recycle_save_res
                    pair_c, single_c = _call_rec(
                        step_fn, pair_c, single_c, msa_q_eff, target_feat, subkey
                    )
            elif recycle_grad_mode == "last_only":
                if share_no_atoms_stages and detached_prefix_in is not None:
                    pair_in, single_in, key_after_prefix = detached_prefix_in
                    pair_c = jax.lax.stop_gradient(pair_in)
                    single_c = jax.lax.stop_gradient(single_in)
                    key_state = key_after_prefix
                else:
                    msa_q_det = jax.lax.stop_gradient(msa_q_eff)
                    tf_det = jax.lax.stop_gradient(target_feat)
                    for _ in range(recycles):
                        key_state, subkey = jax.random.split(key_state)
                        pair_c, single_c = _call_rec(
                            one_recycle_save_res,
                            jax.lax.stop_gradient(pair_c),
                            jax.lax.stop_gradient(single_c),
                            msa_q_det,
                            tf_det,
                            subkey,
                        )
                        pair_c = jax.lax.stop_gradient(pair_c)
                        single_c = jax.lax.stop_gradient(single_c)
                    key_det = jax.lax.stop_gradient(key_state)
                    if (
                        share_no_atoms_stages
                        and detached_prefix_out is not None
                        and not isinstance(pair_c, jax.core.Tracer)
                        and not isinstance(single_c, jax.core.Tracer)
                        and not isinstance(key_det, jax.core.Tracer)
                    ):
                        detached_prefix_out["prefix"] = (pair_c, single_c, key_det)
                key_state, subkey = jax.random.split(key_state)
                pair_c, single_c = _call_rec(
                    one_recycle_save_res, pair_c, single_c, msa_q_eff, target_feat, subkey
                )
            else:
                raise ValueError(f"Unsupported recycle_grad_mode: {recycle_grad_mode!r}")

            if share_no_atoms_stages:
                return head_fn(pair_c, single_c, aux, identity)
            return head_fn(pair_c, single_c, aux, atoms, identity)

        self._lru_put(self._compiled_fns, key, _active_fn, self._compiled_cache_maxsize)
        return _active_fn

    def _get_or_compile_legacy_plain(
        self,
        key: tuple[Any, ...],
        *,
        num_tokens: int,
        recycles: int,
        recycle_grad_mode: RecycleGradMode,
        msa_query_grad: bool,
        return_aux_embeddings: bool,
    ):
        """Read-only access to the raw plain-forward compiled executable."""
        raw = self._raw_compiled_fns.get(key)
        if raw is not None:
            self._raw_compiled_fns.move_to_end(key)
            return raw
        raw = self._build_monolithic_raw_compiled(
            key,
            num_tokens=num_tokens,
            recycles=recycles,
            recycle_grad_mode=recycle_grad_mode,
            msa_query_grad=msa_query_grad,
            return_aux_embeddings=return_aux_embeddings,
            count_traces=False,
        )
        self._lru_put(self._raw_compiled_fns, key, raw, self._compiled_cache_maxsize)
        return raw

    def _adapter_diff_declaration(
        self,
        feats_s: StateStepFeatures,
        recycles: int,
        recycle_grad_mode: RecycleGradMode,
    ) -> DiffDeclaration:
        detached: list[str] = []
        if recycles > 0 and recycle_grad_mode == "last_only":
            detached.append("recycle_prev")
        if not feats_s.msa_query_grad:
            detached.append("msa_query_grad_disabled")
        if detached:
            adapter_decl = DiffDeclaration(
                diff_kind="detached", detached_branches=tuple(detached)
            )
        else:
            adapter_decl = DiffDeclaration(diff_kind="analytic")
        return aggregate_diff_declarations([feats_s.diff_declaration, adapter_decl])

    @staticmethod
    def _lru_put(cache: OrderedDict[Any, Any], key: Any, value: Any, maxsize: int) -> None:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > maxsize:
            cache.popitem(last=False)

    def _pack_atom_cached(self, atom_map_s: StepAtomMap) -> AtomFeaturesNumeric:
        dig = atom_map_s.atom_map_digest
        hit = self._atom_pack_cache.get(dig)
        if hit is not None:
            self._atom_pack_cache.move_to_end(dig)
            return hit
        packed = pack_atom_features(atom_map_s)
        self._lru_put(self._atom_pack_cache, dig, packed, self._dynamic_pack_cache_maxsize)
        return packed

    def _pack_identity_cached(self, identity_s: ModelIdentityFeatures) -> IdentityNumeric:
        dig = identity_s.identity_digest
        hit = self._ident_pack_cache.get(dig)
        if hit is not None:
            self._ident_pack_cache.move_to_end(dig)
            return hit
        packed = pack_identity(identity_s)
        self._lru_put(self._ident_pack_cache, dig, packed, self._dynamic_pack_cache_maxsize)
        return packed

    @staticmethod
    def _compute_static_bond_contact_matrix_np(
        num_tokens: int,
        poly_bonds: Any,
        lig_bonds: Any,
    ) -> np.ndarray | None:
        """Precompute exact float32[N, N] 0/1 bond contact matrix matching ``_embed_bonds`` scatter semantics.

        Returns ``None`` if bond inputs are JAX tracers so traced callers fall back to JAX scatter.
        """
        raw_arrs = (
            poly_bonds.gather_idxs,
            poly_bonds.gather_mask,
            lig_bonds.gather_idxs,
            lig_bonds.gather_mask,
        )
        if any(isinstance(a, jax.core.Tracer) for a in raw_arrs):
            return None
        n = int(num_tokens)
        cm = np.zeros((n, n), dtype=np.float32)
        if n <= 0:
            return cm
        pl_idx = np.asarray(poly_bonds.gather_idxs)
        pl_msk = np.asarray(poly_bonds.gather_mask)
        gather_idxs_pl = pl_idx * np.prod(pl_msk, axis=1).astype(pl_idx.dtype)[:, None]
        ll_idx = np.asarray(lig_bonds.gather_idxs)
        ll_msk = np.asarray(lig_bonds.gather_mask)
        gather_idxs_ll = ll_idx * np.prod(ll_msk, axis=1).astype(ll_idx.dtype)[:, None]
        gather_idxs = np.concatenate([gather_idxs_pl, gather_idxs_ll], axis=0)
        if gather_idxs.shape[0] > 0:
            r = np.asarray(gather_idxs[:, 0], dtype=np.int64)
            c = np.asarray(gather_idxs[:, 1], dtype=np.int64)
            r = np.where(r < 0, r + n, r)
            c = np.where(c < 0, c + n, c)
            valid = (r >= 0) & (r < n) & (c >= 0) & (c < n)
            if np.any(valid):
                cm[r[valid], c[valid]] = 1.0
        cm[0, 0] = 0.0
        return cm

    @staticmethod
    def _build_unified_aux_cache_key(
        *,
        topology_digest: str,
        msa_sampling: str,
        msa_selection_digest: str | None,
        token_bucket: int,
        editable_token_mask: Any,
        static_ro_arrs: tuple[Any, ...],
        poly_bonds: Any,
        lig_bonds: Any,
        precompute_bond_contact_matrix: bool = False,
    ) -> tuple[Any, ...] | None:
        """Build a unified content-deduplicated key shared by static and step-feature paths.

        Eliminates duplicate device residency when ``editable_token_mask`` is reconstructed
        as equal read-only NumPy arrays across eval/train calls while pinning the underlying
        immutable static NumPy arrays so Python object IDs cannot be recycled while cached.
        """
        if not (isinstance(editable_token_mask, np.ndarray) and (not editable_token_mask.flags.writeable)):
            return None
        if not all(isinstance(a, np.ndarray) and (not a.flags.writeable) for a in static_ro_arrs):
            return None
        ed_contig = np.ascontiguousarray(editable_token_mask)
        ed_digest = hashlib.blake2b(ed_contig.tobytes(), digest_size=16).hexdigest()
        return (
            "aux_unified",
            topology_digest,
            str(msa_sampling),
            msa_selection_digest,
            int(token_bucket),
            int(static_ro_arrs[3].shape[0]),  # msa_static_rows.shape[0]
            int(static_ro_arrs[9].shape[0]),  # template_aatype.shape[0]
            str(ed_contig.dtype),
            tuple(ed_contig.shape),
            ed_digest,
            tuple(poly_bonds.input_shape),
            tuple(lig_bonds.input_shape),
            bool(precompute_bond_contact_matrix),
            tuple(id(a) for a in static_ro_arrs),
        )

    def _pack_aux_cached_from_static(
        self,
        *,
        static_s: Any,
        topo_s: Any,
        editable_token_mask_np: Any,
    ) -> StepFeaturesAux:
        """Build or retrieve device-resident ``StepFeaturesAux`` directly from immutable Tier 0 state."""
        bg = static_s.background_msa
        tpl = static_s.templates
        bonds = static_s.bonds
        static_ro_arrs = (
            static_s.residue_index,
            static_s.token_index,
            static_s.token_mask_padded,
            bg.static_rows,
            bg.msa_mask,
            bg.deletion_matrix,
            bg.is_query_cell,
            bg.static_deletion_mean,
            bg.num_alignments,
            tpl.aatype,
            tpl.atom_positions,
            tpl.atom_mask,
            bonds.tokens_to_polymer_ligand_bonds.gather_idxs,
            bonds.tokens_to_polymer_ligand_bonds.gather_mask,
            bonds.tokens_to_ligand_ligand_bonds.gather_idxs,
            bonds.tokens_to_ligand_ligand_bonds.gather_mask,
        )
        precompute_bond_cm = self.compute_backend in ACCELERATED_COMPUTE_BACKENDS
        akey = self._build_unified_aux_cache_key(
            topology_digest=topo_s.topology_digest,
            msa_sampling=getattr(bg, "msa_sampling", "af3"),
            msa_selection_digest=getattr(bg, "msa_selection_digest", None),
            token_bucket=int(static_s.token_bucket),
            editable_token_mask=editable_token_mask_np,
            static_ro_arrs=static_ro_arrs,
            poly_bonds=bonds.tokens_to_polymer_ligand_bonds,
            lig_bonds=bonds.tokens_to_ligand_ligand_bonds,
            precompute_bond_contact_matrix=precompute_bond_cm,
        )
        if akey is not None:
            hit = self._aux_pack_cache.get(akey)
            if hit is not None:
                self._aux_pack_cache.move_to_end(akey)
                return hit[0]
        from hallucination_lab.core.pytree import pack_gather_info  # noqa: PLC0415

        bond_cm_arr = None
        if precompute_bond_cm:
            bond_cm_np = self._compute_static_bond_contact_matrix_np(
                int(static_s.token_index.shape[0]),
                bonds.tokens_to_polymer_ligand_bonds,
                bonds.tokens_to_ligand_ligand_bonds,
            )
            if bond_cm_np is not None:
                bond_cm_arr = jnp.asarray(bond_cm_np)

        aux = StepFeaturesAux(
            residue_index=jnp.asarray(static_s.residue_index),
            token_index=jnp.asarray(static_s.token_index),
            token_mask=jnp.asarray(static_s.token_mask_padded),
            editable_token_mask=jnp.asarray(editable_token_mask_np),
            msa_static_rows=jnp.asarray(bg.static_rows),
            msa_mask=jnp.asarray(bg.msa_mask),
            deletion_matrix=jnp.asarray(bg.deletion_matrix),
            is_query_cell=jnp.asarray(bg.is_query_cell),
            deletion_mean=jnp.asarray(bg.static_deletion_mean),
            num_alignments=jnp.asarray(bg.num_alignments),
            template_aatype=jnp.asarray(tpl.aatype),
            template_atom_positions=jnp.asarray(tpl.atom_positions),
            template_atom_mask=jnp.asarray(tpl.atom_mask),
            tokens_to_polymer_ligand_bonds=pack_gather_info(bonds.tokens_to_polymer_ligand_bonds),
            tokens_to_ligand_ligand_bonds=pack_gather_info(bonds.tokens_to_ligand_ligand_bonds),
            bond_contact_matrix=bond_cm_arr,
        )
        if akey is not None:
            self._lru_put(self._aux_pack_cache, akey, (aux, static_ro_arrs), self._device_pack_cache_maxsize)
        return aux

    def _pack_inputs_cached(
        self,
        feats_s: StateStepFeatures,
        atom_map_s: StepAtomMap,
        identity_s: ModelIdentityFeatures,
    ) -> tuple[StepFeaturesDiff, StepFeaturesAux, Any, AtomFeaturesNumeric, IdentityNumeric]:
        from hallucination_lab.core.pytree import StepFeaturesMeta  # noqa: PLC0415

        diff = StepFeaturesDiff(
            aatype_feat=jnp.asarray(feats_s.aatype_feat),
            msa_query_seq_32=jnp.asarray(feats_s.msa_query_seq_32),
            profile=jnp.asarray(feats_s.profile),
        )
        static_ro_arrs = (
            feats_s.residue_index,
            feats_s.token_index,
            feats_s.token_mask,
            feats_s.msa_static_rows,
            feats_s.msa_mask,
            feats_s.deletion_matrix,
            feats_s.is_query_cell,
            feats_s.deletion_mean,
            feats_s.num_alignments,
            feats_s.templates.aatype,
            feats_s.templates.atom_positions,
            feats_s.templates.atom_mask,
            feats_s.bonds.tokens_to_polymer_ligand_bonds.gather_idxs,
            feats_s.bonds.tokens_to_polymer_ligand_bonds.gather_mask,
            feats_s.bonds.tokens_to_ligand_ligand_bonds.gather_idxs,
            feats_s.bonds.tokens_to_ligand_ligand_bonds.gather_mask,
        )
        precompute_bond_cm = self.compute_backend in ACCELERATED_COMPUTE_BACKENDS
        akey = self._build_unified_aux_cache_key(
            topology_digest=feats_s.topology_digest,
            msa_sampling=feats_s.msa_sampling,
            msa_selection_digest=feats_s.msa_selection_digest,
            token_bucket=int(feats_s.token_bucket),
            editable_token_mask=feats_s.editable_token_mask,
            static_ro_arrs=static_ro_arrs,
            poly_bonds=feats_s.bonds.tokens_to_polymer_ligand_bonds,
            lig_bonds=feats_s.bonds.tokens_to_ligand_ligand_bonds,
            precompute_bond_contact_matrix=precompute_bond_cm,
        )
        aux: StepFeaturesAux | None = None
        if akey is not None:
            hit = self._aux_pack_cache.get(akey)
            if hit is not None:
                self._aux_pack_cache.move_to_end(akey)
                aux = hit[0]
        if aux is None:
            _, aux, feats_meta = pack_step_features(feats_s)
            if precompute_bond_cm:
                bond_cm_np = self._compute_static_bond_contact_matrix_np(
                    int(feats_s.token_index.shape[0]),
                    feats_s.bonds.tokens_to_polymer_ligand_bonds,
                    feats_s.bonds.tokens_to_ligand_ligand_bonds,
                )
                if bond_cm_np is not None:
                    aux = dataclasses.replace(aux, bond_contact_matrix=jnp.asarray(bond_cm_np))
            if akey is not None:
                self._lru_put(self._aux_pack_cache, akey, (aux, static_ro_arrs), self._device_pack_cache_maxsize)
        else:
            feats_meta = StepFeaturesMeta(
                state_id=feats_s.state_id,
                num_tokens=feats_s.num_tokens,
                token_bucket=feats_s.token_bucket,
                topology_digest=feats_s.topology_digest,
                atom_map_digest=feats_s.atom_map_digest,
                identity_digest=feats_s.identity_digest,
                atomic_feature_mode=feats_s.atomic_feature_mode,
                seq_rep_mode=feats_s.seq_rep_mode,
                msa_query_grad=feats_s.msa_query_grad,
                profile_grad=feats_s.profile_grad,
                msa_sampling=feats_s.msa_sampling,
                msa_selection_digest=feats_s.msa_selection_digest,
                diff_declaration=feats_s.diff_declaration,
                version=feats_s.version,
            )
        atoms = self._pack_atom_cached(atom_map_s)
        identity = self._pack_identity_cached(identity_s)
        return diff, aux, feats_meta, atoms, identity

    def _run_compiled_with_optional_cross_step_prefix(
        self,
        *,
        compiled_fn: Any,
        compile_key: tuple[Any, ...],
        state_id: StateId,
        topology_digest: str,
        atom_map_digest: str,
        identity_digest: str,
        msa_selection_digest: str | None,
        recycles: int,
        recycle_grad_mode: RecycleGradMode,
        diff: StepFeaturesDiff,
        aux: StepFeaturesAux,
        atoms: AtomFeaturesNumeric,
        identity: IdentityNumeric,
        rng_key: Any,
        detached_prefix_in: tuple[jax.Array, jax.Array, jax.Array] | None = None,
        detached_prefix_out: dict[str, Any] | None = None,
    ) -> tuple[ForwardOutputNumeric, ForwardOutputNonDiff]:
        """Execute ``compiled_fn`` with optional single-slot per-state cross-step detached-prefix reuse.

        Restricted strictly to accelerated canonical ``last_only`` runs with ``recycles > 0``.
        Caches ONLY the detached ``(pair_c, single_c, key_after_prefix)`` boundary (never old
        DesignVars/loss gradients or VJP residuals), leaving ``init_fn``, final recycle forward/VJP,
        ``head_fn``, STE, direct/coupled/aux channels, and live metadata 100% live every step.
        """
        cross_step_eligible = (
            self.compute_backend in ACCELERATED_COMPUTE_BACKENDS
            and self.use_canonical_vjp_forward
            and self.enable_cross_step_detached_prefix_reuse
            and recycles > 0
            and recycle_grad_mode == "last_only"
        )
        effective_prefix_in = detached_prefix_in
        effective_prefix_out = detached_prefix_out
        store_ctx: dict[str, Any] | None = None

        if detached_prefix_in is not None:
            if cross_step_eligible:
                self._detached_prefix_stats["same_step_bypasses"] += 1
        elif cross_step_eligible:
            diff_primal, diff_concrete = _unwrap_concrete_pytree(diff)
            aux_primal, aux_concrete = _unwrap_concrete_pytree(aux)
            atoms_primal, atoms_concrete = _unwrap_concrete_pytree(atoms)
            ident_primal, ident_concrete = _unwrap_concrete_pytree(identity)
            rng_det, rng_concrete = _unwrap_concrete_pytree(rng_key)
            if not (diff_concrete and aux_concrete and atoms_concrete and ident_concrete and rng_concrete):
                self._detached_prefix_stats["non_concrete_bypasses"] += 1
            else:
                rng_dtype_str = str(getattr(rng_det, "dtype", ""))
                rng_data = jnp.asarray(
                    jax.random.key_data(rng_det)
                    if jax.dtypes.issubdtype(rng_det.dtype, jax.dtypes.prng_key)
                    else rng_det
                )
                full_config_key = (
                    compile_key,
                    self.loaded_params.model_digest,
                    self.loaded_params.weights_digest,
                    id(self.loaded_params),
                    id(ensure_jax_params(self.loaded_params)),
                    state_id,
                    topology_digest,
                    atom_map_digest,
                    identity_digest,
                    msa_selection_digest,
                )
                prev_entry = self._last_detached_prefix_cache.get(state_id)
                hit = False
                cur_diff_verified_finite: bool | None = None
                if (
                    prev_entry is not None
                    and prev_entry.config_key == full_config_key
                    and prev_entry.rng_key_dtype == rng_dtype_str
                    and diff_primal.aatype_feat.shape == prev_entry.diff_primal.aatype_feat.shape
                    and diff_primal.aatype_feat.dtype == prev_entry.diff_primal.aatype_feat.dtype
                    and diff_primal.profile.shape == prev_entry.diff_primal.profile.shape
                    and diff_primal.profile.dtype == prev_entry.diff_primal.profile.dtype
                    and diff_primal.msa_query_seq_32.shape == prev_entry.diff_primal.msa_query_seq_32.shape
                    and diff_primal.msa_query_seq_32.dtype == prev_entry.diff_primal.msa_query_seq_32.dtype
                    and rng_data.shape == prev_entry.rng_key_data.shape
                    and rng_data.dtype == prev_entry.rng_key_data.dtype
                ):
                    chk = np.asarray(
                        _check_diff_rng_hit_and_finite(
                            diff_primal, prev_entry.diff_primal, rng_data, prev_entry.rng_key_data
                        )
                    )
                    diff_rng_hit = bool(chk[0])
                    cur_diff_verified_finite = bool(chk[1])
                    if (
                        diff_rng_hit
                        and _pytrees_strict_finite_and_bit_equal(aux_primal, prev_entry.aux, prev_verified_finite=True)
                        and _pytrees_strict_finite_and_bit_equal(atoms_primal, prev_entry.atoms, prev_verified_finite=True)
                        and _pytrees_strict_finite_and_bit_equal(ident_primal, prev_entry.identity, prev_verified_finite=True)
                    ):
                        hit = True

                if hit and prev_entry is not None:
                    self._detached_prefix_stats["hits"] += 1
                    effective_prefix_in = prev_entry.prefix
                    if detached_prefix_out is not None:
                        detached_prefix_out["prefix"] = prev_entry.prefix
                else:
                    self._detached_prefix_stats["misses"] += 1
                    if cur_diff_verified_finite is False:
                        self._detached_prefix_stats["non_finite_rejects"] += 1
                        self._last_detached_prefix_cache.pop(state_id, None)
                    else:
                        capture_box: dict[str, Any] = (
                            detached_prefix_out if detached_prefix_out is not None else {}
                        )
                        effective_prefix_out = capture_box
                        store_ctx = {
                            "sid": state_id,
                            "prev_entry": prev_entry,
                            "cur_diff_verified_finite": cur_diff_verified_finite,
                            "config_key": full_config_key,
                            "diff_primal": diff_primal,
                            "aux_primal": aux_primal,
                            "atoms_primal": atoms_primal,
                            "ident_primal": ident_primal,
                            "rng_dtype_str": rng_dtype_str,
                            "rng_data": rng_data,
                            "capture_box": capture_box,
                        }

        if (effective_prefix_in is not None or effective_prefix_out is not None) and self.use_canonical_vjp_forward:
            out_diff, out_nondiff = compiled_fn(
                diff,
                aux,
                atoms,
                identity,
                rng_key,
                detached_prefix_in=effective_prefix_in,
                detached_prefix_out=effective_prefix_out,
            )
        else:
            out_diff, out_nondiff = compiled_fn(diff, aux, atoms, identity, rng_key)

        if store_ctx is not None:
            sid_s = store_ctx["sid"]
            prev_e: _CrossStepDetachedPrefixEntry | None = store_ctx["prev_entry"]
            captured = store_ctx["capture_box"].get("prefix")
            if captured is not None:
                # Single fused device finiteness check across captured prefix + any unverified inputs
                to_check: list[Any] = [captured[0], captured[1]]
                if store_ctx["cur_diff_verified_finite"] is not True:
                    to_check.append(store_ctx["diff_primal"])
                for obj, prev_obj in (
                    (store_ctx["aux_primal"], None if prev_e is None else prev_e.aux),
                    (store_ctx["atoms_primal"], None if prev_e is None else prev_e.atoms),
                    (store_ctx["ident_primal"], None if prev_e is None else prev_e.identity),
                ):
                    if prev_obj is not None and obj is prev_obj and _pytree_all_leaves_immutable_jax(obj):
                        continue
                    to_check.append(obj)
                inputs_ok = _pytree_all_floating_leaves_finite(tuple(to_check))
                if inputs_ok:
                    self._last_detached_prefix_cache[sid_s] = _CrossStepDetachedPrefixEntry(
                        config_key=store_ctx["config_key"],
                        diff_primal=store_ctx["diff_primal"],
                        aux=store_ctx["aux_primal"],
                        atoms=store_ctx["atoms_primal"],
                        identity=store_ctx["ident_primal"],
                        rng_key_dtype=store_ctx["rng_dtype_str"],
                        rng_key_data=store_ctx["rng_data"],
                        prefix=captured,
                    )
                    self._detached_prefix_stats["stores"] += 1
                else:
                    self._detached_prefix_stats["non_finite_rejects"] += 1
                    self._last_detached_prefix_cache.pop(sid_s, None)

        return out_diff, out_nondiff

    @staticmethod
    def _hash_and_check_np_mapping(mapping: Mapping[str, np.ndarray]) -> tuple[str, bool]:
        h = hashlib.sha256()
        all_fin = True
        for k in sorted(mapping):
            arr = np.ascontiguousarray(mapping[k])
            h.update(k.encode("utf-8"))
            h.update(b"\x00")
            h.update(str(arr.shape).encode("utf-8"))
            h.update(str(arr.dtype).encode("utf-8"))
            h.update(arr.view(np.uint8).tobytes())
            if np.issubdtype(arr.dtype, np.floating) and not bool(np.all(np.isfinite(arr))):
                all_fin = False
        return h.hexdigest(), all_fin

    def _get_fast_cuda_aux_np(self, aux: StepFeaturesAux) -> tuple[dict[str, np.ndarray], str, bool]:
        aid = id(aux)
        hit = self._fast_cuda_aux_np_cache.get(aid)
        if hit is not None and hit[0] is aux:
            self._fast_cuda_aux_np_cache.move_to_end(aid)
            return hit[1], hit[2], hit[3]
        bond_cm = aux.bond_contact_matrix
        if bond_cm is None:
            bond_cm_np = self._compute_static_bond_contact_matrix_np(
                int(aux.token_index.shape[0]),
                aux.tokens_to_polymer_ligand_bonds,
                aux.tokens_to_ligand_ligand_bonds,
            )
            if bond_cm_np is None:
                bond_cm_np = np.zeros((int(aux.token_index.shape[0]), int(aux.token_index.shape[0])), dtype=np.float32)
        else:
            bond_cm_np = np.asarray(bond_cm, dtype=np.float32)
        aux_np: dict[str, np.ndarray] = {
            "residue_index": np.asarray(aux.residue_index, dtype=np.int32),
            "token_index": np.asarray(aux.token_index, dtype=np.int32),
            "token_mask": np.asarray(aux.token_mask, dtype=np.float32),
            "editable_token_mask": np.asarray(aux.editable_token_mask, dtype=np.int32),
            "msa_static_rows": np.asarray(aux.msa_static_rows, dtype=np.int32),
            "msa_mask": np.asarray(aux.msa_mask, dtype=np.float32),
            "deletion_matrix": np.asarray(aux.deletion_matrix, dtype=np.float32),
            "is_query_cell": np.asarray(aux.is_query_cell, dtype=np.bool_),
            "deletion_mean": np.asarray(aux.deletion_mean, dtype=np.float32),
            "template_aatype": np.asarray(aux.template_aatype, dtype=np.int32),
            "template_atom_positions": np.asarray(aux.template_atom_positions, dtype=np.float32),
            "template_atom_mask": np.asarray(aux.template_atom_mask, dtype=np.float32),
            "bond_contact_matrix": np.ascontiguousarray(bond_cm_np, dtype=np.float32),
        }
        digest, fin = self._hash_and_check_np_mapping(aux_np)
        self._fast_cuda_aux_np_cache[aid] = (aux, aux_np, digest, fin)
        if len(self._fast_cuda_aux_np_cache) > 8:
            self._fast_cuda_aux_np_cache.popitem(last=False)
        return aux_np, digest, fin

    def _get_fast_cuda_atoms_np(self, atoms: AtomFeaturesNumeric) -> tuple[dict[str, np.ndarray], str, bool]:
        aid = id(atoms)
        hit = self._fast_cuda_atoms_np_cache.get(aid)
        if hit is not None and hit[0] is atoms:
            self._fast_cuda_atoms_np_cache.move_to_end(aid)
            return hit[1], hit[2], hit[3]
        atoms_np: dict[str, np.ndarray] = {
            "ref_pos": np.asarray(atoms.ref_pos, dtype=np.float32),
            "ref_mask": np.asarray(atoms.ref_mask, dtype=np.float32),
            "ref_element": np.asarray(atoms.ref_element, dtype=np.int32),
            "ref_charge": np.asarray(atoms.ref_charge, dtype=np.float32),
            "ref_atom_name_chars": np.asarray(atoms.ref_atom_name_chars, dtype=np.int32),
            "ref_space_uid": np.asarray(atoms.ref_space_uid, dtype=np.int32),
            "t2q_i": np.asarray(atoms.token_atoms_to_queries.gather_idxs, dtype=np.int32),
            "t2q_m": np.asarray(atoms.token_atoms_to_queries.gather_mask, dtype=np.float32),
            "q2k_i": np.asarray(atoms.queries_to_keys.gather_idxs, dtype=np.int32),
            "q2k_m": np.asarray(atoms.queries_to_keys.gather_mask, dtype=np.float32),
            "q2t_i": np.asarray(atoms.queries_to_token_atoms.gather_idxs, dtype=np.int32),
            "q2t_m": np.asarray(atoms.queries_to_token_atoms.gather_mask, dtype=np.float32),
            "tok2q_i": np.asarray(atoms.tokens_to_queries.gather_idxs, dtype=np.int32),
            "tok2q_m": np.asarray(atoms.tokens_to_queries.gather_mask, dtype=np.float32),
            "tok2k_i": np.asarray(atoms.tokens_to_keys.gather_idxs, dtype=np.int32),
            "tok2k_m": np.asarray(atoms.tokens_to_keys.gather_mask, dtype=np.float32),
        }
        digest, fin = self._hash_and_check_np_mapping(atoms_np)
        self._fast_cuda_atoms_np_cache[aid] = (atoms, atoms_np, digest, fin)
        if len(self._fast_cuda_atoms_np_cache) > 8:
            self._fast_cuda_atoms_np_cache.popitem(last=False)
        return atoms_np, digest, fin

    def _get_fast_cuda_ident_np(self, identity: IdentityNumeric) -> tuple[dict[str, np.ndarray], str, bool]:
        iid = id(identity)
        hit = self._fast_cuda_ident_np_cache.get(iid)
        if hit is not None and hit[0] is identity:
            self._fast_cuda_ident_np_cache.move_to_end(iid)
            return hit[1], hit[2], hit[3]
        ident_np: dict[str, np.ndarray] = {
            "asym_id": np.asarray(identity.asym_id, dtype=np.int32),
            "entity_id": np.asarray(identity.entity_id, dtype=np.int32),
            "sym_id": np.asarray(identity.sym_id, dtype=np.int32),
        }
        digest, fin = self._hash_and_check_np_mapping(ident_np)
        self._fast_cuda_ident_np_cache[iid] = (identity, ident_np, digest, fin)
        if len(self._fast_cuda_ident_np_cache) > 8:
            self._fast_cuda_ident_np_cache.popitem(last=False)
        return ident_np, digest, fin

    def _record_fast_cuda_runtime_fallback(self, reason: str) -> None:
        self._fast_cuda_runtime_fallback_calls = int(getattr(self, "_fast_cuda_runtime_fallback_calls", 0)) + 1
        counts = getattr(self, "_fast_cuda_runtime_fallback_counts", None)
        if counts is None:
            counts = {}
            self._fast_cuda_runtime_fallback_counts = counts
        reasons = getattr(self, "_fast_cuda_runtime_fallback_reasons", None)
        if reasons is None:
            reasons = []
            self._fast_cuda_runtime_fallback_reasons = reasons
        if reason:
            counts[reason] = int(counts.get(reason, 0)) + 1
            if reason not in reasons:
                reasons.append(reason)

    def fast_cuda_execution_stats(self) -> dict[str, Any]:
        """Return truthful runtime counters for Fast CUDA vs per-call JAX fallbacks."""
        counts = dict(getattr(self, "_fast_cuda_runtime_fallback_counts", {}) or {})
        reasons = list(getattr(self, "_fast_cuda_runtime_fallback_reasons", ()))
        for k in counts:
            if k not in reasons:
                reasons.append(k)
        configured = bool(getattr(self, "fast_cuda_active", False))
        req_impl = str(getattr(self, "implementation", "native"))
        init_fb = getattr(self, "_cuda_init_fallback_reason", None)
        rt = getattr(self, "_fast_cuda_runtime", None)
        req_cgp = getattr(self, "cuda_grad_precision", None)
        prof = getattr(self, "_cuda_profile", None)
        if req_cgp is None and prof is not None:
            req_cgp = str(getattr(prof.grad_precision, "name", "")).lower() or None
        out: dict[str, Any] = {
            "fast_cuda_configured": configured,
            "requested_implementation": req_impl,
            "requested_cuda_grad_precision": req_cgp,
            "init_fallback_reason": init_fb,
            "cuda_calls": int(getattr(self, "_fast_cuda_cuda_calls", 0)),
            "runtime_jax_fallback_calls": int(getattr(self, "_fast_cuda_runtime_fallback_calls", 0)),
            "runtime_fallback_reasons": reasons,
            "runtime_fallback_counts": counts,
        }
        if rt is not None and hasattr(rt, "fwd_precision"):
            out["cuda_prefix_precision"] = getattr(rt.fwd_precision, "name", str(rt.fwd_precision))
            out["cuda_grad_precision"] = getattr(rt.grad_precision, "name", str(rt.grad_precision))
            out["cuda_allow_graph"] = bool(getattr(rt, "allow_cuda_graph", True))
            out["cuda_template_gradient"] = bool(getattr(rt, "template_gradient", True))
        if rt is not None:
            out["cuda_backward_calls"] = int(getattr(rt, "_backward_calls", 0))
            out["cuda_template_backward_ran_calls"] = int(getattr(rt, "_template_backward_ran_calls", 0))
        return out

    def _try_run_fast_cuda_prepacked(
        self,
        *,
        state_id: str,
        num_tokens: int,
        topology_digest: str,
        atom_map_digest: str,
        identity_digest: str,
        msa_selection_digest: str | None,
        msa_query_grad: bool,
        recycles: int,
        recycle_grad_mode: RecycleGradMode,
        return_aux_embeddings: bool,
        diff: StepFeaturesDiff,
        aux: StepFeaturesAux,
        atoms: AtomFeaturesNumeric,
        identity: IdentityNumeric,
        rng_key: Any,
        detached_prefix_in: Any = None,
        detached_prefix_out: dict[str, Any] | None = None,
    ) -> tuple[ForwardOutputNumeric, ForwardOutputNonDiff] | None:
        """Use the shared CUDA path for a compatible balanced_cuda or fast call.

        Returns ``None`` when the specific call requires JAX fallback (e.g. ``return_aux_embeddings``,
        ``recycle_grad_mode=='full'`` with ``recycles > 0``, multi-recycle random AF3 MSA resampling,
        or traced static inputs under outer ``jax.jit``).
        """
        rt = getattr(self, "_fast_cuda_runtime", None)
        if rt is None:
            return None
        if return_aux_embeddings:
            self._record_fast_cuda_runtime_fallback("return_aux_embeddings_unsupported_by_fast_cuda")
            return None
        if recycles > 0 and recycle_grad_mode != "last_only":
            self._record_fast_cuda_runtime_fallback("recycle_grad_mode_full_with_recycles_unsupported_by_fast_cuda")
            return None
        if self.num_msa > rt.msa_cap:
            self._record_fast_cuda_runtime_fallback(f"num_msa_{self.num_msa}_exceeds_fast_cuda_cap_{rt.msa_cap}")
            return None

        aux_p, aux_conc = _unwrap_concrete_pytree(aux)
        atoms_p, atoms_conc = _unwrap_concrete_pytree(atoms)
        ident_p, ident_conc = _unwrap_concrete_pytree(identity)
        rng_p, rng_conc = _unwrap_concrete_pytree(rng_key)
        if not (aux_conc and atoms_conc and ident_conc and rng_conc):
            self._record_fast_cuda_runtime_fallback("traced_non_concrete_static_inputs_unsupported_by_fast_cuda")
            return None

        aux_np, aux_content_sha, aux_fin = self._get_fast_cuda_aux_np(aux_p)
        # max_templates == 0 is supported natively via zero-contribution carrier ABI adaptation
        # (template_total_slots=1, single PackedTemplatePass(repeat=0)) inside sbp_cuda_fast.
        atoms_np, atoms_content_sha, atoms_fin = self._get_fast_cuda_atoms_np(atoms_p)
        ident_np, ident_content_sha, ident_fin = self._get_fast_cuda_ident_np(ident_p)

        if recycles > 0:
            diff_p, diff_conc = _unwrap_concrete_pytree(diff)
            if not diff_conc:
                self._record_fast_cuda_runtime_fallback("traced_non_concrete_diff_multirecycle_unsupported_by_fast_cuda")
                return None
            from hallucination_lab.core.sbp_cuda_fast import (  # noqa: PLC0415
                check_fast_cuda_recycle_msa_compatibility,
            )

            ok_msa, fb_reason = check_fast_cuda_recycle_msa_compatibility(
                msa_mask=aux_np["msa_mask"],
                is_query_cell=aux_np["is_query_cell"],
                editable_token_mask=aux_np["editable_token_mask"],
                aatype_f32=np.asarray(diff_p.aatype_feat, dtype=np.float32),
                msa_query_f32=np.asarray(diff_p.msa_query_seq_32, dtype=np.float32),
                num_msa=self.num_msa,
                msa_sampling=self.msa_sampling,
                recycles=recycles,
                profile_f32=np.asarray(diff_p.profile, dtype=np.float32),
            )
            if not ok_msa:
                self._record_fast_cuda_runtime_fallback(fb_reason or "msa_recycle_unsupported_by_fast_cuda")
                return None

        rng_arr = np.asarray(
            jax.random.key_data(rng_p)
            if jax.dtypes.issubdtype(rng_p.dtype, jax.dtypes.prng_key)
            else rng_p
        )
        rng_bytes = rng_arr.tobytes() + str(rng_p.dtype).encode("utf-8")
        rng_seed_u64 = int.from_bytes(hashlib.sha256(rng_bytes).digest()[:8], "little")

        nt = int(num_tokens)
        N = int(aux_np["token_mask"].shape[0])
        static_fin = bool(aux_fin and atoms_fin and ident_fin)
        prefix_config_key = (
            str(state_id),
            str(topology_digest),
            str(atom_map_digest),
            str(identity_digest),
            msa_selection_digest,
            aux_content_sha,
            atoms_content_sha,
            ident_content_sha,
            int(recycles),
            str(recycle_grad_mode),
            int(self.num_msa),
            str(self.msa_sampling),
            bool(msa_query_grad),
            self.precision_policy.policy_digest,
            self.loaded_params.model_digest,
            self.loaded_params.weights_digest,
            str(getattr(self, "implementation", "native")),
            getattr(getattr(rt, "fwd_precision", None), "name", "FAST_FP8"),
            getattr(getattr(rt, "grad_precision", None), "name", "BF16"),
            bool(getattr(rt, "allow_cuda_graph", True)),
            bool(getattr(rt, "template_gradient", True)),
            id(self.loaded_params),
        )
        enable_cross_step = bool(self.enable_cross_step_detached_prefix_reuse and recycles > 0 and recycle_grad_mode == "last_only")
        prefix_stats = self._detached_prefix_stats if enable_cross_step else None
        cuda_prefix_in = (
            detached_prefix_in
            if (
                isinstance(detached_prefix_in, tuple)
                and len(detached_prefix_in) == 2
                and isinstance(detached_prefix_in[0], np.ndarray)
            )
            else None
        )

        ctx_box: list[Any] = []

        def _exec_fwd_np(aa_np: np.ndarray, mq_np: np.ndarray, pr_np: np.ndarray) -> tuple[np.ndarray, int]:
            aa_f32 = np.ascontiguousarray(aa_np, dtype=np.float32)
            mq_f32 = np.ascontiguousarray(mq_np, dtype=np.float32)
            pr_f32 = np.ascontiguousarray(pr_np, dtype=np.float32)
            if not (
                static_fin
                and bool(np.all(np.isfinite(aa_f32)))
                and bool(np.all(np.isfinite(mq_f32)))
                and bool(np.all(np.isfinite(pr_f32)))
            ):
                if enable_cross_step:
                    rt._prefix_cache.pop(state_id, None)
                    self._detached_prefix_stats["non_finite_rejects"] += 1
                ctx_box.clear()
                ctx_box.append(("non_finite", aa_f32.shape, mq_f32.shape, pr_f32.shape))
                return np.full((nt, nt, 64), np.nan, dtype=np.float32), -1

            self._fast_cuda_cuda_calls = int(getattr(self, "_fast_cuda_cuda_calls", 0)) + 1
            carrier, hyb = rt.get_or_build_carrier_and_hybrid(
                aux_key=aux_content_sha,
                atom_map_digest=atoms_content_sha,
                identity_digest=ident_content_sha,
                aux_np=aux_np,
                atoms_np=atoms_np,
                identity_np=ident_np,
                aatype_f32=aa_f32,
                msa_query_f32=mq_f32,
                profile_f32=pr_f32,
                num_msa=self.num_msa,
                msa_sampling=self.msa_sampling,
                msa_query_grad=bool(msa_query_grad),
                rng_key=rng_p,
                recycles=recycles,
            )
            pref_box: list[Any] | None = [] if detached_prefix_out is not None else None
            logits_full, gen, used_prev_host = rt.forward_and_save(
                carrier,
                hyb,
                recycles=recycles,
                state_id=str(state_id),
                prefix_config_key=prefix_config_key,
                diff_bytes=(aa_f32.tobytes(), mq_f32.tobytes(), pr_f32.tobytes()),
                rng_bytes=rng_bytes,
                rng_seed_u64=rng_seed_u64,
                enable_cross_step_prefix=enable_cross_step,
                prefix_stats=prefix_stats,
                detached_prefix_in=cuda_prefix_in,
                detached_prefix_out=pref_box,
            )
            if detached_prefix_out is not None and pref_box:
                detached_prefix_out["prefix"] = pref_box[0]
            ctx_box.clear()
            ctx_box.append(("ok", gen, carrier, hyb, used_prev_host))
            return np.ascontiguousarray(logits_full[:nt, :nt, :], dtype=np.float32), int(gen)

        def _exec_bwd_np(ct_logits_valid: np.ndarray, entry: tuple[Any, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            if entry[0] != "ok":
                _, s_aa, s_mq, s_pr = entry
                return (
                    np.full(s_aa, np.nan, dtype=np.float32),
                    np.full(s_mq, np.nan, dtype=np.float32),
                    np.full(s_pr, np.nan, dtype=np.float32),
                )
            _, gen, carrier, hyb, used_prev_host = entry
            ct_v = np.asarray(ct_logits_valid, dtype=np.float32)
            if not bool(np.all(np.isfinite(ct_v))):
                return (
                    np.full((N, 31), np.nan, dtype=np.float32),
                    np.full((N, 32), np.nan, dtype=np.float32),
                    np.full((N, 31), np.nan, dtype=np.float32),
                )
            dl_full = np.zeros((N, N, 64), dtype=np.float32)
            dl_full[:nt, :nt, :] = ct_v
            return rt.backward_three_channel(
                dl_full,
                carrier=carrier,
                hyb=hyb,
                saved_generation=gen,
                prev_host_fallback=used_prev_host,
            )

        @jax.custom_vjp
        def _fast_cuda_logits(aa: jax.Array, mq: jax.Array, pr: jax.Array) -> jax.Array:
            if isinstance(aa, jax.core.Tracer) or isinstance(mq, jax.core.Tracer) or isinstance(pr, jax.core.Tracer):
                def _cb(a_np, m_np, p_np):
                    lv, _ = _exec_fwd_np(a_np, m_np, p_np)
                    return lv
                return jax.pure_callback(
                    _cb,
                    jax.ShapeDtypeStruct((nt, nt, 64), jnp.float32),
                    aa, mq, pr,
                    vmap_method="sequential",
                )
            lv, _ = _exec_fwd_np(np.asarray(aa), np.asarray(mq), np.asarray(pr))
            return jnp.asarray(lv, dtype=jnp.float32)

        def _fast_fwd(aa: jax.Array, mq: jax.Array, pr: jax.Array):
            aa_dt, mq_dt, pr_dt = aa.dtype, mq.dtype, pr.dtype
            if isinstance(aa, jax.core.Tracer) or isinstance(mq, jax.core.Tracer) or isinstance(pr, jax.core.Tracer):
                def _cb_fwd(a_np, m_np, p_np):
                    lv, _ = _exec_fwd_np(a_np, m_np, p_np)
                    cid = rt.register_traced_ctx((ctx_box[0], aa_dt, mq_dt, pr_dt))
                    return lv, np.int32(cid)
                lv, cid_arr = jax.pure_callback(
                    _cb_fwd,
                    (
                        jax.ShapeDtypeStruct((nt, nt, 64), jnp.float32),
                        jax.ShapeDtypeStruct((), jnp.int32),
                    ),
                    aa, mq, pr,
                    vmap_method="sequential",
                )
                return lv, cid_arr
            lv, _ = _exec_fwd_np(np.asarray(aa), np.asarray(mq), np.asarray(pr))
            return jnp.asarray(lv, dtype=jnp.float32), jnp.int32(0)

        def _fast_bwd(res_cid: jax.Array, ct_logits: jax.Array):
            if isinstance(res_cid, jax.core.Tracer) or isinstance(ct_logits, jax.core.Tracer):
                def _cb_bwd(cid_np, ct_np):
                    cid = int(np.asarray(cid_np).item())
                    with rt._lock:
                        rec = rt._traced_ctx.pop(cid)
                    entry = rec[0]
                    d_aa, d_ms, d_pr = _exec_bwd_np(ct_np, entry)
                    return (
                        d_aa.astype(np.dtype(rec[1])),
                        d_ms.astype(np.dtype(rec[2])),
                        d_pr.astype(np.dtype(rec[3])),
                    )
                return jax.pure_callback(
                    _cb_bwd,
                    (
                        jax.ShapeDtypeStruct(diff.aatype_feat.shape, diff.aatype_feat.dtype),
                        jax.ShapeDtypeStruct(diff.msa_query_seq_32.shape, diff.msa_query_seq_32.dtype),
                        jax.ShapeDtypeStruct(diff.profile.shape, diff.profile.dtype),
                    ),
                    res_cid, ct_logits,
                    vmap_method="sequential",
                )
            d_aa, d_ms, d_pr = _exec_bwd_np(np.asarray(ct_logits), ctx_box[0])
            return (
                jnp.asarray(d_aa, dtype=diff.aatype_feat.dtype),
                jnp.asarray(d_ms, dtype=diff.msa_query_seq_32.dtype),
                jnp.asarray(d_pr, dtype=diff.profile.dtype),
            )

        _fast_cuda_logits.defvjp(_fast_fwd, _fast_bwd)

        logits_fp32 = _fast_cuda_logits(diff.aatype_feat, diff.msa_query_seq_32, diff.profile)
        seq_mask_t = aux.token_mask[:nt].astype(jnp.bool_)
        postproc_jit = _get_fast_cuda_distogram_postprocess_jit(
            first_break=float(self._disto_cfg.first_break),
            last_break=float(self._disto_cfg.last_break),
            num_bins=int(self._disto_cfg.num_bins),
            output_dtype=self._output_dtype,
        )
        logits, probs, contact_probs, bin_edges, pair_valid_mask, finite_ok = postproc_jit(
            logits_fp32, seq_mask_t
        )
        return (
            ForwardOutputNumeric(
                logits=logits,
                probs=probs,
                contact_probs=contact_probs,
                aux_diff=(),
            ),
            ForwardOutputNonDiff(
                bin_edges=bin_edges,
                pair_valid_mask=pair_valid_mask,
                finite_ok=finite_ok,
            ),
        )

    def _forward_prepacked_diff(
        self,
        *,
        diff: StepFeaturesDiff,
        aux: StepFeaturesAux,
        atoms: AtomFeaturesNumeric,
        identity: IdentityNumeric,
        static_s: Any,
        topo_s: Any,
        atom_map_s: StepAtomMap,
        identity_s: ModelIdentityFeatures,
        msa_query_grad: bool,
        feats_diff_declaration: DiffDeclaration,
        recycles: int,
        rng_key: Any,
        recycle_grad_mode: RecycleGradMode = "full",
        return_aux_embeddings: bool = False,
        detached_prefix_in: tuple[jax.Array, jax.Array, jax.Array] | None = None,
        detached_prefix_out: dict[str, Any] | None = None,
    ) -> tuple[ForwardOutputNumeric, ForwardOutputNonDiff, ForwardOutputMeta]:
        """Run exact same compiled AF3 Trunk + Distogram using pre-packed device PyTrees."""
        if recycles < 0:
            raise ValueError(f"recycles must be >= 0, got {recycles}.")
        if (
            static_s.token_bucket != atom_map_s.token_bucket
            or static_s.token_bucket != identity_s.token_bucket
        ):
            raise ValueError(
                f"token_bucket mismatch: static={static_s.token_bucket}, "
                f"atom_map={atom_map_s.token_bucket}, identity={identity_s.token_bucket}."
            )
        bg = static_s.background_msa
        msa_bucket = int(bg.static_rows.shape[0])
        if msa_bucket < self.num_msa:
            raise ValueError(
                f"msa_bucket={msa_bucket} is smaller than adapter num_msa={self.num_msa}; "
                "official AF3 padding requires msa_bucket >= num_msa (no silent shortening)."
            )
        feats_msa_sampling = getattr(bg, "msa_sampling", "af3")
        if feats_msa_sampling != self.msa_sampling:
            raise ValueError(
                f"BackgroundMsa.msa_sampling={feats_msa_sampling!r} disagrees with "
                f"AF3Adapter.msa_sampling={self.msa_sampling!r}; refusing silent strategy mismatch."
            )
        if self.msa_sampling == "fixed":
            if msa_bucket != self.num_msa:
                raise ValueError(
                    f"Fixed MSA features require msa_bucket==num_msa ({self.num_msa}), "
                    f"got msa_bucket={msa_bucket}; pre-select fixed MSA rows for the exact budget."
                )
            sel_dig = getattr(bg, "msa_selection_digest", None)
            if not isinstance(sel_dig, str) or not sel_dig.strip():
                raise ValueError(
                    "Fixed MSA features require a verified non-empty msa_selection_digest "
                    "from Tier 0 fixed-MSA preparation."
                )

        key = self._build_compile_key(
            token_bucket=int(static_s.token_bucket),
            atom_bucket=int(atom_map_s.atom_bucket),
            msa_bucket=int(msa_bucket),
            num_tpl=int(static_s.templates.aatype.shape[0]),
            num_tokens=int(topo_s.num_tokens),
            recycles=int(recycles),
            recycle_grad_mode=recycle_grad_mode,
            msa_query_grad=bool(msa_query_grad),
            return_aux_embeddings=bool(return_aux_embeddings),
        )
        fast_res = self._try_run_fast_cuda_prepacked(
            state_id=topo_s.state_id,
            num_tokens=int(topo_s.num_tokens),
            topology_digest=topo_s.topology_digest,
            atom_map_digest=atom_map_s.atom_map_digest,
            identity_digest=identity_s.identity_digest,
            msa_selection_digest=getattr(bg, "msa_selection_digest", None),
            msa_query_grad=bool(msa_query_grad),
            recycles=recycles,
            recycle_grad_mode=recycle_grad_mode,
            return_aux_embeddings=return_aux_embeddings,
            diff=diff,
            aux=aux,
            atoms=atoms,
            identity=identity,
            rng_key=rng_key,
            detached_prefix_in=detached_prefix_in,
            detached_prefix_out=detached_prefix_out,
        )
        if fast_res is not None:
            out_diff, out_nondiff = fast_res
        else:
            compiled_fn = self._get_or_compile(
                key,
                num_tokens=int(topo_s.num_tokens),
                recycles=recycles,
                recycle_grad_mode=recycle_grad_mode,
                msa_query_grad=bool(msa_query_grad),
                return_aux_embeddings=return_aux_embeddings,
            )
            out_diff, out_nondiff = self._run_compiled_with_optional_cross_step_prefix(
                compiled_fn=compiled_fn,
                compile_key=key,
                state_id=topo_s.state_id,
                topology_digest=topo_s.topology_digest,
                atom_map_digest=atom_map_s.atom_map_digest,
                identity_digest=identity_s.identity_digest,
                msa_selection_digest=getattr(bg, "msa_selection_digest", None),
                recycles=recycles,
                recycle_grad_mode=recycle_grad_mode,
                diff=diff,
                aux=aux,
                atoms=atoms,
                identity=identity,
                rng_key=rng_key,
                detached_prefix_in=detached_prefix_in,
                detached_prefix_out=detached_prefix_out,
            )

        detached: list[str] = []
        if recycles > 0 and recycle_grad_mode == "last_only":
            detached.append("recycle_prev")
        if not msa_query_grad:
            detached.append("msa_query_grad_disabled")
        adapter_decl = (
            DiffDeclaration(diff_kind="detached", detached_branches=tuple(detached))
            if detached
            else DiffDeclaration(diff_kind="analytic")
        )
        agg_decl = aggregate_diff_declarations([feats_diff_declaration, adapter_decl])
        meta = ForwardOutputMeta(
            state_id=topo_s.state_id,
            recycle_count=int(recycles),
            recycle_grad_mode=recycle_grad_mode,
            model_digest=self.loaded_params.model_digest,
            weights_digest=self.loaded_params.weights_digest,
            topology_digest=topo_s.topology_digest,
            atom_map_digest=atom_map_s.atom_map_digest,
            identity_digest=identity_s.identity_digest,
            precision_policy_digest=self.precision_policy.policy_digest,
            bin_endpoint_convention=DISTOGRAM_BIN_ENDPOINT_CONVENTION,
            diff_declaration=agg_decl,
            aux_skeleton=(
                self._emb_aux_skeleton if return_aux_embeddings else self._empty_aux_skeleton
            ),
        )
        return out_diff, out_nondiff, meta

    def forward(
        self,
        feats_s: StateStepFeatures,
        atom_map_s: StepAtomMap,
        identity_s: ModelIdentityFeatures,
        recycles: int,
        rng_key: Any,
        *,
        recycle_grad_mode: RecycleGradMode = "full",
        return_aux_embeddings: bool = False,
    ) -> StateForwardOutput:
        """Run locked AF3 Trunk + Distogram forward pass (differentiable w.r.t. ``feats_s``)."""
        if recycles < 0:
            raise ValueError(f"recycles must be >= 0, got {recycles}.")
        if feats_s.token_bucket != atom_map_s.token_bucket or feats_s.token_bucket != identity_s.token_bucket:
            raise ValueError(
                f"token_bucket mismatch: feats={feats_s.token_bucket}, "
                f"atom_map={atom_map_s.token_bucket}, identity={identity_s.token_bucket}."
            )
        msa_bucket = int(feats_s.msa_static_rows.shape[0])
        if msa_bucket < self.num_msa:
            raise ValueError(
                f"msa_bucket={msa_bucket} is smaller than adapter num_msa={self.num_msa}; "
                "official AF3 padding requires msa_bucket >= num_msa (no silent shortening)."
            )
        feats_msa_sampling = getattr(feats_s, "msa_sampling", "af3")
        if feats_msa_sampling != self.msa_sampling:
            raise ValueError(
                f"StateStepFeatures.msa_sampling={feats_msa_sampling!r} disagrees with "
                f"AF3Adapter.msa_sampling={self.msa_sampling!r}; refusing silent strategy mismatch."
            )
        # O(1) shape + provenance verification only (contiguous layout is validated
        # once at Tier 0 / init entrypoints so forward never triggers host array scans).
        if self.msa_sampling == "fixed":
            if msa_bucket != self.num_msa:
                raise ValueError(
                    f"Fixed MSA features require msa_bucket==num_msa ({self.num_msa}), "
                    f"got msa_bucket={msa_bucket}; pre-select fixed MSA rows for the exact budget."
                )
            sel_dig = getattr(feats_s, "msa_selection_digest", None)
            if not isinstance(sel_dig, str) or not sel_dig.strip():
                raise ValueError(
                    "Fixed MSA features require a verified non-empty msa_selection_digest "
                    "from Tier 0 fixed-MSA preparation."
                )

        if self.compute_backend in ACCELERATED_COMPUTE_BACKENDS:
            diff, aux, feats_meta, atoms, identity = self._pack_inputs_cached(
                feats_s, atom_map_s, identity_s
            )
        else:
            diff, aux, feats_meta = pack_step_features(feats_s)
            atoms = pack_atom_features(atom_map_s)
            identity = pack_identity(identity_s)

        key = self._compile_key(
            feats_s=feats_s,
            atom_map_s=atom_map_s,
            recycles=recycles,
            recycle_grad_mode=recycle_grad_mode,
            return_aux_embeddings=return_aux_embeddings,
        )
        fast_res = self._try_run_fast_cuda_prepacked(
            state_id=feats_meta.state_id,
            num_tokens=int(feats_meta.num_tokens),
            topology_digest=feats_meta.topology_digest,
            atom_map_digest=atom_map_s.atom_map_digest,
            identity_digest=identity_s.identity_digest,
            msa_selection_digest=feats_meta.msa_selection_digest,
            msa_query_grad=bool(feats_meta.msa_query_grad),
            recycles=recycles,
            recycle_grad_mode=recycle_grad_mode,
            return_aux_embeddings=return_aux_embeddings,
            diff=diff,
            aux=aux,
            atoms=atoms,
            identity=identity,
            rng_key=rng_key,
        )
        if fast_res is not None:
            out_diff, out_nondiff = fast_res
        else:
            compiled_fn = self._get_or_compile(
                key,
                num_tokens=feats_meta.num_tokens,
                recycles=recycles,
                recycle_grad_mode=recycle_grad_mode,
                msa_query_grad=feats_meta.msa_query_grad,
                return_aux_embeddings=return_aux_embeddings,
            )
            out_diff, out_nondiff = self._run_compiled_with_optional_cross_step_prefix(
                compiled_fn=compiled_fn,
                compile_key=key,
                state_id=feats_meta.state_id,
                topology_digest=feats_meta.topology_digest,
                atom_map_digest=atom_map_s.atom_map_digest,
                identity_digest=identity_s.identity_digest,
                msa_selection_digest=feats_meta.msa_selection_digest,
                recycles=recycles,
                recycle_grad_mode=recycle_grad_mode,
                diff=diff,
                aux=aux,
                atoms=atoms,
                identity=identity,
                rng_key=rng_key,
            )

        meta = ForwardOutputMeta(
            state_id=feats_meta.state_id,
            recycle_count=int(recycles),
            recycle_grad_mode=recycle_grad_mode,
            model_digest=self.loaded_params.model_digest,
            weights_digest=self.loaded_params.weights_digest,
            topology_digest=feats_meta.topology_digest,
            atom_map_digest=atom_map_s.atom_map_digest,
            identity_digest=identity_s.identity_digest,
            precision_policy_digest=self.precision_policy.policy_digest,
            bin_endpoint_convention=DISTOGRAM_BIN_ENDPOINT_CONVENTION,
            diff_declaration=self._adapter_diff_declaration(
                feats_s, recycles, recycle_grad_mode
            ),
            aux_skeleton=(
                self._emb_aux_skeleton if return_aux_embeddings else self._empty_aux_skeleton
            ),
        )
        return unpack_forward_output(out_diff, out_nondiff, meta)

    def forward_legacy_plain(
        self,
        feats_s: StateStepFeatures,
        atom_map_s: StepAtomMap,
        identity_s: ModelIdentityFeatures,
        recycles: int,
        rng_key: Any,
        *,
        recycle_grad_mode: RecycleGradMode = "full",
        return_aux_embeddings: bool = False,
    ) -> StateForwardOutput:
        """Read-only legacy plain-forward execution path retained strictly for comparison/reference."""
        if recycles < 0:
            raise ValueError(f"recycles must be >= 0, got {recycles}.")
        diff, aux, feats_meta = pack_step_features(feats_s)
        atoms = pack_atom_features(atom_map_s)
        identity = pack_identity(identity_s)
        key = self._compile_key(
            feats_s=feats_s,
            atom_map_s=atom_map_s,
            recycles=recycles,
            recycle_grad_mode=recycle_grad_mode,
            return_aux_embeddings=return_aux_embeddings,
        )
        raw_fn = self._get_or_compile_legacy_plain(
            key,
            num_tokens=feats_meta.num_tokens,
            recycles=recycles,
            recycle_grad_mode=recycle_grad_mode,
            msa_query_grad=feats_meta.msa_query_grad,
            return_aux_embeddings=return_aux_embeddings,
        )
        out_diff, out_nondiff = raw_fn(diff, aux, atoms, identity, rng_key)
        meta = ForwardOutputMeta(
            state_id=feats_meta.state_id,
            recycle_count=int(recycles),
            recycle_grad_mode=recycle_grad_mode,
            model_digest=self.loaded_params.model_digest,
            weights_digest=self.loaded_params.weights_digest,
            topology_digest=feats_meta.topology_digest,
            atom_map_digest=atom_map_s.atom_map_digest,
            identity_digest=identity_s.identity_digest,
            precision_policy_digest=self.precision_policy.policy_digest,
            bin_endpoint_convention=DISTOGRAM_BIN_ENDPOINT_CONVENTION,
            diff_declaration=self._adapter_diff_declaration(
                feats_s, recycles, recycle_grad_mode
            ),
            aux_skeleton=(
                self._emb_aux_skeleton if return_aux_embeddings else self._empty_aux_skeleton
            ),
        )
        return unpack_forward_output(out_diff, out_nondiff, meta)
