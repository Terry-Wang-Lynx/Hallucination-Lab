"""Locked AlphaFold 3 (b2f3d45) Trunk + Distogram differentiable adapter (zero Diffusion).

Strict architectural invariants (PR1, M1, r1/r1a):
1. NEVER imports ``diffusion_head``, ``confidence_head``, or ``alphafold3.model.model``.
2. Loads ONLY the exact 173 Trunk + Distogram Haiku parameter scopes from
   ``af3.bin`` (physically omitting all 104 DiffusionHead and 51 ConfidenceHead
   scopes before device transfer) and verifies scope count == 173.
3. Preserves exact official AF3 RNG split order (``hk.next_rng_key()`` at entry,
   per-recycle ``split`` -> ``_embed_template_pair`` -> ``shuffle_msa``) for
   hard-input forward parity.
4. Enforces strict AF3 precision policy validation and honest effective kernel metadata:
   - Supported: ``bfloat16`` compute (with ``native_mixed_bf16_fp32`` or ``float32``
     weight storage) and ``float32`` compute (strictly requiring ``float32`` weight
     storage; the verified ``PrecisionPolicy.fp32_verification()`` preset additionally
     selects ``flash_attention_implementation='xla'``, ``use_glu_kernel=False``, and
     ``matmul_precision='highest'``).
   - Compute dtype (e.g. ``float32`` vs ``bfloat16``) and kernel fusion are independent:
     ``PrecisionPolicy.use_glu_kernel`` configures AF3 ``Evoformer.Config`` exposed
     ``BaseConfig`` switches (``pairformer`` / ``msa_stack`` / ``template``) only, while
     unmodified official ``atom_cross_att_encoder`` (``diffusion_transformer.transition_block``)
     fixes ``use_glu_kernel=True`` via ``tokamax.gated_linear_unit`` default dispatch
     (``implementation=None``) in the declared compute dtype and ``matmul_precision``.
     ``AF3Adapter.effective_kernel_policy`` exposes this pure-host summary without
     fabricating which concrete runtime kernel tokamax selects.
   - Explicitly REJECTS ``float64`` AF3 trunk / weight storage (reserved for
     independent algebraic unit tests; never silently downcast to float32).
5. Enforces strict MSA bucket length ``msa_bucket >= config.num_msa`` (default 1024);
   never silently truncates official ``num_msa`` computation.
6. Supports ``recycle_grad_mode in {'full', 'last_only'}``, configurable
   ``remat_pairformer`` & ``remat_recycle``, differentiable ``aatype_feat``,
   ``profile``, and ``msa_query_seq_32`` (gated by ``msa_query_grad`` with canonical
   detached branch name ``"msa_query_grad_disabled"``), and optional
   ``return_aux_embeddings`` (complete ``Y_s`` PyTree per r1a #3).
7. Tier 1b JIT compilation cache keys NEVER include dynamic per-step digests
   (``atom_map_digest``, ``identity_digest``, ``topology_digest``, ``state_id``)
   or ``num_active_atoms``.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
from pathlib import Path
import sys
from typing import Any, Final, Mapping

from absl import flags as absl_flags

from alphafold3.common import base_config
from alphafold3.model import features as af3_features
from alphafold3.model import model_config as af3_model_config
from alphafold3.model import params as af3_params
from alphafold3.model.atom_layout import atom_layout as af3_atom_layout
from alphafold3.model.components import haiku_modules as hm
from alphafold3.model.components import utils as af3_utils
from alphafold3.model.network import atom_cross_attention
from alphafold3.model.network import distogram_head
from alphafold3.model.network import evoformer as af3_evoformer
from alphafold3.model.network import featurization as af3_featurization
from alphafold3.model.network import modules as af3_modules
from alphafold3.model.network import template_modules
import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from hallucination_lab.contracts import (
    AF3_EVOFORMER_USE_GLU_KERNEL_CONFIG_FIELDS,
    DISTOGRAM_BIN_ENDPOINT_CONVENTION,
    DiffDeclaration,
    ModelIdentityFeatures,
    MsaSamplingMode,
    PrecisionPolicy,
    RecycleGradMode,
    StateForwardOutput,
    StateStepFeatures,
    StepAtomMap,
    VALID_MSA_SAMPLING_MODES,
    aggregate_diff_declarations,
    build_af3_effective_kernel_policy_from_precision,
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


def load_af3_distogram_params(
    model_path: str | Path,
    precision_policy: PrecisionPolicy,
    *,
    model_name: str | None = None,
) -> LoadedAF3Params:
    """Stream AF3 weights and keep ONLY the 173 Trunk + Distogram Haiku scopes.

    Args:
      model_path: Path to an ``af3.bin`` / ``af3.bin.zst`` file OR a model
        directory containing AF3 weights.
      precision_policy: Explicit supported AF3 storage & compute precision contract.
      model_name: Optional model name when ``model_path`` is a directory with
        multiple models.
    """
    validate_af3_precision_policy(precision_policy)
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"AF3 weights path does not exist: {path}")

    if path.is_file():
        model_files = [path]
        is_compressed = path.name.endswith(".zst")
    else:
        model_files, is_compressed = af3_params.select_model_files(path, model_name=model_name)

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

    # Hard structural zero-Diffusion / zero-Confidence assertions.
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
    return LoadedAF3Params(
        params=jax_params,
        scope_count=scope_count,
        tensor_count=tensor_count,
        dtype_histogram=dtype_counts,
        identifier_hex=identifier_hex,
        weights_digest=weights_digest,
        model_digest=model_digest,
        precision_policy=precision_policy,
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
    ref_structure: af3_features.RefStructure
    predicted_structure_info: af3_features.PredictedStructureInfo
    atom_cross_att: af3_features.AtomCrossAtt
    templates: af3_features.Templates
    polymer_ligand_bond_info: af3_features.PolymerLigandBondInfo
    ligand_ligand_bond_info: af3_features.LigandLigandBondInfo


def _build_trunk_batch_shim(
    aux: StepFeaturesAux,
    atoms: AtomFeaturesNumeric,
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
        ref_structure=af3_features.RefStructure(
            positions=atoms.ref_pos,
            mask=atoms.ref_mask,
            element=atoms.ref_element,
            charge=atoms.ref_charge,
            atom_name_chars=atoms.ref_atom_name_chars,
            ref_space_uid=atoms.ref_space_uid,
        ),
        predicted_structure_info=af3_features.PredictedStructureInfo(
            atom_mask=atoms.pred_dense_atom_mask,
            residue_center_index=None,  # Unused by atom_cross_att_encoder
        ),
        atom_cross_att=af3_features.AtomCrossAtt(
            token_atoms_to_queries=_to_af3_gather_info(atoms.token_atoms_to_queries),
            tokens_to_queries=_to_af3_gather_info(atoms.tokens_to_queries),
            tokens_to_keys=_to_af3_gather_info(atoms.tokens_to_keys),
            queries_to_keys=_to_af3_gather_info(atoms.queries_to_keys),
            queries_to_token_atoms=_to_af3_gather_info(atoms.queries_to_token_atoms),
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


def build_effective_kernel_policy(
    precision_policy: PrecisionPolicy,
    *,
    evo_cfg: af3_evoformer.Evoformer.Config | None = None,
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
        evo_cfg, _, _ = _build_af3_configs(precision_policy)
    evo_glu_fields = _collect_use_glu_kernel_fields(evo_cfg)
    if tuple(evo_glu_fields.keys()) != AF3_EVOFORMER_USE_GLU_KERNEL_CONFIG_FIELDS:
        raise RuntimeError(
            "Live AF3 Evoformer.Config use_glu_kernel fields drifted from locked "
            "AF3_EVOFORMER_USE_GLU_KERNEL_CONFIG_FIELDS."
        )
    return build_af3_effective_kernel_policy_from_precision(
        precision_policy,
        evoformer_config_fields=evo_glu_fields,
    )


def _build_af3_configs(
    precision_policy: PrecisionPolicy,
    *,
    num_msa: int = 1024,
) -> tuple[af3_evoformer.Evoformer.Config, distogram_head.DistogramHead.Config, af3_model_config.GlobalConfig]:
    """Build official AF3 Trunk & Distogram configs matching ``PrecisionPolicy``."""
    validate_af3_precision_policy(precision_policy)
    if not isinstance(num_msa, int) or isinstance(num_msa, bool) or num_msa <= 0:
        raise ValueError(f"num_msa must be a positive int, got {num_msa!r}.")
    bfloat16_mode = "all" if precision_policy.model_compute_dtype == "bfloat16" else "none"
    global_cfg = af3_model_config.GlobalConfig(
        bfloat16=bfloat16_mode,
        flash_attention_implementation=precision_policy.flash_attention_implementation,
    )
    evo_cfg = af3_evoformer.Evoformer.Config(num_msa=num_msa)
    _set_use_glu_kernel_recursive(evo_cfg, precision_policy.use_glu_kernel)
    disto_cfg = distogram_head.DistogramHead.Config()
    return evo_cfg, disto_cfg, global_cfg


# ---------------------------------------------------------------------------
# Differentiable Trunk + Distogram Haiku Modules (exact 173 parameter scopes)
# ---------------------------------------------------------------------------

class _DifferentiableEvoformer(hk.Module):
    """Exact mirror of AF3 ``Evoformer`` with differentiable query-MSA injection and remat."""

    def __init__(
        self,
        config: af3_evoformer.Evoformer.Config,
        global_config: af3_model_config.GlobalConfig,
        *,
        msa_query_grad: bool,
        remat_pairformer: bool,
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
    ) -> jnp.ndarray:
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
        template_module = template_modules.TemplateEmbedding(
            self.config.template, self.global_config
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

        evoformer_stack = hk.experimental.layer_stack(self.config.msa_stack.num_layer)(
            evoformer_fn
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
            pair_activations = self._embed_bonds(batch, pair_activations)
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


# ---------------------------------------------------------------------------
# Public AF3Adapter with Tier 1b Compilation Cache (zero dynamic digests in key)
# ---------------------------------------------------------------------------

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
    ):
        if not absl_flags.FLAGS.is_parsed():
            # Prevent tokamax lazy config from crashing on non-absl CLI/pytest argv (e.g. -v -o).
            absl_flags.FLAGS([sys.argv[0] if sys.argv else "hallucination_lab"], known_only=True)
        validate_af3_precision_policy(loaded_params.precision_policy)
        if not isinstance(msa_sampling, str) or msa_sampling not in VALID_MSA_SAMPLING_MODES:
            raise ValueError(
                f"msa_sampling must be one of {sorted(VALID_MSA_SAMPLING_MODES)}, got {msa_sampling!r}."
            )
        self.loaded_params = loaded_params
        self.precision_policy = loaded_params.precision_policy
        self.num_msa = int(num_msa)
        self.msa_sampling: MsaSamplingMode = msa_sampling
        self.remat_pairformer = bool(remat_pairformer)
        self.remat_recycle = bool(remat_recycle)
        self._evo_cfg, self._disto_cfg, self._global_cfg = _build_af3_configs(
            self.precision_policy,
            num_msa=self.num_msa,
        )
        self._effective_kernel_policy = build_effective_kernel_policy(
            self.precision_policy,
            evo_cfg=self._evo_cfg,
        )
        self._output_dtype = dtype_from_name(self.precision_policy.output_dtype)
        self._compiled_fns: dict[tuple[Any, ...], Any] = {}
        self._trace_counts: dict[tuple[Any, ...], int] = {}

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
    ) -> AF3Adapter:
        policy = precision_policy or PrecisionPolicy.native_af3()
        loaded = load_af3_distogram_params(
            model_path=model_path,
            precision_policy=policy,
            model_name=model_name,
        )
        return cls(
            loaded,
            num_msa=num_msa,
            msa_sampling=msa_sampling,
            remat_pairformer=remat_pairformer,
            remat_recycle=remat_recycle,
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

    def _compile_key(
        self,
        feats_s: StateStepFeatures,
        atom_map_s: StepAtomMap,
        recycles: int,
        recycle_grad_mode: RecycleGradMode,
        return_aux_embeddings: bool,
    ) -> tuple[Any, ...]:
        """Tier 1b JIT compile key (NEVER includes dynamic digests or num_active_atoms)."""
        return (
            self.precision_policy.policy_digest,
            int(self.num_msa),
            str(self.msa_sampling),
            int(feats_s.token_bucket),
            int(atom_map_s.atom_bucket),
            int(feats_s.msa_static_rows.shape[0]),
            int(feats_s.templates.aatype.shape[0]),
            int(feats_s.num_tokens),
            int(recycles),
            str(recycle_grad_mode),
            bool(feats_s.msa_query_grad),
            bool(self.remat_pairformer),
            bool(self.remat_recycle),
            bool(return_aux_embeddings),
        )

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
        fn = self._compiled_fns.get(key)
        if fn is not None:
            return fn

        evo_cfg = self._evo_cfg
        disto_cfg = self._disto_cfg
        global_cfg = self._global_cfg
        remat_pf = self.remat_pairformer
        remat_rc = self.remat_recycle
        msa_sampling_mode = self.msa_sampling
        output_dtype = self._output_dtype
        matmul_prec = self.precision_policy.matmul_precision
        params = self.loaded_params.params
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
            trace_counts[key] = trace_counts.get(key, 0) + 1
            with jax.default_matmul_precision(matmul_prec):
                return transformed.apply(params, rng_key, diff, aux, atoms, identity)

        self._compiled_fns[key] = _compiled
        return _compiled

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
        compiled_fn = self._get_or_compile(
            key,
            num_tokens=feats_meta.num_tokens,
            recycles=recycles,
            recycle_grad_mode=recycle_grad_mode,
            msa_query_grad=feats_meta.msa_query_grad,
            return_aux_embeddings=return_aux_embeddings,
        )
        out_diff, out_nondiff = compiled_fn(diff, aux, atoms, identity, rng_key)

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
