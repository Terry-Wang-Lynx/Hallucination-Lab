"""Run the AlphaFold 3 trunk and distogram head through JAX or CUDA.

Both packed and unpacked inputs use the same dispatcher. Both CUDA profiles use _try_run_fast_cuda_prepacked.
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
import math
from pathlib import Path
import sys
import threading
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
    StateTopologyMap,
    StepAtomMap,
    VALID_MSA_SAMPLING_MODES,
    aggregate_diff_declarations,
    build_af3_effective_kernel_policy_from_precision,
    resolve_execution_plan,
    resolve_tier_and_implementation,
    sha256_canonical_json,
    validate_af3_precision_policy_contract,
)
from hallucination_lab.engine.alphabet import AF3_MSA_ONEHOT_DIM
from hallucination_lab.engine.pytree import (
    AtomFeaturesNumeric,
    ForwardOutputMeta,
    ForwardOutputNonDiff,
    ForwardOutputNumeric,
    GatherInfoNumeric,
    IdentityNumeric,
    StepFeaturesAux,
    StepFeaturesDiff,
    StepFeaturesMeta,
    dtype_from_name,
    pack_atom_features,
    pack_identity,
    pack_step_features,
    split_aux_outputs,
    unpack_forward_output,
)

EXPECTED_TRUNK_DISTOGRAM_SCOPE_COUNT: Final[int] = 173
AF3_REFERENCE_COMMIT: Final[str] = "b2f3d45fbfcacc5183bd5345d15df93571b8437f"


def _is_trunk_or_distogram_scope(scope: str) -> bool:
    """Return True iff ``scope`` belongs strictly to AF3 Trunk or DistogramHead."""
    return scope == "diffuser/evoformer" or scope.startswith((
        "diffuser/distogram_head/", "diffuser/evoformer_conditioning", "diffuser/evoformer/",
    ))


@dataclasses.dataclass(kw_only=True)
class LoadedAF3Params:
    """Share one set of parameters across all views of the same weights."""

    precision_policy: PrecisionPolicy
    weights_digest: str
    model_digest: str
    source_model_path: Path
    source_model_name: str | None
    fast_cuda_bundle: Any = None
    fast_cuda_fallback_reason: str | None = None
    params: hk.Params | None = None

    def jax_params(self) -> hk.Params:
        """CUDA needs the JAX copy only on a fallback."""
        if self.params is None:
            self.params, _, _ = _stream_af3_jax_params(
                self.source_model_path, self.precision_policy, model_name=self.source_model_name,
            )
        return self.params


def _stream_af3_jax_params(
    model_path: str | Path,
    precision_policy: PrecisionPolicy,
    *,
    model_name: str | None = None,
) -> tuple[hk.Params, str, str]:
    from .cuda_runtime import resolve_af3_model_files

    path = Path(model_path)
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

    from ..environment import file_versions

    storage_mode = precision_policy.model_weights_storage_dtype
    dtype = jnp.float32 if storage_mode == "float32" else None
    jax_params = {
        scope: {name: jnp.asarray(arr, dtype=dtype) for name, arr in tensors.items()}
        for scope, tensors in raw_params.items()
    }
    # Use the same file identity as the resident cache. No second CPU copy of model tensors.
    weights_digest = sha256_canonical_json(file_versions(model_files))
    model_digest = sha256_canonical_json({
        "af3_reference_commit": AF3_REFERENCE_COMMIT,
        "identifier_hex": identifier_bytes.hex(),
        "weights_storage_dtype": storage_mode,
        "weights_digest": weights_digest,
    })
    return jax_params, weights_digest, model_digest


def load_af3_distogram_params(
    model_path: str | Path,
    precision_policy: PrecisionPolicy,
    *,
    model_name: str | None = None,
    implementation: Implementation | None = None,
    fast_cuda_dir: str | Path | None = None,
    fast_cuda_disable_reason: str | None = None,
) -> LoadedAF3Params:
    """Select the requested model and defer its JAX copy if a CUDA bundle is available."""
    validate_af3_precision_policy_contract(precision_policy)
    _, eff_impl = resolve_tier_and_implementation(
        precision_tier=precision_policy.tier,
        implementation=implementation,
    )
    path = Path(model_path)
    reason = fast_cuda_disable_reason
    if eff_impl in CUDA_IMPLEMENTATIONS and reason is None:
        from .cuda_runtime import try_resolve_verified_bundle

        bundle, reason = try_resolve_verified_bundle(path, model_name=model_name, fast_cuda_dir=fast_cuda_dir)
        if bundle is not None:
            weights_digest = sha256_canonical_json({
                "backend": "hl_cuda_r10",
                "checkpoint_sha256": bundle.checkpoint_sha256,
                "manifest_sha256": bundle.manifest_sha256,
            })
            model_digest = sha256_canonical_json({
                "af3_reference_commit": AF3_REFERENCE_COMMIT,
                "backend": "hl_cuda_r10",
                "checkpoint_sha256": bundle.checkpoint_sha256,
                "manifest_sha256": bundle.manifest_sha256,
                "grad_lib_sha256": bundle.grad_lib_sha256,
                "fwd_lib_sha256": bundle.fwd_lib_sha256,
            })
            return LoadedAF3Params(
                weights_digest=weights_digest, model_digest=model_digest, precision_policy=precision_policy,
                source_model_path=path, source_model_name=model_name, fast_cuda_bundle=bundle,
            )

    params, weights_digest, model_digest = _stream_af3_jax_params(path, precision_policy, model_name=model_name)
    return LoadedAF3Params(
        params=params, weights_digest=weights_digest, model_digest=model_digest, precision_policy=precision_policy,
        source_model_path=path, source_model_name=model_name, fast_cuda_fallback_reason=reason,
    )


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


def _glu_settings(cfg: base_config.BaseConfig, prefix: str = "evoformer"):
    """Visit exposed GLU settings, including nested submodules."""
    for field in dataclasses.fields(cfg):
        path = f"{prefix}.{field.name}"
        if field.name == "use_glu_kernel":
            yield path, cfg
        elif isinstance(child := getattr(cfg, field.name), base_config.BaseConfig):
            yield from _glu_settings(child, path)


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


def _with_aux_vjp(raw, num_inputs, num_fixed):
    """Initialization and head return (output, auxiliary). Only the first inputs differentiate."""
    def forward(*args):
        inputs, fixed = args[:num_inputs], args[num_inputs:]

        def apply(*xs):
            return raw(*xs, *fixed)

        out, pullback, auxiliary = jax.vjp(apply, *inputs, has_aux=True)
        return (out, auxiliary), pullback

    @jax.custom_vjp
    def wrapped(*args):
        return forward(*args)[0]

    def backward(pullback, cotangents):
        return pullback(cotangents[0]) + (None,) * num_fixed

    wrapped.defvjp(forward, backward)
    return wrapped


def _recycle_vjp(raw, num_fixed):
    """Both variants use the same primal linearization of the four differentiable inputs.

    The final pass retains the pullback. Earlier passes may retain only the
    inputs and recompute the pullback during the backward pass.
    """
    def forward(pair, single, query, target, *fixed):
        def apply(pp, ps, mq, tf):
            return raw(pp, ps, mq, tf, *fixed)

        return jax.vjp(apply, pair, single, query, target)

    def primal(*args):
        return forward(*args)[0]

    def backward(pullback, cotangents):
        return pullback(cotangents) + (None,) * num_fixed

    def save_inputs(*args):
        return primal(*args), args

    def recompute(args, cotangents):
        return backward(forward(*args)[1], cotangents)

    saved = jax.custom_vjp(primal)
    saved.defvjp(forward, backward)
    remat = jax.custom_vjp(primal)
    remat.defvjp(save_inputs, recompute)
    return saved, remat


def build_effective_kernel_policy(
    precision_policy: PrecisionPolicy,
    *,
    evo_cfg: af3_evoformer.Evoformer.Config | None = None,
    compute_backend: ComputeBackend = "native",
    execution_mode: ExecutionMode = "auto",
    implementation: Implementation | None = None,
    fast_cuda_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Read the live Evoformer configuration for the backend execution report."""
    if evo_cfg is None:
        evo_cfg, _, _ = _build_af3_configs(precision_policy, compute_backend=compute_backend)
    evo_glu_fields = {path: bool(node.use_glu_kernel) for path, node in _glu_settings(evo_cfg)}
    if tuple(sorted(evo_glu_fields)) != AF3_EVOFORMER_USE_GLU_KERNEL_CONFIG_FIELDS:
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
        fast_cuda_info=fast_cuda_info,
    )


def _build_af3_configs(
    precision_policy: PrecisionPolicy,
    *,
    num_msa: int = 1024,
    compute_backend: ComputeBackend = "native",
) -> tuple[af3_evoformer.Evoformer.Config, distogram_head.DistogramHead.Config, af3_model_config.GlobalConfig]:
    """Build official AF3 Trunk & Distogram configs matching ``PrecisionPolicy``."""
    validate_af3_precision_policy_contract(precision_policy)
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
    for _, node in _glu_settings(evo_cfg):
        node.use_glu_kernel = precision_policy.use_glu_kernel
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
            # Fixed-MSA mode: background MSA rows were deterministically selected once during
            # input preparation per (root_seed, state_id) with valid rows packed contiguously before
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
# Public AF3Adapter with compilation cache (dynamic digests excluded from cache keys)
# ---------------------------------------------------------------------------

def _unwrap_concrete_pytree(tree: Any) -> tuple[Any, bool]:
    """Return ``(concrete_tree, is_concrete)`` without allocating a new wrapper if already concrete."""
    leaves = jax.tree_util.tree_leaves(tree)
    if not any(isinstance(x, jax.core.Tracer) for x in leaves):
        return tree, True
    unwrapped = jax.tree_util.tree_map(jax.lax.stop_gradient, tree)
    if any(isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves(unwrapped)):
        return unwrapped, False
    return unwrapped, True


@dataclasses.dataclass(frozen=True)
class _JaxPrefixEntry:
    """Per-state detached-prefix cache entry for identical-input last_only reuse."""

    key: tuple[Any, ...]
    diff: StepFeaturesDiff
    static: tuple[StepFeaturesAux, AtomFeaturesNumeric, IdentityNumeric]
    rng_raw: Any
    rng_data: jax.Array
    prefix: tuple[jax.Array, jax.Array, jax.Array]
    verified: bool = False


def _is_live_jax_array(x: Any) -> bool:
    return isinstance(x, jax.Array) and not x.is_deleted()


def _is_immutable_leaf(x: Any) -> bool:
    if isinstance(x, jax.Array):
        return not x.is_deleted()
    return isinstance(x, (int, bool, str, bytes, type(None))) or (isinstance(x, float) and math.isfinite(x))


def _all_immutable_leaves(tree: Any) -> bool:
    return all(_is_immutable_leaf(x) for x in jax.tree_util.tree_leaves(tree))


def _freeze_tree(tree: Any) -> Any:
    if _all_immutable_leaves(tree):
        return tree
    return jax.tree_util.tree_map(lambda x: jnp.asarray(x) if isinstance(x, np.ndarray) else x, tree)


def _float_bits(x: jax.Array) -> jax.Array:
    if x.dtype in (jnp.float16, jnp.bfloat16, jnp.float32, jnp.float64):
        return jax.lax.bitcast_convert_type(x, {2: jnp.uint16, 4: jnp.uint32, 8: jnp.uint64}[x.dtype.itemsize])
    return x


@jax.jit
def _check_arrays_equal_and_finite(
    cur: tuple[jax.Array, ...], prev: tuple[jax.Array, ...], extra: tuple[jax.Array, ...],
) -> jax.Array:
    """Return bool[2] = [all_ok, all_checked_finite] in one fused device check."""
    fin = [jnp.all(jnp.isfinite(x)) for x in (*cur, *extra) if jnp.issubdtype(x.dtype, jnp.floating)]
    all_fin = jnp.all(jnp.stack(fin)) if fin else jnp.asarray(True)
    eq = [jnp.all(jnp.equal(_float_bits(a), _float_bits(b))) for a, b in zip(cur, prev)]
    return jnp.stack([all_fin & (jnp.all(jnp.stack(eq)) if eq else jnp.asarray(True)), all_fin])


def _match_pytree(cur: Any, prev: Any, *, verified: bool, cmp_cur: list, cmp_prev: list, extra: list) -> bool:
    """Match structure and scalar leaves, collecting array leaves that need device checks."""
    if cur is prev and _all_immutable_leaves(cur):
        if not verified:
            extra.extend(
                x for x in jax.tree_util.tree_leaves(cur)
                if isinstance(x, jax.Array) and jnp.issubdtype(x.dtype, jnp.floating)
            )
        return True
    cl, cd = jax.tree_util.tree_flatten(cur)
    pl, pd = jax.tree_util.tree_flatten(prev)
    if cd != pd or len(cl) != len(pl):
        return False
    for a, b in zip(cl, pl):
        if _is_live_jax_array(a) and a is b:
            if not verified and jnp.issubdtype(a.dtype, jnp.floating):
                extra.append(a)
        elif isinstance(a, (jax.Array, np.ndarray)) and isinstance(b, (jax.Array, np.ndarray)):
            if a.shape != b.shape or a.dtype != b.dtype:
                return False
            if (isinstance(a, jax.Array) and a.is_deleted()) or (isinstance(b, jax.Array) and b.is_deleted()):
                return False
            cmp_cur.append(jnp.asarray(a))
            cmp_prev.append(jnp.asarray(b))
        elif type(a) is not type(b):
            return False
        elif isinstance(a, float):
            if not (math.isfinite(a) and math.isfinite(b) and a == b and math.copysign(1.0, a) == math.copysign(1.0, b)):
                return False
        elif a != b:
            return False
    return True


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
        _compiled_cache_maxsize: int = 16,
        _device_pack_cache_maxsize: int = 16,
    ):
        if not absl_flags.FLAGS.is_parsed():
            # Prevent tokamax lazy config from crashing on non-absl CLI/pytest argv (e.g. -v -o).
            absl_flags.FLAGS([sys.argv[0] if sys.argv else "hallucination_lab"], known_only=True)
        if not isinstance(msa_sampling, str) or msa_sampling not in VALID_MSA_SAMPLING_MODES:
            raise ValueError(
                f"msa_sampling must be one of {sorted(VALID_MSA_SAMPLING_MODES)}, got {msa_sampling!r}."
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
        default_remat = eff_compute_backend == "cached_remat"
        eff_remat_msa = default_remat if remat_msa_stack is None else bool(remat_msa_stack)
        eff_remat_tpl = default_remat if remat_template is None else bool(remat_template)
        if eff_compute_backend != "cached_remat" and (eff_remat_msa or eff_remat_tpl):
            raise ValueError(
                f"compute_backend={eff_compute_backend!r} keeps the non-rematerialized MSA/template trunk "
                "path unchanged and does not allow enabling remat_msa_stack or remat_template; "
                "use compute_backend='cached_remat'."
            )
        self.loaded_params = loaded_params
        self.weights_digest = loaded_params.weights_digest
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
        self._evo_cfg, self._disto_cfg, self._global_cfg = _build_af3_configs(
            self.precision_policy,
            num_msa=self.num_msa,
            compute_backend=self.compute_backend,
        )
        self._fast_cuda_runtime: Any = None
        self._owns_fast_cuda_runtime = _shared_fast_cuda_runtime is None
        self._cuda_init_fallback_reason: str | None = None
        self._cuda_profile: Any = None
        fast_cuda_info: dict[str, Any] | None = None
        if self.implementation in CUDA_IMPLEMENTATIONS and self.compute_backend == "cached_remat":
            from hallucination_lab.backends.cuda_runtime import (  # noqa: PLC0415
                CudaRuntime,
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
            bundle = loaded_params.fast_cuda_bundle
            reason = fast_cuda_disable_reason or loaded_params.fast_cuda_fallback_reason
            if self.num_msa > 1024 and reason is None:
                reason = f"num_msa_{self.num_msa}_exceeds_fast_cuda_cap_1024"
            if bundle is None or reason is not None:
                self._cuda_init_fallback_reason = reason or "fast_cuda_bundle_unavailable"
                fast_cuda_info = build_fast_cuda_policy_info(None, fallback_reason=self._cuda_init_fallback_reason)
            else:
                if _shared_fast_cuda_runtime is None:
                    self._fast_cuda_runtime = CudaRuntime(bundle, **dataclasses.asdict(profile))
                else:
                    if not _shared_fast_cuda_runtime.matches(bundle, profile):
                        raise ValueError("Shared CUDA runtime does not match the requested profile.")
                    self._fast_cuda_runtime = _shared_fast_cuda_runtime
                fast_cuda_info = build_fast_cuda_policy_info(bundle, profile=profile)
        self.fast_cuda_active: bool = self._fast_cuda_runtime is not None
        # This adapter owns its host arrays, device packs and compiled functions.
        # In a batch, ResidentRuntime lends it weights and a shared CUDA runtime,
        # then clears detached prefixes and callback contexts at task boundaries.
        # close() releases native handles only when this adapter owns the runtime.
        self._cuda_arrays: OrderedDict[int, tuple[Any, dict, object, bool]] = OrderedDict()
        self._fast_cuda_cuda_calls: int = 0
        self._fast_cuda_runtime_fallback_calls: int = 0
        self._fast_cuda_runtime_fallback_counts: dict[str, int] = {}
        self._effective_kernel_policy = build_effective_kernel_policy(
            self.precision_policy,
            evo_cfg=self._evo_cfg,
            compute_backend=self.compute_backend,
            execution_mode=self.execution_mode,
            implementation=self.implementation,
            fast_cuda_info=fast_cuda_info,
        )
        if self.compute_backend == "cached_remat":
            self._effective_kernel_policy["compute_backend"]["remat_msa_stack"] = self.remat_msa_stack
            self._effective_kernel_policy["compute_backend"]["remat_template"] = self.remat_template
        self._output_dtype = dtype_from_name(self.precision_policy.output_dtype)
        self._compiled_cache_maxsize: int = max(1, int(_compiled_cache_maxsize))
        self._stage_init_fns: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._stage_recycle_fns: OrderedDict[tuple[Any, ...], tuple[Any, Any]] = OrderedDict()
        self._stage_head_fns: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._compiled_fns: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._device_pack_cache_maxsize: int = max(1, int(_device_pack_cache_maxsize))
        self._atom_pack_cache: OrderedDict[str, AtomFeaturesNumeric] = OrderedDict()
        self._ident_pack_cache: OrderedDict[str, IdentityNumeric] = OrderedDict()
        self._aux_pack_cache: OrderedDict[tuple[Any, ...], tuple[StepFeaturesAux, tuple[Any, ...]]] = OrderedDict()
        self._prefix_lock = threading.RLock()
        self._detached_prefix_cache: OrderedDict[tuple[str, str], Any] = OrderedDict()
        # Pre-compute AuxOutputSkeleton for the two static aux shapes (empty vs single+pair).
        _, self._empty_aux_skeleton = split_aux_outputs({})
        _, self._emb_aux_skeleton = split_aux_outputs({
            "pair": np.zeros((1,), dtype=np.float32),
            "single": np.zeros((1,), dtype=np.float32),
        })

    @property
    def effective_kernel_policy(self) -> dict[str, Any]:
        """Pure-host copy of effective AF3 trunk kernel & precision configuration."""
        return copy.deepcopy(self._effective_kernel_policy)

    def clear_detached_prefix_cache(self) -> None:
        """Drop all cached cross-step detached prefix boundaries."""
        cache = getattr(self, "_detached_prefix_cache", None)
        if cache is None:
            return
        with self._prefix_lock:
            cache.clear()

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
            self._cuda_arrays.clear()
        if clear_compiled:
            self._compiled_fns.clear()
            self._stage_init_fns.clear()
            self._stage_recycle_fns.clear()
            self._stage_head_fns.clear()
            backward_caches = getattr(self, "_backward_caches", None)
            if isinstance(backward_caches, tuple):
                for c in backward_caches:
                    if hasattr(c, "clear"):
                        c.clear()

    def close(self) -> None:
        """Drop transient caches and close the CUDA runtime if this adapter owns it."""
        self.clear_task_caches(clear_device_packs=True, clear_compiled=True)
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
        """Compilation key shared by both input paths."""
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
            self._compiled_fns.move_to_end(key)
            return fn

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
        params = self.loaded_params.jax_params()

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

            init_fn = _with_aux_vjp(_init_jit, num_inputs=1, num_fixed=4)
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
                    with jax.default_matmul_precision(matmul_prec):
                        return rec_t_na.apply(p, prev_pair, prev_single, msa_q_in, tf_in, aux, identity, subkey)

                def _rec_jit_na(prev_pair, prev_single, msa_q_in, tf_in, aux, identity, subkey):
                    return _rec_jit_na_dyn(params, prev_pair, prev_single, msa_q_in, tf_in, aux, identity, subkey)

                recycle_pair = _recycle_vjp(_rec_jit_na, num_fixed=3)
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
                    with jax.default_matmul_precision(matmul_prec):
                        return rec_t.apply(params, prev_pair, prev_single, msa_q_in, tf_in, aux, atoms, identity, subkey)

                recycle_pair = _recycle_vjp(_rec_jit, num_fixed=4)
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

                head_fn = _with_aux_vjp(_head_jit_na, num_inputs=2, num_fixed=2)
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

                head_fn = _with_aux_vjp(_head_jit, num_inputs=2, num_fixed=3)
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
        self._lru_put(self._atom_pack_cache, dig, packed, min(self._device_pack_cache_maxsize, 4))
        return packed

    def _pack_identity_cached(self, identity_s: ModelIdentityFeatures) -> IdentityNumeric:
        dig = identity_s.identity_digest
        hit = self._ident_pack_cache.get(dig)
        if hit is not None:
            self._ident_pack_cache.move_to_end(dig)
            return hit
        packed = pack_identity(identity_s)
        self._lru_put(self._ident_pack_cache, dig, packed, min(self._device_pack_cache_maxsize, 4))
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
        return (
            "aux_unified",
            topology_digest,
            str(msa_sampling),
            msa_selection_digest,
            int(token_bucket),
            int(static_ro_arrs[3].shape[0]),  # msa_static_rows.shape[0]
            int(static_ro_arrs[9].shape[0]),  # template_aatype.shape[0]
            editable_token_mask.dtype,
            editable_token_mask.shape,
            editable_token_mask.tobytes(),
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
        """Build or retrieve device-resident ``StepFeaturesAux`` directly from immutable static state."""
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
        from hallucination_lab.engine.pytree import pack_gather_info  # noqa: PLC0415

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
    ) -> tuple[StepFeaturesDiff, StepFeaturesAux, StepFeaturesMeta, AtomFeaturesNumeric, IdentityNumeric]:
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

    def _cuda_static(self, source, convert):
        """Reuse immutable packs. A fresh token on eviction prevents stale carrier hits."""
        key = id(source)
        entry = self._cuda_arrays.get(key)
        if entry is not None:
            self._cuda_arrays.move_to_end(key)
            return entry[1:]
        arrays = convert(source)
        finite = all(np.isfinite(x).all() for x in arrays.values() if x.dtype.kind == "f")
        token = object()
        immutable = all(
            _is_immutable_leaf(leaf) or (isinstance(leaf, np.ndarray) and not leaf.flags.writeable)
            for leaf in jax.tree_util.tree_leaves(source)
        )
        if immutable:
            # Pin the source while its id is a key. Runtime caches hold only the token.
            maxsize = min(3 * getattr(self, "_device_pack_cache_maxsize", 8), 9)
            self._lru_put(self._cuda_arrays, key, (source, arrays, token, finite), maxsize)
        return arrays, token, finite

    def _run_jax_compiled(
        self,
        *,
        compiled_fn: Any,
        compile_key: tuple[Any, ...],
        state_id: str,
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
        """Run compiled_fn with per-state cross-step detached-prefix reuse under last_only."""
        cache = getattr(self, "_detached_prefix_cache", None)
        passthrough = (
            detached_prefix_in is not None
            or cache is None
            or getattr(self, "compute_backend", "native") not in ACCELERATED_COMPUTE_BACKENDS
            or recycles <= 0
            or recycle_grad_mode != "last_only"
        )
        if not passthrough:
            diff_p, c0 = _unwrap_concrete_pytree(diff)
            aux_p, c1 = _unwrap_concrete_pytree(aux)
            atoms_p, c2 = _unwrap_concrete_pytree(atoms)
            ident_p, c3 = _unwrap_concrete_pytree(identity)
            rng_p, c4 = _unwrap_concrete_pytree(rng_key)
            passthrough = not (c0 and c1 and c2 and c3 and c4)
        if passthrough:
            return compiled_fn(
                diff, aux, atoms, identity, rng_key,
                detached_prefix_in=detached_prefix_in, detached_prefix_out=detached_prefix_out,
            )

        rng_arr = rng_p if isinstance(rng_p, jax.Array) else jnp.asarray(rng_p)
        rng_data_box: list[jax.Array] = []

        def _rng_data() -> jax.Array:
            if not rng_data_box:
                rng_data_box.append(
                    jnp.asarray(jax.random.key_data(rng_arr))
                    if jax.dtypes.issubdtype(rng_arr.dtype, jax.dtypes.prng_key)
                    else rng_arr
                )
            return rng_data_box[0]

        config_key = (
            compile_key, self.loaded_params.model_digest, self.loaded_params.weights_digest,
            id(self.loaded_params), id(self.loaded_params.jax_params()), str(state_id),
            str(topology_digest), str(atom_map_digest), str(identity_digest),
            msa_selection_digest, str(rng_arr.dtype),
        )
        static_p = (aux_p, atoms_p, ident_p)
        slot = ("jax", str(state_id))
        with self._prefix_lock:
            prev: _JaxPrefixEntry | None = cache.get(slot)

        hit, cur_diff_fin = False, None
        if prev is not None and prev.key == config_key and all(_is_live_jax_array(x) for x in prev.prefix):
            cmp_c, cmp_p, extra = [], [], []
            dr_ok = _match_pytree(diff_p, prev.diff, verified=prev.verified, cmp_cur=cmp_c, cmp_prev=cmp_p, extra=extra)
            if dr_ok and not (_is_live_jax_array(rng_p) and rng_p is prev.rng_raw):
                dr_ok = _match_pytree(_rng_data(), prev.rng_data, verified=prev.verified, cmp_cur=cmp_c, cmp_prev=cmp_p, extra=extra)
            if dr_ok and cmp_c:
                chk = np.asarray(_check_arrays_equal_and_finite(tuple(cmp_c), tuple(cmp_p), tuple(extra)))
                dr_ok, cur_diff_fin = bool(chk[0]), bool(chk[1])
                extra.clear()
            if dr_ok:
                sc, sp, se = [], [], list(extra)
                if all(_match_pytree(c, p, verified=prev.verified, cmp_cur=sc, cmp_prev=sp, extra=se) for c, p in zip(static_p, prev.static)):
                    if not prev.verified:
                        se.extend(prev.prefix[:2])
                    hit = True if (not sc and not se) else bool(np.asarray(_check_arrays_equal_and_finite(tuple(sc), tuple(sp), tuple(se)))[0])

        if hit and prev is not None:
            new_diff = diff_p if _all_immutable_leaves(diff_p) else prev.diff
            new_static = tuple(c if _all_immutable_leaves(c) else p for c, p in zip(static_p, prev.static))
            new_rng = rng_p if _is_live_jax_array(rng_p) else prev.rng_raw
            if not prev.verified or new_diff is not prev.diff or any(c is not p for c, p in zip(new_static, prev.static)) or new_rng is not prev.rng_raw:
                updated = dataclasses.replace(prev, diff=new_diff, static=new_static, rng_raw=new_rng, verified=True)
            else:
                updated = prev
            with self._prefix_lock:
                if cache.get(slot) is prev:
                    if updated is not prev:
                        cache[slot] = updated
                    cache.move_to_end(slot)
            if detached_prefix_out is not None:
                detached_prefix_out["prefix"] = prev.prefix
            return compiled_fn(diff, aux, atoms, identity, rng_key, detached_prefix_in=prev.prefix, detached_prefix_out=None)

        # Drop stale prefix before recomputing so old and new pair tensors do not coexist.
        with self._prefix_lock:
            cache.pop(slot, None)
        del prev
        if cur_diff_fin is False:
            return compiled_fn(diff, aux, atoms, identity, rng_key, detached_prefix_in=None, detached_prefix_out=detached_prefix_out)

        capture_box = detached_prefix_out if detached_prefix_out is not None else {}
        capture_box.pop("prefix", None)
        out = compiled_fn(diff, aux, atoms, identity, rng_key, detached_prefix_in=None, detached_prefix_out=capture_box)
        captured = capture_box.get("prefix")
        if captured is not None and all(_is_live_jax_array(x) for x in captured):
            entry = _JaxPrefixEntry(
                key=config_key, diff=_freeze_tree(diff_p),
                static=tuple(_freeze_tree(x) for x in static_p),
                rng_raw=rng_p if _is_live_jax_array(rng_p) else None,
                rng_data=_rng_data(), prefix=captured, verified=False,
            )
            maxsize = max(16, getattr(self, "_device_pack_cache_maxsize", 16))
            with self._prefix_lock:
                self._lru_put(cache, slot, entry, maxsize)
        return out

    def _cuda_aux(self, aux: StepFeaturesAux) -> dict[str, np.ndarray]:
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
        return {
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

    @staticmethod
    def _cuda_atoms(atoms: AtomFeaturesNumeric) -> dict[str, np.ndarray]:
        return {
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

    @staticmethod
    def _cuda_identity(identity: IdentityNumeric) -> dict[str, np.ndarray]:
        return {
            "asym_id": np.asarray(identity.asym_id, dtype=np.int32),
            "entity_id": np.asarray(identity.entity_id, dtype=np.int32),
            "sym_id": np.asarray(identity.sym_id, dtype=np.int32),
        }

    def _record_fast_cuda_runtime_fallback(self, reason: str) -> None:
        self._fast_cuda_runtime_fallback_calls += 1
        counts = self._fast_cuda_runtime_fallback_counts
        counts[reason] = counts.get(reason, 0) + 1

    def fast_cuda_execution_stats(self) -> dict[str, Any]:
        """Count actual library calls separately from configuration and per-call fallback."""
        counts = self._fast_cuda_runtime_fallback_counts
        out = {
            "fast_cuda_configured": self.fast_cuda_active,
            "requested_implementation": self.implementation,
            "requested_cuda_grad_precision": self.cuda_grad_precision,
            "init_fallback_reason": self._cuda_init_fallback_reason,
            "cuda_calls": self._fast_cuda_cuda_calls,
            "runtime_jax_fallback_calls": self._fast_cuda_runtime_fallback_calls,
            "runtime_fallback_reasons": list(counts),
            "runtime_fallback_counts": dict(counts),
        }
        runtime = self._fast_cuda_runtime
        if runtime is not None:
            out.update(
                cuda_prefix_precision=runtime.fwd_precision.name,
                cuda_grad_precision=runtime.grad_precision.name,
                cuda_allow_graph=runtime.allow_cuda_graph,
                cuda_template_gradient=runtime.template_gradient,
                cuda_backward_calls=runtime._backward_calls,
                cuda_template_backward_ran_calls=runtime._template_backward_ran_calls,
            )
        return out

    def _try_run_fast_cuda_prepacked(
        self,
        *,
        state_id: str,
        num_tokens: int,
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

        aux_np, aux_key, aux_fin = self._cuda_static(aux_p, self._cuda_aux)
        # max_templates == 0 is supported natively via zero-contribution carrier ABI adaptation
        # (template_total_slots=1, single PackedTemplatePass(repeat=0)) inside cuda_runtime.
        atoms_np, atoms_key, atoms_fin = self._cuda_static(atoms_p, self._cuda_atoms)
        ident_np, ident_key, ident_fin = self._cuda_static(ident_p, self._cuda_identity)

        if recycles > 0:
            diff_p, diff_conc = _unwrap_concrete_pytree(diff)
            if not diff_conc:
                self._record_fast_cuda_runtime_fallback("traced_non_concrete_diff_multirecycle_unsupported_by_fast_cuda")
                return None
            from hallucination_lab.backends.cuda_runtime import (  # noqa: PLC0415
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
        cuda_prefix_in = (
            detached_prefix_in
            if (
                isinstance(detached_prefix_in, tuple)
                and len(detached_prefix_in) == 2
                and isinstance(detached_prefix_in[0], np.ndarray)
            )
            else None
        )
        prefix_cache = getattr(self, "_detached_prefix_cache", None)
        cross_step_cuda = (
            detached_prefix_in is None
            and prefix_cache is not None
            and getattr(self, "compute_backend", "native") in ACCELERATED_COMPUTE_BACKENDS
            and recycles > 0
            and recycle_grad_mode == "last_only"
        )
        cuda_slot = ("cuda", str(state_id))
        cuda_static_key = (
            id(rt), aux_key, atoms_key, ident_key, int(recycles), int(self.num_msa),
            str(self.msa_sampling), bool(msa_query_grad), self.precision_policy.policy_digest,
            self.loaded_params.model_digest, self.loaded_params.weights_digest,
            id(self.loaded_params), str(self.implementation), getattr(rt, "fwd_precision", None),
            getattr(rt, "allow_cuda_graph", True), getattr(rt, "deterministic", True),
            rng_arr.shape, rng_bytes,
        )

        bwd_out_specs = tuple(
            jax.ShapeDtypeStruct(x.shape, x.dtype)
            for x in (diff.aatype_feat, diff.msa_query_seq_32, diff.profile)
        )
        ctx_box: list[Any] = []

        def _prepare_cuda_f32(
            aa_np: np.ndarray, mq_np: np.ndarray, pr_np: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
            aa_f32 = np.ascontiguousarray(aa_np, dtype=np.float32)
            mq_f32 = np.ascontiguousarray(mq_np, dtype=np.float32)
            pr_f32 = np.ascontiguousarray(pr_np, dtype=np.float32)
            finite = bool(
                static_fin
                and np.all(np.isfinite(aa_f32))
                and np.all(np.isfinite(mq_f32))
                and np.all(np.isfinite(pr_f32))
            )
            return aa_f32, mq_f32, pr_f32, finite

        def _build_carrier_and_hybrid_np(
            aa_f32: np.ndarray, mq_f32: np.ndarray, pr_f32: np.ndarray
        ) -> tuple[Any, Any]:
            return rt.get_or_build_carrier_and_hybrid(
                aux_key=aux_key, atoms_key=atoms_key, identity_key=ident_key,
                aux_np=aux_np, atoms_np=atoms_np, identity_np=ident_np,
                aatype_f32=aa_f32, msa_query_f32=mq_f32, profile_f32=pr_f32,
                num_msa=self.num_msa, msa_sampling=self.msa_sampling,
                msa_query_grad=bool(msa_query_grad), rng_key=rng_p, recycles=recycles,
            )

        def _exec_fwd_np(
            aa_np: np.ndarray, mq_np: np.ndarray, pr_np: np.ndarray
        ) -> tuple[np.ndarray, tuple[Any, ...]]:
            aa_f32, mq_f32, pr_f32, finite = _prepare_cuda_f32(aa_np, mq_np, pr_np)
            if not finite:
                if cross_step_cuda:
                    with self._prefix_lock:
                        prefix_cache.pop(cuda_slot, None)
                entry: tuple[Any, ...] = ("non_finite", aa_f32.shape, mq_f32.shape, pr_f32.shape)
                return np.full((nt, nt, 64), np.nan, dtype=np.float32), entry

            effective_prefix_in = cuda_prefix_in
            cuda_key: tuple[Any, ...] | None = None
            if cross_step_cuda:
                with rt._lock:
                    epoch = getattr(rt, "_cache_epoch", 0)
                cuda_key = (
                    epoch, cuda_static_key, aa_f32.shape, mq_f32.shape, pr_f32.shape,
                    aa_f32.tobytes(), mq_f32.tobytes(), pr_f32.tobytes(),
                )
                with self._prefix_lock:
                    hit = prefix_cache.get(cuda_slot)
                    if hit is not None and hit[0] == cuda_key:
                        prefix_cache.move_to_end(cuda_slot)
                        effective_prefix_in = hit[1]
                    else:
                        prefix_cache.pop(cuda_slot, None)
                hit = None

            self._fast_cuda_cuda_calls += 1
            carrier, hyb = _build_carrier_and_hybrid_np(aa_f32, mq_f32, pr_f32)
            logits_full, gen, used_prev_host = rt.forward_and_save(
                carrier, hyb, recycles=recycles, rng_seed_u64=rng_seed_u64,
                detached_prefix_in=effective_prefix_in,
            )
            if cross_step_cuda and effective_prefix_in is None and cuda_key is not None and used_prev_host is not None:
                hp, hs = used_prev_host
                if bool(np.all(np.isfinite(hp))) and bool(np.all(np.isfinite(hs))):
                    hp.flags.writeable = False
                    hs.flags.writeable = False
                    with rt._lock:
                        same_epoch = getattr(rt, "_cache_epoch", 0) == cuda_key[0]
                    if same_epoch:
                        maxsize = max(16, getattr(self, "_device_pack_cache_maxsize", 16))
                        with self._prefix_lock:
                            self._lru_put(prefix_cache, cuda_slot, (cuda_key, (hp, hs)), maxsize)
            if detached_prefix_out is not None and used_prev_host is not None:
                detached_prefix_out["prefix"] = used_prev_host
            entry = ("ok", int(gen), carrier, hyb, used_prev_host)
            return np.ascontiguousarray(logits_full[:nt, :nt, :], dtype=np.float32), entry

        def _rebuild_bwd_entry_np(
            aa_np: np.ndarray, mq_np: np.ndarray, pr_np: np.ndarray
        ) -> tuple[Any, ...]:
            aa_f32, mq_f32, pr_f32, finite = _prepare_cuda_f32(aa_np, mq_np, pr_np)
            if not finite:
                return ("non_finite", aa_f32.shape, mq_f32.shape, pr_f32.shape)
            if recycles > 0:
                _, entry = _exec_fwd_np(aa_f32, mq_f32, pr_f32)
                return entry
            carrier, hyb = _build_carrier_and_hybrid_np(aa_f32, mq_f32, pr_f32)
            return ("ok", -1, carrier, hyb, None)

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
            if isinstance(aa, jax.core.Tracer) or isinstance(mq, jax.core.Tracer) or isinstance(pr, jax.core.Tracer):
                def _cb_fwd(a_np, m_np, p_np):
                    lv, entry = _exec_fwd_np(a_np, m_np, p_np)
                    cid = rt.register_traced_ctx(entry)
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
                return lv, (cid_arr, aa, mq, pr)
            lv, entry = _exec_fwd_np(np.asarray(aa), np.asarray(mq), np.asarray(pr))
            ctx_box[:] = [entry]
            return jnp.asarray(lv, dtype=jnp.float32), ()

        def _fast_bwd(res, ct_logits):
            # Pullbacks can be reused or outlive the cache scope. Only the inputs
            # are needed to reconstruct an evicted trace entry.
            def backward(ct, *saved):
                if saved:
                    cid, aa, mq, pr = saved
                    entry = rt.get_traced_ctx(int(np.asarray(cid)))
                    if entry is None:
                        entry = _rebuild_bwd_entry_np(aa, mq, pr)
                else:
                    entry = ctx_box[0]
                grads = _exec_bwd_np(ct, entry)
                return tuple(np.asarray(g, dtype=spec.dtype) for g, spec in zip(grads, bwd_out_specs))

            if res or isinstance(ct_logits, jax.core.Tracer):
                return jax.pure_callback(
                    backward, bwd_out_specs, ct_logits, *res, vmap_method="sequential",
                )
            return tuple(map(jnp.asarray, backward(np.asarray(ct_logits))))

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

    def _output_metadata(
        self,
        source: StateTopologyMap | StepFeaturesMeta,
        atom_map_s: StepAtomMap,
        identity_s: ModelIdentityFeatures,
        *,
        recycles: int,
        recycle_grad_mode: RecycleGradMode,
        declaration: DiffDeclaration,
        return_aux_embeddings: bool,
    ) -> ForwardOutputMeta:
        return ForwardOutputMeta(
            state_id=source.state_id,
            recycle_count=int(recycles),
            recycle_grad_mode=recycle_grad_mode,
            model_digest=self.loaded_params.model_digest,
            weights_digest=self.loaded_params.weights_digest,
            topology_digest=source.topology_digest,
            atom_map_digest=atom_map_s.atom_map_digest,
            identity_digest=identity_s.identity_digest,
            precision_policy_digest=self.precision_policy.policy_digest,
            bin_endpoint_convention=DISTOGRAM_BIN_ENDPOINT_CONVENTION,
            diff_declaration=declaration,
            aux_skeleton=(
                self._emb_aux_skeleton if return_aux_embeddings else self._empty_aux_skeleton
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
        """Use the static shapes supplied by the accelerated engine."""
        bg = static_s.background_msa
        return self._run_packed(
            diff=diff, aux=aux, atoms=atoms, identity=identity, source=topo_s,
            token_bucket=static_s.token_bucket, num_tpl=static_s.templates.aatype.shape[0],
            msa_bucket=bg.static_rows.shape[0], msa_sampling=bg.msa_sampling,
            msa_selection_digest=bg.msa_selection_digest, msa_query_grad=msa_query_grad,
            atom_map_s=atom_map_s, identity_s=identity_s, feats_diff_declaration=feats_diff_declaration,
            recycles=recycles, recycle_grad_mode=recycle_grad_mode, rng_key=rng_key,
            return_aux_embeddings=return_aux_embeddings, detached_prefix_in=detached_prefix_in,
            detached_prefix_out=detached_prefix_out,
        )

    def _run_packed(
        self,
        *,
        diff: StepFeaturesDiff,
        aux: StepFeaturesAux,
        atoms: AtomFeaturesNumeric,
        identity: IdentityNumeric,
        source: StateTopologyMap | StepFeaturesMeta,
        token_bucket: int,
        num_tpl: int,
        msa_bucket: int,
        msa_sampling: MsaSamplingMode,
        msa_selection_digest: str | None,
        msa_query_grad: bool,
        atom_map_s: StepAtomMap,
        identity_s: ModelIdentityFeatures,
        feats_diff_declaration: DiffDeclaration,
        recycles: int,
        recycle_grad_mode: RecycleGradMode,
        rng_key: Any,
        return_aux_embeddings: bool,
        detached_prefix_in=None,
        detached_prefix_out=None,
    ) -> tuple[ForwardOutputNumeric, ForwardOutputNonDiff, ForwardOutputMeta]:
        """Route packed inputs through CUDA or JAX and attach the same output metadata."""
        if recycles < 0:
            raise ValueError(f"recycles must be >= 0, got {recycles}.")
        if token_bucket != atom_map_s.token_bucket or token_bucket != identity_s.token_bucket:
            raise ValueError("token_bucket mismatch between features, atom map and identity.")
        if msa_sampling != self.msa_sampling:
            raise ValueError(f"Expected msa_sampling={self.msa_sampling!r}, got {msa_sampling!r}.")
        if msa_bucket < self.num_msa:
            raise ValueError(f"msa_bucket={msa_bucket} is smaller than adapter num_msa={self.num_msa}.")
        if msa_sampling == "fixed":
            if msa_bucket != self.num_msa or not msa_selection_digest:
                raise ValueError("Fixed MSA requires the exact row budget and a selection digest.")

        key = self._build_compile_key(
            token_bucket=int(token_bucket),
            atom_bucket=int(atom_map_s.atom_bucket),
            msa_bucket=int(msa_bucket),
            num_tpl=int(num_tpl),
            num_tokens=int(source.num_tokens),
            recycles=int(recycles),
            recycle_grad_mode=recycle_grad_mode,
            msa_query_grad=bool(msa_query_grad),
            return_aux_embeddings=bool(return_aux_embeddings),
        )
        fast_res = self._try_run_fast_cuda_prepacked(
            state_id=str(source.state_id),
            num_tokens=int(source.num_tokens),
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
                num_tokens=int(source.num_tokens),
                recycles=recycles,
                recycle_grad_mode=recycle_grad_mode,
                msa_query_grad=bool(msa_query_grad),
                return_aux_embeddings=return_aux_embeddings,
            )
            out_diff, out_nondiff = self._run_jax_compiled(
                compiled_fn=compiled_fn,
                compile_key=key,
                state_id=str(source.state_id),
                topology_digest=source.topology_digest,
                atom_map_digest=atom_map_s.atom_map_digest,
                identity_digest=identity_s.identity_digest,
                msa_selection_digest=msa_selection_digest,
                recycles=recycles,
                recycle_grad_mode=recycle_grad_mode,
                diff=diff, aux=aux, atoms=atoms, identity=identity, rng_key=rng_key,
                detached_prefix_in=detached_prefix_in, detached_prefix_out=detached_prefix_out,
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
        meta = self._output_metadata(
            source, atom_map_s, identity_s,
            recycles=recycles,
            recycle_grad_mode=recycle_grad_mode,
            declaration=agg_decl,
            return_aux_embeddings=return_aux_embeddings,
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
        """Pack features before entering the shared backend dispatch."""
        if self.compute_backend in ACCELERATED_COMPUTE_BACKENDS:
            diff, aux, feats_meta, atoms, identity = self._pack_inputs_cached(
                feats_s, atom_map_s, identity_s
            )
        else:
            diff, aux, feats_meta = pack_step_features(feats_s)
            atoms = pack_atom_features(atom_map_s)
            identity = pack_identity(identity_s)

        out_diff, out_nondiff, meta = self._run_packed(
            diff=diff, aux=aux, atoms=atoms, identity=identity, source=feats_meta,
            token_bucket=feats_s.token_bucket, num_tpl=feats_s.templates.aatype.shape[0],
            msa_bucket=feats_s.msa_static_rows.shape[0], msa_sampling=feats_s.msa_sampling,
            msa_selection_digest=feats_meta.msa_selection_digest, msa_query_grad=feats_meta.msa_query_grad,
            atom_map_s=atom_map_s, identity_s=identity_s, feats_diff_declaration=feats_s.diff_declaration,
            recycles=recycles, recycle_grad_mode=recycle_grad_mode, rng_key=rng_key,
            return_aux_embeddings=return_aux_embeddings,
        )
        return unpack_forward_output(out_diff, out_nondiff, meta)
