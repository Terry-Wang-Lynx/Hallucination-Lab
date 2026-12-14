"""T3 & T4 (r2) Real AF3 (b2f3d45) Integration Tests: Official Parity, Zero-Diffusion & Gradients.

Runs on real official AlphaFold 3 weights on a single GPU. No mocks are used for
the AF3 trunk or gradients. Requires explicit opt-in via environment variables
(skips cleanly on CPU-only runs without initializing GPU devices):
  HALLUCINATION_LAB_RUN_REAL_AF3=1
  HALLUCINATION_LAB_AF3_WEIGHTS=/path/to/af3.bin
  HALLUCINATION_LAB_EVIDENCE_DIR=/path/to/evidence/dir  (optional JSON output)

Implements:
- T3: Independent unmodified official ``alphafold3.model.model.Model`` parity
  (monomer L=8, heterodimer+2 ligands+MSA+template, canonical ubiquitin_1ubq L=76),
  explicit ``output_dtype='bfloat16'`` raw-FP32-softmax-then-cast oracle parity
  (D5) + default ``output_dtype='float32'`` invariance, zero-Diffusion structural
  + AST + runtime Call Guard proof, Tier 1b zero-recompile.
- T4a (r2): Independent test-only full-trunk JVP reference invoking tokamax
  ``base.DotProductAttention._fwd`` (with native ``@jax.custom_jvp`` softmax)
  directly, bypassing ONLY ``Op.__call__``'s ``custom_vjp`` wrapper while
  preserving original ``tokamax.gated_linear_unit`` for constant-input atom
  encoder under ``PrecisionPolicy.fp32_verification()`` (local DPA parity <= 1e-6
  and separate local mathematical XLA GLU diagnostic first, then full-trunk
  reference forward parity, then full-trunk forward-mode JVP vs production
  AF3Adapter reverse-mode VJP across R=0, R=1 full, remat=True/False, R=1
  last_only + independent frozen-prev module, and msa_query_grad/profile_grad
  switches).
- T4b: Real 2-state nonlinear multistate Loss + direct vars/rep/binding +
  ``aux_outputs`` Joint vs Two-Pass VJP (r1a #3), plus independent ``custom_jvp``
  STE proxy chain (r1a #2).
- T4c (r2): Self-contained pre-registered FP32 FD Calibration -> Freeze -> NEW
  Untouched Holdout with fixed-index sparse logits contrast and prob/contact
  projections (evaluated in FP32, projected/subtracted on host FP64), expanded
  h-grid {0.1, 0.03, 0.01, 0.003, 0.001}, separate per-mode (R=0 vs R=1)
  empirical noise/truncation calibration with error-corrected Bessel lower bound,
  pure-forward h-stability plateau analysis, safety factor 3.0 (ceiling <= 0.005),
  3 mandatory known-error negative controls (FROZEN_VALID written only after all
  3 pass), and NEW untouched holdout seed 7001 (top-level status T4C_PASS).
- T4d: Standalone BF16 vs FP32 numerical discrepancy & VRAM/timing study written to
  ``t4d_bf16_vs_fp32_study.json`` (never conflated with heldout verification).
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import datetime
import functools
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import time
from typing import Any

from alphafold3.common import base_config as af3_base_config
from alphafold3.common import folding_input
from alphafold3.constants import chemical_components
from alphafold3.data import featurisation
from alphafold3.model import model as af3_official_model
from alphafold3.model import model_config as af3_model_config
from alphafold3.model import params as af3_params
from alphafold3.model.network import atom_cross_attention
from alphafold3.model.network import confidence_head
from alphafold3.model.network import diffusion_head
from alphafold3.model.network import distogram_head
import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tokamax
from tokamax._src.ops.attention import api as _tokamax_att_api
from tokamax._src.ops.attention import base as _tokamax_att_base
from tokamax._src.ops.gated_linear_unit import api as _tokamax_glu_api
from tokamax._src.ops.gated_linear_unit import base as _tokamax_glu_base

from hallucination_lab.contracts import (
    AF3AtomFeatures,
    AF3BondArrays,
    AF3TemplateArrays,
    GatherInfoArrays,
    ModelIdentityFeatures,
    PrecisionPolicy,
    StateStepFeatures,
    StepAtomMap,
)
from hallucination_lab.core import af3_adapter
from hallucination_lab.core import pytree

ADAPTER_SRC_PATH = Path(__file__).resolve().parents[2] / "src/hallucination_lab/core/af3_adapter.py"
TEST_SRC_PATH = Path(__file__).resolve()

# Canonical 76-aa human ubiquitin sequence (PDB 1UBQ; portable standard fixture).
UBIQUITIN_1UBQ_SEQ = (
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
)


def _require_real_af3_gpu() -> Path:
    if os.environ.get("HALLUCINATION_LAB_RUN_REAL_AF3", "") != "1":
        pytest.skip("Set HALLUCINATION_LAB_RUN_REAL_AF3=1 with GPU authorization to run T3/T4 real AF3 GPU tests.")
    weights = os.environ.get("HALLUCINATION_LAB_AF3_WEIGHTS", "").strip()
    if not weights or not Path(weights).is_file():
        pytest.skip("Set HALLUCINATION_LAB_AF3_WEIGHTS to a readable af3.bin file.")
    if jax.default_backend() == "cpu":
        pytest.skip("T3/T4 real AF3 integration tests require GPU backend (JAX_PLATFORMS != cpu).")
    return Path(weights)


def _get_evidence_dir() -> Path | None:
    raw = os.environ.get("HALLUCINATION_LAB_EVIDENCE_DIR", "").strip()
    if not raw:
        return None
    ev = Path(raw)
    ev.mkdir(parents=True, exist_ok=True)
    return ev


def _write_evidence_json(filename: str, payload: dict[str, Any]) -> Path | None:
    ev = _get_evidence_dir()
    if ev is None:
        return None
    out_path = ev / filename
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path


def _file_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _source_digests() -> dict[str, str]:
    return {
        "af3_adapter_py_sha256": _file_sha256(ADAPTER_SRC_PATH),
        "test_af3_adapter_parity_and_grad_py_sha256": _file_sha256(TEST_SRC_PATH),
    }

# Pre-registered frozen thresholds (r1 / r1a / r2; NEVER relaxed after seeing results).
T3_LOGITS_MAX_ABS = 1e-5
T3_PROBS_MAX_ABS = 1e-6
T3_CONTACT_MAX_ABS = 1e-6
T4_LOCAL_OP_PARITY_MAX_ABS = 1e-6
T4_JVP_VJP_NORM_BOUND = 1e-4
T4_REMAT_NORM_BOUND = 1e-4
T4_TWOPASS_NORM_BOUND = 1e-5
T4_STE_NORM_BOUND = 1e-5
T4_FD_CALIBRATION_CEILING = 5e-3
T4_FD_SAFETY_FACTOR = 3.0
T4_FD_MIN_SNR = 10.0
T4_R2_H_GRID = (0.1, 0.03, 0.01, 0.003, 0.001)

# Pre-declared fixed-index sparse interface projections (r2 protocol; independent of AD).
R2_IFACE_I = (0, 1, 2, 3, 4, 5, 0, 2)
R2_IFACE_J = (6, 7, 8, 9, 12, 16, 13, 17)
R2_BINS_POS = (6, 8, 10, 12, 7, 9, 11, 13)
R2_BINS_NEG = (46, 48, 50, 52, 47, 49, 51, 53)
R2_DIRECT_WEIGHT = 0.05

# Pre-registered NEW untouched r2 seeds (distinct from archived dev seeds {101, 202, 303, 20261212}).
R2_SEED_THETA = 5001
R2_SEED_CAL = 6001
R2_SEED_HOLDOUT = 7001
R2_NUM_CAL_DIRS = 6
R2_NUM_HOLDOUT_DIRS = 6

# Preserve exact original tokamax callables for zero-contamination verification.
_ORIG_TOKAMAX_DPA = tokamax.dot_product_attention
_ORIG_TOKAMAX_GLU = tokamax.gated_linear_unit


# ---------------------------------------------------------------------------
# Test-only direct base._fwd helpers for independent full-trunk JVP reference (r2)
# ---------------------------------------------------------------------------

def _ref_direct_dot_product_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    bias: jax.Array | None = None,
    mask: jax.Array | None = None,
    *,
    scale: float | None = None,
    is_causal: bool = False,
    query_seq_lengths: jax.Array | None = None,
    key_value_seq_lengths: jax.Array | None = None,
    local_window_size: int | tuple[int, int] | None = None,
    logits_soft_cap: float | None = None,
    precision: Any = None,
    implementation: Any = None,
    q_sharding: Any = None,
    **kwargs: Any,
) -> jax.Array:
    """Direct call to tokamax ``base.DotProductAttention._fwd`` bypassing ONLY ``Op.__call__``'s ``custom_vjp``.

    Preserves exact tokamax ``bind()`` precision preset resolution, ``Mask``, finite-min
    masked rows, and ``att_base._softmax``'s native ``@jax.custom_jvp`` (never transposes VJP).
    """
    del implementation, kwargs
    impl = _tokamax_att_api.IMPLEMENTATIONS["xla"]
    logits_scale = _tokamax_att_base.AUTO if scale is None else scale
    q_len = query_seq_lengths[:, None, None] if query_seq_lengths is not None else None
    kv_len = key_value_seq_lengths[:, None, None] if key_value_seq_lengths is not None else None
    mask_obj = _tokamax_att_base.Mask(mask, is_causal=is_causal, q_end=q_len, k_end=kv_len)
    if isinstance(local_window_size, int):
        local_window_size = (local_window_size, local_window_size)
    if local_window_size is not None:
        k_indices = jnp.arange(key.shape[-3])
        before, after = local_window_size
        mask_obj &= _tokamax_att_base.Mask(k_start=k_indices - before, k_end=k_indices + (after + 1))
    ba = impl.bind(
        query,
        key,
        value,
        bias=bias,
        mask=mask_obj,
        logits_scale=logits_scale,
        precision=precision,
        logits_soft_cap=logits_soft_cap,
        q_sharding=q_sharding,
        return_residuals=False,
    )
    out, _ = impl._fwd(*ba.args, config=ba.default_config, **ba.kwargs)
    return out


def _ref_direct_gated_linear_unit(
    x: jax.Array,
    weights: jax.Array | tuple[jax.Array, jax.Array],
    activation: Any = None,
    *,
    precision: Any = None,
    implementation: Any = None,
    **kwargs: Any,
) -> jax.Array:
    """Local mathematical XLA GLU reference bypassing ``Op.__call__``'s ``custom_vjp``.

    Retained strictly for explicit local GLU mathematical/AD diagnostics; NOT a
    same-kernel forward oracle against tokamax default GPU dispatch (e.g. Triton)
    and NOT injected into ``_ref_direct_tokamax_scope()``.
    """
    del implementation, kwargs
    impl = _tokamax_glu_api.IMPLEMENTATIONS["xla"]
    ba = impl.bind(
        x,
        weights,
        activation=activation,
        precision=precision,
        return_residuals=False,
    )
    out, _ = impl._fwd(*ba.args, config=ba.default_config, **ba.kwargs)
    return out


@contextlib.contextmanager
def _ref_direct_tokamax_scope():
    """Test-only DPA-only direct ``base.DotProductAttention._fwd`` scope for FP32 verification JVP.

    Scope & validity: holds ONLY for ``PrecisionPolicy.fp32_verification()`` constant-GLU
    paths where ``Evoformer.Config`` sets all exposed ``use_glu_kernel=False``, leaving
    ``atom_cross_att_encoder`` (``diffusion_transformer.transition_block``) as the sole
    ``tokamax.gated_linear_unit`` call whose activations and parameters are constant w.r.t.
    DesignVars (zero-tangent under JVP). Preserves original ``tokamax.gated_linear_unit``
    so reference forward matches production same-kernel behavior; non-FP32 / Evoformer
    ``use_glu_kernel=True`` configurations are outside this scope.

    Always restores exact original tokamax callables in ``finally`` so production
    ``AF3Adapter`` traces are never contaminated.
    """
    assert tokamax.dot_product_attention is _ORIG_TOKAMAX_DPA
    assert tokamax.gated_linear_unit is _ORIG_TOKAMAX_GLU
    tokamax.dot_product_attention = _ref_direct_dot_product_attention  # type: ignore[assignment]
    try:
        yield
    finally:
        tokamax.dot_product_attention = _ORIG_TOKAMAX_DPA  # type: ignore[assignment]
        assert tokamax.dot_product_attention is _ORIG_TOKAMAX_DPA
        assert tokamax.gated_linear_unit is _ORIG_TOKAMAX_GLU


# ---------------------------------------------------------------------------
# Independent official AF3 fixture builders (zero engine feature-helper reuse)
# ---------------------------------------------------------------------------

def _make_template_mmcif(ccd: chemical_components.Ccd, seq: str) -> str:
    tmp_in = folding_input.Input(
        name="synthetic_tpl",
        chains=[
            folding_input.ProteinChain(
                id="A", sequence=seq, ptms=[], unpaired_msa="", paired_msa="", templates=[]
            )
        ],
        rng_seeds=[1],
    )
    struc = tmp_in.to_structure(ccd=ccd)
    n = struc.num_atoms
    xs = np.linspace(0.0, 18.0, n, dtype=np.float32)
    ys = np.sin(np.arange(n, dtype=np.float32) * 0.7) * 2.5
    zs = np.cos(np.arange(n, dtype=np.float32) * 0.5) * 2.0
    struc = struc.copy_and_update_atoms(
        atom_x=xs,
        atom_y=ys,
        atom_z=zs,
        atom_occupancy=np.ones(n, dtype=np.float32),
        atom_b_factor=np.zeros(n, dtype=np.float32),
    )
    struc = struc.copy_and_update_globals(release_date=datetime.date(2020, 1, 1))
    return struc.to_mmcif()


def _build_monomer_batch(ccd: chemical_components.Ccd, seq: str = "ACDEFGHI") -> dict[str, Any]:
    fi = folding_input.Input(
        name="monomer_L8",
        chains=[
            folding_input.ProteinChain(
                id="A", sequence=seq, ptms=[], unpaired_msa="", paired_msa="", templates=[]
            )
        ],
        rng_seeds=[7],
    )
    return featurisation.featurise_input(fi, ccd=ccd, buckets=(32,))[0]


def _build_heterodimer_2lig_batch(
    ccd: chemical_components.Ccd,
    seq_a: str = "ACDEFG",
    seq_b: str = "HIKLMN",
    rng_seed: int = 42,
) -> dict[str, Any]:
    mmcif_str = _make_template_mmcif(ccd, seq_a)
    hom_a1 = seq_a[:-1] + ("Y" if seq_a[-1] != "Y" else "W")
    hom_a2 = seq_a[:-2] + "-" + seq_a[-1]
    hom_b1 = seq_b[:-1] + ("Q" if seq_b[-1] != "Q" else "E")
    fi = folding_input.Input(
        name="heterodimer_2lig_msa_tpl",
        chains=[
            folding_input.ProteinChain(
                id="A",
                sequence=seq_a,
                ptms=[],
                unpaired_msa=f">query\n{seq_a}\n>hom1\n{hom_a1}\n>hom2\n{hom_a2}\n",
                paired_msa=f">query\n{seq_a}\n>tr|A0A001|X_9606\n{hom_a1}\n",
                templates=[
                    folding_input.Template(
                        mmcif=mmcif_str,
                        query_to_template_map={i: i for i in range(len(seq_a))},
                    )
                ],
            ),
            folding_input.ProteinChain(
                id="B",
                sequence=seq_b,
                ptms=[],
                unpaired_msa=f">query\n{seq_b}\n>hom1\n{hom_b1}\n",
                paired_msa=f">query\n{seq_b}\n>tr|A0A002|Y_9606\n{hom_b1}\n",
                templates=[],
            ),
            folding_input.Ligand(id="C", ccd_ids=["ACT"]),
            folding_input.Ligand(id="D", smiles="CCO"),
        ],
        rng_seeds=[rng_seed],
    )
    return featurisation.featurise_input(fi, ccd=ccd, buckets=(32,))[0]


def _build_ubiquitin_batch(ccd: chemical_components.Ccd) -> dict[str, Any]:
    fi = folding_input.Input(
        name="ubiquitin_1ubq",
        chains=[
            folding_input.ProteinChain(
                id="A",
                sequence=UBIQUITIN_1UBQ_SEQ,
                ptms=[],
                unpaired_msa="",
                paired_msa="",
                templates=[],
            )
        ],
        rng_seeds=[42],
    )
    return featurisation.featurise_input(fi, ccd=ccd, buckets=(80,))[0]


def _gather_from_batch(batch: dict[str, Any], prefix: str) -> GatherInfoArrays:
    return GatherInfoArrays(
        gather_idxs=jnp.asarray(batch[f"{prefix}:gather_idxs"]),
        gather_mask=jnp.asarray(batch[f"{prefix}:gather_mask"]),
        input_shape=jnp.asarray(batch[f"{prefix}:input_shape"]),
    )


def _batch_to_adapter_inputs(
    batch: dict[str, Any],
    *,
    state_id: str,
    editable_token_indices: tuple[int, ...] = (),
    query_row_indices: tuple[int, ...] = (0,),
    msa_query_grad: bool = True,
    profile_grad: bool = True,
    atom_map_digest: str = "atom_test",
    identity_digest: str = "id_test",
    topology_digest: str = "topo_test",
) -> tuple[StateStepFeatures, StepAtomMap, ModelIdentityFeatures]:
    """Direct conversion from an official AF3 BatchDict into adapter contract inputs."""
    num_tokens = int(np.asarray(batch["seq_length"]).item())
    token_bucket = int(batch["aatype"].shape[0])
    msa_bucket = int(batch["msa"].shape[0])
    atom_bucket = int(
        batch["token_atoms_to_queries:gather_idxs"].shape[0]
        * batch["token_atoms_to_queries:gather_idxs"].shape[1]
    )

    editable_mask = np.zeros((token_bucket,), dtype=bool)
    for idx in editable_token_indices:
        editable_mask[idx] = True

    is_query_cell = np.zeros((msa_bucket, token_bucket), dtype=bool)
    for r in query_row_indices:
        is_query_cell[r, :num_tokens] = True
    is_query_cell &= np.asarray(batch["msa_mask"], dtype=bool)

    aatype_31 = jax.nn.one_hot(jnp.asarray(batch["aatype"]), 31, dtype=jnp.float32)
    msa_q_32 = jax.nn.one_hot(jnp.asarray(batch["aatype"]), 32, dtype=jnp.float32)

    feats = StateStepFeatures(
        state_id=state_id,
        aatype_feat=aatype_31,
        residue_index=jnp.asarray(batch["residue_index"], dtype=jnp.int32),
        token_index=jnp.asarray(batch["token_index"], dtype=jnp.int32),
        token_mask=jnp.asarray(batch["seq_mask"], dtype=jnp.bool_),
        editable_token_mask=jnp.asarray(editable_mask, dtype=jnp.bool_),
        num_tokens=num_tokens,
        token_bucket=token_bucket,
        msa_static_rows=jnp.asarray(batch["msa"]),
        msa_mask=jnp.asarray(batch["msa_mask"], dtype=jnp.bool_),
        deletion_matrix=jnp.asarray(batch["deletion_matrix"]),
        is_query_cell=jnp.asarray(is_query_cell, dtype=jnp.bool_),
        msa_query_seq_32=msa_q_32,
        profile=jnp.asarray(batch["profile"], dtype=jnp.float32),
        deletion_mean=jnp.asarray(batch["deletion_mean"], dtype=jnp.float32),
        num_alignments=jnp.asarray(batch["num_alignments"], dtype=jnp.int32),
        templates=AF3TemplateArrays(
            aatype=jnp.asarray(batch["template_aatype"], dtype=jnp.int32),
            atom_positions=jnp.asarray(batch["template_atom_positions"], dtype=jnp.float32),
            atom_mask=jnp.asarray(batch["template_atom_mask"], dtype=jnp.bool_),
        ),
        bonds=AF3BondArrays(
            tokens_to_polymer_ligand_bonds=_gather_from_batch(
                batch, "tokens_to_polymer_ligand_bonds"
            ),
            tokens_to_ligand_ligand_bonds=_gather_from_batch(
                batch, "tokens_to_ligand_ligand_bonds"
            ),
        ),
        topology_digest=topology_digest,
        atom_map_digest=atom_map_digest,
        identity_digest=identity_digest,
        atomic_feature_mode="dynamic_argmax",
        seq_rep_mode="hard",
        msa_query_grad=msa_query_grad,
        profile_grad=profile_grad,
    )

    af = AF3AtomFeatures(
        ref_pos=jnp.asarray(batch["ref_pos"], dtype=jnp.float32),
        ref_mask=jnp.asarray(batch["ref_mask"], dtype=jnp.bool_),
        ref_element=jnp.asarray(batch["ref_element"], dtype=jnp.int32),
        ref_charge=jnp.asarray(batch["ref_charge"], dtype=jnp.float32),
        ref_atom_name_chars=jnp.asarray(batch["ref_atom_name_chars"], dtype=jnp.int32),
        ref_space_uid=jnp.asarray(batch["ref_space_uid"], dtype=jnp.int32),
        pred_dense_atom_mask=jnp.asarray(batch["pred_dense_atom_mask"], dtype=jnp.bool_),
        token_atoms_to_queries=_gather_from_batch(batch, "token_atoms_to_queries"),
        tokens_to_queries=_gather_from_batch(batch, "tokens_to_queries"),
        tokens_to_keys=_gather_from_batch(batch, "tokens_to_keys"),
        queries_to_keys=_gather_from_batch(batch, "queries_to_keys"),
        queries_to_token_atoms=_gather_from_batch(batch, "queries_to_token_atoms"),
    )
    ref_mask_np = np.asarray(batch["ref_mask"], dtype=bool)
    active_counts = ref_mask_np[:num_tokens].sum(axis=1).astype(np.int32)
    num_active_atoms = int(active_counts.sum())
    atom_to_token_np = np.full((atom_bucket,), -1, dtype=np.int32)
    spans_np = np.zeros((num_tokens, 2), dtype=np.int32)
    cursor = 0
    for tok_i in range(num_tokens):
        cnt = int(active_counts[tok_i])
        spans_np[tok_i, 0] = cursor
        spans_np[tok_i, 1] = cursor + cnt
        atom_to_token_np[cursor : cursor + cnt] = tok_i
        cursor += cnt
    atom_map = StepAtomMap(
        atom_to_token=jnp.asarray(atom_to_token_np, dtype=jnp.int32),
        token_atom_spans=jnp.asarray(spans_np, dtype=jnp.int32),
        chain_atom_spans={},
        token_bucket=token_bucket,
        atom_bucket=atom_bucket,
        num_active_atoms=num_active_atoms,
        atomic_feature_mode="dynamic_argmax",
        feature_seed=42,
        external_env_digest="test_env",
        atom_map_digest=atom_map_digest,
        af3_atom_features=af,
    )
    identity = ModelIdentityFeatures(
        asym_id=jnp.asarray(batch["asym_id"], dtype=jnp.int32),
        entity_id=jnp.asarray(batch["entity_id"], dtype=jnp.int32),
        sym_id=jnp.asarray(batch["sym_id"], dtype=jnp.int32),
        token_bucket=token_bucket,
        identity_digest=identity_digest,
    )
    return feats, atom_map, identity


# ---------------------------------------------------------------------------
# Independent UNMODIFIED Official AF3 Model Oracle (zero shared helper code)
# ---------------------------------------------------------------------------

def _run_official_af3_oracle(
    full_params: hk.Params,
    batch_dict: dict[str, Any],
    *,
    num_recycles: int,
    rng_key: jax.Array,
    precision_policy: PrecisionPolicy,
    return_embeddings: bool = False,
) -> dict[str, np.ndarray]:
    """Run strictly unmodified official ``alphafold3.model.model.Model``."""
    bfloat16_mode = "all" if precision_policy.model_compute_dtype == "bfloat16" else "none"
    global_cfg = af3_model_config.GlobalConfig(
        bfloat16=bfloat16_mode,
        flash_attention_implementation=precision_policy.flash_attention_implementation,
    )
    cfg = af3_official_model.Model.Config(
        global_config=global_cfg,
        num_recycles=num_recycles,
        return_distogram=True,
        return_embeddings=return_embeddings,
    )

    def _oracle_set_glu(node: Any, flag: bool) -> None:
        if not isinstance(node, af3_base_config.BaseConfig):
            return
        for f in dataclasses.fields(node):
            if f.name == "use_glu_kernel":
                setattr(node, "use_glu_kernel", flag)
            else:
                v = getattr(node, f.name)
                if isinstance(v, af3_base_config.BaseConfig):
                    _oracle_set_glu(v, flag)

    _oracle_set_glu(cfg.evoformer, precision_policy.use_glu_kernel)
    cfg.heads.diffusion.eval.num_samples = 1
    cfg.heads.diffusion.eval.steps = 2

    valid_dtypes = {np.float32, np.float64, np.int8, np.int32, np.int64, np.bool_, bool}
    clean_batch = {
        k: jnp.asarray(v)
        for k, v in batch_dict.items()
        if hasattr(v, "dtype") and (v.dtype in valid_dtypes or np.issubdtype(v.dtype, np.number) or v.dtype == np.bool_)
    }
    non_array_keys = {k: v for k, v in batch_dict.items() if k not in clean_batch}

    @hk.transform
    def _forward(b):
        return af3_official_model.Model(cfg)(b)

    @jax.jit
    def _jitted(arr_batch, key):
        merged = {**arr_batch, **non_array_keys}
        with jax.default_matmul_precision(precision_policy.matmul_precision):
            res = _forward.apply(full_params, key, merged)
        t = int(np.asarray(batch_dict["seq_length"]).item())
        out = {
            "logits": res["distogram"]["distogram"][:t, :t, :].astype(jnp.float32),
            "probs": jax.nn.softmax(res["distogram"]["distogram"][:t, :t, :].astype(jnp.float32), axis=-1),
            "bin_edges": res["distogram"]["bin_edges"].astype(jnp.float32),
            "contact_probs": res["distogram"]["contact_probs"][:t, :t].astype(jnp.float32),
        }
        if return_embeddings:
            out["pair"] = res["pair_embeddings"][:t, :t, :].astype(jnp.float32)
            out["single"] = res["single_embeddings"][:t, :].astype(jnp.float32)
        return out

    raw = _jitted(clean_batch, rng_key)
    return {k: np.asarray(jax.device_get(v)) for k, v in raw.items()}


def _load_full_official_params(weights_path: Path, precision_policy: PrecisionPolicy) -> hk.Params:
    params = af3_params.get_model_haiku_params(weights_path.parent)
    if precision_policy.model_weights_storage_dtype == "float32":
        return jax.tree_util.tree_map(
            lambda x: x.astype(jnp.float32) if x.dtype == jnp.bfloat16 else x, params
        )
    return params


# ---------------------------------------------------------------------------
# Differentiable sequence injection, projections & math helpers
# ---------------------------------------------------------------------------

def _norm_normalized_error(dot_val: float, ref_val: float, g_norm: float, v_norm: float) -> float:
    return float(abs(float(dot_val) - float(ref_val)) / (float(g_norm) * float(v_norm) + abs(float(ref_val)) + 1e-12))


def _ste_one_hot_softmax(logits_20: jax.Array, hard_ids: jax.Array) -> jax.Array:
    """Exact custom_jvp STE: primal == exact one_hot (0.0 residual), tangent == d(softmax)/dX."""
    probs = jax.nn.softmax(logits_20, axis=-1)

    @jax.custom_jvp
    def _ste(p: jax.Array) -> jax.Array:
        return jax.nn.one_hot(hard_ids, 20, dtype=p.dtype)

    @_ste.defjvp
    def _ste_jvp(primals, tangents):
        (p,) = primals
        (t_p,) = tangents
        return jax.nn.one_hot(hard_ids, 20, dtype=p.dtype), t_p

    return _ste(probs)


def _inject_differentiable_chain_a(
    base_feats: StateStepFeatures,
    seq_20: jax.Array,
    *,
    editable_len: int,
    homolog_profile_counts_31: jax.Array,
    unpaired_depth: jax.Array,
    msa_query_seq_20: jax.Array | None = None,
    profile_seq_20: jax.Array | None = None,
    profile_grad: bool = True,
) -> StateStepFeatures:
    """Inject differentiable 20-AA tensors into editable tokens [0:editable_len]."""
    q_20 = seq_20 if msa_query_seq_20 is None else msa_query_seq_20
    p_20 = seq_20 if profile_seq_20 is None else profile_seq_20
    if not profile_grad:
        p_20 = jax.lax.stop_gradient(p_20)

    pad11 = jnp.zeros((editable_len, 11), dtype=seq_20.dtype)
    pad12 = jnp.zeros((editable_len, 12), dtype=seq_20.dtype)
    aatype_ed_31 = jnp.concatenate([seq_20, pad11], axis=-1)
    msa_q_ed_32 = jnp.concatenate([q_20, pad12], axis=-1)
    prof_q_ed_31 = jnp.concatenate([p_20, pad11], axis=-1)

    new_aatype = base_feats.aatype_feat.at[:editable_len, :].set(aatype_ed_31)
    new_msa_q = base_feats.msa_query_seq_32.at[:editable_len, :].set(msa_q_ed_32)
    new_prof_ed = (prof_q_ed_31 + homolog_profile_counts_31) / unpaired_depth[:, None]
    new_profile = base_feats.profile.at[:editable_len, :].set(new_prof_ed)

    return StateStepFeatures(
        state_id=base_feats.state_id,
        aatype_feat=new_aatype,
        residue_index=base_feats.residue_index,
        token_index=base_feats.token_index,
        token_mask=base_feats.token_mask,
        editable_token_mask=base_feats.editable_token_mask,
        num_tokens=base_feats.num_tokens,
        token_bucket=base_feats.token_bucket,
        msa_static_rows=base_feats.msa_static_rows,
        msa_mask=base_feats.msa_mask,
        deletion_matrix=base_feats.deletion_matrix,
        is_query_cell=base_feats.is_query_cell,
        msa_query_seq_32=new_msa_q,
        profile=new_profile,
        deletion_mean=base_feats.deletion_mean,
        num_alignments=base_feats.num_alignments,
        templates=base_feats.templates,
        bonds=base_feats.bonds,
        topology_digest=base_feats.topology_digest,
        atom_map_digest=base_feats.atom_map_digest,
        identity_digest=base_feats.identity_digest,
        atomic_feature_mode=base_feats.atomic_feature_mode,
        seq_rep_mode=base_feats.seq_rep_mode,
        msa_query_grad=base_feats.msa_query_grad,
        profile_grad=profile_grad,
        diff_declaration=base_feats.diff_declaration,
    )


def _extract_chain_a_homolog_counts(
    batch: dict[str, Any], editable_len: int, depth: float = 3.0
) -> tuple[jax.Array, jax.Array]:
    prof_a = np.asarray(batch["profile"][:editable_len, :], dtype=np.float32)
    q_oh = np.eye(31, dtype=np.float32)[np.asarray(batch["aatype"][:editable_len], dtype=np.int32)]
    hom_counts = np.maximum(np.round(prof_a * depth) - q_oh, 0.0).astype(np.float32)
    depths = np.full((editable_len,), depth, dtype=np.float32)
    return jnp.asarray(hom_counts), jnp.asarray(depths)


def _scalar_distogram_loss(logits: jax.Array, probs: jax.Array, contact_probs: jax.Array) -> jax.Array:
    """Smooth nonlinear distogram objective for multistate / STE / BF16 tests."""
    n = logits.shape[0]
    if n >= 12:
        iface = contact_probs[:6, 6:]
        t1 = -jnp.mean(jnp.log(iface + 1e-4))
    else:
        t1 = -jnp.mean(jnp.log(contact_probs + 1e-4))
    w_bins = jnp.linspace(-1.0, 1.0, 64, dtype=logits.dtype)
    t2 = 0.25 * jnp.mean(jnp.sum(probs * w_bins[None, None, :], axis=-1) ** 2)
    t3 = 0.05 * jnp.mean(jax.nn.softplus(logits[..., :19]))
    return (t1 + t2 + t3).astype(jnp.float32)


# Pre-declared r2 projections: JAX (for AD) and identical Host FP64 (for FD subtraction).
def _r2_jax_projection(
    proj_name: str,
    logits: jax.Array,
    probs: jax.Array,
    contact_probs: jax.Array,
    theta: jax.Array,
    direct_weight: float = R2_DIRECT_WEIGHT,
) -> jax.Array:
    idx_i = jnp.asarray(R2_IFACE_I, dtype=jnp.int32)
    idx_j = jnp.asarray(R2_IFACE_J, dtype=jnp.int32)
    idx_bp = jnp.asarray(R2_BINS_POS, dtype=jnp.int32)
    idx_bn = jnp.asarray(R2_BINS_NEG, dtype=jnp.int32)
    if proj_name == "sparse_logits_contrast":
        return jnp.sum(logits[idx_i, idx_j, idx_bp] - logits[idx_i, idx_j, idx_bn]).astype(jnp.float32)
    if proj_name == "prob_contact_projection":
        c_part = jnp.sum(contact_probs[idx_i[:4], idx_j[:4]] - contact_probs[idx_i[4:], idx_j[4:]])
        p_part = jnp.sum(probs[idx_i[:4], idx_j[:4], 10] - probs[idx_i[:4], idx_j[:4], 40])
        return (c_part + p_part).astype(jnp.float32)
    if proj_name == "complete_sum":
        base = jnp.sum(logits[idx_i, idx_j, idx_bp] - logits[idx_i, idx_j, idx_bn])
        return (base + direct_weight * jnp.sum(theta * theta)).astype(jnp.float32)
    raise ValueError(f"Unknown r2 projection: {proj_name!r}")


def _r2_host_fp64_projection(
    proj_name: str,
    logits_f32: np.ndarray,
    probs_f32: np.ndarray,
    contact_f32: np.ndarray,
    theta_f32: np.ndarray,
    direct_weight: float = R2_DIRECT_WEIGHT,
) -> float:
    """Evaluate exact same projection on host FP64 from FP32 AF3 arrays (r2 protocol)."""
    idx_i = np.asarray(R2_IFACE_I, dtype=np.int64)
    idx_j = np.asarray(R2_IFACE_J, dtype=np.int64)
    idx_bp = np.asarray(R2_BINS_POS, dtype=np.int64)
    idx_bn = np.asarray(R2_BINS_NEG, dtype=np.int64)
    if proj_name == "sparse_logits_contrast":
        pos = logits_f32[idx_i, idx_j, idx_bp].astype(np.float64)
        neg = logits_f32[idx_i, idx_j, idx_bn].astype(np.float64)
        return float(np.sum(pos - neg))
    if proj_name == "prob_contact_projection":
        c_pos = contact_f32[idx_i[:4], idx_j[:4]].astype(np.float64)
        c_neg = contact_f32[idx_i[4:], idx_j[4:]].astype(np.float64)
        p_pos = probs_f32[idx_i[:4], idx_j[:4], 10].astype(np.float64)
        p_neg = probs_f32[idx_i[:4], idx_j[:4], 40].astype(np.float64)
        return float(np.sum(c_pos - c_neg) + np.sum(p_pos - p_neg))
    if proj_name == "complete_sum":
        pos = logits_f32[idx_i, idx_j, idx_bp].astype(np.float64)
        neg = logits_f32[idx_i, idx_j, idx_bn].astype(np.float64)
        th64 = theta_f32.astype(np.float64)
        return float(np.sum(pos - neg) + float(direct_weight) * np.sum(th64 * th64))
    raise ValueError(f"Unknown r2 projection: {proj_name!r}")


def _orthonormal_directions(
    seed: int,
    count: int,
    shape: tuple[int, ...],
    exclude: np.ndarray | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dim = int(np.prod(shape))
    basis: list[np.ndarray] = []
    if exclude is not None:
        for row in exclude:
            r = row.reshape(-1).astype(np.float64)
            basis.append(r / np.linalg.norm(r))
    out: list[np.ndarray] = []
    while len(out) < count:
        v = rng.standard_normal(dim).astype(np.float64)
        for b in basis:
            v = v - np.dot(v, b) * b
        for o in out:
            v = v - np.dot(v, o) * o
        norm = np.linalg.norm(v)
        if norm > 1e-8:
            out.append((v / norm).astype(np.float32))
    return np.stack(out, axis=0).reshape((count, *shape))


# ---------------------------------------------------------------------------
# Module-scoped fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module", autouse=True)
def af3_weights_path() -> Path:
    return _require_real_af3_gpu()


@pytest.fixture(scope="module")
def ccd(af3_weights_path: Path) -> chemical_components.Ccd:
    del af3_weights_path
    return chemical_components.Ccd()


@pytest.fixture(scope="module")
def batches(ccd: chemical_components.Ccd) -> dict[str, dict[str, Any]]:
    return {
        "monomer_L8": _build_monomer_batch(ccd),
        "heterodimer_2lig_msa_tpl": _build_heterodimer_2lig_batch(ccd),
        "heterodimer_2lig_mutated": _build_heterodimer_2lig_batch(ccd, seq_a="WYFVLI", rng_seed=42),
        "ubiquitin_1ubq": _build_ubiquitin_batch(ccd),
    }


@pytest.fixture(scope="module")
def adapter_fp32(af3_weights_path: Path) -> af3_adapter.AF3Adapter:
    return af3_adapter.AF3Adapter.from_weights(
        af3_weights_path,
        PrecisionPolicy.fp32_verification(),
        remat_pairformer=True,
        remat_recycle=True,
    )


@pytest.fixture(scope="module")
def adapter_native(af3_weights_path: Path) -> af3_adapter.AF3Adapter:
    return af3_adapter.AF3Adapter.from_weights(
        af3_weights_path,
        PrecisionPolicy.native_af3(),
        remat_pairformer=True,
        remat_recycle=True,
    )


# ---------------------------------------------------------------------------
# T3: Zero-Diffusion, Official Hard Forward Parity & Tier 1b Cache
# ---------------------------------------------------------------------------

def test_t3_zero_diffusion_static_pruning_and_call_guard(
    monkeypatch: pytest.MonkeyPatch,
    af3_weights_path: Path,
    batches: dict[str, dict[str, Any]],
    adapter_native: af3_adapter.AF3Adapter,
    adapter_fp32: af3_adapter.AF3Adapter,
) -> None:
    """Verify AST zero-import, exact 173-scope pruning, Call Guard, and precision/bucket guards."""
    tree = ast.parse(ADAPTER_SRC_PATH.read_text(encoding="utf-8"), filename=str(ADAPTER_SRC_PATH))

    def _is_forbidden_module(name: str) -> bool:
        return (
            "diffusion_head" in name
            or "confidence_head" in name
            or name == "alphafold3.model.model"
            or name.startswith("alphafold3.model.model.")
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not _is_forbidden_module(alias.name), f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not _is_forbidden_module(mod), f"Forbidden from-module: {mod}"
            for alias in node.names:
                full = f"{mod}.{alias.name}" if mod else alias.name
                assert not _is_forbidden_module(full), f"Forbidden from-import: {full}"

    assert adapter_native.loaded_params.scope_count == 173
    assert adapter_fp32.loaded_params.scope_count == 173
    assert "bfloat16" in adapter_native.loaded_params.dtype_histogram
    assert "float32" in adapter_native.loaded_params.dtype_histogram
    assert list(adapter_fp32.loaded_params.dtype_histogram.keys()) == ["float32"]
    for scope in adapter_native.loaded_params.params:
        assert "diffusion" not in scope and "confidence" not in scope and not scope.startswith("diffuser/~")

    def _forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("FORBIDDEN DiffusionHead or ConfidenceHead call detected!")

    monkeypatch.setattr(diffusion_head, "sample", _forbidden)
    monkeypatch.setattr(diffusion_head.DiffusionHead, "__call__", _forbidden)
    monkeypatch.setattr(confidence_head.ConfidenceHead, "__call__", _forbidden)

    b = batches["monomer_L8"]
    feats, atom_map, identity = _batch_to_adapter_inputs(
        b, state_id="monomer_L8", editable_token_indices=tuple(range(8)), query_row_indices=(0, 1)
    )
    rng_key = jax.random.PRNGKey(123)
    out = adapter_fp32.forward(feats, atom_map, identity, recycles=0, rng_key=rng_key)
    assert bool(out.finite_ok)

    def _loss_fn(aatype_feat: jax.Array) -> jax.Array:
        f2 = StateStepFeatures(**{**feats.__dict__, "aatype_feat": aatype_feat})
        o = adapter_fp32.forward(f2, atom_map, identity, recycles=0, rng_key=rng_key)
        return jnp.sum(o.distogram.logits)

    g = jax.grad(_loss_fn)(feats.aatype_feat)
    assert bool(jnp.all(jnp.isfinite(g)))
    assert float(jnp.linalg.norm(g[:8, :20])) > 0.0

    with pytest.raises(ValueError, match="does not support"):
        af3_adapter.load_af3_distogram_params(af3_weights_path, PrecisionPolicy.fp64_unit())

    short_feats = StateStepFeatures(
        **{
            **feats.__dict__,
            "msa_static_rows": feats.msa_static_rows[:32],
            "msa_mask": feats.msa_mask[:32],
            "deletion_matrix": feats.deletion_matrix[:32],
            "is_query_cell": feats.is_query_cell[:32],
        }
    )
    with pytest.raises(ValueError, match="smaller than adapter num_msa"):
        adapter_fp32.forward(short_feats, atom_map, identity, recycles=0, rng_key=rng_key)

    off_feats = StateStepFeatures(**{**feats.__dict__, "msa_query_grad": False})
    out_off = adapter_fp32.forward(off_feats, atom_map, identity, recycles=0, rng_key=rng_key)
    assert out_off.diff_declaration.diff_kind == "detached"
    assert out_off.diff_declaration.detached_branches == ("msa_query_grad_disabled",)


def test_t3_official_hard_forward_parity_and_tier1b_cache(
    af3_weights_path: Path,
    batches: dict[str, dict[str, Any]],
    adapter_native: af3_adapter.AF3Adapter,
    adapter_fp32: af3_adapter.AF3Adapter,
) -> None:
    """Verify hard forward parity against unmodified official AF3 Model + Tier 1b zero-recompile."""
    records: list[dict[str, Any]] = []

    test_matrix: list[tuple[str, PrecisionPolicy, af3_adapter.AF3Adapter, list[tuple[str, int, tuple[int, ...]]]]] = [
        (
            "native_af3",
            PrecisionPolicy.native_af3(),
            adapter_native,
            [
                ("monomer_L8", 0, (0, 1)),
                ("monomer_L8", 1, (0, 1)),
                ("monomer_L8", 3, (0, 1)),
                ("heterodimer_2lig_msa_tpl", 0, (0,)),
                ("heterodimer_2lig_msa_tpl", 1, (0,)),
                ("heterodimer_2lig_msa_tpl", 3, (0,)),
                ("ubiquitin_1ubq", 0, (0, 1)),
                ("ubiquitin_1ubq", 3, (0, 1)),
                ("ubiquitin_1ubq", 10, (0, 1)),
            ],
        ),
        (
            "fp32_verification",
            PrecisionPolicy.fp32_verification(),
            adapter_fp32,
            [
                ("monomer_L8", 0, (0, 1)),
                ("monomer_L8", 1, (0, 1)),
                ("heterodimer_2lig_msa_tpl", 0, (0,)),
                ("heterodimer_2lig_msa_tpl", 1, (0,)),
                ("heterodimer_2lig_msa_tpl", 3, (0,)),
                ("ubiquitin_1ubq", 0, (0, 1)),
                ("ubiquitin_1ubq", 1, (0, 1)),
            ],
        ),
    ]

    for policy_name, policy, adapter, cases in test_matrix:
        full_official_params = _load_full_official_params(af3_weights_path, policy)
        for case_name, recycles, q_rows in cases:
            b = batches[case_name]
            rng_key = jax.random.PRNGKey(777 + recycles)
            num_tokens = int(np.asarray(b["seq_length"]).item())
            feats, atom_map, identity = _batch_to_adapter_inputs(
                b,
                state_id=case_name,
                editable_token_indices=tuple(range(min(6, num_tokens))),
                query_row_indices=q_rows,
            )
            check_emb = (case_name == "heterodimer_2lig_msa_tpl" and recycles == 1)

            t0 = time.perf_counter()
            out_cold = adapter.forward(
                feats, atom_map, identity, recycles=recycles, rng_key=rng_key, return_aux_embeddings=check_emb
            )
            jax.block_until_ready(out_cold.distogram.logits)
            t_cold = time.perf_counter() - t0

            t1 = time.perf_counter()
            out_hot = adapter.forward(
                feats, atom_map, identity, recycles=recycles, rng_key=rng_key, return_aux_embeddings=check_emb
            )
            jax.block_until_ready(out_hot.distogram.logits)
            t_hot = time.perf_counter() - t1

            cold_hot_diff = float(jnp.max(jnp.abs(out_cold.distogram.logits - out_hot.distogram.logits)))
            assert cold_hot_diff == 0.0

            oracle = _run_official_af3_oracle(
                full_official_params, b, num_recycles=recycles, rng_key=rng_key,
                precision_policy=policy, return_embeddings=check_emb,
            )

            ad_logits = np.asarray(jax.device_get(out_hot.distogram.logits), dtype=np.float32)
            ad_probs = np.asarray(jax.device_get(out_hot.distogram.probs), dtype=np.float32)
            ad_contact = np.asarray(jax.device_get(out_hot.distogram.contact_probs), dtype=np.float32)
            ad_edges = np.asarray(jax.device_get(out_hot.distogram.bin_edges), dtype=np.float32)
            ad_mask = np.asarray(jax.device_get(out_hot.distogram.pair_valid_mask), dtype=bool)
            ref_mask = np.ones((num_tokens, num_tokens), dtype=bool)

            logits_err = float(np.max(np.abs(ad_logits - oracle["logits"])))
            probs_err = float(np.max(np.abs(ad_probs - oracle["probs"])))
            contact_err = float(np.max(np.abs(ad_contact - oracle["contact_probs"])))
            edges_err = float(np.max(np.abs(ad_edges - oracle["bin_edges"])))
            mask_diff = int(np.sum(ad_mask != ref_mask))

            rec: dict[str, Any] = {
                "policy": policy_name, "case": case_name, "num_tokens": num_tokens,
                "token_bucket": feats.token_bucket, "recycles": recycles,
                "logits_max_abs": logits_err, "probs_max_abs": probs_err,
                "contact_probs_max_abs": contact_err, "bin_edges_max_abs": edges_err,
                "pair_valid_mask_diff": mask_diff, "cold_vs_hot_max_abs": cold_hot_diff,
                "finite_ok": bool(out_hot.finite_ok),
                "cold_sec": round(t_cold, 4), "hot_sec": round(t_hot, 4),
            }
            if check_emb:
                pair_err = float(np.max(np.abs(np.asarray(jax.device_get(out_hot.aux_outputs["pair"])) - oracle["pair"])))
                single_err = float(np.max(np.abs(np.asarray(jax.device_get(out_hot.aux_outputs["single"])) - oracle["single"])))
                rec["aux_pair_max_abs"] = pair_err
                rec["aux_single_max_abs"] = single_err
                assert pair_err <= T3_LOGITS_MAX_ABS
                assert single_err <= T3_LOGITS_MAX_ABS
            records.append(rec)

            assert bool(out_hot.finite_ok)
            assert edges_err == 0.0 and mask_diff == 0
            assert logits_err <= T3_LOGITS_MAX_ABS
            assert probs_err <= T3_PROBS_MAX_ABS
            assert contact_err <= T3_CONTACT_MAX_ABS
        del full_official_params

    fresh_adapter = af3_adapter.AF3Adapter(adapter_native.loaded_params, remat_pairformer=True, remat_recycle=True)
    b1 = batches["heterodimer_2lig_msa_tpl"]
    b2 = batches["heterodimer_2lig_mutated"]
    f1, a1, id1 = _batch_to_adapter_inputs(
        b1, state_id="s_tier1b", editable_token_indices=tuple(range(6)),
        atom_map_digest="atom_v1", identity_digest="id_split_v1",
    )
    _, a2, _ = _batch_to_adapter_inputs(
        b2, state_id="s_tier1b", editable_token_indices=tuple(range(6)),
        atom_map_digest="atom_v2_mutated", identity_digest="id_split_v1",
    )
    assert a1.token_bucket == a2.token_bucket and a1.atom_bucket == a2.atom_bucket
    id_merged = ModelIdentityFeatures(
        asym_id=id1.asym_id,
        entity_id=jnp.where(id1.asym_id == 2, 1, id1.entity_id),
        sym_id=jnp.where(id1.asym_id == 2, 2, id1.sym_id),
        token_bucket=id1.token_bucket,
        identity_digest="id_merged_v2",
    )
    k = jax.random.PRNGKey(99)
    o1 = fresh_adapter.forward(f1, a1, id1, recycles=0, rng_key=k)
    o2 = fresh_adapter.forward(f1, a2, id1, recycles=0, rng_key=k)
    o3 = fresh_adapter.forward(f1, a1, id_merged, recycles=0, rng_key=k)
    diff_atom = float(jnp.max(jnp.abs(o1.distogram.logits - o2.distogram.logits)))
    diff_id = float(jnp.max(jnp.abs(o1.distogram.logits - o3.distogram.logits)))
    assert fresh_adapter.compile_key_count == 1
    assert fresh_adapter.total_trace_count == 1
    assert diff_atom > 1e-4 and diff_id > 1e-4

    evidence = {
        "test_tier": "T3_af3_adapter_official_parity",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "device": str(jax.devices()[0]),
        "af3_weights_path": str(af3_weights_path),
        "source_sha256": _source_digests(),
        "scope_count": adapter_native.loaded_params.scope_count,
        "native_dtype_histogram": dict(adapter_native.loaded_params.dtype_histogram),
        "fp32_dtype_histogram": dict(adapter_fp32.loaded_params.dtype_histogram),
        "native_weights_digest": adapter_native.loaded_params.weights_digest,
        "fp32_weights_digest": adapter_fp32.loaded_params.weights_digest,
        "thresholds": {
            "logits_max_abs": T3_LOGITS_MAX_ABS, "probs_max_abs": T3_PROBS_MAX_ABS,
            "contact_probs_max_abs": T3_CONTACT_MAX_ABS, "bin_edges_max_abs": 0.0,
            "pair_valid_mask_diff": 0, "cold_vs_hot_max_abs": 0.0,
        },
        "parity_records": records,
        "tier1b_zero_recompile": {
            "compile_key_count": fresh_adapter.compile_key_count,
            "total_trace_count": fresh_adapter.total_trace_count,
            "mutated_atom_map_logits_max_abs": diff_atom,
            "merged_identity_logits_max_abs": diff_id,
        },
        "zero_diffusion_proof": {
            "ast_no_diffusion_confidence_imports": True,
            "scope_count_exact_173": True,
            "runtime_call_guard_triggers": 0,
        },
        "status": "PASS",
    }
    _write_evidence_json("t3_af3_adapter_parity.json", evidence)


def test_t3_bf16_output_policy_official_af3_oracle_parity(
    af3_weights_path: Path,
    batches: dict[str, dict[str, Any]],
    adapter_native: af3_adapter.AF3Adapter,
    adapter_fp32: af3_adapter.AF3Adapter,
) -> None:
    """Verify D5 optional ``output_dtype='bfloat16'`` parity vs unmodified official AF3 oracle.

    Confirms:
    1. ``probs`` are computed from raw FP32 distogram logits before explicit cast
       to ``bfloat16``, matching unmodified official AF3 raw-FP32 outputs cast to
       ``bfloat16`` across both ``native_af3`` and ``fp32_verification`` compute
       policies without relaxing any T3 threshold.
    2. Positive control: softmaxing pre-rounded ``bfloat16`` logits (pre-D5 bug)
       diverges from raw-FP32 softmax cast to ``bfloat16`` by > T3_PROBS_MAX_ABS.
    3. Default ``output_dtype='float32'`` outputs remain exact FP32 and match
       ``output_dtype='bfloat16'`` outputs identically after explicit bf16 cast.
    4. Backward VJP through ``bfloat16`` ``probs`` is finite and non-zero.
    """
    policy_native_bf16_out = dataclasses.replace(
        PrecisionPolicy.native_af3(), output_dtype="bfloat16", policy_digest=""
    )
    policy_fp32_bf16_out = dataclasses.replace(
        PrecisionPolicy.fp32_verification(), output_dtype="bfloat16", policy_digest=""
    )
    assert policy_native_bf16_out.output_dtype == "bfloat16"
    assert policy_fp32_bf16_out.output_dtype == "bfloat16"
    assert policy_native_bf16_out.policy_digest != adapter_native.precision_policy.policy_digest
    assert policy_fp32_bf16_out.policy_digest != adapter_fp32.precision_policy.policy_digest

    cases: list[tuple[str, int, tuple[int, ...]]] = [
        ("monomer_L8", 0, (0, 1)),
        ("heterodimer_2lig_msa_tpl", 0, (0,)),
        ("heterodimer_2lig_msa_tpl", 1, (0,)),
    ]

    policy_matrix: list[tuple[str, PrecisionPolicy, af3_adapter.AF3Adapter]] = [
        ("native_af3_bf16_out", policy_native_bf16_out, adapter_native),
        ("fp32_verification_bf16_out", policy_fp32_bf16_out, adapter_fp32),
    ]

    records: list[dict[str, Any]] = []
    grad_check_record: dict[str, Any] = {}

    for policy_name, policy_bf16, default_adapter in policy_matrix:
        loaded_bf16 = dataclasses.replace(
            default_adapter.loaded_params, precision_policy=policy_bf16
        )
        adapter_bf16 = af3_adapter.AF3Adapter(
            loaded_bf16, remat_pairformer=True, remat_recycle=True
        )
        full_official_params = _load_full_official_params(af3_weights_path, policy_bf16)
        try:
            for case_name, recycles, q_rows in cases:
                b = batches[case_name]
                rng_key = jax.random.PRNGKey(913 + recycles)
                num_tokens = int(np.asarray(b["seq_length"]).item())
                feats, atom_map, identity = _batch_to_adapter_inputs(
                    b,
                    state_id=f"{case_name}_{policy_name}",
                    editable_token_indices=tuple(range(min(6, num_tokens))),
                    query_row_indices=q_rows,
                )
                check_emb = (case_name == "heterodimer_2lig_msa_tpl" and recycles == 1)

                out_bf16 = adapter_bf16.forward(
                    feats, atom_map, identity, recycles=recycles, rng_key=rng_key,
                    return_aux_embeddings=check_emb,
                )
                out_fp32 = default_adapter.forward(
                    feats, atom_map, identity, recycles=recycles, rng_key=rng_key,
                    return_aux_embeddings=check_emb,
                )
                oracle = _run_official_af3_oracle(
                    full_official_params, b, num_recycles=recycles, rng_key=rng_key,
                    precision_policy=policy_bf16, return_embeddings=check_emb,
                )

                # Strict output dtype and policy digest checks
                assert out_bf16.distogram.logits.dtype == jnp.bfloat16
                assert out_bf16.distogram.probs.dtype == jnp.bfloat16
                assert out_bf16.distogram.contact_probs.dtype == jnp.bfloat16
                assert out_bf16.distogram.bin_edges.dtype == jnp.bfloat16
                assert out_bf16.precision_policy_digest == policy_bf16.policy_digest
                assert bool(out_bf16.finite_ok)

                assert out_fp32.distogram.logits.dtype == jnp.float32
                assert out_fp32.distogram.probs.dtype == jnp.float32
                assert out_fp32.distogram.contact_probs.dtype == jnp.float32
                assert out_fp32.distogram.bin_edges.dtype == jnp.float32
                assert out_fp32.precision_policy_digest == default_adapter.precision_policy.policy_digest
                assert bool(out_fp32.finite_ok)

                # Cast bf16 arrays to float32 on device before host transfer for exact comparison
                bf16_logits = np.asarray(jax.device_get(out_bf16.distogram.logits.astype(jnp.float32)), dtype=np.float32)
                bf16_probs = np.asarray(jax.device_get(out_bf16.distogram.probs.astype(jnp.float32)), dtype=np.float32)
                bf16_contact = np.asarray(jax.device_get(out_bf16.distogram.contact_probs.astype(jnp.float32)), dtype=np.float32)
                bf16_edges = np.asarray(jax.device_get(out_bf16.distogram.bin_edges.astype(jnp.float32)), dtype=np.float32)

                fp32_logits = np.asarray(jax.device_get(out_fp32.distogram.logits), dtype=np.float32)
                fp32_probs = np.asarray(jax.device_get(out_fp32.distogram.probs), dtype=np.float32)
                fp32_contact = np.asarray(jax.device_get(out_fp32.distogram.contact_probs), dtype=np.float32)
                fp32_edges = np.asarray(jax.device_get(out_fp32.distogram.bin_edges), dtype=np.float32)

                # Default output_dtype='float32' vs raw official AF3 oracle (unchanged exactness)
                fp32_vs_oracle_logits = float(np.max(np.abs(fp32_logits - oracle["logits"])))
                fp32_vs_oracle_probs = float(np.max(np.abs(fp32_probs - oracle["probs"])))
                fp32_vs_oracle_contact = float(np.max(np.abs(fp32_contact - oracle["contact_probs"])))
                fp32_vs_oracle_edges = float(np.max(np.abs(fp32_edges - oracle["bin_edges"])))
                assert fp32_vs_oracle_logits <= T3_LOGITS_MAX_ABS
                assert fp32_vs_oracle_probs <= T3_PROBS_MAX_ABS
                assert fp32_vs_oracle_contact <= T3_CONTACT_MAX_ABS
                assert fp32_vs_oracle_edges == 0.0

                # Official AF3 raw-FP32 outputs explicitly cast to bfloat16
                ref_logits_bf16 = np.asarray(
                    jax.device_get(jnp.asarray(oracle["logits"], dtype=jnp.float32).astype(jnp.bfloat16).astype(jnp.float32)),
                    dtype=np.float32,
                )
                ref_probs_bf16 = np.asarray(
                    jax.device_get(jnp.asarray(oracle["probs"], dtype=jnp.float32).astype(jnp.bfloat16).astype(jnp.float32)),
                    dtype=np.float32,
                )
                ref_contact_bf16 = np.asarray(
                    jax.device_get(jnp.asarray(oracle["contact_probs"], dtype=jnp.float32).astype(jnp.bfloat16).astype(jnp.float32)),
                    dtype=np.float32,
                )
                ref_edges_bf16 = np.asarray(
                    jax.device_get(jnp.asarray(oracle["bin_edges"], dtype=jnp.float32).astype(jnp.bfloat16).astype(jnp.float32)),
                    dtype=np.float32,
                )

                bf16_vs_oracle_logits = float(np.max(np.abs(bf16_logits - ref_logits_bf16)))
                bf16_vs_oracle_probs = float(np.max(np.abs(bf16_probs - ref_probs_bf16)))
                bf16_vs_oracle_contact = float(np.max(np.abs(bf16_contact - ref_contact_bf16)))
                bf16_vs_oracle_edges = float(np.max(np.abs(bf16_edges - ref_edges_bf16)))
                assert bf16_vs_oracle_logits <= T3_LOGITS_MAX_ABS
                assert bf16_vs_oracle_probs <= T3_PROBS_MAX_ABS
                assert bf16_vs_oracle_contact <= T3_CONTACT_MAX_ABS
                assert bf16_vs_oracle_edges == 0.0

                # Exact cast identity: output_dtype='bfloat16' == default output_dtype='float32' cast to bfloat16
                cast_id_logits = float(jnp.max(jnp.abs(
                    out_bf16.distogram.logits.astype(jnp.float32)
                    - out_fp32.distogram.logits.astype(jnp.bfloat16).astype(jnp.float32)
                )))
                cast_id_probs = float(jnp.max(jnp.abs(
                    out_bf16.distogram.probs.astype(jnp.float32)
                    - out_fp32.distogram.probs.astype(jnp.bfloat16).astype(jnp.float32)
                )))
                cast_id_contact = float(jnp.max(jnp.abs(
                    out_bf16.distogram.contact_probs.astype(jnp.float32)
                    - out_fp32.distogram.contact_probs.astype(jnp.bfloat16).astype(jnp.float32)
                )))
                cast_id_edges = float(jnp.max(jnp.abs(
                    out_bf16.distogram.bin_edges.astype(jnp.float32)
                    - out_fp32.distogram.bin_edges.astype(jnp.bfloat16).astype(jnp.float32)
                )))
                assert cast_id_logits == 0.0
                assert cast_id_probs == 0.0
                assert cast_id_contact == 0.0
                assert cast_id_edges == 0.0

                # Positive control: verify pre-D5 softmax(rounded_bf16_logits) actually violates T3_PROBS_MAX_ABS
                pre_d5_buggy_probs = np.asarray(
                    jax.device_get(
                        jax.nn.softmax(
                            jnp.asarray(oracle["logits"], dtype=jnp.float32).astype(jnp.bfloat16),
                            axis=-1,
                        ).astype(jnp.bfloat16).astype(jnp.float32)
                    ),
                    dtype=np.float32,
                )
                pre_d5_bug_max_abs = float(np.max(np.abs(pre_d5_buggy_probs - ref_probs_bf16)))
                assert pre_d5_bug_max_abs > T3_PROBS_MAX_ABS, (
                    f"Expected pre-D5 softmax-of-bf16-logits bug to exceed {T3_PROBS_MAX_ABS}, got {pre_d5_bug_max_abs}"
                )

                rec: dict[str, Any] = {
                    "policy": policy_name,
                    "case": case_name,
                    "num_tokens": num_tokens,
                    "recycles": recycles,
                    "bf16_vs_oracle_logits_max_abs": bf16_vs_oracle_logits,
                    "bf16_vs_oracle_probs_max_abs": bf16_vs_oracle_probs,
                    "bf16_vs_oracle_contact_max_abs": bf16_vs_oracle_contact,
                    "bf16_vs_oracle_edges_max_abs": bf16_vs_oracle_edges,
                    "fp32_default_vs_oracle_logits_max_abs": fp32_vs_oracle_logits,
                    "fp32_default_vs_oracle_probs_max_abs": fp32_vs_oracle_probs,
                    "fp32_default_vs_oracle_contact_max_abs": fp32_vs_oracle_contact,
                    "fp32_default_vs_oracle_edges_max_abs": fp32_vs_oracle_edges,
                    "bf16_vs_fp32_cast_identity_max_abs": max(
                        cast_id_logits, cast_id_probs, cast_id_contact, cast_id_edges
                    ),
                    "pre_d5_buggy_softmax_bf16_logits_probs_max_abs": pre_d5_bug_max_abs,
                }
                if check_emb:
                    assert out_bf16.aux_outputs["pair"].dtype == jnp.bfloat16
                    assert out_bf16.aux_outputs["single"].dtype == jnp.bfloat16
                    ref_pair_bf16 = np.asarray(
                        jax.device_get(jnp.asarray(oracle["pair"], dtype=jnp.float32).astype(jnp.bfloat16).astype(jnp.float32)),
                        dtype=np.float32,
                    )
                    ref_single_bf16 = np.asarray(
                        jax.device_get(jnp.asarray(oracle["single"], dtype=jnp.float32).astype(jnp.bfloat16).astype(jnp.float32)),
                        dtype=np.float32,
                    )
                    pair_err = float(np.max(np.abs(
                        np.asarray(jax.device_get(out_bf16.aux_outputs["pair"].astype(jnp.float32)), dtype=np.float32)
                        - ref_pair_bf16
                    )))
                    single_err = float(np.max(np.abs(
                        np.asarray(jax.device_get(out_bf16.aux_outputs["single"].astype(jnp.float32)), dtype=np.float32)
                        - ref_single_bf16
                    )))
                    assert pair_err <= T3_LOGITS_MAX_ABS
                    assert single_err <= T3_LOGITS_MAX_ABS
                    rec["aux_pair_max_abs"] = pair_err
                    rec["aux_single_max_abs"] = single_err
                records.append(rec)

            # Verify finite non-zero VJP through output_dtype='bfloat16' probs on native compute
            if policy_name == "native_af3_bf16_out":
                b_m = batches["monomer_L8"]
                f_m, a_m, id_m = _batch_to_adapter_inputs(
                    b_m, state_id="d5_bf16_out_grad", editable_token_indices=tuple(range(8)), query_row_indices=(0, 1)
                )
                k_grad = jax.random.PRNGKey(915)

                def _bf16_probs_loss(aatype_feat: jax.Array) -> jax.Array:
                    f2 = StateStepFeatures(**{**f_m.__dict__, "aatype_feat": aatype_feat})
                    o = adapter_bf16.forward(f2, a_m, id_m, recycles=0, rng_key=k_grad)
                    p32 = o.distogram.probs.astype(jnp.float32)
                    w_bins = jnp.linspace(-1.0, 1.0, 64, dtype=jnp.float32)
                    return jnp.mean(jnp.sum(p32 * w_bins[None, None, :], axis=-1))

                l_val, g_val = jax.value_and_grad(_bf16_probs_loss)(f_m.aatype_feat)
                g_norm = float(jnp.linalg.norm(g_val[:8, :20]))
                assert bool(jnp.isfinite(l_val)) and bool(jnp.all(jnp.isfinite(g_val)))
                assert g_norm > 0.0
                grad_check_record = {
                    "policy": policy_name,
                    "case": "monomer_L8",
                    "recycles": 0,
                    "loss_value": float(l_val),
                    "grad_l2_norm": g_norm,
                    "finite_ok": True,
                }
        finally:
            del full_official_params
            del adapter_bf16
            gc.collect()

    d5_evidence = {
        "test_tier": "T3_D5_bf16_output_official_af3_oracle_parity",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "device": str(jax.devices()[0]),
        "af3_weights_path": str(af3_weights_path),
        "source_sha256": _source_digests(),
        "thresholds": {
            "logits_max_abs": T3_LOGITS_MAX_ABS,
            "probs_max_abs": T3_PROBS_MAX_ABS,
            "contact_probs_max_abs": T3_CONTACT_MAX_ABS,
            "bin_edges_max_abs": 0.0,
            "bf16_vs_fp32_cast_identity_max_abs": 0.0,
        },
        "parity_records": records,
        "bf16_output_probs_vjp_check": grad_check_record,
        "status": "T3_D5_BF16_OUTPUT_PASS",
    }
    _write_evidence_json("t3_d5_bf16_output_parity.json", d5_evidence)


# ---------------------------------------------------------------------------
# T4a (r2): Independent Test-Only Pure-JAX Full-Trunk JVP vs Production VJP
# ---------------------------------------------------------------------------

def test_t4a_full_trunk_jvp_reference_vs_production_vjp(
    batches: dict[str, dict[str, Any]],
    adapter_fp32: af3_adapter.AF3Adapter,
) -> None:
    """Verify full-trunk forward-mode JVP (direct base._fwd reference) vs production VJP (r2)."""
    # ---- Step 1: Local op parity (direct base._fwd attention & GLU vs tokamax production) ----
    assert tokamax.dot_product_attention is _ORIG_TOKAMAX_DPA
    assert tokamax.gated_linear_unit is _ORIG_TOKAMAX_GLU
    rng_local = np.random.default_rng(404)
    q = jnp.asarray(rng_local.standard_normal((4, 16, 4, 16)).astype(np.float32))
    k = jnp.asarray(rng_local.standard_normal((4, 16, 4, 16)).astype(np.float32))
    v = jnp.asarray(rng_local.standard_normal((4, 16, 4, 16)).astype(np.float32))
    bias = jnp.asarray(rng_local.standard_normal((1, 4, 16, 16)).astype(np.float32) * 0.5)
    mask_np = np.ones((4, 1, 16, 16), dtype=bool)
    mask_np[:, :, :, 12:] = False
    mask_np[2, :, 3, :] = False  # Explicitly test a FULLY MASKED softmax row!
    mask = jnp.asarray(mask_np)
    cot_att = jnp.asarray(rng_local.standard_normal(q.shape).astype(np.float32))

    with jax.default_matmul_precision("highest"):
        att_tok, vjp_tok = jax.vjp(
            lambda qq, kk, vv, bb: _ORIG_TOKAMAX_DPA(qq, kk, vv, bias=bb, mask=mask, implementation="xla"),
            q, k, v, bias,
        )
        g_att_tok = vjp_tok(cot_att)

        att_ref, vjp_ref = jax.vjp(
            lambda qq, kk, vv, bb: _ref_direct_dot_product_attention(qq, kk, vv, bias=bb, mask=mask),
            q, k, v, bias,
        )
        g_att_ref = vjp_ref(cot_att)

        # Verify direct base.DotProductAttention._fwd JVP == VJP locally (including fully masked row!)
        dq_t, dk_t, dv_t, db_t = [jnp.asarray(rng_local.standard_normal(x.shape).astype(np.float32)) for x in (q, k, v, bias)]
        _, datt_jvp = jax.jvp(
            lambda qq, kk, vv, bb: _ref_direct_dot_product_attention(qq, kk, vv, bias=bb, mask=mask),
            (q, k, v, bias), (dq_t, dk_t, dv_t, db_t),
        )
    # Contract FP32 JVP/VJP arrays in host FP64 to avoid FP32 reduction noise under zero-mean cancellation.
    datt_np = np.asarray(jax.device_get(datt_jvp), dtype=np.float64)
    cot_np = np.asarray(jax.device_get(cot_att), dtype=np.float64)
    lhs_att = float(np.sum(datt_np * cot_np))
    rhs_att = float(
        sum(
            np.sum(np.asarray(jax.device_get(g), dtype=np.float64) * np.asarray(jax.device_get(t), dtype=np.float64))
            for g, t in zip(g_att_ref, (dq_t, dk_t, dv_t, db_t))
        )
    )
    att_norm_scale = float(np.linalg.norm(datt_np) * np.linalg.norm(cot_np))
    att_fwd_err = float(jnp.max(jnp.abs(att_tok - att_ref)))
    att_vjp_errs = [float(jnp.max(jnp.abs(a - b))) for a, b in zip(g_att_tok, g_att_ref)]
    att_jvp_vjp_err = abs(lhs_att - rhs_att) / (abs(lhs_att) + abs(rhs_att) + 1e-12)
    att_jvp_vjp_norm_err = abs(lhs_att - rhs_att) / (att_norm_scale + 1e-12)
    assert bool(jnp.all(jnp.isfinite(att_ref))) and all(bool(jnp.all(jnp.isfinite(g))) for g in g_att_ref)
    assert att_fwd_err <= T4_LOCAL_OP_PARITY_MAX_ABS
    assert max(att_vjp_errs) <= T4_LOCAL_OP_PARITY_MAX_ABS
    assert att_jvp_vjp_err <= T4_LOCAL_OP_PARITY_MAX_ABS
    assert att_jvp_vjp_norm_err <= T4_LOCAL_OP_PARITY_MAX_ABS

    # Local mathematical XLA GLU diagnostic (swish & sigmoid; NOT a same-kernel forward oracle vs default GPU dispatch)
    x_glu = jnp.asarray(rng_local.standard_normal((24, 32, 128)).astype(np.float32))
    w_glu = jnp.asarray(rng_local.standard_normal((128, 2, 256)).astype(np.float32) * 0.1)
    cot_glu = jnp.asarray(rng_local.standard_normal((24, 32, 256)).astype(np.float32))
    glu_parity_records: dict[str, Any] = {}
    for act_name, act_fn in [("swish", jax.nn.swish), ("sigmoid", jax.nn.sigmoid)]:
        with jax.default_matmul_precision("highest"):
            y_tok, vg_tok = jax.vjp(lambda xx, ww: _ORIG_TOKAMAX_GLU(xx, ww, activation=act_fn), x_glu, w_glu)
            g_glu_tok = vg_tok(cot_glu)
            y_xla, vg_xla = jax.vjp(
                lambda xx, ww: _ORIG_TOKAMAX_GLU(xx, ww, activation=act_fn, implementation="xla"), x_glu, w_glu
            )
            g_glu_xla = vg_xla(cot_glu)
            y_ref, vg_ref = jax.vjp(lambda xx, ww: _ref_direct_gated_linear_unit(xx, ww, activation=act_fn), x_glu, w_glu)
            g_glu_ref = vg_ref(cot_glu)
            dx_t = jnp.asarray(rng_local.standard_normal(x_glu.shape).astype(np.float32))
            dw_t = jnp.asarray(rng_local.standard_normal(w_glu.shape).astype(np.float32))
            _, dy_jvp = jax.jvp(lambda xx, ww: _ref_direct_gated_linear_unit(xx, ww, activation=act_fn), (x_glu, w_glu), (dx_t, dw_t))
        fwd_e = float(jnp.max(jnp.abs(y_tok - y_ref)))
        vjp_e = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(g_glu_tok, g_glu_ref))
        xla_fwd_e = float(jnp.max(jnp.abs(y_xla - y_ref)))
        xla_vjp_e = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(g_glu_xla, g_glu_ref))
        dy_np = np.asarray(jax.device_get(dy_jvp), dtype=np.float64)
        cot_g_np = np.asarray(jax.device_get(cot_glu), dtype=np.float64)
        lhs_g = float(np.sum(dy_np * cot_g_np))
        rhs_g = float(
            np.sum(np.asarray(jax.device_get(g_glu_ref[0]), dtype=np.float64) * np.asarray(jax.device_get(dx_t), dtype=np.float64))
            + np.sum(np.asarray(jax.device_get(g_glu_ref[1]), dtype=np.float64) * np.asarray(jax.device_get(dw_t), dtype=np.float64))
        )
        jvp_e = abs(lhs_g - rhs_g) / (abs(lhs_g) + abs(rhs_g) + 1e-12)
        # Tightened to match protocol bound T4_LOCAL_OP_PARITY_MAX_ABS (1e-6).
        assert fwd_e <= T4_LOCAL_OP_PARITY_MAX_ABS and vjp_e <= T4_LOCAL_OP_PARITY_MAX_ABS
        assert xla_fwd_e <= T4_LOCAL_OP_PARITY_MAX_ABS and xla_vjp_e <= T4_LOCAL_OP_PARITY_MAX_ABS
        assert jvp_e <= T4_LOCAL_OP_PARITY_MAX_ABS
        glu_parity_records[act_name] = {
            "fwd_max_abs_vs_default": fwd_e,
            "vjp_max_abs_vs_default": vjp_e,
            "fwd_max_abs_vs_xla": xla_fwd_e,
            "vjp_max_abs_vs_xla": xla_vjp_e,
            "jvp_vjp_rel_err": jvp_e,
        }

    # ---- Step 2: Setup real AF3 complex & verify atom_cross_att_encoder has zero DesignVars dependence ----
    b = batches["heterodimer_2lig_msa_tpl"]
    editable_len = 6
    base_feats, atom_map, identity = _batch_to_adapter_inputs(
        b,
        state_id="t4a_r2_complex",
        editable_token_indices=tuple(range(editable_len)),
        query_row_indices=(0,),
        msa_query_grad=True,
        profile_grad=True,
    )
    hom_counts, depths = _extract_chain_a_homolog_counts(b, editable_len, depth=3.0)
    rng_key = jax.random.PRNGKey(2026)

    rng_np = np.random.default_rng(R2_SEED_THETA)
    theta0 = jnp.asarray(rng_np.standard_normal((editable_len, 20)).astype(np.float32) * 0.5)
    v_dirs = _orthonormal_directions(seed=R2_SEED_THETA + 1, count=2, shape=(editable_len, 20))

    # Structural input isolation: atom_cross_att_encoder consumes ONLY (aux_in, atoms_in, id_in)
    # derived from fixed StepAtomMap, ModelIdentityFeatures, and static aux features (structurally
    # excluding DesignVars packed in diff_in). Trace production and reference via distinct hk.transform
    # functions so jax.jit cannot reuse the production trace for the reference evaluation.
    evo_cfg, disto_cfg, global_cfg = af3_adapter._build_af3_configs(PrecisionPolicy.fp32_verification())
    _, aux0, _ = pytree.pack_step_features(base_feats)
    atoms0 = pytree.pack_atom_features(atom_map)
    id0 = pytree.pack_identity(identity)

    class _AtomEncOnlyModule(hk.Module):
        def __init__(self, name: str = "diffuser"):
            super().__init__(name=name)

        def __call__(self, aux_in, atoms_in, id_in):
            batch_shim = af3_adapter._build_trunk_batch_shim(aux_in, atoms_in, id_in)
            with af3_adapter.af3_utils.bfloat16_context():
                enc = atom_cross_attention.atom_cross_att_encoder(
                    token_atoms_act=None, trunk_single_cond=None, trunk_pair_cond=None,
                    config=evo_cfg.per_atom_conditioning, global_config=global_cfg,
                    batch=batch_shim, name="evoformer_conditioning",  # type: ignore[arg-type]
                )
            return enc.token_act

    atom_enc_prod_fn = hk.transform(lambda a_in, at_in, i_in: _AtomEncOnlyModule(name="diffuser")(a_in, at_in, i_in))
    atom_enc_ref_fn = hk.transform(lambda a_in, at_in, i_in: _AtomEncOnlyModule(name="diffuser")(a_in, at_in, i_in))
    with jax.default_matmul_precision("highest"):
        enc_prod = jax.jit(lambda p, k, a, at, i: atom_enc_prod_fn.apply(p, k, a, at, i))(
            adapter_fp32.loaded_params.params, rng_key, aux0, atoms0, id0
        )
    with _ref_direct_tokamax_scope():
        with jax.default_matmul_precision("highest"):
            enc_ref = jax.jit(lambda p, k, a, at, i: atom_enc_ref_fn.apply(p, k, a, at, i))(
                adapter_fp32.loaded_params.params, rng_key, aux0, atoms0, id0
            )
    atom_enc_ref_vs_prod = float(jnp.max(jnp.abs(enc_prod - enc_ref)))
    assert atom_enc_ref_vs_prod <= T4_LOCAL_OP_PARITY_MAX_ABS

    # ---- Step 3: Isolated Full-Trunk Reference Adapter vs Production Adapter ----
    # Dedicated test-only reference adapter instances (NEVER share compiled caches with adapter_fp32)
    ref_adapter_remat = af3_adapter.AF3Adapter(
        adapter_fp32.loaded_params, remat_pairformer=True, remat_recycle=True
    )
    prod_adapter_noremat = af3_adapter.AF3Adapter(
        adapter_fp32.loaded_params, remat_pairformer=False, remat_recycle=False
    )
    ref_adapter_noremat = af3_adapter.AF3Adapter(
        adapter_fp32.loaded_params, remat_pairformer=False, remat_recycle=False
    )

    def _make_loss_fn(
        adapter: af3_adapter.AF3Adapter,
        *,
        recycles: int,
        recycle_grad_mode: str = "full",
        msa_query_grad: bool = True,
        profile_grad: bool = True,
        proj_name: str = "sparse_logits_contrast",
    ):
        feats_cfg = StateStepFeatures(**{**base_feats.__dict__, "msa_query_grad": msa_query_grad})

        def _fn(theta: jax.Array) -> jax.Array:
            p = jax.nn.softmax(theta, axis=-1)
            fs = _inject_differentiable_chain_a(
                feats_cfg, p, editable_len=editable_len,
                homolog_profile_counts_31=hom_counts, unpaired_depth=depths,
                profile_grad=profile_grad,
            )
            out = adapter.forward(
                fs, atom_map, identity, recycles=recycles, rng_key=rng_key,
                recycle_grad_mode=recycle_grad_mode,  # type: ignore[arg-type]
            )
            return _r2_jax_projection(
                proj_name, out.distogram.logits, out.distogram.probs, out.distogram.contact_probs, theta
            )

        return _fn

    # Verify full-trunk reference forward parity vs production adapter_fp32 BEFORE JVP checks
    p0_init = jax.nn.softmax(theta0, axis=-1)
    feats_check = _inject_differentiable_chain_a(
        base_feats, p0_init, editable_len=editable_len,
        homolog_profile_counts_31=hom_counts, unpaired_depth=depths,
    )
    ref_fwd_parity: dict[str, Any] = {}
    for label, recycles, rgm in [("R0", 0, "full"), ("R1_full", 1, "full"), ("R1_last_only", 1, "last_only")]:
        assert tokamax.dot_product_attention is _ORIG_TOKAMAX_DPA
        o_prod = adapter_fp32.forward(feats_check, atom_map, identity, recycles=recycles, rng_key=rng_key, recycle_grad_mode=rgm)  # type: ignore[arg-type]
        with _ref_direct_tokamax_scope():
            o_ref = ref_adapter_remat.forward(feats_check, atom_map, identity, recycles=recycles, rng_key=rng_key, recycle_grad_mode=rgm)  # type: ignore[arg-type]
        lp = np.asarray(jax.device_get(o_prod.distogram.logits), dtype=np.float32)
        lr = np.asarray(jax.device_get(o_ref.distogram.logits), dtype=np.float32)
        abs_diff = np.abs(lp - lr)
        max_idx = tuple(int(x) for x in np.unravel_index(int(np.argmax(abs_diff)), abs_diff.shape))
        l_err = float(abs_diff[max_idx])
        val_p = float(lp[max_idx])
        val_r = float(lr[max_idx])
        ulp_at_max = float(np.spacing(np.float32(max(abs(val_p), abs(val_r)))))
        denom_l2 = max(float(np.linalg.norm(lp.astype(np.float64))), float(np.linalg.norm(lr.astype(np.float64))))
        l_rel_l2 = float(np.linalg.norm((lp - lr).astype(np.float64)) / denom_l2) if denom_l2 > 0.0 else 0.0
        l_max_scaled = float(np.max(abs_diff / (1e-5 + 1e-6 * np.maximum(np.abs(lp), np.abs(lr)))))
        p_err = float(jnp.max(jnp.abs(o_prod.distogram.probs - o_ref.distogram.probs)))
        c_err = float(jnp.max(jnp.abs(o_prod.distogram.contact_probs - o_ref.distogram.contact_probs)))
        # Strict original T3 absolute bounds preserved (direct base._fwd achieves 0.0).
        assert l_err <= T3_LOGITS_MAX_ABS and p_err <= T3_PROBS_MAX_ABS and c_err <= T3_CONTACT_MAX_ABS
        assert l_rel_l2 <= 1e-6 and l_max_scaled <= 1.0
        ref_fwd_parity[label] = {
            "logits_max_abs": l_err,
            "logits_rel_l2": l_rel_l2,
            "logits_max_scaled_err": l_max_scaled,
            "logits_max_abs_index": list(max_idx),
            "logits_prod_at_max": val_p,
            "logits_ref_at_max": val_r,
            "logits_ulp_at_max": ulp_at_max,
            "logits_ulps_at_max": float(l_err / ulp_at_max) if ulp_at_max > 0.0 else 0.0,
            "probs_max_abs": p_err,
            "contact_max_abs": c_err,
        }

    # Confirm unmodified production adapter still raises TypeError on jax.jvp (confirming no contamination!)
    assert tokamax.dot_product_attention is _ORIG_TOKAMAX_DPA
    with pytest.raises(TypeError, match="custom_vjp"):
        jax.jvp(_make_loss_fn(adapter_fp32, recycles=0), (theta0,), (jnp.asarray(v_dirs[0]),))

    def _compare_prod_vjp_vs_ref_jvp(
        prod_ad: af3_adapter.AF3Adapter,
        ref_ad: af3_adapter.AF3Adapter,
        label: str,
        *,
        recycles: int,
        recycle_grad_mode: str = "full",
        msa_query_grad: bool = True,
        profile_grad: bool = True,
    ) -> tuple[float, jax.Array, dict[str, Any]]:
        assert tokamax.dot_product_attention is _ORIG_TOKAMAX_DPA
        fn_prod = _make_loss_fn(
            prod_ad, recycles=recycles, recycle_grad_mode=recycle_grad_mode,
            msa_query_grad=msa_query_grad, profile_grad=profile_grad,
        )
        val_prod, g_prod = jax.value_and_grad(fn_prod)(theta0)
        g_norm = float(jnp.linalg.norm(g_prod))
        assert bool(jnp.isfinite(val_prod)) and bool(jnp.all(jnp.isfinite(g_prod)))
        assert g_norm > 0.0, f"Zero gradient in {label}!"

        fn_ref = _make_loss_fn(
            ref_ad, recycles=recycles, recycle_grad_mode=recycle_grad_mode,
            msa_query_grad=msa_query_grad, profile_grad=profile_grad,
        )
        errs = []
        val_ref_diffs = []
        with _ref_direct_tokamax_scope():
            for v_np in v_dirs:
                v = jnp.asarray(v_np)
                val_ref, dv_ref = jax.jvp(fn_ref, (theta0,), (v,))
                dot_prod = float(jnp.sum(g_prod * v))
                err = _norm_normalized_error(dot_prod, float(dv_ref), g_norm, 1.0)
                errs.append(err)
                val_ref_diffs.append(abs(float(val_prod) - float(val_ref)))
        max_err = max(errs)
        assert max_err <= T4_JVP_VJP_NORM_BOUND, f"Full-trunk Ref JVP vs Prod VJP FAIL ({label}): {errs}"
        assert max(val_ref_diffs) <= 1e-4
        return float(val_prod), g_prod, {
            "grad_l2_norm": g_norm,
            "max_jvp_vjp_norm_err": max_err,
            "per_dir_jvp_vjp_norm_errs": errs,
            "max_primal_diff": max(val_ref_diffs),
        }

    # 1. R=0 (remat=True)
    val_r0, g_r0, rec_r0 = _compare_prod_vjp_vs_ref_jvp(
        adapter_fp32, ref_adapter_remat, "R0", recycles=0
    )
    # 2. R=1 full (remat=True)
    val_r1_full, g_r1_full, rec_r1_full = _compare_prod_vjp_vs_ref_jvp(
        adapter_fp32, ref_adapter_remat, "R1_full", recycles=1, recycle_grad_mode="full"
    )
    # 3. R=1 full (remat=False) + remat=True vs remat=False check
    val_r1_noremat, g_r1_noremat, rec_r1_noremat = _compare_prod_vjp_vs_ref_jvp(
        prod_adapter_noremat, ref_adapter_noremat, "R1_full_noremat", recycles=1, recycle_grad_mode="full"
    )
    remat_fwd_diff = abs(val_r1_full - val_r1_noremat)
    remat_grad_rel = float(jnp.linalg.norm(g_r1_full - g_r1_noremat) / (jnp.linalg.norm(g_r1_noremat) + 1e-12))
    assert remat_fwd_diff <= T4_REMAT_NORM_BOUND
    assert remat_grad_rel <= T4_REMAT_NORM_BOUND

    # Release large remat=False compiled CUBINs/executables before tracing remaining full-trunk JVP graphs.
    del prod_adapter_noremat, ref_adapter_noremat, g_r1_noremat
    gc.collect()
    jax.clear_caches()

    # 4. R=1 last_only: full-trunk ref JVP vs prod VJP AND independent frozen-prev Haiku module (name='diffuser')!
    val_r1_last, g_r1_last, rec_r1_last = _compare_prod_vjp_vs_ref_jvp(
        adapter_fp32, ref_adapter_remat, "R1_last_only", recycles=1, recycle_grad_mode="last_only"
    )
    assert abs(val_r1_full - val_r1_last) <= 1e-4
    rel_diff_full_vs_last = float(jnp.linalg.norm(g_r1_full - g_r1_last) / (jnp.linalg.norm(g_r1_full) + 1e-12))
    assert rel_diff_full_vs_last > 1e-3

    # Independent 2-stage frozen-prev module wrapped in hk.Module(name='diffuser') using unmodified params!
    class _Iter0Module(hk.Module):
        def __init__(self, name: str = "diffuser"):
            super().__init__(name=name)

        def __call__(self, diff_in, aux_in, atoms_in, id_in):
            key_e = hk.next_rng_key()
            b_shim = af3_adapter._build_trunk_batch_shim(aux_in, atoms_in, id_in)
            with af3_adapter.af3_utils.bfloat16_context():
                seq_tf = jnp.concatenate([diff_in.aatype_feat, diff_in.profile, aux_in.deletion_mean[..., None]], axis=-1)
                enc = atom_cross_attention.atom_cross_att_encoder(
                    token_atoms_act=None, trunk_single_cond=None, trunk_pair_cond=None,
                    config=evo_cfg.per_atom_conditioning, global_config=global_cfg,
                    batch=b_shim, name="evoformer_conditioning",  # type: ignore[arg-type]
                )
                tf = jnp.concatenate([seq_tf, enc.token_act], axis=-1)
            evo = af3_adapter._DifferentiableEvoformer(
                evo_cfg, global_cfg, msa_query_grad=True, remat_pairformer=True, name="evoformer"
            )
            tb = int(diff_in.aatype_feat.shape[0])
            init_p = {
                "pair": jnp.zeros((tb, tb, evo_cfg.pair_channel), dtype=jnp.float32),
                "single": jnp.zeros((tb, evo_cfg.seq_channel), dtype=jnp.float32),
                "target_feat": tf,
            }
            key_n, sub0 = jax.random.split(key_e)
            emb0 = evo(b_shim, aux_in, diff_in.msa_query_seq_32, init_p, tf, sub0)
            return {
                "pair": emb0["pair"].astype(jnp.float32),
                "single": emb0["single"].astype(jnp.float32),
                "target_feat": emb0["target_feat"],
            }, key_n

    class _Iter1FrozenPrevModule(hk.Module):
        def __init__(self, name: str = "diffuser"):
            super().__init__(name=name)

        def __call__(self, diff_in, aux_in, atoms_in, id_in, prev_fixed, key_i1):
            b_shim = af3_adapter._build_trunk_batch_shim(aux_in, atoms_in, id_in)
            with af3_adapter.af3_utils.bfloat16_context():
                seq_tf = jnp.concatenate([diff_in.aatype_feat, diff_in.profile, aux_in.deletion_mean[..., None]], axis=-1)
                enc = atom_cross_attention.atom_cross_att_encoder(
                    token_atoms_act=None, trunk_single_cond=None, trunk_pair_cond=None,
                    config=evo_cfg.per_atom_conditioning, global_config=global_cfg,
                    batch=b_shim, name="evoformer_conditioning",  # type: ignore[arg-type]
                )
                tf = jnp.concatenate([seq_tf, enc.token_act], axis=-1)
            evo = af3_adapter._DifferentiableEvoformer(
                evo_cfg, global_cfg, msa_query_grad=True, remat_pairformer=True, name="evoformer"
            )
            _, sub1 = jax.random.split(key_i1)
            emb1 = evo(b_shim, aux_in, diff_in.msa_query_seq_32, prev_fixed, tf, sub1)
            emb1_fp32 = {
                "pair": emb1["pair"].astype(jnp.float32),
                "single": emb1["single"].astype(jnp.float32),
                "target_feat": emb1["target_feat"],
            }
            dg = distogram_head.DistogramHead(disto_cfg, global_cfg, name="distogram_head")(
                b_shim, emb1_fp32, return_distogram=True  # type: ignore[arg-type]
            )
            t = base_feats.num_tokens
            lg = dg["distogram"][:t, :t, :].astype(jnp.float32)
            pr = jax.nn.softmax(lg, axis=-1)
            cp = dg["contact_probs"][:t, :t].astype(jnp.float32)
            return lg, pr, cp

    iter0_t = hk.transform(lambda d, a, at, i: _Iter0Module(name="diffuser")(d, a, at, i))
    iter1_t = hk.transform(lambda d, a, at, i, pf, k1: _Iter1FrozenPrevModule(name="diffuser")(d, a, at, i, pf, k1))
    diff0, _, _ = pytree.pack_step_features(feats_check)
    with _ref_direct_tokamax_scope():
        with jax.default_matmul_precision("highest"):
            prev_fixed, key_i1 = jax.jit(iter0_t.apply)(
                adapter_fp32.loaded_params.params, rng_key, diff0, aux0, atoms0, id0
            )
        prev_fixed = jax.lax.stop_gradient(prev_fixed)

        def _frozen_iter1_loss(theta: jax.Array) -> jax.Array:
            p = jax.nn.softmax(theta, axis=-1)
            fs = _inject_differentiable_chain_a(
                base_feats, p, editable_len=editable_len,
                homolog_profile_counts_31=hom_counts, unpaired_depth=depths,
            )
            d, a, _ = pytree.pack_step_features(fs)
            with jax.default_matmul_precision("highest"):
                lg, pr, cp = iter1_t.apply(
                    adapter_fp32.loaded_params.params, rng_key, d, a, atoms0, id0, prev_fixed, key_i1
                )
            return _r2_jax_projection("sparse_logits_contrast", lg, pr, cp, theta)

        val_froz_jvp, dv_froz_jvp = jax.jvp(_frozen_iter1_loss, (theta0,), (jnp.asarray(v_dirs[0]),))
        val_froz_vjp, g_froz_vjp = jax.value_and_grad(_frozen_iter1_loss)(theta0)

    frozen_prev_fwd_diff = abs(val_r1_last - float(val_froz_jvp))
    frozen_prev_vjp_rel = float(jnp.linalg.norm(g_r1_last - g_froz_vjp) / (jnp.linalg.norm(g_froz_vjp) + 1e-12))
    frozen_prev_jvp_err = _norm_normalized_error(
        float(jnp.sum(g_r1_last * jnp.asarray(v_dirs[0]))),
        float(dv_froz_jvp),
        float(jnp.linalg.norm(g_r1_last)),
        1.0,
    )
    assert frozen_prev_fwd_diff <= 1e-4
    assert frozen_prev_vjp_rel <= 1e-4
    assert frozen_prev_jvp_err <= T4_JVP_VJP_NORM_BOUND

    del iter0_t, iter1_t, prev_fixed, g_froz_vjp
    gc.collect()
    jax.clear_caches()

    out_last_meta = adapter_fp32.forward(
        base_feats, atom_map, identity, recycles=1, rng_key=rng_key, recycle_grad_mode="last_only"
    )
    assert out_last_meta.diff_declaration.diff_kind == "detached"
    assert "recycle_prev" in out_last_meta.diff_declaration.detached_branches

    # 5. msa_query_grad=False & profile_grad=False switches vs full-trunk reference JVP!
    _, g_no_msaq, rec_no_msaq = _compare_prod_vjp_vs_ref_jvp(
        adapter_fp32, ref_adapter_remat, "R0_no_msaq", recycles=0, msa_query_grad=False, profile_grad=True
    )
    _, g_no_prof, rec_no_prof = _compare_prod_vjp_vs_ref_jvp(
        adapter_fp32, ref_adapter_remat, "R0_no_prof", recycles=0, msa_query_grad=True, profile_grad=False
    )
    diff_msaq = float(jnp.linalg.norm(g_r0 - g_no_msaq) / (jnp.linalg.norm(g_r0) + 1e-12))
    diff_prof = float(jnp.linalg.norm(g_r0 - g_no_prof) / (jnp.linalg.norm(g_r0) + 1e-12))
    assert diff_msaq > 1e-3 and diff_prof > 1e-3

    # Channel-level exact 0.0 when msa_query_grad=False + direct Loss(vars) preserved under model stop
    def _direct_feat_loss(msa_q_32: jax.Array) -> jax.Array:
        f_off = StateStepFeatures(**{**base_feats.__dict__, "msa_query_seq_32": msa_q_32, "msa_query_grad": False})
        o = adapter_fp32.forward(f_off, atom_map, identity, recycles=0, rng_key=rng_key)
        return _r2_jax_projection(
            "sparse_logits_contrast", o.distogram.logits, o.distogram.probs, o.distogram.contact_probs, theta0
        )

    assert float(jnp.max(jnp.abs(jax.grad(_direct_feat_loss)(base_feats.msa_query_seq_32)))) == 0.0

    def _detached_model_plus_direct(theta: jax.Array) -> jax.Array:
        p_stop = jax.lax.stop_gradient(jax.nn.softmax(theta, axis=-1))
        fs = _inject_differentiable_chain_a(
            StateStepFeatures(**{**base_feats.__dict__, "msa_query_grad": False}),
            p_stop, editable_len=editable_len, homolog_profile_counts_31=hom_counts,
            unpaired_depth=depths, profile_grad=False,
        )
        o = adapter_fp32.forward(fs, atom_map, identity, recycles=0, rng_key=rng_key)
        return _r2_jax_projection(
            "complete_sum", o.distogram.logits, o.distogram.probs, o.distogram.contact_probs, theta, direct_weight=0.5
        )

    g_dir_only = jax.grad(_detached_model_plus_direct)(theta0)
    assert float(jnp.max(jnp.abs(g_dir_only - theta0))) <= 1e-6

    t4a_summary = {
        "stage": "T4a_r2_full_trunk_jvp_reference",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "device": str(jax.devices()[0]),
        "source_sha256": _source_digests(),
        "reference_implementation": "direct_tokamax_base_dot_product_attention_fwd_only_preserving_constant_atom_encoder_glu",
        "reference_scope": "fp32_verification_constant_glu_only_local_xla_glu_diagnostic_not_same_kernel_oracle",
        "thresholds": {
            "local_op_parity_max_abs": T4_LOCAL_OP_PARITY_MAX_ABS,
            "full_trunk_ref_logits_max_abs": T3_LOGITS_MAX_ABS,
            "full_trunk_ref_probs_max_abs": T3_PROBS_MAX_ABS,
            "full_trunk_ref_contact_max_abs": T3_CONTACT_MAX_ABS,
            "jvp_vjp_norm_bound": T4_JVP_VJP_NORM_BOUND,
            "remat_norm_bound": T4_REMAT_NORM_BOUND,
        },
        "local_op_parity": {
            "attention_fwd_max_abs": att_fwd_err,
            "attention_vjp_max_abs": max(att_vjp_errs),
            "attention_jvp_vjp_rel_err": att_jvp_vjp_err,
            "attention_fully_masked_row_finite": True,
            "glu_parity": glu_parity_records,
            "atom_cross_att_encoder_ref_vs_prod_max_abs": atom_enc_ref_vs_prod,
            "atom_cross_att_encoder_design_var_isolation": "structural_input_exclusion_aux_atoms_id_only_distinct_jit_traces",
        },
        "full_trunk_ref_forward_parity": ref_fwd_parity,
        "production_tokamax_jvp_typeerror_confirmed": True,
        "production_tokamax_uncontaminated_after_ref": bool(
            tokamax.dot_product_attention is _ORIG_TOKAMAX_DPA
            and tokamax.gated_linear_unit is _ORIG_TOKAMAX_GLU
        ),
        "full_trunk_ref_jvp_vs_prod_vjp": {
            "R0": rec_r0,
            "R1_full": rec_r1_full,
            "R1_full_noremat": rec_r1_noremat,
            "R1_last_only": rec_r1_last,
            "R0_no_msaq": rec_no_msaq,
            "R0_no_prof": rec_no_prof,
        },
        "remat_true_vs_false": {
            "fwd_abs_diff": remat_fwd_diff,
            "grad_rel_l2_diff": remat_grad_rel,
        },
        "last_only_frozen_prev_verification": {
            "r1_full_vs_last_grad_rel_diff": rel_diff_full_vs_last,
            "frozen_prev_fwd_abs_diff": frozen_prev_fwd_diff,
            "frozen_prev_vjp_rel_diff": frozen_prev_vjp_rel,
            "frozen_prev_jvp_norm_err": frozen_prev_jvp_err,
        },
        "channel_isolation": {
            "msa_query_channel_grad_rel_contribution": diff_msaq,
            "profile_channel_grad_rel_contribution": diff_prof,
            "msa_query_stop_grad_exact_zero": True,
            "direct_var_grad_preserved_under_model_stop": True,
        },
        "status": "T4A_PASS",
    }
    _write_evidence_json("t4a_jvp_reference_r2.json", t4a_summary)


# ---------------------------------------------------------------------------
# T4b: Real 2-State Nonlinear Multistate Joint vs Two-Pass (+aux) & STE Chain
# ---------------------------------------------------------------------------

def test_t4b_multistate_joint_vs_twopass_with_aux_and_ste_proxy(
    batches: dict[str, dict[str, Any]],
    adapter_fp32: af3_adapter.AF3Adapter,
) -> None:
    """Verify real 2-state Joint==Two-Pass (incl. aux_outputs, r1a #3) and custom_jvp STE chain."""
    b_s1 = batches["heterodimer_2lig_msa_tpl"]
    b_s2 = batches["monomer_L8"]
    ed_len = 6
    f_s1_base, a_s1, id_s1 = _batch_to_adapter_inputs(
        b_s1, state_id="bound", editable_token_indices=tuple(range(ed_len)), query_row_indices=(0,)
    )
    f_s2_base, a_s2, id_s2 = _batch_to_adapter_inputs(
        b_s2, state_id="unbound", editable_token_indices=tuple(range(ed_len)), query_row_indices=(0, 1)
    )
    hom_s1, depth_s1 = _extract_chain_a_homolog_counts(b_s1, ed_len, depth=3.0)
    hom_s2 = jnp.zeros((ed_len, 31), dtype=jnp.float32)
    depth_s2 = jnp.ones((ed_len,), dtype=jnp.float32)

    key_s1 = jax.random.PRNGKey(301)
    key_s2 = jax.random.PRNGKey(302)
    rng_np = np.random.default_rng(31)
    theta0 = jnp.asarray(rng_np.standard_normal((ed_len, 20)).astype(np.float32) * 0.5)

    def _build_feats_pair(theta: jax.Array):
        p = jax.nn.softmax(theta, axis=-1)
        b_s1_seq = p
        b_s2_seq = p[jnp.array([0, 0, 2, 3, 4, 5], dtype=jnp.int32)]
        fs1 = _inject_differentiable_chain_a(
            f_s1_base, b_s1_seq, editable_len=ed_len, homolog_profile_counts_31=hom_s1, unpaired_depth=depth_s1
        )
        fs2 = _inject_differentiable_chain_a(
            f_s2_base, b_s2_seq, editable_len=ed_len, homolog_profile_counts_31=hom_s2, unpaired_depth=depth_s2
        )
        return p, b_s2_seq, fs1, fs2

    def _nonlinear_multistate_loss(out1_y, out2_y, theta, p_rep, b_s2_seq, nd1, m1, nd2, m2) -> jax.Array:
        o1 = pytree.unpack_forward_output(out1_y, nd1, m1)
        o2 = pytree.unpack_forward_output(out2_y, nd2, m2)
        l1 = _scalar_distogram_loss(o1.distogram.logits, o1.distogram.probs, o1.distogram.contact_probs)
        l2 = _scalar_distogram_loss(o2.distogram.logits, o2.distogram.probs, o2.distogram.contact_probs)
        l_cross = jax.nn.softplus(l1 - 0.8 * l2)
        l_aux = 0.02 * jnp.mean(o1.aux_outputs["pair"] ** 2) + 0.03 * jnp.mean(o2.aux_outputs["single"] ** 2)
        l_dir = 0.1 * jnp.sum(theta ** 2) + 0.05 * jnp.sum(p_rep ** 2) + 0.07 * jnp.sum(b_s2_seq ** 2)
        return (l_cross + l_aux + l_dir).astype(jnp.float32)

    def _joint_loss(theta: jax.Array) -> jax.Array:
        p, b_s2_seq, fs1, fs2 = _build_feats_pair(theta)
        o1 = adapter_fp32.forward(fs1, a_s1, id_s1, recycles=0, rng_key=key_s1, return_aux_embeddings=True)
        o2 = adapter_fp32.forward(fs2, a_s2, id_s2, recycles=0, rng_key=key_s2, return_aux_embeddings=True)
        y1, nd1, m1 = pytree.pack_forward_output(o1)
        y2, nd2, m2 = pytree.pack_forward_output(o2)
        return _nonlinear_multistate_loss(y1, y2, theta, p, b_s2_seq, nd1, m1, nd2, m2)

    loss_joint, grad_joint = jax.value_and_grad(_joint_loss)(theta0)

    def _prep_diffs(theta: jax.Array):
        p, b_s2_seq, fs1, fs2 = _build_feats_pair(theta)
        d1, aux1, fm1 = pytree.pack_step_features(fs1)
        d2, aux2, fm2 = pytree.pack_step_features(fs2)
        return (p, b_s2_seq, d1, d2), (aux1, fm1, aux2, fm2)

    (p0, b2_0, d1_0, d2_0), (aux1, fm1, aux2, fm2) = _prep_diffs(theta0)
    _, prep_vjp = jax.vjp(lambda th: _prep_diffs(th)[0], theta0)

    o1_p1 = adapter_fp32.forward(
        pytree.unpack_step_features(d1_0, aux1, fm1), a_s1, id_s1, recycles=0, rng_key=key_s1, return_aux_embeddings=True
    )
    o2_p1 = adapter_fp32.forward(
        pytree.unpack_step_features(d2_0, aux2, fm2), a_s2, id_s2, recycles=0, rng_key=key_s2, return_aux_embeddings=True
    )
    y1_0, nd1, m1 = pytree.pack_forward_output(o1_p1)
    y2_0, nd2, m2 = pytree.pack_forward_output(o2_p1)
    assert len(y1_0.aux_diff) == 2 and len(y2_0.aux_diff) == 2

    loss_tp, loss_vjp = jax.vjp(
        lambda y1, y2, th, p, b2: _nonlinear_multistate_loss(y1, y2, th, p, b2, nd1, m1, nd2, m2),
        y1_0, y2_0, theta0, p0, b2_0,
    )
    cot_y1, cot_y2, g_theta_dir, g_p_dir, g_b2_dir = loss_vjp(jnp.ones_like(loss_tp))

    _, vjp_s1 = jax.vjp(
        lambda d1: pytree.pack_forward_output(
            adapter_fp32.forward(
                pytree.unpack_step_features(d1, aux1, fm1),
                a_s1, id_s1, recycles=0, rng_key=key_s1, return_aux_embeddings=True,
            )
        )[0],
        d1_0,
    )
    (cot_d1,) = vjp_s1(cot_y1)
    _, vjp_s2 = jax.vjp(
        lambda d2: pytree.pack_forward_output(
            adapter_fp32.forward(
                pytree.unpack_step_features(d2, aux2, fm2),
                a_s2, id_s2, recycles=0, rng_key=key_s2, return_aux_embeddings=True,
            )
        )[0],
        d2_0,
    )
    (cot_d2,) = vjp_s2(cot_y2)
    (g_from_prep,) = prep_vjp((g_p_dir, g_b2_dir, cot_d1, cot_d2))
    grad_twopass = g_from_prep + g_theta_dir

    tp_err = float(jnp.linalg.norm(grad_joint - grad_twopass) / (jnp.linalg.norm(grad_joint) + 1e-12))
    assert abs(float(loss_joint) - float(loss_tp)) <= 1e-6
    assert tp_err <= T4_TWOPASS_NORM_BOUND

    cot_y1_na = pytree.ForwardOutputNumeric(
        logits=cot_y1.logits, probs=cot_y1.probs, contact_probs=cot_y1.contact_probs,
        aux_diff=tuple(jnp.zeros_like(a) for a in cot_y1.aux_diff),
    )
    cot_y2_na = pytree.ForwardOutputNumeric(
        logits=cot_y2.logits, probs=cot_y2.probs, contact_probs=cot_y2.contact_probs,
        aux_diff=tuple(jnp.zeros_like(a) for a in cot_y2.aux_diff),
    )
    (cot_d1_na,) = vjp_s1(cot_y1_na)
    (cot_d2_na,) = vjp_s2(cot_y2_na)
    (g_na,) = prep_vjp((g_p_dir, g_b2_dir, cot_d1_na, cot_d2_na))
    dropped_aux_err = float(jnp.linalg.norm(grad_joint - (g_na + g_theta_dir)) / (jnp.linalg.norm(grad_joint) + 1e-12))
    assert dropped_aux_err > 1e-3

    # Independent custom_jvp STE proxy chain (all 3 channels from same hard candidate)
    hard_ids = jnp.asarray(b_s1["aatype"][:ed_len], dtype=jnp.int32)
    theta_ste = jax.nn.one_hot(hard_ids, 20, dtype=jnp.float32) * 1.2 + theta0 * 0.2
    assert bool(jnp.all(jnp.argmax(theta_ste, axis=-1) == hard_ids))

    ste_val = _ste_one_hot_softmax(theta_ste, hard_ids)
    exact_oh = jax.nn.one_hot(hard_ids, 20, dtype=jnp.float32)
    assert float(jnp.max(jnp.abs(ste_val - exact_oh))) == 0.0

    f_hard_ste = _inject_differentiable_chain_a(
        f_s1_base, ste_val, editable_len=ed_len, homolog_profile_counts_31=hom_s1, unpaired_depth=depth_s1
    )
    o_ste = adapter_fp32.forward(f_hard_ste, a_s1, id_s1, recycles=0, rng_key=key_s1)
    o_hard = adapter_fp32.forward(f_s1_base, a_s1, id_s1, recycles=0, rng_key=key_s1)
    ste_fwd_logits_err = float(jnp.max(jnp.abs(o_ste.distogram.logits - o_hard.distogram.logits)))
    assert ste_fwd_logits_err <= T3_LOGITS_MAX_ABS

    def _ste_total_loss(theta: jax.Array) -> jax.Array:
        h = _ste_one_hot_softmax(theta, hard_ids)
        fs = _inject_differentiable_chain_a(
            f_s1_base, h, editable_len=ed_len, homolog_profile_counts_31=hom_s1, unpaired_depth=depth_s1
        )
        o = adapter_fp32.forward(fs, a_s1, id_s1, recycles=0, rng_key=key_s1)
        return _scalar_distogram_loss(o.distogram.logits, o.distogram.probs, o.distogram.contact_probs) + 0.2 * jnp.sum(theta ** 2)

    g_ste_e2e = jax.grad(_ste_total_loss)(theta_ste)

    def _model_from_seq(seq_20: jax.Array) -> jax.Array:
        fs = _inject_differentiable_chain_a(
            f_s1_base, seq_20, editable_len=ed_len, homolog_profile_counts_31=hom_s1, unpaired_depth=depth_s1
        )
        o = adapter_fp32.forward(fs, a_s1, id_s1, recycles=0, rng_key=key_s1)
        return _scalar_distogram_loss(o.distogram.logits, o.distogram.probs, o.distogram.contact_probs)

    g_model_at_oh = jax.grad(_model_from_seq)(exact_oh)
    _, softmax_vjp = jax.vjp(lambda th: jax.nn.softmax(th, axis=-1), theta_ste)
    (g_manual_model,) = softmax_vjp(g_model_at_oh)
    g_manual_total = g_manual_model + 0.4 * theta_ste
    ste_chain_err = float(jnp.linalg.norm(g_ste_e2e - g_manual_total) / (jnp.linalg.norm(g_manual_total) + 1e-12))
    assert ste_chain_err <= T4_STE_NORM_BOUND

    def _ste_none_loss(theta: jax.Array) -> jax.Array:
        h_stop = jax.lax.stop_gradient(jax.nn.one_hot(hard_ids, 20, dtype=theta.dtype))
        fs = _inject_differentiable_chain_a(
            f_s1_base, h_stop, editable_len=ed_len, homolog_profile_counts_31=hom_s1, unpaired_depth=depth_s1
        )
        o = adapter_fp32.forward(fs, a_s1, id_s1, recycles=0, rng_key=key_s1)
        return _scalar_distogram_loss(o.distogram.logits, o.distogram.probs, o.distogram.contact_probs) + 0.2 * jnp.sum(theta ** 2)

    g_ste_none = jax.grad(_ste_none_loss)(theta_ste)
    assert float(jnp.max(jnp.abs(g_ste_none - 0.4 * theta_ste))) <= 1e-6

    t4b_summary = {
        "stage": "T4b_r2_multistate_twopass_and_ste",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "device": str(jax.devices()[0]),
        "source_sha256": _source_digests(),
        "thresholds": {
            "twopass_norm_bound": T4_TWOPASS_NORM_BOUND,
            "ste_norm_bound": T4_STE_NORM_BOUND,
        },
        "twopass_vs_joint_grad_rel_err": float(tp_err),
        "twopass_dropped_aux_negative_ctrl_err": float(dropped_aux_err),
        "ste_forward_input_residual": 0.0,
        "ste_forward_logits_max_abs_vs_hard": float(ste_fwd_logits_err),
        "ste_proxy_chain_rel_err": float(ste_chain_err),
        "ste_none_direct_grad_max_abs_err": float(jnp.max(jnp.abs(g_ste_none - 0.4 * theta_ste))),
        "status": "T4B_PASS",
    }
    _write_evidence_json("t4b_multistate_ste_r2.json", t4b_summary)


# ---------------------------------------------------------------------------
# T4c (r3): Frozen Pure-Forward 12-Cal / 12-Holdout (72-dir) FD Verification
# ---------------------------------------------------------------------------

def test_t4c_r3_fp32_fd_calibration_and_new_holdout(
    batches: dict[str, dict[str, Any]],
    adapter_fp32: af3_adapter.AF3Adapter,
) -> None:
    """Formal r3 pure-forward Calibration -> Freeze -> Independent 72-dir Holdout + 6 Neg Controls."""
    try:
        from tests import t4c_r3_protocol as _t4c_r3
    except ImportError:
        import importlib.util as _ilu
        import sys as _sys

        _r3_path = Path(__file__).resolve().parents[1] / "t4c_r3_protocol.py"
        _spec = _ilu.spec_from_file_location("_t4c_r3_protocol", _r3_path)
        assert _spec is not None and _spec.loader is not None
        _t4c_r3 = _ilu.module_from_spec(_spec)
        _sys.modules[_spec.name] = _t4c_r3
        _spec.loader.exec_module(_t4c_r3)

    assert tokamax.dot_product_attention is _ORIG_TOKAMAX_DPA
    assert tokamax.gated_linear_unit is _ORIG_TOKAMAX_GLU

    b = batches["heterodimer_2lig_msa_tpl"]
    ed_len = 6
    base_feats, atom_map, identity = _batch_to_adapter_inputs(
        b,
        state_id="t4c_r3_complex",
        editable_token_indices=tuple(range(ed_len)),
        query_row_indices=(0,),
        msa_query_grad=True,
        profile_grad=True,
    )
    hom_counts, depths = _extract_chain_a_homolog_counts(b, ed_len, depth=3.0)

    rng_th = np.random.default_rng(_t4c_r3.T4C_R3_SEED_THETA)
    theta0_np = (rng_th.standard_normal((ed_len, 20)) * 0.5).astype(np.float32)
    theta0 = jnp.asarray(theta0_np)
    # Single fixed model rng_key shared across calibration AND holdout (same deterministic function!)
    key_model = jax.random.PRNGKey(_t4c_r3.T4C_R3_SEED_MODEL_KEY)

    # 0. Validate direct-variable term analytically BEFORE combining into complete_sum
    g_direct_ad = jax.grad(lambda th: _t4c_r3.T4C_R3_DIRECT_WEIGHT * jnp.sum(th * th))(theta0)
    g_direct_exact = (2.0 * _t4c_r3.T4C_R3_DIRECT_WEIGHT) * theta0
    direct_analytic_err = float(jnp.max(jnp.abs(g_direct_ad - g_direct_exact)))
    assert direct_analytic_err <= 1e-6

    def _eval_model_arrays_f32(
        theta_arr: jax.Array,
        *,
        recycles: int,
        rng_key: jax.Array,
        duplicate_bind_first: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = jax.nn.softmax(theta_arr, axis=-1)
        seq_b = p[jnp.array([0, 0, 2, 3, 4, 5], dtype=jnp.int32)] if duplicate_bind_first else p
        fs = _inject_differentiable_chain_a(
            base_feats,
            seq_b,
            editable_len=ed_len,
            homolog_profile_counts_31=hom_counts,
            unpaired_depth=depths,
        )
        out = adapter_fp32.forward(
            fs, atom_map, identity, recycles=recycles, rng_key=rng_key, recycle_grad_mode="full"
        )
        lg, pr, cp = jax.device_get(
            (out.distogram.logits, out.distogram.probs, out.distogram.contact_probs)
        )
        return (
            np.asarray(lg, dtype=np.float32),
            np.asarray(pr, dtype=np.float32),
            np.asarray(cp, dtype=np.float32),
        )

    def _make_ad_fn(
        proj_name: str,
        *,
        recycles: int,
        rng_key: jax.Array,
        profile_grad: bool = True,
        direct_weight: float = _t4c_r3.T4C_R3_DIRECT_WEIGHT,
        duplicate_bind_first: bool = False,
    ):
        def _f(theta: jax.Array) -> jax.Array:
            p = jax.nn.softmax(theta, axis=-1)
            seq_b = p[jnp.array([0, 0, 2, 3, 4, 5], dtype=jnp.int32)] if duplicate_bind_first else p
            fs = _inject_differentiable_chain_a(
                base_feats,
                seq_b,
                editable_len=ed_len,
                homolog_profile_counts_31=hom_counts,
                unpaired_depth=depths,
                profile_grad=profile_grad,
            )
            out = adapter_fp32.forward(
                fs, atom_map, identity, recycles=recycles, rng_key=rng_key, recycle_grad_mode="full"
            )
            return _r2_jax_projection(
                proj_name,
                out.distogram.logits,
                out.distogram.probs,
                out.distogram.contact_probs,
                theta,
                direct_weight=direct_weight,
            )

        return _f

    # Pre-registered 12 calibration + 12 orthogonal holdout directions (main & matched duplicate-binding)
    v_cal = _t4c_r3.generate_orthonormal_directions(
        seed=_t4c_r3.T4C_R3_SEED_CAL,
        count=_t4c_r3.T4C_R3_NUM_CAL_DIRS,
        shape=(ed_len, 20),
    )
    v_holdout = _t4c_r3.generate_orthonormal_directions(
        seed=_t4c_r3.T4C_R3_SEED_HOLDOUT,
        count=_t4c_r3.T4C_R3_NUM_HOLDOUT_DIRS,
        shape=(ed_len, 20),
        exclude=v_cal,
    )
    main_ortho_diag = _t4c_r3.orthogonality_diagnostics(v_cal, v_holdout)
    assert main_ortho_diag["cal_gram_max_abs_err_vs_eye"] < 1e-5
    assert main_ortho_diag["holdout_gram_max_abs_err_vs_eye"] < 1e-5
    assert main_ortho_diag["cross_max_abs_dot"] < 1e-5

    v_dup_cal = _t4c_r3.generate_orthonormal_directions(
        seed=_t4c_r3.T4C_R3_SEED_DUP_CAL,
        count=_t4c_r3.T4C_R3_NUM_CAL_DIRS,
        shape=(ed_len, 20),
    )
    v_dup_holdout = _t4c_r3.generate_orthonormal_directions(
        seed=_t4c_r3.T4C_R3_SEED_DUP_HOLDOUT,
        count=_t4c_r3.T4C_R3_NUM_HOLDOUT_DIRS,
        shape=(ed_len, 20),
        exclude=v_dup_cal,
    )
    dup_ortho_diag = _t4c_r3.orthogonality_diagnostics(v_dup_cal, v_dup_holdout)
    assert dup_ortho_diag["cal_gram_max_abs_err_vs_eye"] < 1e-5
    assert dup_ortho_diag["holdout_gram_max_abs_err_vs_eye"] < 1e-5
    assert dup_ortho_diag["cross_max_abs_dot"] < 1e-5

    proj_names = ("sparse_logits_contrast", "prob_contact_projection", "complete_sum")
    modes = (("R0", 0), ("R1_full", 1))
    h_grid = _t4c_r3.T4C_R3_H_GRID

    source_digests = {
        **_source_digests(),
        "t4c_r3_protocol_py_sha256": _file_sha256(Path(_t4c_r3.__file__)),
    }
    endpoints_fp64: dict[str, np.ndarray] = {
        "theta0_f64": theta0_np.astype(np.float64),
        "v_cal_f64": v_cal.astype(np.float64),
        "v_holdout_f64": v_holdout.astype(np.float64),
        "v_dup_cal_f64": v_dup_cal.astype(np.float64),
        "v_dup_holdout_f64": v_dup_holdout.astype(np.float64),
    }
    ev_dir = _get_evidence_dir()

    def _archive_endpoints_npz(filename: str) -> dict[str, str]:
        if ev_dir is not None:
            return _t4c_r3.save_endpoints_fp64_npz(ev_dir / filename, endpoints_fp64)
        return {
            "file_path": "",
            "file_sha256": "",
            "arrays_fp64_sha256": _t4c_r3.compute_endpoints_fp64_digest(endpoints_fp64),
        }

    # ---------------- Phase 1: Pure-Forward Calibration & Freeze (ZERO AD calls!) ----------------
    cal_endpoints_saved = False
    cal_endpoints_archive_info: dict[str, str] = {}
    try:
        cal_geoms = {
            h: _t4c_r3.build_fp32_perturbation_batch(theta0_np, v_cal, h) for h in h_grid
        }
        for h, gm in cal_geoms.items():
            endpoints_fp64[f"main_cal_h{h}_plus_f64"] = gm.th_plus_f64
            endpoints_fp64[f"main_cal_h{h}_minus_f64"] = gm.th_minus_f64

        cal_by_mode: dict[str, Any] = {}
        frozen_cals: dict[tuple[str, str], _t4c_r3.CalibrationR3Result] = {}

        for mode_label, recycles in modes:
            lg0, pr0, cp0 = _eval_model_arrays_f32(theta0, recycles=recycles, rng_key=key_model)
            f0_by_proj = {
                pn: _r2_host_fp64_projection(
                    pn, lg0, pr0, cp0, theta0_np, direct_weight=_t4c_r3.T4C_R3_DIRECT_WEIGHT
                )
                for pn in proj_names
            }
            fd_grid: dict[str, dict[float, np.ndarray]] = {pn: {} for pn in proj_names}
            for h in h_grid:
                gm = cal_geoms[h]
                fp_by_proj = {pn: np.full((gm.count,), np.nan, dtype=np.float64) for pn in proj_names}
                fm_by_proj = {pn: np.full((gm.count,), np.nan, dtype=np.float64) for pn in proj_names}
                for pn in proj_names:
                    endpoints_fp64[f"main_cal_{mode_label}_{pn}_h{h}_f_plus_f64"] = fp_by_proj[pn]
                    endpoints_fp64[f"main_cal_{mode_label}_{pn}_h{h}_f_minus_f64"] = fm_by_proj[pn]
                for idx in range(gm.count):
                    th_p = gm.th_plus_f32[idx]
                    th_m = gm.th_minus_f32[idx]
                    ap = _eval_model_arrays_f32(jnp.asarray(th_p), recycles=recycles, rng_key=key_model)
                    am = _eval_model_arrays_f32(jnp.asarray(th_m), recycles=recycles, rng_key=key_model)
                    for pn in proj_names:
                        fp_by_proj[pn][idx] = _r2_host_fp64_projection(
                            pn, *ap, th_p, direct_weight=_t4c_r3.T4C_R3_DIRECT_WEIGHT
                        )
                        fm_by_proj[pn][idx] = _r2_host_fp64_projection(
                            pn, *am, th_m, direct_weight=_t4c_r3.T4C_R3_DIRECT_WEIGHT
                        )
                for pn in proj_names:
                    fd_grid[pn][h] = _t4c_r3.central_fd_from_evaluations(
                        fp_by_proj[pn], fm_by_proj[pn], gm
                    )

            mode_cal_record: dict[str, Any] = {}
            for pn in proj_names:
                cal_res = _t4c_r3.calibrate_r3_from_fd_grid(fd_grid[pn], cal_geoms)
                frozen_cals[(mode_label, pn)] = cal_res
                mode_cal_record[pn] = {
                    "f0_host_fp64": float(f0_by_proj[pn]),
                    **cal_res.to_dict(),
                }
            cal_by_mode[mode_label] = mode_cal_record

        # Matched-forward pure-forward calibration for duplicate-binding negative control (R0, sparse_logits_contrast)
        dup_cal_geoms = {
            h: _t4c_r3.build_fp32_perturbation_batch(theta0_np, v_dup_cal, h) for h in h_grid
        }
        for h, gm in dup_cal_geoms.items():
            endpoints_fp64[f"dup_cal_h{h}_plus_f64"] = gm.th_plus_f64
            endpoints_fp64[f"dup_cal_h{h}_minus_f64"] = gm.th_minus_f64

        dup_lg0, dup_pr0, dup_cp0 = _eval_model_arrays_f32(
            theta0, recycles=0, rng_key=key_model, duplicate_bind_first=True
        )
        dup_f0 = _r2_host_fp64_projection("sparse_logits_contrast", dup_lg0, dup_pr0, dup_cp0, theta0_np)
        dup_fd_grid: dict[float, np.ndarray] = {}
        for h in h_grid:
            gm = dup_cal_geoms[h]
            fp_arr = np.full((gm.count,), np.nan, dtype=np.float64)
            fm_arr = np.full((gm.count,), np.nan, dtype=np.float64)
            endpoints_fp64[f"dup_cal_sparse_logits_contrast_h{h}_f_plus_f64"] = fp_arr
            endpoints_fp64[f"dup_cal_sparse_logits_contrast_h{h}_f_minus_f64"] = fm_arr
            for idx in range(gm.count):
                th_p = gm.th_plus_f32[idx]
                th_m = gm.th_minus_f32[idx]
                ap = _eval_model_arrays_f32(
                    jnp.asarray(th_p), recycles=0, rng_key=key_model, duplicate_bind_first=True
                )
                am = _eval_model_arrays_f32(
                    jnp.asarray(th_m), recycles=0, rng_key=key_model, duplicate_bind_first=True
                )
                fp_arr[idx] = _r2_host_fp64_projection("sparse_logits_contrast", *ap, th_p)
                fm_arr[idx] = _r2_host_fp64_projection("sparse_logits_contrast", *am, th_m)
            dup_fd_grid[h] = _t4c_r3.central_fd_from_evaluations(fp_arr, fm_arr, gm)
        dup_cal_res = _t4c_r3.calibrate_r3_from_fd_grid(dup_fd_grid, dup_cal_geoms)

        cal_endpoints_archive_info = _archive_endpoints_npz(
            "t4_af3_adapter_grad_calibration_endpoints_r3.npz"
        )
        cal_endpoints_saved = True
        cal_endpoints_digest = cal_endpoints_archive_info["arrays_fp64_sha256"]
    finally:
        if not cal_endpoints_saved and ev_dir is not None:
            partial_cal_info = _archive_endpoints_npz(
                "t4_af3_adapter_grad_calibration_partial_endpoints_r3.npz"
            )
            _write_evidence_json(
                "t4_af3_adapter_grad_calibration_partial_r3.json",
                {
                    "stage": "T4c_r3_calibration_partial",
                    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "host": socket.gethostname(),
                    "device": str(jax.devices()[0]),
                    "source_sha256": source_digests,
                    "protocol_version": _t4c_r3.T4C_R3_PROTOCOL_VERSION,
                    "partial_endpoints_fp64_archive": partial_cal_info,
                    "status": "ABORTED_IN_PHASE1",
                },
            )
    cal_artifact: dict[str, Any] = {
        "stage": "T4c_r3_calibration_frozen",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "device": str(jax.devices()[0]),
        "source_sha256": source_digests,
        "protocol_version": _t4c_r3.T4C_R3_PROTOCOL_VERSION,
        "fixture": "heterodimer_2lig_msa_tpl",
        "msa_sampling": adapter_fp32.msa_sampling,
        "precision_policy": PrecisionPolicy.fp32_verification().policy_digest,
        "weights_digest": adapter_fp32.loaded_params.weights_digest,
        "model_digest": adapter_fp32.loaded_params.model_digest,
        "seeds": {
            "seed_theta_r3": _t4c_r3.T4C_R3_SEED_THETA,
            "seed_model_key_r3": _t4c_r3.T4C_R3_SEED_MODEL_KEY,
            "seed_cal_r3": _t4c_r3.T4C_R3_SEED_CAL,
            "seed_holdout_r3": _t4c_r3.T4C_R3_SEED_HOLDOUT,
            "seed_dup_cal_r3": _t4c_r3.T4C_R3_SEED_DUP_CAL,
            "seed_dup_holdout_r3": _t4c_r3.T4C_R3_SEED_DUP_HOLDOUT,
        },
        "num_cal_dirs": _t4c_r3.T4C_R3_NUM_CAL_DIRS,
        "num_holdout_dirs": _t4c_r3.T4C_R3_NUM_HOLDOUT_DIRS,
        "h_grid": list(h_grid),
        "safety_factor": float(_t4c_r3.T4C_R3_SAFETY_FACTOR),
        "ceiling": float(_t4c_r3.T4C_R3_CEILING),
        "main_orthogonality": main_ortho_diag,
        "dup_orthogonality": dup_ortho_diag,
        "direct_var_analytic_max_abs_err": float(direct_analytic_err),
        "calibration_endpoints_fp64_sha256": cal_endpoints_digest,
        "calibration_endpoints_fp64_archive": cal_endpoints_archive_info,
        "calibration_by_mode": cal_by_mode,
        "duplicate_binding_matched_calibration": {
            "mode": "R0",
            "projection": "sparse_logits_contrast",
            "duplicate_bind_first": True,
            "f0_host_fp64": float(dup_f0),
            **dup_cal_res.to_dict(),
        },
        "status": "DIAGNOSTICS_WRITTEN",
    }
    _write_evidence_json("t4_af3_adapter_grad_calibration_r3.json", cal_artifact)

    # Enforce strict calibration freeze BEFORE any AD or holdout evaluation
    for (mode_label, pn), cal_res in frozen_cals.items():
        assert cal_res.calibration_valid, (
            f"BLOCKED: r3 calibration invalid on ({mode_label}, {pn}): {cal_res.failure_reasons}"
        )
    assert dup_cal_res.calibration_valid, (
        f"BLOCKED: r3 matched duplicate-binding calibration invalid: {dup_cal_res.failure_reasons}"
    )

    cal_artifact["status"] = "FROZEN_VALID"
    _write_evidence_json("t4_af3_adapter_grad_calibration_r3.json", cal_artifact)

    # ---------------- Phase 2: Independent 72-dir Holdout & All 6 Negative Controls ----------------
    heldout_by_mode: dict[str, Any] = {}
    ho_fd_cache: dict[tuple[str, str, float], np.ndarray] = {}
    ho_geom_cache: dict[tuple[str, float], _t4c_r3.FP32PerturbationBatch] = {}
    algebraic_neg_controls: dict[str, Any] = {}
    full_endpoints_saved = False
    try:
        for mode_label, recycles in modes:
            mode_ho: dict[str, Any] = {}
            mode_alg_nc: dict[str, Any] = {}
            unique_hs_set: set[float] = set()
            for pn in proj_names:
                cal_res = frozen_cals[(mode_label, pn)]
                assert cal_res.frozen_h_star is not None and cal_res.frozen_h_adj is not None
                unique_hs_set.add(cal_res.frozen_h_star)
                unique_hs_set.add(cal_res.frozen_h_adj)
            unique_hs = sorted(unique_hs_set, reverse=True)

            for h in unique_hs:
                gm = _t4c_r3.build_fp32_perturbation_batch(theta0_np, v_holdout, h)
                ho_geom_cache[(mode_label, h)] = gm
                endpoints_fp64[f"main_ho_{mode_label}_h{h}_plus_f64"] = gm.th_plus_f64
                endpoints_fp64[f"main_ho_{mode_label}_h{h}_minus_f64"] = gm.th_minus_f64
                fp_by_proj = {pn: np.full((gm.count,), np.nan, dtype=np.float64) for pn in proj_names}
                fm_by_proj = {pn: np.full((gm.count,), np.nan, dtype=np.float64) for pn in proj_names}
                for pn in proj_names:
                    endpoints_fp64[f"main_ho_{mode_label}_{pn}_h{h}_f_plus_f64"] = fp_by_proj[pn]
                    endpoints_fp64[f"main_ho_{mode_label}_{pn}_h{h}_f_minus_f64"] = fm_by_proj[pn]
                for idx in range(gm.count):
                    th_p = gm.th_plus_f32[idx]
                    th_m = gm.th_minus_f32[idx]
                    ap = _eval_model_arrays_f32(jnp.asarray(th_p), recycles=recycles, rng_key=key_model)
                    am = _eval_model_arrays_f32(jnp.asarray(th_m), recycles=recycles, rng_key=key_model)
                    for pn in proj_names:
                        fp_by_proj[pn][idx] = _r2_host_fp64_projection(
                            pn, *ap, th_p, direct_weight=_t4c_r3.T4C_R3_DIRECT_WEIGHT
                        )
                        fm_by_proj[pn][idx] = _r2_host_fp64_projection(
                            pn, *am, th_m, direct_weight=_t4c_r3.T4C_R3_DIRECT_WEIGHT
                        )
                for pn in proj_names:
                    ho_fd_cache[(mode_label, pn, h)] = _t4c_r3.central_fd_from_evaluations(
                        fp_by_proj[pn], fm_by_proj[pn], gm
                    )

            for pn in proj_names:
                cal_res = frozen_cals[(mode_label, pn)]
                assert cal_res.frozen_h_star is not None and cal_res.frozen_h_adj is not None
                val_ho, g_ho = jax.value_and_grad(
                    _make_ad_fn(pn, recycles=recycles, rng_key=key_model)
                )(theta0)
                g_ho_np = np.asarray(jax.device_get(g_ho), dtype=np.float64)
                assert bool(jnp.isfinite(val_ho))

                fd_star = ho_fd_cache[(mode_label, pn, cal_res.frozen_h_star)]
                fd_adj = ho_fd_cache[(mode_label, pn, cal_res.frozen_h_adj)]
                gm_star = ho_geom_cache[(mode_label, cal_res.frozen_h_star)]
                gm_adj = ho_geom_cache[(mode_label, cal_res.frozen_h_adj)]

                mode_ho[pn] = _t4c_r3.evaluate_r3_holdout(
                    cal_res, fd_star, fd_adj, gm_star, gm_adj, g_ho_np
                )
                mode_alg_nc[pn] = {
                    "zero_grad": _t4c_r3.evaluate_r3_negative_control(
                        f"zero_grad:{mode_label}:{pn}", cal_res, fd_star, gm_star, np.zeros_like(g_ho_np)
                    ),
                    "negated_grad": _t4c_r3.evaluate_r3_negative_control(
                        f"negated_grad:{mode_label}:{pn}", cal_res, fd_star, gm_star, -g_ho_np
                    ),
                    "double_grad": _t4c_r3.evaluate_r3_negative_control(
                        f"double_grad:{mode_label}:{pn}", cal_res, fd_star, gm_star, 2.0 * g_ho_np
                    ),
                }

            heldout_by_mode[mode_label] = mode_ho
            algebraic_neg_controls[mode_label] = mode_alg_nc

        # Domain negative controls on independent holdout using the exact same frozen r3 method
        cal_r0_logits = frozen_cals[("R0", "sparse_logits_contrast")]
        assert cal_r0_logits.frozen_h_star is not None
        g_bug_prof = np.asarray(
            jax.device_get(
                jax.grad(
                    _make_ad_fn(
                        "sparse_logits_contrast", recycles=0, rng_key=key_model, profile_grad=False
                    )
                )(theta0)
            ),
            dtype=np.float64,
        )
        nc_dropped_profile = _t4c_r3.evaluate_r3_negative_control(
            "dropped_profile_grad",
            cal_r0_logits,
            ho_fd_cache[("R0", "sparse_logits_contrast", cal_r0_logits.frozen_h_star)],
            ho_geom_cache[("R0", cal_r0_logits.frozen_h_star)],
            g_bug_prof,
        )

        cal_r0_comp = frozen_cals[("R0", "complete_sum")]
        assert cal_r0_comp.frozen_h_star is not None
        g_bug_direct = np.asarray(
            jax.device_get(
                jax.grad(
                    _make_ad_fn("complete_sum", recycles=0, rng_key=key_model, direct_weight=0.0)
                )(theta0)
            ),
            dtype=np.float64,
        )
        nc_dropped_direct = _t4c_r3.evaluate_r3_negative_control(
            "dropped_direct_var",
            cal_r0_comp,
            ho_fd_cache[("R0", "complete_sum", cal_r0_comp.frozen_h_star)],
            ho_geom_cache[("R0", cal_r0_comp.frozen_h_star)],
            g_bug_direct,
        )

        # Matched-forward duplicate-binding independent holdout (positive control + overwrite negative control)
        assert dup_cal_res.frozen_h_star is not None and dup_cal_res.frozen_h_adj is not None
        dup_ho_geoms: dict[float, _t4c_r3.FP32PerturbationBatch] = {}
        dup_ho_fds: dict[float, np.ndarray] = {}
        for h in (dup_cal_res.frozen_h_star, dup_cal_res.frozen_h_adj):
            gm = _t4c_r3.build_fp32_perturbation_batch(theta0_np, v_dup_holdout, h)
            dup_ho_geoms[h] = gm
            endpoints_fp64[f"dup_ho_h{h}_plus_f64"] = gm.th_plus_f64
            endpoints_fp64[f"dup_ho_h{h}_minus_f64"] = gm.th_minus_f64
            fp_arr = np.full((gm.count,), np.nan, dtype=np.float64)
            fm_arr = np.full((gm.count,), np.nan, dtype=np.float64)
            endpoints_fp64[f"dup_ho_sparse_logits_contrast_h{h}_f_plus_f64"] = fp_arr
            endpoints_fp64[f"dup_ho_sparse_logits_contrast_h{h}_f_minus_f64"] = fm_arr
            for idx in range(gm.count):
                th_p = gm.th_plus_f32[idx]
                th_m = gm.th_minus_f32[idx]
                ap = _eval_model_arrays_f32(
                    jnp.asarray(th_p), recycles=0, rng_key=key_model, duplicate_bind_first=True
                )
                am = _eval_model_arrays_f32(
                    jnp.asarray(th_m), recycles=0, rng_key=key_model, duplicate_bind_first=True
                )
                fp_arr[idx] = _r2_host_fp64_projection("sparse_logits_contrast", *ap, th_p)
                fm_arr[idx] = _r2_host_fp64_projection("sparse_logits_contrast", *am, th_m)
            dup_ho_fds[h] = _t4c_r3.central_fd_from_evaluations(fp_arr, fm_arr, gm)

        g_dup_correct = np.asarray(
            jax.device_get(
                jax.grad(
                    _make_ad_fn(
                        "sparse_logits_contrast",
                        recycles=0,
                        rng_key=key_model,
                        duplicate_bind_first=True,
                    )
                )(theta0)
            ),
            dtype=np.float64,
        )
        dup_positive_holdout = _t4c_r3.evaluate_r3_holdout(
            dup_cal_res,
            dup_ho_fds[dup_cal_res.frozen_h_star],
            dup_ho_fds[dup_cal_res.frozen_h_adj],
            dup_ho_geoms[dup_cal_res.frozen_h_star],
            dup_ho_geoms[dup_cal_res.frozen_h_adj],
            g_dup_correct,
        )

        def _model_from_bound_seq_r3(seq_bound: jax.Array) -> jax.Array:
            fs = _inject_differentiable_chain_a(
                base_feats,
                seq_bound,
                editable_len=ed_len,
                homolog_profile_counts_31=hom_counts,
                unpaired_depth=depths,
            )
            out = adapter_fp32.forward(fs, atom_map, identity, recycles=0, rng_key=key_model)
            return _r2_jax_projection(
                "sparse_logits_contrast",
                out.distogram.logits,
                out.distogram.probs,
                out.distogram.contact_probs,
                theta0,
                direct_weight=_t4c_r3.T4C_R3_DIRECT_WEIGHT,
            )

        p0 = jax.nn.softmax(theta0, axis=-1)
        g_bound = jax.grad(_model_from_bound_seq_r3)(
            p0[jnp.array([0, 0, 2, 3, 4, 5], dtype=jnp.int32)]
        )
        g_p_buggy = g_bound.at[0].set(g_bound[1]).at[1].set(0.0)
        _, sm_vjp = jax.vjp(lambda th: jax.nn.softmax(th, axis=-1), theta0)
        (g_dup_buggy_jax,) = sm_vjp(g_p_buggy)
        g_dup_buggy = np.asarray(jax.device_get(g_dup_buggy_jax), dtype=np.float64)

        nc_duplicate_overwrite = _t4c_r3.evaluate_r3_negative_control(
            "duplicate_binding_overwrite",
            dup_cal_res,
            dup_ho_fds[dup_cal_res.frozen_h_star],
            dup_ho_geoms[dup_cal_res.frozen_h_star],
            g_dup_buggy,
        )

        # Persist complete host-FP64 endpoints archive independently of calibration archive
        endpoints_archive_info = _archive_endpoints_npz("t4_af3_adapter_grad_endpoints_r3.npz")
        full_endpoints_saved = True
    finally:
        if not full_endpoints_saved and ev_dir is not None:
            partial_ho_info = _archive_endpoints_npz(
                "t4_af3_adapter_grad_holdout_partial_endpoints_r3.npz"
            )
            _write_evidence_json(
                "t4_af3_adapter_grad_holdout_partial_r3.json",
                {
                    "stage": "T4c_r3_holdout_partial",
                    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "host": socket.gethostname(),
                    "device": str(jax.devices()[0]),
                    "source_sha256": source_digests,
                    "protocol_version": _t4c_r3.T4C_R3_PROTOCOL_VERSION,
                    "calibration_artifact": "t4_af3_adapter_grad_calibration_r3.json",
                    "calibration_endpoints_fp64_archive": cal_endpoints_archive_info,
                    "partial_endpoints_fp64_archive": partial_ho_info,
                    "status": "ABORTED_IN_PHASE2",
                },
            )
    ho_artifact: dict[str, Any] = {
        "stage": "T4c_r3_fd_heldout_verification",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "device": str(jax.devices()[0]),
        "source_sha256": source_digests,
        "protocol_version": _t4c_r3.T4C_R3_PROTOCOL_VERSION,
        "calibration_artifact": "t4_af3_adapter_grad_calibration_r3.json",
        "calibration_endpoints_fp64_archive": cal_endpoints_archive_info,
        "endpoints_fp64_archive": endpoints_archive_info,
        "sibling_artifacts": {
            "t4a": "t4a_jvp_reference_r2.json",
            "t4b": "t4b_multistate_ste_r2.json",
            "t4d": "t4d_bf16_vs_fp32_study.json",
        },
        "msa_sampling": adapter_fp32.msa_sampling,
        "precision_policy": PrecisionPolicy.fp32_verification().policy_digest,
        "seeds": {
            "seed_theta_r3": _t4c_r3.T4C_R3_SEED_THETA,
            "seed_model_key_r3": _t4c_r3.T4C_R3_SEED_MODEL_KEY,
            "seed_cal_r3": _t4c_r3.T4C_R3_SEED_CAL,
            "seed_holdout_r3": _t4c_r3.T4C_R3_SEED_HOLDOUT,
            "seed_dup_cal_r3": _t4c_r3.T4C_R3_SEED_DUP_CAL,
            "seed_dup_holdout_r3": _t4c_r3.T4C_R3_SEED_DUP_HOLDOUT,
        },
        "num_holdout_dirs_per_proj": _t4c_r3.T4C_R3_NUM_HOLDOUT_DIRS,
        "total_main_holdout_checks": 2 * len(proj_names) * _t4c_r3.T4C_R3_NUM_HOLDOUT_DIRS,
        "main_orthogonality": main_ortho_diag,
        "dup_orthogonality": dup_ortho_diag,
        "t4c_r3_fd_heldout": heldout_by_mode,
        "duplicate_binding_matched_positive_holdout": dup_positive_holdout,
        "negative_controls_on_independent_holdout": {
            "dropped_profile_grad": nc_dropped_profile,
            "dropped_direct_var": nc_dropped_direct,
            "duplicate_binding_overwrite": nc_duplicate_overwrite,
            "algebraic_by_mode": algebraic_neg_controls,
        },
        "legacy_r2_note": (
            "New r3 72-direction protocol; does NOT retroactively re-adjudicate archived r2 36-dir records."
        ),
        "status": "EVALUATED",
    }
    _write_evidence_json("t4_af3_adapter_grad_heldout_r3.json", ho_artifact)

    # Enforce strict r3 stop conditions: ALL 72 main checks + matched dup positive + ALL negative controls
    for mode_label, mode_ho in heldout_by_mode.items():
        for pn, rec in mode_ho.items():
            assert rec["passed"], f"Held-out r3 FAIL on ({mode_label}, {pn}): {rec['failure_reasons']}"
            for alg_name, alg_nc in algebraic_neg_controls[mode_label][pn].items():
                assert alg_nc["rejected"], (
                    f"BLOCKED: r3 failed to reject algebraic control {alg_name} on ({mode_label}, {pn}): {alg_nc}"
                )

    assert dup_positive_holdout["passed"], (
        f"Matched duplicate-binding positive holdout FAIL: {dup_positive_holdout['failure_reasons']}"
    )
    assert nc_dropped_profile["rejected"], f"BLOCKED: failed to reject dropped_profile_grad: {nc_dropped_profile}"
    assert nc_dropped_direct["rejected"], f"BLOCKED: failed to reject dropped_direct_var: {nc_dropped_direct}"
    assert nc_duplicate_overwrite["rejected"], (
        f"BLOCKED: failed to reject duplicate_binding_overwrite: {nc_duplicate_overwrite}"
    )

    ho_artifact["status"] = "T4C_R3_PASS"
    _write_evidence_json("t4_af3_adapter_grad_heldout_r3.json", ho_artifact)


# ---------------------------------------------------------------------------
# T4d: Standalone BF16 vs FP32 Numerical Discrepancy & VRAM/Timing Study
# ---------------------------------------------------------------------------

def test_t4d_bf16_vs_fp32_numerical_discrepancy_and_perf_study(
    batches: dict[str, dict[str, Any]],
    adapter_fp32: af3_adapter.AF3Adapter,
    adapter_native: af3_adapter.AF3Adapter,
) -> None:
    """Standalone BF16-vs-FP32 study (written separately to t4d_bf16_vs_fp32_study.json)."""
    b = batches["heterodimer_2lig_msa_tpl"]
    ed_len = 6
    base_feats, atom_map, identity = _batch_to_adapter_inputs(
        b, state_id="t4d_bf16_study", editable_token_indices=tuple(range(ed_len)), query_row_indices=(0,)
    )
    hom_counts, depths = _extract_chain_a_homolog_counts(b, ed_len, depth=3.0)
    rng_np = np.random.default_rng(77)
    theta0 = jnp.asarray(rng_np.standard_normal((ed_len, 20)).astype(np.float32) * 0.5)
    key = jax.random.PRNGKey(888)

    def _run_grad(adapter: af3_adapter.AF3Adapter, recycles: int) -> tuple[float, np.ndarray, float, float]:
        def _fn(theta: jax.Array) -> jax.Array:
            p = jax.nn.softmax(theta, axis=-1)
            fs = _inject_differentiable_chain_a(
                base_feats, p, editable_len=ed_len, homolog_profile_counts_31=hom_counts, unpaired_depth=depths
            )
            o = adapter.forward(fs, atom_map, identity, recycles=recycles, rng_key=key, recycle_grad_mode="full")
            return _scalar_distogram_loss(o.distogram.logits, o.distogram.probs, o.distogram.contact_probs)

        vg = jax.value_and_grad(_fn)
        t0 = time.perf_counter()
        v1, g1 = vg(theta0)
        jax.block_until_ready(g1)
        t_cold = time.perf_counter() - t0

        t1 = time.perf_counter()
        v2, g2 = vg(theta0)
        jax.block_until_ready(g2)
        t_hot = time.perf_counter() - t1
        assert bool(jnp.isfinite(v2)) and bool(jnp.all(jnp.isfinite(g2)))
        return float(v2), np.asarray(jax.device_get(g2), dtype=np.float64), t_cold, t_hot

    study: dict[str, Any] = {}
    for label, recycles in [("R0", 0), ("R1_full", 1)]:
        l_fp32, g_fp32, tc_32, th_32 = _run_grad(adapter_fp32, recycles)
        l_bf16, g_bf16, tc_16, th_16 = _run_grad(adapter_native, recycles)
        cos_sim = float(
            np.sum(g_fp32 * g_bf16)
            / (np.linalg.norm(g_fp32) * np.linalg.norm(g_bf16) + 1e-18)
        )
        rel_l2 = float(np.linalg.norm(g_bf16 - g_fp32) / (np.linalg.norm(g_fp32) + 1e-18))
        study[label] = {
            "loss_fp32": l_fp32,
            "loss_bf16": l_bf16,
            "loss_abs_diff": abs(l_bf16 - l_fp32),
            "grad_l2_fp32": float(np.linalg.norm(g_fp32)),
            "grad_l2_bf16": float(np.linalg.norm(g_bf16)),
            "grad_cosine_similarity": cos_sim,
            "grad_rel_l2_discrepancy": rel_l2,
            "fp32_cold_sec": round(tc_32, 4),
            "fp32_hot_sec": round(th_32, 4),
            "bf16_cold_sec": round(tc_16, 4),
            "bf16_hot_sec": round(th_16, 4),
        }
        assert np.isfinite(cos_sim) and np.isfinite(rel_l2)

    # Verify native BF16 exact zero-grad isolation on disabled msa_query_seq_32
    def _bf16_stopped_msaq(msa_q_32: jax.Array) -> jax.Array:
        f_off = StateStepFeatures(**{**base_feats.__dict__, "msa_query_seq_32": msa_q_32, "msa_query_grad": False})
        o = adapter_native.forward(f_off, atom_map, identity, recycles=0, rng_key=key)
        return _scalar_distogram_loss(o.distogram.logits, o.distogram.probs, o.distogram.contact_probs)

    assert float(jnp.max(jnp.abs(jax.grad(_bf16_stopped_msaq)(base_feats.msa_query_seq_32)))) == 0.0

    # Real native bf16 backward timing on ubiquitin_1ubq (L=76, bucket=80, R=1 full)
    b_ubq = batches["ubiquitin_1ubq"]
    f_ubq, a_ubq, id_ubq = _batch_to_adapter_inputs(
        b_ubq, state_id="ubiquitin_1ubq", editable_token_indices=tuple(range(10)), query_row_indices=(0, 1)
    )
    hom_ubq = jnp.zeros((10, 31), dtype=jnp.float32)
    dep_ubq = jnp.ones((10,), dtype=jnp.float32)
    th_ubq = jnp.zeros((10, 20), dtype=jnp.float32)

    def _ubq_loss(th: jax.Array) -> jax.Array:
        p = jax.nn.softmax(th, axis=-1)
        fs = _inject_differentiable_chain_a(
            f_ubq, p, editable_len=10, homolog_profile_counts_31=hom_ubq, unpaired_depth=dep_ubq
        )
        o = adapter_native.forward(fs, a_ubq, id_ubq, recycles=1, rng_key=key, recycle_grad_mode="full")
        return _scalar_distogram_loss(o.distogram.logits, o.distogram.probs, o.distogram.contact_probs)

    t0 = time.perf_counter()
    l_u, g_u = jax.value_and_grad(_ubq_loss)(th_ubq)
    jax.block_until_ready(g_u)
    t_ubq_cold = time.perf_counter() - t0
    t1 = time.perf_counter()
    l_u2, g_u2 = jax.value_and_grad(_ubq_loss)(th_ubq)
    jax.block_until_ready(g_u2)
    t_ubq_hot = time.perf_counter() - t1
    assert bool(jnp.isfinite(l_u2)) and bool(jnp.all(jnp.isfinite(g_u2)))
    assert float(jnp.linalg.norm(g_u2)) > 0.0

    mem_stats = jax.devices()[0].memory_stats() or {}
    study["bf16_disabled_msa_query_exact_zero_grad"] = True
    study["ubiquitin_1ubq_bf16_R1_full"] = {
        "num_tokens": 76, "token_bucket": 80, "editable_len": 10,
        "loss": float(l_u2), "grad_l2": float(jnp.linalg.norm(g_u2)),
        "cold_sec": round(t_ubq_cold, 4), "hot_sec": round(t_ubq_hot, 4),
    }
    study["device_memory_stats"] = {
        k: int(v) for k, v in mem_stats.items() if isinstance(v, (int, np.integer))
    }
    study["interpretation_note"] = (
        "Empirical BF16-vs-FP32 numerical discrepancy study under declared AD cast semantics; "
        "NOT a claim that discrete bfloat16 rounding is mathematically differentiable."
    )

    artifact = {
        "stage": "T4d_bf16_vs_fp32_numerical_study",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "device": str(jax.devices()[0]),
        "source_sha256": _source_digests(),
        "study": study,
        "status": "COMPLETED",
    }
    _write_evidence_json("t4d_bf16_vs_fp32_study.json", artifact)
