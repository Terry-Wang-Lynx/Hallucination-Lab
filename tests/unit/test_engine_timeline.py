"""CPU unit & contract tests for core/engine.py, config.py, and api.py.

IMPORTANT SCOPE NOTICE:
The lightweight differentiable ``_ToyDistogramAdapter`` and ``_ToyFeatureStrategy``
used in these CPU unit tests exist ONLY to verify engine timeline invariants,
pure-hard evaluation isolation, dedup caching, hook control, resume equivalence,
non-finite error reporting, config resolution, and custom Loss/Optimizer
protocols. They MUST NEVER be mistaken for real AlphaFold 3 model validation
(which is strictly covered by GPU T3–T6 integration suites).
"""

from __future__ import annotations

import ast
import dataclasses
import os
from pathlib import Path
import subprocess
import sys
from types import MappingProxyType
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from hallucination_lab.api import (
    build_candidate_from_var_seqs,
    build_fixed_candidate,
    check_problem,
    run_in_memory,
    score_candidate,
)
from hallucination_lab.config import RunConfig, resolve_run_config
from hallucination_lab.contracts import (
    AF3AtomFeatures,
    AF3BondArrays,
    AF3TemplateArrays,
    AtomicFeatureMode,
    ChainSpec,
    CandidateEval,
    DesignBinding,
    DesignSpace,
    DiffDeclaration,
    DistogramOutput,
    ErrorCode,
    EvalProtocol,
    FrozenBackgroundMSA,
    GatherInfoArrays,
    HallucinationLabError,
    HardDecision,
    LigandSpec,
    LossInput,
    LossMetadata,
    ModelIdentityFeatures,
    OptimizerMetadata,
    OptimizerProtocol,
    OptimizerState,
    PrecisionPolicy,
    PreparedProblem,
    RunStatus,
    SeqRepresentationParams,
    StateForwardOutput,
    StateMasks,
    StateStaticInput,
    StateStepFeatures,
    StateTopologyMap,
    StepAtomMap,
    sha256_canonical_json,
)
from hallucination_lab.core.alphabet import (
    AA_ALPHABET_AF3,
    AF3_ALPHABET_DIGEST,
    encode_sequence,
    permutation_matrix_to_af3,
)
from hallucination_lab.core.backward import BackwardEngine
from hallucination_lab.core.engine import (
    CoreHardEvalCache,
    InMemoryHooks,
)
from hallucination_lab.core.loss import FunctionalLoss
from hallucination_lab.core.optimizer import AdamOptimizer, SGDOptimizer
from hallucination_lab.core.representation import SequenceRepresentation
from hallucination_lab.core.schedule import (
    AdaptivePlateauSchedule,
    ParamCurve,
    PhasedSchedule,
    SchedulePhaseSpec,
    constant_schedule,
)
from hallucination_lab.results import HardEvalDedupCache

SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "hallucination_lab"


# ---------------------------------------------------------------------------
# Lightweight CPU-only toy helpers (protocol/timeline testing ONLY, NOT AF3)
# ---------------------------------------------------------------------------

def _dummy_gather() -> GatherInfoArrays:
    return GatherInfoArrays(
        gather_idxs=np.zeros((1, 1), dtype=np.int32),
        gather_mask=np.ones((1, 1), dtype=bool),
        input_shape=np.asarray([1], dtype=np.int32),
    )


def _dummy_atom_features(token_bucket: int) -> AF3AtomFeatures:
    g = _dummy_gather()
    return AF3AtomFeatures(
        ref_pos=np.zeros((token_bucket, 24, 3), dtype=np.float32),
        ref_mask=np.zeros((token_bucket, 24), dtype=bool),
        ref_element=np.zeros((token_bucket, 24), dtype=np.int32),
        ref_charge=np.zeros((token_bucket, 24), dtype=np.float32),
        ref_atom_name_chars=np.zeros((token_bucket, 24, 4), dtype=np.int32),
        ref_space_uid=np.zeros((token_bucket, 24), dtype=np.int32),
        pred_dense_atom_mask=np.zeros((token_bucket, 24), dtype=bool),
        token_atoms_to_queries=g,
        tokens_to_queries=g,
        tokens_to_keys=g,
        queries_to_keys=g,
        queries_to_token_atoms=g,
    )


def _make_multistate_toy_problem(
    *,
    policy: PrecisionPolicy | None = None,
    zero_vars: bool = False,
) -> PreparedProblem:
    """Build a 2-state, multi-chain, multi-var (distinct L_v + non-first chain) problem."""
    pol = policy or PrecisionPolicy.fp64_unit()
    dtype = jnp.float64 if pol.param_dtype == "float64" else jnp.float32
    aa = AA_ALPHABET_AF3
    aa_dig = AF3_ALPHABET_DIGEST

    if zero_vars:
        design_space = DesignSpace(vars={}, aa_alphabet=aa, alphabet_digest=aa_dig)
        init_vars: dict[str, jax.Array] = {}
    else:
        design_space = DesignSpace(
            vars={"v_short": 2, "v_long": 3},
            aa_alphabet=aa,
            alphabet_digest=aa_dig,
        )
        rng = np.random.default_rng(123)
        init_vars = {
            "v_short": jnp.asarray(rng.normal(0.0, 0.5, size=(2, 20)), dtype=dtype),
            "v_long": jnp.asarray(rng.normal(0.0, 0.5, size=(3, 20)), dtype=dtype),
        }

    lig = LigandSpec(kind="ccd", ccd_ids=("ATP",))

    def _build_state(
        sid: str,
        chain_a_seq: str,
        chain_b_seq: str,
        bindings: tuple[DesignBinding, ...],
        editable_global: set[int],
        with_ligand: bool,
    ) -> tuple[StateStaticInput, StateTopologyMap, StateMasks]:
        la, lb = len(chain_a_seq), len(chain_b_seq)
        r_s = la + lb
        t_s = r_s + (2 if with_ligand else 0)
        tb = t_s + 2
        chains: list[ChainSpec] = [
            ChainSpec(
                chain_id="chain_fixed_head",
                business_entity_id="ent_a",
                copy_index=1,
                kind="protein",
                residue_span=(0, la),
                token_span=(0, la),
                af3_chain_id="A",
            ),
            ChainSpec(
                chain_id="chain_design_tail",
                business_entity_id="ent_b",
                copy_index=1,
                kind="protein",
                residue_span=(la, r_s),
                token_span=(la, r_s),
                af3_chain_id="B",
            ),
        ]
        if with_ligand:
            chains.append(
                ChainSpec(
                    chain_id="lig_atp",
                    business_entity_id="ent_lig",
                    copy_index=1,
                    kind="ligand",
                    ligand_spec=lig,
                    residue_span=None,
                    token_span=(r_s, t_s),
                    af3_chain_id="C",
                )
            )

        res_to_chain = np.asarray([0] * la + [1] * lb, dtype=np.int32)
        res_to_token = np.arange(r_s, dtype=np.int32)
        tok_to_chain = np.asarray([0] * la + [1] * lb + ([2, 2] if with_ligand else []), dtype=np.int32)
        tok_to_res = np.asarray(list(range(r_s)) + ([-1, -1] if with_ligand else []), dtype=np.int32)
        topo_dig = sha256_canonical_json({"sid": sid, "r_s": r_s, "t_s": t_s, "zero": zero_vars})
        topo = StateTopologyMap(
            state_id=sid,
            chains=tuple(chains),
            residue_to_chain=res_to_chain,
            residue_to_token=res_to_token,
            token_to_chain=tok_to_chain,
            token_to_residue=tok_to_res,
            design_bindings=bindings,
            num_residues=r_s,
            num_tokens=t_s,
            topology_digest=topo_dig,
        )

        full_seq = chain_a_seq + chain_b_seq
        fixed_aa = np.asarray(
            [-1 if i in editable_global else encode_sequence(full_seq[i], aa)[0] for i in range(r_s)],
            dtype=np.int32,
        )
        editable_mask = np.asarray([i in editable_global for i in range(r_s)], dtype=bool)
        fixed_mask = ~editable_mask
        prot_tok = np.asarray([i < r_s for i in range(t_s)], dtype=bool)
        lig_tok = ~prot_tok
        des_tok = np.asarray([(i < r_s and i in editable_global) for i in range(t_s)], dtype=bool)
        tok_valid = np.ones((t_s,), dtype=bool)
        pair_valid = tok_valid[:, None] & tok_valid[None, :]
        masks = StateMasks(
            editable_residue_mask=editable_mask,
            fixed_residue_mask=fixed_mask,
            msa_homolog_mask=np.zeros((r_s,), dtype=bool),
            template_residue_mask=np.zeros((r_s,), dtype=bool),
            protein_token_mask=prot_tok,
            ligand_token_mask=lig_tok,
            designable_token_mask=des_tok,
            token_valid_mask=tok_valid,
            pair_valid_mask=pair_valid,
        )

        msa_bucket = 4
        bg_msa = FrozenBackgroundMSA(
            static_rows=np.zeros((msa_bucket, tb), dtype=np.int32),
            msa_mask=np.ones((msa_bucket, tb), dtype=bool),
            deletion_matrix=np.zeros((msa_bucket, tb), dtype=np.int32),
            is_query_cell=np.asarray(
                [[r == 0 and t < r_s for t in range(tb)] for r in range(msa_bucket)],
                dtype=bool,
            ),
            static_homolog_profile_counts=np.zeros((tb, 31), dtype=np.float32),
            effective_unpaired_depth=np.ones((tb,), dtype=np.float32),
            static_deletion_mean=np.zeros((tb,), dtype=np.float32),
            num_alignments=np.asarray(1, dtype=np.int32),
            msa_bucket=msa_bucket,
            need_msa_pairing=False,
            resolve_msa_overlaps=True,
            msa_digest=sha256_canonical_json({"sid": sid, "msa": "toy"}),
        )
        g = _dummy_gather()
        static = StateStaticInput(
            state_id=sid,
            fixed_protein_aa=fixed_aa,
            ligands=(lig,) if with_ligand else (),
            background_msa=bg_msa,
            templates=AF3TemplateArrays(
                aatype=np.zeros((1, tb), dtype=np.int32),
                atom_positions=np.zeros((1, tb, 24, 3), dtype=np.float32),
                atom_mask=np.zeros((1, tb, 24), dtype=bool),
            ),
            bonds=AF3BondArrays(
                tokens_to_polymer_ligand_bonds=g,
                tokens_to_ligand_ligand_bonds=g,
            ),
            residue_index=np.arange(tb, dtype=np.int32),
            token_index=np.arange(tb, dtype=np.int32),
            token_mask_padded=np.asarray([i < t_s for i in range(tb)], dtype=bool),
            token_bucket=tb,
            atom_bucket=32,
            feature_seed=77,
            external_env_digest="toy_env_v1",
            alphabet_digest=aa_dig,
            static_digest=sha256_canonical_json({"sid": sid, "fixed": fixed_aa.tolist()}),
        )
        return static, topo, masks

    if zero_vars:
        b1: tuple[DesignBinding, ...] = ()
        e1: set[int] = set()
        b2: tuple[DesignBinding, ...] = ()
        e2: set[int] = set()
    else:
        b1 = (
            DesignBinding(
                var_id="v_short",
                var_indices=(0, 1),
                chain_id="chain_fixed_head",
                residue_indices=(1, 2),
            ),
            DesignBinding(
                var_id="v_long",
                var_indices=(0, 1, 2),
                chain_id="chain_design_tail",
                residue_indices=(0, 1, 3),
            ),
        )
        e1 = {1, 2, 3, 4, 6}
        b2 = (
            DesignBinding(
                var_id="v_short",
                var_indices=(0, 1, 0),
                chain_id="chain_design_tail",
                residue_indices=(0, 1, 2),
            ),
        )
        e2 = {3, 4, 5}

    st1, tp1, mk1 = _build_state("state_holo", "ACD", "GHIK", b1, e1, with_ligand=True)
    st2, tp2, mk2 = _build_state("state_apo", "LMN", "PQRS", b2, e2, with_ligand=False)

    return PreparedProblem(
        design_space=design_space,
        init_vars=init_vars,
        state_statics={"state_holo": st1, "state_apo": st2},
        topology_maps={"state_holo": tp1, "state_apo": tp2},
        static_masks={"state_holo": mk1, "state_apo": mk2},
        problem_digest=sha256_canonical_json({"prob": "toy_multistate", "zero_vars": zero_vars}),
    )


class _ToyFeatureStrategy:
    """Minimal trace-safe FeatureStrategy for CPU timeline/contract tests (NOT AF3)."""

    def __init__(self) -> None:
        self.identity_decisions: list[tuple[str, str]] = []
        self.atom_map_calls: list[tuple[str, str, AtomicFeatureMode]] = []

    def build_model_identity(
        self,
        static_s: StateStaticInput,
        topo_s: StateTopologyMap,
        hard_decision: HardDecision,
    ) -> ModelIdentityFeatures:
        self.identity_decisions.append((topo_s.state_id, hard_decision.decision_digest))
        tb = static_s.token_bucket
        seq_hash = sha256_canonical_json({
            "sid": topo_s.state_id,
            "seqs": dict(hard_decision.discrete_candidate.state_chain_seqs[topo_s.state_id]),
        })
        asym = np.zeros((tb,), dtype=np.int32)
        ent = np.zeros((tb,), dtype=np.int32)
        sym = np.zeros((tb,), dtype=np.int32)
        for idx, ch in enumerate(topo_s.chains, start=1):
            t0, t1 = ch.token_span
            asym[t0:t1] = idx
            ent[t0:t1] = idx
            sym[t0:t1] = 1
        return ModelIdentityFeatures(
            asym_id=asym,
            entity_id=ent,
            sym_id=sym,
            token_bucket=tb,
            identity_digest=seq_hash,
        )

    def prepare_atom_map(
        self,
        static_s: StateStaticInput,
        topo_s: StateTopologyMap,
        hard_decision: HardDecision,
        mode: AtomicFeatureMode,
        cache: Any | None = None,
    ) -> StepAtomMap:
        self.atom_map_calls.append((topo_s.state_id, hard_decision.decision_digest, mode))
        seq_key = (
            "fixed_x"
            if mode == "fixed_x"
            else sha256_canonical_json(
                dict(hard_decision.discrete_candidate.state_chain_seqs[topo_s.state_id])
            )
        )
        key = (static_s.static_digest, topo_s.topology_digest, mode, seq_key)
        if cache is not None and key in cache:
            return cache[key]
        ab = static_s.atom_bucket
        t_s = topo_s.num_tokens
        atom_to_token = np.full((ab,), -1, dtype=np.int32)
        atom_to_token[:t_s] = np.arange(t_s, dtype=np.int32)
        spans = np.stack([np.arange(t_s), np.arange(t_s) + 1], axis=-1).astype(np.int32)
        chain_spans = {c.chain_id: c.token_span for c in topo_s.chains}
        amap = StepAtomMap(
            atom_to_token=atom_to_token,
            token_atom_spans=spans,
            chain_atom_spans=chain_spans,
            token_bucket=static_s.token_bucket,
            atom_bucket=ab,
            num_active_atoms=t_s,
            atomic_feature_mode=mode,
            feature_seed=static_s.feature_seed,
            external_env_digest=static_s.external_env_digest,
            atom_map_digest=sha256_canonical_json({"k": list(key)}),
            af3_atom_features=_dummy_atom_features(static_s.token_bucket),
        )
        if cache is not None:
            cache[key] = amap
        return amap

    def assemble_step_features(
        self,
        static_s: StateStaticInput,
        topo_s: StateTopologyMap,
        masks_s: StateMasks,
        atom_map_s: StepAtomMap,
        identity_s: ModelIdentityFeatures,
        binding_s: Any,
        aa_alphabet: tuple[str, ...],
        mode: AtomicFeatureMode,
        rep_params: SeqRepresentationParams,
    ) -> StateStepFeatures:
        dtype = jnp.asarray(binding_s.token_seq).dtype
        perm = jnp.asarray(permutation_matrix_to_af3(aa_alphabet), dtype=dtype)
        tb = static_s.token_bucket
        r_s = topo_s.num_residues
        t_s = topo_s.num_tokens

        tok_20 = jnp.asarray(binding_s.token_seq, dtype=dtype) @ perm
        q_20 = jnp.asarray(binding_s.msa_query_seq, dtype=dtype) @ perm
        p_20 = jnp.asarray(binding_s.profile_seq, dtype=dtype) @ perm

        aatype = jnp.zeros((tb, 31), dtype=dtype).at[:r_s, :20].set(tok_20)
        if t_s > r_s:
            aatype = aatype.at[r_s:t_s, 20].set(1.0)
        msa_q = jnp.zeros((tb, 32), dtype=dtype).at[:r_s, :20].set(q_20)
        profile = jnp.zeros((tb, 31), dtype=dtype).at[:r_s, :20].set(p_20)
        if t_s > r_s:
            profile = profile.at[r_s:t_s, 21].set(1.0)

        detached: list[str] = []
        if mode == "dynamic_argmax":
            detached.append("atomic_features_dynamic_argmax")
        if not rep_params.msa_query_grad:
            detached.append("msa_query_grad_disabled")
        if not rep_params.profile_grad:
            detached.append("profile_grad_disabled")
        decl = (
            DiffDeclaration(diff_kind="detached", detached_branches=tuple(detached))
            if detached
            else DiffDeclaration(diff_kind="analytic")
        )
        edit_tok = np.zeros((tb,), dtype=bool)
        edit_tok[:t_s] = np.asarray(masks_s.designable_token_mask, dtype=bool)

        return StateStepFeatures(
            state_id=topo_s.state_id,
            aatype_feat=aatype,
            residue_index=static_s.residue_index,
            token_index=static_s.token_index,
            token_mask=static_s.token_mask_padded,
            editable_token_mask=edit_tok,
            num_tokens=t_s,
            token_bucket=tb,
            msa_static_rows=static_s.background_msa.static_rows,
            msa_mask=static_s.background_msa.msa_mask,
            deletion_matrix=static_s.background_msa.deletion_matrix,
            is_query_cell=static_s.background_msa.is_query_cell,
            msa_query_seq_32=msa_q,
            profile=profile,
            deletion_mean=static_s.background_msa.static_deletion_mean,
            num_alignments=static_s.background_msa.num_alignments,
            templates=static_s.templates,
            bonds=static_s.bonds,
            topology_digest=topo_s.topology_digest,
            atom_map_digest=atom_map_s.atom_map_digest,
            identity_digest=identity_s.identity_digest,
            atomic_feature_mode=mode,
            seq_rep_mode=rep_params.mode,
            msa_query_grad=rep_params.msa_query_grad,
            profile_grad=rep_params.profile_grad,
            diff_declaration=decl,
        )


class _ToyDistogramAdapter:
    """Smooth differentiable toy adapter for CPU timeline/contract tests (NOT AF3)."""

    adapter_digest = "toy_distogram_adapter_v1"

    def __init__(
        self,
        *,
        precision_policy: PrecisionPolicy | None = None,
        num_msa: int = 1024,
        remat_pairformer: bool = False,
        remat_recycle: bool = False,
        inject_nan_on_call: int | None = None,
        rng_sensitive: bool = False,
        score_bias: float = 0.0,
        override_output_policy_digest: str | None = None,
    ) -> None:
        self.precision_policy = precision_policy or PrecisionPolicy.fp64_unit()
        self.num_msa = int(num_msa)
        self.remat_pairformer = bool(remat_pairformer)
        self.remat_recycle = bool(remat_recycle)
        self.call_count = 0
        self.call_log: list[dict[str, Any]] = []
        self.inject_nan_on_call = inject_nan_on_call
        self.rng_sensitive = rng_sensitive
        self.score_bias = float(score_bias)
        self.override_output_policy_digest = override_output_policy_digest
        rng = np.random.default_rng(2026)
        self._w_aa = rng.normal(0.0, 0.25, size=(31, 64))
        self._w_prof = rng.normal(0.0, 0.15, size=(31, 64))
        self._w_q = rng.normal(0.0, 0.10, size=(32, 64))

    def forward(
        self,
        feats_s: StateStepFeatures,
        atom_map_s: StepAtomMap,
        identity_s: ModelIdentityFeatures,
        recycles: int,
        rng_key: Any,
        *,
        recycle_grad_mode: str = "full",
        return_aux_embeddings: bool = False,
    ) -> StateForwardOutput:
        self.call_count += 1
        self.call_log.append({
            "state_id": feats_s.state_id,
            "atomic_feature_mode": feats_s.atomic_feature_mode,
            "seq_rep_mode": feats_s.seq_rep_mode,
            "recycles": recycles,
            "atom_map_digest": atom_map_s.atom_map_digest,
            "identity_digest": identity_s.identity_digest,
            "return_aux_embeddings": bool(return_aux_embeddings),
            "num_msa": self.num_msa,
        })
        t_s = feats_s.num_tokens
        from hallucination_lab.core.pytree import dtype_from_name
        dtype = dtype_from_name(self.precision_policy.output_dtype)
        aa_t = jnp.asarray(feats_s.aatype_feat, dtype=dtype)[:t_s]
        prof_t = jnp.asarray(feats_s.profile, dtype=dtype)[:t_s]
        q_t = jnp.asarray(feats_s.msa_query_seq_32, dtype=dtype)[:t_s]

        w_aa = jnp.asarray(self._w_aa, dtype=dtype)
        w_prof = jnp.asarray(self._w_prof, dtype=dtype)
        w_q = jnp.asarray(self._w_q, dtype=dtype)

        mode_bias = 0.05 if feats_s.atomic_feature_mode == "dynamic_argmax" else -0.05
        rec_scale = 1.0 + 0.1 * float(recycles)
        rng_jitter = (
            jax.random.normal(rng_key, shape=(64,), dtype=dtype) * 0.2
            if self.rng_sensitive
            else jnp.asarray(0.0, dtype=dtype)
        )
        per_tok = rec_scale * (aa_t @ w_aa + prof_t @ w_prof + q_t @ w_q) + mode_bias + rng_jitter
        half = per_tok[:, None, :] + 0.5 * per_tok[None, :, :]
        logits = half + jnp.swapaxes(half, 0, 1)
        if self.score_bias != 0.0:
            bias_vec = jnp.concatenate(
                [
                    jnp.full((19,), self.score_bias, dtype=dtype),
                    jnp.zeros((45,), dtype=dtype),
                ]
            )
            logits = logits + bias_vec

        if self.inject_nan_on_call is not None and self.call_count == self.inject_nan_on_call:
            logits = logits.at[0, 0, 0].set(jnp.nan)

        probs = jax.nn.softmax(logits, axis=-1)
        contact_probs = jnp.sum(probs[..., :19], axis=-1)
        bin_edges = jnp.linspace(2.3125, 21.6875, 63, dtype=dtype)
        pair_valid = jnp.ones((t_s, t_s), dtype=jnp.bool_)
        finite_ok = jnp.all(jnp.isfinite(logits)) & jnp.all(jnp.isfinite(probs))

        aux: dict[str, Any] = {}
        if return_aux_embeddings:
            aux["single"] = per_tok
            aux["pair"] = half

        dgram = DistogramOutput(
            logits=logits,
            probs=probs,
            bin_edges=bin_edges,
            contact_probs=contact_probs,
            pair_valid_mask=pair_valid,
            topology_digest=feats_s.topology_digest,
            atom_map_digest=atom_map_s.atom_map_digest,
            identity_digest=identity_s.identity_digest,
        )
        out_pol_digest = (
            self.precision_policy.policy_digest
            if self.override_output_policy_digest is None
            else self.override_output_policy_digest
        )
        return StateForwardOutput(
            state_id=feats_s.state_id,
            distogram=dgram,
            aux_outputs=aux,
            recycle_count=recycles,
            recycle_grad_mode=recycle_grad_mode,  # type: ignore[arg-type]
            model_digest=self.adapter_digest,
            weights_digest="toy_weights_v1",
            topology_digest=feats_s.topology_digest,
            atom_map_digest=atom_map_s.atom_map_digest,
            identity_digest=identity_s.identity_digest,
            precision_policy_digest=out_pol_digest,
            finite_ok=finite_ok,
            diff_declaration=feats_s.diff_declaration,
        )


def _make_pure_hard_eval_loss(
    *,
    direction: str = "minimize",
    return_inf: bool = False,
) -> FunctionalLoss:
    """Pure-hard evaluation loss that strictly asserts zero continuous/schedule leakage."""
    meta = LossMetadata(
        loss_id="toy_hard_eval",
        loss_version="1.0",
        params={"weight_holo": 1.0, "weight_apo": 0.5},
        term_descriptions={
            "holo_contact": "Mean contact prob state_holo",
            "apo_contact": "Mean contact prob state_apo",
        },
        direction=direction,  # type: ignore[arg-type]
        comparability_scope="toy_hard_v1",
    )

    def _fn(inp: LossInput):
        assert inp.design_vars is None, "EvalProtocol must NEVER pass continuous design_vars"
        assert inp.seq_rep is None, "EvalProtocol must NEVER pass optimization seq_rep"
        assert dict(inp.sched_params) == {}, f"EvalProtocol must pass empty sched_params, got {inp.sched_params}"
        for view in inp.states.values():
            for ch in (
                view.seq_binding.token_seq,
                view.seq_binding.msa_query_seq,
                view.seq_binding.profile_seq,
            ):
                arr = np.asarray(ch)
                assert np.all((arr == 0.0) | (arr == 1.0)), "Pure-hard channel must be exact 0/1 one-hot"
                if arr.shape[0] > 0:
                    assert np.all(arr.sum(axis=-1) == 1.0)

        c_holo = jnp.mean(inp.states["state_holo"].distogram.contact_probs)
        c_apo = jnp.mean(inp.states["state_apo"].distogram.contact_probs)
        dtype = c_holo.dtype
        if return_inf:
            total = jnp.asarray(jnp.inf, dtype=dtype)
        else:
            w_h = float(inp.loss_cfg["weight_holo"])
            w_a = float(inp.loss_cfg["weight_apo"])
            total = jnp.asarray(w_h, dtype=dtype) * c_holo - jnp.asarray(w_a, dtype=dtype) * c_apo
        return total, {"holo_contact": c_holo, "apo_contact": c_apo}

    return FunctionalLoss(meta, _fn)


def _make_nonlinear_multistate_opt_loss(*, poison_offset: float = 0.0) -> FunctionalLoss:
    """Nonlinear cross-state opt loss depending on distograms, seq_binding, seq_rep, and design_vars."""
    meta = LossMetadata(
        loss_id="toy_nonlinear_opt",
        loss_version="1.0",
        params={"reg": 0.02, "poison": poison_offset},
        term_descriptions={
            "cross_state": "Nonlinear product of holo and apo contact means",
            "direct_vars": "Direct L2 penalty on DesignVars",
            "binding_entropy": "Direct binding smoothness penalty",
        },
        direction="minimize",
        comparability_scope="toy_opt_v1",
    )

    def _fn(inp: LossInput):
        c_h = jnp.mean(inp.states["state_holo"].distogram.contact_probs)
        c_a = jnp.mean(inp.states["state_apo"].distogram.contact_probs)
        dtype = c_h.dtype
        cross = (c_h - 0.5 * c_a) ** 2 + jnp.asarray(float(inp.loss_cfg["poison"]), dtype=dtype)
        reg = float(inp.sched_params.get("reg_scale", 1.0)) * float(inp.loss_cfg["reg"])
        assert inp.design_vars is not None and inp.seq_rep is not None
        direct_vars = jnp.asarray(reg, dtype=dtype) * sum(
            jnp.mean(v ** 2) for v in inp.design_vars.values()
        )
        bind_pen = jnp.asarray(0.01, dtype=dtype) * jnp.mean(
            inp.states["state_holo"].seq_binding.continuous_seq ** 2
        ) + jnp.asarray(0.005, dtype=dtype) * sum(
            jnp.mean(p ** 2) for p in inp.seq_rep.probs.values()
        )
        total = cross + direct_vars + bind_pen
        return total, {
            "cross_state": cross,
            "direct_vars": direct_vars,
            "binding_entropy": bind_pen,
        }

    return FunctionalLoss(meta, _fn)


# ---------------------------------------------------------------------------
# 1. Architectural import boundaries & config resolution
# ---------------------------------------------------------------------------

def test_import_boundaries_zero_jax_and_one_way_dag() -> None:
    """Verify zero-JAX top-level/config/results/api import and strict core/ one-way DAG."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_ROOT.parent)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    code = (
        "import sys\n"
        "import hallucination_lab\n"
        "import hallucination_lab.contracts\n"
        "import hallucination_lab.config\n"
        "import hallucination_lab.results\n"
        "import hallucination_lab.api\n"
        "bad = [m for m in ('jax', 'jaxlib', 'numpy', 'alphafold3') if m in sys.modules]\n"
        "assert not bad, f'Forbidden eager imports: {bad}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

    engine_path = SRC_ROOT / "core" / "engine.py"
    tree = ast.parse(engine_path.read_text(encoding="utf-8"))
    forbidden = {
        "hallucination_lab.results",
        "hallucination_lab.config",
        "hallucination_lab.api",
        "hallucination_lab.runtime",
        "hallucination_lab.storage",
        "hallucination_lab.reports",
        "hallucination_lab.cli",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not any(
                node.module == f or node.module.startswith(f + ".") for f in forbidden
            ), f"core/engine.py violates one-way DAG by importing {node.module}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(
                    alias.name == f or alias.name.startswith(f + ".") for f in forbidden
                ), f"core/engine.py violates one-way DAG by importing {alias.name}"


def test_config_resolution_precedence_and_error_guards() -> None:
    """Verify M1 §4 config precedence, provenance, and strict error rejection."""
    cfg, resolved = resolve_run_config(
        {"root_seed": 42, "eval_recycle_count": 1, "eval_atomic_feature_mode": "fixed_x"},
        overrides={"eval_recycle_count": 3, "vjp_mode": "two_pass"},
    )
    assert cfg.root_seed == 42
    assert cfg.eval_recycle_count == 3
    assert cfg.eval_atomic_feature_mode == "fixed_x"
    assert cfg.vjp_mode == "two_pass"
    assert resolved.sources["root_seed"] == "config"
    assert resolved.sources["eval_recycle_count"] == "override"
    assert resolved.sources["vjp_mode"] == "override"
    assert resolved.sources["eval_rng_policy"] == "default"
    assert len(resolved.config_digest) == 64

    with pytest.raises(HallucinationLabError) as exc_ver:
        resolve_run_config({"version": 99, "unknown_key": 123})
    assert exc_ver.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_ver.value.diagnostic.field == "version"

    with pytest.raises(HallucinationLabError) as exc_unk:
        resolve_run_config({"bogus_flag": True})
    assert exc_unk.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_unk.value.diagnostic.field == "config"
    assert "unknown" in exc_unk.value.diagnostic.message.lower()
    assert "bogus_flag" not in str(exc_unk.value.diagnostic.field)
    assert "bogus_flag" not in str(exc_unk.value.diagnostic.message)

    with pytest.raises(HallucinationLabError) as exc_mask:
        resolve_run_config({"eval_recycle_count": -5}, overrides={"eval_recycle_count": 1})
    assert exc_mask.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_mask.value.diagnostic.field == "eval_recycle_count"

    with pytest.raises(HallucinationLabError) as exc_ov_ver:
        resolve_run_config({"root_seed": 1}, overrides={"version": 1})
    assert exc_ov_ver.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_ov_ver.value.diagnostic.field == "version"


# ---------------------------------------------------------------------------
# 2. Unique timeline 0..N, single projection H_k, shared rep_key, 2x3 switches
# ---------------------------------------------------------------------------

class _SpyRepresentation:
    """Wraps real SequenceRepresentation to count project_hard and verify shared H_k & rep_key."""

    def __init__(self, inner: SequenceRepresentation) -> None:
        self.inner = inner
        self.project_calls: list[tuple[int, str, str]] = []
        self.apply_calls: list[tuple[int, str, Any]] = []

    def project_hard(
        self,
        design_vars,
        design_space,
        state_statics,
        topology_maps,
        sched_state,
        rep_key,
        rng_key_digest,
    ) -> HardDecision:
        hd = self.inner.project_hard(
            design_vars,
            design_space,
            state_statics,
            topology_maps,
            sched_state,
            rep_key,
            rng_key_digest,
        )
        self.project_calls.append((hd.step_index, rng_key_digest, hd.decision_digest))
        return hd

    def apply(self, design_vars, sched_state, hard_decision, rep_key=None):
        self.apply_calls.append((hard_decision.step_index, hard_decision.decision_digest, rep_key))
        return self.inner.apply(design_vars, sched_state, hard_decision, rep_key=rep_key)


def test_unique_timeline_0_to_n_single_projection_and_mode_switches() -> None:
    """Verify k=0..N unique S_k/H_k/K_k, single projection, Logits/Soft/Hard + both atom modes."""
    policy = PrecisionPolicy.fp64_unit()
    prepared = _make_multistate_toy_problem(policy=policy)

    schedule = PhasedSchedule(
        phases=(
            SchedulePhaseSpec(
                phase_id="p0_logits_fixed_x",
                steps=2,
                atomic_feature_mode="fixed_x",
                soft_weight=ParamCurve(start=0.0, end=0.5, curve="linear"),
                hard_weight=0.0,
                temperature=1.0,
                learning_rate=0.25,
                loss_params={"reg_scale": 1.0},
            ),
            SchedulePhaseSpec(
                phase_id="p1_soft_dynamic",
                steps=2,
                atomic_feature_mode="dynamic_argmax",
                soft_weight=1.0,
                hard_weight=0.0,
                temperature=ParamCurve(start=1.0, end=0.2, curve="linear"),
                learning_rate=0.2,
                loss_params={"reg_scale": 0.5},
            ),
            SchedulePhaseSpec(
                phase_id="p2_hard_dynamic",
                steps=2,
                atomic_feature_mode="dynamic_argmax",
                soft_weight=1.0,
                hard_weight=1.0,
                temperature=0.2,
                ste_backend="softmax",
                learning_rate=0.15,
                loss_params={"reg_scale": 0.25},
            ),
        )
    )
    assert schedule.total_steps == 6

    spy_rep = _SpyRepresentation(SequenceRepresentation(prepared.design_space))
    toy_feat = _ToyFeatureStrategy()
    toy_adapter = _ToyDistogramAdapter()
    opt_loss = _make_nonlinear_multistate_opt_loss()
    eval_loss = _make_pure_hard_eval_loss(direction="minimize")
    optimizer = SGDOptimizer(learning_rate=0.2, momentum=0.5)
    cfg = RunConfig(
        root_seed=101,
        precision_policy=policy,
        eval_atomic_feature_mode="dynamic_argmax",
        eval_recycle_count=0,
        eval_rng_policy="fixed",
        vjp_mode="two_pass",
        retain_distograms=True,
    )

    res = run_in_memory(
        prepared,
        schedule=schedule,
        opt_loss_fn=opt_loss,
        eval_loss_fn=eval_loss,
        optimizer=optimizer,
        adapter=toy_adapter,
        config=cfg,
        representation=spy_rep,
        feature_strategy=toy_feat,
    )

    assert res.run_status == RunStatus.COMPLETED
    assert len(res.commit_history) == 7
    assert [c.commit_seq for c in res.commit_history] == [0, 1, 2, 3, 4, 5, 6]
    assert [c.source_step for c in res.commit_history] == [0, 1, 2, 3, 4, 5, 6]
    assert len(res.opt_history) == 6
    assert [o.source_step for o in res.opt_history] == [0, 1, 2, 3, 4, 5]
    assert [o.seq_rep_mode for o in res.opt_history] == ["logits", "logits", "soft", "soft", "hard", "hard"]
    assert [o.atomic_feature_mode for o in res.opt_history] == [
        "fixed_x", "fixed_x", "dynamic_argmax", "dynamic_argmax", "dynamic_argmax", "dynamic_argmax"
    ]
    assert res.engine_result.final_loop_state.schedule_state.is_terminal is True
    assert res.engine_result.final_loop_state.step_index == 6
    assert res.final_eval.commit_seq == 6

    # project_hard MUST be called EXACTLY N+1 = 7 times (k=0..6), NEVER duplicated!
    assert len(spy_rep.project_calls) == 7
    assert [step for step, _, _ in spy_rep.project_calls] == [0, 1, 2, 3, 4, 5, 6]

    projected_by_step = {step: dig for step, _, dig in spy_rep.project_calls}
    for apply_step, apply_dig, rep_key in spy_rep.apply_calls:
        assert apply_dig == projected_by_step[apply_step]
        assert rep_key is not None

    for ev in res.commit_history:
        assert ev.candidate.state_chain_seqs["state_holo"]["chain_fixed_head"][0] == "A"
        assert ev.candidate.state_chain_seqs["state_holo"]["chain_design_tail"][2] == "I"
        assert ev.candidate.state_chain_seqs["state_apo"]["chain_fixed_head"] == "LMN"
        assert ev.candidate.state_chain_seqs["state_apo"]["chain_design_tail"][3] == "S"
        assert isinstance(ev.distogram_refs["state_holo"].logits, np.ndarray)

    # Zero-step schedule (N=0) also obeys closed interval [0, 0].
    sched_zero = constant_schedule(
        total_steps=0,
        atomic_feature_mode="fixed_x",
        rep_params=SeqRepresentationParams(mode="soft", soft_weight=1.0, hard_weight=0.0),
    )
    res_zero = run_in_memory(
        prepared,
        schedule=sched_zero,
        opt_loss_fn=opt_loss,
        eval_loss_fn=eval_loss,
        optimizer=SGDOptimizer(learning_rate=0.1),
        adapter=_ToyDistogramAdapter(),
        config=cfg,
        feature_strategy=_ToyFeatureStrategy(),
    )
    assert res_zero.run_status == RunStatus.COMPLETED
    assert len(res_zero.commit_history) == 1
    assert len(res_zero.opt_history) == 0
    assert res_zero.final_eval.commit_seq == 0
    assert res_zero.best_eval.commit_seq == 0


# ---------------------------------------------------------------------------
# 3. Pure-hard isolation, earliest-tie best, soft-loss exclusion, dedup cache
# ---------------------------------------------------------------------------

def test_pure_hard_isolation_earliest_tie_and_dedup_cache_policies() -> None:
    """Verify soft loss never affects best, earliest tie wins, and fixed vs per_step caching."""
    policy = PrecisionPolicy.fp64_unit()
    prepared = _make_multistate_toy_problem(policy=policy)

    sched = constant_schedule(
        total_steps=3,
        atomic_feature_mode="fixed_x",
        rep_params=SeqRepresentationParams(mode="soft", soft_weight=1.0, hard_weight=0.0),
        learning_rate=0.0,
    )
    poison_opt_loss = _make_nonlinear_multistate_opt_loss(poison_offset=-1e6)

    for direction in ("minimize", "maximize"):
        eval_loss = _make_pure_hard_eval_loss(direction=direction)
        adapter = _ToyDistogramAdapter(rng_sensitive=True)
        cache = HardEvalDedupCache()
        cfg = RunConfig(
            root_seed=7,
            precision_policy=policy,
            eval_atomic_feature_mode="fixed_x",
            eval_rng_policy="fixed",
        )
        res = run_in_memory(
            prepared,
            schedule=sched,
            opt_loss_fn=poison_opt_loss,
            eval_loss_fn=eval_loss,
            optimizer=SGDOptimizer(learning_rate=0.0),
            adapter=adapter,
            config=cfg,
            feature_strategy=_ToyFeatureStrategy(),
            hard_eval_cache=cache,
        )
        assert [c.commit_seq for c in res.commit_history] == [0, 1, 2, 3]
        assert res.commit_history[0].cache_hit is False
        assert all(c.cache_hit is True for c in res.commit_history[1:])
        assert cache.misses == 1 and cache.hits == 3
        assert res.final_eval.commit_seq == 3
        assert res.best_eval.commit_seq == 0
        assert all(o.opt_loss < -1e5 for o in res.opt_history)
        assert res.best_eval.eval_score > -100.0

    # eval_rng_policy == "per_step": NEVER hits cache even for identical candidate!
    eval_loss_ps = _make_pure_hard_eval_loss(direction="minimize")
    adapter_ps = _ToyDistogramAdapter(rng_sensitive=True)
    cache_ps = HardEvalDedupCache()
    cfg_ps = RunConfig(
        root_seed=7,
        precision_policy=policy,
        eval_atomic_feature_mode="fixed_x",
        eval_rng_policy="per_step",
    )
    res_ps = run_in_memory(
        prepared,
        schedule=sched,
        opt_loss_fn=poison_opt_loss,
        eval_loss_fn=eval_loss_ps,
        optimizer=SGDOptimizer(learning_rate=0.0),
        adapter=adapter_ps,
        config=cfg_ps,
        feature_strategy=_ToyFeatureStrategy(),
        hard_eval_cache=cache_ps,
    )
    assert all(c.cache_hit is False for c in res_ps.commit_history)
    assert cache_ps.hits == 0
    scores_ps = [c.eval_score for c in res_ps.commit_history]
    assert len(set(round(s, 10) for s in scores_ps)) == 4

    # Identical vars with schedule-changed aa_bias -> different H_0 vs H_1 -> both evaluated!
    bias_a = jnp.zeros((20,), dtype=jnp.float64).at[0].set(20.0)
    bias_b = jnp.zeros((20,), dtype=jnp.float64).at[19].set(20.0)
    sched_bias = PhasedSchedule(
        phases=(
            SchedulePhaseSpec(
                phase_id="bias_a",
                steps=1,
                atomic_feature_mode="fixed_x",
                soft_weight=1.0,
                hard_weight=0.0,
                aa_bias=bias_a,
                learning_rate=0.0,
            ),
            SchedulePhaseSpec(
                phase_id="bias_b",
                steps=1,
                atomic_feature_mode="fixed_x",
                soft_weight=1.0,
                hard_weight=0.0,
                aa_bias=bias_b,
                learning_rate=0.0,
            ),
        )
    )
    cache_bias = CoreHardEvalCache()
    res_bias = run_in_memory(
        prepared,
        schedule=sched_bias,
        opt_loss_fn=poison_opt_loss,
        eval_loss_fn=_make_pure_hard_eval_loss(direction="minimize"),
        optimizer=SGDOptimizer(learning_rate=0.0),
        adapter=_ToyDistogramAdapter(),
        config=RunConfig(root_seed=9, precision_policy=policy, eval_atomic_feature_mode="fixed_x"),
        feature_strategy=_ToyFeatureStrategy(),
        hard_eval_cache=cache_bias,
    )
    assert res_bias.commit_history[0].candidate.var_seqs["v_short"] == "AA"
    assert res_bias.commit_history[1].candidate.var_seqs["v_short"] == "VV"
    assert res_bias.commit_history[1].cache_hit is False
    assert res_bias.commit_history[0].candidate.seq_digest != res_bias.commit_history[1].candidate.seq_digest


# ---------------------------------------------------------------------------
# 4. Hooks (checkpoint + stop), resume equivalence, and protocol mismatch guard
# ---------------------------------------------------------------------------

def test_hooks_checkpoint_stop_and_exact_resume_equivalence() -> None:
    """Verify continuous 0..5 == split 0..2 + resume 2..5 with zero double-advance/re-projection."""
    policy = PrecisionPolicy.fp64_unit()
    prepared = _make_multistate_toy_problem(policy=policy)
    schedule = PhasedSchedule(
        phases=(
            SchedulePhaseSpec(
                phase_id="phase_soft",
                steps=3,
                atomic_feature_mode="fixed_x",
                soft_weight=1.0,
                hard_weight=0.0,
                temperature=ParamCurve(start=1.0, end=0.3, curve="linear"),
                learning_rate=0.3,
            ),
            SchedulePhaseSpec(
                phase_id="phase_hard",
                steps=2,
                atomic_feature_mode="dynamic_argmax",
                soft_weight=1.0,
                hard_weight=1.0,
                temperature=0.3,
                learning_rate=0.15,
            ),
        )
    )
    opt_loss = _make_nonlinear_multistate_opt_loss()
    eval_loss = _make_pure_hard_eval_loss(direction="minimize")
    cfg = RunConfig(
        root_seed=314,
        precision_policy=policy,
        eval_atomic_feature_mode="dynamic_argmax",
        eval_rng_policy="fixed",
        vjp_mode="joint",
    )

    cont = run_in_memory(
        prepared,
        schedule=schedule,
        opt_loss_fn=opt_loss,
        eval_loss_fn=eval_loss,
        optimizer=AdamOptimizer(learning_rate=0.2),
        adapter=_ToyDistogramAdapter(),
        config=cfg,
        feature_strategy=_ToyFeatureStrategy(),
    )
    assert cont.run_status == RunStatus.COMPLETED
    assert len(cont.commit_history) == 6

    hooks_p1 = InMemoryHooks(checkpoint_at_commits=[2], stop_after_commit=2)
    adam_p1 = AdamOptimizer(learning_rate=0.2)
    part1 = run_in_memory(
        prepared,
        schedule=schedule,
        opt_loss_fn=opt_loss,
        eval_loss_fn=eval_loss,
        optimizer=adam_p1,
        adapter=_ToyDistogramAdapter(),
        config=cfg,
        feature_strategy=_ToyFeatureStrategy(),
        hooks=hooks_p1,
    )
    assert part1.run_status == RunStatus.STOPPED
    assert part1.engine_result.checkpoint_commits == (2,)
    assert len(hooks_p1.checkpoint_states) == 1
    assert len(part1.commit_history) == 3
    snap2 = hooks_p1.checkpoint_states[0]
    assert snap2.commit_seq == 2 and snap2.step_index == 2

    host_opt_payload = adam_p1.serialize_state(snap2.optimizer_state)
    adam_p2 = AdamOptimizer(learning_rate=0.2)
    restored_opt_state = adam_p2.deserialize_state(host_opt_payload, prepared.design_space, policy)
    restored_loop_state = dataclasses.replace(snap2, optimizer_state=restored_opt_state)

    spy_rep_p2 = _SpyRepresentation(SequenceRepresentation(prepared.design_space))
    part2 = run_in_memory(
        prepared,
        schedule=schedule,
        opt_loss_fn=opt_loss,
        eval_loss_fn=eval_loss,
        optimizer=adam_p2,
        adapter=_ToyDistogramAdapter(),
        config=cfg,
        representation=spy_rep_p2,
        feature_strategy=_ToyFeatureStrategy(),
        initial_loop_state=restored_loop_state,
        parent_history=part1.commit_history,
    )
    assert part2.run_status == RunStatus.COMPLETED
    assert [step for step, _, _ in spy_rep_p2.project_calls] == [3, 4, 5]
    assert len(part2.commit_history) == 6
    assert [c.commit_seq for c in part2.commit_history] == [0, 1, 2, 3, 4, 5]

    for c_cont, c_res in zip(cont.commit_history, part2.commit_history):
        assert c_res.candidate.seq_digest == c_cont.candidate.seq_digest
        assert abs(c_res.eval_score - c_cont.eval_score) <= 1e-12
    assert part2.final_eval.commit_seq == cont.final_eval.commit_seq
    assert part2.best_eval.commit_seq == cont.best_eval.commit_seq
    for vid in prepared.design_space.vars:
        np.testing.assert_allclose(
            np.asarray(part2.engine_result.final_loop_state.design_vars[vid]),
            np.asarray(cont.engine_result.final_loop_state.design_vars[vid]),
            atol=1e-12,
            rtol=1e-12,
        )

    bad_cfg = RunConfig(
        root_seed=314,
        precision_policy=policy,
        eval_atomic_feature_mode="fixed_x",
        eval_rng_policy="fixed",
    )
    with pytest.raises(HallucinationLabError) as exc_proto:
        run_in_memory(
            prepared,
            schedule=schedule,
            opt_loss_fn=opt_loss,
            eval_loss_fn=eval_loss,
            optimizer=adam_p2,
            adapter=_ToyDistogramAdapter(),
            config=bad_cfg,
            feature_strategy=_ToyFeatureStrategy(),
            initial_loop_state=restored_loop_state,
            parent_history=part1.commit_history,
        )
    assert exc_proto.value.diagnostic.code == ErrorCode.INTEGRITY


# ---------------------------------------------------------------------------
# 5. Custom Loss, custom Optimizer, AdaptiveSchedule, and standalone APIs
# ---------------------------------------------------------------------------

class _CustomSignOptimizer(OptimizerProtocol):
    """User-defined custom Optimizer reading StepObs (no core modification required)."""

    def __init__(self, base_lr: float = 0.1) -> None:
        self._meta = OptimizerMetadata(
            optimizer_id="user_custom_sign",
            optimizer_version="0.1",
            state_version=1,
            params={"base_lr": float(base_lr)},
            restore_compatibility="exact_v1",
        )
        self.observed_steps: list[int] = []

    @property
    def metadata(self) -> OptimizerMetadata:
        return self._meta

    def init(self, design_vars, design_space, precision_policy) -> OptimizerState:
        return OptimizerState(
            optimizer_id=self._meta.optimizer_id,
            optimizer_version=self._meta.optimizer_version,
            state_version=self._meta.state_version,
            step=0,
            payload={"last_loss": None},
        )

    def step(self, design_vars, grads, state, sched_opt_params, rng_key, obs=None):
        if obs is not None:
            self.observed_steps.append(obs.step_index)
        lr = float(sched_opt_params.get("learning_rate", self._meta.params["base_lr"]))
        lr_scale = float(sched_opt_params.get("lr_scale", 1.0))
        eff_lr = lr * lr_scale
        new_vars = {
            vid: jnp.asarray(design_vars[vid])
            - jnp.asarray(eff_lr, dtype=jnp.asarray(design_vars[vid]).dtype)
            * jnp.sign(jnp.asarray(grads[vid]))
            for vid in design_vars
        }
        new_state = OptimizerState(
            optimizer_id=state.optimizer_id,
            optimizer_version=state.optimizer_version,
            state_version=state.state_version,
            step=state.step + 1,
            payload={"last_loss": None if obs is None else float(obs.total_loss)},
        )
        return new_vars, new_state, {"effective_lr": eff_lr}

    def serialize_state(self, state: OptimizerState) -> Mapping[str, Any]:
        return {"step": state.step, "last_loss": state.payload["last_loss"]}

    def deserialize_state(self, host_payload, design_space, precision_policy) -> OptimizerState:
        return OptimizerState(
            optimizer_id=self._meta.optimizer_id,
            optimizer_version=self._meta.optimizer_version,
            state_version=self._meta.state_version,
            step=int(host_payload["step"]),
            payload={"last_loss": host_payload["last_loss"]},
        )


def test_custom_extensions_adaptive_schedule_check_and_standalone_score() -> None:
    """Verify check_problem, score_candidate (0-var & explicit var), and custom Optimizer/Loss."""
    policy = PrecisionPolicy.fp64_unit()
    prepared = _make_multistate_toy_problem(policy=policy)
    eval_loss = _make_pure_hard_eval_loss(direction="minimize")
    opt_loss = _make_nonlinear_multistate_opt_loss()
    custom_opt = _CustomSignOptimizer(base_lr=0.12)
    base_sched = constant_schedule(
        total_steps=4,
        atomic_feature_mode="fixed_x",
        rep_params=SeqRepresentationParams(mode="soft", soft_weight=1.0, hard_weight=0.0),
        learning_rate=0.12,
    )
    adaptive_sched = AdaptivePlateauSchedule(
        base_sched,
        patience=1,
        decay_factor=0.5,
        min_lr_multiplier=0.05,
    )
    cfg = RunConfig(root_seed=55, precision_policy=policy, eval_atomic_feature_mode="fixed_x")

    chk = check_problem(
        prepared,
        config=cfg,
        operation="run",
        opt_loss_fn=opt_loss,
        eval_loss_fn=eval_loss,
        optimizer=custom_opt,
        schedule=adaptive_sched,
    )
    assert chk.ok is True
    assert chk.receipt.operation == "check"
    assert chk.receipt.run_id is None
    assert chk.receipt.run_status is None

    cand = build_candidate_from_var_seqs(prepared, {"v_short": "AC", "v_long": "DEF"})
    scored = score_candidate(
        prepared,
        candidate=cand,
        eval_loss_fn=eval_loss,
        adapter=_ToyDistogramAdapter(),
        config=cfg,
        feature_strategy=_ToyFeatureStrategy(),
    )
    assert scored.receipt.operation == "score"
    assert scored.receipt.run_id is None
    assert scored.receipt.run_status is None
    assert np.isfinite(scored.candidate_eval.eval_score)
    assert "state_holo" in scored.forward_outputs

    # Zero editable variables allowed for score, rejected for run (M1-core-contracts §1).
    prepared_zero = _make_multistate_toy_problem(policy=policy, zero_vars=True)
    chk_zero_score = check_problem(prepared_zero, config=cfg, operation="score", eval_loss_fn=eval_loss)
    assert chk_zero_score.ok is True
    with pytest.raises(HallucinationLabError) as exc_zero_run:
        check_problem(prepared_zero, config=cfg, operation="run")
    assert exc_zero_run.value.diagnostic.code == ErrorCode.CONTRACT

    scored_zero = score_candidate(
        prepared_zero,
        candidate=build_fixed_candidate(prepared_zero),
        eval_loss_fn=eval_loss,
        adapter=_ToyDistogramAdapter(),
        config=cfg,
        feature_strategy=_ToyFeatureStrategy(),
    )
    assert np.isfinite(scored_zero.candidate_eval.eval_score)

    run_res = run_in_memory(
        prepared,
        schedule=adaptive_sched,
        opt_loss_fn=opt_loss,
        eval_loss_fn=eval_loss,
        optimizer=custom_opt,
        adapter=_ToyDistogramAdapter(),
        config=cfg,
        feature_strategy=_ToyFeatureStrategy(),
    )
    assert run_res.run_status == RunStatus.COMPLETED
    assert custom_opt.observed_steps == [0, 1, 2, 3]
    assert len(run_res.commit_history) == 5


# ---------------------------------------------------------------------------
# 6. Strict non-finite error detection at every stage (no silent zeroing)
# ---------------------------------------------------------------------------

def test_nonfinite_errors_reported_across_all_stages() -> None:
    """Verify NaN/Inf in init_vars, forward, grads, and eval_loss all raise EXECUTION."""
    policy = PrecisionPolicy.fp64_unit()
    prepared = _make_multistate_toy_problem(policy=policy)
    sched = constant_schedule(
        total_steps=2,
        atomic_feature_mode="fixed_x",
        rep_params=SeqRepresentationParams(mode="soft", soft_weight=1.0, hard_weight=0.0),
    )
    opt_loss = _make_nonlinear_multistate_opt_loss()
    eval_loss = _make_pure_hard_eval_loss()
    cfg = RunConfig(root_seed=1, precision_policy=policy, eval_atomic_feature_mode="fixed_x")

    bad_vars = dict(prepared.init_vars)
    bad_vars["v_short"] = jnp.asarray(bad_vars["v_short"]).at[0, 0].set(jnp.nan)
    bad_prob = dataclasses.replace(prepared, init_vars=MappingProxyType(bad_vars))
    with pytest.raises(HallucinationLabError) as exc_init:
        run_in_memory(
            bad_prob,
            schedule=sched,
            opt_loss_fn=opt_loss,
            eval_loss_fn=eval_loss,
            optimizer=SGDOptimizer(learning_rate=0.1),
            adapter=_ToyDistogramAdapter(),
            config=cfg,
            feature_strategy=_ToyFeatureStrategy(),
        )
    assert exc_init.value.diagnostic.code == ErrorCode.EXECUTION
    assert exc_init.value.diagnostic.field == "init_vars.v_short"

    with pytest.raises(HallucinationLabError) as exc_fwd:
        run_in_memory(
            prepared,
            schedule=sched,
            opt_loss_fn=opt_loss,
            eval_loss_fn=eval_loss,
            optimizer=SGDOptimizer(learning_rate=0.1),
            adapter=_ToyDistogramAdapter(inject_nan_on_call=3),
            config=cfg,
            feature_strategy=_ToyFeatureStrategy(),
        )
    assert exc_fwd.value.diagnostic.code == ErrorCode.EXECUTION

    class _NanGradBackward:
        def value_and_grad(self, design_vars, **kwargs):
            loss_out, grads, grad_rec, fwds = BackwardEngine().value_and_grad(design_vars, **kwargs)
            bad_g = dict(grads)
            bad_g["v_long"] = jnp.asarray(bad_g["v_long"]).at[0, 0].set(jnp.inf)
            return loss_out, bad_g, grad_rec, fwds

    with pytest.raises(HallucinationLabError) as exc_grad:
        run_in_memory(
            prepared,
            schedule=sched,
            opt_loss_fn=opt_loss,
            eval_loss_fn=eval_loss,
            optimizer=SGDOptimizer(learning_rate=0.1),
            adapter=_ToyDistogramAdapter(),
            backward=_NanGradBackward(),
            config=cfg,
            feature_strategy=_ToyFeatureStrategy(),
        )
    assert exc_grad.value.diagnostic.code == ErrorCode.EXECUTION
    assert exc_grad.value.diagnostic.field == "grads.v_long"

    with pytest.raises(HallucinationLabError) as exc_eval:
        run_in_memory(
            prepared,
            schedule=sched,
            opt_loss_fn=opt_loss,
            eval_loss_fn=_make_pure_hard_eval_loss(return_inf=True),
            optimizer=SGDOptimizer(learning_rate=0.1),
            adapter=_ToyDistogramAdapter(),
            config=cfg,
            feature_strategy=_ToyFeatureStrategy(),
        )
    assert exc_eval.value.diagnostic.code == ErrorCode.EXECUTION


# ---------------------------------------------------------------------------
# 7. Real InputPrepare + Real FeatureStrategy wired through engine on CPU
# ---------------------------------------------------------------------------

def test_real_inputs_and_features_integration_with_engine_cpu() -> None:
    """Wire REAL core.inputs.InputPrepare + REAL core.features.FeatureStrategy into api.run_in_memory on CPU.

    NOTE: Uses toy differentiable adapter because GPU is not used in unit tests;
    real AF3 weights are tested in tests/integration/test_feature_matrix_af3.py
    and test_real_opt_loop.py.
    """
    from hallucination_lab.core.features import FeatureStrategy, StepAtomMapCache
    from hallucination_lab.core.inputs import (
        LigandChainInput,
        ProblemInputSpec,
        ProteinChainInput,
        StateInputSpec,
    )

    policy = PrecisionPolicy.fp32_verification()
    spec = ProblemInputSpec(
        states=(
            StateInputSpec(
                state_id="holo_real_inputs",
                chains=(
                    ProteinChainInput(
                        chain_id="binder",
                        sequence="ACDEFGH",
                        fixed_residues={0: "A", 6: "H"},
                    ),
                    LigandChainInput(
                        chain_id="lig_etoh",
                        ligand_spec=LigandSpec(kind="ccd", ccd_ids=("EOH",)),
                    ),
                ),
                design_bindings=(
                    DesignBinding(
                        var_id="design_core",
                        var_indices=(0, 1, 2, 3, 4),
                        chain_id="binder",
                        residue_indices=(1, 2, 3, 4, 5),
                    ),
                ),
                token_buckets=(32,),
            ),
        ),
        design_vars={"design_core": 5},
        root_seed=19,
        init_mode="random",
        precision_policy=policy,
    )

    meta = LossMetadata(
        loss_id="real_inputs_contact_loss",
        loss_version="1.0",
        params={"scale": 1.0},
        term_descriptions={"contact": "Mean distogram contact probability"},
        direction="minimize",
        comparability_scope="real_inputs_cpu_v1",
    )
    loss_fn = FunctionalLoss(
        meta,
        lambda inp: (
            jnp.mean(inp.states["holo_real_inputs"].distogram.contact_probs),
            {"contact": jnp.mean(inp.states["holo_real_inputs"].distogram.contact_probs)},
        ),
    )

    schedule = PhasedSchedule(
        phases=(
            SchedulePhaseSpec(
                phase_id="fixed_x_soft",
                steps=1,
                atomic_feature_mode="fixed_x",
                soft_weight=1.0,
                hard_weight=0.0,
                learning_rate=0.25,
            ),
            SchedulePhaseSpec(
                phase_id="dyn_hard",
                steps=1,
                atomic_feature_mode="dynamic_argmax",
                soft_weight=1.0,
                hard_weight=1.0,
                ste_backend="softmax",
                learning_rate=0.25,
            ),
        )
    )
    cfg = RunConfig(
        root_seed=19,
        precision_policy=policy,
        eval_atomic_feature_mode="dynamic_argmax",
        eval_rng_policy="fixed",
        vjp_mode="joint",
    )

    chk = check_problem(
        spec,
        config=cfg,
        operation="run",
        opt_loss_fn=loss_fn,
        eval_loss_fn=loss_fn,
        optimizer=SGDOptimizer(learning_rate=0.25),
        schedule=schedule,
    )
    assert chk.ok is True
    assert chk.prepared.state_statics["holo_real_inputs"].token_bucket == 32

    atom_cache = StepAtomMapCache()
    res = run_in_memory(
        chk.prepared,
        schedule=schedule,
        opt_loss_fn=loss_fn,
        eval_loss_fn=loss_fn,
        optimizer=SGDOptimizer(learning_rate=0.25),
        adapter=_ToyDistogramAdapter(precision_policy=policy),
        config=cfg,
        feature_strategy=FeatureStrategy(),
        atom_map_cache=atom_cache,
    )
    assert res.run_status == RunStatus.COMPLETED
    assert len(res.commit_history) == 3
    for ev in res.commit_history:
        seq = ev.candidate.state_chain_seqs["holo_real_inputs"]["binder"]
        assert len(seq) == 7
        assert seq[0] == "A" and seq[6] == "H"
    assert atom_cache.stats()["misses"] >= 2


# ---------------------------------------------------------------------------
# 8. Optimization loss direction contract (M1-core-contracts §3)
# ---------------------------------------------------------------------------

def test_opt_loss_maximize_rejected_before_any_model_call() -> None:
    """opt_loss.metadata.direction='maximize' MUST raise CONTRACT before ANY adapter/model call.

    Pure-hard evaluation (check_problem(operation='score') / score_candidate)
    MUST continue to accept direction='maximize'.
    """
    from hallucination_lab.core.engine import run_loop
    from hallucination_lab.core.multistate import MultistateBinder

    policy = PrecisionPolicy.fp64_unit()
    prepared = _make_multistate_toy_problem(policy=policy)
    max_loss = _make_pure_hard_eval_loss(direction="maximize")
    sched = constant_schedule(
        total_steps=2,
        atomic_feature_mode="fixed_x",
        rep_params=SeqRepresentationParams(mode="soft", soft_weight=1.0, hard_weight=0.0),
    )
    cfg = RunConfig(root_seed=17, precision_policy=policy, eval_atomic_feature_mode="fixed_x")

    # 1. check_problem rejects maximize opt_loss with CONTRACT and clear -F/minimize guidance
    with pytest.raises(HallucinationLabError) as exc_chk:
        check_problem(
            prepared,
            config=cfg,
            operation="run",
            opt_loss_fn=max_loss,
            eval_loss_fn=max_loss,
            optimizer=SGDOptimizer(learning_rate=0.1),
            schedule=sched,
        )
    assert exc_chk.value.diagnostic.code == ErrorCode.CONTRACT
    assert exc_chk.value.diagnostic.field == "opt_loss_fn.metadata.direction"
    assert "-F" in exc_chk.value.diagnostic.message
    assert "minimize" in exc_chk.value.diagnostic.message

    # 2. run_in_memory rejects BEFORE any adapter.forward or project_hard call
    spy_adapter = _ToyDistogramAdapter()
    spy_rep = _SpyRepresentation(SequenceRepresentation(prepared.design_space))
    with pytest.raises(HallucinationLabError) as exc_api:
        run_in_memory(
            prepared,
            schedule=sched,
            opt_loss_fn=max_loss,
            eval_loss_fn=max_loss,
            optimizer=SGDOptimizer(learning_rate=0.1),
            adapter=spy_adapter,
            config=cfg,
            representation=spy_rep,
            feature_strategy=_ToyFeatureStrategy(),
        )
    assert exc_api.value.diagnostic.code == ErrorCode.CONTRACT
    assert exc_api.value.diagnostic.field == "opt_loss_fn.metadata.direction"
    assert spy_adapter.call_count == 0
    assert spy_rep.project_calls == []

    # 3. Direct core.engine.run_loop rejects BEFORE any adapter.forward or project_hard call
    eval_proto = cfg.build_eval_protocol(max_loss.metadata)
    with pytest.raises(HallucinationLabError) as exc_core:
        run_loop(
            prepared=prepared,
            schedule=sched,
            representation=spy_rep,
            binder=MultistateBinder(),
            feature_strategy=_ToyFeatureStrategy(),
            adapter=spy_adapter,
            opt_loss_fn=max_loss,
            eval_loss_fn=max_loss,
            optimizer=SGDOptimizer(learning_rate=0.1),
            backward=BackwardEngine(),
            eval_protocol=eval_proto,
            precision_policy=policy,
            root_seed=17,
        )
    assert exc_core.value.diagnostic.code == ErrorCode.CONTRACT
    assert exc_core.value.diagnostic.field == "opt_loss_fn.metadata.direction"
    assert spy_adapter.call_count == 0
    assert spy_rep.project_calls == []

    # 4. Pure-hard evaluation (check score & score_candidate) STILL accepts direction='maximize'
    chk_score = check_problem(prepared, config=cfg, operation="score", eval_loss_fn=max_loss)
    assert chk_score.ok is True
    cand = build_candidate_from_var_seqs(prepared, {"v_short": "AC", "v_long": "DEF"})
    scored = score_candidate(
        prepared,
        candidate=cand,
        eval_loss_fn=max_loss,
        adapter=_ToyDistogramAdapter(),
        config=cfg,
        feature_strategy=_ToyFeatureStrategy(),
    )
    assert scored.candidate_eval.eval_direction == "maximize"
    assert np.isfinite(scored.candidate_eval.eval_score)


def test_explicit_neg_f_minimize_opt_with_separate_pos_f_maximize_hard_ranking() -> None:
    """Explicit -F (direction='minimize') opt + independent +F (direction='maximize') hard ranking."""
    policy = PrecisionPolicy.fp64_unit()
    prepared = _make_multistate_toy_problem(policy=policy)

    def _raw_f(inp: LossInput):
        c_h = jnp.mean(inp.states["state_holo"].distogram.contact_probs)
        c_a = jnp.mean(inp.states["state_apo"].distogram.contact_probs)
        return c_h + jnp.asarray(0.5, dtype=c_h.dtype) * c_a

    # Explicit optimization wrapper returning -F with its own identity/params/terms & direction='minimize'
    opt_neg_f = FunctionalLoss(
        LossMetadata(
            loss_id="user_neg_f_opt_wrapper",
            loss_version="1.0",
            params={"sign": -1.0},
            term_descriptions={"neg_f": "Explicit negated objective -F for minimization"},
            direction="minimize",
            comparability_scope="user_neg_f_opt_v1",
        ),
        lambda inp: (-_raw_f(inp), {"neg_f": -_raw_f(inp)}),
    )
    # Separate pure-hard evaluation loss returning raw +F with direction='maximize'
    eval_pos_f = FunctionalLoss(
        LossMetadata(
            loss_id="user_pos_f_hard_eval",
            loss_version="1.0",
            params={"sign": 1.0},
            term_descriptions={"pos_f": "Raw objective +F maximized under pure-hard EvalProtocol"},
            direction="maximize",
            comparability_scope="user_pos_f_eval_v1",
        ),
        lambda inp: (_raw_f(inp), {"pos_f": _raw_f(inp)}),
    )

    sched = constant_schedule(
        total_steps=4,
        atomic_feature_mode="fixed_x",
        rep_params=SeqRepresentationParams(mode="soft", soft_weight=1.0, hard_weight=0.0),
        learning_rate=0.5,
    )
    cfg = RunConfig(
        root_seed=23,
        precision_policy=policy,
        eval_atomic_feature_mode="fixed_x",
        eval_rng_policy="fixed",
    )

    res = run_in_memory(
        prepared,
        schedule=sched,
        opt_loss_fn=opt_neg_f,
        eval_loss_fn=eval_pos_f,
        optimizer=AdamOptimizer(learning_rate=0.5),
        adapter=_ToyDistogramAdapter(),
        config=cfg,
        feature_strategy=_ToyFeatureStrategy(),
    )

    assert res.run_status == RunStatus.COMPLETED
    assert res.eval_protocol.eval_direction == "maximize"
    # opt_history preserves raw minimized -F scalar (negative because F > 0) and decreases cleanly
    assert all(o.opt_loss < 0.0 for o in res.opt_history)
    assert res.opt_history[-1].opt_loss < res.opt_history[0].opt_loss
    # Pure-hard eval_scores are positive +F and best_eval picks maximum +F (earliest tie on equality)
    eval_scores = [c.eval_score for c in res.commit_history]
    assert all(s > 0.0 for s in eval_scores)
    max_score = max(eval_scores)
    expected_best_commit = next(c.commit_seq for c in res.commit_history if c.eval_score == max_score)
    assert res.best_eval.commit_seq == expected_best_commit
    assert res.best_eval.eval_score == max_score
    assert res.best_eval.eval_score >= res.commit_history[0].eval_score


def test_custom_optimizer_receives_exact_raw_gradient_and_allows_non_descent_update() -> None:
    """Custom optimizer receives exact raw gradient and retains arbitrary non-descent update freedom."""
    from hallucination_lab.core.engine import derive_step_rng_bundle
    from hallucination_lab.core.multistate import MultistateBinder

    policy = PrecisionPolicy.fp64_unit()
    prepared = _make_multistate_toy_problem(policy=policy)
    opt_loss = _make_nonlinear_multistate_opt_loss()
    eval_loss = _make_pure_hard_eval_loss(direction="minimize")

    class _RawGradAscentOptimizer(OptimizerProtocol):
        """Intentionally performs gradient ASCENT (non-descent) while recording raw grads."""

        def __init__(self, step_size: float = 0.5) -> None:
            self._step_size = float(step_size)
            self._meta = OptimizerMetadata(
                optimizer_id="user_non_descent_ascent",
                optimizer_version="1.0",
                state_version=1,
                params={"step_size": self._step_size},
                restore_compatibility="exact_v1",
            )
            self.recorded_grads: list[dict[str, np.ndarray]] = []
            self.recorded_obs_losses: list[float] = []

        @property
        def metadata(self) -> OptimizerMetadata:
            return self._meta

        def init(self, design_vars, design_space, precision_policy) -> OptimizerState:
            return OptimizerState(
                optimizer_id=self._meta.optimizer_id,
                optimizer_version=self._meta.optimizer_version,
                state_version=self._meta.state_version,
                step=0,
                payload={},
            )

        def step(self, design_vars, grads, state, sched_opt_params, rng_key, obs=None):
            self.recorded_grads.append({k: np.asarray(v, dtype=np.float64).copy() for k, v in grads.items()})
            if obs is not None:
                self.recorded_obs_losses.append(float(obs.total_loss))
            # Intentional ASCENT (+ step_size * g) to prove engine has NO forced per-step-descent guard!
            new_vars = {
                vid: jnp.asarray(design_vars[vid])
                + jnp.asarray(self._step_size, dtype=jnp.asarray(design_vars[vid]).dtype)
                * jnp.asarray(grads[vid])
                for vid in design_vars
            }
            new_state = OptimizerState(
                optimizer_id=state.optimizer_id,
                optimizer_version=state.optimizer_version,
                state_version=state.state_version,
                step=state.step + 1,
                payload={},
            )
            return new_vars, new_state, {"direction": "ascent_non_descent"}

        def serialize_state(self, state: OptimizerState) -> Mapping[str, Any]:
            return {"step": state.step}

        def deserialize_state(self, host_payload, design_space, precision_policy) -> OptimizerState:
            return OptimizerState(
                optimizer_id=self._meta.optimizer_id,
                optimizer_version=self._meta.optimizer_version,
                state_version=self._meta.state_version,
                step=int(host_payload["step"]),
                payload={},
            )

    sched = constant_schedule(
        total_steps=2,
        atomic_feature_mode="fixed_x",
        rep_params=SeqRepresentationParams(mode="soft", soft_weight=1.0, hard_weight=0.0),
    )
    cfg = RunConfig(root_seed=88, precision_policy=policy, eval_atomic_feature_mode="fixed_x")
    custom_opt = _RawGradAscentOptimizer(step_size=0.5)
    res = run_in_memory(
        prepared,
        schedule=sched,
        opt_loss_fn=opt_loss,
        eval_loss_fn=eval_loss,
        optimizer=custom_opt,
        adapter=_ToyDistogramAdapter(),
        config=cfg,
        feature_strategy=_ToyFeatureStrategy(),
    )
    assert res.run_status == RunStatus.COMPLETED
    assert len(custom_opt.recorded_grads) == 2

    # Independently compute step-0 raw gradient directly via BackwardEngine and verify EXACT match (0.0 diff)
    s0 = sched.initial_state()
    state_ids = tuple(sorted(prepared.topology_maps.keys()))
    k0 = derive_step_rng_bundle(88, 0, state_ids)
    rep = SequenceRepresentation(prepared.design_space)
    feat = _ToyFeatureStrategy()
    h0 = rep.project_hard(
        prepared.init_vars,
        prepared.design_space,
        prepared.state_statics,
        prepared.topology_maps,
        s0,
        k0.rep_key,
        k0.rep_key_digest,
    )
    idents = {sid: feat.build_model_identity(prepared.state_statics[sid], prepared.topology_maps[sid], h0) for sid in state_ids}
    amaps = {sid: feat.prepare_atom_map(prepared.state_statics[sid], prepared.topology_maps[sid], h0, s0.atomic_feature_mode) for sid in state_ids}
    ref_loss_out, ref_grads, _, _ = BackwardEngine().value_and_grad(
        prepared.init_vars,
        prepared=prepared,
        sched_state=s0,
        hard_decision=h0,
        atom_maps=amaps,
        identities=idents,
        model_keys=k0.model_keys,
        rep_key=k0.rep_key,
        representation=rep,
        binder=MultistateBinder(),
        feature_strategy=feat,
        adapter=_ToyDistogramAdapter(),
        loss_fn=opt_loss,
    )
    for vid in prepared.design_space.vars:
        max_diff = float(np.max(np.abs(custom_opt.recorded_grads[0][vid] - np.asarray(ref_grads[vid], dtype=np.float64))))
        assert max_diff == 0.0, f"Custom optimizer grad altered for {vid}: max_diff={max_diff}"
    assert custom_opt.recorded_obs_losses[0] == float(ref_loss_out.total_loss)
    # Ascent step strictly increased opt_loss without being blocked by any forced descent guard
    assert res.opt_history[1].opt_loss > res.opt_history[0].opt_loss
# ---------------------------------------------------------------------------
# 8. Shared pure-stdlib result rules, resume completeness, and cache isolation
# ---------------------------------------------------------------------------


def test_shared_result_rules_identity_and_comparator_parity() -> None:
    """Core engine and results MUST share one authoritative implementation (no duplicate copies)."""
    import hallucination_lab.contracts as contracts_mod
    import hallucination_lab.core.engine as engine_mod
    import hallucination_lab.results as results_mod

    assert engine_mod.CoreHardEvalPayload is contracts_mod.HardEvalPayload
    assert results_mod.HardEvalPayload is contracts_mod.HardEvalPayload
    assert engine_mod.CoreHardEvalCache is contracts_mod.HardEvalDedupCache
    assert results_mod.HardEvalDedupCache is contracts_mod.HardEvalDedupCache
    assert engine_mod.is_better_candidate_eval is contracts_mod.is_better_candidate
    assert results_mod.is_better_candidate is contracts_mod.is_better_candidate

    policy = PrecisionPolicy.fp64_unit()
    prepared = _make_multistate_toy_problem(policy=policy)
    from hallucination_lab.api import build_candidate_from_var_seqs

    c0 = build_candidate_from_var_seqs(prepared, {"v_short": "AA", "v_long": "AAA"})
    c1 = build_candidate_from_var_seqs(prepared, {"v_short": "CC", "v_long": "AAA"})
    c2 = build_candidate_from_var_seqs(prepared, {"v_short": "DD", "v_long": "AAA"})

    state_ids = tuple(sorted(prepared.state_statics.keys()))
    topo = {sid: f"topo_{sid}" for sid in state_ids}
    atom = {sid: f"atom_{sid}" for sid in state_ids}
    ident = {sid: f"ident_{sid}" for sid in state_ids}

    for direction, scores, expected_best_seq in (
        ("minimize", (2.0, 1.0, 1.0), 1),  # exact tie at commit 1 vs 2 -> earliest (1) wins
        ("maximize", (1.0, 3.0, 3.0), 1),  # exact tie at commit 1 vs 2 -> earliest (1) wins
    ):
        proto = EvalProtocol(
            atomic_feature_mode="dynamic_argmax",
            recycle_count=0,
            eval_rng_policy="fixed",
            eval_direction=direction,  # type: ignore[arg-type]
            precision_policy=policy,
            loss_id=f"shared_cmp_{direction}",
            loss_version="1.0",
            loss_params={},
            comparability_scope="shared_cmp_scope",
        )
        evs = [
            CandidateEval(
                commit_seq=seq,
                source_step=seq,
                candidate=cand_i,
                eval_score=sc,
                eval_terms={"score": sc},
                eval_direction=direction,  # type: ignore[arg-type]
                eval_protocol_digest=proto.eval_protocol_digest,
                topology_digests=topo,
                atom_map_digests=atom,
                identity_digests=ident,
            )
            for seq, (cand_i, sc) in enumerate(zip((c0, c1, c2), scores))
        ]
        # Pairwise tie-break parity through both engine and results
        assert engine_mod.is_better_candidate_eval(evs[1], evs[0]) is True
        assert results_mod.is_better_candidate(evs[1], evs[0]) is True
        assert engine_mod.is_better_candidate_eval(evs[2], evs[1]) is False
        assert results_mod.is_better_candidate(evs[2], evs[1]) is False
        assert engine_mod.is_better_candidate_eval(evs[1], evs[2]) is True

        final_sel, best_sel = contracts_mod.select_final_and_best(
            evs,
            proto,
            expected_alphabet_digest=prepared.design_space.alphabet_digest,
            expected_state_ids=state_ids,
        )
        tracker = results_mod.ResultTracker(
            proto,
            alphabet_digest=prepared.design_space.alphabet_digest,
            expected_state_ids=state_ids,
        )
        for ev in evs:
            tracker.record_commit(ev)
        assert final_sel.commit_seq == 2
        assert best_sel.commit_seq == expected_best_seq
        assert tracker.final_eval is not None and tracker.final_eval.commit_seq == final_sel.commit_seq
        assert tracker.best_eval is not None and tracker.best_eval.commit_seq == best_sel.commit_seq

    # Protocol / direction mismatch in comparator MUST fail cleanly with CONTRACT
    proto_min = EvalProtocol(
        atomic_feature_mode="dynamic_argmax",
        recycle_count=0,
        eval_rng_policy="fixed",
        eval_direction="minimize",
        precision_policy=policy,
        loss_id="cmp_min",
        loss_version="1.0",
        loss_params={},
    )
    proto_max = EvalProtocol(
        atomic_feature_mode="dynamic_argmax",
        recycle_count=0,
        eval_rng_policy="fixed",
        eval_direction="maximize",
        precision_policy=policy,
        loss_id="cmp_max",
        loss_version="1.0",
        loss_params={},
    )
    ev_min = CandidateEval(
        commit_seq=0,
        source_step=0,
        candidate=c0,
        eval_score=1.0,
        eval_terms={"s": 1.0},
        eval_direction="minimize",
        eval_protocol_digest=proto_min.eval_protocol_digest,
        topology_digests=topo,
        atom_map_digests=atom,
        identity_digests=ident,
    )
    ev_max = CandidateEval(
        commit_seq=1,
        source_step=1,
        candidate=c1,
        eval_score=1.0,
        eval_terms={"s": 1.0},
        eval_direction="maximize",
        eval_protocol_digest=proto_max.eval_protocol_digest,
        topology_digests=topo,
        atom_map_digests=atom,
        identity_digests=ident,
    )
    with pytest.raises(HallucinationLabError) as exc_proto:
        engine_mod.is_better_candidate_eval(ev_max, ev_min)
    assert exc_proto.value.diagnostic.code == ErrorCode.CONTRACT

    ev_same_proto_bad_dir = dataclasses.replace(ev_min, commit_seq=1, eval_direction="maximize")
    with pytest.raises(HallucinationLabError) as exc_dir:
        engine_mod.is_better_candidate_eval(ev_same_proto_bad_dir, ev_min)
    assert exc_dir.value.diagnostic.code == ErrorCode.CONTRACT


def test_shared_validator_rejects_nonfinite_and_wrong_state_digest_sets() -> None:
    """Reject non-finite score/terms and mismatched/missing/extra state digest key sets."""
    from hallucination_lab.api import build_candidate_from_var_seqs
    from hallucination_lab.contracts import HardEvalPayload, validate_candidate_eval
    from hallucination_lab.core.engine import CoreHardEvalCache, is_better_candidate_eval

    policy = PrecisionPolicy.fp64_unit()
    prepared = _make_multistate_toy_problem(policy=policy)
    cand = build_candidate_from_var_seqs(prepared, {"v_short": "AA", "v_long": "AAA"})
    state_ids = tuple(sorted(prepared.state_statics.keys()))
    assert len(state_ids) == 2

    proto = EvalProtocol(
        atomic_feature_mode="dynamic_argmax",
        recycle_count=0,
        eval_rng_policy="fixed",
        eval_direction="minimize",
        precision_policy=policy,
        loss_id="shared_val_test",
        loss_version="1.0",
        loss_params={},
    )
    good_topo = {sid: f"topo_{sid}" for sid in state_ids}
    good_atom = {sid: f"atom_{sid}" for sid in state_ids}
    good_ident = {sid: f"ident_{sid}" for sid in state_ids}

    good_ev = CandidateEval(
        commit_seq=0,
        source_step=0,
        candidate=cand,
        eval_score=1.25,
        eval_terms={"t1": 1.25},
        eval_direction="minimize",
        eval_protocol_digest=proto.eval_protocol_digest,
        topology_digests=good_topo,
        atom_map_digests=good_atom,
        identity_digests=good_ident,
    )
    validate_candidate_eval(
        good_ev,
        proto,
        expected_alphabet_digest=prepared.design_space.alphabet_digest,
        expected_state_ids=state_ids,
    )

    # 1) Non-finite eval_score and eval_terms
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_score_ev = dataclasses.replace(good_ev, eval_score=bad_val)
        with pytest.raises(HallucinationLabError) as exc_s:
            validate_candidate_eval(bad_score_ev, proto, expected_state_ids=state_ids)
        assert exc_s.value.diagnostic.code == ErrorCode.EXECUTION

        with pytest.raises(HallucinationLabError) as exc_cmp:
            is_better_candidate_eval(bad_score_ev, good_ev)
        assert exc_cmp.value.diagnostic.code == ErrorCode.EXECUTION

        bad_term_ev = dataclasses.replace(good_ev, eval_terms={"t1": bad_val})
        with pytest.raises(HallucinationLabError) as exc_t:
            validate_candidate_eval(bad_term_ev, proto, expected_state_ids=state_ids)
        assert exc_t.value.diagnostic.code == ErrorCode.EXECUTION

        with pytest.raises(HallucinationLabError) as exc_payload:
            HardEvalPayload(
                eval_score=bad_val,
                eval_terms={"t1": 0.0},
                topology_digests=good_topo,
                atom_map_digests=good_atom,
                identity_digests=good_ident,
            )
        assert exc_payload.value.diagnostic.code == ErrorCode.EXECUTION

    # 2) Wrong state-digest key sets: missing key in atom_map_digests
    missing_atom = {state_ids[0]: good_atom[state_ids[0]]}
    ev_missing_atom = dataclasses.replace(good_ev, atom_map_digests=missing_atom)
    with pytest.raises(HallucinationLabError) as exc_ma:
        validate_candidate_eval(ev_missing_atom, proto, expected_state_ids=state_ids)
    assert exc_ma.value.diagnostic.code == ErrorCode.CONTRACT

    # 3) Empty state-digest maps
    ev_empty_digests = dataclasses.replace(
        good_ev,
        topology_digests={},
        atom_map_digests={},
        identity_digests={},
    )
    with pytest.raises(HallucinationLabError) as exc_empty:
        validate_candidate_eval(ev_empty_digests, proto, expected_state_ids=state_ids)
    assert exc_empty.value.diagnostic.code == ErrorCode.CONTRACT

    # 4) Extra / wrong state key set across all three digest maps
    wrong_keys = {sid: f"d_{sid}" for sid in (*state_ids, "bogus_state")}
    ev_extra_state = dataclasses.replace(
        good_ev,
        topology_digests=wrong_keys,
        atom_map_digests=wrong_keys,
        identity_digests=wrong_keys,
    )
    with pytest.raises(HallucinationLabError) as exc_extra:
        validate_candidate_eval(ev_extra_state, proto, expected_state_ids=state_ids)
    assert exc_extra.value.diagnostic.code == ErrorCode.INTEGRITY

    cache = CoreHardEvalCache()
    wrong_payload = HardEvalPayload(
        eval_score=1.0,
        eval_terms={"t1": 1.0},
        topology_digests=wrong_keys,
        atom_map_digests=wrong_keys,
        identity_digests=wrong_keys,
    )
    with pytest.raises(HallucinationLabError) as exc_cache_keys:
        cache.put(
            tier0_key="tier0_test",
            eval_protocol=proto,
            eval_rng_identity="rng_fixed",
            candidate=cand,
            payload=wrong_payload,
        )
    assert exc_cache_keys.value.diagnostic.code == ErrorCode.INTEGRITY

    # 5) Unknown state key in distogram_refs
    ev_bad_dref = dataclasses.replace(good_ev, distogram_refs={"unknown_state": {"k": 1}})
    with pytest.raises(HallucinationLabError) as exc_dref:
        validate_candidate_eval(ev_bad_dref, proto, expected_state_ids=state_ids)
    assert exc_dref.value.diagnostic.code == ErrorCode.CONTRACT


def test_resume_requires_complete_parent_history_and_rejects_gaps_or_protocol_drift() -> None:
    """Resume MUST require complete contiguous 0..k parent_history and reject corrupted/missing cases before any model call."""
    from hallucination_lab.core.backward import BackwardEngine
    from hallucination_lab.core.engine import run_loop
    from hallucination_lab.core.multistate import MultistateBinder

    policy = PrecisionPolicy.fp64_unit()
    prepared = _make_multistate_toy_problem(policy=policy)
    schedule = PhasedSchedule(
        phases=(
            SchedulePhaseSpec(
                phase_id="p0",
                steps=4,
                atomic_feature_mode="fixed_x",
                soft_weight=1.0,
                hard_weight=0.0,
                temperature=ParamCurve(start=1.0, end=0.5, curve="linear"),
                learning_rate=0.25,
            ),
        )
    )
    opt_loss = _make_nonlinear_multistate_opt_loss()
    eval_loss_min = _make_pure_hard_eval_loss(direction="minimize")
    eval_loss_max = _make_pure_hard_eval_loss(direction="maximize")
    cfg = RunConfig(
        root_seed=777,
        precision_policy=policy,
        eval_atomic_feature_mode="dynamic_argmax",
        eval_rng_policy="fixed",
        vjp_mode="joint",
    )

    hooks_p1 = InMemoryHooks(checkpoint_at_commits=[2], stop_after_commit=2)
    part1 = run_in_memory(
        prepared,
        schedule=schedule,
        opt_loss_fn=opt_loss,
        eval_loss_fn=eval_loss_min,
        optimizer=SGDOptimizer(learning_rate=0.25),
        adapter=_ToyDistogramAdapter(),
        config=cfg,
        feature_strategy=_ToyFeatureStrategy(),
        hooks=hooks_p1,
    )
    assert part1.run_status == RunStatus.STOPPED
    assert len(part1.commit_history) == 3  # commits 0, 1, 2
    snap2 = hooks_p1.checkpoint_states[0]
    assert snap2.commit_seq == 2
    proto = part1.eval_protocol

    def _run_api_resume(*, loop_state, p_hist, run_cfg=cfg, ev_loss=eval_loss_min):
        spy = _ToyDistogramAdapter()
        try:
            res = run_in_memory(
                prepared,
                schedule=schedule,
                opt_loss_fn=opt_loss,
                eval_loss_fn=ev_loss,
                optimizer=SGDOptimizer(learning_rate=0.25),
                adapter=spy,
                config=run_cfg,
                feature_strategy=_ToyFeatureStrategy(),
                initial_loop_state=loop_state,
                parent_history=p_hist,
            )
            return res, spy
        except HallucinationLabError as exc:
            assert spy.call_count == 0, f"Rejected resume executed {spy.call_count} forward calls!"
            raise exc

    def _run_core_resume(*, loop_state, p_hist, ev_proto=proto, ev_loss=eval_loss_min):
        spy = _ToyDistogramAdapter()
        try:
            res = run_loop(
                prepared=prepared,
                schedule=schedule,
                representation=SequenceRepresentation(prepared.design_space),
                binder=MultistateBinder(),
                feature_strategy=_ToyFeatureStrategy(),
                adapter=spy,
                opt_loss_fn=opt_loss,
                eval_loss_fn=ev_loss,
                optimizer=SGDOptimizer(learning_rate=0.25),
                backward=BackwardEngine(),
                eval_protocol=ev_proto,
                precision_policy=policy,
                root_seed=cfg.root_seed,
                initial_loop_state=loop_state,
                parent_history=p_hist,
            )
            return res, spy
        except HallucinationLabError as exc:
            assert spy.call_count == 0, f"Rejected core resume executed {spy.call_count} forward calls!"
            raise exc

    # 1) Missing/empty parent_history on resume MUST fail in BOTH core.run_loop and api.run_in_memory
    with pytest.raises(HallucinationLabError) as exc_core_empty:
        _run_core_resume(loop_state=snap2, p_hist=())
    assert exc_core_empty.value.diagnostic.code == ErrorCode.INTEGRITY

    with pytest.raises(HallucinationLabError) as exc_api_empty:
        _run_api_resume(loop_state=snap2, p_hist=())
    assert exc_api_empty.value.diagnostic.code == ErrorCode.INTEGRITY

    # 2) Gapped parent_history ([0, 2]), non-zero start ([1, 2]), truncated ([0, 1])
    for bad_hist in (
        (part1.commit_history[0], part1.commit_history[2]),
        (part1.commit_history[1], part1.commit_history[2]),
        (part1.commit_history[0], part1.commit_history[1]),
    ):
        with pytest.raises(HallucinationLabError) as exc_gap:
            _run_api_resume(loop_state=snap2, p_hist=bad_hist)
        assert exc_gap.value.diagnostic.code == ErrorCode.INTEGRITY

    # 3) Snapshot best_eval disagrees with authoritative parent_history best
    forged_best = dataclasses.replace(
        part1.commit_history[0],
        eval_score=part1.commit_history[0].eval_score + 999.0,
    )
    bad_snap_best = dataclasses.replace(snap2, best_eval=forged_best)
    with pytest.raises(HallucinationLabError) as exc_best:
        _run_api_resume(loop_state=bad_snap_best, p_hist=part1.commit_history)
    assert exc_best.value.diagnostic.code == ErrorCode.INTEGRITY

    # 4) Non-finite record inside parent_history
    bad_hist_nan = (
        part1.commit_history[0],
        dataclasses.replace(part1.commit_history[1], eval_score=float("nan")),
        part1.commit_history[2],
    )
    with pytest.raises(HallucinationLabError) as exc_nan:
        _run_api_resume(loop_state=snap2, p_hist=bad_hist_nan)
    assert exc_nan.value.diagnostic.code == ErrorCode.EXECUTION

    # 5) Wrong state-digest set inside parent_history
    bad_hist_state = (
        part1.commit_history[0],
        dataclasses.replace(
            part1.commit_history[1],
            atom_map_digests={next(iter(part1.commit_history[1].atom_map_digests)): "only_one"},
        ),
        part1.commit_history[2],
    )
    with pytest.raises(HallucinationLabError) as exc_state:
        _run_api_resume(loop_state=snap2, p_hist=bad_hist_state)
    assert exc_state.value.diagnostic.code == ErrorCode.CONTRACT

    # 6) Protocol / eval_direction change on resume (minimize -> maximize)
    with pytest.raises(HallucinationLabError) as exc_dir_flip:
        _run_api_resume(loop_state=snap2, p_hist=part1.commit_history, ev_loss=eval_loss_max)
    assert exc_dir_flip.value.diagnostic.code == ErrorCode.INTEGRITY

    # 7) Orphaned parent_history on fresh run (initial_loop_state=None)
    with pytest.raises(HallucinationLabError) as exc_orphan:
        _run_api_resume(loop_state=None, p_hist=part1.commit_history)
    assert exc_orphan.value.diagnostic.code == ErrorCode.CONTRACT

    # 8) Positive control: complete contiguous 0..2 parent_history resumes cleanly to COMPLETED
    resumed, spy_ok = _run_api_resume(loop_state=snap2, p_hist=part1.commit_history)
    assert resumed.run_status == RunStatus.COMPLETED
    assert spy_ok.call_count > 0
    assert [c.commit_seq for c in resumed.commit_history] == [0, 1, 2, 3, 4]
    assert resumed.final_result.commit_seq == 4
    assert resumed.best_result.commit_seq == resumed.best_eval.commit_seq


def test_shared_dedup_cache_payload_isolation_and_fresh_commit_materialization() -> None:
    """Single shared cache MUST isolate mutable caller inputs and always bind fresh commit_seq."""
    from hallucination_lab.api import build_candidate_from_var_seqs
    from hallucination_lab.contracts import HardEvalPayload, validate_candidate_eval
    from hallucination_lab.core.engine import CoreHardEvalCache, evaluate_hard_candidate
    from hallucination_lab.core.multistate import MultistateBinder
    from hallucination_lab.results import HardEvalDedupCache

    assert CoreHardEvalCache is HardEvalDedupCache

    policy = PrecisionPolicy.fp64_unit()
    prepared = _make_multistate_toy_problem(policy=policy)
    cand = build_candidate_from_var_seqs(prepared, {"v_short": "AA", "v_long": "AAA"})
    state_ids = tuple(sorted(prepared.state_statics.keys()))

    eval_loss = _make_pure_hard_eval_loss(direction="minimize")
    proto_fixed = EvalProtocol(
        atomic_feature_mode="dynamic_argmax",
        recycle_count=0,
        eval_rng_policy="fixed",
        eval_direction="minimize",
        precision_policy=policy,
        loss_id=eval_loss.metadata.loss_id,
        loss_version=eval_loss.metadata.loss_version,
        loss_params=eval_loss.metadata.params,
        comparability_scope=eval_loss.metadata.comparability_scope,
    )
    proto_per_step = EvalProtocol(
        atomic_feature_mode="dynamic_argmax",
        recycle_count=0,
        eval_rng_policy="per_step",
        eval_direction="minimize",
        precision_policy=policy,
        loss_id=eval_loss.metadata.loss_id,
        loss_version=eval_loss.metadata.loss_version,
        loss_params=eval_loss.metadata.params,
        comparability_scope=eval_loss.metadata.comparability_scope,
    )

    # 1) Mutable caller inputs MUST be deeply isolated on put & materialize
    caller_terms = {"pure_hard_contact": -0.75}
    caller_topo = {sid: f"topo_{sid}" for sid in state_ids}
    caller_atom = {sid: f"atom_{sid}" for sid in state_ids}
    caller_ident = {sid: f"ident_{sid}" for sid in state_ids}
    nested_list = [1, 2, 3]
    nested_set = {"a", "b"}
    nested_ba = bytearray(b"xyz")
    caller_drefs = {
        state_ids[0]: {
            "bins": nested_list,
            "tags": nested_set,
            "raw": nested_ba,
        }
    }

    cache = HardEvalDedupCache()
    payload = HardEvalPayload(
        eval_score=-0.75,
        eval_terms=caller_terms,
        topology_digests=caller_topo,
        atom_map_digests=caller_atom,
        identity_digests=caller_ident,
        distogram_refs=caller_drefs,
    )
    cache.put(
        tier0_key="tier0_iso",
        eval_protocol=proto_fixed,
        eval_rng_identity="rng_iso",
        candidate=cand,
        payload=payload,
    )

    # Mutate EVERY caller container in place AFTER put!
    caller_terms["pure_hard_contact"] = 9999.0
    caller_terms["injected"] = -1.0
    caller_topo[state_ids[0]] = "CORRUPTED"
    caller_atom[state_ids[0]] = "CORRUPTED"
    caller_ident[state_ids[0]] = "CORRUPTED"
    nested_list.append(999)
    nested_set.add("CORRUPTED")
    nested_ba[:] = b"!!!"
    caller_drefs[state_ids[0]]["injected"] = True

    got = cache.get(
        tier0_key="tier0_iso",
        eval_protocol=proto_fixed,
        eval_rng_identity="rng_iso",
        candidate=cand,
    )
    assert got is not None
    assert cache.hits == 1
    assert got.eval_score == -0.75
    assert dict(got.eval_terms) == {"pure_hard_contact": -0.75}
    assert got.topology_digests[state_ids[0]] == f"topo_{state_ids[0]}"
    assert got.atom_map_digests[state_ids[0]] == f"atom_{state_ids[0]}"
    assert got.identity_digests[state_ids[0]] == f"ident_{state_ids[0]}"
    assert got.distogram_refs[state_ids[0]]["bins"] == (1, 2, 3)
    assert got.distogram_refs[state_ids[0]]["tags"] == frozenset({"a", "b"})
    assert got.distogram_refs[state_ids[0]]["raw"] == b"xyz"
    assert "injected" not in got.distogram_refs[state_ids[0]]
    with pytest.raises(TypeError):
        got.eval_terms["x"] = 1.0  # type: ignore[index]
    with pytest.raises(TypeError):
        got.distogram_refs[state_ids[0]]["x"] = 1  # type: ignore[index]

    # 2) Materialize fresh commit_seq & source_step without reusing old commit_seq
    mat4 = cache.materialize_candidate_eval(
        got,
        commit_seq=4,
        source_step=4,
        candidate=cand,
        eval_protocol=proto_fixed,
        expected_alphabet_digest=prepared.design_space.alphabet_digest,
        expected_state_ids=state_ids,
    )
    mat9 = cache.materialize_candidate_eval(
        got,
        commit_seq=9,
        source_step=9,
        candidate=cand,
        eval_protocol=proto_fixed,
        expected_alphabet_digest=prepared.design_space.alphabet_digest,
        expected_state_ids=state_ids,
    )
    assert mat4.cache_hit is True and mat9.cache_hit is True
    assert mat4.commit_seq == 4 and mat4.source_step == 4
    assert mat9.commit_seq == 9 and mat9.source_step == 9
    assert mat4.eval_score == mat9.eval_score == -0.75
    validate_candidate_eval(mat4, proto_fixed, expected_alphabet_digest=prepared.design_space.alphabet_digest, expected_state_ids=state_ids)
    validate_candidate_eval(mat9, proto_fixed, expected_alphabet_digest=prepared.design_space.alphabet_digest, expected_state_ids=state_ids)

    # 3) per_step RNG policy never caches across steps
    cache.put(
        tier0_key="tier0_iso",
        eval_protocol=proto_per_step,
        eval_rng_identity="rng_step_0",
        candidate=cand,
        payload=payload,
    )
    assert (
        cache.get(
            tier0_key="tier0_iso",
            eval_protocol=proto_per_step,
            eval_rng_identity="rng_step_0",
            candidate=cand,
        )
        is None
    )

    # 4) End-to-end evaluate_hard_candidate with shared HardEvalDedupCache
    e2e_cache = HardEvalDedupCache()
    spy_adapter = _ToyDistogramAdapter()
    ev0 = evaluate_hard_candidate(
        prepared=prepared,
        candidate=cand,
        eval_protocol=proto_fixed,
        eval_loss_fn=eval_loss,
        binder=MultistateBinder(),
        feature_strategy=_ToyFeatureStrategy(),
        adapter=spy_adapter,
        commit_seq=0,
        source_step=0,
        eval_seed=42,
        hard_eval_cache=e2e_cache,
    )
    calls_after_first = spy_adapter.call_count
    assert calls_after_first == len(state_ids)
    assert ev0.cache_hit is False and ev0.commit_seq == 0

    ev3 = evaluate_hard_candidate(
        prepared=prepared,
        candidate=cand,
        eval_protocol=proto_fixed,
        eval_loss_fn=eval_loss,
        binder=MultistateBinder(),
        feature_strategy=_ToyFeatureStrategy(),
        adapter=spy_adapter,
        commit_seq=3,
        source_step=3,
        eval_seed=42,
        hard_eval_cache=e2e_cache,
    )
    assert spy_adapter.call_count == calls_after_first  # cache hit avoided model calls!
    assert ev3.cache_hit is True
    assert ev3.commit_seq == 3 and ev3.source_step == 3
    assert ev3.eval_score == ev0.eval_score
    assert dict(ev3.eval_terms) == dict(ev0.eval_terms)
class _MutableNumpyDistogramAdapter(_ToyDistogramAdapter):
    """Toy adapter returning mutable host NumPy buffers directly in DistogramOutput.

    Used specifically to verify that ``core.engine._detach_distogram_to_host``
    creates independent read-only copies instead of aliasing caller/adapter
    NumPy buffers when ``retain_distograms=True``.
    """

    adapter_digest = "toy_mutable_numpy_distogram_adapter_v1"

    def __init__(self) -> None:
        super().__init__()
        self.backing_buffers: dict[str, dict[str, np.ndarray]] = {}

    def forward(
        self,
        feats_s: StateStepFeatures,
        atom_map_s: StepAtomMap,
        identity_s: ModelIdentityFeatures,
        recycles: int,
        rng_key: Any,
        *,
        recycle_grad_mode: str = "full",
        return_aux_embeddings: bool = False,
    ) -> StateForwardOutput:
        base_out = super().forward(
            feats_s,
            atom_map_s,
            identity_s,
            recycles,
            rng_key,
            recycle_grad_mode=recycle_grad_mode,
            return_aux_embeddings=return_aux_embeddings,
        )
        d = base_out.distogram
        bufs = {
            "logits": np.array(d.logits, copy=True),
            "probs": np.array(d.probs, copy=True),
            "bin_edges": np.array(d.bin_edges, copy=True),
            "contact_probs": np.array(d.contact_probs, copy=True),
            "pair_valid_mask": np.array(d.pair_valid_mask, dtype=bool, copy=True),
        }
        assert all(arr.flags.writeable for arr in bufs.values())
        self.backing_buffers[feats_s.state_id] = bufs
        np_dgram = DistogramOutput(
            logits=bufs["logits"],
            probs=bufs["probs"],
            bin_edges=bufs["bin_edges"],
            contact_probs=bufs["contact_probs"],
            pair_valid_mask=bufs["pair_valid_mask"],
            topology_digest=d.topology_digest,
            atom_map_digest=d.atom_map_digest,
            identity_digest=d.identity_digest,
            bin_endpoint_convention=d.bin_endpoint_convention,
            version=d.version,
        )
        return dataclasses.replace(base_out, distogram=np_dgram)


def test_retained_distogram_cache_isolation_readonly_host_arrays() -> None:
    """Retained DistogramOutput arrays MUST be independent read-only host copies.

    The pure-stdlib shared cache intentionally leaves opaque frozen dataclasses
    unchanged; isolation of NumPy buffers inside ``DistogramOutput`` is enforced
    at ``core.engine._detach_distogram_to_host``. Neither mutating the adapter's
    source NumPy buffers nor attempting to mutate arrays on returned
    ``CandidateEval.distogram_refs`` may poison cached payloads or history.
    """
    from hallucination_lab.api import build_candidate_from_var_seqs
    from hallucination_lab.core.engine import evaluate_hard_candidate
    from hallucination_lab.core.multistate import MultistateBinder
    from hallucination_lab.results import HardEvalDedupCache

    policy = PrecisionPolicy.fp64_unit()
    prepared = _make_multistate_toy_problem(policy=policy)
    cand = build_candidate_from_var_seqs(prepared, {"v_short": "AA", "v_long": "AAA"})
    state_ids = tuple(sorted(prepared.state_statics.keys()))

    eval_loss = _make_pure_hard_eval_loss(direction="minimize")
    proto_fixed = EvalProtocol(
        atomic_feature_mode="dynamic_argmax",
        recycle_count=0,
        eval_rng_policy="fixed",
        eval_direction="minimize",
        precision_policy=policy,
        loss_id=eval_loss.metadata.loss_id,
        loss_version=eval_loss.metadata.loss_version,
        loss_params=eval_loss.metadata.params,
        comparability_scope=eval_loss.metadata.comparability_scope,
    )

    cache = HardEvalDedupCache()
    mut_adapter = _MutableNumpyDistogramAdapter()

    # 1) Cache miss with retain_distograms=True backed by mutable host NumPy arrays
    ev0 = evaluate_hard_candidate(
        prepared=prepared,
        candidate=cand,
        eval_protocol=proto_fixed,
        eval_loss_fn=eval_loss,
        binder=MultistateBinder(),
        feature_strategy=_ToyFeatureStrategy(),
        adapter=mut_adapter,
        commit_seq=0,
        source_step=0,
        eval_seed=42,
        hard_eval_cache=cache,
        retain_distograms=True,
    )
    assert ev0.cache_hit is False
    assert set(ev0.distogram_refs.keys()) == set(state_ids)
    calls_after_miss = mut_adapter.call_count
    assert calls_after_miss == len(state_ids)

    # Snapshot ground truth before attacking adapter source buffers
    ground_truth: dict[str, dict[str, np.ndarray]] = {}
    for sid in state_ids:
        d0 = ev0.distogram_refs[sid]
        ground_truth[sid] = {
            "logits": np.array(d0.logits, copy=True),
            "probs": np.array(d0.probs, copy=True),
            "bin_edges": np.array(d0.bin_edges, copy=True),
            "contact_probs": np.array(d0.contact_probs, copy=True),
            "pair_valid_mask": np.array(d0.pair_valid_mask, dtype=bool, copy=True),
        }
        # Returned arrays MUST be independent read-only copies (never aliasing adapter buffers)
        for field_name in ("logits", "probs", "bin_edges", "contact_probs", "pair_valid_mask"):
            retained = getattr(d0, field_name)
            source_buf = mut_adapter.backing_buffers[sid][field_name]
            assert isinstance(retained, np.ndarray)
            assert retained.flags.writeable is False, f"{sid}.{field_name} must be read-only"
            assert not np.shares_memory(retained, source_buf), (
                f"{sid}.{field_name} aliased mutable adapter buffer!"
            )

    # 2) Input-side attack: overwrite ALL backing NumPy buffers in the adapter in-place
    for sid in state_ids:
        bufs = mut_adapter.backing_buffers[sid]
        bufs["logits"][:] = -999.0
        bufs["probs"][:] = 0.0
        bufs["bin_edges"][:] = -123.0
        bufs["contact_probs"][:] = 777.0
        bufs["pair_valid_mask"][:] = False

    # 3) Output-side attack: attempting in-place mutation on returned CandidateEval MUST fail
    with pytest.raises(TypeError):
        ev0.distogram_refs[state_ids[0]] = None  # type: ignore[index]
    for sid in state_ids:
        d0 = ev0.distogram_refs[sid]
        with pytest.raises(ValueError, match="read-only"):
            d0.logits[0, 0, 0] = 42.0
        with pytest.raises(ValueError, match="read-only"):
            d0.probs[0, 0, 0] = 42.0
        with pytest.raises(ValueError, match="read-only"):
            d0.bin_edges[0] = 42.0
        with pytest.raises(ValueError, match="read-only"):
            d0.contact_probs[0, 0] = 42.0
        with pytest.raises(ValueError, match="read-only"):
            d0.pair_valid_mask[0, 0] = False

    # 4) Cache hit materialization at fresh commit_seq=4 MUST return unpoisoned read-only arrays
    ev4 = evaluate_hard_candidate(
        prepared=prepared,
        candidate=cand,
        eval_protocol=proto_fixed,
        eval_loss_fn=eval_loss,
        binder=MultistateBinder(),
        feature_strategy=_ToyFeatureStrategy(),
        adapter=mut_adapter,
        commit_seq=4,
        source_step=4,
        eval_seed=42,
        hard_eval_cache=cache,
        retain_distograms=True,
    )
    assert mut_adapter.call_count == calls_after_miss  # strict cache hit
    assert ev4.cache_hit is True
    assert ev4.commit_seq == 4 and ev4.source_step == 4
    assert ev4.eval_score == ev0.eval_score

    for sid in state_ids:
        for ev_rec in (ev0, ev4):
            d_rec = ev_rec.distogram_refs[sid]
            for field_name in ("logits", "probs", "bin_edges", "contact_probs", "pair_valid_mask"):
                arr = getattr(d_rec, field_name)
                assert arr.flags.writeable is False
                np.testing.assert_array_equal(arr, ground_truth[sid][field_name])

    # 5) Real run_in_memory loop with retain_distograms=True and repeated candidate cache hits
    schedule = PhasedSchedule(
        phases=(
            SchedulePhaseSpec(
                phase_id="zero_lr_cache_hits",
                steps=2,
                atomic_feature_mode="dynamic_argmax",
                soft_weight=1.0,
                hard_weight=0.0,
                temperature=1.0,
                learning_rate=0.0,  # forces identical discrete candidate -> guaranteed cache hits
            ),
        )
    )
    cfg = RunConfig(
        root_seed=101,
        precision_policy=policy,
        eval_atomic_feature_mode="dynamic_argmax",
        eval_rng_policy="fixed",
        retain_distograms=True,
    )
    run_res = run_in_memory(
        prepared,
        schedule=schedule,
        opt_loss_fn=_make_nonlinear_multistate_opt_loss(),
        eval_loss_fn=eval_loss,
        optimizer=SGDOptimizer(learning_rate=0.0),
        adapter=_ToyDistogramAdapter(),
        config=cfg,
        feature_strategy=_ToyFeatureStrategy(),
    )
    assert run_res.run_status == RunStatus.COMPLETED
    assert len(run_res.commit_history) == 3
    assert run_res.commit_history[0].cache_hit is False
    assert run_res.commit_history[1].cache_hit is True
    assert run_res.commit_history[2].cache_hit is True
    for ev_rec in run_res.commit_history:
        assert set(ev_rec.distogram_refs.keys()) == set(state_ids)
        for sid in state_ids:
            d_rec = ev_rec.distogram_refs[sid]
            assert d_rec.contact_probs.flags.writeable is False
            np.testing.assert_array_equal(
                d_rec.contact_probs,
                run_res.commit_history[0].distogram_refs[sid].contact_probs,
            )
# ---------------------------------------------------------------------------
# 9. Hard-eval cache provenance, precision policy, aux-VJP, and strict resume validation
# ---------------------------------------------------------------------------


def test_hard_eval_cache_adapter_provenance_num_msa_and_policy_noncollision() -> None:
    """Different num_msa, actual precision policy, weights, or remat flags MUST NOT collide in cache."""
    from types import SimpleNamespace
    from hallucination_lab.api import build_candidate_from_var_seqs
    from hallucination_lab.core.engine import (
        _adapter_provenance_key,
        evaluate_hard_candidate,
    )
    from hallucination_lab.core.multistate import MultistateBinder
    from hallucination_lab.results import HardEvalDedupCache

    policy_f64 = PrecisionPolicy.fp64_unit()
    policy_f32 = PrecisionPolicy.fp32_verification()
    policy_native = PrecisionPolicy.native_af3()

    prepared = _make_multistate_toy_problem(policy=policy_f64)
    cand = build_candidate_from_var_seqs(prepared, {"v_short": "AA", "v_long": "AAA"})
    eval_loss = _make_pure_hard_eval_loss(direction="minimize")
    proto_f64 = EvalProtocol(
        atomic_feature_mode="dynamic_argmax",
        recycle_count=0,
        eval_rng_policy="fixed",
        eval_direction="minimize",
        precision_policy=policy_f64,
        loss_id=eval_loss.metadata.loss_id,
        loss_version=eval_loss.metadata.loss_version,
        loss_params=eval_loss.metadata.params,
        comparability_scope=eval_loss.metadata.comparability_scope,
    )

    # 1) Same candidate & EvalProtocol, DIFFERENT num_msa (64 vs 1024) sharing one cache -> MUST NOT collide
    cache = HardEvalDedupCache()
    adapter_msa64 = _ToyDistogramAdapter(precision_policy=policy_f64, num_msa=64, score_bias=0.0)
    adapter_msa1024 = _ToyDistogramAdapter(precision_policy=policy_f64, num_msa=1024, score_bias=0.8)

    ev_64 = evaluate_hard_candidate(
        prepared=prepared,
        candidate=cand,
        eval_protocol=proto_f64,
        eval_loss_fn=eval_loss,
        binder=MultistateBinder(),
        feature_strategy=_ToyFeatureStrategy(),
        adapter=adapter_msa64,
        commit_seq=0,
        source_step=0,
        eval_seed=42,
        hard_eval_cache=cache,
    )
    ev_1024 = evaluate_hard_candidate(
        prepared=prepared,
        candidate=cand,
        eval_protocol=proto_f64,
        eval_loss_fn=eval_loss,
        binder=MultistateBinder(),
        feature_strategy=_ToyFeatureStrategy(),
        adapter=adapter_msa1024,
        commit_seq=1,
        source_step=1,
        eval_seed=42,
        hard_eval_cache=cache,
    )
    assert ev_64.cache_hit is False
    assert ev_1024.cache_hit is False  # MUST NOT reuse num_msa=64 score!
    assert cache.misses == 2 and cache.hits == 0
    assert abs(ev_64.eval_score - ev_1024.eval_score) > 1e-3

    # Re-evaluating on adapter_msa64 hits its own entry (not 1024's!)
    ev_64_hit = evaluate_hard_candidate(
        prepared=prepared,
        candidate=cand,
        eval_protocol=proto_f64,
        eval_loss_fn=eval_loss,
        binder=MultistateBinder(),
        feature_strategy=_ToyFeatureStrategy(),
        adapter=adapter_msa64,
        commit_seq=2,
        source_step=2,
        eval_seed=42,
        hard_eval_cache=cache,
    )
    assert ev_64_hit.cache_hit is True
    assert ev_64_hit.eval_score == ev_64.eval_score
    assert cache.hits == 1

    # 2) Different precision policies (f64 vs f32) MUST NOT collide in shared cache
    prepared_f32 = _make_multistate_toy_problem(policy=policy_f32)
    cand_f32 = build_candidate_from_var_seqs(prepared_f32, {"v_short": "AA", "v_long": "AAA"})
    proto_f32 = EvalProtocol(
        atomic_feature_mode="dynamic_argmax",
        recycle_count=0,
        eval_rng_policy="fixed",
        eval_direction="minimize",
        precision_policy=policy_f32,
        loss_id=eval_loss.metadata.loss_id,
        loss_version=eval_loss.metadata.loss_version,
        loss_params=eval_loss.metadata.params,
        comparability_scope=eval_loss.metadata.comparability_scope,
    )
    adapter_f32 = _ToyDistogramAdapter(precision_policy=policy_f32, num_msa=64, score_bias=-0.6)
    ev_f32 = evaluate_hard_candidate(
        prepared=prepared_f32,
        candidate=cand_f32,
        eval_protocol=proto_f32,
        eval_loss_fn=eval_loss,
        binder=MultistateBinder(),
        feature_strategy=_ToyFeatureStrategy(),
        adapter=adapter_f32,
        commit_seq=3,
        source_step=3,
        eval_seed=42,
        hard_eval_cache=cache,
    )
    assert ev_f32.cache_hit is False
    assert abs(ev_f32.eval_score - ev_64.eval_score) > 1e-3

    # 3) AF3-like loaded_params provenance keys MUST distinguish num_msa, policy, remat, weights, compute_backend
    def _af3_stub(
        *,
        num_msa: int,
        pol: PrecisionPolicy,
        remat_pf: bool = True,
        remat_rec: bool = True,
        wdig: str = "w1",
        compute_backend: str | None = None,
        remat_msa_stack: bool | None = None,
        remat_template: bool | None = None,
    ):
        loaded = SimpleNamespace(
            model_digest="af3_trunk_v1",
            weights_digest=wdig,
            precision_policy=pol,
        )
        attrs = dict(
            loaded_params=loaded,
            precision_policy=pol,
            num_msa=num_msa,
            remat_pairformer=remat_pf,
            remat_recycle=remat_rec,
        )
        if compute_backend is not None:
            attrs["compute_backend"] = compute_backend
        if remat_msa_stack is not None:
            attrs["remat_msa_stack"] = remat_msa_stack
        if remat_template is not None:
            attrs["remat_template"] = remat_template
        return SimpleNamespace(**attrs)

    k_base = sha256_canonical_json(_adapter_provenance_key(_af3_stub(num_msa=1024, pol=policy_native)))
    k_nat_explicit = sha256_canonical_json(
        _adapter_provenance_key(
            _af3_stub(
                num_msa=1024,
                pol=policy_native,
                compute_backend="native",
                remat_msa_stack=False,
                remat_template=False,
            )
        )
    )
    # Legacy adapters lacking compute_backend/remat_msa_stack/remat_template preserve native default key
    assert k_base == k_nat_explicit
    k_msa64 = sha256_canonical_json(_adapter_provenance_key(_af3_stub(num_msa=64, pol=policy_native)))
    k_fp32 = sha256_canonical_json(_adapter_provenance_key(_af3_stub(num_msa=1024, pol=policy_f32)))
    k_rpf = sha256_canonical_json(_adapter_provenance_key(_af3_stub(num_msa=1024, pol=policy_native, remat_pf=False)))
    k_rrec = sha256_canonical_json(_adapter_provenance_key(_af3_stub(num_msa=1024, pol=policy_native, remat_rec=False)))
    k_w2 = sha256_canonical_json(_adapter_provenance_key(_af3_stub(num_msa=1024, pol=policy_native, wdig="w2")))
    k_m1 = sha256_canonical_json(
        _adapter_provenance_key(
            _af3_stub(num_msa=1024, pol=policy_native, compute_backend="pr2_m1", remat_msa_stack=False, remat_template=False)
        )
    )
    k_m2_both = sha256_canonical_json(
        _adapter_provenance_key(
            _af3_stub(num_msa=1024, pol=policy_native, compute_backend="pr2_m2", remat_msa_stack=True, remat_template=True)
        )
    )
    k_m2_msa = sha256_canonical_json(
        _adapter_provenance_key(
            _af3_stub(num_msa=1024, pol=policy_native, compute_backend="pr2_m2", remat_msa_stack=True, remat_template=False)
        )
    )
    k_m2_tpl = sha256_canonical_json(
        _adapter_provenance_key(
            _af3_stub(num_msa=1024, pol=policy_native, compute_backend="pr2_m2", remat_msa_stack=False, remat_template=True)
        )
    )
    k_m2_none = sha256_canonical_json(
        _adapter_provenance_key(
            _af3_stub(num_msa=1024, pol=policy_native, compute_backend="pr2_m2", remat_msa_stack=False, remat_template=False)
        )
    )
    assert len({k_base, k_msa64, k_fp32, k_rpf, k_rrec, k_w2, k_m1, k_m2_both, k_m2_msa, k_m2_tpl, k_m2_none}) == 11

    # 4) Shared HardEvalDedupCache MUST NOT cross-hit across compute_backend / remat_msa_stack / remat_template
    class _TaggedToyAdapter(_ToyDistogramAdapter):
        def __init__(self, pol: PrecisionPolicy, bias: float, *, compute_backend: str, remat_msa_stack: bool, remat_template: bool):
            super().__init__(precision_policy=pol, num_msa=64, score_bias=bias)
            self.compute_backend = compute_backend
            self.remat_msa_stack = remat_msa_stack
            self.remat_template = remat_template

    shared_cb_cache = HardEvalDedupCache()
    ev_nat = evaluate_hard_candidate(
        prepared=prepared,
        candidate=cand,
        eval_protocol=proto_f64,
        eval_loss_fn=eval_loss,
        binder=MultistateBinder(),
        feature_strategy=_ToyFeatureStrategy(),
        adapter=_TaggedToyAdapter(policy_f64, 0.0, compute_backend="native", remat_msa_stack=False, remat_template=False),
        commit_seq=10,
        source_step=10,
        eval_seed=42,
        hard_eval_cache=shared_cb_cache,
    )
    assert ev_nat.cache_hit is False
    for idx, (cb_name, rmsa, rtpl, bias_val) in enumerate(
        [
            ("pr2_m1", False, False, 0.25),
            ("pr2_m2", True, True, 0.50),
            ("pr2_m2", True, False, 0.75),
            ("pr2_m2", False, True, 1.00),
        ],
        start=11,
    ):
        ad_x = _TaggedToyAdapter(policy_f64, bias_val, compute_backend=cb_name, remat_msa_stack=rmsa, remat_template=rtpl)
        ev_x = evaluate_hard_candidate(
            prepared=prepared,
            candidate=cand,
            eval_protocol=proto_f64,
            eval_loss_fn=eval_loss,
            binder=MultistateBinder(),
            feature_strategy=_ToyFeatureStrategy(),
            adapter=ad_x,
            commit_seq=idx,
            source_step=idx,
            eval_seed=42,
            hard_eval_cache=shared_cb_cache,
        )
        assert ev_x.cache_hit is False
        assert abs(ev_x.eval_score - ev_nat.eval_score) > 1e-3
        # Same backend + remat tuple MUST hit the cache on repeat
        ev_x2 = evaluate_hard_candidate(
            prepared=prepared,
            candidate=cand,
            eval_protocol=proto_f64,
            eval_loss_fn=eval_loss,
            binder=MultistateBinder(),
            feature_strategy=_ToyFeatureStrategy(),
            adapter=ad_x,
            commit_seq=idx + 100,
            source_step=idx + 100,
            eval_seed=42,
            hard_eval_cache=shared_cb_cache,
        )
        assert ev_x2.cache_hit is True
        assert ev_x2.eval_score == ev_x.eval_score
def test_zero_step_terminal_commit_keeps_completed_when_stop_hook_fires() -> None:
    """N=0 terminal commit MUST stay COMPLETED even if poll_control returns 'stop' (consistent with N>0)."""
    policy = PrecisionPolicy.fp64_unit()
    prepared = _make_multistate_toy_problem(policy=policy)
    opt_loss = _make_nonlinear_multistate_opt_loss()
    eval_loss = _make_pure_hard_eval_loss(direction="minimize")
    cfg = RunConfig(
        root_seed=19,
        precision_policy=policy,
        eval_atomic_feature_mode="dynamic_argmax",
        eval_rng_policy="fixed",
    )

    from hallucination_lab.core.schedule import constant_schedule

    # N=0 terminal schedule + hook requesting checkpoint & stop at commit 0 -> COMPLETED wins!
    zero_sched = constant_schedule(
        total_steps=0,
        rep_params=SeqRepresentationParams(
            mode="hard", soft_weight=1.0, hard_weight=1.0, ste_backend="none"
        ),
        atomic_feature_mode="dynamic_argmax",
    )
    hooks_zero = InMemoryHooks(checkpoint_at_commits=[0], stop_after_commit=0)
    res_zero = run_in_memory(
        prepared,
        schedule=zero_sched,
        opt_loss_fn=opt_loss,
        eval_loss_fn=eval_loss,
        optimizer=SGDOptimizer(learning_rate=0.1),
        adapter=_ToyDistogramAdapter(precision_policy=policy),
        config=cfg,
        feature_strategy=_ToyFeatureStrategy(),
        hooks=hooks_zero,
    )
    assert res_zero.run_status == RunStatus.COMPLETED
    assert res_zero.engine_result.stop_reason is None
    assert len(res_zero.commit_history) == 1
    assert len(res_zero.opt_history) == 0
    assert res_zero.engine_result.checkpoint_commits == (0,)
    assert res_zero.final_result.available is True
    assert res_zero.best_result.available is True

    # Contrast: N=2 non-terminal schedule + stop at commit 0 -> STOPPED cleanly!
    nonzero_sched = PhasedSchedule(
        phases=(
            SchedulePhaseSpec(
                phase_id="two_steps",
                steps=2,
                atomic_feature_mode="dynamic_argmax",
                soft_weight=1.0,
                hard_weight=0.0,
                temperature=1.0,
                learning_rate=0.1,
            ),
        )
    )
    hooks_early = InMemoryHooks(stop_after_commit=0)
    res_early = run_in_memory(
        prepared,
        schedule=nonzero_sched,
        opt_loss_fn=opt_loss,
        eval_loss_fn=eval_loss,
        optimizer=SGDOptimizer(learning_rate=0.1),
        adapter=_ToyDistogramAdapter(precision_policy=policy),
        config=cfg,
        feature_strategy=_ToyFeatureStrategy(),
        hooks=hooks_early,
    )
    assert res_early.run_status == RunStatus.STOPPED
    assert res_early.engine_result.stop_reason == "hook_requested_stop"
    assert len(res_early.commit_history) == 1
def test_precision_policy_validation_rejects_mismatched_adapter_output_and_opt_eval() -> None:
    """Validate adapter/output precision policies across check/score/run/engine before any model call."""
    from types import SimpleNamespace
    from hallucination_lab.api import build_candidate_from_var_seqs
    from hallucination_lab.core.backward import BackwardEngine
    from hallucination_lab.core.engine import evaluate_hard_candidate, run_loop
    from hallucination_lab.core.multistate import MultistateBinder
    from hallucination_lab.results import HardEvalDedupCache

    pol_native = PrecisionPolicy.native_af3()
    pol_fp32 = PrecisionPolicy.fp32_verification()
    pol_f64 = PrecisionPolicy.fp64_unit()

    # Notice native_af3 and fp32_verification share param_dtype=output_dtype=loss_dtype="float32"!
    assert pol_native.param_dtype == pol_fp32.param_dtype == "float32"
    assert pol_native.output_dtype == pol_fp32.output_dtype == "float32"
    assert pol_native.loss_dtype == pol_fp32.loss_dtype == "float32"
    assert pol_native.policy_digest != pol_fp32.policy_digest

    prepared_native = _make_multistate_toy_problem(policy=pol_native)
    cand_native = build_candidate_from_var_seqs(prepared_native, {"v_short": "AA", "v_long": "AAA"})
    opt_loss = _make_nonlinear_multistate_opt_loss()
    eval_loss = _make_pure_hard_eval_loss(direction="minimize")
    sched = PhasedSchedule(
        phases=(
            SchedulePhaseSpec(
                phase_id="p0",
                steps=2,
                atomic_feature_mode="dynamic_argmax",
                soft_weight=1.0,
                hard_weight=0.0,
                temperature=1.0,
                learning_rate=0.1,
            ),
        )
    )
    cfg_native = RunConfig(
        root_seed=11,
        precision_policy=pol_native,
        eval_atomic_feature_mode="dynamic_argmax",
        eval_rng_policy="fixed",
    )
    proto_native = cfg_native.build_eval_protocol(eval_loss.metadata)
    proto_fp32 = EvalProtocol(
        atomic_feature_mode="dynamic_argmax",
        recycle_count=0,
        eval_rng_policy="fixed",
        eval_direction="minimize",
        precision_policy=pol_fp32,
        loss_id=eval_loss.metadata.loss_id,
        loss_version=eval_loss.metadata.loss_version,
        loss_params=eval_loss.metadata.params,
        comparability_scope=eval_loss.metadata.comparability_scope,
    )

    # 1) Requested native_af3 with actual fp32_verification adapter -> REJECTED everywhere with 0 calls
    fp32_adapter = _ToyDistogramAdapter(precision_policy=pol_fp32)
    with pytest.raises(HallucinationLabError) as exc_chk:
        check_problem(
            prepared_native,
            config=cfg_native,
            operation="run",
            opt_loss_fn=opt_loss,
            eval_loss_fn=eval_loss,
            optimizer=SGDOptimizer(learning_rate=0.1),
            schedule=sched,
            adapter=fp32_adapter,
        )
    assert exc_chk.value.diagnostic.code == ErrorCode.CONTRACT
    assert fp32_adapter.call_count == 0

    with pytest.raises(HallucinationLabError) as exc_scr:
        score_candidate(
            prepared_native,
            candidate=cand_native,
            eval_loss_fn=eval_loss,
            adapter=fp32_adapter,
            config=cfg_native,
            feature_strategy=_ToyFeatureStrategy(),
        )
    assert exc_scr.value.diagnostic.code == ErrorCode.CONTRACT
    assert fp32_adapter.call_count == 0

    with pytest.raises(HallucinationLabError) as exc_run:
        run_in_memory(
            prepared_native,
            schedule=sched,
            opt_loss_fn=opt_loss,
            eval_loss_fn=eval_loss,
            optimizer=SGDOptimizer(learning_rate=0.1),
            adapter=fp32_adapter,
            config=cfg_native,
            feature_strategy=_ToyFeatureStrategy(),
        )
    assert exc_run.value.diagnostic.code == ErrorCode.CONTRACT
    assert fp32_adapter.call_count == 0

    # Even if cache is pre-populated under native_af3, mismatched fp32 adapter MUST fail before cache hit!
    warm_cache = HardEvalDedupCache()
    native_adapter = _ToyDistogramAdapter(precision_policy=pol_native)
    ev_warm = evaluate_hard_candidate(
        prepared=prepared_native,
        candidate=cand_native,
        eval_protocol=proto_native,
        eval_loss_fn=eval_loss,
        binder=MultistateBinder(),
        feature_strategy=_ToyFeatureStrategy(),
        adapter=native_adapter,
        commit_seq=0,
        source_step=0,
        eval_seed=11,
        hard_eval_cache=warm_cache,
    )
    assert ev_warm.cache_hit is False
    with pytest.raises(HallucinationLabError) as exc_eval_mismatch:
        evaluate_hard_candidate(
            prepared=prepared_native,
            candidate=cand_native,
            eval_protocol=proto_native,
            eval_loss_fn=eval_loss,
            binder=MultistateBinder(),
            feature_strategy=_ToyFeatureStrategy(),
            adapter=fp32_adapter,
            commit_seq=1,
            source_step=1,
            eval_seed=11,
            hard_eval_cache=warm_cache,
        )
    assert exc_eval_mismatch.value.diagnostic.code == ErrorCode.CONTRACT
    assert fp32_adapter.call_count == 0
    assert warm_cache.hits == 0

    # 2) Adapter missing precision_policy MUST fail cleanly (never guess policy from array dtype)
    no_pol_adapter = SimpleNamespace(forward=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not call")))
    with pytest.raises(HallucinationLabError) as exc_nopol:
        check_problem(
            prepared_native,
            config=cfg_native,
            operation="run",
            opt_loss_fn=opt_loss,
            eval_loss_fn=eval_loss,
            adapter=no_pol_adapter,  # type: ignore[arg-type]
        )
    assert exc_nopol.value.diagnostic.code == ErrorCode.CONTRACT

    # 3) Single-adapter conflicting opt vs eval policies MUST fail in check, run_in_memory, and run_loop
    with pytest.raises(HallucinationLabError) as exc_oe_chk:
        check_problem(
            prepared_native,
            config=cfg_native,
            operation="run",
            opt_loss_fn=opt_loss,
            eval_loss_fn=eval_loss,
            eval_protocol=proto_fp32,
        )
    assert exc_oe_chk.value.diagnostic.code == ErrorCode.CONTRACT

    with pytest.raises(HallucinationLabError) as exc_oe_run:
        run_in_memory(
            prepared_native,
            schedule=sched,
            opt_loss_fn=opt_loss,
            eval_loss_fn=eval_loss,
            eval_protocol=proto_fp32,
            optimizer=SGDOptimizer(learning_rate=0.1),
            adapter=native_adapter,
            config=cfg_native,
            feature_strategy=_ToyFeatureStrategy(),
        )
    assert exc_oe_run.value.diagnostic.code == ErrorCode.CONTRACT

    calls_before_loop = native_adapter.call_count
    with pytest.raises(HallucinationLabError) as exc_oe_core:
        run_loop(
            prepared=prepared_native,
            schedule=sched,
            representation=SequenceRepresentation(prepared_native.design_space),
            binder=MultistateBinder(),
            feature_strategy=_ToyFeatureStrategy(),
            adapter=native_adapter,
            opt_loss_fn=opt_loss,
            eval_loss_fn=eval_loss,
            optimizer=SGDOptimizer(learning_rate=0.1),
            backward=BackwardEngine(),
            eval_protocol=proto_fp32,
            precision_policy=pol_native,
            root_seed=11,
        )
    assert exc_oe_core.value.diagnostic.code == ErrorCode.CONTRACT
    assert native_adapter.call_count == calls_before_loop

    # 4) Mismatched or missing StateForwardOutput.precision_policy_digest rejected before Loss
    prepared_f64 = _make_multistate_toy_problem(policy=pol_f64)
    cand_f64 = build_candidate_from_var_seqs(prepared_f64, {"v_short": "AA", "v_long": "AAA"})
    cfg_f64 = RunConfig(
        root_seed=11,
        precision_policy=pol_f64,
        eval_atomic_feature_mode="dynamic_argmax",
        eval_rng_policy="fixed",
    )
    proto_f64 = cfg_f64.build_eval_protocol(eval_loss.metadata)

    bad_out_digest_adapter = _ToyDistogramAdapter(
        precision_policy=pol_f64,
        override_output_policy_digest="0" * 64,
    )
    with pytest.raises(HallucinationLabError) as exc_bad_out:
        evaluate_hard_candidate(
            prepared=prepared_f64,
            candidate=cand_f64,
            eval_protocol=proto_f64,
            eval_loss_fn=eval_loss,
            binder=MultistateBinder(),
            feature_strategy=_ToyFeatureStrategy(),
            adapter=bad_out_digest_adapter,
            commit_seq=0,
            source_step=0,
            eval_seed=11,
        )
    assert exc_bad_out.value.diagnostic.code == ErrorCode.INTEGRITY

    empty_out_digest_adapter = _ToyDistogramAdapter(
        precision_policy=pol_f64,
        override_output_policy_digest="",
    )
    with pytest.raises(HallucinationLabError) as exc_empty_out:
        run_in_memory(
            prepared_f64,
            schedule=sched,
            opt_loss_fn=opt_loss,
            eval_loss_fn=eval_loss,
            optimizer=SGDOptimizer(learning_rate=0.1),
            adapter=empty_out_digest_adapter,
            config=cfg_f64,
            feature_strategy=_ToyFeatureStrategy(),
        )
    assert exc_empty_out.value.diagnostic.code == ErrorCode.CONTRACT


def test_aux_embeddings_forwarded_across_joint_twopass_and_eval_with_aux_grad_and_step_masks() -> None:
    """Strict aux-enabled optimization test: Joint & Two-Pass forward return_aux_embeddings, aux grads flow, and step masks match."""
    from hallucination_lab.core.backward import BackwardEngine
    from hallucination_lab.core.engine import derive_step_rng_bundle
    from hallucination_lab.core.multistate import MultistateBinder

    policy = PrecisionPolicy.fp64_unit()
    prepared = _make_multistate_toy_problem(policy=policy)
    state_ids = tuple(sorted(prepared.state_statics.keys()))
    schedule = PhasedSchedule(
        phases=(
            SchedulePhaseSpec(
                phase_id="aux_phase",
                steps=3,
                atomic_feature_mode="dynamic_argmax",
                soft_weight=1.0,
                hard_weight=0.0,
                temperature=ParamCurve(start=1.0, end=0.5, curve="linear"),
                learning_rate=0.2,
            ),
        )
    )

    observed_opt_masks: list[dict[str, tuple[bool, tuple[int, ...], int]]] = []
    observed_eval_masks: list[dict[str, tuple[bool, tuple[int, ...], int]]] = []

    def _make_aux_loss(aux_weight: float, *, record_masks_to: list | None = None, loss_id: str = "aux_opt") -> FunctionalLoss:
        meta = LossMetadata(
            loss_id=loss_id,
            loss_version="1.0",
            params={"aux_weight": aux_weight},
            term_descriptions={"contact": "distogram contact term", "aux": "single+pair aux embedding energy"},
            direction="minimize",
            comparability_scope="aux_test_scope",
        )

        def _fn(inp: LossInput):
            c_terms = []
            aux_terms = []
            snap: dict[str, tuple[bool, tuple[int, ...], int]] = {}
            for sid in sorted(inp.states.keys()):
                view = inp.states[sid]
                am = view.masks.atom_valid_mask
                assert am is not None, f"atom_valid_mask must not be None in {loss_id}/{sid}"
                assert isinstance(am, np.ndarray) and am.dtype == np.bool_ and am.flags.writeable is False
                expected_active = int(np.sum(np.asarray(view.atom_map.atom_to_token) >= 0))
                assert int(np.sum(am)) == expected_active
                snap[sid] = (am.flags.writeable, am.shape, int(np.sum(am)))
                c_terms.append(-jnp.mean(view.distogram.contact_probs))
                if aux_weight != 0.0:
                    assert "single" in view.forward_out.aux_outputs
                    assert "pair" in view.forward_out.aux_outputs
                    s_emb = view.forward_out.aux_outputs["single"]
                    p_emb = view.forward_out.aux_outputs["pair"]
                    aux_terms.append(jnp.mean(s_emb ** 2) + 0.5 * jnp.mean(p_emb ** 2))
            if record_masks_to is not None:
                record_masks_to.append(snap)
            c_mean = jnp.mean(jnp.stack(c_terms))
            if aux_weight != 0.0:
                a_mean = jnp.asarray(aux_weight, dtype=c_mean.dtype) * jnp.mean(jnp.stack(aux_terms))
            else:
                a_mean = jnp.asarray(0.0, dtype=c_mean.dtype)
            return c_mean + a_mean, {"contact": c_mean, "aux": a_mean}

        return FunctionalLoss(meta, _fn)

    opt_loss_aux = _make_aux_loss(0.75, record_masks_to=observed_opt_masks, loss_id="aux_opt_on")
    opt_loss_no_aux = _make_aux_loss(0.0, loss_id="aux_opt_off")
    eval_loss_aux = _make_aux_loss(0.75, record_masks_to=observed_eval_masks, loss_id="aux_eval_on")

    # 1) Joint vs Two-Pass with return_aux_embeddings=True MUST forward True on EVERY pass & match bit-tightly
    spy_joint = _ToyDistogramAdapter(precision_policy=policy)
    res_joint = run_in_memory(
        prepared,
        schedule=schedule,
        opt_loss_fn=opt_loss_aux,
        eval_loss_fn=eval_loss_aux,
        optimizer=AdamOptimizer(learning_rate=0.15),
        adapter=spy_joint,
        config=RunConfig(
            root_seed=55,
            precision_policy=policy,
            eval_atomic_feature_mode="dynamic_argmax",
            eval_rng_policy="fixed",
            vjp_mode="joint",
            return_aux_embeddings=True,
        ),
        feature_strategy=_ToyFeatureStrategy(),
    )
    spy_twopass = _ToyDistogramAdapter(precision_policy=policy)
    res_twopass = run_in_memory(
        prepared,
        schedule=schedule,
        opt_loss_fn=opt_loss_aux,
        eval_loss_fn=eval_loss_aux,
        optimizer=AdamOptimizer(learning_rate=0.15),
        adapter=spy_twopass,
        config=RunConfig(
            root_seed=55,
            precision_policy=policy,
            eval_atomic_feature_mode="dynamic_argmax",
            eval_rng_policy="fixed",
            vjp_mode="two_pass",
            return_aux_embeddings=True,
        ),
        feature_strategy=_ToyFeatureStrategy(),
    )

    assert res_joint.run_status == RunStatus.COMPLETED
    assert res_twopass.run_status == RunStatus.COMPLETED
    assert len(spy_joint.call_log) > 0 and all(c["return_aux_embeddings"] is True for c in spy_joint.call_log)
    # Two-Pass executes BOTH Pass 1b (initial) AND Pass 2b (re-eval) per state per step -> more forward calls than Joint, ALL with return_aux_embeddings=True!
    assert len(spy_twopass.call_log) > len(spy_joint.call_log)
    assert all(c["return_aux_embeddings"] is True for c in spy_twopass.call_log)

    # Exact opt_loss, eval_score, and design_vars parity between Joint and Two-Pass with aux cotangents
    for oj, ot in zip(res_joint.opt_history, res_twopass.opt_history):
        assert abs(oj.opt_loss - ot.opt_loss) <= 1e-11
    for cj, ct in zip(res_joint.commit_history, res_twopass.commit_history):
        assert cj.candidate.seq_digest == ct.candidate.seq_digest
        assert abs(cj.eval_score - ct.eval_score) <= 1e-11
    for vid in prepared.design_space.vars:
        np.testing.assert_allclose(
            np.asarray(res_joint.engine_result.final_loop_state.design_vars[vid]),
            np.asarray(res_twopass.engine_result.final_loop_state.design_vars[vid]),
            atol=1e-11,
            rtol=1e-11,
        )

    # Step-mask parity between opt (D2) and hard eval (D1)
    assert len(observed_opt_masks) > 0 and len(observed_eval_masks) > 0
    assert observed_opt_masks[0] == observed_eval_masks[0]

    # 2) Direct proof that aux_outputs gradients are non-zero and identical between Joint and Two-Pass
    rep = SequenceRepresentation(prepared.design_space)
    feat = _ToyFeatureStrategy()
    s0 = schedule.initial_state()
    k0 = derive_step_rng_bundle(55, 0, state_ids)
    h0 = rep.project_hard(
        prepared.init_vars,
        prepared.design_space,
        prepared.state_statics,
        prepared.topology_maps,
        s0,
        k0.rep_key,
        k0.rep_key_digest,
    )
    idents = {sid: feat.build_model_identity(prepared.state_statics[sid], prepared.topology_maps[sid], h0) for sid in state_ids}
    amaps = {sid: feat.prepare_atom_map(prepared.state_statics[sid], prepared.topology_maps[sid], h0, s0.atomic_feature_mode) for sid in state_ids}

    _, g_aux_joint, _, _ = BackwardEngine().value_and_grad(
        prepared.init_vars,
        prepared=prepared,
        sched_state=s0,
        hard_decision=h0,
        atom_maps=amaps,
        identities=idents,
        model_keys=k0.model_keys,
        rep_key=k0.rep_key,
        representation=rep,
        binder=MultistateBinder(),
        feature_strategy=feat,
        adapter=_ToyDistogramAdapter(precision_policy=policy),
        loss_fn=opt_loss_aux,
        vjp_mode="joint",
        precision_policy=policy,
        return_aux_embeddings=True,
    )
    _, g_aux_tp, _, _ = BackwardEngine().value_and_grad(
        prepared.init_vars,
        prepared=prepared,
        sched_state=s0,
        hard_decision=h0,
        atom_maps=amaps,
        identities=idents,
        model_keys=k0.model_keys,
        rep_key=k0.rep_key,
        representation=rep,
        binder=MultistateBinder(),
        feature_strategy=feat,
        adapter=_ToyDistogramAdapter(precision_policy=policy),
        loss_fn=opt_loss_aux,
        vjp_mode="two_pass",
        precision_policy=policy,
        return_aux_embeddings=True,
    )
    _, g_no_aux_tp, _, _ = BackwardEngine().value_and_grad(
        prepared.init_vars,
        prepared=prepared,
        sched_state=s0,
        hard_decision=h0,
        atom_maps=amaps,
        identities=idents,
        model_keys=k0.model_keys,
        rep_key=k0.rep_key,
        representation=rep,
        binder=MultistateBinder(),
        feature_strategy=feat,
        adapter=_ToyDistogramAdapter(precision_policy=policy),
        loss_fn=opt_loss_no_aux,
        vjp_mode="two_pass",
        precision_policy=policy,
        return_aux_embeddings=False,
    )
    total_aux_delta = 0.0
    for vid in prepared.design_space.vars:
        np.testing.assert_allclose(np.asarray(g_aux_joint[vid]), np.asarray(g_aux_tp[vid]), atol=1e-11, rtol=1e-11)
        total_aux_delta += float(np.max(np.abs(np.asarray(g_aux_tp[vid]) - np.asarray(g_no_aux_tp[vid]))))
    assert total_aux_delta > 1e-3, f"Aux loss term had negligible gradient effect: {total_aux_delta}"


def test_resume_strict_step_opt_schedule_spec_and_source_step_checks() -> None:
    """Resume MUST verify step==commit==opt.step, source_step==commit_seq, schedule_digest, and schedule_spec_digest before any model call."""
    from hallucination_lab.contracts import ScheduleState
    from hallucination_lab.core.schedule import AdaptivePlateauSchedule

    policy = PrecisionPolicy.fp64_unit()
    prepared = _make_multistate_toy_problem(policy=policy)
    opt_loss = _make_nonlinear_multistate_opt_loss()
    eval_loss = _make_pure_hard_eval_loss(direction="minimize")
    cfg = RunConfig(
        root_seed=909,
        precision_policy=policy,
        eval_atomic_feature_mode="dynamic_argmax",
        eval_rng_policy="fixed",
    )

    sched_a = PhasedSchedule(
        phases=(
            SchedulePhaseSpec(
                phase_id="p0",
                steps=4,
                atomic_feature_mode="fixed_x",
                soft_weight=1.0,
                hard_weight=0.0,
                temperature=ParamCurve(start=1.0, end=0.4, curve="linear"),
                learning_rate=0.2,
            ),
        )
    )
    # Same total_steps=4, same phase_id, DIFFERENT learning_rate -> MUST NOT resume!
    sched_b_diff_lr = PhasedSchedule(
        phases=(
            SchedulePhaseSpec(
                phase_id="p0",
                steps=4,
                atomic_feature_mode="fixed_x",
                soft_weight=1.0,
                hard_weight=0.0,
                temperature=ParamCurve(start=1.0, end=0.4, curve="linear"),
                learning_rate=0.05,
            ),
        )
    )
    assert sched_a.spec_digest != sched_b_diff_lr.spec_digest

    hooks_p1 = InMemoryHooks(checkpoint_at_commits=[2], stop_after_commit=2)
    p1 = run_in_memory(
        prepared,
        schedule=sched_a,
        opt_loss_fn=opt_loss,
        eval_loss_fn=eval_loss,
        optimizer=SGDOptimizer(learning_rate=0.2),
        adapter=_ToyDistogramAdapter(precision_policy=policy),
        config=cfg,
        feature_strategy=_ToyFeatureStrategy(),
        hooks=hooks_p1,
    )
    assert p1.run_status == RunStatus.STOPPED
    snap2 = hooks_p1.checkpoint_states[0]
    assert snap2.step_index == 2 and snap2.commit_seq == 2 and snap2.optimizer_state.step == 2
    assert snap2.schedule_spec_digest == sched_a.spec_digest
    assert snap2.hard_decision.schedule_digest == snap2.schedule_state.schedule_digest

    def _expect_rejected_resume(*, loop_state, p_hist, active_sched=sched_a, expected_code=ErrorCode.INTEGRITY):
        spy = _ToyDistogramAdapter(precision_policy=policy)
        with pytest.raises(HallucinationLabError) as exc:
            run_in_memory(
                prepared,
                schedule=active_sched,
                opt_loss_fn=opt_loss,
                eval_loss_fn=eval_loss,
                optimizer=SGDOptimizer(learning_rate=0.2),
                adapter=spy,
                config=cfg,
                feature_strategy=_ToyFeatureStrategy(),
                initial_loop_state=loop_state,
                parent_history=p_hist,
            )
        assert spy.call_count == 0, f"Rejected resume executed {spy.call_count} forward calls!"
        assert exc.value.diagnostic.code == expected_code

    # 1) commit_seq != step_index
    _expect_rejected_resume(
        loop_state=dataclasses.replace(snap2, commit_seq=1),
        p_hist=p1.commit_history[:2],
        expected_code=ErrorCode.INTEGRITY,
    )

    # 2) optimizer_state.step != step_index
    bad_opt_state = dataclasses.replace(snap2.optimizer_state, step=1)
    _expect_rejected_resume(
        loop_state=dataclasses.replace(snap2, optimizer_state=bad_opt_state),
        p_hist=p1.commit_history,
        expected_code=ErrorCode.INTEGRITY,
    )

    # 3) parent_history source_step != commit_seq (B6)
    bad_src_hist = (
        p1.commit_history[0],
        dataclasses.replace(p1.commit_history[1], source_step=7),
        p1.commit_history[2],
    )
    _expect_rejected_resume(
        loop_state=snap2,
        p_hist=bad_src_hist,
        expected_code=ErrorCode.INTEGRITY,
    )

    # 4) Tampered ScheduleState.schedule_digest
    bad_sched_digest = dataclasses.replace(snap2.schedule_state, schedule_digest="f" * 64)
    _expect_rejected_resume(
        loop_state=dataclasses.replace(snap2, schedule_state=bad_sched_digest),
        p_hist=p1.commit_history,
        expected_code=ErrorCode.INTEGRITY,
    )

    # 5) HardDecision.schedule_digest disagrees with saved ScheduleState.schedule_digest
    s0_state = sched_a.initial_state()
    bad_hd = HardDecision(
        step_index=snap2.hard_decision.step_index,
        var_hard_aa_ids=snap2.hard_decision.var_hard_aa_ids,
        discrete_candidate=snap2.hard_decision.discrete_candidate,
        projection_mode=snap2.hard_decision.projection_mode,
        schedule_digest=s0_state.schedule_digest,  # wrong step's digest!
        rng_key_digest=snap2.hard_decision.rng_key_digest,
    )
    _expect_rejected_resume(
        loop_state=dataclasses.replace(snap2, hard_decision=bad_hd),
        p_hist=p1.commit_history,
        expected_code=ErrorCode.INTEGRITY,
    )

    # 6) Active schedule config changed (different learning_rate, same total_steps) -> INTEGRITY
    _expect_rejected_resume(
        loop_state=snap2,
        p_hist=p1.commit_history,
        active_sched=sched_b_diff_lr,
        expected_code=ErrorCode.INTEGRITY,
    )

    # 7) Missing/empty LoopState.schedule_spec_digest on resume -> CONTRACT
    _expect_rejected_resume(
        loop_state=dataclasses.replace(snap2, schedule_spec_digest=""),
        p_hist=p1.commit_history,
        expected_code=ErrorCode.CONTRACT,
    )

    # 8) Unsupported custom schedule without verifiable spec identity:
    #    runs anew cleanly (schedule_spec_digest == ""), but MUST reject resume with CONTRACT!
    class _UnverifiableCustomSchedule:
        def __init__(self, base: PhasedSchedule) -> None:
            self._base = base

        @property
        def total_steps(self) -> int:
            return self._base.total_steps

        def initial_state(self) -> ScheduleState:
            return self._base.initial_state()

        def advance(self, state: ScheduleState, obs: Any | None = None) -> ScheduleState:
            return self._base.advance(state, obs=obs)

    custom_sched = _UnverifiableCustomSchedule(sched_a)
    custom_hooks = InMemoryHooks(checkpoint_at_commits=[1], stop_after_commit=1)
    custom_p1 = run_in_memory(
        prepared,
        schedule=custom_sched,  # type: ignore[arg-type]
        opt_loss_fn=opt_loss,
        eval_loss_fn=eval_loss,
        optimizer=SGDOptimizer(learning_rate=0.2),
        adapter=_ToyDistogramAdapter(precision_policy=policy),
        config=cfg,
        feature_strategy=_ToyFeatureStrategy(),
        hooks=custom_hooks,
    )
    assert custom_p1.run_status == RunStatus.STOPPED
    assert custom_hooks.checkpoint_states[0].schedule_spec_digest == ""
    _expect_rejected_resume(
        loop_state=custom_hooks.checkpoint_states[0],
        p_hist=custom_p1.commit_history,
        active_sched=custom_sched,
        expected_code=ErrorCode.CONTRACT,
    )

    # 9) Positive control: AdaptivePlateauSchedule preserves adaptive state & resumes bit-identically
    adap_sched = AdaptivePlateauSchedule(
        sched_a,
        patience=1,
        decay_factor=0.5,
        min_lr_multiplier=0.1,
        min_delta=1e-6,
    )
    cont_adap = run_in_memory(
        prepared,
        schedule=adap_sched,
        opt_loss_fn=opt_loss,
        eval_loss_fn=eval_loss,
        optimizer=SGDOptimizer(learning_rate=0.2),
        adapter=_ToyDistogramAdapter(precision_policy=policy),
        config=cfg,
        feature_strategy=_ToyFeatureStrategy(),
    )
    hooks_adap = InMemoryHooks(checkpoint_at_commits=[2], stop_after_commit=2)
    adap_p1 = run_in_memory(
        prepared,
        schedule=adap_sched,
        opt_loss_fn=opt_loss,
        eval_loss_fn=eval_loss,
        optimizer=SGDOptimizer(learning_rate=0.2),
        adapter=_ToyDistogramAdapter(precision_policy=policy),
        config=cfg,
        feature_strategy=_ToyFeatureStrategy(),
        hooks=hooks_adap,
    )
    snap_adap2 = hooks_adap.checkpoint_states[0]
    assert snap_adap2.schedule_spec_digest == adap_sched.spec_digest
    spy_rep = _SpyRepresentation(SequenceRepresentation(prepared.design_space))
    adap_p2 = run_in_memory(
        prepared,
        schedule=adap_sched,
        opt_loss_fn=opt_loss,
        eval_loss_fn=eval_loss,
        optimizer=SGDOptimizer(learning_rate=0.2),
        adapter=_ToyDistogramAdapter(precision_policy=policy),
        config=cfg,
        representation=spy_rep,
        feature_strategy=_ToyFeatureStrategy(),
        initial_loop_state=snap_adap2,
        parent_history=adap_p1.commit_history,
    )
    assert adap_p2.run_status == RunStatus.COMPLETED
    assert [step for step, _, _ in spy_rep.project_calls] == [3, 4]  # never re-projected H_2
    assert adap_p2.engine_result.final_loop_state.schedule_spec_digest == adap_sched.spec_digest
    for c_ref, c_res in zip(cont_adap.commit_history, adap_p2.commit_history):
        assert c_res.candidate.seq_digest == c_ref.candidate.seq_digest
        assert abs(c_res.eval_score - c_ref.eval_score) <= 1e-12
