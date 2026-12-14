"""CPU FP64 total-gradient VJP tests: Joint vs Two-Pass, direct deps, nonlinear multistate, STE & negative controls.

Verifies ``BackwardEngine`` (Joint baseline & exact Two-Pass Multistate VJP),
``LossProtocol``, ``MultistateBinder``, and ``SequenceRepresentation`` in IEEE FP64:
- Nonlinear cross-state Loss + ALL 3 direct dependency paths (``design_vars``,
  ``seq_rep``, ``seq_binding``) + complete differentiable ``Y_s`` PyTree including
  ``aux_outputs`` (r1a #3).
- Repeated source variable bindings across chains & states (exact scatter-add).
- Multi-h central finite differences (``h in {1e-5, 1e-6, 1e-7}``, O(h^2) scaling)
  and exact JVP-VJP symmetry.
- Explicit STE proxy chain (``softmax``, ``identity``, ``none``) preserving direct
  Loss gradients on ``design_vars`` (r1a #2).
- Known-error negative controls (r1a #4: dropped profile term, dropped direct term,
  non-accumulated duplicate binding overwrite, dropped aux_outputs cotangent).
- Conservative ``GradRecord.diff_status`` aggregation & non-finite host error checks.
- Shared ``rep_key`` propagation across ``project_hard`` / ``apply`` / ``Backward``.

NOTE: Uses an independent smooth FP64 synthetic forward model solely to verify the
algebraic/VJP machinery in FP64. This does NOT claim or substitute for real AF3
forward/gradient verification (which is independently tested on GPU in T3/T4).
"""

from __future__ import annotations

from typing import Any, Mapping

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from hallucination_lab.contracts import (
    AF3AtomFeatures,
    AF3BondArrays,
    AF3TemplateArrays,
    ChainSpec,
    DesignBinding,
    DesignSpace,
    DiffDeclaration,
    DistogramOutput,
    ErrorCode,
    FrozenBackgroundMSA,
    GatherInfoArrays,
    HallucinationLabError,
    HardDecision,
    LigandSpec,
    LossInput,
    LossMetadata,
    LossOutput,
    LossProtocol,
    ModelIdentityFeatures,
    PrecisionPolicy,
    PreparedProblem,
    SeqRepresentation,
    SeqRepresentationParams,
    StateForwardOutput,
    StateLossView,
    StateMasks,
    StateStaticInput,
    StateStepFeatures,
    StateTopologyMap,
    StepAtomMap,
)
from hallucination_lab.core.alphabet import (
    AA_ALPHABET_AF3,
    compute_alphabet_digest,
    encode_sequence,
    permutation_matrix_to_af3,
)
from hallucination_lab.core.backward import BackwardEngine
from hallucination_lab.core.features import make_step_masks
from hallucination_lab.core.loss import (
    FunctionalLoss,
    build_pure_hard_loss_input,
    compute_loss,
    resolve_adapter_precision_policy,
    validate_adapter_precision_policy,
    validate_forward_precision_policy,
)
from hallucination_lab.core.multistate import MultistateBinder
from hallucination_lab.core.pytree import pack_forward_output
from hallucination_lab.core.representation import SequenceRepresentation
from hallucination_lab.core.schedule import make_schedule_state

# Frozen pre-test FP64 thresholds (T2)
FP64_VJP_ATOL = 1e-12
FP64_VJP_RTOL = 1e-12
FD_H_GRID = (1e-5, 1e-6, 1e-7)
FD_BEST_ATOL = 1e-8
FD_BEST_RTOL = 1e-7
NORM_ERR_TOL = 1e-8


def _make_dummy_gather() -> GatherInfoArrays:
    return GatherInfoArrays(
        gather_idxs=np.zeros((1,), dtype=np.int32),
        gather_mask=np.zeros((1,), dtype=bool),
        input_shape=np.array([1], dtype=np.int32),
    )


def _make_dummy_atom_map(
    state_id: str,
    token_bucket: int,
    mode: str,
    *,
    num_tokens: int = 8,
    num_active_atoms: int | None = None,
) -> StepAtomMap:
    g = _make_dummy_gather()
    af = AF3AtomFeatures(
        ref_pos=np.zeros((token_bucket, 24, 3), dtype=np.float64),
        ref_mask=np.ones((token_bucket, 24), dtype=bool),
        ref_element=np.ones((token_bucket, 24), dtype=np.int32),
        ref_charge=np.zeros((token_bucket, 24), dtype=np.float64),
        ref_atom_name_chars=np.zeros((token_bucket, 24, 4), dtype=np.int32),
        ref_space_uid=np.zeros((token_bucket, 24), dtype=np.int32),
        pred_dense_atom_mask=np.ones((token_bucket, 24), dtype=bool),
        token_atoms_to_queries=g,
        tokens_to_queries=g,
        tokens_to_keys=g,
        queries_to_keys=g,
        queries_to_token_atoms=g,
    )
    atom_bucket = 128
    n_active = (num_tokens * 2) if num_active_atoms is None else int(num_active_atoms)
    atom_to_token = np.full((atom_bucket,), -1, dtype=np.int32)
    if n_active > 0:
        atom_to_token[:n_active] = np.arange(n_active, dtype=np.int32) % num_tokens
    atom_to_token.setflags(write=False)
    spans = np.zeros((num_tokens, 2), dtype=np.int32)
    spans.setflags(write=False)
    return StepAtomMap(
        atom_to_token=atom_to_token,
        token_atom_spans=spans,
        chain_atom_spans={"A": (0, n_active)},
        token_bucket=token_bucket,
        atom_bucket=atom_bucket,
        num_active_atoms=n_active,
        atomic_feature_mode=mode,  # type: ignore[arg-type]
        feature_seed=0,
        external_env_digest="env_test",
        atom_map_digest=f"atom_{state_id}_{mode}_{n_active}",
        af3_atom_features=af,
    )


def _make_two_state_problem(
    aa_alphabet: tuple[str, ...] = tuple(reversed(AA_ALPHABET_AF3)),
) -> tuple[
    PreparedProblem,
    dict[str, StepAtomMap],
    dict[str, ModelIdentityFeatures],
    dict[str, jax.Array],
]:
    """Two-state (apo + holo) problem with custom alphabet, non-first-chain bindings,
    homomer copy sharing, intra-chain repeated variable slot, and a ligand in holo.

    DesignSpace:
      v_shared: len=3  (bound to apo chain B[1,2,3], apo chain C[1,2,3], AND holo chain B[1,2,3] -> 3x scatter-add!)
      v_repeat: len=2  (v_repeat[0] bound TWICE inside apo chain B[0,4] AND once in holo chain B[0]; v_repeat[1] in holo chain B[4])
    """
    dig = compute_alphabet_digest(aa_alphabet)
    space = DesignSpace(
        vars={"v_shared": 3, "v_repeat": 2},
        aa_alphabet=aa_alphabet,
        alphabet_digest=dig,
    )
    rng = np.random.default_rng(202612)
    init_vars = {
        "v_shared": jnp.asarray(rng.normal(scale=0.6, size=(3, 20)), dtype=jnp.float64),
        "v_repeat": jnp.asarray(rng.normal(scale=0.6, size=(2, 20)), dtype=jnp.float64),
    }

    g = _make_dummy_gather()
    lig = LigandSpec(kind="ccd", ccd_ids=("ATP",))

    def _build_state(state_id: str, with_ligand: bool, include_copy_c: bool):
        chains_list = [
            ChainSpec(chain_id="A", business_entity_id="scaffold", copy_index=1, kind="protein", residue_span=(0, 3), token_span=(0, 3)),
            ChainSpec(chain_id="B", business_entity_id="binder", copy_index=1, kind="protein", residue_span=(3, 8), token_span=(3, 8)),
        ]
        if include_copy_c:
            chains_list.append(
                ChainSpec(chain_id="C", business_entity_id="binder", copy_index=2, kind="protein", residue_span=(8, 12), token_span=(8, 12))
            )
            r_s = 12
        else:
            r_s = 8
        t_s = r_s + (2 if with_ligand else 0)
        if with_ligand:
            chains_list.append(
                ChainSpec(chain_id="L", business_entity_id="atp", copy_index=1, kind="ligand", ligand_spec=lig, residue_span=None, token_span=(r_s, t_s))
            )

        bindings = [
            DesignBinding(var_id="v_repeat", var_indices=(0, 0) if include_copy_c else (0, 1), chain_id="B", residue_indices=(0, 4)),
            DesignBinding(var_id="v_shared", var_indices=(0, 1, 2), chain_id="B", residue_indices=(1, 2, 3)),
        ]
        if include_copy_c:
            # Chain C local 0 is fixed, local 1,2,3 share v_shared[0,1,2].
            bindings.append(
                DesignBinding(var_id="v_shared", var_indices=(0, 1, 2), chain_id="C", residue_indices=(1, 2, 3))
            )

        editable = np.zeros((r_s,), dtype=bool)
        editable[3:8] = True
        if include_copy_c:
            editable[9:12] = True

        fixed_aa = np.full((r_s,), -1, dtype=np.int32)
        fixed_aa[0:3] = encode_sequence("GAV", aa_alphabet)
        if include_copy_c:
            fixed_aa[8] = encode_sequence("W", aa_alphabet)[0]

        tok_bucket = 16
        homolog_counts = np.zeros((tok_bucket, 31), dtype=np.float64)
        homolog_counts[:r_s, :20] = 0.25
        eff_depth = np.ones((tok_bucket,), dtype=np.float64)
        eff_depth[:r_s] = 4.0  # 1 query + 3 homologs

        topo = StateTopologyMap(
            state_id=state_id,
            chains=tuple(chains_list),
            residue_to_chain=np.zeros((r_s,), dtype=np.int32),
            residue_to_token=np.arange(r_s, dtype=np.int32),
            token_to_chain=np.zeros((t_s,), dtype=np.int32),
            token_to_residue=np.array(list(range(r_s)) + ([-1, -1] if with_ligand else []), dtype=np.int32),
            design_bindings=tuple(bindings),
            num_residues=r_s,
            num_tokens=t_s,
            topology_digest=f"topo_{state_id}",
        )
        static = StateStaticInput(
            state_id=state_id,
            fixed_protein_aa=fixed_aa,
            ligands=(lig,) if with_ligand else (),
            background_msa=FrozenBackgroundMSA(
                static_rows=np.zeros((2, tok_bucket), dtype=np.int32),
                msa_mask=np.ones((2, tok_bucket), dtype=bool),
                deletion_matrix=np.zeros((2, tok_bucket), dtype=np.int32),
                is_query_cell=np.ones((2, tok_bucket), dtype=bool),
                static_homolog_profile_counts=homolog_counts,
                effective_unpaired_depth=eff_depth,
                static_deletion_mean=np.zeros((tok_bucket,), dtype=np.float64),
                num_alignments=np.asarray(2, dtype=np.int32),
                msa_bucket=2,
                need_msa_pairing=False,
                resolve_msa_overlaps=True,
                msa_digest=f"msa_{state_id}",
            ),
            templates=AF3TemplateArrays(
                aatype=np.zeros((1, tok_bucket), dtype=np.int32),
                atom_positions=np.zeros((1, tok_bucket, 24, 3), dtype=np.float64),
                atom_mask=np.zeros((1, tok_bucket, 24), dtype=bool),
            ),
            bonds=AF3BondArrays(
                tokens_to_polymer_ligand_bonds=g,
                tokens_to_ligand_ligand_bonds=g,
            ),
            residue_index=np.arange(tok_bucket, dtype=np.int32),
            token_index=np.arange(tok_bucket, dtype=np.int32),
            token_mask_padded=np.array([True] * t_s + [False] * (tok_bucket - t_s), dtype=bool),
            token_bucket=tok_bucket,
            atom_bucket=128,
            feature_seed=7,
            external_env_digest="env_test",
            static_digest=f"static_{state_id}",
        )
        masks = StateMasks(
            editable_residue_mask=editable,
            fixed_residue_mask=~editable,
            msa_homolog_mask=np.ones((r_s,), dtype=bool),
            template_residue_mask=np.zeros((r_s,), dtype=bool),
            protein_token_mask=np.array([True] * r_s + ([False, False] if with_ligand else []), dtype=bool),
            ligand_token_mask=np.array([False] * r_s + ([True, True] if with_ligand else []), dtype=bool),
            designable_token_mask=np.array(list(editable) + ([False, False] if with_ligand else []), dtype=bool),
            token_valid_mask=np.ones((t_s,), dtype=bool),
            pair_valid_mask=np.ones((t_s, t_s), dtype=bool),
        )
        ident = ModelIdentityFeatures(
            asym_id=np.ones((tok_bucket,), dtype=np.int32),
            entity_id=np.ones((tok_bucket,), dtype=np.int32),
            sym_id=np.ones((tok_bucket,), dtype=np.int32),
            token_bucket=tok_bucket,
            identity_digest=f"ident_{state_id}",
        )
        return topo, static, masks, ident

    topo_apo, static_apo, masks_apo, ident_apo = _build_state("s_apo", with_ligand=False, include_copy_c=True)
    topo_holo, static_holo, masks_holo, ident_holo = _build_state("s_holo", with_ligand=True, include_copy_c=False)

    prepared = PreparedProblem(
        design_space=space,
        init_vars=init_vars,
        state_statics={"s_apo": static_apo, "s_holo": static_holo},
        topology_maps={"s_apo": topo_apo, "s_holo": topo_holo},
        static_masks={"s_apo": masks_apo, "s_holo": masks_holo},
        problem_digest="prob_two_state_f64",
    )
    atom_maps = {
        "s_apo": _make_dummy_atom_map("s_apo", 16, "fixed_x", num_tokens=topo_apo.num_tokens, num_active_atoms=24),
        "s_holo": _make_dummy_atom_map("s_holo", 16, "fixed_x", num_tokens=topo_holo.num_tokens, num_active_atoms=18),
    }
    identities = {"s_apo": ident_apo, "s_holo": ident_holo}
    model_keys = {"s_apo": jax.random.PRNGKey(11), "s_holo": jax.random.PRNGKey(22)}
    return prepared, atom_maps, identities, model_keys


class SyntheticFP64FeatureStrategy:
    """Synthetic FP64 feature assembler projecting all 3 sequence channels with alphabet permutation P."""

    def build_model_identity(self, static_s, topo_s, hard_decision):
        raise NotImplementedError

    def prepare_atom_map(self, static_s, topo_s, hard_decision, mode, cache=None):
        raise NotImplementedError

    def assemble_step_features(
        self,
        static_s: StateStaticInput,
        topo_s: StateTopologyMap,
        masks_s: StateMasks,
        atom_map_s: StepAtomMap,
        identity_s: ModelIdentityFeatures,
        binding_s,
        aa_alphabet: tuple[str, ...],
        mode: str,
        rep_params: SeqRepresentationParams,
    ) -> StateStepFeatures:
        dtype = jnp.asarray(binding_s.token_seq).dtype
        P = jnp.asarray(permutation_matrix_to_af3(aa_alphabet), dtype=dtype)
        tb = static_s.token_bucket
        r_s = topo_s.num_residues
        t_s = topo_s.num_tokens

        token_af3 = jnp.asarray(binding_s.token_seq, dtype=dtype) @ P
        msa_q_af3 = jnp.asarray(binding_s.msa_query_seq, dtype=dtype) @ P
        prof_af3 = jnp.asarray(binding_s.profile_seq, dtype=dtype) @ P

        # Pad to (token_bucket, 31/32) matching AF3 conventions.
        aatype_feat = jnp.zeros((tb, 31), dtype=dtype).at[:r_s, :20].set(token_af3)
        if t_s > r_s:
            aatype_feat = aatype_feat.at[r_s:t_s, 20].set(jnp.asarray(1.0, dtype=dtype))
        msa_q_32 = jnp.zeros((tb, 32), dtype=dtype).at[:r_s, :20].set(msa_q_af3)

        hom = jnp.asarray(static_s.background_msa.static_homolog_profile_counts, dtype=dtype)
        depth = jnp.asarray(static_s.background_msa.effective_unpaired_depth, dtype=dtype)[:, None]
        prof_pad = jnp.zeros((tb, 31), dtype=dtype).at[:r_s, :20].set(prof_af3)
        profile = (prof_pad + hom) / depth

        detached: list[str] = []
        if mode == "dynamic_argmax":
            detached.append("atomic_features_dynamic_argmax")
        decl = DiffDeclaration(diff_kind="detached", detached_branches=tuple(detached)) if detached else DiffDeclaration(diff_kind="analytic")

        return StateStepFeatures(
            state_id=static_s.state_id,
            aatype_feat=aatype_feat,
            residue_index=static_s.residue_index,
            token_index=static_s.token_index,
            token_mask=static_s.token_mask_padded,
            editable_token_mask=jnp.zeros((tb,), dtype=jnp.bool_).at[:r_s].set(masks_s.editable_residue_mask),
            num_tokens=t_s,
            token_bucket=tb,
            msa_static_rows=static_s.background_msa.static_rows,
            msa_mask=static_s.background_msa.msa_mask,
            deletion_matrix=static_s.background_msa.deletion_matrix,
            is_query_cell=static_s.background_msa.is_query_cell,
            msa_query_seq_32=msa_q_32,
            profile=profile,
            deletion_mean=static_s.background_msa.static_deletion_mean,
            num_alignments=static_s.background_msa.num_alignments,
            templates=static_s.templates,
            bonds=static_s.bonds,
            topology_digest=topo_s.topology_digest,
            atom_map_digest=atom_map_s.atom_map_digest,
            identity_digest=identity_s.identity_digest,
            atomic_feature_mode=mode,  # type: ignore[arg-type]
            seq_rep_mode=rep_params.mode,
            msa_query_grad=rep_params.msa_query_grad,
            profile_grad=rep_params.profile_grad,
            diff_declaration=decl,
        )


class SyntheticFP64Adapter:
    """Smooth nonlinear FP64 synthetic model exposing distogram + optional aux_outputs (pair, single, nested)."""

    def __init__(
        self,
        *,
        inject_nan: bool = False,
        drop_profile_bug: bool = False,
        precision_policy: PrecisionPolicy | None = None,
        override_output_policy_digest: str | None = None,
        override_output_dtype: Any | None = None,
        override_aux_dtype: Any | None = None,
    ) -> None:
        self._inject_nan = inject_nan
        self._drop_profile_bug = drop_profile_bug
        self.precision_policy: PrecisionPolicy = (
            PrecisionPolicy.fp64_unit() if precision_policy is None else precision_policy
        )
        self._override_output_policy_digest = override_output_policy_digest
        self._override_output_dtype = override_output_dtype
        self._override_aux_dtype = override_aux_dtype
        self.forward_calls: list[dict[str, Any]] = []
        rng = np.random.default_rng(7777)
        self._w_tok = jnp.asarray(rng.normal(scale=0.3, size=(31, 8)), dtype=jnp.float64)
        self._w_msa = jnp.asarray(rng.normal(scale=0.3, size=(32, 8)), dtype=jnp.float64)
        self._w_prof = jnp.asarray(rng.normal(scale=0.3, size=(31, 8)), dtype=jnp.float64)
        self._w_dgram = jnp.asarray(rng.normal(scale=0.2, size=(8, 64)), dtype=jnp.float64)
        self._bin_edges = jnp.linspace(2.3125, 21.6875, 63, dtype=jnp.float64)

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
        self.forward_calls.append({
            "state_id": feats_s.state_id,
            "recycles": recycles,
            "recycle_grad_mode": recycle_grad_mode,
            "return_aux_embeddings": return_aux_embeddings,
        })
        t_s = feats_s.num_tokens
        # Incorporate deterministic key-dependent scaling so Pass 1 & Pass 2 must reuse same model_key!
        key_scale = jnp.asarray(1.0 + 0.1 * (int(jax.random.bits(rng_key)) % 7), dtype=jnp.float64)

        tok = feats_s.aatype_feat[:t_s]
        msa = feats_s.msa_query_seq_32[:t_s]
        prof = feats_s.profile[:t_s]
        if self._drop_profile_bug:
            prof = jax.lax.stop_gradient(prof)

        single = jnp.tanh(tok @ self._w_tok + 0.7 * (msa @ self._w_msa) + 0.5 * (prof @ self._w_prof)) * key_scale
        # Simulate R+1 recycles (with stop_gradient on prev in last_only).
        prev = jnp.zeros_like(single)
        for _ in range(recycles):
            prev = jnp.tanh(single + 0.2 * prev)
            if recycle_grad_mode == "last_only":
                prev = jax.lax.stop_gradient(prev)
        single_out = jnp.tanh(single + 0.2 * prev)

        pair = single_out[:, None, :] * single_out[None, :, :] + 0.3 * (single_out[:, None, :] + single_out[None, :, :])
        half = jnp.einsum("ijd,db->ijb", pair, self._w_dgram)
        logits = half + jnp.swapaxes(half, 0, 1)
        if self._inject_nan:
            logits = logits.at[0, 0, 0].set(jnp.nan)
        probs = jax.nn.softmax(logits, axis=-1)
        contact_probs = jnp.sum(probs[..., :19], axis=-1)

        out_dtype = self._override_output_dtype
        logits_out = logits if out_dtype is None else logits.astype(out_dtype)
        probs_out = probs if out_dtype is None else probs.astype(out_dtype)
        contact_out = contact_probs if out_dtype is None else contact_probs.astype(out_dtype)
        bins_out = self._bin_edges if out_dtype is None else self._bin_edges.astype(out_dtype)

        dgram = DistogramOutput(
            logits=logits_out,
            probs=probs_out,
            bin_edges=bins_out,
            contact_probs=contact_out,
            pair_valid_mask=jnp.ones((t_s, t_s), dtype=jnp.bool_),
            topology_digest=feats_s.topology_digest,
            atom_map_digest=atom_map_s.atom_map_digest,
            identity_digest=identity_s.identity_digest,
        )
        decl = (
            DiffDeclaration(diff_kind="detached", detached_branches=("recycle_prev",))
            if (recycle_grad_mode == "last_only" and recycles > 0)
            else DiffDeclaration(diff_kind="analytic")
        )
        if return_aux_embeddings:
            aux_pair = pair if self._override_aux_dtype is None else pair.astype(self._override_aux_dtype)
            aux_single = single_out if self._override_aux_dtype is None else single_out.astype(self._override_aux_dtype)
            aux_nested0 = jnp.sum(pair, axis=-1)
            if self._override_aux_dtype is not None:
                aux_nested0 = aux_nested0.astype(self._override_aux_dtype)
            aux: dict[str, Any] = {
                "pair": aux_pair,
                "single": aux_single,
                "nested": (aux_nested0, "non_diff_tag", jnp.asarray([1, 2], dtype=jnp.int32)),
            }
        else:
            aux = {}
        out_policy_digest = (
            self.precision_policy.policy_digest
            if self._override_output_policy_digest is None
            else self._override_output_policy_digest
        )
        return StateForwardOutput(
            state_id=feats_s.state_id,
            distogram=dgram,
            aux_outputs=aux,
            recycle_count=recycles,
            recycle_grad_mode=recycle_grad_mode,  # type: ignore[arg-type]
            topology_digest=feats_s.topology_digest,
            atom_map_digest=atom_map_s.atom_map_digest,
            identity_digest=identity_s.identity_digest,
            precision_policy_digest=out_policy_digest,
            finite_ok=jnp.all(jnp.isfinite(logits)),
            diff_declaration=decl,
        )


def _make_full_nonlinear_loss() -> FunctionalLoss:
    """Nonlinear cross-state loss depending on ALL paths: distogram, aux_outputs, vars, seq_rep, seq_binding."""
    meta = LossMetadata(
        loss_id="test.nonlinear_multistate_all_paths",
        loss_version="1.0.0",
        params={"w_aux": 0.4, "w_vars": 0.25, "w_rep": 0.35, "w_bind": 0.3},
        term_descriptions={
            "cross_state_ratio": "Nonlinear ratio + logsumexp coupling holo & apo distograms",
            "aux_embeddings": "Direct dependency on forward_out.aux_outputs (pair, single, nested)",
            "direct_vars": "Direct nonlinear penalty on design_vars",
            "direct_rep": "Direct penalty on seq_rep.pssm and seq_rep.probs",
            "direct_binding": "Direct per-state penalty on seq_binding.continuous_seq & probs",
        },
        direction="minimize",
        comparability_scope="unit_f64",
    )

    def _fn(li: LossInput):
        # Verify explicit separate sched_params and loss_cfg.
        w_sched = jnp.asarray(float(li.sched_params.get("cross_weight", 1.0)), dtype=jnp.float64)
        w_aux = jnp.asarray(float(li.loss_cfg["w_aux"]), dtype=jnp.float64)
        w_vars = jnp.asarray(float(li.loss_cfg["w_vars"]), dtype=jnp.float64)
        w_rep = jnp.asarray(float(li.loss_cfg["w_rep"]), dtype=jnp.float64)
        w_bind = jnp.asarray(float(li.loss_cfg["w_bind"]), dtype=jnp.float64)

        v_apo = li.states["s_apo"]
        v_holo = li.states["s_holo"]

        # 1. Nonlinear cross-state coupling on distogram logits, probs, contact_probs
        c_apo = jnp.mean(v_apo.distogram.contact_probs)
        c_holo = jnp.mean(v_holo.distogram.contact_probs)
        lse_apo = jax.nn.logsumexp(v_apo.distogram.logits[:5, :5, :8])
        lse_holo = jax.nn.logsumexp(v_holo.forward_out.distogram.probs[:5, :5, :8])
        t_cross = w_sched * ((c_holo + 0.3) / (c_apo + 0.7) + 0.05 * lse_apo * lse_holo)

        # 2. Aux outputs (pair, single, nested float leaf) -> tests r1a #3 complete Y_s PyTree!
        t_aux = w_aux * (
            jnp.mean(jnp.square(v_apo.forward_out.aux_outputs["pair"]))
            + jnp.mean(jnp.sin(v_holo.forward_out.aux_outputs["single"]))
            + 0.1 * jnp.mean(v_holo.forward_out.aux_outputs["nested"][0])
        )

        # 3. Direct design_vars
        assert li.design_vars is not None
        t_vars = w_vars * (
            jnp.sum(jnp.square(li.design_vars["v_shared"]))
            + jnp.sum(jnp.sin(li.design_vars["v_repeat"]))
        )

        # 4. Direct seq_rep (both pssm and probs)
        assert li.seq_rep is not None
        t_rep = w_rep * (
            jnp.sum(jnp.square(li.seq_rep.pssm["v_shared"] - 0.05))
            + jnp.sum(li.seq_rep.probs["v_repeat"] * jnp.log(li.seq_rep.probs["v_repeat"] + 1e-12))
        )

        # 5. Direct seq_binding across both states
        t_bind = w_bind * (
            jnp.mean(jnp.square(v_apo.seq_binding.continuous_seq))
            + jnp.mean(jnp.cos(v_holo.seq_binding.probs))
        )

        total = t_cross + t_aux + t_vars + t_rep + t_bind
        return total, {
            "cross_state_ratio": t_cross,
            "aux_embeddings": t_aux,
            "direct_vars": t_vars,
            "direct_rep": t_rep,
            "direct_binding": t_bind,
        }

    return FunctionalLoss(meta, _fn)


def test_joint_vs_two_pass_vs_multi_h_fd_and_jvp_vjp_symmetry() -> None:
    """Verify Joint == Two-Pass == multi-h central FD == JVP symmetry across ALL direct/indirect/aux paths."""
    prepared, atom_maps, identities, model_keys = _make_two_state_problem()
    rep = SequenceRepresentation(design_space=prepared.design_space)
    binder = MultistateBinder()
    feat_strat = SyntheticFP64FeatureStrategy()
    adapter = SyntheticFP64Adapter()
    loss_fn = _make_full_nonlinear_loss()
    engine = BackwardEngine()

    rp = SeqRepresentationParams(
        mode="logits",
        alpha=2.0,
        temperature=0.5,
        soft_weight=0.6,
        hard_weight=0.0,
        bias_placement="post_temp",
        aa_bias={"v_shared": np.linspace(-0.2, 0.2, 60, dtype=np.float64).reshape(3, 20)},
    )
    sched = make_schedule_state(
        step_index=0,
        total_steps=3,
        is_terminal=False,
        phase_id="p0",
        rep_params=rp,
        atomic_feature_mode="fixed_x",
        recycle_count=1,
        recycle_grad_mode="full",
        loss_params={"cross_weight": 1.3},
    )
    rep_key = jax.random.PRNGKey(99)
    hd = rep.project_hard(
        prepared.init_vars,
        prepared.design_space,
        prepared.state_statics,
        prepared.topology_maps,
        sched,
        rep_key,
        "rep_k0",
    )

    lo_j, g_j, rec_j, fwd_j = engine.value_and_grad(
        prepared.init_vars,
        prepared=prepared,
        sched_state=sched,
        hard_decision=hd,
        atom_maps=atom_maps,
        identities=identities,
        model_keys=model_keys,
        rep_key=rep_key,
        representation=rep,
        binder=binder,
        feature_strategy=feat_strat,
        adapter=adapter,
        loss_fn=loss_fn,
        vjp_mode="joint",
        precision_policy=PrecisionPolicy.fp64_unit(),
        return_aux_embeddings=True,
    )
    lo_tp, g_tp, rec_tp, fwd_tp = engine.value_and_grad(
        prepared.init_vars,
        prepared=prepared,
        sched_state=sched,
        hard_decision=hd,
        atom_maps=atom_maps,
        identities=identities,
        model_keys=model_keys,
        rep_key=rep_key,
        representation=rep,
        binder=binder,
        feature_strategy=feat_strat,
        adapter=adapter,
        loss_fn=loss_fn,
        vjp_mode="two_pass",
        precision_policy=PrecisionPolicy.fp64_unit(),
        return_aux_embeddings=True,
    )

    # Exported SeqRepresentation conservatively declares "surrogate" because hard_one_hot carries STE.
    assert rec_j.vjp_mode == "joint" and rec_j.diff_status == "surrogate"
    assert rec_j.surrogate_sources == ("seq_rep_ste",)
    assert rec_tp.vjp_mode == "two_pass" and rec_tp.diff_status == "surrogate"
    assert rec_tp.surrogate_sources == ("seq_rep_ste",)
    np.testing.assert_allclose(float(lo_j.total_loss), float(lo_tp.total_loss), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)
    for vid in ("v_shared", "v_repeat"):
        assert rec_j.grad_norms[vid] > 1e-2  # Non-triviality check.
        np.testing.assert_allclose(np.asarray(g_j[vid]), np.asarray(g_tp[vid]), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)

    # Independent scalar objective for JVP symmetry & multi-h central FD.
    def eval_scalar(dv_map: dict[str, jax.Array]) -> jax.Array:
        sr = rep.apply(dv_map, sched, hd, rep_key=rep_key)
        views = {}
        for sid in ("s_apo", "s_holo"):
            b = binder.bind_state_seq(sr, prepared.state_statics[sid], prepared.topology_maps[sid], prepared.static_masks[sid])
            f = feat_strat.assemble_step_features(
                prepared.state_statics[sid], prepared.topology_maps[sid], prepared.static_masks[sid],
                atom_maps[sid], identities[sid], b, prepared.design_space.aa_alphabet, sched.atomic_feature_mode, sched.rep_params
            )
            o = adapter.forward(f, atom_maps[sid], identities[sid], sched.recycle_count, model_keys[sid], recycle_grad_mode=sched.recycle_grad_mode, return_aux_embeddings=True)
            from hallucination_lab.contracts import StateLossView
            views[sid] = StateLossView(
                state_id=sid, forward_out=o, distogram=o.distogram,
                topology_map=prepared.topology_maps[sid], atom_map=atom_maps[sid],
                identity_features=identities[sid], masks=prepared.static_masks[sid],
                seq_binding=b, static_context=prepared.state_statics[sid],
                reference_structures=prepared.state_statics[sid].reference_structures,
            )
        return compute_loss(
            loss_fn,
            LossInput(states=views, design_vars=dv_map, seq_rep=sr, sched_params=sched.loss_params, loss_cfg=loss_fn.metadata.params),
        ).total_loss

    dv_plain = {k: jnp.asarray(v) for k, v in prepared.init_vars.items()}
    rng = np.random.default_rng(555)
    g_norm = float(jnp.sqrt(sum(jnp.sum(g_tp[k] ** 2) for k in g_tp)))

    for _ in range(5):
        v_dir = {k: jnp.asarray(rng.normal(size=dv_plain[k].shape), dtype=jnp.float64) for k in dv_plain}
        v_norm = float(jnp.sqrt(sum(jnp.sum(v_dir[k] ** 2) for k in v_dir)))
        v_dir = {k: v_dir[k] / v_norm for k in v_dir}

        # 1. Exact JVP vs VJP symmetry (norm-normalized!)
        _, jvp_val = jax.jvp(eval_scalar, (dv_plain,), (v_dir,))
        vjp_dot = float(sum(jnp.sum(g_tp[k] * v_dir[k]) for k in g_tp))
        jvp_norm_err = abs(vjp_dot - float(jvp_val)) / (g_norm + abs(float(jvp_val)) + 1e-12)
        assert jvp_norm_err <= FP64_VJP_ATOL

        # 2a. O(h^2) convergence in truncation-dominated regime (h=1e-3 -> 1e-4, ~100x drop).
        trunc_errs = []
        for h in (1e-3, 1e-4):
            dp = {k: dv_plain[k] + h * v_dir[k] for k in dv_plain}
            dm = {k: dv_plain[k] - h * v_dir[k] for k in dv_plain}
            fd_val = float((eval_scalar(dp) - eval_scalar(dm)) / (2.0 * h))
            trunc_errs.append(abs(vjp_dot - fd_val))
        assert trunc_errs[1] < trunc_errs[0] / 50.0, f"Expected O(h^2) FD convergence, got {trunc_errs}"

        # 2b. Multi-h central FD on frozen T2 grid h in {1e-5, 1e-6, 1e-7}.
        errs = []
        for h in FD_H_GRID:
            dp = {k: dv_plain[k] + h * v_dir[k] for k in dv_plain}
            dm = {k: dv_plain[k] - h * v_dir[k] for k in dv_plain}
            fd_val = float((eval_scalar(dp) - eval_scalar(dm)) / (2.0 * h))
            errs.append(abs(vjp_dot - fd_val))
        best_err = min(errs)
        assert best_err <= FD_BEST_ATOL + FD_BEST_RTOL * abs(vjp_dot), f"errs={errs}"
        assert best_err / (g_norm + abs(vjp_dot) + 1e-12) <= NORM_ERR_TOL


def test_ste_explicit_proxy_chain_and_r1a_direct_grad_preservation() -> None:
    """Verify STE total grad == manual proxy chain + direct terms in Joint & Two-Pass; ste='none' keeps direct grad."""
    prepared, atom_maps, identities, model_keys = _make_two_state_problem()
    rep = SequenceRepresentation(design_space=prepared.design_space)
    binder = MultistateBinder()
    feat_strat = SyntheticFP64FeatureStrategy()
    adapter = SyntheticFP64Adapter()
    loss_fn = _make_full_nonlinear_loss()
    engine = BackwardEngine()

    for ste_backend in ("softmax", "identity"):
        rp = SeqRepresentationParams(
            mode="hard", alpha=2.0, temperature=0.4, soft_weight=1.0, hard_weight=1.0, ste_backend=ste_backend
        )
        sched = make_schedule_state(
            step_index=0, total_steps=2, is_terminal=False, phase_id="hard_ste",
            rep_params=rp, atomic_feature_mode="fixed_x", recycle_count=0,
            loss_params={"cross_weight": 1.0},
        )
        hd = rep.project_hard(
            prepared.init_vars, prepared.design_space, prepared.state_statics,
            prepared.topology_maps, sched, jax.random.PRNGKey(0), "k0",
        )
        lo_j, g_j, rec_j, _ = engine.value_and_grad(
            prepared.init_vars, prepared=prepared, sched_state=sched, hard_decision=hd,
            atom_maps=atom_maps, identities=identities, model_keys=model_keys,
            representation=rep, binder=binder, feature_strategy=feat_strat,
            adapter=adapter, loss_fn=loss_fn, vjp_mode="joint",
            precision_policy=PrecisionPolicy.fp64_unit(), return_aux_embeddings=True,
        )
        lo_tp, g_tp, rec_tp, _ = engine.value_and_grad(
            prepared.init_vars, prepared=prepared, sched_state=sched, hard_decision=hd,
            atom_maps=atom_maps, identities=identities, model_keys=model_keys,
            representation=rep, binder=binder, feature_strategy=feat_strat,
            adapter=adapter, loss_fn=loss_fn, vjp_mode="two_pass",
            precision_policy=PrecisionPolicy.fp64_unit(), return_aux_embeddings=True,
        )
        assert rec_j.diff_status == "surrogate" and rec_j.surrogate_sources == ("seq_rep_ste",)
        assert rec_tp.diff_status == "surrogate" and rec_tp.surrogate_sources == ("seq_rep_ste",)
        np.testing.assert_allclose(float(lo_j.total_loss), float(lo_tp.total_loss), atol=FP64_VJP_ATOL)
        for vid in ("v_shared", "v_repeat"):
            np.testing.assert_allclose(np.asarray(g_j[vid]), np.asarray(g_tp[vid]), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)

        # Independent manual proxy chain: evaluate dL/d(hard_input) at exact one_hot, multiply by d(proxy)/dX,
        # plus direct dL/d(vars) and dL/d(probs, pssm)!
        dv_plain = {k: jnp.asarray(v) for k, v in prepared.init_vars.items()}
        sr_prim = rep.apply(dv_plain, sched, hd)

        def loss_of_channels(hard_seq_map, probs_map, pssm_map, vars_map):
            sr_manual = SeqRepresentation(
                mode="hard",
                continuous_seq=hard_seq_map,
                probs=probs_map,
                pssm=pssm_map,
                hard_one_hot=hard_seq_map,
                hard_aa_ids=sr_prim.hard_aa_ids,
                token_seq=hard_seq_map,
                msa_query_seq=hard_seq_map,
                profile_seq=hard_seq_map,
                diff_declaration=sr_prim.diff_declaration,
            )
            views = {}
            from hallucination_lab.contracts import StateLossView
            for sid in ("s_apo", "s_holo"):
                b = binder.bind_state_seq(sr_manual, prepared.state_statics[sid], prepared.topology_maps[sid], prepared.static_masks[sid])
                f = feat_strat.assemble_step_features(
                    prepared.state_statics[sid], prepared.topology_maps[sid], prepared.static_masks[sid],
                    atom_maps[sid], identities[sid], b, prepared.design_space.aa_alphabet, sched.atomic_feature_mode, sched.rep_params
                )
                o = adapter.forward(f, atom_maps[sid], identities[sid], sched.recycle_count, model_keys[sid], return_aux_embeddings=True)
                views[sid] = StateLossView(
                    state_id=sid, forward_out=o, distogram=o.distogram,
                    topology_map=prepared.topology_maps[sid], atom_map=atom_maps[sid],
                    identity_features=identities[sid], masks=prepared.static_masks[sid],
                    seq_binding=b, static_context=prepared.state_statics[sid],
                    reference_structures=prepared.state_statics[sid].reference_structures,
                )
            return compute_loss(
                loss_fn,
                LossInput(states=views, design_vars=vars_map, seq_rep=sr_manual, sched_params=sched.loss_params, loss_cfg=loss_fn.metadata.params),
            ).total_loss

        exact_oh_map = {
            vid: jax.nn.one_hot(jnp.asarray(hd.var_hard_aa_ids[vid], dtype=jnp.int32), 20, dtype=jnp.float64)
            for vid in dv_plain
        }
        # Exact forward parity with pure hard one-hot!
        manual_loss = loss_of_channels(exact_oh_map, sr_prim.probs, sr_prim.pssm, dv_plain)
        assert abs(float(manual_loss) - float(lo_tp.total_loss)) == 0.0

        ct_hard, ct_probs, ct_pssm, ct_vars = jax.grad(loss_of_channels, argnums=(0, 1, 2, 3))(
            exact_oh_map, sr_prim.probs, sr_prim.pssm, dv_plain
        )
        # Chain through proxy (probs for softmax STE, identity for identity STE), probs, and pssm.
        def proxy_fn(d):
            r = rep.apply(d, sched, hd)
            proxy_map = r.probs if ste_backend == "softmax" else d
            return proxy_map, r.probs, r.pssm

        _, vjp_proxy = jax.vjp(proxy_fn, dv_plain)
        (g_chained_rep,) = vjp_proxy((ct_hard, ct_probs, ct_pssm))
        g_manual_total = {vid: g_chained_rep[vid] + ct_vars[vid] for vid in dv_plain}
        for vid in ("v_shared", "v_repeat"):
            np.testing.assert_allclose(np.asarray(g_tp[vid]), np.asarray(g_manual_total[vid]), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)

    # r1a #2: ste_backend="none" zeros model-only path, preserves direct design_vars Loss term!
    rp_none = SeqRepresentationParams.pure_hard_eval()
    sched_none = make_schedule_state(
        step_index=0, total_steps=1, is_terminal=False, phase_id="none",
        rep_params=rp_none, atomic_feature_mode="fixed_x", recycle_count=0,
    )
    hd_none = rep.project_hard(
        prepared.init_vars, prepared.design_space, prepared.state_statics,
        prepared.topology_maps, sched_none, jax.random.PRNGKey(0), "k0",
    )
    model_only_loss = FunctionalLoss(
        LossMetadata(
            loss_id="test.model_only", loss_version="1.0", params={},
            term_descriptions={"d": "dgram"}, direction="minimize", comparability_scope="s",
        ),
        lambda li: (jnp.mean(li.states["s_apo"].distogram.logits), {"d": jnp.mean(li.states["s_apo"].distogram.logits)}),
    )
    _, g_m0, rec_m0, _ = engine.value_and_grad(
        prepared.init_vars, prepared=prepared, sched_state=sched_none, hard_decision=hd_none,
        atom_maps=atom_maps, identities=identities, model_keys=model_keys,
        representation=rep, binder=binder, feature_strategy=feat_strat,
        adapter=adapter, loss_fn=model_only_loss, vjp_mode="two_pass",
    )
    assert rec_m0.diff_status == "detached"
    for vid in ("v_shared", "v_repeat"):
        assert float(jnp.max(jnp.abs(g_m0[vid]))) == 0.0

    model_plus_direct = FunctionalLoss(
        LossMetadata(
            loss_id="test.model_plus_direct", loss_version="1.0", params={},
            term_descriptions={"d": "dgram", "v": "direct vars"}, direction="minimize", comparability_scope="s",
        ),
        lambda li: (
            jnp.mean(li.states["s_apo"].distogram.logits) + 0.5 * jnp.sum(li.design_vars["v_shared"] ** 2),
            {"d": jnp.mean(li.states["s_apo"].distogram.logits), "v": 0.5 * jnp.sum(li.design_vars["v_shared"] ** 2)},
        ),
    )
    _, g_md, _, _ = engine.value_and_grad(
        prepared.init_vars, prepared=prepared, sched_state=sched_none, hard_decision=hd_none,
        atom_maps=atom_maps, identities=identities, model_keys=model_keys,
        representation=rep, binder=binder, feature_strategy=feat_strat,
        adapter=adapter, loss_fn=model_plus_direct, vjp_mode="two_pass",
    )
    np.testing.assert_allclose(np.asarray(g_md["v_shared"]), np.asarray(prepared.init_vars["v_shared"]), atol=FP64_VJP_ATOL)
    assert float(jnp.max(jnp.abs(g_md["v_repeat"]))) == 0.0


def test_known_error_negative_controls_are_unambiguously_rejected() -> None:
    """r1a #4: Verify dropped profile, dropped direct vars, overwrite-binding, and dropped aux_outputs all FAIL."""
    prepared, atom_maps, identities, model_keys = _make_two_state_problem()
    rep = SequenceRepresentation(design_space=prepared.design_space)
    binder = MultistateBinder()
    feat_strat = SyntheticFP64FeatureStrategy()
    adapter_true = SyntheticFP64Adapter()
    loss_fn = _make_full_nonlinear_loss()
    engine = BackwardEngine()

    rp = SeqRepresentationParams(mode="soft", alpha=2.0, temperature=0.8)
    sched = make_schedule_state(
        step_index=0, total_steps=2, is_terminal=False, phase_id="p0",
        rep_params=rp, atomic_feature_mode="fixed_x", recycle_count=0,
        loss_params={"cross_weight": 1.0},
    )
    hd = rep.project_hard(
        prepared.init_vars, prepared.design_space, prepared.state_statics,
        prepared.topology_maps, sched, jax.random.PRNGKey(0), "k0",
    )
    _, g_true, _, _ = engine.value_and_grad(
        prepared.init_vars, prepared=prepared, sched_state=sched, hard_decision=hd,
        atom_maps=atom_maps, identities=identities, model_keys=model_keys,
        representation=rep, binder=binder, feature_strategy=feat_strat,
        adapter=adapter_true, loss_fn=loss_fn, vjp_mode="two_pass",
        return_aux_embeddings=True,
    )

    g_true_norm = float(jnp.sqrt(sum(jnp.sum(g_true[k] ** 2) for k in g_true)))

    def eval_true_scalar(dv_in):
        from hallucination_lab.contracts import StateLossView
        sr = rep.apply(dv_in, sched, hd)
        views = {}
        for sid in ("s_apo", "s_holo"):
            b = binder.bind_state_seq(sr, prepared.state_statics[sid], prepared.topology_maps[sid], prepared.static_masks[sid])
            f = feat_strat.assemble_step_features(
                prepared.state_statics[sid], prepared.topology_maps[sid], prepared.static_masks[sid],
                atom_maps[sid], identities[sid], b,
                prepared.design_space.aa_alphabet, sched.atomic_feature_mode, sched.rep_params,
            )
            o = adapter_true.forward(
                f, atom_maps[sid], identities[sid], sched.recycle_count, model_keys[sid],
                recycle_grad_mode=sched.recycle_grad_mode,
                return_aux_embeddings=True,
            )
            views[sid] = StateLossView(
                state_id=sid, forward_out=o, distogram=o.distogram,
                topology_map=prepared.topology_maps[sid], atom_map=atom_maps[sid],
                identity_features=identities[sid], masks=prepared.static_masks[sid],
                seq_binding=b, static_context=prepared.state_statics[sid],
                reference_structures=prepared.state_statics[sid].reference_structures,
            )
        return compute_loss(
            loss_fn,
            LossInput(states=views, design_vars=dv_in, seq_rep=sr, sched_params=sched.loss_params, loss_cfg=loss_fn.metadata.params),
        ).total_loss

    def assert_bug_rejected_by_validator(name: str, g_bug) -> None:
        # 1. Norm-normalized gradient discrepancy vs ground truth must exceed frozen NORM_ERR_TOL (1e-8) by >1e4x.
        diff_norm = float(jnp.sqrt(sum(jnp.sum((g_true[k] - g_bug[k]) ** 2) for k in g_true)))
        rel_diff = diff_norm / (g_true_norm + 1e-12)
        assert diff_norm > 1e-3, f"{name}: diff_norm too small ({diff_norm})"
        assert rel_diff > 1e4 * NORM_ERR_TOL, f"{name}: rel_diff={rel_diff} did not clearly exceed NORM_ERR_TOL"

        # 2. Directional central-FD validator along the error direction must PASS g_true and FAIL g_bug by >1e4x!
        v_dir = {k: (g_true[k] - g_bug[k]) / diff_norm for k in g_true}
        h = 1e-5
        dp = {k: prepared.init_vars[k] + h * v_dir[k] for k in prepared.init_vars}
        dm = {k: prepared.init_vars[k] - h * v_dir[k] for k in prepared.init_vars}
        fd_true = float((eval_true_scalar(dp) - eval_true_scalar(dm)) / (2.0 * h))
        dot_true = float(sum(jnp.sum(g_true[k] * v_dir[k]) for k in g_true))
        dot_bug = float(sum(jnp.sum(g_bug[k] * v_dir[k]) for k in g_bug))
        assert abs(dot_true - fd_true) <= FD_BEST_ATOL + FD_BEST_RTOL * abs(fd_true), (
            f"{name}: true gradient failed FD check: {abs(dot_true - fd_true)}"
        )
        assert abs(dot_bug - fd_true) > 1e4 * FD_BEST_ATOL, (
            f"{name}: buggy gradient was NOT rejected by FD validator: {abs(dot_bug - fd_true)}"
        )

    # Known bug 1: Dropped profile gradient.
    _, g_no_prof, _, _ = engine.value_and_grad(
        prepared.init_vars, prepared=prepared, sched_state=sched, hard_decision=hd,
        atom_maps=atom_maps, identities=identities, model_keys=model_keys,
        representation=rep, binder=binder, feature_strategy=feat_strat,
        adapter=SyntheticFP64Adapter(drop_profile_bug=True), loss_fn=loss_fn, vjp_mode="two_pass",
        return_aux_embeddings=True,
    )
    assert_bug_rejected_by_validator("drop_profile_grad", g_no_prof)

    # Known bug 2: Dropped direct design_vars gradient term.
    loss_no_vars = FunctionalLoss(
        LossMetadata(
            loss_id=loss_fn.metadata.loss_id, loss_version="1.0.0", params={**loss_fn.metadata.params, "w_vars": 0.0},
            term_descriptions=loss_fn.metadata.term_descriptions, direction="minimize", comparability_scope="unit_f64",
        ),
        loss_fn._fn,
    )
    _, g_no_vars, _, _ = engine.value_and_grad(
        prepared.init_vars, prepared=prepared, sched_state=sched, hard_decision=hd,
        atom_maps=atom_maps, identities=identities, model_keys=model_keys,
        representation=rep, binder=binder, feature_strategy=feat_strat,
        adapter=adapter_true, loss_fn=loss_no_vars, vjp_mode="two_pass",
        return_aux_embeddings=True,
    )
    assert_bug_rejected_by_validator("drop_direct_vars_grad", g_no_vars)

    # Known bug 3: Dropped aux_outputs cotangent (simulating distogram-only Two-Pass bug).
    loss_no_aux = FunctionalLoss(
        LossMetadata(
            loss_id=loss_fn.metadata.loss_id, loss_version="1.0.0", params={**loss_fn.metadata.params, "w_aux": 0.0},
            term_descriptions=loss_fn.metadata.term_descriptions, direction="minimize", comparability_scope="unit_f64",
        ),
        loss_fn._fn,
    )
    _, g_no_aux, _, _ = engine.value_and_grad(
        prepared.init_vars, prepared=prepared, sched_state=sched, hard_decision=hd,
        atom_maps=atom_maps, identities=identities, model_keys=model_keys,
        representation=rep, binder=binder, feature_strategy=feat_strat,
        adapter=adapter_true, loss_fn=loss_no_aux, vjp_mode="two_pass",
        return_aux_embeddings=True,
    )
    assert_bug_rejected_by_validator("drop_aux_outputs_cotangent", g_no_aux)

    # Known bug 4: Non-accumulating duplicate binding (dropping Chain C copy in apo).
    class BuggySingleCopyBinder(MultistateBinder):
        def bind_state_seq(self, seq_rep, static_s, topo_s, masks_s):
            b = super().bind_state_seq(seq_rep, static_s, topo_s, masks_s)
            if topo_s.state_id == "s_apo":
                # Stop gradient on copy C (global 9..12) to simulate overwrite without scatter-add!
                return b.__class__(
                    state_id=b.state_id,
                    continuous_seq=b.continuous_seq.at[9:12].set(jax.lax.stop_gradient(b.continuous_seq[9:12])),
                    probs=b.probs.at[9:12].set(jax.lax.stop_gradient(b.probs[9:12])),
                    pssm=b.pssm.at[9:12].set(jax.lax.stop_gradient(b.pssm[9:12])),
                    token_seq=b.token_seq.at[9:12].set(jax.lax.stop_gradient(b.token_seq[9:12])),
                    msa_query_seq=b.msa_query_seq.at[9:12].set(jax.lax.stop_gradient(b.msa_query_seq[9:12])),
                    profile_seq=b.profile_seq.at[9:12].set(jax.lax.stop_gradient(b.profile_seq[9:12])),
                    hard_aa_ids=b.hard_aa_ids,
                    diff_declaration=b.diff_declaration,
                )
            return b

    _, g_no_scatter, _, _ = engine.value_and_grad(
        prepared.init_vars, prepared=prepared, sched_state=sched, hard_decision=hd,
        atom_maps=atom_maps, identities=identities, model_keys=model_keys,
        representation=rep, binder=BuggySingleCopyBinder(), feature_strategy=feat_strat,
        adapter=adapter_true, loss_fn=loss_fn, vjp_mode="two_pass",
        return_aux_embeddings=True,
    )
    assert_bug_rejected_by_validator("drop_duplicate_binding_scatter_add", g_no_scatter)


def test_conservative_diff_record_nonfinite_host_errors_and_shared_rep_key() -> None:
    """Verify conservative GradRecord aggregation, host-side non-finite rejection, pure-hard LossInput, and rep_key."""
    prepared, atom_maps, identities, model_keys = _make_two_state_problem()
    rep = SequenceRepresentation(design_space=prepared.design_space)
    binder = MultistateBinder()
    feat_strat = SyntheticFP64FeatureStrategy()
    adapter = SyntheticFP64Adapter()
    loss_fn = _make_full_nonlinear_loss()
    engine = BackwardEngine()

    # 1. Conservative diff_status with dynamic_argmax + last_only R=1 + hard STE.
    atom_maps_dyn = {
        "s_apo": _make_dummy_atom_map("s_apo", 16, "dynamic_argmax", num_tokens=prepared.topology_maps["s_apo"].num_tokens, num_active_atoms=20),
        "s_holo": _make_dummy_atom_map("s_holo", 16, "dynamic_argmax", num_tokens=prepared.topology_maps["s_holo"].num_tokens, num_active_atoms=16),
    }
    sched_det = make_schedule_state(
        step_index=0, total_steps=2, is_terminal=False, phase_id="det",
        rep_params=SeqRepresentationParams(mode="hard", soft_weight=1.0, hard_weight=1.0, ste_backend="softmax"),
        atomic_feature_mode="dynamic_argmax",
        recycle_count=1,
        recycle_grad_mode="last_only",
    )
    hd = rep.project_hard(
        prepared.init_vars, prepared.design_space, prepared.state_statics,
        prepared.topology_maps, sched_det, jax.random.PRNGKey(0), "k0",
    )
    _, _, rec_det, _ = engine.value_and_grad(
        prepared.init_vars, prepared=prepared, sched_state=sched_det, hard_decision=hd,
        atom_maps=atom_maps_dyn, identities=identities, model_keys=model_keys,
        representation=rep, binder=binder, feature_strategy=feat_strat,
        adapter=adapter, loss_fn=loss_fn, vjp_mode="two_pass",
        return_aux_embeddings=True,
    )
    assert rec_det.diff_status == "detached"
    assert "seq_rep_ste" in rec_det.surrogate_sources
    assert {"atomic_features_dynamic_argmax", "recycle_prev"}.issubset(set(rec_det.detached_branches))

    # 2. Non-finite forward output -> ErrorCode.EXECUTION (phase='forward').
    with pytest.raises(HallucinationLabError) as exc_fwd:
        engine.value_and_grad(
            prepared.init_vars, prepared=prepared, sched_state=sched_det, hard_decision=hd,
            atom_maps=atom_maps_dyn, identities=identities, model_keys=model_keys,
            representation=rep, binder=binder, feature_strategy=feat_strat,
            adapter=SyntheticFP64Adapter(inject_nan=True), loss_fn=loss_fn, vjp_mode="two_pass",
            return_aux_embeddings=True,
        )
    assert exc_fwd.value.diagnostic.code == ErrorCode.EXECUTION
    assert exc_fwd.value.diagnostic.phase == "forward"

    # 3. Non-finite backward gradient (sqrt(0)) -> ErrorCode.EXECUTION (phase='backward', NO silent zeroing!).
    nan_grad_loss = FunctionalLoss(
        LossMetadata(
            loss_id="test.nan_grad", loss_version="1.0", params={},
            term_descriptions={"t": "sqrt at 0"}, direction="minimize", comparability_scope="s",
        ),
        lambda li: (
            jnp.sqrt(jnp.sum(jnp.square(li.design_vars["v_shared"] - prepared.init_vars["v_shared"]))),
            {"t": jnp.asarray(0.0, dtype=jnp.float64)},
        ),
    )
    with pytest.raises(HallucinationLabError) as exc_bwd:
        engine.value_and_grad(
            prepared.init_vars, prepared=prepared, sched_state=sched_det, hard_decision=hd,
            atom_maps=atom_maps_dyn, identities=identities, model_keys=model_keys,
            representation=rep, binder=binder, feature_strategy=feat_strat,
            adapter=adapter, loss_fn=nan_grad_loss, vjp_mode="joint",
        )
    assert exc_bwd.value.diagnostic.code == ErrorCode.EXECUTION
    assert exc_bwd.value.diagnostic.phase == "backward"

    # 4. Undeclared loss term MUST be rejected (ErrorCode.CONTRACT).
    bad_term_loss = FunctionalLoss(
        LossMetadata(
            loss_id="test.bad_terms", loss_version="1.0", params={},
            term_descriptions={"declared": "only declared term"}, direction="minimize", comparability_scope="s",
        ),
        lambda li: (jnp.asarray(1.0, dtype=jnp.float64), {"declared": jnp.asarray(1.0), "undeclared": jnp.asarray(0.0)}),
    )
    with pytest.raises(HallucinationLabError) as exc_term:
        engine.value_and_grad(
            prepared.init_vars, prepared=prepared, sched_state=sched_det, hard_decision=hd,
            atom_maps=atom_maps_dyn, identities=identities, model_keys=model_keys,
            representation=rep, binder=binder, feature_strategy=feat_strat,
            adapter=adapter, loss_fn=bad_term_loss, vjp_mode="joint",
        )
    assert exc_term.value.diagnostic.code == ErrorCode.CONTRACT

    # 5. Pure-hard LossInput isolates EvalProtocol from design_vars, seq_rep, and sched_params.
    pure_li = build_pure_hard_loss_input(states={}, loss_cfg={"cutoff": 8.0})
    assert pure_li.design_vars is None and pure_li.seq_rep is None and dict(pure_li.sched_params) == {}

    # 6. Shared rep_key propagation verified in both joint and two_pass.
    seen_keys: list[Any] = []

    class KeyRecordingRep(SequenceRepresentation):
        def apply(self, design_vars, sched_state, hard_decision, rep_key=None):
            seen_keys.append(rep_key)
            return super().apply(design_vars, sched_state, hard_decision, rep_key=rep_key)

    k_rep = jax.random.PRNGKey(4242)
    rec_rep = KeyRecordingRep(design_space=prepared.design_space)
    for mode in ("joint", "two_pass"):
        engine.value_and_grad(
            prepared.init_vars, prepared=prepared, sched_state=sched_det, hard_decision=hd,
            atom_maps=atom_maps_dyn, identities=identities, model_keys=model_keys,
            rep_key=k_rep, representation=rec_rep, binder=binder,
            feature_strategy=feat_strat, adapter=adapter, loss_fn=loss_fn, vjp_mode=mode,
            return_aux_embeddings=True,
        )
    assert len(seen_keys) == 2
    assert all(k is k_rep for k in seen_keys)


def test_precision_policy_validation_adapter_forward_and_loss_dtype() -> None:
    """B1+B2: Validate adapter policy before forward, output metadata before Loss, and loss_dtype in Joint & Two-Pass."""
    from types import SimpleNamespace

    prepared, atom_maps, identities, model_keys = _make_two_state_problem()
    rep = SequenceRepresentation(design_space=prepared.design_space)
    binder = MultistateBinder()
    feat_strat = SyntheticFP64FeatureStrategy()
    engine = BackwardEngine()
    sched = make_schedule_state(
        step_index=0, total_steps=2, is_terminal=False, phase_id="p0",
        rep_params=SeqRepresentationParams(mode="soft", alpha=2.0, temperature=0.8),
        atomic_feature_mode="fixed_x", recycle_count=0,
    )
    hd = rep.project_hard(
        prepared.init_vars, prepared.design_space, prepared.state_statics,
        prepared.topology_maps, sched, jax.random.PRNGKey(0), "k0",
    )

    loss_calls = {"n": 0}

    def _counting_loss_fn(li: LossInput):
        loss_calls["n"] += 1
        val = jnp.mean(li.states["s_apo"].distogram.logits) + jnp.mean(li.states["s_holo"].distogram.logits)
        return val, {"d": val}

    counting_loss = FunctionalLoss(
        LossMetadata(
            loss_id="test.counting", loss_version="1.0", params={},
            term_descriptions={"d": "dgram"}, direction="minimize", comparability_scope="s",
        ),
        _counting_loss_fn,
    )

    # 1. Shared adapter validator rejects missing precision_policy (NEVER guesses from array dtype!).
    no_pol_adapter = SimpleNamespace(forward=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not call")))
    with pytest.raises(HallucinationLabError) as exc_nopol:
        resolve_adapter_precision_policy(no_pol_adapter, phase="test.precision")
    assert exc_nopol.value.diagnostic.code == ErrorCode.CONTRACT

    # Omitting precision_policy in BackwardEngine also rejects adapter without precision_policy BEFORE forward!
    with pytest.raises(HallucinationLabError) as exc_bwd_nopol:
        engine.value_and_grad(
            prepared.init_vars, prepared=prepared, sched_state=sched, hard_decision=hd,
            atom_maps=atom_maps, identities=identities, model_keys=model_keys,
            representation=rep, binder=binder, feature_strategy=feat_strat,
            adapter=no_pol_adapter,  # type: ignore[arg-type]
            loss_fn=counting_loss, vjp_mode="joint",
        )
    assert exc_bwd_nopol.value.diagnostic.code == ErrorCode.CONTRACT

    # 2. Requesting native_af3() against an actual fp32_verification() adapter MUST fail even though param/output/loss dtypes all == float32!
    fp32_adapter = SimpleNamespace(precision_policy=PrecisionPolicy.fp32_verification())
    with pytest.raises(HallucinationLabError) as exc_native_fp32:
        validate_adapter_precision_policy(fp32_adapter, PrecisionPolicy.native_af3(), phase="test.precision")
    assert exc_native_fp32.value.diagnostic.code == ErrorCode.CONTRACT
    assert "model_compute_dtype" in exc_native_fp32.value.diagnostic.message

    # Inconsistent loaded_params.precision_policy -> ErrorCode.INTEGRITY.
    inconsistent_adapter = SimpleNamespace(
        precision_policy=PrecisionPolicy.native_af3(),
        loaded_params=SimpleNamespace(precision_policy=PrecisionPolicy.fp32_verification()),
    )
    with pytest.raises(HallucinationLabError) as exc_loaded:
        validate_adapter_precision_policy(inconsistent_adapter, PrecisionPolicy.native_af3(), phase="test.precision")
    assert exc_loaded.value.diagnostic.code == ErrorCode.INTEGRITY

    # Adapter mismatch in BackwardEngine rejects BEFORE ANY adapter.forward call!
    spy_mismatch_adapter = SyntheticFP64Adapter(precision_policy=PrecisionPolicy.fp64_unit())
    with pytest.raises(HallucinationLabError) as exc_bwd_mis:
        engine.value_and_grad(
            prepared.init_vars, prepared=prepared, sched_state=sched, hard_decision=hd,
            atom_maps=atom_maps, identities=identities, model_keys=model_keys,
            representation=rep, binder=binder, feature_strategy=feat_strat,
            adapter=spy_mismatch_adapter, loss_fn=counting_loss, vjp_mode="two_pass",
            precision_policy=PrecisionPolicy.fp32_verification(),
        )
    assert exc_bwd_mis.value.diagnostic.code == ErrorCode.CONTRACT
    assert len(spy_mismatch_adapter.forward_calls) == 0  # Rejected BEFORE first model call!

    # 3. Output metadata validation rejects empty/mismatched precision_policy_digest & wrong dtypes BEFORE Loss!
    for mode in ("joint", "two_pass"):
        loss_calls["n"] = 0
        empty_dig_adapter = SyntheticFP64Adapter(override_output_policy_digest="")
        with pytest.raises(HallucinationLabError) as exc_empty_d:
            engine.value_and_grad(
                prepared.init_vars, prepared=prepared, sched_state=sched, hard_decision=hd,
                atom_maps=atom_maps, identities=identities, model_keys=model_keys,
                representation=rep, binder=binder, feature_strategy=feat_strat,
                adapter=empty_dig_adapter, loss_fn=counting_loss, vjp_mode=mode,
                precision_policy=PrecisionPolicy.fp64_unit(),
            )
        assert exc_empty_d.value.diagnostic.code == ErrorCode.CONTRACT
        assert loss_calls["n"] == 0  # Rejected BEFORE Loss!

        bad_dig_adapter = SyntheticFP64Adapter(
            override_output_policy_digest=PrecisionPolicy.fp32_verification().policy_digest
        )
        with pytest.raises(HallucinationLabError) as exc_bad_d:
            engine.value_and_grad(
                prepared.init_vars, prepared=prepared, sched_state=sched, hard_decision=hd,
                atom_maps=atom_maps, identities=identities, model_keys=model_keys,
                representation=rep, binder=binder, feature_strategy=feat_strat,
                adapter=bad_dig_adapter, loss_fn=counting_loss, vjp_mode=mode,
                precision_policy=PrecisionPolicy.fp64_unit(),
            )
        assert exc_bad_d.value.diagnostic.code == ErrorCode.INTEGRITY
        assert loss_calls["n"] == 0

        wrong_out_dtype_adapter = SyntheticFP64Adapter(override_output_dtype=jnp.float32)
        with pytest.raises(HallucinationLabError) as exc_out_dt:
            engine.value_and_grad(
                prepared.init_vars, prepared=prepared, sched_state=sched, hard_decision=hd,
                atom_maps=atom_maps, identities=identities, model_keys=model_keys,
                representation=rep, binder=binder, feature_strategy=feat_strat,
                adapter=wrong_out_dtype_adapter, loss_fn=counting_loss, vjp_mode=mode,
                precision_policy=PrecisionPolicy.fp64_unit(),
            )
        assert exc_out_dt.value.diagnostic.code == ErrorCode.CONTRACT
        assert loss_calls["n"] == 0

        wrong_aux_dtype_adapter = SyntheticFP64Adapter(override_aux_dtype=jnp.float32)
        with pytest.raises(HallucinationLabError) as exc_aux_dt:
            engine.value_and_grad(
                prepared.init_vars, prepared=prepared, sched_state=sched, hard_decision=hd,
                atom_maps=atom_maps, identities=identities, model_keys=model_keys,
                representation=rep, binder=binder, feature_strategy=feat_strat,
                adapter=wrong_aux_dtype_adapter, loss_fn=counting_loss, vjp_mode=mode,
                precision_policy=PrecisionPolicy.fp64_unit(),
                return_aux_embeddings=True,
            )
        assert exc_aux_dt.value.diagnostic.code == ErrorCode.CONTRACT
        assert loss_calls["n"] == 0

    # 4. All optimization compute_loss paths enforce expected_dtype == policy.loss_dtype!
    wrong_dtype_loss = FunctionalLoss(
        LossMetadata(
            loss_id="test.fp32_loss", loss_version="1.0", params={},
            term_descriptions={"d": "downcast fp32"}, direction="minimize", comparability_scope="s",
        ),
        lambda li: (
            jnp.mean(li.states["s_apo"].distogram.logits).astype(jnp.float32),
            {"d": jnp.mean(li.states["s_apo"].distogram.logits).astype(jnp.float32)},
        ),
    )
    for mode in ("joint", "two_pass"):
        with pytest.raises(HallucinationLabError) as exc_ldt:
            engine.value_and_grad(
                prepared.init_vars, prepared=prepared, sched_state=sched, hard_decision=hd,
                atom_maps=atom_maps, identities=identities, model_keys=model_keys,
                representation=rep, binder=binder, feature_strategy=feat_strat,
                adapter=SyntheticFP64Adapter(), loss_fn=wrong_dtype_loss, vjp_mode=mode,
                precision_policy=PrecisionPolicy.fp64_unit(),
            )
        assert exc_ldt.value.diagnostic.code == ErrorCode.CONTRACT
        assert exc_ldt.value.diagnostic.field == "total_loss.dtype"

    # 5. Direct valid validate_forward_precision_policy returns verified digest.
    adapter_ok = SyntheticFP64Adapter()
    lo_ok, _, _, fwds_ok = engine.value_and_grad(
        prepared.init_vars, prepared=prepared, sched_state=sched, hard_decision=hd,
        atom_maps=atom_maps, identities=identities, model_keys=model_keys,
        representation=rep, binder=binder, feature_strategy=feat_strat,
        adapter=adapter_ok, loss_fn=counting_loss, vjp_mode="joint",
    )
    assert lo_ok.total_loss.dtype == jnp.float64
    for sid in ("s_apo", "s_holo"):
        assert (
            validate_forward_precision_policy(fwds_ok[sid], PrecisionPolicy.fp64_unit(), phase="test")
            == PrecisionPolicy.fp64_unit().policy_digest
        )


def test_return_aux_embeddings_strict_spy_joint_and_two_pass_direct_aux_grad() -> None:
    """B3: Forward return_aux_embeddings identically in Joint, Two-Pass Pass 1b, and Two-Pass Pass 2b."""
    prepared, atom_maps, identities, model_keys = _make_two_state_problem()
    rep = SequenceRepresentation(design_space=prepared.design_space)
    binder = MultistateBinder()
    feat_strat = SyntheticFP64FeatureStrategy()
    engine = BackwardEngine()
    sched = make_schedule_state(
        step_index=0, total_steps=2, is_terminal=False, phase_id="p0",
        rep_params=SeqRepresentationParams(mode="soft", alpha=2.0, temperature=0.7),
        atomic_feature_mode="fixed_x", recycle_count=1,
    )
    hd = rep.project_hard(
        prepared.init_vars, prepared.design_space, prepared.state_statics,
        prepared.topology_maps, sched, jax.random.PRNGKey(0), "k0",
    )

    # Non-bool return_aux_embeddings rejected.
    with pytest.raises(HallucinationLabError) as exc_flag:
        engine.value_and_grad(
            prepared.init_vars, prepared=prepared, sched_state=sched, hard_decision=hd,
            atom_maps=atom_maps, identities=identities, model_keys=model_keys,
            representation=rep, binder=binder, feature_strategy=feat_strat,
            adapter=SyntheticFP64Adapter(), loss_fn=_make_full_nonlinear_loss(),
            vjp_mode="joint", return_aux_embeddings=1,  # type: ignore[arg-type]
        )
    assert exc_flag.value.diagnostic.code == ErrorCode.CONTRACT

    # 1. return_aux_embeddings=False forwarded to EVERY pass (Joint: 2 calls; Two-Pass: 4 calls = Pass 1b + Pass 2b).
    dgram_only_loss = FunctionalLoss(
        LossMetadata(
            loss_id="test.dgram_only", loss_version="1.0", params={},
            term_descriptions={"d": "dgram"}, direction="minimize", comparability_scope="s",
        ),
        lambda li: (
            jnp.mean(li.states["s_apo"].distogram.logits) + jnp.mean(li.states["s_holo"].distogram.probs),
            {"d": jnp.mean(li.states["s_apo"].distogram.logits) + jnp.mean(li.states["s_holo"].distogram.probs)},
        ),
    )
    spy_j_false = SyntheticFP64Adapter()
    _, g_jf, _, fwds_jf = engine.value_and_grad(
        prepared.init_vars, prepared=prepared, sched_state=sched, hard_decision=hd,
        atom_maps=atom_maps, identities=identities, model_keys=model_keys,
        representation=rep, binder=binder, feature_strategy=feat_strat,
        adapter=spy_j_false, loss_fn=dgram_only_loss, vjp_mode="joint",
        precision_policy=PrecisionPolicy.fp64_unit(), return_aux_embeddings=False,
    )
    spy_tp_false = SyntheticFP64Adapter()
    _, g_tpf, _, fwds_tpf = engine.value_and_grad(
        prepared.init_vars, prepared=prepared, sched_state=sched, hard_decision=hd,
        atom_maps=atom_maps, identities=identities, model_keys=model_keys,
        representation=rep, binder=binder, feature_strategy=feat_strat,
        adapter=spy_tp_false, loss_fn=dgram_only_loss, vjp_mode="two_pass",
        precision_policy=PrecisionPolicy.fp64_unit(), return_aux_embeddings=False,
    )
    assert len(spy_j_false.forward_calls) == 2
    assert len(spy_tp_false.forward_calls) == 4  # Pass 1b (2 states) + Pass 2b re-eval (2 states)
    assert all(c["return_aux_embeddings"] is False for c in spy_j_false.forward_calls)
    assert all(c["return_aux_embeddings"] is False for c in spy_tp_false.forward_calls)
    for sid in ("s_apo", "s_holo"):
        assert dict(fwds_jf[sid].aux_outputs) == {}
        assert dict(fwds_tpf[sid].aux_outputs) == {}
    for vid in ("v_shared", "v_repeat"):
        np.testing.assert_allclose(np.asarray(g_jf[vid]), np.asarray(g_tpf[vid]), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)

    # 2. return_aux_embeddings=True forwarded to EVERY pass + direct aux-ONLY Loss exact total gradient!
    aux_only_loss = FunctionalLoss(
        LossMetadata(
            loss_id="test.aux_only", loss_version="1.0", params={},
            term_descriptions={"aux": "direct aux pair+single+nested"}, direction="minimize", comparability_scope="s",
        ),
        lambda li: (
            jnp.mean(jnp.square(li.states["s_apo"].forward_out.aux_outputs["pair"]))
            + jnp.mean(jnp.sin(li.states["s_holo"].forward_out.aux_outputs["single"]))
            + 0.2 * jnp.mean(li.states["s_holo"].forward_out.aux_outputs["nested"][0]),
            {
                "aux": jnp.mean(jnp.square(li.states["s_apo"].forward_out.aux_outputs["pair"]))
                + jnp.mean(jnp.sin(li.states["s_holo"].forward_out.aux_outputs["single"]))
                + 0.2 * jnp.mean(li.states["s_holo"].forward_out.aux_outputs["nested"][0])
            },
        ),
    )
    spy_j_true = SyntheticFP64Adapter()
    lo_jt, g_jt, rec_jt, fwds_jt = engine.value_and_grad(
        prepared.init_vars, prepared=prepared, sched_state=sched, hard_decision=hd,
        atom_maps=atom_maps, identities=identities, model_keys=model_keys,
        representation=rep, binder=binder, feature_strategy=feat_strat,
        adapter=spy_j_true, loss_fn=aux_only_loss, vjp_mode="joint",
        precision_policy=PrecisionPolicy.fp64_unit(), return_aux_embeddings=True,
    )
    spy_tp_true = SyntheticFP64Adapter()
    lo_tpt, g_tpt, rec_tpt, fwds_tpt = engine.value_and_grad(
        prepared.init_vars, prepared=prepared, sched_state=sched, hard_decision=hd,
        atom_maps=atom_maps, identities=identities, model_keys=model_keys,
        representation=rep, binder=binder, feature_strategy=feat_strat,
        adapter=spy_tp_true, loss_fn=aux_only_loss, vjp_mode="two_pass",
        precision_policy=PrecisionPolicy.fp64_unit(), return_aux_embeddings=True,
    )
    assert len(spy_j_true.forward_calls) == 2
    assert len(spy_tp_true.forward_calls) == 4  # Pass 1b (2 states) + Pass 2b re-eval (2 states)
    assert all(c["return_aux_embeddings"] is True for c in spy_j_true.forward_calls)
    assert all(c["return_aux_embeddings"] is True for c in spy_tp_true.forward_calls)
    assert "pair" in fwds_jt["s_apo"].aux_outputs and "single" in fwds_tpt["s_holo"].aux_outputs
    np.testing.assert_allclose(float(lo_jt.total_loss), float(lo_tpt.total_loss), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)
    for vid in ("v_shared", "v_repeat"):
        assert rec_tpt.grad_norms[vid] > 1e-2  # Non-trivial aux gradient!
        np.testing.assert_allclose(np.asarray(g_jt[vid]), np.asarray(g_tpt[vid]), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)

    # Multi-h FD verification of aux-only gradient along a unit direction.
    rng = np.random.default_rng(9001)
    dv_plain = {k: jnp.asarray(v) for k, v in prepared.init_vars.items()}
    v_dir = {k: jnp.asarray(rng.normal(size=dv_plain[k].shape), dtype=jnp.float64) for k in dv_plain}
    v_norm = float(jnp.sqrt(sum(jnp.sum(v_dir[k] ** 2) for k in v_dir)))
    v_dir = {k: v_dir[k] / v_norm for k in v_dir}
    vjp_dot = float(sum(jnp.sum(g_tpt[k] * v_dir[k]) for k in g_tpt))

    def _eval_aux_scalar(dv_in):
        lo, _, _, _ = engine.value_and_grad(
            dv_in, prepared=prepared, sched_state=sched, hard_decision=hd,
            atom_maps=atom_maps, identities=identities, model_keys=model_keys,
            representation=rep, binder=binder, feature_strategy=feat_strat,
            adapter=spy_j_true, loss_fn=aux_only_loss, vjp_mode="joint",
            precision_policy=PrecisionPolicy.fp64_unit(), return_aux_embeddings=True,
        )
        return float(lo.total_loss)

    errs = []
    for h in FD_H_GRID:
        dp = {k: dv_plain[k] + h * v_dir[k] for k in dv_plain}
        dm = {k: dv_plain[k] - h * v_dir[k] for k in dv_plain}
        fd_val = (_eval_aux_scalar(dp) - _eval_aux_scalar(dm)) / (2.0 * h)
        errs.append(abs(vjp_dot - fd_val))
    assert min(errs) <= FD_BEST_ATOL + FD_BEST_RTOL * abs(vjp_dot)


def test_backward_direct_continuous_and_hard_loss_gradients_and_labels() -> None:
    """B4: Direct continuous_seq/hard_one_hot Loss gradients match exact STE/blocked formulas & conservative labels."""
    prepared, atom_maps, identities, model_keys = _make_two_state_problem()
    rep = SequenceRepresentation(design_space=prepared.design_space)
    binder = MultistateBinder()
    feat_strat = SyntheticFP64FeatureStrategy()
    adapter = SyntheticFP64Adapter()
    engine = BackwardEngine()

    rng = np.random.default_rng(4444)
    w_shared = jnp.asarray(rng.normal(size=(3, 20)), dtype=jnp.float64)
    w_repeat = jnp.asarray(rng.normal(size=(2, 20)), dtype=jnp.float64)

    # 1. Hard mode + identity STE + ALL THREE model channels "soft":
    #    Direct Loss on seq_rep.continuous_seq & seq_rep.hard_one_hot MUST get exact identity STE grad AND label "surrogate"!
    rp_hard_id_soft = SeqRepresentationParams(
        mode="hard",
        alpha=2.0,
        temperature=0.5,
        soft_weight=1.0,
        hard_weight=1.0,
        ste_backend="identity",
        token_seq_source="soft",
        msa_query_source="soft",
        profile_source="soft",
        msa_query_grad=True,
        profile_grad=True,
    )
    sched_his = make_schedule_state(
        step_index=0, total_steps=2, is_terminal=False, phase_id="hard_id_soft_ch",
        rep_params=rp_hard_id_soft, atomic_feature_mode="fixed_x", recycle_count=0,
    )
    hd_his = rep.project_hard(
        prepared.init_vars, prepared.design_space, prepared.state_statics,
        prepared.topology_maps, sched_his, jax.random.PRNGKey(0), "k0",
    )
    direct_cont_hard_loss = FunctionalLoss(
        LossMetadata(
            loss_id="test.direct_cont_hard", loss_version="1.0", params={},
            term_descriptions={"cont": "direct continuous_seq", "hard": "direct hard_one_hot"},
            direction="minimize", comparability_scope="s",
        ),
        lambda li: (
            jnp.sum(li.seq_rep.continuous_seq["v_shared"] * w_shared)
            + 2.0 * jnp.sum(li.seq_rep.hard_one_hot["v_repeat"] * w_repeat),
            {
                "cont": jnp.sum(li.seq_rep.continuous_seq["v_shared"] * w_shared),
                "hard": 2.0 * jnp.sum(li.seq_rep.hard_one_hot["v_repeat"] * w_repeat),
            },
        ),
    )
    for mode in ("joint", "two_pass"):
        _, g, rec, _ = engine.value_and_grad(
            prepared.init_vars, prepared=prepared, sched_state=sched_his, hard_decision=hd_his,
            atom_maps=atom_maps, identities=identities, model_keys=model_keys,
            representation=rep, binder=binder, feature_strategy=feat_strat,
            adapter=adapter, loss_fn=direct_cont_hard_loss, vjp_mode=mode,
            precision_policy=PrecisionPolicy.fp64_unit(),
        )
        assert rec.diff_status == "surrogate"  # Never false "analytic"!
        assert rec.surrogate_sources == ("seq_rep_ste",)
        np.testing.assert_allclose(np.asarray(g["v_shared"]), np.asarray(w_shared), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)
        np.testing.assert_allclose(np.asarray(g["v_repeat"]), 2.0 * np.asarray(w_repeat), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)

    # 2. Hard mode + ste_backend="none" + all three model channels "soft":
    #    Direct continuous_seq/hard_one_hot gradients are blocked (0.0), direct design_vars preserved, label "detached"!
    rp_hard_none_soft = SeqRepresentationParams(
        mode="hard", soft_weight=1.0, hard_weight=1.0, ste_backend="none",
        token_seq_source="soft", msa_query_source="soft", profile_source="soft",
    )
    sched_hns = make_schedule_state(
        step_index=0, total_steps=2, is_terminal=False, phase_id="hard_none_soft_ch",
        rep_params=rp_hard_none_soft, atomic_feature_mode="fixed_x", recycle_count=0,
    )
    hd_hns = rep.project_hard(
        prepared.init_vars, prepared.design_space, prepared.state_statics,
        prepared.topology_maps, sched_hns, jax.random.PRNGKey(0), "k0",
    )
    blocked_plus_vars_loss = FunctionalLoss(
        LossMetadata(
            loss_id="test.blocked_plus_vars", loss_version="1.0", params={},
            term_descriptions={"hard": "blocked hard_one_hot", "vars": "direct vars"},
            direction="minimize", comparability_scope="s",
        ),
        lambda li: (
            jnp.sum(li.seq_rep.hard_one_hot["v_repeat"] * w_repeat)
            + 0.5 * jnp.sum(li.design_vars["v_shared"] ** 2),
            {
                "hard": jnp.sum(li.seq_rep.hard_one_hot["v_repeat"] * w_repeat),
                "vars": 0.5 * jnp.sum(li.design_vars["v_shared"] ** 2),
            },
        ),
    )
    for mode in ("joint", "two_pass"):
        _, g_bn, rec_bn, _ = engine.value_and_grad(
            prepared.init_vars, prepared=prepared, sched_state=sched_hns, hard_decision=hd_hns,
            atom_maps=atom_maps, identities=identities, model_keys=model_keys,
            representation=rep, binder=binder, feature_strategy=feat_strat,
            adapter=adapter, loss_fn=blocked_plus_vars_loss, vjp_mode=mode,
            precision_policy=PrecisionPolicy.fp64_unit(),
        )
        assert rec_bn.diff_status == "detached"
        assert "seq_rep_hard_stop" in rec_bn.detached_branches
        assert float(jnp.max(jnp.abs(g_bn["v_repeat"]))) == 0.0
        np.testing.assert_allclose(
            np.asarray(g_bn["v_shared"]), np.asarray(prepared.init_vars["v_shared"]),
            atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL,
        )


def test_backward_dynamic_step_masks_parity_with_eval_and_no_stale_reuse() -> None:
    """D2: Both Joint and Two-Pass build dynamic concrete readonly atom_valid_mask via D1 make_step_masks."""
    import dataclasses

    prepared, atom_maps_a, identities, model_keys = _make_two_state_problem()
    # Confirm Tier 0 static_masks starts with atom_valid_mask=None.
    assert prepared.static_masks["s_apo"].atom_valid_mask is None
    assert prepared.static_masks["s_holo"].atom_valid_mask is None

    rep = SequenceRepresentation(design_space=prepared.design_space)
    binder = MultistateBinder()
    feat_strat = SyntheticFP64FeatureStrategy()
    adapter = SyntheticFP64Adapter()
    engine = BackwardEngine()
    sched = make_schedule_state(
        step_index=0, total_steps=2, is_terminal=False, phase_id="p0",
        rep_params=SeqRepresentationParams(mode="soft", alpha=2.0, temperature=0.8),
        atomic_feature_mode="dynamic_argmax", recycle_count=0,
    )
    hd = rep.project_hard(
        prepared.init_vars, prepared.design_space, prepared.state_statics,
        prepared.topology_maps, sched, jax.random.PRNGKey(0), "k0",
    )

    observed_masks: list[dict[str, np.ndarray]] = []

    def _same_mask_loss_fn(li: LossInput):
        # Reads view.masks.atom_valid_mask identically in optimization (Joint & Two-Pass) and hard evaluation!
        snap: dict[str, np.ndarray] = {}
        total = jnp.asarray(0.0, dtype=jnp.float64)
        for sid in ("s_apo", "s_holo"):
            view = li.states[sid]
            amask = view.masks.atom_valid_mask
            assert amask is not None, f"atom_valid_mask must not be None in state {sid!r}"
            assert isinstance(amask, np.ndarray) and amask.flags.writeable is False
            snap[sid] = amask
            active_frac = jnp.asarray(float(np.mean(amask)), dtype=jnp.float64)
            total = total + active_frac * jnp.mean(view.distogram.contact_probs)
        observed_masks.append(snap)
        return total, {"masked_contact": total}

    same_loss = FunctionalLoss(
        LossMetadata(
            loss_id="test.same_opt_eval_masks", loss_version="1.0", params={},
            term_descriptions={"masked_contact": "atom_valid_mask-weighted contact mean"},
            direction="minimize", comparability_scope="s",
        ),
        _same_mask_loss_fn,
    )

    # 1. Step A: Joint vs Two-Pass vs Eval-style LossView built with D1 make_step_masks!
    lo_j_a, g_j_a, _, fwds_j_a = engine.value_and_grad(
        prepared.init_vars, prepared=prepared, sched_state=sched, hard_decision=hd,
        atom_maps=atom_maps_a, identities=identities, model_keys=model_keys,
        representation=rep, binder=binder, feature_strategy=feat_strat,
        adapter=adapter, loss_fn=same_loss, vjp_mode="joint",
        precision_policy=PrecisionPolicy.fp64_unit(),
    )
    lo_tp_a, g_tp_a, _, _ = engine.value_and_grad(
        prepared.init_vars, prepared=prepared, sched_state=sched, hard_decision=hd,
        atom_maps=atom_maps_a, identities=identities, model_keys=model_keys,
        representation=rep, binder=binder, feature_strategy=feat_strat,
        adapter=adapter, loss_fn=same_loss, vjp_mode="two_pass",
        precision_policy=PrecisionPolicy.fp64_unit(),
    )
    np.testing.assert_allclose(float(lo_j_a.total_loss), float(lo_tp_a.total_loss), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)
    for vid in ("v_shared", "v_repeat"):
        np.testing.assert_allclose(np.asarray(g_j_a[vid]), np.asarray(g_tp_a[vid]), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)

    # Compare directly against pure-hard eval-style StateLossView constructed via make_step_masks.
    eval_views_a: dict[str, StateLossView] = {}
    sr_a = rep.apply(prepared.init_vars, sched, hd)
    for sid in ("s_apo", "s_holo"):
        step_m = make_step_masks(prepared.static_masks[sid], atom_maps_a[sid])
        b_s = binder.bind_state_seq(sr_a, prepared.state_statics[sid], prepared.topology_maps[sid], step_m)
        eval_views_a[sid] = StateLossView(
            state_id=sid, forward_out=fwds_j_a[sid], distogram=fwds_j_a[sid].distogram,
            topology_map=prepared.topology_maps[sid], atom_map=atom_maps_a[sid],
            identity_features=identities[sid], masks=step_m, seq_binding=b_s,
            static_context=prepared.state_statics[sid],
            reference_structures=prepared.state_statics[sid].reference_structures,
        )
    eval_out_a = compute_loss(
        same_loss,
        build_pure_hard_loss_input(states=eval_views_a, loss_cfg={}),
        expected_dtype=PrecisionPolicy.fp64_unit().loss_dtype,
        check_finite=True,
    )
    np.testing.assert_allclose(float(lo_j_a.total_loss), float(eval_out_a.total_loss), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)
    assert len(observed_masks) == 3  # Joint, Two-Pass, Eval
    for rec_m in observed_masks:
        np.testing.assert_array_equal(rec_m["s_apo"], np.asarray(atom_maps_a["s_apo"].atom_to_token) >= 0)
        np.testing.assert_array_equal(rec_m["s_holo"], np.asarray(atom_maps_a["s_holo"].atom_to_token) >= 0)
        assert int(np.sum(rec_m["s_apo"])) == 24
        assert int(np.sum(rec_m["s_holo"])) == 18

    # 2. Step B with DIFFERENT active atom counts AND stale pre-populated static_masks.atom_valid_mask:
    #    must recompute fresh dynamic atom_valid_mask and NEVER reuse stale validity!
    stale_mask = np.ones((128,), dtype=bool)
    stale_mask.setflags(write=False)
    prepared_with_stale = dataclasses.replace(
        prepared,
        static_masks={
            sid: dataclasses.replace(prepared.static_masks[sid], atom_valid_mask=stale_mask)
            for sid in ("s_apo", "s_holo")
        },
    )
    atom_maps_b = {
        "s_apo": _make_dummy_atom_map("s_apo", 16, "dynamic_argmax", num_tokens=prepared.topology_maps["s_apo"].num_tokens, num_active_atoms=37),
        "s_holo": _make_dummy_atom_map("s_holo", 16, "dynamic_argmax", num_tokens=prepared.topology_maps["s_holo"].num_tokens, num_active_atoms=11),
    }
    observed_masks.clear()
    lo_j_b, g_j_b, _, _ = engine.value_and_grad(
        prepared_with_stale.init_vars, prepared=prepared_with_stale, sched_state=sched, hard_decision=hd,
        atom_maps=atom_maps_b, identities=identities, model_keys=model_keys,
        representation=rep, binder=binder, feature_strategy=feat_strat,
        adapter=adapter, loss_fn=same_loss, vjp_mode="joint",
        precision_policy=PrecisionPolicy.fp64_unit(),
    )
    lo_tp_b, g_tp_b, _, _ = engine.value_and_grad(
        prepared_with_stale.init_vars, prepared=prepared_with_stale, sched_state=sched, hard_decision=hd,
        atom_maps=atom_maps_b, identities=identities, model_keys=model_keys,
        representation=rep, binder=binder, feature_strategy=feat_strat,
        adapter=adapter, loss_fn=same_loss, vjp_mode="two_pass",
        precision_policy=PrecisionPolicy.fp64_unit(),
    )
    np.testing.assert_allclose(float(lo_j_b.total_loss), float(lo_tp_b.total_loss), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)
    assert abs(float(lo_j_b.total_loss) - float(lo_j_a.total_loss)) > 1e-4
    for rec_m in observed_masks:
        assert int(np.sum(rec_m["s_apo"])) == 37
        assert int(np.sum(rec_m["s_holo"])) == 11
# ---------------------------------------------------------------------------
# Regression tests for AD-primal Pass 1b parity & per-state residual lifecycle
# ---------------------------------------------------------------------------

class _ResidualLifeToken:
    """Weakref-trackable host token carried in custom_vjp residual PyTree aux_data."""


class _TrackedResidualBox:
    """Registered JAX PyTree pairing a residual array with a liveness token."""

    def __init__(self, arr: Any, token: _ResidualLifeToken) -> None:
        self.arr = arr
        self.token = token


jax.tree_util.register_pytree_node(
    _TrackedResidualBox,
    lambda box: ((box.arr,), box.token),
    lambda token, children: _TrackedResidualBox(children[0], token),
)


def _make_plain_vs_ad_shift_op(
    *,
    plain_const_shift: float,
    plain_sin_amp: float,
    token_sink: list[Any] | None = None,
):
    """Build a custom_vjp op whose plain forward diverges from its AD-primal.

    - Plain forward (outside AD): ``tanh(x) + 0.15 * x**2 + plain_const_shift + plain_sin_amp * sin(x)``
    - AD-primal (inside jax.vjp / value_and_grad): ``tanh(x) + 0.15 * x**2``
    - Exact VJP of the AD-primal: ``(1 - tanh(x)**2 + 0.30 * x) * g``

    Under any nonlinear Loss(Y), evaluating Pass 1b via plain forward instead of
    the Pass 2b AD-primal shifts both Y and dL/dY, causing large Two-Pass vs Joint
    divergence. Optional ``token_sink`` records weakrefs to per-call residual tokens
    so tests can verify immediate pullback disposal between states.
    """
    import weakref

    @jax.custom_vjp
    def _op(x: jax.Array) -> jax.Array:
        return (
            jnp.tanh(x)
            + 0.15 * (x * x)
            + jnp.asarray(plain_const_shift, dtype=x.dtype)
            + jnp.asarray(plain_sin_amp, dtype=x.dtype) * jnp.sin(x)
        )

    def _op_fwd(x: jax.Array):
        y_ad = jnp.tanh(x) + 0.15 * (x * x)
        if token_sink is not None:
            tok = _ResidualLifeToken()
            token_sink.append(weakref.ref(tok))
            return y_ad, _TrackedResidualBox(x, tok)
        return y_ad, x

    def _op_bwd(res: Any, g: jax.Array):
        x = res.arr if isinstance(res, _TrackedResidualBox) else res
        t = jnp.tanh(x)
        grad_x = (1.0 - t * t + 0.30 * x) * g
        return (grad_x,)

    _op.defvjp(_op_fwd, _op_bwd)
    return _op


class _CustomVJPPrimalShiftAdapter(SyntheticFP64Adapter):
    """FP64 adapter where plain forward differs from AD-primal via custom_vjp.

    When ``use_custom_vjp=False``, evaluates the exact same smooth AD-primal math
    directly (independent analytic/FD oracle without plain-vs-AD shift).
    """

    def __init__(
        self,
        *,
        use_custom_vjp: bool = True,
        track_residual_liveness: bool = False,
    ) -> None:
        super().__init__()
        self._use_custom_vjp = use_custom_vjp
        self.residual_refs: list[Any] = []
        self.alive_residuals_at_forward_entry: list[int] = []
        self.observed_model_keys: list[tuple[str, int]] = []
        self._single_op = _make_plain_vs_ad_shift_op(
            plain_const_shift=0.25,
            plain_sin_amp=0.12,
            token_sink=self.residual_refs if track_residual_liveness else None,
        )
        self._logits_op = _make_plain_vs_ad_shift_op(
            plain_const_shift=-0.18,
            plain_sin_amp=0.09,
            token_sink=None,
        )
        self._aux_pair_op = _make_plain_vs_ad_shift_op(
            plain_const_shift=0.31,
            plain_sin_amp=-0.14,
            token_sink=None,
        )

    @staticmethod
    def _ad_primal_formula(x: jax.Array) -> jax.Array:
        return jnp.tanh(x) + 0.15 * (x * x)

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
        self.alive_residuals_at_forward_entry.append(
            sum(1 for ref in self.residual_refs if ref() is not None)
        )
        key_bits = int(jax.random.bits(rng_key))
        self.observed_model_keys.append((feats_s.state_id, key_bits))
        self.forward_calls.append({
            "state_id": feats_s.state_id,
            "recycles": recycles,
            "recycle_grad_mode": recycle_grad_mode,
            "return_aux_embeddings": return_aux_embeddings,
            "key_bits": key_bits,
        })

        t_s = feats_s.num_tokens
        key_scale = jnp.asarray(1.0 + 0.1 * (key_bits % 7), dtype=jnp.float64)
        tok = feats_s.aatype_feat[:t_s]
        msa = feats_s.msa_query_seq_32[:t_s]
        prof = feats_s.profile[:t_s]

        base_lin = (tok @ self._w_tok + 0.7 * (msa @ self._w_msa) + 0.5 * (prof @ self._w_prof)) * key_scale
        single = self._single_op(base_lin) if self._use_custom_vjp else self._ad_primal_formula(base_lin)

        prev = jnp.zeros_like(single)
        for _ in range(recycles):
            prev = jnp.tanh(single + 0.2 * prev)
            if recycle_grad_mode == "last_only":
                prev = jax.lax.stop_gradient(prev)
        single_out = jnp.tanh(single + 0.2 * prev)

        pair_raw = (
            single_out[:, None, :] * single_out[None, :, :]
            + 0.3 * (single_out[:, None, :] + single_out[None, :, :])
        )
        half = jnp.einsum("ijd,db->ijb", pair_raw, self._w_dgram)
        logits_raw = half + jnp.swapaxes(half, 0, 1)
        logits = self._logits_op(logits_raw) if self._use_custom_vjp else self._ad_primal_formula(logits_raw)
        probs = jax.nn.softmax(logits, axis=-1)
        contact_probs = jnp.sum(probs[..., :19], axis=-1)

        dgram = DistogramOutput(
            logits=logits,
            probs=probs,
            bin_edges=self._bin_edges,
            contact_probs=contact_probs,
            pair_valid_mask=jnp.ones((t_s, t_s), dtype=jnp.bool_),
            topology_digest=feats_s.topology_digest,
            atom_map_digest=atom_map_s.atom_map_digest,
            identity_digest=identity_s.identity_digest,
        )
        decl = (
            DiffDeclaration(diff_kind="detached", detached_branches=("recycle_prev",))
            if (recycle_grad_mode == "last_only" and recycles > 0)
            else DiffDeclaration(diff_kind="analytic")
        )
        if return_aux_embeddings:
            aux_pair = (
                self._aux_pair_op(pair_raw)
                if self._use_custom_vjp
                else self._ad_primal_formula(pair_raw)
            )
            aux: dict[str, Any] = {
                "pair": aux_pair,
                "single": single_out,
                "nested": (jnp.sum(aux_pair, axis=-1), "non_diff_tag", jnp.asarray([3, 4], dtype=jnp.int32)),
            }
        else:
            aux = {}
        return StateForwardOutput(
            state_id=feats_s.state_id,
            distogram=dgram,
            aux_outputs=aux,
            recycle_count=recycles,
            recycle_grad_mode=recycle_grad_mode,
            topology_digest=feats_s.topology_digest,
            atom_map_digest=atom_map_s.atom_map_digest,
            identity_digest=identity_s.identity_digest,
            precision_policy_digest=self.precision_policy.policy_digest,
            finite_ok=jnp.all(jnp.isfinite(logits)) & jnp.all(jnp.isfinite(probs)),
            diff_declaration=decl,
        )


def _make_nonlinear_multistate_ad_primal_loss(
    *,
    include_aux: bool = True,
    include_direct_vars: bool = True,
    include_direct_rep: bool = True,
    include_direct_bind: bool = True,
) -> FunctionalLoss:
    """Strongly nonlinear multistate loss sensitive to any Pass 1b Y shift."""
    term_descs: dict[str, str] = {
        "nonlinear_dgram": "Nonlinear distogram logits/probs/contact cross-state coupling",
    }
    if include_aux:
        term_descs["nonlinear_aux"] = "Nonlinear aux single/pair/nested embeddings coupling"
    if include_direct_vars:
        term_descs["direct_vars"] = "Direct nonlinear design_vars regularization"
    if include_direct_rep:
        term_descs["direct_rep"] = "Direct seq_rep continuous_seq and hard_one_hot coupling"
    if include_direct_bind:
        term_descs["direct_bind"] = "Direct per-state seq_binding continuous_seq coupling"

    def _fn(li: LossInput):
        terms: dict[str, jax.Array] = {}
        s_apo = li.states["s_apo"]
        s_holo = li.states["s_holo"]
        assert s_apo.masks.atom_valid_mask is not None and s_holo.masks.atom_valid_mask is not None
        mask_scale = jnp.asarray(
            float(np.mean(s_apo.masks.atom_valid_mask) + np.mean(s_holo.masks.atom_valid_mask)),
            dtype=jnp.float64,
        )

        # Strongly nonlinear distogram coupling (squares, cubes, cross-state product)
        d_apo = s_apo.distogram
        d_holo = s_holo.distogram
        dgram_term = (
            0.4 * jnp.mean((d_apo.logits - 0.1) ** 2)
            + 0.35 * jnp.mean((d_holo.logits + 0.2) ** 2)
            + 1.2 * jnp.mean(d_apo.probs ** 3)
            + 0.9 * jnp.mean(d_holo.contact_probs ** 2)
            + 0.7 * mask_scale * jnp.mean(d_apo.contact_probs) * jnp.mean(d_holo.contact_probs)
        )
        terms["nonlinear_dgram"] = dgram_term
        total = dgram_term

        if include_aux:
            assert "single" in s_apo.forward_out.aux_outputs and "pair" in s_holo.forward_out.aux_outputs
            aux_term = (
                0.5 * jnp.mean((s_apo.forward_out.aux_outputs["single"] + 0.15) ** 2)
                + 0.6 * jnp.mean(s_holo.forward_out.aux_outputs["pair"] ** 2)
                + 0.25 * jnp.mean(s_apo.forward_out.aux_outputs["pair"] ** 3)
                + 0.15 * jnp.mean(s_holo.forward_out.aux_outputs["nested"][0] ** 2)
            )
            terms["nonlinear_aux"] = aux_term
            total = total + aux_term

        if include_direct_vars:
            assert li.design_vars is not None
            dv_term = (
                0.3 * jnp.mean((li.design_vars["v_shared"] - 0.05) ** 2)
                + 0.25 * jnp.mean(li.design_vars["v_repeat"] ** 2)
                + 0.1 * jnp.mean(li.design_vars["v_shared"] ** 3)
            )
            terms["direct_vars"] = dv_term
            total = total + dv_term

        if include_direct_rep:
            assert li.seq_rep is not None
            rep_term = (
                0.45 * jnp.mean(li.seq_rep.continuous_seq["v_shared"] ** 2)
                + 0.35 * jnp.mean(li.seq_rep.hard_one_hot["v_repeat"] ** 2)
                + 0.2 * jnp.mean(li.seq_rep.continuous_seq["v_repeat"] * li.seq_rep.hard_one_hot["v_repeat"])
            )
            terms["direct_rep"] = rep_term
            total = total + rep_term

        if include_direct_bind:
            bind_term = (
                0.5 * jnp.mean(s_apo.seq_binding.continuous_seq ** 2)
                + 0.4 * jnp.mean((s_holo.seq_binding.continuous_seq + 0.1) ** 2)
            )
            terms["direct_bind"] = bind_term
            total = total + bind_term

        return total, terms

    return FunctionalLoss(
        LossMetadata(
            loss_id="test.nonlinear_multistate_ad_primal",
            loss_version="1.0",
            params={"w": 1.0},
            term_descriptions=term_descs,
            direction="minimize",
            comparability_scope="ad_primal_scope",
        ),
        _fn,
    )


def test_two_pass_ad_primal_matches_joint_on_custom_vjp_plain_vs_ad_shift_and_multistate_paths() -> None:
    """Regression: custom_vjp with plain != AD-primal exposes old Pass 1b bug and verifies exact Joint == Two-Pass."""
    prepared, atom_maps, identities, model_keys = _make_two_state_problem()
    rep = SequenceRepresentation(design_space=prepared.design_space)
    binder = MultistateBinder()
    feat_strat = SyntheticFP64FeatureStrategy()
    engine = BackwardEngine()
    policy = PrecisionPolicy.fp64_unit()
    rep_key = jax.random.PRNGKey(909)

    # Spy rep wrapper confirming shared rep_key propagation identically in Joint & Two-Pass.
    seen_rep_keys: list[int] = []

    class _RepKeySpy:
        def apply(self, design_vars, sched_state, hard_decision, *, rep_key=None):
            assert rep_key is not None
            seen_rep_keys.append(int(jax.random.bits(rep_key)))
            return rep.apply(design_vars, sched_state, hard_decision, rep_key=rep_key)

    rep_spy = _RepKeySpy()

    # 1. Verify across (return_aux_embeddings=True/False) x (recycles=0/1, full/last_only, soft/hard STE).
    configs = [
        (True, SeqRepresentationParams(mode="soft", alpha=1.7, temperature=0.85), 0, "full"),
        (True, SeqRepresentationParams(mode="hard", alpha=2.1, temperature=0.75, soft_weight=1.0, hard_weight=1.0, ste_backend="softmax"), 1, "full"),
        (True, SeqRepresentationParams(mode="soft", alpha=1.5, temperature=0.9), 1, "last_only"),
        (False, SeqRepresentationParams(mode="soft", alpha=1.7, temperature=0.85), 0, "full"),
    ]

    for idx, (ret_aux, rep_params, recycles, rmode) in enumerate(configs):
        sched = make_schedule_state(
            step_index=idx,
            total_steps=len(configs),
            is_terminal=False,
            phase_id=f"p{idx}",
            rep_params=rep_params,
            atomic_feature_mode="dynamic_argmax",
            recycle_count=recycles,
            recycle_grad_mode=rmode,
        )
        hd = rep.project_hard(
            prepared.init_vars, prepared.design_space, prepared.state_statics,
            prepared.topology_maps, sched, rep_key, f"rk_{idx}",
        )
        loss_fn = _make_nonlinear_multistate_ad_primal_loss(include_aux=ret_aux)

        ad_joint = _CustomVJPPrimalShiftAdapter(use_custom_vjp=True)
        ad_tp = _CustomVJPPrimalShiftAdapter(use_custom_vjp=True)
        ad_ref = _CustomVJPPrimalShiftAdapter(use_custom_vjp=False)

        seen_rep_keys.clear()
        lo_j, g_j, rec_j, fwds_j = engine.value_and_grad(
            prepared.init_vars,
            prepared=prepared,
            sched_state=sched,
            hard_decision=hd,
            atom_maps=atom_maps,
            identities=identities,
            model_keys=model_keys,
            rep_key=rep_key,
            representation=rep_spy,
            binder=binder,
            feature_strategy=feat_strat,
            adapter=ad_joint,
            loss_fn=loss_fn,
            vjp_mode="joint",
            precision_policy=policy,
            return_aux_embeddings=ret_aux,
        )
        lo_tp, g_tp, rec_tp, fwds_tp = engine.value_and_grad(
            prepared.init_vars,
            prepared=prepared,
            sched_state=sched,
            hard_decision=hd,
            atom_maps=atom_maps,
            identities=identities,
            model_keys=model_keys,
            rep_key=rep_key,
            representation=rep_spy,
            binder=binder,
            feature_strategy=feat_strat,
            adapter=ad_tp,
            loss_fn=loss_fn,
            vjp_mode="two_pass",
            precision_policy=policy,
            return_aux_embeddings=ret_aux,
        )
        lo_ref, g_ref, _, fwds_ref = engine.value_and_grad(
            prepared.init_vars,
            prepared=prepared,
            sched_state=sched,
            hard_decision=hd,
            atom_maps=atom_maps,
            identities=identities,
            model_keys=model_keys,
            rep_key=rep_key,
            representation=rep,
            binder=binder,
            feature_strategy=feat_strat,
            adapter=ad_ref,
            loss_fn=loss_fn,
            vjp_mode="joint",
            precision_policy=policy,
            return_aux_embeddings=ret_aux,
        )

        # Shared rep_key, per-state model_keys, return_aux_embeddings, and call counts verified.
        assert seen_rep_keys == [int(jax.random.bits(rep_key))] * 2
        assert len(ad_joint.forward_calls) == 2
        assert len(ad_tp.forward_calls) == 4  # 2 Pass 1b AD-primal + 2 Pass 2b VJP
        assert all(c["return_aux_embeddings"] is ret_aux for c in ad_joint.forward_calls)
        assert all(c["return_aux_embeddings"] is ret_aux for c in ad_tp.forward_calls)
        assert ad_tp.observed_model_keys[:2] == ad_joint.observed_model_keys
        assert ad_tp.observed_model_keys[2:] == ad_joint.observed_model_keys

        # Exact FP64 parity: Loss, every term, every forward output (distogram + aux), and every grad!
        np.testing.assert_allclose(float(lo_tp.total_loss), float(lo_j.total_loss), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)
        np.testing.assert_allclose(float(lo_tp.total_loss), float(lo_ref.total_loss), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)
        for k in lo_j.terms:
            np.testing.assert_allclose(float(lo_tp.terms[k]), float(lo_j.terms[k]), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)
            np.testing.assert_allclose(float(lo_tp.terms[k]), float(lo_ref.terms[k]), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)

        for sid in ("s_apo", "s_holo"):
            np.testing.assert_allclose(np.asarray(fwds_tp[sid].distogram.logits), np.asarray(fwds_j[sid].distogram.logits), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)
            np.testing.assert_allclose(np.asarray(fwds_tp[sid].distogram.probs), np.asarray(fwds_j[sid].distogram.probs), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)
            np.testing.assert_allclose(np.asarray(fwds_tp[sid].distogram.contact_probs), np.asarray(fwds_j[sid].distogram.contact_probs), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)
            np.testing.assert_allclose(np.asarray(fwds_tp[sid].distogram.logits), np.asarray(fwds_ref[sid].distogram.logits), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)
            assert bool(fwds_tp[sid].finite_ok) is True
            if ret_aux:
                np.testing.assert_allclose(np.asarray(fwds_tp[sid].aux_outputs["single"]), np.asarray(fwds_j[sid].aux_outputs["single"]), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)
                np.testing.assert_allclose(np.asarray(fwds_tp[sid].aux_outputs["pair"]), np.asarray(fwds_j[sid].aux_outputs["pair"]), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)
                np.testing.assert_allclose(np.asarray(fwds_tp[sid].aux_outputs["nested"][0]), np.asarray(fwds_j[sid].aux_outputs["nested"][0]), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)
                assert fwds_tp[sid].aux_outputs["nested"][1] == "non_diff_tag"
            else:
                assert dict(fwds_tp[sid].aux_outputs) == {}

        for vid in ("v_shared", "v_repeat"):
            np.testing.assert_allclose(np.asarray(g_tp[vid]), np.asarray(g_j[vid]), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)
            np.testing.assert_allclose(np.asarray(g_tp[vid]), np.asarray(g_ref[vid]), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)

        assert rec_tp.vjp_mode == "two_pass" and rec_j.vjp_mode == "joint"
        assert rec_tp.diff_status == rec_j.diff_status
        assert rec_tp.surrogate_sources == rec_j.surrogate_sources
        assert rec_tp.detached_branches == rec_j.detached_branches

    # 2. Prove the test fixture genuinely exposes the old plain-Pass-1b bug (non-vacuous!).
    sched0 = make_schedule_state(
        step_index=0, total_steps=2, is_terminal=False, phase_id="p0",
        rep_params=SeqRepresentationParams(mode="soft", alpha=1.7, temperature=0.85),
        atomic_feature_mode="dynamic_argmax", recycle_count=0,
    )
    hd0 = rep.project_hard(
        prepared.init_vars, prepared.design_space, prepared.state_statics,
        prepared.topology_maps, sched0, rep_key, "rk_bug_probe",
    )
    full_loss = _make_nonlinear_multistate_ad_primal_loss(include_aux=True)
    probe_adapter = _CustomVJPPrimalShiftAdapter(use_custom_vjp=True)
    lo_true, g_true, _, fwds_true = engine.value_and_grad(
        prepared.init_vars, prepared=prepared, sched_state=sched0, hard_decision=hd0,
        atom_maps=atom_maps, identities=identities, model_keys=model_keys, rep_key=rep_key,
        representation=rep, binder=binder, feature_strategy=feat_strat,
        adapter=probe_adapter, loss_fn=full_loss, vjp_mode="two_pass",
        precision_policy=policy, return_aux_embeddings=True,
    )
    sr0 = rep.apply(prepared.init_vars, sched0, hd0, rep_key=rep_key)
    plain_fwds: dict[str, StateForwardOutput] = {}
    plain_views: dict[str, StateLossView] = {}
    for sid in ("s_apo", "s_holo"):
        sm = make_step_masks(prepared.static_masks[sid], atom_maps[sid])
        b_s = binder.bind_state_seq(sr0, prepared.state_statics[sid], prepared.topology_maps[sid], sm)
        feats_s = feat_strat.assemble_step_features(
            prepared.state_statics[sid], prepared.topology_maps[sid], sm,
            atom_maps[sid], identities[sid], b_s, prepared.design_space.aa_alphabet,
            sched0.atomic_feature_mode, sched0.rep_params,
        )
        # Plain (non-AD) forward call — what old buggy Pass 1b executed:
        plain_fwd = probe_adapter.forward(
            feats_s, atom_maps[sid], identities[sid], 0, model_keys[sid],
            recycle_grad_mode="full", return_aux_embeddings=True,
        )
        plain_fwds[sid] = plain_fwd
        assert float(jnp.max(jnp.abs(plain_fwd.distogram.logits - fwds_true[sid].distogram.logits))) > 0.1
        assert float(jnp.max(jnp.abs(plain_fwd.aux_outputs["pair"] - fwds_true[sid].aux_outputs["pair"]))) > 0.1
        plain_views[sid] = StateLossView(
            state_id=sid, forward_out=plain_fwd, distogram=plain_fwd.distogram,
            topology_map=prepared.topology_maps[sid], atom_map=atom_maps[sid],
            identity_features=identities[sid], masks=sm, seq_binding=b_s,
            static_context=prepared.state_statics[sid],
            reference_structures=prepared.state_statics[sid].reference_structures,
        )
    plain_loss_out = compute_loss(
        full_loss,
        LossInput(
            states=plain_views,
            design_vars=prepared.init_vars,
            seq_rep=sr0,
            sched_params=sched0.loss_params,
            loss_cfg=full_loss.metadata.params,
        ),
        expected_dtype=policy.loss_dtype,
        check_finite=True,
    )
    assert abs(float(plain_loss_out.total_loss) - float(lo_true.total_loss)) > 0.05

    # Verify explicitly that evaluating dL/dY at plain_fwds (old buggy Pass 1b) corrupts
    # the Two-Pass total gradient by > 1e-2 rel_l2 when pulled back through Pass 2b VJP.
    from hallucination_lab.core.pytree import (
        add_pytrees,
        pack_forward_output,
        pack_seq_binding,
        pack_seq_rep,
        unpack_forward_output,
        unpack_seq_binding,
        unpack_seq_rep,
    )

    state_ids = ("s_apo", "s_holo")
    step_masks0 = {
        sid: make_step_masks(prepared.static_masks[sid], atom_maps[sid])
        for sid in state_ids
    }
    rb_box: dict[str, Any] = {}

    def _rb_probe(dv):
        sr_l = rep.apply(dv, sched0, hd0, rep_key=rep_key)
        r_num, r_meta = pack_seq_rep(sr_l)
        b_nums, b_metas = {}, {}
        for sid in state_ids:
            bs = binder.bind_state_seq(sr_l, prepared.state_statics[sid], prepared.topology_maps[sid], step_masks0[sid])
            b_nums[sid], b_metas[sid] = pack_seq_binding(bs)
        rb_box["r_meta"] = r_meta
        rb_box["b_metas"] = b_metas
        return r_num, b_nums

    (r_prim, b_prim), vjp_rb = jax.vjp(_rb_probe, dict(prepared.init_vars))
    plain_ydiff, plain_ynondiff, plain_ymeta = {}, {}, {}
    for sid in state_ids:
        plain_ydiff[sid], plain_ynondiff[sid], plain_ymeta[sid] = pack_forward_output(plain_fwds[sid])

    def _loss_at_plain(dv, rn, bns, yds):
        sr_l = unpack_seq_rep(rn, rb_box["r_meta"])
        views_l = {}
        for sid in state_ids:
            bs = unpack_seq_binding(bns[sid], rb_box["b_metas"][sid])
            fs = unpack_forward_output(yds[sid], plain_ynondiff[sid], plain_ymeta[sid])
            views_l[sid] = StateLossView(
                state_id=sid, forward_out=fs, distogram=fs.distogram,
                topology_map=prepared.topology_maps[sid], atom_map=atom_maps[sid],
                identity_features=identities[sid], masks=step_masks0[sid], seq_binding=bs,
                static_context=prepared.state_statics[sid],
                reference_structures=prepared.state_statics[sid].reference_structures,
            )
        return compute_loss(
            full_loss,
            LossInput(states=views_l, design_vars=dv, seq_rep=sr_l, sched_params=sched0.loss_params, loss_cfg=full_loss.metadata.params),
            expected_dtype=policy.loss_dtype,
            check_finite=False,
        ).total_loss

    _, vjp_l_plain = jax.vjp(_loss_at_plain, dict(prepared.init_vars), r_prim, b_prim, plain_ydiff)
    ct_v_p, ct_r_p, ct_b_p, ct_y_p = vjp_l_plain(jnp.ones((), dtype=jnp.float64))
    ct_b_tot_p = {}
    for sid in state_ids:
        def _fwd_p(bn, _sid=sid):
            bs = unpack_seq_binding(bn, rb_box["b_metas"][_sid])
            fs_in = feat_strat.assemble_step_features(
                prepared.state_statics[_sid], prepared.topology_maps[_sid], step_masks0[_sid],
                atom_maps[_sid], identities[_sid], bs, prepared.design_space.aa_alphabet,
                sched0.atomic_feature_mode, sched0.rep_params,
            )
            fo = probe_adapter.forward(
                fs_in, atom_maps[_sid], identities[_sid], 0, model_keys[_sid],
                recycle_grad_mode="full", return_aux_embeddings=True,
            )
            yd, _, _ = pack_forward_output(fo)
            return yd
        _, vjp_s_p = jax.vjp(_fwd_p, b_prim[sid])
        (ct_bf,) = vjp_s_p(ct_y_p[sid])
        ct_b_tot_p[sid] = add_pytrees(ct_b_p[sid], ct_bf)
    (ct_v_from_rb_p,) = vjp_rb((ct_r_p, ct_b_tot_p))
    g_buggy = add_pytrees(ct_v_p, ct_v_from_rb_p)
    err_sq = sum(float(jnp.sum((g_buggy[v] - g_true[v]) ** 2)) for v in ("v_shared", "v_repeat"))
    ref_sq = sum(float(jnp.sum(g_true[v] ** 2)) for v in ("v_shared", "v_repeat"))
    buggy_rel_l2 = float(np.sqrt(err_sq) / np.sqrt(ref_sq))
    assert buggy_rel_l2 > 1e-2, f"Expected large plain-Pass-1b bug error > 1e-2, got {buggy_rel_l2:.3e}"

    # 3. Verify every aux and direct term contributes materially and remains Joint==Two-Pass exact.
    for ab_kwargs in (
        {"include_aux": False},
        {"include_direct_vars": False},
        {"include_direct_rep": False},
        {"include_direct_bind": False},
    ):
        ab_loss = _make_nonlinear_multistate_ad_primal_loss(**ab_kwargs)
        _, g_ab_j, _, _ = engine.value_and_grad(
            prepared.init_vars, prepared=prepared, sched_state=sched0, hard_decision=hd0,
            atom_maps=atom_maps, identities=identities, model_keys=model_keys, rep_key=rep_key,
            representation=rep, binder=binder, feature_strategy=feat_strat,
            adapter=_CustomVJPPrimalShiftAdapter(use_custom_vjp=True),
            loss_fn=ab_loss, vjp_mode="joint", precision_policy=policy,
            return_aux_embeddings=ab_kwargs.get("include_aux", True),
        )
        _, g_ab_tp, _, _ = engine.value_and_grad(
            prepared.init_vars, prepared=prepared, sched_state=sched0, hard_decision=hd0,
            atom_maps=atom_maps, identities=identities, model_keys=model_keys, rep_key=rep_key,
            representation=rep, binder=binder, feature_strategy=feat_strat,
            adapter=_CustomVJPPrimalShiftAdapter(use_custom_vjp=True),
            loss_fn=ab_loss, vjp_mode="two_pass", precision_policy=policy,
            return_aux_embeddings=ab_kwargs.get("include_aux", True),
        )
        diff_norm = 0.0
        for vid in ("v_shared", "v_repeat"):
            np.testing.assert_allclose(np.asarray(g_ab_tp[vid]), np.asarray(g_ab_j[vid]), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)
            diff_norm += float(jnp.linalg.norm(g_true[vid] - g_ab_tp[vid]))
        assert diff_norm > 1e-3, f"Ablation {ab_kwargs} had negligible gradient contribution: {diff_norm}"


def test_two_pass_pass1b_disposes_residuals_per_state_without_accumulating() -> None:
    """Verify Two-Pass Pass 1b & Pass 2b dispose each state's VJP residuals before starting the next state."""
    prepared, atom_maps, identities, model_keys = _make_two_state_problem()
    rep = SequenceRepresentation(design_space=prepared.design_space)
    binder = MultistateBinder()
    feat_strat = SyntheticFP64FeatureStrategy()
    engine = BackwardEngine()
    policy = PrecisionPolicy.fp64_unit()
    sched = make_schedule_state(
        step_index=0, total_steps=1, is_terminal=False, phase_id="p0",
        rep_params=SeqRepresentationParams(mode="soft", alpha=1.7, temperature=0.85),
        atomic_feature_mode="dynamic_argmax", recycle_count=0,
    )
    hd = rep.project_hard(
        prepared.init_vars, prepared.design_space, prepared.state_statics,
        prepared.topology_maps, sched, jax.random.PRNGKey(33), "rk_life",
    )
    loss_fn = _make_nonlinear_multistate_ad_primal_loss(include_aux=True)

    ad_joint = _CustomVJPPrimalShiftAdapter(use_custom_vjp=True, track_residual_liveness=True)
    _, g_j, _, _ = engine.value_and_grad(
        prepared.init_vars, prepared=prepared, sched_state=sched, hard_decision=hd,
        atom_maps=atom_maps, identities=identities, model_keys=model_keys,
        rep_key=jax.random.PRNGKey(33), representation=rep, binder=binder,
        feature_strategy=feat_strat, adapter=ad_joint, loss_fn=loss_fn,
        vjp_mode="joint", precision_policy=policy, return_aux_embeddings=True,
    )
    # In Joint, state 0's saved residual is still alive when state 1 enters forward (accumulates across S states).
    assert ad_joint.alive_residuals_at_forward_entry == [0, 1]
    assert sum(1 for r in ad_joint.residual_refs if r() is not None) == 0

    ad_tp = _CustomVJPPrimalShiftAdapter(use_custom_vjp=True, track_residual_liveness=True)
    _, g_tp, _, _ = engine.value_and_grad(
        prepared.init_vars, prepared=prepared, sched_state=sched, hard_decision=hd,
        atom_maps=atom_maps, identities=identities, model_keys=model_keys,
        rep_key=jax.random.PRNGKey(33), representation=rep, binder=binder,
        feature_strategy=feat_strat, adapter=ad_tp, loss_fn=loss_fn,
        vjp_mode="two_pass", precision_policy=policy, return_aux_embeddings=True,
    )
    # In Two-Pass, Pass 1b (calls 0,1) and Pass 2b (calls 2,3) MUST drop each state's pullback
    # before entering the next state: zero prior-state residuals alive on every forward entry!
    assert ad_tp.alive_residuals_at_forward_entry == [0, 0, 0, 0]
    assert sum(1 for r in ad_tp.residual_refs if r() is not None) == 0
    for vid in ("v_shared", "v_repeat"):
        np.testing.assert_allclose(np.asarray(g_tp[vid]), np.asarray(g_j[vid]), atol=FP64_VJP_ATOL, rtol=FP64_VJP_RTOL)
