"""Unit & FP64 gradient parity tests for PR2 M1 compute_backend ('pr2_m1' vs 'native').

Covers:
1. Config & contract validation: default 'native', opt-in 'pr2_m1', invalid rejection,
   explicit effective_kernel_policy metadata (legacy-identical for 'native', explicit for 'pr2_m1').
2. Zero silent fallback: mismatched adapter/config raises CONTRACT/INTEGRITY; unsupported custom
   representation/binder/feature_strategy/adapter under 'pr2_m1' raises CONTRACT instead of falling back.
3. Exact FP64 forward & gradient parity (atol <= 1e-12) between 'native' and 'pr2_m1' in BackwardEngine
   across:
   - joint and two_pass VJP modes (2-state multistate with shared/repeated vars + ligand),
   - logits / soft / hard sequence representation modes,
   - linear temperature annealing (asserting ZERO JAX recompilation after first step!),
   - return_aux_embeddings=True,
   - custom LossProtocol (pure-JAX custom loss works natively under pr2_m1!).
4. Bit-exact RDKit reference conformer reuse in FeatureStrategy.prepare_atom_map across
   dynamic_argmax and fixed_x, protein + ligand + user_ccd isolation (exact atom_map_digest &
   max|dref_pos| == 0.0).
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hallucination_lab.config import RunConfig, resolve_config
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
    LossMetadata,
    ModelIdentityFeatures,
    PrecisionPolicy,
    SeqRepresentationParams,
    PreparedProblem,
    StateForwardOutput,
    StateMasks,
    StateStaticInput,
    StateTopologyMap,
    StepAtomMap,
    build_af3_effective_kernel_policy_from_precision,
)
from hallucination_lab.core.alphabet import AA_ALPHABET_AF3, compute_alphabet_digest, encode_sequence
from hallucination_lab.core.backward import BackwardEngine
from hallucination_lab.core.features import FeatureStrategy, make_step_masks
from hallucination_lab.core.loss import (
    FunctionalLoss,
    validate_adapter_compute_backend,
)
from hallucination_lab.core.multistate import MultistateBinder
from hallucination_lab.core.pytree import (
    ForwardOutputMeta,
    ForwardOutputNonDiff,
    ForwardOutputNumeric,
    StepFeaturesAux,
    StepFeaturesDiff,
    pack_atom_features,
    pack_forward_output,
    pack_gather_info,
    pack_identity,
)
from hallucination_lab.core.representation import SequenceRepresentation
from hallucination_lab.core.schedule import make_schedule_state

jax.config.update("jax_enable_x64", True)
FP64_TOL = 1e-12


def _mk_sched(step_idx: int, total_steps: int, rep_mode: str, temperature: float, atomic_mode: str):
    sw = 0.0 if rep_mode == "logits" else 1.0
    hw = 1.0 if rep_mode == "hard" else 0.0
    rp = SeqRepresentationParams(
        mode=rep_mode,  # type: ignore[arg-type]
        temperature=temperature,
        soft_weight=sw,
        hard_weight=hw,
    )
    return make_schedule_state(
        step_index=step_idx,
        total_steps=total_steps,
        is_terminal=False,
        phase_id="p0",
        rep_params=rp,
        atomic_feature_mode=atomic_mode,  # type: ignore[arg-type]
        recycle_count=0,
    )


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
    num_tokens: int,
    seed_offset: int = 0,
) -> StepAtomMap:
    g = _make_dummy_gather()
    rng = np.random.default_rng(100 + seed_offset)
    ref_pos = rng.normal(scale=0.5, size=(token_bucket, 24, 3)).astype(np.float64)
    ref_pos.setflags(write=False)
    ref_mask = np.ones((token_bucket, 24), dtype=bool)
    ref_mask.setflags(write=False)
    ref_elem = np.ones((token_bucket, 24), dtype=np.int32)
    ref_elem.setflags(write=False)
    ref_charge = np.zeros((token_bucket, 24), dtype=np.float64)
    ref_charge.setflags(write=False)
    ref_chars = np.zeros((token_bucket, 24, 4), dtype=np.int32)
    ref_chars.setflags(write=False)
    ref_uid = np.zeros((token_bucket, 24), dtype=np.int32)
    ref_uid.setflags(write=False)
    pred_mask = np.ones((token_bucket, 24), dtype=bool)
    pred_mask.setflags(write=False)

    af = AF3AtomFeatures(
        ref_pos=ref_pos,
        ref_mask=ref_mask,
        ref_element=ref_elem,
        ref_charge=ref_charge,
        ref_atom_name_chars=ref_chars,
        ref_space_uid=ref_uid,
        pred_dense_atom_mask=pred_mask,
        token_atoms_to_queries=g,
        tokens_to_queries=g,
        tokens_to_keys=g,
        queries_to_keys=g,
        queries_to_token_atoms=g,
    )
    atom_bucket = 128
    n_active = num_tokens * 2
    atom_to_token = np.full((atom_bucket,), -1, dtype=np.int32)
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
        atom_map_digest=f"atom_{state_id}_{mode}_{seed_offset}",
        af3_atom_features=af,
    )


def _make_two_state_problem() -> tuple[
    PreparedProblem,
    dict[str, StepAtomMap],
    dict[str, ModelIdentityFeatures],
    dict[str, jax.Array],
]:
    aa_alphabet = tuple(reversed(AA_ALPHABET_AF3))
    dig = compute_alphabet_digest(aa_alphabet)
    space = DesignSpace(
        vars={"v_shared": 3, "v_repeat": 2},
        aa_alphabet=aa_alphabet,
        alphabet_digest=dig,
    )
    rng = np.random.default_rng(20261214)
    init_vars = {
        "v_shared": jnp.asarray(rng.normal(scale=0.7, size=(3, 20)), dtype=jnp.float64),
        "v_repeat": jnp.asarray(rng.normal(scale=0.7, size=(2, 20)), dtype=jnp.float64),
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
            bindings.append(
                DesignBinding(var_id="v_shared", var_indices=(0, 1, 2), chain_id="C", residue_indices=(1, 2, 3))
            )
        editable = np.zeros((r_s,), dtype=bool)
        editable[3:8] = True
        if include_copy_c:
            editable[9:12] = True
        editable.setflags(write=False)

        fixed_aa = np.full((r_s,), -1, dtype=np.int32)
        fixed_aa[0:3] = encode_sequence("ACG", aa_alphabet)
        if include_copy_c:
            fixed_aa[8] = encode_sequence("W", aa_alphabet)[0]
        fixed_aa.setflags(write=False)

        tok_bucket = 16
        res_to_tok = np.arange(r_s, dtype=np.int32)
        res_to_tok.setflags(write=False)
        tok_to_res = np.full((t_s,), -1, dtype=np.int32)
        tok_to_res[:r_s] = np.arange(r_s, dtype=np.int32)
        tok_to_res.setflags(write=False)

        topo = StateTopologyMap(
            state_id=state_id,
            chains=tuple(chains_list),
            residue_to_chain=np.zeros((r_s,), dtype=np.int32),
            residue_to_token=res_to_tok,
            token_to_chain=np.zeros((t_s,), dtype=np.int32),
            token_to_residue=tok_to_res,
            design_bindings=tuple(bindings),
            num_residues=r_s,
            num_tokens=t_s,
            topology_digest=f"topo_{state_id}",
        )

        hom = np.zeros((tok_bucket, 31), dtype=np.float64)
        hom[:r_s, 1] = 2.0
        hom.setflags(write=False)
        eff = np.full((tok_bucket,), 3.0, dtype=np.float64)
        eff.setflags(write=False)

        s_rows = np.zeros((2, tok_bucket), dtype=np.int32)
        s_rows.setflags(write=False)
        m_mask = np.ones((2, tok_bucket), dtype=bool)
        m_mask.setflags(write=False)
        d_mat = np.zeros((2, tok_bucket), dtype=np.int32)
        d_mat.setflags(write=False)
        q_cell = np.ones((2, tok_bucket), dtype=bool)
        q_cell.setflags(write=False)
        d_mean = np.zeros((tok_bucket,), dtype=np.float64)
        d_mean.setflags(write=False)
        n_aln = np.asarray(2, dtype=np.int32)
        n_aln.setflags(write=False)

        t_aa = np.zeros((1, tok_bucket), dtype=np.int32)
        t_aa.setflags(write=False)
        t_pos = np.zeros((1, tok_bucket, 24, 3), dtype=np.float64)
        t_pos.setflags(write=False)
        t_msk = np.zeros((1, tok_bucket, 24), dtype=bool)
        t_msk.setflags(write=False)

        r_idx = np.arange(tok_bucket, dtype=np.int32)
        r_idx.setflags(write=False)
        t_idx = np.arange(tok_bucket, dtype=np.int32)
        t_idx.setflags(write=False)
        t_pad = np.array([True] * t_s + [False] * (tok_bucket - t_s), dtype=bool)
        t_pad.setflags(write=False)

        static = StateStaticInput(
            state_id=state_id,
            fixed_protein_aa=fixed_aa,
            ligands=(lig,) if with_ligand else (),
            background_msa=FrozenBackgroundMSA(
                static_rows=s_rows,
                msa_mask=m_mask,
                deletion_matrix=d_mat,
                is_query_cell=q_cell,
                static_homolog_profile_counts=hom,
                effective_unpaired_depth=eff,
                static_deletion_mean=d_mean,
                num_alignments=n_aln,
                msa_bucket=2,
                need_msa_pairing=False,
                resolve_msa_overlaps=True,
                msa_digest=f"msa_{state_id}",
            ),
            templates=AF3TemplateArrays(aatype=t_aa, atom_positions=t_pos, atom_mask=t_msk),
            bonds=AF3BondArrays(
                tokens_to_polymer_ligand_bonds=g,
                tokens_to_ligand_ligand_bonds=g,
            ),
            residue_index=r_idx,
            token_index=t_idx,
            token_mask_padded=t_pad,
            token_bucket=tok_bucket,
            atom_bucket=128,
            feature_seed=7,
            external_env_digest="env_test",
            alphabet_digest=dig,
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
        asym = np.ones((tok_bucket,), dtype=np.int32)
        asym.setflags(write=False)
        ent = np.ones((tok_bucket,), dtype=np.int32)
        ent.setflags(write=False)
        sym = np.ones((tok_bucket,), dtype=np.int32)
        sym.setflags(write=False)
        ident = ModelIdentityFeatures(
            asym_id=asym,
            entity_id=ent,
            sym_id=sym,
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
        problem_digest="prob_two_state_pr2_m1",
    )
    atom_maps = {
        "s_apo": _make_dummy_atom_map("s_apo", 16, "fixed_x", num_tokens=topo_apo.num_tokens, seed_offset=1),
        "s_holo": _make_dummy_atom_map("s_holo", 16, "fixed_x", num_tokens=topo_holo.num_tokens, seed_offset=2),
    }
    identities = {"s_apo": ident_apo, "s_holo": ident_holo}
    model_keys = {"s_apo": jax.random.PRNGKey(11), "s_holo": jax.random.PRNGKey(22)}
    return prepared, atom_maps, identities, model_keys


class SyntheticFP64Adapter:
    """Nonlinear FP64 differentiable adapter supporting both 'native' and 'pr2_m1'."""

    def __init__(
        self,
        policy: PrecisionPolicy,
        *,
        compute_backend: str = "native",
        include_effective_kernel_policy: bool = True,
    ) -> None:
        self.precision_policy = policy
        self.compute_backend = compute_backend
        self.num_msa = 2
        self.msa_sampling = "af3"
        self.model_digest = "fake_model_fp64"
        self.weights_digest = "fake_weights_fp64"
        if include_effective_kernel_policy:
            self.effective_kernel_policy = {"synthetic": True, "compute_backend": compute_backend}
        rng = np.random.default_rng(777)
        self._w_aa = jnp.asarray(rng.normal(scale=0.4, size=(31, 8)), dtype=jnp.float64)
        self._w_msa = jnp.asarray(rng.normal(scale=0.3, size=(32, 8)), dtype=jnp.float64)
        self._w_prof = jnp.asarray(rng.normal(scale=0.25, size=(31, 8)), dtype=jnp.float64)
        self._w_bin = jnp.asarray(rng.normal(scale=0.2, size=(8, 64)), dtype=jnp.float64)
        self._bin_edges = jnp.linspace(2.3125, 21.6875, 63, dtype=jnp.float64)

    def _build_fwd_out(
        self,
        diff: StepFeaturesDiff,
        atoms: Any,
        *,
        state_id: str,
        num_tokens: int,
        topology_digest: str,
        atom_map_digest: str,
        identity_digest: str,
        diff_declaration: DiffDeclaration,
        recycles: int,
        recycle_grad_mode: str,
        return_aux_embeddings: bool,
    ) -> StateForwardOutput:
        aa = diff.aatype_feat[:num_tokens]
        mq = diff.msa_query_seq_32[:num_tokens]
        pr = diff.profile[:num_tokens]
        rp = atoms.ref_pos[:num_tokens, 0, 0]
        h = jnp.tanh(aa @ self._w_aa + mq @ self._w_msa + pr @ self._w_prof + 0.1 * rp[:, None])
        pair = h[:, None, :] * h[None, :, :] + 0.25 * (h[:, None, :] + h[None, :, :])
        logits = jnp.einsum("ijc,cb->ijb", pair, self._w_bin)
        logits = 0.5 * (logits + jnp.swapaxes(logits, 0, 1))
        probs = jax.nn.softmax(logits, axis=-1)
        contact_probs = jnp.sum(probs[..., :18], axis=-1)
        pair_valid = jnp.ones((num_tokens, num_tokens), dtype=jnp.bool_)
        aux_outs = {"single_repr": h, "pair_repr": pair} if return_aux_embeddings else {}
        return StateForwardOutput(
            state_id=state_id,
            distogram=DistogramOutput(
                logits=logits,
                probs=probs,
                bin_edges=self._bin_edges,
                contact_probs=contact_probs,
                pair_valid_mask=pair_valid,
                topology_digest=topology_digest,
                atom_map_digest=atom_map_digest,
                identity_digest=identity_digest,
            ),
            aux_outputs=aux_outs,
            recycle_count=int(recycles),
            recycle_grad_mode=recycle_grad_mode,  # type: ignore[arg-type]
            model_digest=self.model_digest,
            weights_digest=self.weights_digest,
            topology_digest=topology_digest,
            atom_map_digest=atom_map_digest,
            identity_digest=identity_digest,
            precision_policy_digest=self.precision_policy.policy_digest,
            diff_declaration=diff_declaration,
        )

    def _pack_atom_cached(self, atom_map_s: StepAtomMap):
        return pack_atom_features(atom_map_s)

    def _pack_identity_cached(self, identity_s: ModelIdentityFeatures):
        return pack_identity(identity_s)

    def _pack_aux_cached_from_static(self, *, static_s, topo_s, editable_token_mask_np):
        bg = static_s.background_msa
        tpl = static_s.templates
        bonds = static_s.bonds
        return StepFeaturesAux(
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
        )

    def _forward_prepacked_diff(
        self,
        *,
        diff: StepFeaturesDiff,
        aux: StepFeaturesAux,
        atoms: Any,
        identity: Any,
        static_s: Any,
        topo_s: Any,
        atom_map_s: StepAtomMap,
        identity_s: ModelIdentityFeatures,
        msa_query_grad: bool,
        feats_diff_declaration: DiffDeclaration,
        recycles: int,
        rng_key: Any,
        recycle_grad_mode: str = "full",
        return_aux_embeddings: bool = False,
    ):
        fwd_out = self._build_fwd_out(
            diff,
            atoms,
            state_id=topo_s.state_id,
            num_tokens=int(topo_s.num_tokens),
            topology_digest=topo_s.topology_digest,
            atom_map_digest=atom_map_s.atom_map_digest,
            identity_digest=identity_s.identity_digest,
            diff_declaration=feats_diff_declaration,
            recycles=recycles,
            recycle_grad_mode=recycle_grad_mode,
            return_aux_embeddings=return_aux_embeddings,
        )
        return pack_forward_output(fwd_out)

    def forward(
        self,
        feats_s,
        atom_map_s,
        identity_s,
        recycles,
        rng_key,
        recycle_grad_mode="full",
        return_aux_embeddings=False,
    ) -> StateForwardOutput:
        diff = StepFeaturesDiff(
            aatype_feat=jnp.asarray(feats_s.aatype_feat),
            msa_query_seq_32=jnp.asarray(feats_s.msa_query_seq_32),
            profile=jnp.asarray(feats_s.profile),
        )
        atoms = pack_atom_features(atom_map_s)
        return self._build_fwd_out(
            diff,
            atoms,
            state_id=feats_s.state_id,
            num_tokens=int(feats_s.num_tokens),
            topology_digest=feats_s.topology_digest,
            atom_map_digest=atom_map_s.atom_map_digest,
            identity_digest=identity_s.identity_digest,
            diff_declaration=feats_s.diff_declaration,
            recycles=recycles,
            recycle_grad_mode=recycle_grad_mode,
            return_aux_embeddings=return_aux_embeddings,
        )


def _make_multistate_loss(*, use_aux_embeddings: bool = False) -> FunctionalLoss:
    def _fn(loss_input):
        s_apo = loss_input.states["s_apo"]
        s_holo = loss_input.states["s_holo"]
        t_apo = jnp.mean(s_apo.distogram.contact_probs) + 0.05 * jnp.mean(s_apo.distogram.logits ** 2)
        t_holo = -jnp.mean(s_holo.distogram.contact_probs) + 0.03 * jnp.mean(s_holo.distogram.probs ** 2)
        # Include direct design_vars & seq_rep & seq_binding terms to verify every VJP pullback path!
        t_var = 0.02 * sum(jnp.mean(v ** 2) for v in loss_input.design_vars.values())
        t_rep = 0.01 * sum(jnp.mean(p ** 2) for p in loss_input.seq_rep.probs.values())
        t_bind = 0.01 * jnp.mean(s_apo.seq_binding.token_seq ** 2)
        total = t_apo + t_holo + t_var + t_rep + t_bind
        terms = {"apo": t_apo, "holo": t_holo, "var": t_var, "rep": t_rep, "bind": t_bind}
        if use_aux_embeddings:
            t_emb = 0.04 * jnp.mean(s_apo.forward_out.aux_outputs["single_repr"] ** 2)
            total = total + t_emb
            terms["emb"] = t_emb
        return total, terms

    return FunctionalLoss(
        fn=_fn,
        metadata=LossMetadata(
            loss_id="test.pr2_m1_multistate",
            loss_version="1.0",
            params={"use_aux": use_aux_embeddings},
            term_descriptions={"apo": "apo", "holo": "holo", "var": "var", "rep": "rep", "bind": "bind", **({"emb": "emb"} if use_aux_embeddings else {})},
            direction="minimize",
            comparability_scope="test.pr2_m1_v1",
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        ),
    )


def test_config_and_effective_kernel_policy_contract() -> None:
    base_toml = Path(__file__).resolve().parents[2] / "examples" / "vhh_alfa_probe.toml"
    resolved_default = resolve_config(config_path=base_toml)
    assert resolved_default.effective["precision"]["tier"] == "balanced"
    assert resolved_default.effective["model"]["implementation"] == "balanced_cuda"
    assert resolved_default.effective["model"]["cuda_grad_precision"] == "tf32"
    assert resolved_default.effective["model"]["compute_backend"] == "pr2_m2"

    resolved_m1 = resolve_config(
        config_path=base_toml,
        overrides={"model": {"compute_backend": "pr2_m1"}},
    )
    assert resolved_m1.effective["precision"]["tier"] == "native"
    assert resolved_m1.effective["model"]["implementation"] == "native"
    assert resolved_m1.effective["model"]["compute_backend"] == "pr2_m1"

    resolved_jax_m1 = resolve_config(
        config_path=base_toml,
        overrides={"model": {"implementation": "balanced_jax", "compute_backend": "pr2_m1"}},
    )
    assert resolved_jax_m1.effective["precision"]["tier"] == "balanced"
    assert resolved_jax_m1.effective["model"]["implementation"] == "balanced_jax"
    assert resolved_jax_m1.effective["model"]["compute_backend"] == "pr2_m1"

    with pytest.raises(HallucinationLabError) as exc_info:
        resolve_config(config_path=base_toml, overrides={"model": {"compute_backend": "triton_fake"}})
    assert exc_info.value.diagnostic.code == ErrorCode.CONFIG

    pol = PrecisionPolicy.native_af3()
    ekp_native = build_af3_effective_kernel_policy_from_precision(pol, compute_backend="native")
    ekp_legacy = build_af3_effective_kernel_policy_from_precision(pol)
    assert ekp_native == ekp_legacy
    assert "compute_backend" not in ekp_native

    ekp_m1 = build_af3_effective_kernel_policy_from_precision(pol, compute_backend="pr2_m1")
    assert ekp_m1 != ekp_native
    assert ekp_m1["compute_backend"]["name"] == "pr2_m1"
    assert ekp_m1["compute_backend"]["precision_semantics"] == "strict_same_precision_native_parity"

    # RunConfig unified default, legacy backend-only opt-in, & explicit native / balanced_jax
    assert RunConfig().compute_backend == "pr2_m2"
    assert RunConfig().implementation == "balanced_cuda"
    assert RunConfig().cuda_grad_precision == "tf32"
    rc_leg_m1 = RunConfig(compute_backend="pr2_m1")
    assert rc_leg_m1.precision_tier == "native"
    assert rc_leg_m1.implementation == "native"
    assert rc_leg_m1.compute_backend == "pr2_m1"
    assert RunConfig(implementation="native").compute_backend == "native"
    assert RunConfig(implementation="balanced_jax", compute_backend="pr2_m1").compute_backend == "pr2_m1"


def test_no_silent_fallback_contracts() -> None:
    pol = PrecisionPolicy.fp32_verification()
    ad_native = SyntheticFP64Adapter(pol, compute_backend="native")
    ad_m1 = SyntheticFP64Adapter(pol, compute_backend="pr2_m1")

    # Matching succeeds
    assert validate_adapter_compute_backend(ad_native, expected_compute_backend="native") == "native"
    assert validate_adapter_compute_backend(ad_m1, expected_compute_backend="pr2_m1") == "pr2_m1"

    # Mismatch raises CONTRACT (never silent fallback)
    with pytest.raises(HallucinationLabError) as exc1:
        validate_adapter_compute_backend(ad_native, expected_compute_backend="pr2_m1")
    assert exc1.value.diagnostic.code == ErrorCode.CONTRACT

    with pytest.raises(HallucinationLabError) as exc2:
        validate_adapter_compute_backend(ad_m1, expected_compute_backend="native")
    assert exc2.value.diagnostic.code == ErrorCode.CONTRACT

    # Legacy adapter lacking compute_backend attribute rejected when pr2_m1 requested
    class _LegacyAdapter:
        pass

    with pytest.raises(HallucinationLabError) as exc3:
        validate_adapter_compute_backend(_LegacyAdapter(), expected_compute_backend="pr2_m1")
    assert exc3.value.diagnostic.code == ErrorCode.CONTRACT

    # BackwardEngine refuses silent fallback if adapter lacks _forward_prepacked_diff
    jax.config.update("jax_enable_x64", True)
    prepared, atom_maps, identities, model_keys = _make_two_state_problem()

    class _IncompleteM1Adapter:
        compute_backend = "pr2_m1"
        precision_policy = pol

    class _CustomRep(SequenceRepresentation):
        pass

    rep = SequenceRepresentation()
    binder = MultistateBinder()
    fs = FeatureStrategy()
    bwd = BackwardEngine()
    sched = _mk_sched(0, 10, "soft", 1.0, "fixed_x")
    hard = rep.project_hard(prepared.init_vars, prepared.design_space, prepared.state_statics, prepared.topology_maps, sched, None, 'rng_test')
    step_masks = {sid: make_step_masks(prepared.static_masks[sid], atom_maps[sid]) for sid in prepared.state_statics}
    loss_fn = _make_multistate_loss()

    with pytest.raises(HallucinationLabError) as exc4:
        bwd.value_and_grad(
            prepared.init_vars,
            prepared=prepared,
            sched_state=sched,
            hard_decision=hard,
            atom_maps=atom_maps,
            identities=identities,
            model_keys=model_keys,
            rep_key=None,
            representation=rep,
            binder=binder,
            feature_strategy=fs,
            adapter=_IncompleteM1Adapter(),  # type: ignore[arg-type]
            loss_fn=loss_fn,
            vjp_mode="joint",
            precision_policy=pol,
        )
    assert exc4.value.diagnostic.code == ErrorCode.CONTRACT

    with pytest.raises(HallucinationLabError) as exc5:
        bwd.value_and_grad(
            prepared.init_vars,
            prepared=prepared,
            sched_state=sched,
            hard_decision=hard,
            atom_maps=atom_maps,
            identities=identities,
            model_keys=model_keys,
            rep_key=None,
            representation=_CustomRep(),
            binder=binder,
            feature_strategy=fs,
            adapter=ad_m1,
            loss_fn=loss_fn,
            vjp_mode="two_pass",
            precision_policy=pol,
        )
    assert exc5.value.diagnostic.code == ErrorCode.CONTRACT


@pytest.mark.parametrize("vjp_mode", ["joint", "two_pass"])
@pytest.mark.parametrize("rep_mode", ["logits", "soft", "hard"])
@pytest.mark.parametrize("use_aux_embeddings", [False, True])
def test_backward_engine_fp64_exact_parity_pr2_m1_vs_native(
    vjp_mode: str, rep_mode: str, use_aux_embeddings: bool
) -> None:
    jax.config.update("jax_enable_x64", True)
    prepared, atom_maps, identities, model_keys = _make_two_state_problem()
    pol = dataclasses.replace(
        PrecisionPolicy.fp32_verification(),
        param_dtype="float64",
        model_weights_storage_dtype="float64",
        model_compute_dtype="float64",
        output_dtype="float64",
        loss_dtype="float64",
        policy_digest="",
    )
    ad_native = SyntheticFP64Adapter(pol, compute_backend="native")
    ad_m1 = SyntheticFP64Adapter(pol, compute_backend="pr2_m1")

    rep = SequenceRepresentation()
    binder = MultistateBinder()
    fs = FeatureStrategy()
    bwd_native = BackwardEngine()
    bwd_m1 = BackwardEngine()
    loss_fn = _make_multistate_loss(use_aux_embeddings=use_aux_embeddings)

    # Test across 3 annealed temperatures to verify both exactness and zero-recompile stability
    temps = [1.0, 0.75, 0.5]
    compile_events: list[str] = []

    def _on_compile(event_name: str, *args: Any, **kwargs: Any) -> None:
        compile_events.append(str(event_name))

    for step_idx, temp in enumerate(temps):
        sched = _mk_sched(step_idx, len(temps), rep_mode, temp, "fixed_x")
        hard = rep.project_hard(prepared.init_vars, prepared.design_space, prepared.state_statics, prepared.topology_maps, sched, None, 'rng_test')
        step_masks = {sid: make_step_masks(prepared.static_masks[sid], atom_maps[sid]) for sid in prepared.state_statics}

        lo_nat, grads_nat, grec_nat, fwds_nat = bwd_native.value_and_grad(
            prepared.init_vars,
            prepared=prepared,
            sched_state=sched,
            hard_decision=hard,
            atom_maps=atom_maps,
            identities=identities,
            model_keys=model_keys,
            rep_key=None,
            representation=rep,
            binder=binder,
            feature_strategy=fs,
            adapter=ad_native,
            loss_fn=loss_fn,
            vjp_mode=vjp_mode,  # type: ignore[arg-type]
            precision_policy=pol,
            return_aux_embeddings=use_aux_embeddings,
        )

        compile_events.clear()
        jax.monitoring.register_event_listener(_on_compile)
        try:
            lo_m1, grads_m1, grec_m1, fwds_m1 = bwd_m1.value_and_grad(
                prepared.init_vars,
                prepared=prepared,
                sched_state=sched,
                hard_decision=hard,
                atom_maps=atom_maps,
                identities=identities,
                model_keys=model_keys,
                rep_key=None,
                representation=rep,
                binder=binder,
                feature_strategy=fs,
                adapter=ad_m1,
                loss_fn=loss_fn,
                vjp_mode=vjp_mode,  # type: ignore[arg-type]
                precision_policy=pol,
                return_aux_embeddings=use_aux_embeddings,
            )
        finally:
            jax.monitoring.unregister_event_listener(_on_compile)

        if step_idx >= 1:
            jit_compiles = [e for e in compile_events if "compile" in e.lower()]
            assert len(jit_compiles) == 0, f"Unexpected recompilation on annealed step {step_idx}: {jit_compiles}"

        loss_diff = abs(float(lo_nat.total_loss) - float(lo_m1.total_loss))
        assert loss_diff <= FP64_TOL, f"loss_diff={loss_diff}"

        for vid in prepared.design_space.vars:
            g_nat = np.asarray(grads_nat[vid], dtype=np.float64)
            g_m1 = np.asarray(grads_m1[vid], dtype=np.float64)
            max_dg = float(np.max(np.abs(g_nat - g_m1)))
            assert max_dg <= FP64_TOL, f"var={vid} max|dg|={max_dg}"

        for sid in prepared.state_statics:
            l_nat = np.asarray(fwds_nat[sid].distogram.logits, dtype=np.float64)
            l_m1 = np.asarray(fwds_m1[sid].distogram.logits, dtype=np.float64)
            assert float(np.max(np.abs(l_nat - l_m1))) <= FP64_TOL

        assert grec_nat.diff_status == grec_m1.diff_status
        assert grec_nat.surrogate_sources == grec_m1.surrogate_sources
        assert grec_nat.detached_branches == grec_m1.detached_branches
        assert grec_nat.vjp_mode == grec_m1.vjp_mode


def test_prepare_atom_map_bit_exact_conformer_reuse() -> None:
    """Verify accelerate_ref_conformers=True is bit-exact against native AF3 RefStructure across
    dynamic_argmax, fixed_x, protein + CCD ligand, and multi-step mutation sequences.
    """
    from hallucination_lab import api
    from hallucination_lab.core.inputs import prepare_problem

    import tomllib
    base_toml = Path(__file__).resolve().parents[2] / "examples" / "vhh_alfa_probe.toml"
    cfg_dict = tomllib.loads(base_toml.read_text(encoding="utf-8"))
    cfg_dict["problem"] = {
                "init_mode": "sequence",
                "init_sequences": {"v_prot": "ACDEFGHIKLMNPQRSTVWY"},
                "design_vars": {"v_prot": 20},
                "states": [
                    {
                        "state_id": "s_lig",
                        "token_buckets": [64],
                        "feature_seed": 42,
                        "chains": [
                            {
                                "kind": "protein",
                                "chain_id": "A",
                                "business_entity_id": "binder",
                                "copy_index": 1,
                                "sequence": "ACDEFGHIKLMNPQRSTVWY",
                            },
                            {
                                "kind": "protein",
                                "chain_id": "B",
                                "business_entity_id": "target",
                                "copy_index": 1,
                                "sequence": "MKLAVV",
                            },
                            {
                                "kind": "ligand",
                                "chain_id": "L",
                                "business_entity_id": "atp",
                                "copy_index": 1,
                                "ligand_kind": "ccd", "ccd_ids": ["ATP"],
                            },
                        ],
                        "design_bindings": [
                            {
                                "var_id": "v_prot",
                                "var_indices": list(range(20)),
                                "chain_id": "A",
                                "residue_indices": list(range(20)),
                            }
                        ],
                    }
                ],
            }
    resolved = resolve_config(config=cfg_dict)
    prob_spec, _, _ = api._build_problem_input_spec(
        resolved.effective, precision_policy=resolved.precision_policy
    )
    prepared = prepare_problem(prob_spec)
    sid = "s_lig"
    static_s = prepared.state_statics[sid]
    topo_s = prepared.topology_maps[sid]
    vid = next(iter(prepared.design_space.vars.keys()))
    aa_alpha = prepared.design_space.aa_alphabet

    fs_native = FeatureStrategy(accelerate_ref_conformers=False)
    fs_m1 = FeatureStrategy(accelerate_ref_conformers=True)

    seqs = [
        "ACDEFGHIKLMNPQRSTVWY",
        "WCDEFGHIKLMNPQRSTVWA",  # mutated ends, fixed interior -> high conformer reuse
        "ACDEFGHIKLMNPQRSTVWY",  # repeated step
    ]
    rep = SequenceRepresentation()
    for mode in ("dynamic_argmax", "fixed_x"):
        sched = _mk_sched(0, 3, "soft", 1.0, mode)
        for s_str in seqs:
            ids = np.asarray(encode_sequence(s_str, aa_alpha), dtype=np.int32)
            oh_logits = {vid: jax.nn.one_hot(jnp.asarray(ids), 20, dtype=jnp.float64) * 5.0}
            hard = rep.project_hard(
                oh_logits, prepared.design_space, prepared.state_statics, prepared.topology_maps,
                sched, None, f"rng_{s_str}",
            )
            am_nat = fs_native.prepare_atom_map(static_s, topo_s, hard, mode)  # type: ignore[arg-type]
            am_m1 = fs_m1.prepare_atom_map(static_s, topo_s, hard, mode)  # type: ignore[arg-type]

            assert am_nat.atom_map_digest == am_m1.atom_map_digest
            assert np.array_equal(am_nat.atom_to_token, am_m1.atom_to_token)
            assert np.array_equal(am_nat.af3_atom_features.ref_pos, am_m1.af3_atom_features.ref_pos)
            assert np.array_equal(am_nat.af3_atom_features.ref_mask, am_m1.af3_atom_features.ref_mask)
            assert np.array_equal(am_nat.af3_atom_features.ref_element, am_m1.af3_atom_features.ref_element)
            assert np.array_equal(am_nat.af3_atom_features.ref_charge, am_m1.af3_atom_features.ref_charge)
            assert np.array_equal(
                am_nat.af3_atom_features.ref_atom_name_chars,
                am_m1.af3_atom_features.ref_atom_name_chars,
            )
            assert np.array_equal(am_nat.af3_atom_features.ref_space_uid, am_m1.af3_atom_features.ref_space_uid)


@pytest.mark.parametrize("vjp_mode", ["joint", "two_pass"])
def test_custom_loss_reads_dynamic_atom_map_and_identity_metadata_two_state(
    vjp_mode: str,
) -> None:
    """Prove live custom LossProtocol sees updated num_active_atoms / token_atom_spans /
    chain_atom_spans / atom_map_digest / identity_digest across two different hard sequences
    (ALA-like vs TRP-like inside the exact same bucket) in BOTH states, with exact FP64
    gradient parity and zero JIT recompilation on step 2 (including across fresh BackwardEngine).
    """
    jax.config.update("jax_enable_x64", True)
    prepared, base_atom_maps, base_identities, model_keys = _make_two_state_problem()
    pol = dataclasses.replace(
        PrecisionPolicy.fp32_verification(),
        param_dtype="float64",
        model_weights_storage_dtype="float64",
        model_compute_dtype="float64",
        output_dtype="float64",
        loss_dtype="float64",
        policy_digest="",
    )
    ad_native = SyntheticFP64Adapter(pol, compute_backend="native")
    ad_m1 = SyntheticFP64Adapter(pol, compute_backend="pr2_m1")

    def _build_step_atom_and_ident(tag: str, atoms_per_tok: int, seed_base: int):
        am_out: dict[str, StepAtomMap] = {}
        id_out: dict[str, ModelIdentityFeatures] = {}
        for idx_s, sid in enumerate(sorted(prepared.state_statics.keys())):
            topo_s = prepared.topology_maps[sid]
            t_s = topo_s.num_tokens
            tb = prepared.state_statics[sid].token_bucket
            base_am = _make_dummy_atom_map(
                sid, tb, "dynamic_argmax", num_tokens=t_s, seed_offset=seed_base + idx_s
            )
            n_active = t_s * atoms_per_tok
            spans = np.zeros((t_s, 2), dtype=np.int32)
            for ti in range(t_s):
                spans[ti, 0] = ti * atoms_per_tok
                spans[ti, 1] = (ti + 1) * atoms_per_tok
            spans.setflags(write=False)
            atom_to_tok = np.full((base_am.atom_bucket,), -1, dtype=np.int32)
            for ti in range(t_s):
                atom_to_tok[ti * atoms_per_tok : (ti + 1) * atoms_per_tok] = ti
            atom_to_tok.setflags(write=False)
            am_out[sid] = dataclasses.replace(
                base_am,
                atom_to_token=atom_to_tok,
                token_atom_spans=spans,
                chain_atom_spans={"A": (0, 3 * atoms_per_tok), "B": (3 * atoms_per_tok, n_active)},
                num_active_atoms=n_active,
                atom_map_digest=f"atom_{sid}_{tag}_{n_active}",
            )
            asym = np.full((tb,), 1 if tag == "ALA" else 2, dtype=np.int32)
            asym.setflags(write=False)
            id_out[sid] = dataclasses.replace(
                base_identities[sid],
                asym_id=asym,
                identity_digest=f"ident_{sid}_{tag}",
            )
        return am_out, id_out

    observed_digests: list[tuple[str, str, str, str, int]] = []

    def _dynamic_meta_loss_fn(loss_input):
        total = jnp.asarray(0.0, dtype=jnp.float64)
        terms: dict[str, jax.Array] = {}
        for sid in ("s_apo", "s_holo"):
            sv = loss_input.states[sid]
            # Verify live metadata consistency between StateLossView.atom_map and ForwardOutput
            assert sv.forward_out.atom_map_digest == sv.atom_map.atom_map_digest
            assert sv.forward_out.identity_digest == sv.identity_features.identity_digest
            observed_digests.append(
                (
                    sid,
                    sv.atom_map.atom_map_digest,
                    sv.identity_features.identity_digest,
                    sv.forward_out.atom_map_digest,
                    int(sv.atom_map.num_active_atoms),
                )
            )
            # Genuine numerical dependence on num_active_atoms, token_atom_spans, chain_atom_spans
            spans_np = np.asarray(sv.atom_map.token_atom_spans, dtype=np.float64)
            per_tok_atom_counts = jnp.asarray(spans_np[:, 1] - spans_np[:, 0], dtype=jnp.float64)
            chain_b_start, chain_b_end = sv.atom_map.chain_atom_spans["B"]
            chain_b_scale = float(chain_b_end - chain_b_start) / float(sv.atom_map.num_active_atoms)
            scale = float(sv.atom_map.num_active_atoms) / 100.0 + chain_b_scale
            # Weight contact_probs rows by live per-token atom counts from token_atom_spans
            w_row = per_tok_atom_counts / jnp.maximum(jnp.sum(per_tok_atom_counts), 1.0)
            state_term = scale * jnp.sum(w_row[:, None] * sv.distogram.contact_probs) + 0.02 * jnp.mean(
                sv.distogram.logits * w_row[:, None, None]
            )
            terms[f"{sid}_atom_weighted"] = state_term
            total = total + state_term
        return total, terms

    loss_fn = FunctionalLoss(
        fn=_dynamic_meta_loss_fn,
        metadata=LossMetadata(
            loss_id="test.dynamic_atom_meta_two_state",
            loss_version="1.0",
            params={"check": "num_active_atoms_and_spans"},
            term_descriptions={"s_apo_atom_weighted": "apo", "s_holo_atom_weighted": "holo"},
            direction="minimize",
            comparability_scope="test.dynamic_atom_meta_v1",
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        ),
    )

    rep = SequenceRepresentation()
    binder = MultistateBinder()
    fs = FeatureStrategy()
    bwd_nat = BackwardEngine()
    bwd_m1 = BackwardEngine()

    # Step 0: ALA-like (5 atoms/token) vs Step 1: TRP-like (9 atoms/token, same atom_bucket=128)
    step_specs = [
        ("ALA", 5, 10, 1.0),
        ("TRP", 9, 50, 0.75),
    ]
    m1_losses: list[float] = []
    m1_grads: list[dict[str, np.ndarray]] = []
    m1_state_terms: list[dict[str, float]] = []

    for step_idx, (tag, apt, seed_base, temp) in enumerate(step_specs):
        am_step, id_step = _build_step_atom_and_ident(tag, apt, seed_base)
        sched = _mk_sched(step_idx, 2, "soft", temp, "dynamic_argmax")
        # Switch discrete hard sequence between ALA (0) and TRP (17)
        aa_idx = 0 if tag == "ALA" else 17
        oh_vars = {
            vid: jax.nn.one_hot(jnp.full((vlen,), aa_idx, dtype=jnp.int32), 20, dtype=jnp.float64) * 5.0
            for vid, vlen in prepared.design_space.vars.items()
        }
        hard = rep.project_hard(
            oh_vars, prepared.design_space, prepared.state_statics, prepared.topology_maps,
            sched, None, f"rng_{tag}",
        )
        step_masks = {sid: make_step_masks(prepared.static_masks[sid], am_step[sid]) for sid in prepared.state_statics}

        observed_digests.clear()
        lo_nat, grads_nat, _grec_nat, _fwds_nat = bwd_nat.value_and_grad(
            prepared.init_vars,
            prepared=prepared,
            sched_state=sched,
            hard_decision=hard,
            atom_maps=am_step,
            identities=id_step,
            model_keys=model_keys,
            rep_key=None,
            representation=rep,
            binder=binder,
            feature_strategy=fs,
            adapter=ad_native,
            loss_fn=loss_fn,
            vjp_mode=vjp_mode,  # type: ignore[arg-type]
            precision_policy=pol,
        )
        nat_seen = list(observed_digests)

        # On step 1 also instantiate a FRESH BackwardEngine to prove adapter-level cache avoids recompile!
        active_bwd_m1 = bwd_m1 if step_idx == 0 else BackwardEngine()
        compile_events: list[str] = []

        def _on_evt(name: str, *a: Any, **kw: Any) -> None:
            if "compile" in name.lower():
                compile_events.append(name)

        observed_digests.clear()
        jax.monitoring.register_event_listener(_on_evt)
        try:
            lo_m1, grads_m1, _grec_m1, _fwds_m1 = active_bwd_m1.value_and_grad(
                prepared.init_vars,
                prepared=prepared,
                sched_state=sched,
                hard_decision=hard,
                atom_maps=am_step,
                identities=id_step,
                model_keys=model_keys,
                rep_key=None,
                representation=rep,
                binder=binder,
                feature_strategy=fs,
                adapter=ad_m1,
                loss_fn=loss_fn,
                vjp_mode=vjp_mode,  # type: ignore[arg-type]
                precision_policy=pol,
            )
        finally:
            jax.monitoring.unregister_event_listener(_on_evt)
        m1_seen = list(observed_digests)

        # Must observe exact live digests & atom counts for BOTH states!
        assert m1_seen == nat_seen
        for sid in ("s_apo", "s_holo"):
            expected_n = prepared.topology_maps[sid].num_tokens * apt
            assert any(
                row == (sid, f"atom_{sid}_{tag}_{expected_n}", f"ident_{sid}_{tag}", f"atom_{sid}_{tag}_{expected_n}", expected_n)
                for row in m1_seen
            )

        if step_idx >= 1:
            assert len(compile_events) == 0, f"Unexpected compile on step {step_idx} ({tag}): {compile_events}"

        assert abs(float(lo_nat.total_loss) - float(lo_m1.total_loss)) <= FP64_TOL
        for tk in lo_nat.terms:
            assert abs(float(lo_nat.terms[tk]) - float(lo_m1.terms[tk])) <= FP64_TOL
        for vid in prepared.design_space.vars:
            g_nat = np.asarray(grads_nat[vid], dtype=np.float64)
            g_m1 = np.asarray(grads_m1[vid], dtype=np.float64)
            assert float(np.max(np.abs(g_nat - g_m1))) <= FP64_TOL

        m1_losses.append(float(lo_m1.total_loss))
        m1_state_terms.append({k: float(v) for k, v in lo_m1.terms.items()})
        m1_grads.append({vid: np.asarray(grads_m1[vid], dtype=np.float64) for vid in prepared.design_space.vars})

    # Verify step 0 (ALA) and step 1 (TRP) truly differed in BOTH states and in gradients!
    assert abs(m1_losses[1] - m1_losses[0]) > 1e-3
    assert abs(m1_state_terms[1]["s_apo_atom_weighted"] - m1_state_terms[0]["s_apo_atom_weighted"]) > 1e-3
    assert abs(m1_state_terms[1]["s_holo_atom_weighted"] - m1_state_terms[0]["s_holo_atom_weighted"]) > 1e-3
    for vid in prepared.design_space.vars:
        assert float(np.max(np.abs(m1_grads[1][vid] - m1_grads[0][vid]))) > 1e-4


@pytest.mark.parametrize("vjp_mode", ["joint", "two_pass"])
def test_custom_loss_reads_rep_and_binding_hard_aa_ids_two_steps_no_tracer_leak(
    vjp_mode: str,
) -> None:
    """Regression test for reviewer-caught DynamicJaxprTracer leak in _jit_rb meta_box.

    Verifies:
    1. FeatureStrategy docstring is preserved on the class.
    2. Calling _get_or_compile_rep_and_bind -> jit_rb -> _build_live_rb_metas yields concrete
       non-tracer hard_aa_ids (jnp.sum succeeds without UnexpectedTracerError) and matches native.
    3. A custom LossProtocol reading BOTH seq_rep.hard_aa_ids[vid] and
       states[sid].seq_binding.hard_aa_ids across two steps with different hard sequences
       (in both joint and two_pass modes) sees live updated IDs on step 1, matches native
       to <= 1e-12 in FP64 for both loss and grads, and triggers ZERO JIT recompilation on step 1.
    """
    assert FeatureStrategy.__doc__ and "dynamic_argmax" in FeatureStrategy.__doc__

    jax.config.update("jax_enable_x64", True)
    prepared, atom_maps, identities, model_keys = _make_two_state_problem()
    pol = dataclasses.replace(
        PrecisionPolicy.fp32_verification(),
        param_dtype="float64",
        model_weights_storage_dtype="float64",
        model_compute_dtype="float64",
        output_dtype="float64",
        loss_dtype="float64",
        policy_digest="",
    )
    ad_native = SyntheticFP64Adapter(pol, compute_backend="native")
    ad_m1 = SyntheticFP64Adapter(pol, compute_backend="pr2_m1")

    observed_sums: list[dict[str, int]] = []

    def _hard_id_loss_fn(loss_input):
        rep_sum_shared = jnp.sum(loss_input.seq_rep.hard_aa_ids["v_shared"])
        rep_sum_repeat = jnp.sum(loss_input.seq_rep.hard_aa_ids["v_repeat"])
        apo_bind_sum = jnp.sum(loss_input.states["s_apo"].seq_binding.hard_aa_ids)
        holo_bind_sum = jnp.sum(loss_input.states["s_holo"].seq_binding.hard_aa_ids)
        observed_sums.append({
            "rep_shared": int(np.asarray(rep_sum_shared)),
            "rep_repeat": int(np.asarray(rep_sum_repeat)),
            "apo_bind": int(np.asarray(apo_bind_sum)),
            "holo_bind": int(np.asarray(holo_bind_sum)),
        })
        w_rep = (rep_sum_shared.astype(jnp.float64) + rep_sum_repeat.astype(jnp.float64) + 1.0) / 20.0
        w_apo = (apo_bind_sum.astype(jnp.float64) + 1.0) / 50.0
        w_holo = (holo_bind_sum.astype(jnp.float64) + 1.0) / 50.0
        t_apo = w_apo * jnp.mean(loss_input.states["s_apo"].distogram.contact_probs) + 0.01 * w_rep * jnp.mean(
            loss_input.states["s_apo"].distogram.logits
        )
        t_holo = w_holo * jnp.mean(loss_input.states["s_holo"].distogram.contact_probs)
        return t_apo + t_holo, {"apo_hard": t_apo, "holo_hard": t_holo}

    loss_fn = FunctionalLoss(
        fn=_hard_id_loss_fn,
        metadata=LossMetadata(
            loss_id="test.pr2_m1_hard_ids_live",
            loss_version="1.0",
            params={"reads": "seq_rep_and_seq_binding_hard_aa_ids"},
            term_descriptions={"apo_hard": "apo", "holo_hard": "holo"},
            direction="minimize",
            comparability_scope="test.pr2_m1_hard_ids_v1",
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        ),
    )

    rep = SequenceRepresentation()
    binder = MultistateBinder()
    fs = FeatureStrategy()
    bwd_nat = BackwardEngine()
    bwd_m1 = BackwardEngine()

    # Step 0: hard AA id = 1; Step 1: hard AA id = 15 (same shapes, different discrete sequences)
    step_aa_ids = [(0, 1, 1.0), (1, 15, 0.75)]
    m1_losses: list[float] = []
    m1_grads: list[dict[str, np.ndarray]] = []
    m1_obs_per_step: list[dict[str, int]] = []

    for step_idx, aa_idx, temp in step_aa_ids:
        sched = _mk_sched(step_idx, 2, "soft", temp, "fixed_x")
        oh_vars = {
            vid: jax.nn.one_hot(jnp.full((vlen,), aa_idx, dtype=jnp.int32), 20, dtype=jnp.float64) * 5.0
            for vid, vlen in prepared.design_space.vars.items()
        }
        hard = rep.project_hard(
            oh_vars,
            prepared.design_space,
            prepared.state_statics,
            prepared.topology_maps,
            sched,
            None,
            f"rng_hard_{step_idx}",
        )

        # Direct _get_or_compile_rep_and_bind check (exact reviewer reproducer -> must NOT raise!)
        from hallucination_lab.core.backward import _get_adapter_caches  # noqa: PLC0415

        rb_c, _, _ = _get_adapter_caches(ad_m1)
        jit_rb, rb_meta_box, rb_dyn, _ = bwd_m1._get_or_compile_rep_and_bind(
            rb_cache=rb_c,
            prepared=prepared,
            state_ids=tuple(sorted(prepared.state_statics.keys())),
            sched_state=sched,
            hard_decision=hard,
            dv_dict=dict(prepared.init_vars),
            representation=rep,
            binder=binder,
        )
        _, _, rep_h, bind_h = jit_rb(dict(prepared.init_vars), *rb_dyn)
        live_rep_meta, live_bind_metas = bwd_m1._build_live_rb_metas(rb_meta_box, rep_h, bind_h)
        nat_rep_direct = rep.apply(prepared.init_vars, sched, hard, prepared.design_space)
        nat_bind_apo = binder.bind_state_seq(
            nat_rep_direct,
            prepared.state_statics["s_apo"],
            prepared.topology_maps["s_apo"],
            prepared.static_masks["s_apo"],
        )
        assert int(jnp.sum(live_rep_meta.hard_aa_ids["v_shared"])) == int(jnp.sum(nat_rep_direct.hard_aa_ids["v_shared"]))
        assert int(jnp.sum(live_bind_metas["s_apo"].hard_aa_ids)) == int(jnp.sum(nat_bind_apo.hard_aa_ids))

        observed_sums.clear()
        lo_nat, grads_nat, _, _ = bwd_nat.value_and_grad(
            prepared.init_vars,
            prepared=prepared,
            sched_state=sched,
            hard_decision=hard,
            atom_maps=atom_maps,
            identities=identities,
            model_keys=model_keys,
            rep_key=None,
            representation=rep,
            binder=binder,
            feature_strategy=fs,
            adapter=ad_native,
            loss_fn=loss_fn,
            vjp_mode=vjp_mode,  # type: ignore[arg-type]
            precision_policy=pol,
        )
        nat_obs = list(observed_sums)

        compile_events: list[str] = []

        def _on_evt(name: str, *a: Any, **kw: Any) -> None:
            if "compile" in name.lower():
                compile_events.append(name)

        observed_sums.clear()
        jax.monitoring.register_event_listener(_on_evt)
        try:
            lo_m1, grads_m1, _, _ = bwd_m1.value_and_grad(
                prepared.init_vars,
                prepared=prepared,
                sched_state=sched,
                hard_decision=hard,
                atom_maps=atom_maps,
                identities=identities,
                model_keys=model_keys,
                rep_key=None,
                representation=rep,
                binder=binder,
                feature_strategy=fs,
                adapter=ad_m1,
                loss_fn=loss_fn,
                vjp_mode=vjp_mode,  # type: ignore[arg-type]
                precision_policy=pol,
            )
        finally:
            jax.monitoring.unregister_event_listener(_on_evt)
        m1_obs = list(observed_sums)

        assert m1_obs == nat_obs
        if step_idx >= 1:
            assert len(compile_events) == 0, f"Unexpected recompile on step {step_idx}: {compile_events}"

        assert abs(float(lo_nat.total_loss) - float(lo_m1.total_loss)) <= FP64_TOL
        for vid in prepared.design_space.vars:
            g_nat = np.asarray(grads_nat[vid], dtype=np.float64)
            g_m1 = np.asarray(grads_m1[vid], dtype=np.float64)
            assert float(np.max(np.abs(g_nat - g_m1))) <= FP64_TOL

        m1_losses.append(float(lo_m1.total_loss))
        m1_obs_per_step.append(m1_obs[-1])
        m1_grads.append({vid: np.asarray(grads_m1[vid], dtype=np.float64) for vid in prepared.design_space.vars})

    # Verify step 0 vs step 1 genuinely updated hard_aa_ids in rep & BOTH states and changed loss/grads!
    assert m1_obs_per_step[0]["rep_shared"] != m1_obs_per_step[1]["rep_shared"]
    assert m1_obs_per_step[0]["rep_repeat"] != m1_obs_per_step[1]["rep_repeat"]
    assert m1_obs_per_step[0]["apo_bind"] != m1_obs_per_step[1]["apo_bind"]
    assert m1_obs_per_step[0]["holo_bind"] != m1_obs_per_step[1]["holo_bind"]
    assert abs(m1_losses[1] - m1_losses[0]) > 1e-3
    for vid in prepared.design_space.vars:
        assert float(np.max(np.abs(m1_grads[1][vid] - m1_grads[0][vid]))) > 1e-4


def test_resume_compute_backend_compatibility_without_effective_kernel_policy(tmp_path: Path) -> None:
    """Resume MUST reject cross-backend adapters with INTEGRITY even when effective_kernel_policy is absent,
    and MUST succeed when compute_backend matches.
    """
    from hallucination_lab import api, runtime  # noqa: PLC0415
    from hallucination_lab.contracts import ExtensionBindings, ExtensionRef, Request, RunStatus  # noqa: PLC0415

    ext = ExtensionBindings(opt_loss=ExtensionRef("examples.m5_probe_loss:build_distogram_bin_probe"))

    def _mk_cfg(compute_backend: str) -> dict[str, Any]:
        return {
            "version": 1,
            "run": {
                "root_seed": 7,
                "eval_seed": 7,
                "vjp_mode": "joint",
                "return_aux_embeddings": False,
                "retain_distograms": True,
            },
            "model": {
                "backend": "af3",
                "num_msa": 2,
                "msa_sampling": "af3",
                "compute_backend": compute_backend,
            },
            "precision": {
                "param_dtype": "float64",
                "model_weights_storage_dtype": "float64",
                "model_compute_dtype": "float64",
                "output_dtype": "float64",
                "loss_dtype": "float64",
                "matmul_precision": "highest",
                "flash_attention_implementation": "xla",
                "use_glu_kernel": False,
                "index_dtype": "int32",
                "mask_dtype": "bool",
            },
            "eval": {
                "atomic_feature_mode": "fixed_x",
                "recycle_count": 0,
                "rng_policy": "fixed",
            },
            "problem": {
                "init_mode": "sequence",
                "init_sequence_logit": 2.0,
                "init_sequences": {"v_design": "ACDE"},
                "design_vars": {"v_design": 4},
                "states": [
                    {
                        "state_id": "s_main",
                        "token_buckets": [16],
                        "feature_seed": 5,
                        "chains": [
                            {
                                "kind": "protein",
                                "chain_id": "A",
                                "business_entity_id": "e_a",
                                "copy_index": 1,
                                "sequence": "ACDEFGH",
                            }
                        ],
                        "design_bindings": [
                            {
                                "var_id": "v_design",
                                "var_indices": [0, 1, 2, 3],
                                "chain_id": "A",
                                "residue_indices": [0, 1, 2, 3],
                            }
                        ],
                    }
                ],
            },
            "schedule": {
                "kind": "phased",
                "terminal_rule": "last_phase_end",
                "phases": [
                    {
                        "phase_id": "p0",
                        "steps": 2,
                        "mode": "soft",
                        "soft_weight": 1.0,
                        "hard_weight": 0.0,
                        "temperature": 1.0,
                        "atomic_feature_mode": "fixed_x",
                        "recycle_count": 0,
                        "learning_rate": 0.1,
                    }
                ],
            },
            "loss": {
                "id": "examples.distogram_bin_probe",
                "version": "1.0.0",
                "direction": "minimize",
                "comparability_scope": "examples.distogram_bin_probe_v1",
                "params": {"bin_index": 31},
            },
            "optimizer": {
                "id": "hallucination_lab.sgd",
                "version": "1.0.0",
                "state_version": 1,
                "params": {"learning_rate": 0.1, "momentum": 0.0},
            },
        }

    pol = resolve_config(config=_mk_cfg("native")).precision_policy

    def _run_stop_step1(run_dir: Path, compute_backend: str) -> str:
        ad = SyntheticFP64Adapter(pol, compute_backend=compute_backend, include_effective_kernel_policy=False)
        assert not hasattr(ad, "effective_kernel_policy")
        orig_poll = runtime.RuntimeLoopHooks.poll_control
        triggered = {"done": False}

        def _poll_trigger(self: runtime.RuntimeLoopHooks, loop_state: Any) -> str:
            if not triggered["done"] and loop_state.step_index == 1 and self.store.run_dir == run_dir.resolve():
                triggered["done"] = True
                api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(run_dir)}))
                api.stop(Request(operation="stop", inputs={"run_dir": str(run_dir)}))
            return orig_poll(self, loop_state)

        runtime.RuntimeLoopHooks.poll_control = _poll_trigger  # type: ignore[method-assign]
        try:
            rec = api.run(
                Request(operation="run", inputs={"output_dir": str(run_dir)}, config=_mk_cfg(compute_backend)),
                extensions=ext,
                adapter=ad,
            )
        finally:
            runtime.RuntimeLoopHooks.poll_control = orig_poll  # type: ignore[method-assign]
        assert rec.run_status == RunStatus.STOPPED
        st = api.status(Request(operation="status", inputs={"run_dir": str(run_dir)}))
        return str(st.payload["snapshots"][0]["snapshot_id"])

    # 1. Snapshot created under pr2_m1 WITHOUT effective_kernel_policy
    parent_m1 = tmp_path / "parent_m1"
    snap_m1 = _run_stop_step1(parent_m1, "pr2_m1")

    # 1a. Cross-backend resume with native adapter (no EKP) MUST fail with INTEGRITY on model.compute_backend
    ad_nat_no_ekp = SyntheticFP64Adapter(pol, compute_backend="native", include_effective_kernel_policy=False)
    with pytest.raises(HallucinationLabError) as ei_m1_to_nat:
        api.resume(
            Request(
                operation="resume",
                inputs={"run_dir": str(parent_m1), "snapshot_id": snap_m1, "output_dir": str(tmp_path / "child_m1_to_nat")},
            ),
            extensions=ext,
            adapter=ad_nat_no_ekp,
        )
    assert ei_m1_to_nat.value.diagnostic.code == ErrorCode.INTEGRITY
    assert "model.compute_backend" in ei_m1_to_nat.value.diagnostic.message

    # 1b. Matching pr2_m1 adapter (no EKP) MUST resume and complete cleanly
    ad_m1_no_ekp = SyntheticFP64Adapter(pol, compute_backend="pr2_m1", include_effective_kernel_policy=False)
    rec_ok = api.resume(
        Request(
            operation="resume",
            inputs={"run_dir": str(parent_m1), "snapshot_id": snap_m1, "output_dir": str(tmp_path / "child_m1_ok")},
        ),
        extensions=ext,
        adapter=ad_m1_no_ekp,
    )
    assert rec_ok.run_status == RunStatus.COMPLETED

    # 2. Reverse direction: snapshot created under native (no EKP) rejected when resumed with pr2_m1 (no EKP)
    parent_nat = tmp_path / "parent_nat"
    snap_nat = _run_stop_step1(parent_nat, "native")
    with pytest.raises(HallucinationLabError) as ei_nat_to_m1:
        api.resume(
            Request(
                operation="resume",
                inputs={"run_dir": str(parent_nat), "snapshot_id": snap_nat, "output_dir": str(tmp_path / "child_nat_to_m1")},
            ),
            extensions=ext,
            adapter=ad_m1_no_ekp,
        )
    assert ei_nat_to_m1.value.diagnostic.code == ErrorCode.INTEGRITY
    assert "model.compute_backend" in ei_nat_to_m1.value.diagnostic.message
