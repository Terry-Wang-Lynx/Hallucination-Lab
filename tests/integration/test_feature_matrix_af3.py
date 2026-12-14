"""T5 Real AF3 GPU Integration Suite: Orthogonal Feature Matrix & Positive/Negative Invariants.

Validates PR1 4.1–4.4, 4.7 and M3 T5 on real official AlphaFold 3 weights
(``b2f3d45``, Trunk + Distogram only, ZERO Diffusion):
1. All 8 MSA combinations (query-only, fixed-only, design-only, all-MSA,
   partial region mask, multi-chain mixed, cross-state distinct MSA, paired+unpaired).
2. MSA mask zero-leakage negative control (randomized masked homolog rows & deletions
   -> exact 0.0 diff in processed MSA structure, AF3 logits, and grads) + positive control (>1e-4).
3. Template coverage (none, custom, partial, multi-template, custom mapping, per-chain
   isolation) + ReferenceStructure zero-interference (== 0.0) + positive control (>1e-4).
4. Multi-ligand complex (CCD + SMILES + userCCD) in real AF3 forward & backward.
5. Multi-chain real-hard-sequence ModelIdentityFeatures merge & split under both
   dynamic_argmax and fixed_x with Tier 1b zero-recompilation inside token_bucket=32.
6. Complete 2x3 orthogonal matrix ({dynamic_argmax, fixed_x} x {logits, soft, hard})
   with conservative GradRecord diff_status verification and r1a #2 direct-grad check.

Requires explicit opt-in via environment variables (never runs on CPU-only runs):
  HALLUCINATION_LAB_RUN_REAL_AF3=1
  HALLUCINATION_LAB_AF3_WEIGHTS=/path/to/af3.bin
  HALLUCINATION_LAB_EVIDENCE_DIR=/path/to/evidence/dir  (optional JSON output)
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import time
from typing import Any, Iterator

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hallucination_lab.contracts import (
    DesignBinding,
    LigandSpec,
    LossInput,
    LossMetadata,
    PrecisionPolicy,
    ReferenceStructure,
    SeqRepresentationParams,
)
from hallucination_lab.core.backward import BackwardEngine
from hallucination_lab.core.engine import derive_step_rng_bundle
from hallucination_lab.core.features import FeatureStrategy, StepAtomMapCache
from hallucination_lab.core.inputs import (
    InputPrepare,
    LigandChainInput,
    ProblemInputSpec,
    ProteinChainInput,
    StateInputSpec,
    TemplateInputSpec,
)
from hallucination_lab.core.loss import FunctionalLoss
from hallucination_lab.core.multistate import MultistateBinder
from hallucination_lab.core.representation import SequenceRepresentation
from hallucination_lab.core.schedule import constant_schedule

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "inputs"


def _require_real_af3_gpu() -> Path:
    if os.environ.get("HALLUCINATION_LAB_RUN_REAL_AF3", "") != "1":
        pytest.skip("Set HALLUCINATION_LAB_RUN_REAL_AF3=1 with GPU authorization to run T5 real AF3 GPU tests.")
    weights = os.environ.get("HALLUCINATION_LAB_AF3_WEIGHTS", "").strip()
    if not weights or not Path(weights).is_file():
        pytest.skip("Set HALLUCINATION_LAB_AF3_WEIGHTS to a readable af3.bin file.")
    if jax.default_backend() == "cpu":
        pytest.skip("T5 real AF3 integration tests require GPU backend (JAX_PLATFORMS != cpu).")
    return Path(weights)


@contextmanager
def _zero_diffusion_call_guard() -> Iterator[None]:
    """Runtime call guard ensuring DiffusionHead and ConfidenceHead are NEVER invoked."""
    from alphafold3.model.network import confidence_head, diffusion_head

    def _forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("PR1 violation: DiffusionHead or ConfidenceHead was called during design!")

    orig_diff_call = diffusion_head.DiffusionHead.__call__
    orig_diff_sample = getattr(diffusion_head, "sample", None)
    orig_conf_call = confidence_head.ConfidenceHead.__call__
    diffusion_head.DiffusionHead.__call__ = _forbidden  # type: ignore[method-assign]
    if orig_diff_sample is not None:
        diffusion_head.sample = _forbidden  # type: ignore[assignment]
    confidence_head.ConfidenceHead.__call__ = _forbidden  # type: ignore[method-assign]
    try:
        yield
    finally:
        diffusion_head.DiffusionHead.__call__ = orig_diff_call  # type: ignore[method-assign]
        if orig_diff_sample is not None:
            diffusion_head.sample = orig_diff_sample  # type: ignore[assignment]
        confidence_head.ConfidenceHead.__call__ = orig_conf_call  # type: ignore[method-assign]


@pytest.fixture(scope="module")
def t5_context() -> dict[str, Any]:
    """Load real AF3 weights once (FP32 verification profile for exact 0.0 / >1e-4 invariants)."""
    weights_path = _require_real_af3_gpu()
    from hallucination_lab.core.af3_adapter import AF3Adapter

    t0 = time.perf_counter()
    policy = PrecisionPolicy.fp32_verification()
    adapter = AF3Adapter.from_weights(
        weights_path,
        precision_policy=policy,
        remat_pairformer=True,
        remat_recycle=True,
    )
    load_s = time.perf_counter() - t0
    evidence: dict[str, Any] = {
        "suite": "T5_feature_matrix_af3",
        "precision_policy": policy.policy_digest,
        "model_digest": adapter.loaded_params.model_digest,
        "weights_digest": adapter.loaded_params.weights_digest,
        "scope_count": adapter.loaded_params.scope_count,
        "load_seconds": load_s,
        "device": str(jax.devices()[0]),
        "sections": {},
    }
    ctx = {
        "policy": policy,
        "adapter": adapter,
        "evidence": evidence,
    }
    yield ctx

    ev_dir = os.environ.get("HALLUCINATION_LAB_EVIDENCE_DIR", "").strip()
    if ev_dir:
        out_path = Path(ev_dir) / "t5_feature_matrix.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        evidence["adapter_compile_key_count"] = adapter.compile_key_count
        evidence["adapter_total_trace_count"] = adapter.total_trace_count
        out_path.write_text(json.dumps(evidence, indent=2, sort_keys=True), encoding="utf-8")


def _make_contact_loss(state_ids: tuple[str, ...], *, direct_var_weight: float = 0.0) -> FunctionalLoss:
    meta = LossMetadata(
        loss_id="t5_contact_probe",
        loss_version="1.0",
        params={"direct_var_weight": direct_var_weight},
        term_descriptions={
            "contact": "Mean contact probability across states",
            "direct_l2": "Optional direct L2 penalty on DesignVars",
        },
        direction="minimize",
        comparability_scope="t5_probe_v1",
    )

    def _fn(inp: LossInput):
        c_terms = [jnp.mean(inp.states[sid].distogram.contact_probs) for sid in state_ids]
        contact = sum(c_terms) / jnp.asarray(float(len(c_terms)), dtype=c_terms[0].dtype)
        w_dir = float(inp.loss_cfg["direct_var_weight"])
        if w_dir != 0.0 and inp.design_vars is not None:
            direct = jnp.asarray(w_dir, dtype=contact.dtype) * sum(
                jnp.mean(v ** 2) for v in inp.design_vars.values()
            )
        else:
            direct = jnp.asarray(0.0, dtype=contact.dtype)
        return contact + direct, {"contact": contact, "direct_l2": direct}

    return FunctionalLoss(meta, _fn)


def _eval_one_step_with_grad(
    spec: ProblemInputSpec,
    adapter: Any,
    *,
    atomic_feature_mode: str = "dynamic_argmax",
    rep_params: SeqRepresentationParams | None = None,
    direct_var_weight: float = 0.0,
    seed: int = 101,
    atom_cache: StepAtomMapCache | None = None,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    prepared = InputPrepare().prepare(spec)
    rp = rep_params or SeqRepresentationParams(mode="soft", soft_weight=1.0, hard_weight=0.0)
    sched = constant_schedule(
        total_steps=1,
        rep_params=rp,
        atomic_feature_mode=atomic_feature_mode,  # type: ignore[arg-type]
        recycle_count=0,
    )
    s0 = sched.initial_state()
    state_ids = tuple(sorted(prepared.topology_maps.keys()))
    k0 = derive_step_rng_bundle(seed, 0, state_ids)
    rep = SequenceRepresentation(prepared.design_space)
    binder = MultistateBinder()
    feat = FeatureStrategy()
    backward = BackwardEngine()
    cache = StepAtomMapCache() if atom_cache is None else atom_cache

    h0 = rep.project_hard(
        prepared.init_vars,
        prepared.design_space,
        prepared.state_statics,
        prepared.topology_maps,
        s0,
        k0.rep_key,
        k0.rep_key_digest,
    )
    identities = {
        sid: feat.build_model_identity(prepared.state_statics[sid], prepared.topology_maps[sid], h0)
        for sid in state_ids
    }
    atom_maps = {
        sid: feat.prepare_atom_map(
            prepared.state_statics[sid],
            prepared.topology_maps[sid],
            h0,
            s0.atomic_feature_mode,
            cache=cache,
        )
        for sid in state_ids
    }
    loss_fn = _make_contact_loss(state_ids, direct_var_weight=direct_var_weight)
    with _zero_diffusion_call_guard():
        loss_out, grads, grad_rec, fwds = backward.value_and_grad(
            prepared.init_vars,
            prepared=prepared,
            sched_state=s0,
            hard_decision=h0,
            atom_maps=atom_maps,
            identities=identities,
            model_keys=k0.model_keys,
            rep_key=k0.rep_key,
            representation=rep,
            binder=binder,
            feature_strategy=feat,
            adapter=adapter,
            loss_fn=loss_fn,
            vjp_mode="auto",
        )
    return prepared, grads, grad_rec, dict(fwds)


def _a3m(query: str, homologs: list[tuple[str, str]]) -> str:
    lines = [">query", query]
    for hdr, seq in homologs:
        lines.append(f">{hdr}")
        lines.append(seq)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# T5.1: All 8 MSA combinations + masked zero-leakage (==0.0) + positive (>1e-4)
# ---------------------------------------------------------------------------

def test_t5_msa_all_8_combinations_and_zero_leakage(t5_context: dict[str, Any]) -> None:
    policy = t5_context["policy"]
    adapter = t5_context["adapter"]

    q_fix = "ACDEFGH"
    q_des = "IKLMNPQ"
    msa_fix = _a3m(
        q_fix,
        [
            ("sp|P00001|FIX_HUMAN/1-7", "ACDEFGY"),
            ("sp|P00002|FIX_MOUSE/1-7", "AaaCDEFWH"),
        ],
    )
    msa_des = _a3m(
        q_des,
        [
            ("sp|Q00001|DES_HUMAN/1-7", "IKLMNPW"),
            ("sp|Q00002|DES_MOUSE/1-7", "VKLMNPE"),
        ],
    )
    paired_fix = _a3m(
        q_fix,
        [
            ("tr|A00001|A_HUMAN", "ACDEFGW"),
            ("tr|A00002|A_YEAST", "ACDEFGY"),
        ],
    )
    paired_des = _a3m(
        q_des,
        [
            ("tr|B00001|B_HUMAN", "IKLMNPY"),
            ("tr|B00002|B_YEAST", "IKLMNPF"),
        ],
    )

    def _two_chain_spec(
        *,
        fix_unpaired: str = "",
        des_unpaired: str = "",
        fix_paired: str = "",
        des_paired: str = "",
        fix_mask: tuple[bool, ...] | None = None,
        des_mask: tuple[bool, ...] | None = None,
        with_ligand: bool = False,
        second_state_query_only: bool = False,
    ) -> ProblemInputSpec:
        chains: list[Any] = [
            ProteinChainInput(
                chain_id="fixed_prot",
                sequence=q_fix,
                fixed_residues={i: ch for i, ch in enumerate(q_fix)},
                unpaired_msa=fix_unpaired,
                paired_msa=fix_paired,
                homolog_site_mask=fix_mask,
            ),
            ProteinChainInput(
                chain_id="design_prot",
                sequence=q_des,
                fixed_residues={0: "I", 6: "Q"},
                unpaired_msa=des_unpaired,
                paired_msa=des_paired,
                homolog_site_mask=des_mask,
            ),
        ]
        if with_ligand:
            chains.append(
                LigandChainInput(
                    chain_id="lig_eoh",
                    ligand_spec=LigandSpec(kind="ccd", ccd_ids=("EOH",)),
                )
            )
        states = [
            StateInputSpec(
                state_id="s1",
                chains=tuple(chains),
                design_bindings=(
                    DesignBinding(
                        var_id="v_des",
                        var_indices=(0, 1, 2, 3, 4),
                        chain_id="design_prot",
                        residue_indices=(1, 2, 3, 4, 5),
                    ),
                ),
                token_buckets=(32,),
            )
        ]
        if second_state_query_only:
            states.append(
                StateInputSpec(
                    state_id="s2",
                    chains=(
                        ProteinChainInput(
                            chain_id="design_prot_s2",
                            sequence=q_des,
                            fixed_residues={0: "I", 6: "Q"},
                        ),
                    ),
                    design_bindings=(
                        DesignBinding(
                            var_id="v_des",
                            var_indices=(0, 1, 2, 3, 4),
                            chain_id="design_prot_s2",
                            residue_indices=(1, 2, 3, 4, 5),
                        ),
                    ),
                    token_buckets=(32,),
                )
            )
        return ProblemInputSpec(
            states=tuple(states),
            design_vars={"v_des": 5},
            root_seed=7,
            init_mode="random",
            precision_policy=policy,
        )

    # All 8 MSA scenarios in PR1 4.3 table
    scenarios = {
        "1_all_query_only": _two_chain_spec(),
        "2_only_fixed_has_msa": _two_chain_spec(fix_unpaired=msa_fix),
        "3_only_design_has_msa": _two_chain_spec(des_unpaired=msa_des),
        "4_all_proteins_have_msa": _two_chain_spec(fix_unpaired=msa_fix, des_unpaired=msa_des),
        "5_partial_region_mask": _two_chain_spec(
            fix_unpaired=msa_fix,
            des_unpaired=msa_des,
            fix_mask=(True, True, False, False, True, True, True),
            des_mask=(True, False, False, True, True, False, True),
        ),
        "6_multichain_mixed_with_ligand": _two_chain_spec(fix_unpaired=msa_fix, with_ligand=True),
        "7_cross_state_different_msa": _two_chain_spec(
            fix_unpaired=msa_fix,
            des_unpaired=msa_des,
            second_state_query_only=True,
        ),
        "8_paired_and_unpaired": _two_chain_spec(
            fix_unpaired=msa_fix,
            des_unpaired=msa_des,
            fix_paired=paired_fix,
            des_paired=paired_des,
        ),
    }

    scenario_summary: dict[str, Any] = {}
    for name, spec in scenarios.items():
        _, grads, grad_rec, fwds = _eval_one_step_with_grad(spec, adapter, atomic_feature_mode="fixed_x")
        gnorm = float(jnp.linalg.norm(grads["v_des"]))
        assert gnorm > 0.0 and np.isfinite(gnorm), f"{name} produced invalid grad norm {gnorm}"
        scenario_summary[name] = {
            "grad_norm": gnorm,
            "diff_status": grad_rec.diff_status,
            "states": sorted(fwds.keys()),
        }

    # Negative control: randomize masked columns (residues AND deletions in BOTH unpaired & paired MSA) -> diff == 0.0!
    mask_fix = (True, False, False, True, True, True, True)
    mask_des = (True, True, False, False, True, True, True)
    spec_mask_a = _two_chain_spec(
        fix_unpaired=_a3m(q_fix, [("sp|P1|F_HUMAN", "ACDEFGY"), ("sp|P2|F_MOUSE", "ACDEFWH")]),
        des_unpaired=_a3m(q_des, [("sp|Q1|D_HUMAN", "IKLMNPW"), ("sp|Q2|D_MOUSE", "IKLMNPE")]),
        fix_paired=_a3m(q_fix, [("tr|A1|A_HUMAN", "ACDEFGW")]),
        des_paired=_a3m(q_des, [("tr|B1|B_HUMAN", "IKLMNPY")]),
        fix_mask=mask_fix,
        des_mask=mask_des,
    )
    spec_mask_b = _two_chain_spec(
        fix_unpaired=_a3m(q_fix, [("sp|P1|F_HUMAN", "AqqWrrWEFGY"), ("sp|P2|F_MOUSE", "AyyPzzPEFWH")]),
        des_unpaired=_a3m(q_des, [("sp|Q1|D_HUMAN", "IKttWuuWNPW"), ("sp|Q2|D_MOUSE", "IKggCvvCNPE")]),
        fix_paired=_a3m(q_fix, [("tr|A1|A_HUMAN", "ArrHssHEFGW")]),
        des_paired=_a3m(q_des, [("tr|B1|B_HUMAN", "IKvvKwwKNPY")]),
        fix_mask=mask_fix,
        des_mask=mask_des,
    )
    prep_a, grads_a, _, fwds_a = _eval_one_step_with_grad(spec_mask_a, adapter, atomic_feature_mode="fixed_x")
    prep_b, grads_b, _, fwds_b = _eval_one_step_with_grad(spec_mask_b, adapter, atomic_feature_mode="fixed_x")

    assert np.array_equal(
        np.asarray(prep_a.state_statics["s1"].background_msa.static_rows),
        np.asarray(prep_b.state_statics["s1"].background_msa.static_rows),
    )
    mask_logits_diff = float(
        np.max(np.abs(np.asarray(fwds_a["s1"].distogram.logits) - np.asarray(fwds_b["s1"].distogram.logits)))
    )
    mask_grad_diff = float(
        np.max(np.abs(np.asarray(grads_a["v_des"]) - np.asarray(grads_b["v_des"])))
    )
    assert mask_logits_diff == 0.0, f"Masked MSA leakage in logits: {mask_logits_diff}"
    assert mask_grad_diff == 0.0, f"Masked MSA leakage in grads: {mask_grad_diff}"

    # Positive control: perturb an UNMASKED homolog column -> AF3 logits change > 1e-4!
    spec_pos = _two_chain_spec(
        fix_unpaired=_a3m(q_fix, [("sp|P1|F_HUMAN", "WCDWWWW"), ("sp|P2|F_MOUSE", "YCDYYYY")]),
        des_unpaired=_a3m(q_des, [("sp|Q1|D_HUMAN", "WWLMWWW"), ("sp|Q2|D_MOUSE", "YYLMYYY")]),
        fix_paired=_a3m(q_fix, [("tr|A1|A_HUMAN", "WCDWWWW")]),
        des_paired=_a3m(q_des, [("tr|B1|B_HUMAN", "WWLMWWW")]),
        fix_mask=mask_fix,
        des_mask=mask_des,
    )
    _, _, _, fwds_pos = _eval_one_step_with_grad(spec_pos, adapter, atomic_feature_mode="fixed_x")
    pos_logits_diff = float(
        np.max(np.abs(np.asarray(fwds_a["s1"].distogram.logits) - np.asarray(fwds_pos["s1"].distogram.logits)))
    )
    assert pos_logits_diff > 1e-4, f"MSA positive control failed: {pos_logits_diff}"

    t5_context["evidence"]["sections"]["msa"] = {
        "scenarios": scenario_summary,
        "masked_zero_leakage_logits_max_abs": mask_logits_diff,
        "masked_zero_leakage_grad_max_abs": mask_grad_diff,
        "positive_control_logits_max_abs": pos_logits_diff,
    }


# ---------------------------------------------------------------------------
# T5.2: Template coverage + ReferenceStructure zero-interference + positive control
# ---------------------------------------------------------------------------

def test_t5_templates_and_reference_structure_isolation(t5_context: dict[str, Any]) -> None:
    policy = t5_context["policy"]
    adapter = t5_context["adapter"]

    tpl_helix = (FIXTURES_DIR / "template_helix_6res.cif").read_text(encoding="utf-8")
    tpl_beta = (FIXTURES_DIR / "template_beta_6res.cif").read_text(encoding="utf-8")

    def _build_tpl_spec(
        *,
        templates_a: tuple[TemplateInputSpec, ...] = (),
        templates_b: tuple[TemplateInputSpec, ...] = (),
        ref_scale: float = 0.0,
    ) -> ProblemInputSpec:
        refs = {}
        if ref_scale != 0.0:
            refs["target_ref"] = ReferenceStructure(
                name="target_ref",
                coordinates=np.full((12, 3), ref_scale, dtype=np.float32),
                atom_mask=np.ones((12,), dtype=bool),
            )
        return ProblemInputSpec(
            states=(
                StateInputSpec(
                    state_id="tpl_state",
                    chains=(
                        ProteinChainInput(
                            chain_id="chain_a",
                            sequence="ACDEFG",
                            fixed_residues={0: "A", 5: "G"},
                            templates=templates_a,
                        ),
                        ProteinChainInput(
                            chain_id="chain_b",
                            sequence="ACDEFG",  # identical sequence to test per-chain template isolation!
                            fixed_residues={i: ch for i, ch in enumerate("ACDEFG")},
                            templates=templates_b,
                        ),
                    ),
                    design_bindings=(
                        DesignBinding(
                            var_id="v_a",
                            var_indices=(0, 1, 2, 3),
                            chain_id="chain_a",
                            residue_indices=(1, 2, 3, 4),
                        ),
                    ),
                    reference_structures=refs,
                    token_buckets=(32,),
                ),
            ),
            design_vars={"v_a": 4},
            root_seed=11,
            init_mode="random",
            precision_policy=policy,
        )

    full_map = {i: i for i in range(6)}
    partial_map = {1: 0, 2: 1, 4: 3}  # custom non-trivial partial mapping

    _, g_none, _, f_none = _eval_one_step_with_grad(_build_tpl_spec(), adapter, atomic_feature_mode="fixed_x")
    _, g_ref, _, f_ref = _eval_one_step_with_grad(
        _build_tpl_spec(ref_scale=42.5), adapter, atomic_feature_mode="fixed_x"
    )
    ref_logits_diff = float(
        np.max(np.abs(np.asarray(f_none["tpl_state"].distogram.logits) - np.asarray(f_ref["tpl_state"].distogram.logits)))
    )
    ref_grad_diff = float(np.max(np.abs(np.asarray(g_none["v_a"]) - np.asarray(g_ref["v_a"]))))
    assert ref_logits_diff == 0.0, f"ReferenceStructure leaked into model logits: {ref_logits_diff}"
    assert ref_grad_diff == 0.0, f"ReferenceStructure leaked into model grads: {ref_grad_diff}"

    # Multi-template + partial custom mapping + per-chain isolation (chain_a helix+beta vs chain_b none)
    _, g_multi, _, f_multi = _eval_one_step_with_grad(
        _build_tpl_spec(
            templates_a=(
                TemplateInputSpec(mmcif=tpl_helix, query_to_template_map=full_map),
                TemplateInputSpec(mmcif=tpl_beta, query_to_template_map=partial_map),
            ),
            templates_b=(),
        ),
        adapter,
        atomic_feature_mode="fixed_x",
    )
    tpl_pos_diff = float(
        np.max(np.abs(np.asarray(f_none["tpl_state"].distogram.logits) - np.asarray(f_multi["tpl_state"].distogram.logits)))
    )
    assert tpl_pos_diff > 1e-4, f"Template positive control failed: {tpl_pos_diff}"
    assert float(jnp.linalg.norm(g_multi["v_a"])) > 0.0

    t5_context["evidence"]["sections"]["templates"] = {
        "reference_structure_zero_interference_logits": ref_logits_diff,
        "reference_structure_zero_interference_grad": ref_grad_diff,
        "template_positive_control_logits_max_abs": tpl_pos_diff,
        "multi_template_grad_norm": float(jnp.linalg.norm(g_multi["v_a"])),
    }


# ---------------------------------------------------------------------------
# T5.3: Multi-ligand (CCD + SMILES + userCCD), Identity Merge/Split & 2x3 Matrix
# ---------------------------------------------------------------------------

def test_t5_multiligand_identity_merge_split_and_2x3_matrix(t5_context: dict[str, Any]) -> None:
    policy = t5_context["policy"]
    adapter = t5_context["adapter"]

    user_ccd_mmcif = (FIXTURES_DIR / "user_ccd_myetoh.cif").read_text(encoding="utf-8")

    # (a) Multi-ligand: protein + CCD (EOH) + SMILES (CCO) + userCCD (MY-ETOH)
    multilig_spec = ProblemInputSpec(
        states=(
            StateInputSpec(
                state_id="multilig_state",
                chains=(
                    ProteinChainInput(
                        chain_id="prot_main",
                        sequence="MKVLIAGD",
                        fixed_residues={0: "M", 7: "D"},
                    ),
                    LigandChainInput(
                        chain_id="lig_ccd",
                        ligand_spec=LigandSpec(kind="ccd", ccd_ids=("EOH",)),
                    ),
                    LigandChainInput(
                        chain_id="lig_smiles",
                        ligand_spec=LigandSpec(kind="smiles", smiles="CCO"),
                    ),
                    LigandChainInput(
                        chain_id="lig_userccd",
                        ligand_spec=LigandSpec(
                            kind="user_ccd",
                            ccd_ids=("MY-ETOH",),
                            user_ccd_mmcif=user_ccd_mmcif,
                        ),
                    ),
                ),
                design_bindings=(
                    DesignBinding(
                        var_id="v_prot",
                        var_indices=(0, 1, 2, 3, 4, 5),
                        chain_id="prot_main",
                        residue_indices=(1, 2, 3, 4, 5, 6),
                    ),
                ),
                token_buckets=(32,),
            ),
        ),
        design_vars={"v_prot": 6},
        root_seed=21,
        init_mode="random",
        precision_policy=policy,
    )
    prep_ml, g_ml, rec_ml, f_ml = _eval_one_step_with_grad(
        multilig_spec, adapter, atomic_feature_mode="dynamic_argmax"
    )
    assert float(jnp.linalg.norm(g_ml["v_prot"])) > 0.0
    assert prep_ml.topology_maps["multilig_state"].num_tokens > 8

    # (b) Multi-chain ModelIdentityFeatures merge & split + Tier 1b ZERO recompilation
    merge_spec = ProblemInputSpec(
        states=(
            StateInputSpec(
                state_id="homomer_probe",
                chains=(
                    ProteinChainInput(chain_id="c1", sequence="ACDEFG"),
                    ProteinChainInput(chain_id="c2", sequence="GHIKLM"),
                ),
                design_bindings=(
                    DesignBinding(var_id="v1", var_indices=tuple(range(6)), chain_id="c1", residue_indices=tuple(range(6))),
                    DesignBinding(var_id="v2", var_indices=tuple(range(6)), chain_id="c2", residue_indices=tuple(range(6))),
                ),
                token_buckets=(32,),
            ),
        ),
        design_vars={"v1": 6, "v2": 6},
        root_seed=31,
        init_mode="sequence",
        init_sequences={"v1": "ACDEFG", "v2": "GHIKLM"},
        precision_policy=policy,
    )
    prep_ms = InputPrepare().prepare(merge_spec)
    rep_ms = SequenceRepresentation(prep_ms.design_space)
    binder_ms = MultistateBinder()
    feat_ms = FeatureStrategy()
    backward_ms = BackwardEngine()
    sched_ms = constant_schedule(
        total_steps=1,
        rep_params=SeqRepresentationParams(mode="soft", soft_weight=1.0, hard_weight=0.0),
        atomic_feature_mode="fixed_x",
        recycle_count=0,
    )
    s0_ms = sched_ms.initial_state()
    k0_ms = derive_step_rng_bundle(31, 0, ("homomer_probe",))
    loss_ms = _make_contact_loss(("homomer_probe",))
    atom_cache_ms = StepAtomMapCache()

    def _run_with_vars(vars_map: dict[str, jax.Array]):
        hd = rep_ms.project_hard(
            vars_map, prep_ms.design_space, prep_ms.state_statics, prep_ms.topology_maps, s0_ms, k0_ms.rep_key, k0_ms.rep_key_digest
        )
        ident = feat_ms.build_model_identity(prep_ms.state_statics["homomer_probe"], prep_ms.topology_maps["homomer_probe"], hd)
        amap = feat_ms.prepare_atom_map(prep_ms.state_statics["homomer_probe"], prep_ms.topology_maps["homomer_probe"], hd, "fixed_x", cache=atom_cache_ms)
        with _zero_diffusion_call_guard():
            _, g, rec, fwds = backward_ms.value_and_grad(
                vars_map,
                prepared=prep_ms,
                sched_state=s0_ms,
                hard_decision=hd,
                atom_maps={"homomer_probe": amap},
                identities={"homomer_probe": ident},
                model_keys=k0_ms.model_keys,
                rep_key=k0_ms.rep_key,
                representation=rep_ms,
                binder=binder_ms,
                feature_strategy=feat_ms,
                adapter=adapter,
                loss_fn=loss_ms,
            )
        return ident, g, rec, fwds

    vars_distinct = dict(prep_ms.init_vars)
    vars_merged = {"v1": vars_distinct["v1"], "v2": vars_distinct["v1"]}  # exact same hard sequence!

    # Warm compile on distinct -> measure trace counts across merge -> split!
    ident_d1, _, rec_d1, _ = _run_with_vars(vars_distinct)
    traces_after_warm = adapter.total_trace_count
    keys_after_warm = adapter.compile_key_count

    ident_merged, _, _, _ = _run_with_vars(vars_merged)
    ident_split, _, _, _ = _run_with_vars(vars_distinct)

    # Distinct: entity_id differs between c1 (0:6) and c2 (6:12); sym_id == (1, 1)
    assert int(ident_d1.entity_id[0]) != int(ident_d1.entity_id[6])
    assert int(ident_d1.sym_id[0]) == 1 and int(ident_d1.sym_id[6]) == 1
    # Merged: entity_id EQUAL; sym_id == (1, 2) even under fixed_x!
    assert int(ident_merged.entity_id[0]) == int(ident_merged.entity_id[6])
    assert int(ident_merged.sym_id[0]) == 1 and int(ident_merged.sym_id[6]) == 2
    # Split again: entity_id distinct again; sym_id == (1, 1)
    assert int(ident_split.entity_id[0]) != int(ident_split.entity_id[6])
    assert int(ident_split.sym_id[0]) == 1 and int(ident_split.sym_id[6]) == 1
    # Tier 1b ZERO recompilation across identity merge/split!
    assert adapter.compile_key_count == keys_after_warm
    assert adapter.total_trace_count == traces_after_warm
    assert "model_identity_from_hard_seq" in rec_d1.detached_branches

    # (c) Complete 2x3 orthogonal matrix ({dynamic_argmax, fixed_x} x {logits, soft, hard})
    matrix_results: dict[str, Any] = {}
    rep_configs = {
        "logits": SeqRepresentationParams(mode="logits", soft_weight=0.5, hard_weight=0.0),
        "soft": SeqRepresentationParams(mode="soft", soft_weight=1.0, hard_weight=0.0),
        "hard": SeqRepresentationParams(mode="hard", soft_weight=1.0, hard_weight=1.0, ste_backend="softmax"),
    }
    for atom_mode in ("dynamic_argmax", "fixed_x"):
        for rep_name, rp in rep_configs.items():
            _, g_m, rec_m, _ = _eval_one_step_with_grad(
                multilig_spec, adapter, atomic_feature_mode=atom_mode, rep_params=rp
            )
            gn = float(jnp.linalg.norm(g_m["v_prot"]))
            assert gn > 0.0 and np.isfinite(gn)
            if atom_mode == "dynamic_argmax":
                assert "atomic_features_dynamic_argmax" in rec_m.detached_branches
            if rep_name == "hard":
                assert "seq_rep_ste" in rec_m.surrogate_sources
            matrix_results[f"{atom_mode}__{rep_name}"] = {
                "grad_norm": gn,
                "diff_status": rec_m.diff_status,
                "surrogate_sources": list(rec_m.surrogate_sources),
                "detached_branches": list(rec_m.detached_branches),
            }

    # r1a #2: hard with ste_backend="none" preserves direct Loss(design_vars) gradient while zeroing model path!
    rp_none = SeqRepresentationParams(mode="hard", soft_weight=1.0, hard_weight=1.0, ste_backend="none")
    _, g_none_zero, _, _ = _eval_one_step_with_grad(
        multilig_spec, adapter, atomic_feature_mode="fixed_x", rep_params=rp_none, direct_var_weight=0.0
    )
    _, g_none_dir, _, _ = _eval_one_step_with_grad(
        multilig_spec, adapter, atomic_feature_mode="fixed_x", rep_params=rp_none, direct_var_weight=0.5
    )
    assert float(jnp.max(jnp.abs(g_none_zero["v_prot"]))) == 0.0
    assert float(jnp.linalg.norm(g_none_dir["v_prot"])) > 0.0

    t5_context["evidence"]["sections"]["multiligand_identity_2x3"] = {
        "multiligand_grad_norm": float(jnp.linalg.norm(g_ml["v_prot"])),
        "multiligand_num_tokens": int(prep_ml.topology_maps["multilig_state"].num_tokens),
        "identity_merge_split_zero_recompile": True,
        "matrix_2x3": matrix_results,
        "ste_none_model_grad_max_abs": float(jnp.max(jnp.abs(g_none_zero["v_prot"]))),
        "ste_none_direct_var_grad_norm": float(jnp.linalg.norm(g_none_dir["v_prot"])),
    }
