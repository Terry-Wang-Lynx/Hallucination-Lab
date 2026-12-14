"""M3 Reference Runnable Example: check_problem -> score_candidate -> run_in_memory.

Demonstrates the complete PR1 core hallucination pipeline without modifying any
core module:
- Real ``InputPrepare`` (protein + given CCD ligand, fixed + editable region)
- Real ``FeatureStrategy`` (selectable ``dynamic_argmax`` or ``fixed_x``)
- Real ``SequenceRepresentation``, ``MultistateBinder``, ``BackwardEngine``,
  ``PhasedSchedule`` (logits -> soft -> hard), ``AdamOptimizer``, and ``ResultTracker``
- Custom user ``LossProtocol`` (strictly pure-hard compatible for ``EvalProtocol``)

Usage:
  # Real AlphaFold 3 Trunk+Distogram run (requires user-supplied af3.bin & GPU):
  python examples/m3_reference_run.py --weights /path/to/af3.bin --atomic-mode dynamic_argmax --steps 6

  # Offline CPU contract walkthrough (uses an explicit toy adapter; NOT real AF3):
  JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" python examples/m3_reference_run.py --cpu-contract-demo
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from hallucination_lab.api import (
    build_candidate_from_var_seqs,
    check_problem,
    run_in_memory,
    score_candidate,
)
from hallucination_lab.config import RunConfig
from hallucination_lab.contracts import (
    DesignBinding,
    DistogramOutput,
    LigandSpec,
    LossInput,
    LossMetadata,
    PrecisionPolicy,
    StateForwardOutput,
)
from hallucination_lab.core.inputs import (
    LigandChainInput,
    ProblemInputSpec,
    ProteinChainInput,
    StateInputSpec,
)
from hallucination_lab.core.loss import FunctionalLoss
from hallucination_lab.core.optimizer import AdamOptimizer
from hallucination_lab.core.schedule import ParamCurve, PhasedSchedule, SchedulePhaseSpec


def build_reference_problem(precision_policy: PrecisionPolicy, seed: int) -> ProblemInputSpec:
    """Build a compact protein + ethanol (CCD EOH) pocket-redesign example problem."""
    return ProblemInputSpec(
        states=(
            StateInputSpec(
                state_id="holo_example",
                chains=(
                    ProteinChainInput(
                        chain_id="pocket_chain",
                        sequence="MKVLIAGDSEKT",
                        fixed_residues={0: "M", 1: "K", 10: "K", 11: "T"},
                    ),
                    LigandChainInput(
                        chain_id="lig_eoh",
                        ligand_spec=LigandSpec(kind="ccd", ccd_ids=("EOH",)),
                    ),
                ),
                design_bindings=(
                    DesignBinding(
                        var_id="pocket_core",
                        var_indices=(0, 1, 2, 3, 4, 5, 6, 7),
                        chain_id="pocket_chain",
                        residue_indices=(2, 3, 4, 5, 6, 7, 8, 9),
                    ),
                ),
                token_buckets=(32,),
            ),
        ),
        design_vars={"pocket_core": 8},
        root_seed=seed,
        init_mode="random",
        precision_policy=precision_policy,
    )


def build_contact_loss() -> FunctionalLoss:
    """User-defined protein-ligand distogram contact objective (pure-hard compatible)."""
    meta = LossMetadata(
        loss_id="example_protein_ligand_contact",
        loss_version="1.0",
        params={"target_contact": 0.5},
        term_descriptions={
            "neg_pl_contact": "Negative mean protein-ligand contact probability",
        },
        direction="minimize",
        comparability_scope="example_pl_contact_v1",
    )

    def _compute(loss_input: LossInput):
        view = loss_input.states["holo_example"]
        cprobs = view.distogram.contact_probs
        prot_mask = jnp.asarray(view.masks.protein_token_mask, dtype=jnp.bool_)
        lig_mask = jnp.asarray(view.masks.ligand_token_mask, dtype=jnp.bool_)
        pl_mask = (prot_mask[:, None] & lig_mask[None, :]).astype(cprobs.dtype)
        denom = jnp.maximum(jnp.sum(pl_mask), jnp.asarray(1.0, dtype=cprobs.dtype))
        mean_contact = jnp.sum(cprobs * pl_mask) / denom
        neg_contact = -mean_contact
        return neg_contact, {"neg_pl_contact": neg_contact}

    return FunctionalLoss(meta, _compute)


def build_schedule(
    total_steps: int,
    atomic_feature_mode: str,
    recycles: int,
) -> PhasedSchedule:
    """3-stage logits -> soft -> hard schedule on closed interval [0, total_steps]."""
    s1 = max(1, total_steps // 3)
    s2 = max(1, total_steps // 3)
    s3 = max(1, total_steps - s1 - s2)
    return PhasedSchedule(
        phases=(
            SchedulePhaseSpec(
                phase_id="stage1_logits_to_soft",
                steps=s1,
                atomic_feature_mode=atomic_feature_mode,  # type: ignore[arg-type]
                recycle_count=recycles,
                soft_weight=ParamCurve(start=0.0, end=0.8, curve="linear"),
                hard_weight=0.0,
                temperature=1.0,
                learning_rate=0.2,
            ),
            SchedulePhaseSpec(
                phase_id="stage2_soft_anneal",
                steps=s2,
                atomic_feature_mode=atomic_feature_mode,  # type: ignore[arg-type]
                recycle_count=recycles,
                soft_weight=1.0,
                hard_weight=0.0,
                temperature=ParamCurve(start=1.0, end=0.1, curve="quadratic_decay"),
                learning_rate=0.15,
            ),
            SchedulePhaseSpec(
                phase_id="stage3_hard_ste",
                steps=s3,
                atomic_feature_mode=atomic_feature_mode,  # type: ignore[arg-type]
                recycle_count=recycles,
                soft_weight=1.0,
                hard_weight=1.0,
                temperature=0.1,
                ste_backend="softmax",
                learning_rate=0.1,
            ),
        )
    )


class _CpuContractDemoAdapter:
    """Minimal differentiable toy adapter ONLY for --cpu-contract-demo (NOT real AF3)."""

    adapter_digest = "cpu_contract_demo_toy_adapter_v1"

    def __init__(
        self,
        precision_policy: PrecisionPolicy | None = None,
        *,
        num_msa: int = 1024,
    ) -> None:
        self.precision_policy = precision_policy or PrecisionPolicy.fp32_verification()
        self.num_msa = int(num_msa)
        self.remat_pairformer = False
        self.remat_recycle = False
        rng = np.random.default_rng(17)
        self._w = rng.normal(0.0, 0.25, size=(31, 64))

    def forward(
        self,
        feats_s,
        atom_map_s,
        identity_s,
        recycles: int,
        rng_key: Any,
        *,
        recycle_grad_mode: str = "full",
        return_aux_embeddings: bool = False,
    ) -> StateForwardOutput:
        t_s = feats_s.num_tokens
        dtype = jnp.asarray(feats_s.aatype_feat).dtype
        aa_t = jnp.asarray(feats_s.aatype_feat, dtype=dtype)[:t_s]
        prof_t = jnp.asarray(feats_s.profile, dtype=dtype)[:t_s]
        w = jnp.asarray(self._w, dtype=dtype)
        proj = (aa_t + 0.5 * prof_t) @ w
        half = proj[:, None, :] + 0.5 * proj[None, :, :]
        logits = half + jnp.swapaxes(half, 0, 1)
        probs = jax.nn.softmax(logits, axis=-1)
        contact_probs = jnp.sum(probs[..., :19], axis=-1)
        dgram = DistogramOutput(
            logits=logits,
            probs=probs,
            bin_edges=jnp.linspace(2.3125, 21.6875, 63, dtype=dtype),
            contact_probs=contact_probs,
            pair_valid_mask=jnp.ones((t_s, t_s), dtype=jnp.bool_),
            topology_digest=feats_s.topology_digest,
            atom_map_digest=atom_map_s.atom_map_digest,
            identity_digest=identity_s.identity_digest,
        )
        aux_out: dict[str, Any] = {}
        if return_aux_embeddings:
            aux_out["single"] = proj
            aux_out["pair"] = half
        return StateForwardOutput(
            state_id=feats_s.state_id,
            distogram=dgram,
            aux_outputs=aux_out,
            recycle_count=recycles,
            recycle_grad_mode=recycle_grad_mode,  # type: ignore[arg-type]
            model_digest=self.adapter_digest,
            weights_digest="cpu_contract_demo_no_af3_weights",
            topology_digest=feats_s.topology_digest,
            atom_map_digest=atom_map_s.atom_map_digest,
            identity_digest=identity_s.identity_digest,
            precision_policy_digest=self.precision_policy.policy_digest,
            finite_ok=jnp.all(jnp.isfinite(logits)),
            diff_declaration=feats_s.diff_declaration,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hallucination Lab M3 reference run.")
    parser.add_argument("--weights", type=str, default=None, help="Path to official AF3 weights (af3.bin).")
    parser.add_argument(
        "--cpu-contract-demo",
        action="store_true",
        help="Run offline CPU API/timeline demo using a toy adapter (NOT real AF3).",
    )
    parser.add_argument(
        "--atomic-mode",
        choices=("dynamic_argmax", "fixed_x"),
        default="dynamic_argmax",
    )
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--recycles", type=int, default=0)
    parser.add_argument("--precision", choices=("native", "fp32"), default="native")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if not args.weights and not args.cpu_contract_demo:
        parser.error("Provide --weights /path/to/af3.bin for a real AF3 run or --cpu-contract-demo for offline CPU demo.")

    policy = (
        PrecisionPolicy.fp32_verification()
        if args.precision == "fp32" or args.cpu_contract_demo
        else PrecisionPolicy.native_af3()
    )
    problem_spec = build_reference_problem(policy, args.seed)
    loss_fn = build_contact_loss()
    schedule = build_schedule(args.steps, args.atomic_mode, args.recycles)
    optimizer = AdamOptimizer(learning_rate=0.15)
    run_cfg = RunConfig(
        root_seed=args.seed,
        precision_policy=policy,
        eval_atomic_feature_mode=args.atomic_mode,  # type: ignore[arg-type]
        eval_recycle_count=args.recycles,
        eval_rng_policy="fixed",
        vjp_mode="auto",
        retain_distograms=False,
    )

    # 1. Read-only check_problem
    checked = check_problem(
        problem_spec,
        config=run_cfg,
        operation="run",
        opt_loss_fn=loss_fn,
        eval_loss_fn=loss_fn,
        optimizer=optimizer,
        schedule=schedule,
    )

    if args.cpu_contract_demo:
        mode_label = "cpu_contract_demo_toy_adapter_NOT_AF3"
        adapter: Any = _CpuContractDemoAdapter(precision_policy=policy)
    else:
        from hallucination_lab.core.af3_adapter import AF3Adapter

        mode_label = "real_af3_trunk_distogram"
        adapter = AF3Adapter.from_weights(args.weights, precision_policy=policy)

    # 2. Standalone pure-hard score_candidate
    init_candidate = build_candidate_from_var_seqs(checked.prepared, {"pocket_core": "VLIAGDSE"})
    scored = score_candidate(
        checked.prepared,
        candidate=init_candidate,
        eval_loss_fn=loss_fn,
        adapter=adapter,
        config=run_cfg,
    )

    # 3. Full in-memory closed-interval 0..N run
    run_res = run_in_memory(
        checked.prepared,
        schedule=schedule,
        opt_loss_fn=loss_fn,
        eval_loss_fn=loss_fn,
        optimizer=optimizer,
        adapter=adapter,
        config=run_cfg,
    )

    report = {
        "mode": mode_label,
        "atomic_feature_mode": args.atomic_mode,
        "precision_policy_digest": policy.policy_digest,
        "config_digest": run_res.resolved_config.config_digest,
        "eval_protocol_digest": run_res.eval_protocol.eval_protocol_digest,
        "standalone_score": {
            "eval_score": scored.candidate_eval.eval_score,
            "seq_digest": scored.candidate_eval.candidate.seq_digest,
        },
        "run": {
            "run_status": run_res.run_status.value,
            "num_commits": len(run_res.commit_history),
            "num_opt_steps": len(run_res.opt_history),
            "final_commit_seq": run_res.final_eval.commit_seq,
            "final_eval_score": run_res.final_eval.eval_score,
            "final_chain_seq": run_res.final_eval.candidate.state_chain_seqs["holo_example"]["pocket_chain"],
            "best_commit_seq": run_res.best_eval.commit_seq,
            "best_eval_score": run_res.best_eval.eval_score,
            "best_chain_seq": run_res.best_eval.candidate.state_chain_seqs["holo_example"]["pocket_chain"],
        },
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
