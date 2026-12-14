"""CPU FP64 unit tests for optimizers (SGD/Adam/custom/serialization) and results.py semantics."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from hallucination_lab.contracts import (
    CandidateEval,
    DesignGrads,
    DesignSpace,
    DesignVars,
    DiscreteCandidate,
    ErrorCode,
    EvalProtocol,
    HallucinationLabError,
    OptimizerMetadata,
    OptimizerProtocol,
    OptimizerState,
    PrecisionPolicy,
    RunStatus,
    StepObs,
)
from hallucination_lab.core.alphabet import AA_ALPHABET_AF3, AF3_ALPHABET_DIGEST
from hallucination_lab.core.optimizer import (
    AdamOptimizer,
    SGDOptimizer,
    checked_optimizer_step,
    normalize_sequence_gradient,
)
from hallucination_lab.results import (
    HardEvalDedupCache,
    HardEvalPayload,
    ResultTracker,
    is_better_candidate,
    select_final_and_best,
)

# Frozen pre-test FP64 numerical tolerances (T2)
FP64_ATOL = 1e-12
FP64_RTOL = 1e-12


def test_results_zero_jax_numpy_import() -> None:
    """Importing hallucination_lab.results MUST NOT import JAX, NumPy, or AF3."""
    src_dir = Path(__file__).resolve().parents[2] / "src"
    code = (
        f"import json, sys; sys.path.insert(0, {str(src_dir)!r})\n"
        "import hallucination_lab.results\n"
        "forbidden = [m for m in ('jax', 'jaxlib', 'numpy', 'alphafold3', 'haiku') if m in sys.modules]\n"
        "print(json.dumps({'forbidden': forbidden}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code],
        env={"PYTHONPATH": str(src_dir), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout.strip())["forbidden"] == []


def _make_space_and_vars() -> tuple[DesignSpace, PrecisionPolicy, dict[str, jax.Array]]:
    space = DesignSpace(
        vars={"binder": 4, "loop": 2},
        aa_alphabet=AA_ALPHABET_AF3,
        alphabet_digest=AF3_ALPHABET_DIGEST,
    )
    policy = PrecisionPolicy.fp64_unit()
    rng = np.random.default_rng(12345)
    init_vars = {
        "binder": jnp.asarray(rng.normal(size=(4, 20)), dtype=jnp.float64),
        "loop": jnp.asarray(rng.normal(size=(2, 20)), dtype=jnp.float64),
    }
    return space, policy, init_vars


def test_sgd_independent_fp64_formulas_and_grad_norm() -> None:
    """Verify SGD (plain, momentum, Nesterov, L2 decay, per_var/global grad norm) vs independent NumPy."""
    space, policy, init_vars = _make_space_and_vars()
    rng = np.random.default_rng(2026)
    grads_seq = [
        {
            "binder": jnp.asarray(rng.normal(size=(4, 20)), dtype=jnp.float64),
            "loop": jnp.asarray(rng.normal(size=(2, 20)), dtype=jnp.float64),
        }
        for _ in range(4)
    ]
    grads_seq[0]["binder"] = grads_seq[0]["binder"].at[2, :].set(0.0)

    gn_per = normalize_sequence_gradient(grads_seq[0], eps=1e-7, scope="per_var")
    gb_np = np.asarray(grads_seq[0]["binder"], dtype=np.float64)
    eff_l_b = 3.0
    expected_gb = gb_np * np.sqrt(eff_l_b) / (np.linalg.norm(gb_np) + 1e-7)
    np.testing.assert_allclose(np.asarray(gn_per["binder"]), expected_gb, atol=FP64_ATOL, rtol=FP64_RTOL)

    gn_glob = normalize_sequence_gradient(grads_seq[0], eps=1e-7, scope="global")
    gl_np = np.asarray(grads_seq[0]["loop"], dtype=np.float64)
    concat_np = np.concatenate([gb_np, gl_np], axis=0)
    eff_l_all = 5.0
    scale_all = np.sqrt(eff_l_all) / (np.linalg.norm(concat_np) + 1e-7)
    np.testing.assert_allclose(np.asarray(gn_glob["binder"]), gb_np * scale_all, atol=FP64_ATOL, rtol=FP64_RTOL)
    np.testing.assert_allclose(np.asarray(gn_glob["loop"]), gl_np * scale_all, atol=FP64_ATOL, rtol=FP64_RTOL)

    zero_g = {"binder": jnp.zeros((4, 20), dtype=jnp.float64), "loop": jnp.zeros((2, 20), dtype=jnp.float64)}
    for scope in ("per_var", "global"):
        out_z = normalize_sequence_gradient(zero_g, scope=scope)
        assert float(jnp.max(jnp.abs(out_z["binder"]))) == 0.0
        assert float(jnp.max(jnp.abs(out_z["loop"]))) == 0.0

    opt = SGDOptimizer(
        learning_rate=0.05,
        momentum=0.85,
        nesterov=True,
        weight_decay=0.02,
        norm_seq_grad=True,
        grad_norm_eps=1e-7,
        norm_seq_grad_scope="per_var",
    )
    state = opt.init(init_vars, space, policy)
    cur_vars = dict(init_vars)

    ref_vars = {k: np.asarray(v, dtype=np.float64).copy() for k, v in init_vars.items()}
    ref_vel = {k: np.zeros_like(v) for k, v in ref_vars.items()}

    for step_idx, g_step in enumerate(grads_seq):
        lr_scale = 1.0 - 0.15 * step_idx
        cur_vars, state, meta = checked_optimizer_step(
            opt,
            cur_vars,
            g_step,
            state,
            {"lr_scale": lr_scale},
            jax.random.PRNGKey(step_idx),
            design_space=space,
            precision_policy=policy,
        )
        assert state.step == step_idx + 1
        assert np.isclose(meta["effective_lr"], 0.05 * lr_scale, atol=1e-15)

        for k in ("binder", "loop"):
            g_np = np.asarray(g_step[k], dtype=np.float64)
            eff_l = float(np.sum(np.sum(g_np ** 2, axis=-1) > 0.0))
            g_eff = g_np * np.sqrt(eff_l) / (np.linalg.norm(g_np) + 1e-7)
            g_eff = g_eff + 0.02 * ref_vars[k]
            ref_vel[k] = 0.85 * ref_vel[k] + g_eff
            direction = g_eff + 0.85 * ref_vel[k]
            ref_vars[k] = ref_vars[k] - (0.05 * lr_scale) * direction
            np.testing.assert_allclose(np.asarray(cur_vars[k]), ref_vars[k], atol=FP64_ATOL, rtol=FP64_RTOL)
            assert cur_vars[k].dtype == jnp.float64


def test_adam_independent_fp64_formulas_standard_and_decoupled() -> None:
    """Verify Adam & AdamW (decoupled weight decay) over 5 steps vs independent NumPy FP64."""
    space, policy, init_vars = _make_space_and_vars()
    rng = np.random.default_rng(777)
    grads_seq = [
        {
            "binder": jnp.asarray(rng.normal(size=(4, 20)), dtype=jnp.float64),
            "loop": jnp.asarray(rng.normal(size=(2, 20)), dtype=jnp.float64),
        }
        for _ in range(5)
    ]

    for decoupled in (False, True):
        opt = AdamOptimizer(
            learning_rate=0.03,
            b1=0.9,
            b2=0.99,
            eps=1e-8,
            weight_decay=0.01,
            decoupled_weight_decay=decoupled,
        )
        state = opt.init(init_vars, space, policy)
        cur_vars = dict(init_vars)
        ref_vars = {k: np.asarray(v, dtype=np.float64).copy() for k, v in init_vars.items()}
        ref_m = {k: np.zeros_like(v) for k, v in ref_vars.items()}
        ref_v = {k: np.zeros_like(v) for k, v in ref_vars.items()}

        for t_zero, g_step in enumerate(grads_seq):
            t = t_zero + 1
            lr_override = 0.02 if t >= 3 else 0.03
            cur_vars, state, _ = checked_optimizer_step(
                opt,
                cur_vars,
                g_step,
                state,
                {"learning_rate": lr_override, "lr_scale": 0.5},
                jax.random.PRNGKey(t),
                design_space=space,
                precision_policy=policy,
            )
            eff_lr = lr_override * 0.5
            for k in ("binder", "loop"):
                g_np = np.asarray(g_step[k], dtype=np.float64)
                if not decoupled:
                    g_np = g_np + 0.01 * ref_vars[k]
                ref_m[k] = 0.9 * ref_m[k] + 0.1 * g_np
                ref_v[k] = 0.99 * ref_v[k] + 0.01 * (g_np ** 2)
                m_hat = ref_m[k] / (1.0 - 0.9 ** t)
                v_hat = ref_v[k] / (1.0 - 0.99 ** t)
                upd = eff_lr * m_hat / (np.sqrt(v_hat) + 1e-8)
                if decoupled:
                    ref_vars[k] = ref_vars[k] - eff_lr * 0.01 * ref_vars[k] - upd
                else:
                    ref_vars[k] = ref_vars[k] - upd
                np.testing.assert_allclose(np.asarray(cur_vars[k]), ref_vars[k], atol=FP64_ATOL, rtol=FP64_RTOL)


def test_optimizer_serialization_resume_parity_and_integrity_rejection() -> None:
    """JSON host serialization roundtrip matches continuous trajectory exactly and rejects tampering."""
    space, policy, init_vars = _make_space_and_vars()
    rng = np.random.default_rng(42)
    grads_seq = [
        {
            "binder": jnp.asarray(rng.normal(size=(4, 20)), dtype=jnp.float64),
            "loop": jnp.asarray(rng.normal(size=(2, 20)), dtype=jnp.float64),
        }
        for _ in range(6)
    ]

    for opt in (
        SGDOptimizer(learning_rate=0.04, momentum=0.9),
        AdamOptimizer(learning_rate=0.02, b1=0.9, b2=0.999),
    ):
        v_cont = dict(init_vars)
        s_cont = opt.init(v_cont, space, policy)
        for i, g in enumerate(grads_seq):
            v_cont, s_cont, _ = checked_optimizer_step(
                opt, v_cont, g, s_cont, {}, jax.random.PRNGKey(i), design_space=space, precision_policy=policy
            )

        v_split = dict(init_vars)
        s_split = opt.init(v_split, space, policy)
        for i in range(3):
            v_split, s_split, _ = checked_optimizer_step(
                opt, v_split, grads_seq[i], s_split, {}, jax.random.PRNGKey(i), design_space=space, precision_policy=policy
            )
        host_payload = opt.serialize_state(s_split)
        raw_json = json.dumps(host_payload, allow_nan=False)
        reloaded_payload = json.loads(raw_json)
        s_restored = opt.deserialize_state(reloaded_payload, space, policy)
        for i in range(3, 6):
            v_split, s_restored, _ = checked_optimizer_step(
                opt, v_split, grads_seq[i], s_restored, {}, jax.random.PRNGKey(i), design_space=space, precision_policy=policy
            )

        for k in ("binder", "loop"):
            assert float(jnp.max(jnp.abs(v_cont[k] - v_split[k]))) == 0.0

        for field, bad_val in (
            ("optimizer_id", "wrong.opt"),
            ("optimizer_version", "9.9.9"),
            ("state_version", 99),
            ("space_digest", "0" * 64),
            ("alphabet_digest", "f" * 64),
            ("precision_policy_digest", "a" * 64),
            ("param_dtype", "float32"),
            ("step", -1),
        ):
            tampered = dict(reloaded_payload)
            tampered[field] = bad_val
            with pytest.raises(HallucinationLabError) as exc_info:
                opt.deserialize_state(tampered, space, policy)
            assert exc_info.value.diagnostic.code == ErrorCode.INTEGRITY


def test_custom_user_optimizer_and_postcheck_guards() -> None:
    """Verify arbitrary custom OptimizerProtocol works without core edits and buggy ones are caught."""
    space, policy, init_vars = _make_space_and_vars()

    class CustomObsScaledSignOpt(OptimizerProtocol):
        """User-defined adaptive sign optimizer using read-only StepObs."""

        def __init__(self, base_lr: float = 0.01) -> None:
            self._base_lr = base_lr
            self._meta = OptimizerMetadata(
                optimizer_id="user.obs_sign",
                optimizer_version="0.1.0",
                state_version=1,
                params={"base_lr": base_lr},
                restore_compatibility="exact",
            )

        @property
        def metadata(self) -> OptimizerMetadata:
            return self._meta

        def init(self, design_vars: DesignVars, design_space: DesignSpace, precision_policy: PrecisionPolicy) -> OptimizerState:
            return OptimizerState(
                optimizer_id=self._meta.optimizer_id,
                optimizer_version=self._meta.optimizer_version,
                state_version=self._meta.state_version,
                step=0,
                payload={"last_loss": None},
            )

        def step(
            self,
            design_vars: DesignVars,
            grads: DesignGrads,
            state: OptimizerState,
            sched_opt_params: Mapping[str, Any],
            rng_key: Any,
            obs: StepObs | None = None,
        ) -> tuple[DesignVars, OptimizerState, Mapping[str, Any]]:
            del rng_key
            scale = 0.5 if (obs is not None and obs.total_loss < 1.0) else 1.0
            lr = self._base_lr * scale * float(sched_opt_params.get("lr_scale", 1.0))
            new_vars = {
                k: jnp.asarray(v) - jnp.asarray(lr, dtype=jnp.asarray(v).dtype) * jnp.sign(jnp.asarray(grads[k]))
                for k, v in design_vars.items()
            }
            new_state = OptimizerState(
                optimizer_id=state.optimizer_id,
                optimizer_version=state.optimizer_version,
                state_version=state.state_version,
                step=state.step + 1,
                payload={"last_loss": None if obs is None else obs.total_loss},
            )
            return new_vars, new_state, {"scale": scale}

        def serialize_state(self, state: OptimizerState) -> Mapping[str, Any]:
            return {"step": state.step, "last_loss": state.payload["last_loss"]}

        def deserialize_state(
            self, host_payload: Mapping[str, Any], design_space: DesignSpace, precision_policy: PrecisionPolicy
        ) -> OptimizerState:
            return OptimizerState(
                optimizer_id=self._meta.optimizer_id,
                optimizer_version=self._meta.optimizer_version,
                state_version=self._meta.state_version,
                step=int(host_payload["step"]),
                payload={"last_loss": host_payload["last_loss"]},
            )

    custom = CustomObsScaledSignOpt(base_lr=0.02)
    st = custom.init(init_vars, space, policy)
    grads = {k: jnp.ones_like(v) * 2.0 for k, v in init_vars.items()}
    v1, st1, m1 = checked_optimizer_step(
        custom,
        init_vars,
        grads,
        st,
        {"lr_scale": 1.0},
        jax.random.PRNGKey(0),
        design_space=space,
        precision_policy=policy,
        obs=StepObs(step_index=0, total_loss=0.5, terms={"a": 0.5}),
    )
    assert st1.step == 1 and m1["scale"] == 0.5
    np.testing.assert_allclose(np.asarray(v1["binder"]), np.asarray(init_vars["binder"]) - 0.01, atol=1e-15)

    class BuggyOpt(CustomObsScaledSignOpt):
        def __init__(self, bug: str) -> None:
            super().__init__()
            self._bug = bug

        def step(self, design_vars, grads, state, sched_opt_params, rng_key, obs=None):
            nv, ns, meta = super().step(design_vars, grads, state, sched_opt_params, rng_key, obs)
            nv = dict(nv)
            if self._bug == "drop_key":
                nv.pop("loop")
            elif self._bug == "wrong_dtype":
                nv["binder"] = nv["binder"].astype(jnp.float32)
            elif self._bug == "nan":
                nv["binder"] = nv["binder"].at[0, 0].set(jnp.nan)
            elif self._bug == "no_step_inc":
                ns = OptimizerState(
                    optimizer_id=ns.optimizer_id,
                    optimizer_version=ns.optimizer_version,
                    state_version=ns.state_version,
                    step=state.step,
                    payload=ns.payload,
                )
            elif self._bug == "bad_shape":
                nv["loop"] = jnp.zeros((3, 20), dtype=jnp.float64)
            return nv, ns, meta

    for bug, expected_code in (
        ("drop_key", ErrorCode.CONTRACT),
        ("wrong_dtype", ErrorCode.CONTRACT),
        ("nan", ErrorCode.EXECUTION),
        ("no_step_inc", ErrorCode.CONTRACT),
        ("bad_shape", ErrorCode.CONTRACT),
    ):
        bopt = BuggyOpt(bug)
        bst = bopt.init(init_vars, space, policy)
        with pytest.raises(HallucinationLabError) as exc_info:
            checked_optimizer_step(
                bopt, init_vars, grads, bst, {}, jax.random.PRNGKey(0), design_space=space, precision_policy=policy
            )
        assert exc_info.value.diagnostic.code == expected_code


def _make_protocol(*, direction: str = "minimize", rng_policy: str = "fixed", loss_id: str = "eval.dgram") -> EvalProtocol:
    return EvalProtocol(
        atomic_feature_mode="dynamic_argmax",
        recycle_count=1,
        eval_rng_policy=rng_policy,  # type: ignore[arg-type]
        eval_direction=direction,    # type: ignore[arg-type]
        precision_policy=PrecisionPolicy.fp64_unit(),
        loss_id=loss_id,
        loss_version="1.0.0",
        loss_params={"cutoff": 8.0},
        comparability_scope="dgram_ce_v1",
    )


def _make_cand_eval(
    commit_seq: int,
    seq: str,
    score: float,
    protocol: EvalProtocol,
    *,
    source_step: int | None = None,
) -> CandidateEval:
    cand = DiscreteCandidate(
        var_seqs={"v0": seq},
        state_chain_seqs={"s0": {"A": seq}},
        ligand_digests={"s0": {}},
        alphabet_digest=AF3_ALPHABET_DIGEST,
    )
    return CandidateEval(
        commit_seq=commit_seq,
        source_step=commit_seq if source_step is None else source_step,
        candidate=cand,
        eval_score=score,
        eval_terms={"primary": score},
        eval_direction=protocol.eval_direction,
        eval_protocol_digest=protocol.eval_protocol_digest,
        topology_digests={"s0": "topo_0"},
        atom_map_digests={"s0": f"atom_{commit_seq}"},
        identity_digests={"s0": f"ident_{commit_seq}"},
    )


def test_results_final_best_full_history_earliest_tie_and_resume() -> None:
    """Verify final/best across [0..N], earliest-tie, soft-opt isolation, and resume inheritance."""
    proto_min = _make_protocol(direction="minimize")
    tracker = ResultTracker(proto_min, alphabet_digest=AF3_ALPHABET_DIGEST)
    commits = [
        _make_cand_eval(0, "AAAA", 2.0, proto_min),
        _make_cand_eval(1, "AAAC", 1.5, proto_min),
        _make_cand_eval(2, "AAAD", 1.8, proto_min),
        _make_cand_eval(3, "AAAE", 1.5, proto_min),
        _make_cand_eval(4, "AAAF", 1.9, proto_min),
    ]
    for idx, c in enumerate(commits):
        tracker.record_commit(c)
        tracker.record_opt_step(source_step=idx, opt_loss=-999.0, opt_terms={"soft": -999.0})

    assert tracker.final_eval is commits[4]
    assert tracker.best_eval is commits[1]
    assert len(tracker.history) == 5
    assert len(tracker.opt_history) == 5

    final_res, best_res, diag = tracker.build_results(RunStatus.COMPLETED, expected_last_commit_seq=4)
    assert diag is None
    assert final_res is not None and final_res.available is True and final_res.commit_seq == 4
    assert best_res is not None and best_res.available is True and best_res.commit_seq == 1

    f0, b0 = select_final_and_best(
        [_make_cand_eval(0, "AAAA", 0.1, proto_min), _make_cand_eval(1, "AAAC", 0.5, proto_min)],
        proto_min,
        expected_alphabet_digest=AF3_ALPHABET_DIGEST,
    )
    assert f0.commit_seq == 1 and b0.commit_seq == 0

    f_end, b_end = select_final_and_best(
        [_make_cand_eval(0, "AAAA", 0.9, proto_min), _make_cand_eval(1, "AAAC", 0.2, proto_min)],
        proto_min,
    )
    assert f_end.commit_seq == 1 and b_end.commit_seq == 1

    proto_max = _make_protocol(direction="maximize")
    fm, bm = select_final_and_best(
        [
            _make_cand_eval(0, "AAAA", 0.8, proto_max),
            _make_cand_eval(1, "AAAC", 0.95, proto_max),
            _make_cand_eval(2, "AAAD", 0.95, proto_max),
        ],
        proto_max,
    )
    assert fm.commit_seq == 2 and bm.commit_seq == 1
    assert is_better_candidate(_make_cand_eval(1, "AAAC", 0.95, proto_max), _make_cand_eval(2, "AAAD", 0.95, proto_max)) is True
    assert is_better_candidate(_make_cand_eval(2, "AAAD", 0.95, proto_max), _make_cand_eval(1, "AAAC", 0.95, proto_max)) is False

    resumed = ResultTracker(
        proto_min,
        alphabet_digest=AF3_ALPHABET_DIGEST,
        parent_history=commits[:3],
        expected_parent_last_commit=2,
    )
    resumed.record_commit(commits[3])
    resumed.record_commit(commits[4])
    assert resumed.final_eval == tracker.final_eval
    assert resumed.best_eval == tracker.best_eval

    proto_other = _make_protocol(direction="minimize", loss_id="eval.other")
    with pytest.raises(HallucinationLabError) as exc_proto:
        ResultTracker(proto_other, alphabet_digest=AF3_ALPHABET_DIGEST, parent_history=commits[:3])
    assert exc_proto.value.diagnostic.code == ErrorCode.INTEGRITY


def test_results_dedup_cache_and_status_gating() -> None:
    """Verify hard-eval dedup cache reuses payload ONLY (never commit_seq) and M1 status gating."""
    proto_fixed = _make_protocol(direction="minimize", rng_policy="fixed")
    cache = HardEvalDedupCache()
    cand_a = DiscreteCandidate(
        var_seqs={"v0": "ACDE"},
        state_chain_seqs={"s0": {"A": "ACDE"}},
        ligand_digests={"s0": {}},
        alphabet_digest=AF3_ALPHABET_DIGEST,
    )
    assert cache.get(tier0_key="t0", eval_protocol=proto_fixed, eval_rng_identity="rng0", candidate=cand_a) is None
    assert cache.misses == 1
    payload = HardEvalPayload(
        eval_score=1.25,
        eval_terms={"ce": 1.25},
        topology_digests={"s0": "topo"},
        atom_map_digests={"s0": "atom"},
        identity_digests={"s0": "ident"},
    )
    cache.put(tier0_key="t0", eval_protocol=proto_fixed, eval_rng_identity="rng0", candidate=cand_a, payload=payload)

    hit = cache.get(tier0_key="t0", eval_protocol=proto_fixed, eval_rng_identity="rng0", candidate=cand_a)
    assert hit is not None and cache.hits == 1
    c0 = _make_cand_eval(0, "ACDE", 1.25, proto_fixed)
    c1 = cache.materialize_candidate_eval(hit, commit_seq=1, source_step=1, candidate=cand_a, eval_protocol=proto_fixed)
    assert c1.commit_seq == 1 and c1.cache_hit is True and c1.eval_score == 1.25

    tracker = ResultTracker(proto_fixed, alphabet_digest=AF3_ALPHABET_DIGEST)
    tracker.record_commit(c0)
    tracker.record_commit(c1)
    assert tracker.final_eval.commit_seq == 1
    assert tracker.best_eval.commit_seq == 0

    proto_per_step = _make_protocol(direction="minimize", rng_policy="per_step")
    cache_ps = HardEvalDedupCache()
    cache_ps.put(tier0_key="t0", eval_protocol=proto_per_step, eval_rng_identity="rng0", candidate=cand_a, payload=payload)
    assert cache_ps.get(tier0_key="t0", eval_protocol=proto_per_step, eval_rng_identity="rng0", candidate=cand_a) is None
    assert cache_ps.hits == 0

    # Mutating caller dict cannot alter frozen DiscreteCandidate (deep freeze).
    mutable_var_seqs = {"v0": "ACDE"}
    cand_frozen = DiscreteCandidate(
        var_seqs=mutable_var_seqs,
        state_chain_seqs={"s0": {"A": "ACDE"}},
        ligand_digests={"s0": {}},
        alphabet_digest=AF3_ALPHABET_DIGEST,
    )
    mutable_var_seqs["v0"] = "WWWW"
    assert cand_frozen.var_seqs["v0"] == "ACDE"
    assert cache.get(tier0_key="t0", eval_protocol=proto_fixed, eval_rng_identity="rng0", candidate=cand_frozen) is not None

    # Corrupting seq_digest is caught by verify_digest() inside cache.get -> ErrorCode.INTEGRITY.
    object.__setattr__(cand_frozen, "seq_digest", "0" * 64)
    with pytest.raises(HallucinationLabError) as exc_tamper:
        cache.get(tier0_key="t0", eval_protocol=proto_fixed, eval_rng_identity="rng0", candidate=cand_frozen)
    assert exc_tamper.value.diagnostic.code == ErrorCode.INTEGRITY

    with pytest.raises(HallucinationLabError) as exc_gap:
        tracker.record_commit(_make_cand_eval(3, "AAAA", 0.5, proto_fixed))
    assert exc_gap.value.diagnostic.code == ErrorCode.INTEGRITY

    f_inc, b_inc, d_inc = tracker.build_results(RunStatus.COMPLETED, has_pending_evals=True)
    assert b_inc is None and d_inc is not None and f_inc is not None and f_inc.available is False

    empty_tracker = ResultTracker(proto_fixed, alphabet_digest=AF3_ALPHABET_DIGEST)
    f_stop, b_stop, d_stop = empty_tracker.build_results(RunStatus.STOPPED)
    assert f_stop is None and b_stop is None and d_stop is not None

    f_stop_ok, b_stop_ok, d_stop_ok = tracker.build_results(RunStatus.STOPPED)
    assert d_stop_ok is None and f_stop_ok is not None and b_stop_ok is not None
    assert "stopped_early" in f_stop_ok.valid_scope

    for non_export in (RunStatus.RUNNING, RunStatus.INTERRUPTED, RunStatus.FAILED):
        fn, bn, dn = tracker.build_results(non_export)
        assert fn is None and bn is None and dn is not None


def test_shared_result_rules_single_source_and_validation_rejections() -> None:
    """Verify single contracts/results implementation and strict rejection of bad score/terms/states/protocol."""
    import hallucination_lab.contracts as contracts
    import hallucination_lab.results as results_mod

    # 1. Single authoritative implementation (re-exported identically, zero duplicate rule copies).
    assert results_mod.HardEvalPayload is contracts.HardEvalPayload
    assert results_mod.HardEvalDedupCache is contracts.HardEvalDedupCache
    assert results_mod.validate_candidate_eval is contracts.validate_candidate_eval
    assert results_mod.is_better_candidate is contracts.is_better_candidate
    assert results_mod.select_final_and_best is contracts.select_final_and_best
    assert results_mod.validate_resume_parent_history is contracts.validate_resume_parent_history
    assert results_mod.verify_candidate_integrity is contracts.verify_candidate_integrity
    assert results_mod.verify_eval_protocol_integrity is contracts.verify_eval_protocol_integrity

    proto_min = _make_protocol(direction="minimize")
    proto_max = _make_protocol(direction="maximize")
    proto_other = _make_protocol(direction="minimize", loss_id="eval.alt")

    # 2. Same comparator / earliest-tie / history reducer behavior through contracts and results.
    hist_min = [
        _make_cand_eval(0, "AAAA", 1.0, proto_min),
        _make_cand_eval(1, "AAAC", 0.5, proto_min),
        _make_cand_eval(2, "AAAD", 0.5, proto_min),
    ]
    assert contracts.is_better_candidate(hist_min[1], hist_min[2]) is True
    assert results_mod.is_better_candidate(hist_min[2], hist_min[1]) is False
    fc, bc = contracts.select_final_and_best(
        hist_min,
        proto_min,
        expected_alphabet_digest=AF3_ALPHABET_DIGEST,
        expected_state_ids=("s0",),
    )
    fr, br = results_mod.select_final_and_best(
        hist_min,
        proto_min,
        expected_alphabet_digest=AF3_ALPHABET_DIGEST,
        expected_state_ids=("s0",),
    )
    assert fc is fr and bc is br and fc.commit_seq == 2 and bc.commit_seq == 1

    # 3. Non-finite eval_score and eval_terms rejections (NaN, +inf, -inf, bool).
    for bad_num in (float("nan"), float("inf"), float("-inf"), True):
        bad_score_ev = _make_cand_eval(0, "AAAA", 1.0, proto_min)
        object.__setattr__(bad_score_ev, "eval_score", bad_num)
        with pytest.raises(HallucinationLabError) as exc_s:
            contracts.validate_candidate_eval(bad_score_ev, proto_min)
        assert exc_s.value.diagnostic.code == ErrorCode.EXECUTION

        with pytest.raises(HallucinationLabError) as exc_cmp:
            contracts.is_better_candidate(bad_score_ev, hist_min[0])
        assert exc_cmp.value.diagnostic.code == ErrorCode.EXECUTION

        bad_term_ev = _make_cand_eval(0, "AAAA", 1.0, proto_min)
        object.__setattr__(bad_term_ev, "eval_terms", {"primary": bad_num})
        with pytest.raises(HallucinationLabError) as exc_t:
            contracts.validate_candidate_eval(bad_term_ev, proto_min)
        assert exc_t.value.diagnostic.code == ErrorCode.EXECUTION

        with pytest.raises(HallucinationLabError) as exc_p:
            contracts.HardEvalPayload(
                eval_score=bad_num,  # type: ignore[arg-type]
                eval_terms={"ce": 1.0},
                topology_digests={"s0": "t0"},
                atom_map_digests={"s0": "a0"},
                identity_digests={"s0": "i0"},
            )
        assert exc_p.value.diagnostic.code == ErrorCode.EXECUTION

        with pytest.raises(HallucinationLabError) as exc_pt:
            contracts.HardEvalPayload(
                eval_score=1.0,
                eval_terms={"ce": bad_num},  # type: ignore[dict-item]
                topology_digests={"s0": "t0"},
                atom_map_digests={"s0": "a0"},
                identity_digests={"s0": "i0"},
            )
        assert exc_pt.value.diagnostic.code == ErrorCode.EXECUTION

    # 4. Wrong state-digest sets (mismatched maps, wrong state IDs vs candidate, wrong expected_state_ids, foreign distogram_refs).
    cand_s0 = hist_min[0].candidate
    bad_mismatch_keys = CandidateEval(
        commit_seq=0,
        source_step=0,
        candidate=cand_s0,
        eval_score=1.0,
        eval_terms={"primary": 1.0},
        eval_direction=proto_min.eval_direction,
        eval_protocol_digest=proto_min.eval_protocol_digest,
        topology_digests={"s0": "t0", "s1": "t1"},
        atom_map_digests={"s0": "a0"},
        identity_digests={"s0": "i0"},
    )
    with pytest.raises(HallucinationLabError) as exc_mk:
        contracts.validate_candidate_eval(bad_mismatch_keys, proto_min)
    assert exc_mk.value.diagnostic.code == ErrorCode.CONTRACT

    bad_wrong_state = CandidateEval(
        commit_seq=0,
        source_step=0,
        candidate=cand_s0,
        eval_score=1.0,
        eval_terms={"primary": 1.0},
        eval_direction=proto_min.eval_direction,
        eval_protocol_digest=proto_min.eval_protocol_digest,
        topology_digests={"s_wrong": "t0"},
        atom_map_digests={"s_wrong": "a0"},
        identity_digests={"s_wrong": "i0"},
    )
    with pytest.raises(HallucinationLabError) as exc_ws:
        contracts.validate_candidate_eval(bad_wrong_state, proto_min)
    assert exc_ws.value.diagnostic.code == ErrorCode.INTEGRITY

    with pytest.raises(HallucinationLabError) as exc_es:
        contracts.validate_candidate_eval(hist_min[0], proto_min, expected_state_ids=("s0", "s1"))
    assert exc_es.value.diagnostic.code == ErrorCode.INTEGRITY

    bad_dref = CandidateEval(
        commit_seq=0,
        source_step=0,
        candidate=cand_s0,
        eval_score=1.0,
        eval_terms={"primary": 1.0},
        eval_direction=proto_min.eval_direction,
        eval_protocol_digest=proto_min.eval_protocol_digest,
        topology_digests={"s0": "t0"},
        atom_map_digests={"s0": "a0"},
        identity_digests={"s0": "i0"},
        distogram_refs={"s_foreign": "ref"},
    )
    with pytest.raises(HallucinationLabError) as exc_dr:
        contracts.validate_candidate_eval(bad_dref, proto_min)
    assert exc_dr.value.diagnostic.code == ErrorCode.CONTRACT

    # 5. Protocol and direction changes rejected by validator and comparator.
    ev_max = _make_cand_eval(0, "AAAA", 1.0, proto_max)
    with pytest.raises(HallucinationLabError) as exc_pdiff:
        contracts.validate_candidate_eval(ev_max, proto_min)
    assert exc_pdiff.value.diagnostic.code == ErrorCode.INTEGRITY

    with pytest.raises(HallucinationLabError) as exc_cdiff:
        contracts.is_better_candidate(hist_min[0], ev_max)
    assert exc_cdiff.value.diagnostic.code == ErrorCode.CONTRACT

    # Same protocol digest but forged eval_direction must still be rejected.
    ev_forged_dir = _make_cand_eval(1, "AAAC", 0.5, proto_min)
    object.__setattr__(ev_forged_dir, "eval_direction", "maximize")
    with pytest.raises(HallucinationLabError) as exc_fdir:
        contracts.validate_candidate_eval(ev_forged_dir, proto_min)
    assert exc_fdir.value.diagnostic.code == ErrorCode.INTEGRITY

    with pytest.raises(HallucinationLabError) as exc_fdir_cmp:
        contracts.is_better_candidate(ev_forged_dir, hist_min[0])
    assert exc_fdir_cmp.value.diagnostic.code == ErrorCode.CONTRACT

    with pytest.raises(HallucinationLabError) as exc_other_proto:
        contracts.select_final_and_best(hist_min, proto_other)
    assert exc_other_proto.value.diagnostic.code == ErrorCode.INTEGRITY


def test_shared_resume_complete_parent_history_and_cache_immutable_isolation() -> None:
    """Verify strict complete parent-history resume rule, cache mutable-input isolation, and fresh materialization."""
    import hallucination_lab.contracts as contracts
    from types import SimpleNamespace

    proto = _make_protocol(direction="minimize", rng_policy="fixed")
    commits = [
        _make_cand_eval(0, "AAAA", 2.0, proto),
        _make_cand_eval(1, "AAAC", 1.2, proto),
        _make_cand_eval(2, "AAAD", 1.5, proto),
        _make_cand_eval(3, "AAAE", 1.2, proto),
    ]

    # 1. Missing/empty parent_history MUST be rejected on resume (never trust unchecked snapshot best).
    with pytest.raises(HallucinationLabError) as exc_empty:
        contracts.validate_resume_parent_history(
            (),
            proto,
            expected_last_commit_seq=2,
            expected_alphabet_digest=AF3_ALPHABET_DIGEST,
            snapshot_final_eval=commits[2],
            snapshot_best_eval=commits[1],
        )
    assert exc_empty.value.diagnostic.code == ErrorCode.INTEGRITY

    with pytest.raises(HallucinationLabError) as exc_tracker_empty:
        ResultTracker(
            proto,
            alphabet_digest=AF3_ALPHABET_DIGEST,
            parent_history=(),
            snapshot_best_eval=commits[1],
        )
    assert exc_tracker_empty.value.diagnostic.code == ErrorCode.INTEGRITY

    # 2. Truncated, gapped, and non-zero-start parent_history MUST be rejected.
    with pytest.raises(HallucinationLabError) as exc_trunc:
        contracts.validate_resume_parent_history(
            commits[:2],
            proto,
            expected_last_commit_seq=2,
            expected_alphabet_digest=AF3_ALPHABET_DIGEST,
        )
    assert exc_trunc.value.diagnostic.code == ErrorCode.INTEGRITY

    with pytest.raises(HallucinationLabError) as exc_gap:
        contracts.validate_resume_parent_history(
            [commits[0], commits[2]],
            proto,
            expected_last_commit_seq=2,
            expected_alphabet_digest=AF3_ALPHABET_DIGEST,
        )
    assert exc_gap.value.diagnostic.code == ErrorCode.INTEGRITY

    with pytest.raises(HallucinationLabError) as exc_nonzero:
        contracts.validate_resume_parent_history(
            [commits[1], commits[2]],
            proto,
            expected_last_commit_seq=2,
            expected_alphabet_digest=AF3_ALPHABET_DIGEST,
        )
    assert exc_nonzero.value.diagnostic.code == ErrorCode.INTEGRITY

    # 3. Tampered snapshot best_eval / final_eval disagrees with authoritative parent_history -> rejected.
    with pytest.raises(HallucinationLabError) as exc_bad_best:
        contracts.validate_resume_parent_history(
            commits[:3],
            proto,
            expected_last_commit_seq=2,
            expected_alphabet_digest=AF3_ALPHABET_DIGEST,
            snapshot_final_eval=commits[2],
            snapshot_best_eval=commits[0],  # Wrong best (score 2.0 vs 1.2)
        )
    assert exc_bad_best.value.diagnostic.code == ErrorCode.INTEGRITY

    tampered_best = _make_cand_eval(1, "AAAC", 0.01, proto)  # Same commit_seq=1, forged score!
    with pytest.raises(HallucinationLabError) as exc_forged_best:
        contracts.validate_resume_parent_history(
            commits[:3],
            proto,
            expected_last_commit_seq=2,
            expected_alphabet_digest=AF3_ALPHABET_DIGEST,
            snapshot_final_eval=commits[2],
            snapshot_best_eval=tampered_best,
        )
    assert exc_forged_best.value.diagnostic.code == ErrorCode.INTEGRITY

    # 4. Valid complete parent_history + matching snapshot_final_eval/snapshot_best_eval succeeds and preserves earliest tie.
    tracker = ResultTracker(
        proto,
        alphabet_digest=AF3_ALPHABET_DIGEST,
        parent_history=commits[:3],
        expected_parent_last_commit=2,
        expected_state_ids=("s0",),
        snapshot_final_eval=commits[2],
        snapshot_best_eval=commits[1],
    )
    tracker.record_commit(commits[3])  # Tie with commit 1 (score 1.2) -> commit 1 must remain best!
    assert tracker.final_eval is commits[3]
    assert tracker.best_eval is commits[1]

    # 5. Cache mutable-input isolation (caller dict/list/nested-dict mutations & duck-typed payload) + fresh commit materialization.
    cache = HardEvalDedupCache()
    cand = commits[0].candidate
    raw_terms = {"ce": 1.25}
    raw_topo = {"s0": "topo_0"}
    raw_atom = {"s0": "atom_0"}
    raw_ident = {"s0": "ident_0"}
    raw_drefs = {"s0": {"bins": [1, 2, 3], "meta": {"tag": "v1"}}}

    payload = HardEvalPayload(
        eval_score=1.25,
        eval_terms=raw_terms,
        topology_digests=raw_topo,
        atom_map_digests=raw_atom,
        identity_digests=raw_ident,
        distogram_refs=raw_drefs,
    )
    # Mutate all caller inputs immediately after HardEvalPayload creation.
    raw_terms["ce"] = -999.0
    raw_topo["s0"] = "MUTATED"
    raw_atom["s0"] = "MUTATED"
    raw_ident["s0"] = "MUTATED"
    raw_drefs["s0"]["bins"].append(999)
    raw_drefs["s0"]["meta"]["tag"] = "CORRUPTED"

    assert payload.eval_terms["ce"] == 1.25
    assert payload.topology_digests["s0"] == "topo_0"
    assert payload.distogram_refs["s0"]["bins"] == (1, 2, 3)
    assert payload.distogram_refs["s0"]["meta"]["tag"] == "v1"
    with pytest.raises(TypeError):
        payload.eval_terms["ce"] = 0.0  # type: ignore[index]
    with pytest.raises(TypeError):
        payload.distogram_refs["s0"]["meta"]["tag"] = "x"  # type: ignore[index]

    # Also test duck-typed mutable payload passed into cache.put().
    duck_terms = {"ce": 1.25}
    duck_drefs = {"s0": {"nested": [10, 20]}}
    duck_payload = SimpleNamespace(
        eval_score=1.25,
        eval_terms=duck_terms,
        topology_digests={"s0": "topo_0"},
        atom_map_digests={"s0": "atom_0"},
        identity_digests={"s0": "ident_0"},
        distogram_refs=duck_drefs,
    )
    cache.put(
        tier0_key="t0",
        eval_protocol=proto,
        eval_rng_identity="rng0",
        candidate=cand,
        payload=duck_payload,  # type: ignore[arg-type]
    )
    duck_terms["ce"] = 9999.0
    duck_drefs["s0"]["nested"].append(9999)

    hit = cache.get(tier0_key="t0", eval_protocol=proto, eval_rng_identity="rng0", candidate=cand)
    assert isinstance(hit, HardEvalPayload)
    assert hit.eval_terms["ce"] == 1.25
    assert hit.distogram_refs["s0"]["nested"] == (10, 20)

    # Cache.put rejects wrong state-digest set relative to candidate.
    wrong_state_payload = HardEvalPayload(
        eval_score=1.25,
        eval_terms={"ce": 1.25},
        topology_digests={"s_other": "t0"},
        atom_map_digests={"s_other": "a0"},
        identity_digests={"s_other": "i0"},
    )
    with pytest.raises(HallucinationLabError) as exc_cstate:
        cache.put(
            tier0_key="t0",
            eval_protocol=proto,
            eval_rng_identity="rng0",
            candidate=cand,
            payload=wrong_state_payload,
        )
    assert exc_cstate.value.diagnostic.code == ErrorCode.INTEGRITY

    # Fresh commit materialization binds new commit_seq/source_step and immutable mappings every time.
    ev1 = cache.materialize_candidate_eval(
        hit,
        commit_seq=1,
        source_step=1,
        candidate=cand,
        eval_protocol=proto,
        expected_alphabet_digest=AF3_ALPHABET_DIGEST,
        expected_state_ids=("s0",),
    )
    ev4 = cache.materialize_candidate_eval(
        hit,
        commit_seq=4,
        source_step=4,
        candidate=cand,
        eval_protocol=proto,
        expected_alphabet_digest=AF3_ALPHABET_DIGEST,
        expected_state_ids=("s0",),
    )
    assert ev1.commit_seq == 1 and ev1.source_step == 1 and ev1.cache_hit is True
    assert ev4.commit_seq == 4 and ev4.source_step == 4 and ev4.cache_hit is True
    assert ev1 is not ev4
    with pytest.raises(TypeError):
        ev1.distogram_refs["s0"] = "tamper"  # type: ignore[index]
    with pytest.raises(HallucinationLabError) as exc_neg:
        cache.materialize_candidate_eval(hit, commit_seq=-1, source_step=0, candidate=cand, eval_protocol=proto)
    assert exc_neg.value.diagnostic.code == ErrorCode.CONTRACT


def test_canonical_history_enforces_source_step_equals_commit_seq() -> None:
    """B6: Canonical 0..N history validator rejects source_step != commit_seq in select_final_and_best & resume."""
    import hallucination_lab.contracts as contracts

    proto = _make_protocol(direction="minimize", rng_policy="fixed")
    c0 = _make_cand_eval(0, "AAAA", 2.0, proto, source_step=0)
    c1_bad = _make_cand_eval(1, "AAAC", 1.0, proto, source_step=5)

    with pytest.raises(HallucinationLabError) as exc_sel:
        select_final_and_best([c0, c1_bad], proto, expected_alphabet_digest=AF3_ALPHABET_DIGEST)
    assert exc_sel.value.diagnostic.code == ErrorCode.INTEGRITY
    assert exc_sel.value.diagnostic.field == "source_step"

    with pytest.raises(HallucinationLabError) as exc_res:
        contracts.validate_resume_parent_history(
            [c0, c1_bad],
            proto,
            expected_last_commit_seq=1,
            expected_alphabet_digest=AF3_ALPHABET_DIGEST,
        )
    assert exc_res.value.diagnostic.code == ErrorCode.INTEGRITY
    assert exc_res.value.diagnostic.field == "source_step"

    with pytest.raises(HallucinationLabError) as exc_trk:
        ResultTracker(
            proto,
            alphabet_digest=AF3_ALPHABET_DIGEST,
            parent_history=[c0, c1_bad],
            expected_parent_last_commit=1,
        )
    assert exc_trk.value.diagnostic.code == ErrorCode.INTEGRITY
    assert exc_trk.value.diagnostic.field == "source_step"
