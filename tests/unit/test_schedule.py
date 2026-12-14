"""Unit tests for closed-interval [0, N] optimization schedules and presets."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

import dataclasses
from hallucination_lab.contracts import (
    DiscreteCandidate,
    ErrorCode,
    HallucinationLabError,
    HardDecision,
    ScheduleProtocol,
    ScheduleState,
    SeqRepresentationParams,
    StepObs,
)
from hallucination_lab.core.alphabet import AF3_ALPHABET_DIGEST
from hallucination_lab.core.schedule import (
    AdaptivePlateauSchedule,
    ParamCurve,
    PhasedSchedule,
    SchedulePhaseSpec,
    bindcraft2_3stage_schedule,
    colabdesign_3stage_schedule,
    constant_schedule,
    deserialize_schedule_state,
    get_schedule_spec_digest,
    make_schedule_state,
    serialize_schedule_state,
    switchcraft_4stage_schedule,
    validate_resumed_schedule_state,
    verify_schedule_state_digest,
)


def test_schedule_zero_jax_numpy_import() -> None:
    """Importing core.schedule MUST NOT trigger JAX, NumPy, or AF3 imports."""
    src_dir = Path(__file__).resolve().parents[2] / "src"
    code = (
        f"import json, sys; sys.path.insert(0, {str(src_dir)!r})\n"
        "import hallucination_lab.core.schedule\n"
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
    out = json.loads(proc.stdout.strip())
    assert out["forbidden"] == []


def test_param_curves_independent_closed_form() -> None:
    """Verify linear, quadratic_decay, cosine, exponential, and constant curves against closed forms."""
    steps = 5
    for conv in ("zero_to_one", "colabdesign_1based", "switchcraft_0based"):
        c_lin = ParamCurve(start=0.2, end=0.8, curve="linear", endpoint_convention=conv)
        c_quad = ParamCurve(start=1.0, end=0.01, curve="quadratic_decay", endpoint_convention=conv)
        c_cos = ParamCurve(start=2.0, end=0.5, curve="cosine", endpoint_convention=conv)
        c_exp = ParamCurve(start=1.0, end=0.01, curve="exponential", endpoint_convention=conv)
        c_const = ParamCurve(start=0.7, end=9.9, curve="constant", endpoint_convention=conv)

        for i in range(steps):
            if conv == "zero_to_one":
                u = i / (steps - 1)
            elif conv == "colabdesign_1based":
                u = (i + 1) / steps
            else:
                u = i / steps

            assert math.isclose(c_lin.evaluate(i, steps), 0.2 + 0.6 * u, rel_tol=1e-14, abs_tol=1e-14)
            assert math.isclose(c_quad.evaluate(i, steps), 0.01 + 0.99 * (1.0 - u) ** 2, rel_tol=1e-14, abs_tol=1e-14)
            assert math.isclose(
                c_cos.evaluate(i, steps), 0.5 + 0.5 * 1.5 * (1.0 + math.cos(math.pi * u)), rel_tol=1e-14, abs_tol=1e-14
            )
            assert math.isclose(c_exp.evaluate(i, steps), 1.0 * (0.01 ** u), rel_tol=1e-14, abs_tol=1e-14)
            assert math.isclose(c_const.evaluate(i, steps), 0.7, rel_tol=1e-14, abs_tol=1e-14)

    with pytest.raises(ValueError, match="Exponential"):
        ParamCurve(start=0.0, end=1.0, curve="exponential")


def test_closed_interval_zero_to_n_and_no_extra_advance() -> None:
    """Closed interval [0, N] visits k=0..N exactly once and rejects advancing past terminal S_N."""
    sched = PhasedSchedule(
        phases=(
            SchedulePhaseSpec(
                phase_id="p1",
                steps=2,
                mode="auto",
                soft_weight=ParamCurve(start=0.0, end=0.5, curve="linear", endpoint_convention="zero_to_one"),
                hard_weight=0.0,
                atomic_feature_mode="fixed_x",
                recycle_count=ParamCurve(start=0.0, end=2.0, curve="linear", endpoint_convention="zero_to_one"),
                loss_params={"w_dist": ParamCurve(start=1.0, end=2.0, curve="linear", endpoint_convention="zero_to_one")},
            ),
            SchedulePhaseSpec(
                phase_id="p2",
                steps=3,
                mode="hard",
                soft_weight=1.0,
                hard_weight=1.0,
                temperature=ParamCurve(start=1.0, end=0.05, curve="quadratic_decay", endpoint_convention="zero_to_one"),
                atomic_feature_mode="dynamic_argmax",
                recycle_count=2,
                recycle_grad_mode="last_only",
                ste_backend="identity",
            ),
        ),
        terminal_rule="last_phase_end",
    )
    assert sched.total_steps == 5

    states = [sched.initial_state()]
    for t in range(sched.total_steps):
        assert states[-1].step_index == t
        assert states[-1].is_terminal is False
        nxt = sched.advance(states[-1], obs=StepObs(step_index=t, total_loss=1.0 / (t + 1), terms={"t": 0.5}))
        states.append(nxt)

    assert len(states) == 6
    assert [s.step_index for s in states] == [0, 1, 2, 3, 4, 5]
    assert states[0].phase_id == "p1"
    assert states[0].rep_params.mode == "logits"
    assert states[0].atomic_feature_mode == "fixed_x"
    assert states[0].recycle_count == 0
    assert states[1].recycle_count == 2
    assert math.isclose(states[1].loss_params["w_dist"], 2.0, abs_tol=1e-14)
    assert states[2].phase_id == "p2"
    assert states[2].rep_params.mode == "hard"
    assert states[2].rep_params.ste_backend == "identity"
    assert states[2].atomic_feature_mode == "dynamic_argmax"
    assert states[2].recycle_grad_mode == "last_only"
    assert states[5].is_terminal is True
    assert math.isclose(states[5].rep_params.temperature, 0.05, abs_tol=1e-14)
    assert states[5].internal_state["terminal_rule"] == "last_phase_end"

    with pytest.raises(HallucinationLabError) as exc_info:
        sched.advance(states[5])
    assert exc_info.value.diagnostic.code == ErrorCode.CONTRACT

    with pytest.raises(HallucinationLabError) as exc_low:
        sched.state_at(-1)
    assert exc_low.value.diagnostic.code == ErrorCode.CONTRACT
    with pytest.raises(HallucinationLabError) as exc_high:
        sched.state_at(6)
    assert exc_high.value.diagnostic.code == ErrorCode.CONTRACT


def test_zero_step_and_explicit_terminal_rule() -> None:
    """Support N=0 (S_0 is immediately terminal) and explicit terminal_spec for N>0."""
    s_zero = constant_schedule(
        total_steps=0,
        rep_params=SeqRepresentationParams(mode="hard", soft_weight=1.0, hard_weight=1.0, ste_backend="none"),
        atomic_feature_mode="fixed_x",
    )
    assert s_zero.total_steps == 0
    s0 = s_zero.initial_state()
    assert s0.step_index == 0 and s0.is_terminal is True
    with pytest.raises(HallucinationLabError) as exc_info:
        s_zero.advance(s0)
    assert exc_info.value.diagnostic.code == ErrorCode.CONTRACT

    term_spec = SchedulePhaseSpec(
        phase_id="explicit_terminal",
        steps=1,
        mode="hard",
        soft_weight=1.0,
        hard_weight=1.0,
        temperature=0.01,
        ste_backend="none",
        token_seq_source="hard_stop",
        msa_query_source="hard_stop",
        profile_source="hard_stop",
    )
    sched_exp = PhasedSchedule(
        phases=(SchedulePhaseSpec(phase_id="opt", steps=2, mode="soft", temperature=1.0),),
        terminal_rule="explicit",
        terminal_spec=term_spec,
    )
    st2 = sched_exp.state_at(2)
    assert st2.is_terminal is True
    assert st2.phase_id == "explicit_terminal"
    assert st2.rep_params.ste_backend == "none"
    assert st2.rep_params.token_seq_source == "hard_stop"


def test_reference_presets_match_frozen_sources() -> None:
    """Verify ColabDesign@8fd167d, BindCraft2@b972681, and switchcraft@67ffc0d presets."""
    cd_false = colabdesign_3stage_schedule(soft_iters=4, temp_iters=3, hard_iters=2, pssm_hard=False, atomic_feature_mode="fixed_x")
    cd_true = colabdesign_3stage_schedule(soft_iters=4, temp_iters=3, hard_iters=2, pssm_hard=True, atomic_feature_mode="dynamic_argmax")
    assert cd_false.total_steps == 9
    s0 = cd_false.state_at(0)
    assert s0.rep_params.bias_placement == "pre_temp"
    assert s0.rep_params.discrete_projection_mode == "probs_argmax"
    assert s0.rep_params.token_seq_source == "pseudo"
    assert s0.rep_params.msa_query_source == "pseudo"
    assert s0.rep_params.profile_source == "pseudo"
    assert s0.atomic_feature_mode == "fixed_x"
    assert math.isclose(s0.rep_params.soft_weight, 1 / 4, abs_tol=1e-14)
    s3 = cd_false.state_at(3)
    assert math.isclose(s3.rep_params.soft_weight, 1.0, abs_tol=1e-14)
    assert s3.rep_params.mode == "soft"
    s4 = cd_false.state_at(4)
    expected_t = 0.01 + 0.99 * (1.0 - 1.0 / 3.0) ** 2
    assert math.isclose(s4.rep_params.temperature, expected_t, rel_tol=1e-14, abs_tol=1e-14)
    assert math.isclose(s4.opt_params["lr_scale"], expected_t, rel_tol=1e-14, abs_tol=1e-14)
    assert cd_true.state_at(0).rep_params.profile_source == "hard_ste"
    assert cd_true.state_at(0).atomic_feature_mode == "dynamic_argmax"

    bc = bindcraft2_3stage_schedule(logit_iters=2, anneal_iters=2, hard_iters=1)
    assert bc.total_steps == 5
    b0 = bc.state_at(0)
    assert b0.rep_params.bias_placement == "post_temp"
    assert b0.rep_params.discrete_projection_mode == "probs_argmax"
    assert b0.rep_params.profile_source == "hard_ste"
    assert b0.rep_params.logits_mask_zero is True
    assert math.isclose(b0.rep_params.soft_weight, 0.5, abs_tol=1e-14)
    assert math.isclose(bc.state_at(2).rep_params.temperature, 0.01 + 0.99 * (0.5 ** 2), abs_tol=1e-14)

    sc = switchcraft_4stage_schedule(warmup_iters=2, explore_iters=4, anneal_iters=4, hard_iters=1)
    assert sc.total_steps == 11
    sc_e0 = sc.state_at(2)
    assert sc_e0.rep_params.msa_query_grad is False
    assert sc_e0.rep_params.profile_grad is False
    assert sc_e0.rep_params.bias_placement == "pre_temp"
    assert math.isclose(sc_e0.rep_params.soft_weight, 0.0, abs_tol=1e-14)
    assert math.isclose(sc.state_at(3).rep_params.soft_weight, 0.25, abs_tol=1e-14)


def test_adaptive_schedule_causality_and_snapshot_resume_no_double_advance() -> None:
    """Adaptive schedule uses only causal obs (<= t), rejects future obs, and resumes without double-advance."""
    base = constant_schedule(total_steps=6, learning_rate=0.1)
    adaptive = AdaptivePlateauSchedule(base, patience=2, decay_factor=0.5, min_lr_multiplier=0.1, min_delta=1e-4)

    losses = [5.0, 5.0, 5.0, 4.0, 4.0, 4.0]
    full_states = [adaptive.initial_state()]
    for t, loss_val in enumerate(losses):
        obs = StepObs(step_index=t, total_loss=loss_val, terms={"loss": loss_val})
        full_states.append(adaptive.advance(full_states[-1], obs=obs))

    assert math.isclose(full_states[0].opt_params["lr_scale"], 1.0, abs_tol=1e-14)
    assert math.isclose(full_states[1].opt_params["lr_scale"], 1.0, abs_tol=1e-14)
    assert math.isclose(full_states[2].opt_params["lr_scale"], 1.0, abs_tol=1e-14)
    assert math.isclose(full_states[3].opt_params["lr_scale"], 0.5, abs_tol=1e-14)
    assert math.isclose(full_states[4].opt_params["lr_scale"], 0.5, abs_tol=1e-14)
    assert math.isclose(full_states[5].opt_params["lr_scale"], 0.5, abs_tol=1e-14)
    assert math.isclose(full_states[6].opt_params["lr_scale"], 0.25, abs_tol=1e-14)
    assert full_states[6].is_terminal is True

    payload = serialize_schedule_state(full_states[3])
    encoded = json.dumps(payload, allow_nan=False)
    restored_s3 = deserialize_schedule_state(json.loads(encoded))
    assert restored_s3 == full_states[3]

    resumed_tail = [restored_s3]
    for t in range(3, 6):
        obs = StepObs(step_index=t, total_loss=losses[t], terms={"loss": losses[t]})
        resumed_tail.append(adaptive.advance(resumed_tail[-1], obs=obs))
    assert resumed_tail == full_states[3:]

    with pytest.raises(HallucinationLabError) as exc_future:
        adaptive.advance(full_states[1], obs=StepObs(step_index=2, total_loss=1.0, terms={}))
    assert exc_future.value.diagnostic.code == ErrorCode.CONTRACT

    bad_payload = dict(payload)
    bad_payload["schedule_digest"] = "0" * 64
    with pytest.raises(HallucinationLabError) as exc_dig:
        deserialize_schedule_state(bad_payload)
    assert exc_dig.value.diagnostic.code == ErrorCode.INTEGRITY


def test_schedule_spec_digest_full_config_coverage_and_separation() -> None:
    """Built-in PhasedSchedule/AdaptivePlateauSchedule spec_digest covers ALL fields and differs from step digest."""
    base_phase = SchedulePhaseSpec(
        phase_id="p0",
        steps=3,
        mode="auto",
        alpha=2.0,
        temperature=ParamCurve(start=1.0, end=0.1, curve="cosine", endpoint_convention="zero_to_one"),
        soft_weight=ParamCurve(start=0.0, end=1.0, curve="linear", endpoint_convention="zero_to_one"),
        hard_weight=0.0,
        atomic_feature_mode="dynamic_argmax",
        recycle_count=1,
        recycle_grad_mode="full",
        bias_placement="pre_temp",
        discrete_projection_mode="logits_argmax",
        ste_backend="softmax",
        logits_mask_zero=True,
        token_seq_source="pseudo",
        msa_query_source="pseudo",
        profile_source="pseudo",
        msa_query_grad=True,
        profile_grad=True,
        aa_bias=None,
        allowed_aa_mask=None,
        learning_rate=0.1,
        step_scale=1.0,
        temp_lr_scaling=False,
        loss_params={"w": ParamCurve(start=1.0, end=2.0, curve="linear")},
        opt_params={"clip": 1.0},
    )
    # 1. Ensure to_spec_payload covers EVERY dataclass field of SchedulePhaseSpec!
    assert set(base_phase.to_spec_payload().keys()) == {
        f.name for f in dataclasses.fields(SchedulePhaseSpec)
    }

    # 2. Caller dict mutations after SchedulePhaseSpec construction cannot mutate frozen spec.
    raw_lp = {"w": 1.0}
    raw_op = {"clip": 2.0}
    frozen_phase = SchedulePhaseSpec(phase_id="pf", steps=2, loss_params=raw_lp, opt_params=raw_op)
    sched_frozen = PhasedSchedule(phases=(frozen_phase,))
    dig_before = sched_frozen.spec_digest
    raw_lp["w"] = 999.0
    raw_op["clip"] = -1.0
    assert sched_frozen.verify_spec_digest() == dig_before
    assert frozen_phase.loss_params["w"] == 1.0

    # 3. Changing ANY configuration knob changes PhasedSchedule.spec_digest (even when step-0 state is identical!).
    sched_ref = PhasedSchedule(phases=(base_phase,), terminal_rule="last_phase_end")
    s0 = sched_ref.initial_state()
    assert len(sched_ref.spec_digest) == 64
    assert sched_ref.spec_digest != s0.schedule_digest  # Separate from per-step schedule_digest!

    mutations: list[dict[str, object]] = [
        {"phase_id": "p_other"},
        {"steps": 4},
        {"mode": "soft", "soft_weight": 1.0},
        {"alpha": 3.0},
        {"temperature": ParamCurve(start=1.0, end=0.05, curve="cosine", endpoint_convention="zero_to_one")},
        {"temperature": ParamCurve(start=1.0, end=0.1, curve="linear", endpoint_convention="zero_to_one")},
        {"temperature": ParamCurve(start=1.0, end=0.1, curve="cosine", endpoint_convention="switchcraft_0based")},
        {"soft_weight": 1.0},
        {"hard_weight": 0.5},
        {"atomic_feature_mode": "fixed_x"},
        {"recycle_count": 2},
        {"recycle_grad_mode": "last_only"},
        {"bias_placement": "post_temp"},
        {"discrete_projection_mode": "probs_argmax"},
        {"ste_backend": "identity"},
        {"logits_mask_zero": False},
        {"token_seq_source": "soft"},
        {"msa_query_source": "pssm"},
        {"profile_source": "hard_ste"},
        {"msa_query_grad": False},
        {"profile_grad": False},
        {"learning_rate": 0.05},
        {"step_scale": 0.5},
        {"temp_lr_scaling": True},
        {"loss_params": {"w": ParamCurve(start=1.0, end=3.0, curve="linear")}},
        {"opt_params": {"clip": 2.0}},
    ]
    for patch in mutations:
        alt_phase = dataclasses.replace(base_phase, **patch)
        alt_sched = PhasedSchedule(phases=(alt_phase,), terminal_rule="last_phase_end")
        assert alt_sched.spec_digest != sched_ref.spec_digest, f"spec_digest failed to change for {patch}"

    # Terminal rule / terminal_spec changes also change spec_digest even with identical phases!
    sched_explicit_term = PhasedSchedule(
        phases=(base_phase,),
        terminal_rule="explicit",
        terminal_spec=dataclasses.replace(base_phase, phase_id="term"),
    )
    assert sched_explicit_term.spec_digest != sched_ref.spec_digest

    # 4. AdaptivePlateauSchedule.spec_digest covers base + all adaptive params.
    ad_ref = AdaptivePlateauSchedule(sched_ref, patience=3, decay_factor=0.5, min_lr_multiplier=0.05, min_delta=1e-6)
    assert ad_ref.spec_digest is not None and len(ad_ref.spec_digest) == 64
    assert ad_ref.spec_digest != sched_ref.spec_digest
    for kwargs in (
        {"patience": 4},
        {"decay_factor": 0.25},
        {"min_lr_multiplier": 0.1},
        {"min_delta": 1e-4},
    ):
        ad_alt = AdaptivePlateauSchedule(sched_ref, **kwargs)
        assert ad_alt.spec_digest != ad_ref.spec_digest
    ad_alt_base = AdaptivePlateauSchedule(sched_explicit_term, patience=3, decay_factor=0.5, min_lr_multiplier=0.05, min_delta=1e-6)
    assert ad_alt_base.spec_digest != ad_ref.spec_digest


def test_validate_resumed_schedule_state_and_custom_schedule_resumability() -> None:
    """Shared resume validator checks spec/state/HardDecision without advancing and rejects unverifiable custom schedules."""
    def _dummy_hd(step: int, sched_digest: str) -> HardDecision:
        cand = DiscreteCandidate(
            var_seqs={"v0": "AAAA"},
            state_chain_seqs={"s0": {"A": "AAAA"}},
            ligand_digests={"s0": {}},
            alphabet_digest=AF3_ALPHABET_DIGEST,
        )
        return HardDecision(
            step_index=step,
            var_hard_aa_ids={"v0": (0, 0, 0, 0)},
            discrete_candidate=cand,
            projection_mode="logits_argmax",
            schedule_digest=sched_digest,
            rng_key_digest=f"k_{step}",
        )

    # 1. PhasedSchedule valid resume + zero advance calls!
    class _SpyPhased(PhasedSchedule):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.advance_calls = 0

        def advance(self, prev_state: ScheduleState, obs: StepObs | None = None) -> ScheduleState:
            self.advance_calls += 1
            return super().advance(prev_state, obs=obs)

    p1 = SchedulePhaseSpec(phase_id="p1", steps=2, temperature=1.0, learning_rate=0.1)
    p2_a = SchedulePhaseSpec(phase_id="p2", steps=3, temperature=0.5, learning_rate=0.05)
    p2_b = SchedulePhaseSpec(phase_id="p2", steps=3, temperature=0.1, learning_rate=0.05)  # Same total_steps=5, different future phase!
    sched_a = _SpyPhased(phases=(p1, p2_a))
    sched_b = PhasedSchedule(phases=(p1, p2_b))
    assert sched_a.total_steps == sched_b.total_steps == 5
    assert sched_a.state_at(1) == sched_b.state_at(1)  # Step 1 state identical, future phase differs!

    s1 = sched_a.state_at(1)
    hd1 = _dummy_hd(1, s1.schedule_digest)
    v_state_dig, v_spec_dig = validate_resumed_schedule_state(
        sched_a,
        s1,
        saved_schedule_spec_digest=sched_a.spec_digest,
        expected_step_index=1,
        hard_decision=hd1,
        phase="test.resume",
    )
    assert v_state_dig == s1.schedule_digest
    assert v_spec_dig == sched_a.spec_digest
    assert sched_a.advance_calls == 0  # Strictly read-only, no advance!

    # Different future phase spec MUST be rejected even though total_steps and S_1 match!
    with pytest.raises(HallucinationLabError) as exc_spec:
        validate_resumed_schedule_state(
            sched_b,
            s1,
            saved_schedule_spec_digest=sched_a.spec_digest,
            expected_step_index=1,
            hard_decision=hd1,
        )
    assert exc_spec.value.diagnostic.code == ErrorCode.INTEGRITY

    # Missing saved_schedule_spec_digest rejected with CONTRACT.
    with pytest.raises(HallucinationLabError) as exc_empty_spec:
        validate_resumed_schedule_state(
            sched_a,
            s1,
            saved_schedule_spec_digest="",
            expected_step_index=1,
            hard_decision=hd1,
        )
    assert exc_empty_spec.value.diagnostic.code == ErrorCode.CONTRACT

    # Empty or tampered ScheduleState.schedule_digest rejected with INTEGRITY.
    s1_empty_dig = dataclasses.replace(s1, schedule_digest="")
    with pytest.raises(HallucinationLabError) as exc_ed:
        verify_schedule_state_digest(s1_empty_dig)
    assert exc_ed.value.diagnostic.code == ErrorCode.INTEGRITY

    s1_tampered_temp = dataclasses.replace(
        s1, rep_params=dataclasses.replace(s1.rep_params, temperature=0.99)
    )
    with pytest.raises(HallucinationLabError) as exc_tamper:
        validate_resumed_schedule_state(
            sched_a,
            s1_tampered_temp,
            saved_schedule_spec_digest=sched_a.spec_digest,
            expected_step_index=1,
        )
    assert exc_tamper.value.diagnostic.code == ErrorCode.INTEGRITY

    # Re-digested forged state that disagrees with PhasedSchedule.state_at(1) rejected with INTEGRITY!
    s1_forged_redigested = make_schedule_state(
        step_index=1,
        total_steps=5,
        is_terminal=False,
        phase_id="p1",
        rep_params=dataclasses.replace(s1.rep_params, temperature=0.77),
        atomic_feature_mode=s1.atomic_feature_mode,
        recycle_count=s1.recycle_count,
        opt_params=s1.opt_params,
    )
    with pytest.raises(HallucinationLabError) as exc_forged:
        validate_resumed_schedule_state(
            sched_a,
            s1_forged_redigested,
            saved_schedule_spec_digest=sched_a.spec_digest,
            expected_step_index=1,
            hard_decision=_dummy_hd(1, s1_forged_redigested.schedule_digest),
        )
    assert exc_forged.value.diagnostic.code == ErrorCode.INTEGRITY

    # Mismatched HardDecision.schedule_digest rejected with INTEGRITY.
    with pytest.raises(HallucinationLabError) as exc_hd:
        validate_resumed_schedule_state(
            sched_a,
            s1,
            saved_schedule_spec_digest=sched_a.spec_digest,
            expected_step_index=1,
            hard_decision=_dummy_hd(1, "wrong_schedule_digest"),
        )
    assert exc_hd.value.diagnostic.code == ErrorCode.INTEGRITY

    # 2. AdaptivePlateauSchedule valid resume preserves adaptive state and rejects forged lr_scale/plateau.
    ad = AdaptivePlateauSchedule(sched_a, patience=2, decay_factor=0.5, min_lr_multiplier=0.1, min_delta=1e-4)
    st = ad.initial_state()
    for t, loss_val in enumerate((5.0, 5.0, 5.0)):
        st = ad.advance(st, obs=StepObs(step_index=t, total_loss=loss_val, terms={"l": loss_val}))
    assert st.step_index == 3 and math.isclose(st.opt_params["lr_scale"], 0.5, abs_tol=1e-14)
    hd3 = _dummy_hd(3, st.schedule_digest)
    assert ad.spec_digest is not None
    v_ad_s, v_ad_spec = validate_resumed_schedule_state(
        ad, st, saved_schedule_spec_digest=ad.spec_digest, expected_step_index=3, hard_decision=hd3
    )
    assert v_ad_s == st.schedule_digest and v_ad_spec == ad.spec_digest

    # Forged adaptive lr_multiplier outside bounds rejected with INTEGRITY.
    bad_ad_internal = dict(st.internal_state)
    bad_ad_internal["adaptive_plateau"] = {
        "best_opt_loss": 5.0,
        "plateau_count": 0,
        "lr_multiplier": 5.0,  # > 1.0 invalid!
        "last_obs_step": 2,
    }
    st_bad_ad = make_schedule_state(
        step_index=st.step_index,
        total_steps=st.total_steps,
        is_terminal=st.is_terminal,
        phase_id=st.phase_id,
        rep_params=st.rep_params,
        atomic_feature_mode=st.atomic_feature_mode,
        recycle_count=st.recycle_count,
        loss_params=st.loss_params,
        opt_params=st.opt_params,
        internal_state=bad_ad_internal,
    )
    with pytest.raises(HallucinationLabError) as exc_bad_ad:
        validate_resumed_schedule_state(
            ad, st_bad_ad, saved_schedule_spec_digest=ad.spec_digest, expected_step_index=3
        )
    assert exc_bad_ad.value.diagnostic.code == ErrorCode.INTEGRITY

    # 3. Unsupported custom schedule without verifiable spec identity: runs anew, CANNOT resume (ErrorCode.CONTRACT)!
    class _OpaqueCustomSchedule(ScheduleProtocol):
        def __init__(self, total_steps: int, hidden_temp: float) -> None:
            self._total = total_steps
            self._temp = hidden_temp

        def __repr__(self) -> str:
            return "OpaqueCustomSchedule(fixed_repr)"  # Same repr even when hidden_temp differs!

        @property
        def total_steps(self) -> int:
            return self._total

        def initial_state(self) -> ScheduleState:
            return make_schedule_state(
                step_index=0,
                total_steps=self._total,
                is_terminal=(self._total == 0),
                phase_id="custom",
                rep_params=SeqRepresentationParams(temperature=self._temp),
                atomic_feature_mode="fixed_x",
                recycle_count=0,
            )

        def advance(self, prev_state: ScheduleState, obs: StepObs | None = None) -> ScheduleState:
            del obs
            nxt = prev_state.step_index + 1
            return make_schedule_state(
                step_index=nxt,
                total_steps=self._total,
                is_terminal=(nxt == self._total),
                phase_id="custom",
                rep_params=SeqRepresentationParams(temperature=self._temp),
                atomic_feature_mode="fixed_x",
                recycle_count=0,
            )

    custom = _OpaqueCustomSchedule(total_steps=3, hidden_temp=0.5)
    assert get_schedule_spec_digest(custom) is None  # Never infers from repr or total_steps!
    cs0 = custom.initial_state()
    cs1 = custom.advance(cs0)
    assert cs1.step_index == 1  # Can run anew cleanly.
    with pytest.raises(HallucinationLabError) as exc_custom_resume:
        validate_resumed_schedule_state(
            custom, cs1, saved_schedule_spec_digest="", expected_step_index=1
        )
    assert exc_custom_resume.value.diagnostic.code == ErrorCode.CONTRACT

    # AdaptivePlateauSchedule wrapping an unverifiable custom schedule ALSO cannot claim resumability!
    ad_custom = AdaptivePlateauSchedule(custom, patience=2)
    assert ad_custom.spec_digest is None
    assert get_schedule_spec_digest(ad_custom) is None
    acs0 = ad_custom.initial_state()
    acs1 = ad_custom.advance(acs0, obs=StepObs(step_index=0, total_loss=1.0, terms={}))
    assert acs1.step_index == 1
    with pytest.raises(HallucinationLabError) as exc_ad_custom:
        validate_resumed_schedule_state(
            ad_custom, acs1, saved_schedule_spec_digest="", expected_step_index=1
        )
    assert exc_ad_custom.value.diagnostic.code == ErrorCode.CONTRACT


def test_deserialize_schedule_state_d3_version_and_digest_negatives() -> None:
    """D3 regression: fix version NameError and strictly require non-empty verified schedule_digest."""
    sched = constant_schedule(total_steps=3, learning_rate=0.1)
    s1 = sched.state_at(1)
    valid_payload = serialize_schedule_state(s1)
    assert deserialize_schedule_state(valid_payload) == s1

    # 1. Wrong/missing/bool versions MUST raise HallucinationLabError(ErrorCode.INTEGRITY), NEVER NameError!
    for bad_ver in (999, 0, -1, None, "1", True, False):
        bad = dict(valid_payload)
        bad["version"] = bad_ver
        with pytest.raises(HallucinationLabError) as exc_v:
            deserialize_schedule_state(bad)
        assert exc_v.value.diagnostic.code == ErrorCode.INTEGRITY
        assert exc_v.value.diagnostic.field == "version"

    no_ver = dict(valid_payload)
    no_ver.pop("version")
    with pytest.raises(HallucinationLabError) as exc_nv:
        deserialize_schedule_state(no_ver)
    assert exc_nv.value.diagnostic.code == ErrorCode.INTEGRITY

    # 2. Missing, empty, None, or non-string schedule_digest MUST be rejected (NO silent bypass!).
    no_dig = dict(valid_payload)
    no_dig.pop("schedule_digest")
    with pytest.raises(HallucinationLabError) as exc_nd:
        deserialize_schedule_state(no_dig)
    assert exc_nd.value.diagnostic.code == ErrorCode.INTEGRITY
    assert exc_nd.value.diagnostic.field == "schedule_digest"

    for bad_dig in ("", None, 123, "f" * 64):
        bad = dict(valid_payload)
        bad["schedule_digest"] = bad_dig
        with pytest.raises(HallucinationLabError) as exc_bd:
            deserialize_schedule_state(bad)
        assert exc_bd.value.diagnostic.code == ErrorCode.INTEGRITY
        assert exc_bd.value.diagnostic.field == "schedule_digest"

    # 3. Tampered payload field with original digest -> ErrorCode.INTEGRITY.
    tampered = dict(valid_payload)
    tampered["phase_id"] = "tampered_phase"
    with pytest.raises(HallucinationLabError) as exc_tp:
        deserialize_schedule_state(tampered)
    assert exc_tp.value.diagnostic.code == ErrorCode.INTEGRITY

    # 4. Non-Mapping payload -> ErrorCode.CONTRACT.
    with pytest.raises(HallucinationLabError) as exc_nm:
        deserialize_schedule_state(["not", "a", "mapping"])  # type: ignore[arg-type]
    assert exc_nm.value.diagnostic.code == ErrorCode.CONTRACT
