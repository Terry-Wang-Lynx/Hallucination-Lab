"""Pure-stdlib core software primitives: alphabet, schedules, and canonical digests."""

from __future__ import annotations

import math

import pytest

from hallucination_lab.contracts import (
    HallucinationLabError,
    PrecisionPolicy,
    StepObs,
    sha256_canonical_json,
)
from hallucination_lab.engine.alphabet import (
    AA_ALPHABET_AF3,
    AF3_ALPHABET_DIGEST,
    af3_to_alphabet_permutation,
    alphabet_to_af3_permutation,
    compute_alphabet_digest,
    decode_sequence,
    encode_sequence,
    permutation_matrix_to_af3,
    validate_aa_alphabet,
)
from hallucination_lab.engine.schedule import (
    AdaptivePlateauSchedule,
    ParamCurve,
    PhasedSchedule,
    SchedulePhaseSpec,
    colabdesign_3stage_schedule,
    constant_schedule,
    deserialize_schedule_state,
    serialize_schedule_state,
    verify_schedule_state_digest,
)


def test_alphabet_validation_encoding_and_af3_permutation_bijection() -> None:
    assert len(AA_ALPHABET_AF3) == 20
    assert validate_aa_alphabet(AA_ALPHABET_AF3) == AA_ALPHABET_AF3
    assert compute_alphabet_digest(AA_ALPHABET_AF3) == AF3_ALPHABET_DIGEST

    # Reject duplicates, short alphabets, and non-standard/nucleic codes
    with pytest.raises(ValueError):
        validate_aa_alphabet(AA_ALPHABET_AF3[:-1] + ("A",))
    with pytest.raises(ValueError):
        validate_aa_alphabet(("A", "C", "G", "U"))
    with pytest.raises(ValueError):
        encode_sequence("ACX")

    # Round-trip encoding and exact permutation inverse on a reversed custom ordering
    custom = tuple(reversed(AA_ALPHABET_AF3))
    assert compute_alphabet_digest(custom) != AF3_ALPHABET_DIGEST
    sample = "ACDEFGHIKLMNPQRSTVWY"
    ids = encode_sequence(sample, custom)
    assert decode_sequence(ids, custom) == sample

    to_af3 = alphabet_to_af3_permutation(custom)
    from_af3 = af3_to_alphabet_permutation(custom)
    assert all(from_af3[to_af3[i]] == i for i in range(20))
    assert all(to_af3[from_af3[i]] == i for i in range(20))
    assert all(AA_ALPHABET_AF3[to_af3[i]] == custom[i] for i in range(20))

    mat = permutation_matrix_to_af3(custom)
    assert len(mat) == 20 and all(len(row) == 20 for row in mat)
    assert all(sum(row) == pytest.approx(1.0) for row in mat)
    assert all(sum(mat[r][c] for r in range(20)) == pytest.approx(1.0) for c in range(20))


def test_schedule_curves_closed_interval_and_presets() -> None:
    for kind in ("constant", "linear", "quadratic_decay", "cosine", "exponential"):
        end_val = 1.0 if kind == "constant" else 0.25
        curve = ParamCurve(start=1.0, end=end_val, curve=kind)  # type: ignore[arg-type]
        assert curve.evaluate(0, 4) == pytest.approx(1.0)
        assert curve.evaluate(3, 4) == pytest.approx(end_val)
        assert curve.terminal_value() == pytest.approx(end_val)

    # Closed interval [0, N]: N=3 updates -> 4 valid step states (0, 1, 2, 3), with step 3 terminal
    sched = PhasedSchedule(
        phases=(
            SchedulePhaseSpec(
                phase_id="warm",
                steps=2,
                mode="soft",
                temperature=ParamCurve(start=1.0, end=0.5, curve="linear"),
                learning_rate=0.1,
            ),
            SchedulePhaseSpec(
                phase_id="polish",
                steps=1,
                mode="hard",
                soft_weight=0.0,
                hard_weight=1.0,
                temperature=0.2,
                learning_rate=0.05,
            ),
        )
    )
    assert sched.total_steps == 3
    states = [sched.state_at(t) for t in range(4)]
    assert [s.phase_id for s in states] == ["warm", "warm", "polish", "polish"]
    assert [s.is_terminal for s in states] == [False, False, False, True]
    assert states[0].rep_params.temperature == pytest.approx(1.0)
    assert states[3].rep_params.mode == "hard"

    # Built-in preset constructors produce valid total_steps
    const_s = constant_schedule(total_steps=5, learning_rate=0.1)
    assert const_s.total_steps == 5
    cd_s = colabdesign_3stage_schedule(soft_iters=3, temp_iters=2, hard_iters=1)
    assert cd_s.total_steps == 6


def test_schedule_state_codec_and_adaptive_plateau() -> None:
    base = constant_schedule(total_steps=6, learning_rate=0.2)
    adaptive = AdaptivePlateauSchedule(base, patience=2, decay_factor=0.5, min_lr_multiplier=0.25, min_delta=1e-4)

    st = adaptive.initial_state()
    assert verify_schedule_state_digest(st) == st.schedule_digest
    roundtrip = deserialize_schedule_state(serialize_schedule_state(st))
    assert roundtrip.schedule_digest == st.schedule_digest
    assert roundtrip.step_index == st.step_index

    # Tampered serialized schedule digest must be rejected
    tampered = serialize_schedule_state(st)
    tampered["step_index"] = 999
    with pytest.raises(HallucinationLabError):
        deserialize_schedule_state(tampered)

    # Non-improving observations trigger plateau decay bounded by min_lr_multiplier
    scales = [st.opt_params["adaptive_lr_multiplier"]]
    for step in range(5):
        st = adaptive.advance(st, obs=StepObs(step_index=step, total_loss=1.0, terms={"loss": 1.0}))
        scales.append(st.opt_params["adaptive_lr_multiplier"])
    assert scales == [1.0, 1.0, 1.0, 0.5, 0.5, 0.25]
    assert st.opt_params["lr_scale"] == pytest.approx(0.25)
    assert st.opt_params["learning_rate"] == pytest.approx(0.2)


def test_canonical_json_digest_and_precision_policy_determinism() -> None:
    d1 = sha256_canonical_json({"b": 2, "a": [1, {"y": True, "x": "ok"}]})
    d2 = sha256_canonical_json({"a": [1, {"x": "ok", "y": True}], "b": 2})
    assert d1 == d2
    assert len(d1) == 64

    # Strict non-finite rejection
    with pytest.raises((ValueError, HallucinationLabError)):
        sha256_canonical_json({"bad": math.nan})
    with pytest.raises((ValueError, HallucinationLabError)):
        sha256_canonical_json({"bad": math.inf})

    # PrecisionPolicy digest deterministic and sensitive to configuration changes
    p1 = PrecisionPolicy.fp32_verification()
    p2 = PrecisionPolicy.fp32_verification()
    p3 = PrecisionPolicy.native_af3()
    assert p1.policy_digest == p2.policy_digest
    assert p1.policy_digest != p3.policy_digest
