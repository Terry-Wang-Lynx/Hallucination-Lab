"""Checks against closed-form derivatives and numerical boundaries.

The hard forward has a discrete argmax. Its surrogate derivative is
defined by the selected proxy and cannot be checked by differencing argmax.
"""

import math
import sys
from dataclasses import replace

import numpy as np
import pytest

from hallucination_lab.contracts import (
    DesignBinding,
    DesignSpace,
    EvalProtocol,
    HallucinationLabError,
    LossMetadata,
    LossOutput,
    PrecisionPolicy,
    SeqRepresentationParams,
)
from hallucination_lab.engine.alphabet import AA_ALPHABET_AF3, AF3_ALPHABET_DIGEST
from hallucination_lab.engine.loss import FunctionalLoss, validate_loss_output
from hallucination_lab.engine.schedule import (
    AdaptivePlateauSchedule,
    ParamCurve,
    PhasedSchedule,
    SchedulePhaseSpec,
    constant_schedule,
)


def _space():
    return DesignSpace(vars={"x": 1}, aa_alphabet=AA_ALPHABET_AF3, alphabet_digest=AF3_ALPHABET_DIGEST)


def test_index_and_representation_types_cannot_silently_change_the_problem():
    for invalid in (True, -0.5, "1"):
        with pytest.raises(ValueError, match="var_indices"):
            DesignBinding(var_id="x", chain_id="a", var_indices=(invalid,), residue_indices=(0,))
    with pytest.raises(TypeError, match="msa_query_grad"):
        SeqRepresentationParams(msa_query_grad="false")
    with pytest.raises(ValueError, match="mode"):
        SeqRepresentationParams(mode="unknown")


def _score_metadata():
    return LossMetadata(
        loss_id="score",
        loss_version="1",
        comparability_scope="test",
        params={"flag": True},
        term_descriptions={},
        direction="minimize",
    )


@pytest.mark.usefixtures("af3")
def test_eval_protocol_distinguishes_boolean_and_numeric_loss_parameters():
    from hallucination_lab.engine.loop import validate_eval_loss_matches_protocol

    meta = _score_metadata()
    proto = EvalProtocol(
        loss_id="score",
        loss_version="1",
        comparability_scope="test",
        loss_params={"flag": 1},
        eval_direction="minimize",
        eval_rng_policy="fixed",
        precision_policy=PrecisionPolicy.fp32_verification(),
        recycle_count=0,
        atomic_feature_mode="fixed_x",
    )
    loss = FunctionalLoss(meta, lambda _: (np.asarray(0.0), {}))
    with pytest.raises(HallucinationLabError, match="loss_params mismatch"):
        validate_eval_loss_matches_protocol(loss, proto)


def test_loss_output_distinguishes_boolean_and_numeric_loss_parameters():
    meta = _score_metadata()
    output = LossOutput(total_loss=np.asarray(0.0), terms={}, metadata=replace(meta, params={"flag": 1}))
    with pytest.raises(HallucinationLabError, match="LossOutput.metadata"):
        validate_loss_output(output, expected_metadata=meta)


def test_schedule_preserves_endpoints_and_rejects_invalid_update_counts():
    for invalid in (1.9, True):
        with pytest.raises(ValueError, match="patience"):
            AdaptivePlateauSchedule(constant_schedule(total_steps=3), patience=invalid)
    for invalid in (-1, 0.1, False):
        with pytest.raises(ValueError, match="total_steps"):
            constant_schedule(total_steps=invalid)
    for invalid in (-0.4, 1.9, True):
        with pytest.raises(ValueError, match="recycle_count"):
            constant_schedule(total_steps=1, recycle_count=invalid)
    phase = SchedulePhaseSpec(phase_id="ramp", steps=3, recycle_count=ParamCurve(start=0, end=3))
    schedule = PhasedSchedule(phases=[phase])
    assert [schedule.state_at(i).recycle_count for i in range(4)] == [0, 2, 3, 3]
    assert constant_schedule(total_steps=0).initial_state().is_terminal
    assert ParamCurve(start=1.0, end=1e-24).terminal_value() == 1e-24
    assert ParamCurve(start=1e-200, end=1e200, curve="exponential").eval_progress(0.5) == 1.0


@pytest.mark.parametrize(
    "kind,start,end,progress,expected",
    [
        ("linear", 1e308, -1e308, 0.5, 0.0),
        ("quadratic_decay", 1e308, -1e308, 0.5, -5e307),
        ("cosine", 1e308, -1e308, 0.5, 0.0),
        ("exponential", 1e300, 3e-24, 0.5, math.sqrt(3e276)),
        # sin(x)^2 differs from x^2 by less than a double ulp at these angles.
        ("cosine", 0, 1, 2**-32, (math.pi * 2**-33) ** 2),
        ("cosine", 0, 2.0**1000, 2**-600, math.pi**2 * 2**-202),
        ("cosine", 1, 0, 1 - 2**-32, (math.pi * 2**-33) ** 2),
        ("quadratic_decay", 0, 1, 2**-55, 2**-54),
        ("linear", 1, 2**-54, 1 - 2**-53, 3 * 2**-54),
    ],
)
def test_curve_stability(kind, start, end, progress, expected):
    curve = ParamCurve(start=start, end=end, curve=kind)
    assert curve.eval_progress(0.0) == start
    assert curve.eval_progress(1.0) == end
    assert math.isclose(curve.eval_progress(progress), expected, rel_tol=2e-13)


def test_exponential_curve_at_float_limit():
    limit = sys.float_info.max
    curve = ParamCurve(start=0.75 * limit, end=limit, curve="exponential")
    assert curve.eval_progress(math.nextafter(1.0, 0.0)) == limit


def test_schedule_rejects_string_flags():
    state = constant_schedule(total_steps=1).initial_state()
    for name in ("msa_query_grad", "profile_grad", "logits_mask_zero"):
        with pytest.raises(TypeError, match=name):
            replace(state.rep_params, **{name: "false"})


def test_optimizer_flags_do_not_treat_false_strings_as_true():
    from hallucination_lab.engine.optimizer import AdamOptimizer, SGDOptimizer

    for name in ("norm_seq_grad", "decoupled_weight_decay"):
        with pytest.raises(ValueError, match=name):
            AdamOptimizer(**{name: "false"})
    for name in ("norm_seq_grad", "nesterov"):
        with pytest.raises(ValueError, match=name):
            SGDOptimizer(momentum=0.5, **{name: "false"})


def test_hard_projection_rejects_overflow_before_a_forbidden_tie():
    import jax.numpy as jnp

    from hallucination_lab.engine.representation import SequenceRepresentation

    space = _space()
    params = SeqRepresentationParams(allowed_aa_mask={"x": np.arange(20)[None, :] > 0})
    state = constant_schedule(total_steps=0, rep_params=params).initial_state()
    variables = {"x": jnp.full((1, 20), -3e38, dtype=jnp.float32)}
    with pytest.raises(HallucinationLabError, match="scaled logits"):
        SequenceRepresentation(space).project_hard(variables, space, {}, {}, state, None)


def test_masked_hard_channel_uses_the_selected_proxy_jacobian():
    import jax
    import jax.numpy as jnp

    from hallucination_lab.engine.representation import SequenceRepresentation

    space = _space()
    rep = SequenceRepresentation(space)
    x = jnp.linspace(-0.5, 0.5, 20)[None, :]
    cotangent = jnp.sin(jnp.arange(20, dtype=x.dtype))[None, :]
    mask = np.arange(20)[None, :] < 12
    z = np.asarray(x, dtype=np.float64) * 3
    exp = np.where(mask, np.exp(z), 0)
    p = exp / exp.sum()
    jacobian_product = 3 * p * (cotangent - np.sum(p * np.asarray(cotangent)))
    for proxy, expected in (
        ("softmax", jacobian_product),
        ("identity", np.where(mask, cotangent, 0)),
        ("none", np.zeros_like(x)),
    ):
        params = SeqRepresentationParams(
            mode="hard",
            alpha=1.5,
            temperature=0.5,
            hard_weight=1.0,
            ste_backend=proxy,
            allowed_aa_mask={"x": mask},
        )
        state = constant_schedule(total_steps=1, rep_params=params).initial_state()
        hard = rep.project_hard({"x": x}, space, {}, {}, state, None)

        def channel(values):
            return rep.apply({"x": values}, state, hard).token_seq["x"]

        primal, pullback = jax.vjp(channel, x)
        np.testing.assert_array_equal(primal, np.eye(20)[[11]])
        np.testing.assert_allclose(pullback(cotangent)[0], expected, rtol=1e-5, atol=1e-7)


def test_zero_gradient_stays_zero_when_epsilon_underflows():
    import jax.numpy as jnp

    from hallucination_lab.engine.optimizer import normalize_sequence_gradient

    zero = jnp.zeros((1, 20), dtype=jnp.float32)
    for scope in ("per_var", "global"):
        normalized = normalize_sequence_gradient({"x": zero}, scope=scope, eps=1e-46)
        np.testing.assert_array_equal(normalized["x"], zero)


def test_norm_and_adam_cannot_hide_overflow_as_a_zero_update():
    import jax.numpy as jnp

    from hallucination_lab.engine.optimizer import (
        AdamOptimizer,
        normalize_sequence_gradient,
    )

    x = jnp.ones((1, 20), dtype=jnp.float32)
    for scale in (1e-25, 1e21):
        for scope in ("global", "per_var"):
            value = normalize_sequence_gradient({"x": x * scale}, scope=scope)["x"]
            expected = scale / (math.sqrt(20) * scale + 1e-7)
            np.testing.assert_allclose(value, expected, rtol=1e-6, atol=0.0)
    adam = AdamOptimizer()
    state = adam.init({"x": x}, _space(), PrecisionPolicy.fp32_verification())
    with pytest.raises(HallucinationLabError, match="second moment"):
        adam.step({"x": x}, {"x": x * 1e21}, state, {}, None)
    with pytest.raises(HallucinationLabError, match="underflow"):
        AdamOptimizer(eps=1e-26).step({"x": x}, {"x": x * 1e-23}, state, {}, None)


def test_failed_custom_step_preserves_the_committed_optimizer_state():
    from hallucination_lab.engine.optimizer import SGDOptimizer, checked_optimizer_step

    class Mutating(SGDOptimizer):
        def step(self, variables, grads, state, *args, **kwargs):
            state.payload["counter"][0] += 1
            raise RuntimeError("interrupted")

    optimizer = Mutating()
    saved = optimizer._initial_state(counter=[0])
    with pytest.raises(RuntimeError, match="interrupted"):
        checked_optimizer_step(
            optimizer, {}, {}, saved, {}, None,
            design_space=_space(), precision_policy=PrecisionPolicy.fp32_verification(),
        )
    assert saved.payload["counter"] == [0]


def test_loss_term_precision_matches_the_total():
    meta = replace(_score_metadata(), term_descriptions={"term": "Example"})
    output = LossOutput(total_loss=np.float32(1), terms={"term": np.float64(1)}, metadata=meta)
    with pytest.raises(HallucinationLabError, match="term"):
        validate_loss_output(output, expected_dtype="float32")
