"""The Python callback API, exercised with scalar arithmetic and no model."""

from types import SimpleNamespace

import pytest

from hallucination_lab.api.callbacks import bind_callbacks
from hallucination_lab.api.extensions import _resolve_extensions
from hallucination_lab.contracts import (
    ExtensionBindings,
    ExtensionRef,
    HallucinationLabError,
    LossInput,
    LossMetadata,
)
from hallucination_lab.engine.loss import FunctionalLoss, compute_loss


def _inputs(value, index=None):
    view = SimpleNamespace(forward_out=value, seq_binding=value)
    return LossInput(
        states={"main": view}, design_vars=None, seq_rep=None,
        sched_params={} if index is None else {"weight": 2},
        step_index=index, loss_cfg={},
    )


def test_callbacks_infer_terms_on_first_call_and_preserve_gradients():
    jax = pytest.importorskip("jax")
    calls = []

    def square(step):
        calls.append(step.index)
        assert step.input.states["main"].forward_out is step.output["main"]
        score = step.output["main"] ** 2
        return score, {"square": score}

    def linear(step):
        return step.params["weight"] * step.sequence["main"]

    original = {"eval": {"loss": {"direction": "maximize"}}}
    cfg, bound = bind_callbacks(
        original, ExtensionBindings(), loss=square, extra_loss=linear,
        eval_loss=lambda step: (step.output["main"], {"rank": 3}),
    )
    assert calls == []
    assert original == {"eval": {"loss": {"direction": "maximize"}}}
    assert cfg["eval"]["loss"]["direction"] == "maximize"

    def objective(value):
        result = compute_loss(bound.opt_loss, _inputs(value, 4), expected_dtype="float32")
        return result.total_loss, result.terms

    (total, terms), grad = jax.value_and_grad(objective, has_aux=True)(3.0)
    assert (total, terms, grad) == (15, {"square": 9, "extra_loss": 6}, 8)
    assert calls == [4]
    assert objective(1.0) == (3, {"square": 1, "extra_loss": 2})
    result = compute_loss(bound.eval_loss, _inputs(7.0))
    assert (result.total_loss, result.terms) == (7, {"rank": 3})
    assert calls == [4, 4]


def build_fixed_loss(offset):
    """A locatable, configured loss for testing the existing extension resolver."""
    import jax.numpy as jnp

    def score(inputs):
        value = jnp.asarray(inputs.loss_cfg["offset"], dtype=jnp.float32)
        return value, {"fixed": value}

    return FunctionalLoss(
        LossMetadata(
            loss_id="fixed", loss_version="1", params={"offset": offset},
            term_descriptions={"fixed": "Fixed score"}, direction="minimize",
            comparability_scope="test",
        ),
        score,
    )


def test_explicit_references_remain_resumable_until_combined_with_a_live_callback():
    pytest.importorskip("jax")
    pytest.importorskip("alphafold3")
    ref = ExtensionRef(f"{__name__}:build_fixed_loss")
    original = {"loss": {"id": "fixed", "version": "1", "params": {"offset": 3}}}
    cfg, providers = bind_callbacks(original, ExtensionBindings(), loss=ref)
    assert cfg == original and providers.opt_loss is ref
    kwargs = dict(inputs={}, need_opt_loss=True, need_optimizer=False)
    *_, resumable, reasons = _resolve_extensions(
        effective_cfg=cfg, bindings=providers, require_cross_process_locatable=True, **kwargs,
    )
    assert resumable and not reasons

    cfg, providers = bind_callbacks(cfg, providers, extra_loss=lambda step: (2, {"added": 2}))
    opt, evaluate, _, _, resumable, reasons = _resolve_extensions(
        effective_cfg=cfg, bindings=providers, **kwargs,
    )
    assert not resumable and reasons and opt is evaluate
    result = compute_loss(evaluate, _inputs(0))
    assert result.total_loss == 5
    assert result.terms == {"fixed": 3, "added": 2}
    assert result.metadata.term_descriptions["fixed"] == "Fixed score"
    with pytest.raises(HallucinationLabError, match="cross-process resume"):
        _resolve_extensions(
            effective_cfg=cfg, bindings=providers, require_cross_process_locatable=True, **kwargs,
        )


@pytest.mark.parametrize("value", [True, [3.0], 2j, (1.0,), (1.0, []), (2, {"bad": [3]})])
def test_callbacks_reject_invalid_values(value):
    pytest.importorskip("jax")
    _, bound = bind_callbacks({}, ExtensionBindings(), loss=lambda step: value)
    with pytest.raises((TypeError, ValueError), match="scalar"):
        compute_loss(bound.opt_loss, _inputs(1))


def test_term_names_are_fixed_even_after_a_scalar_and_duplicates_never_overwrite():
    pytest.importorskip("jax")
    def loss(step):
        return step.output["main"]

    _, bound = bind_callbacks({}, ExtensionBindings(), loss=loss)
    assert compute_loss(bound.opt_loss, _inputs(2)).terms == {}
    with pytest.raises(HallucinationLabError, match="Loss term mismatch"):
        compute_loss(bound.opt_loss, _inputs((3, {"new": 3})))
    with pytest.raises(HallucinationLabError, match="non-finite"):
        compute_loss(bound.opt_loss, _inputs(float("nan")), check_finite=True)
    _, combined = bind_callbacks({}, ExtensionBindings(), loss=loss, extra_loss=loss)
    with pytest.raises(ValueError, match="duplicate.*same"):
        compute_loss(combined.opt_loss, _inputs((3, {"same": 2})))


class Counter:
    def init(self, params):
        return 0

    def step(self, params, grads, state):
        return params, state + 1


def test_simple_optimizer_can_round_trip_state_and_full_protocol_is_preserved():
    pytest.importorskip("jax")
    from hallucination_lab.engine.optimizer import SGDOptimizer

    class EncodedCounter(Counter):
        def serialize_state(self, state):
            return {"count": state}

        def deserialize_state(self, payload):
            return payload["count"]

    for counter, payload in [(Counter(), 1), (EncodedCounter(), {"count": 1})]:
        cfg, bound = bind_callbacks({}, ExtensionBindings(), optimizer=counter)
        opt = bound.optimizer
        assert cfg["optimizer"]["id"] == opt.metadata.optimizer_id
        state = opt.init({}, None, None)
        _, state, _ = opt.step({}, {}, state, {}, None)
        host = opt.serialize_state(state)
        assert host == {"step": 1, "payload": payload}
        assert opt.deserialize_state(host, None, None) == state

    with pytest.raises(TypeError, match="optimizer instance"):
        bind_callbacks({}, ExtensionBindings(), optimizer=SGDOptimizer)
    optimizer = SGDOptimizer(learning_rate=0.3)
    cfg, bound = bind_callbacks({}, ExtensionBindings(), optimizer=optimizer)
    assert bound.optimizer is optimizer
    assert cfg["optimizer"]["params"]["learning_rate"] == 0.3


def test_optimizer_rejects_partial_state_codec_or_invalid_return():
    counter = Counter()
    counter.serialize_state = lambda state: state
    with pytest.raises(TypeError, match="deserialize_state"):
        bind_callbacks({}, ExtensionBindings(), optimizer=counter)
    broken = Counter()
    broken.step = lambda params, grads, state: params
    _, bound = bind_callbacks({}, ExtensionBindings(), optimizer=broken)
    with pytest.raises(TypeError, match="new_params, new_state"):
        bound.optimizer.step({}, {}, bound.optimizer.init({}, None, None), {}, None)
