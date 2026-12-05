"""Exercise the AF3 pullback boundary on a small deterministic JAX trunk."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hallucination_lab.backends._af3.features import recycle_embeddings
from hallucination_lab.backends.af3 import AF3
from hallucination_lab.sequence import initial_logits, relax, validate_controls
from hallucination_lab.types import Prediction


def default_head(predicted, controls):
    pair = predicted.logits[..., 1].mean()
    sequence = predicted.sequence[:, 1].mean()
    return pair ** 2 + sequence + controls["offset"][0], {
        "pair": pair, "sequence": sequence, "tokens": predicted.token_mask.sum()}


def alternate_head(predicted, controls):
    # Both aliases of the same array must contribute their cotangents. This
    # head also reads a separate native output and an integer token feature.
    single = predicted.native["single"][predicted.residue_index, 0].mean()
    return jnp.sin(single + predicted.logits.mean()) * predicted.native["pair"].mean()


def synthetic_backend():
    backend = AF3.__new__(AF3)
    backend.design_length = 2
    backend._matmul_precision = "highest"
    backend._full_parameters = jnp.linspace(-1., 1., 60).reshape(20, 3)
    batch = {"mask": jnp.array([True, True]), "index": jnp.arange(2)}
    carrier_calls, model_keys = [], []

    def carrier(values, controls):
        carrier_calls.append(values.shape)
        return batch

    def predict(weights, values, batch, key, controls):
        jax.debug.callback(lambda k: model_keys.append(tuple(k.tolist())), key, ordered=True)
        seq = relax(values, controls)
        target = seq @ weights + jax.random.uniform(key, (2, 3))

        def body(previous, key):
            return 0.5 * previous + target, key

        single = recycle_embeddings(body, jnp.zeros_like(target), key, 2, detach=True)
        pair = single[:, None, :] * single[None, :, :]
        return Prediction(pair, jnp.array([1., 2.]), batch["mask"], batch["index"],
                          jnp.ones(2, jnp.int32), seq, {"pair": pair, "single": single})

    backend._carrier = carrier
    backend._predict = jax.jit(predict)
    backend._head = jax.jit(default_head)
    return backend, batch, carrier_calls, model_keys


@pytest.mark.parametrize("soft,hard", [(0., 0.), (1., 0.), (1., 1.)])
def test_retained_heads_match_fused_gradients_with_one_trunk_forward(key, soft, hard):
    backend, batch, carrier_calls, model_keys = synthetic_backend()
    x = initial_logits(2, seed=4)
    controls = validate_controls({"soft": soft, "hard": hard, "offset": np.array([1.], np.float32)})

    def expected(x):
        pred = backend._predict(backend._full_parameters, x, batch, key, controls)
        return default_head(pred, controls)

    def alternative(x):
        pred = backend._predict(backend._full_parameters, x, batch, key, controls)
        return alternate_head(pred, controls)

    with jax.default_matmul_precision("highest"):
        (loss, terms), grad = jax.device_get(jax.value_and_grad(expected, has_aux=True)(x))
        other_loss, other_grad = jax.device_get(jax.value_and_grad(alternative)(x))
    model_keys.clear()

    with backend.retained_prediction(x, key, controls) as step:
        value_only = step.evaluate(gradient=False)
        default = step.evaluate(prediction=True)
        other = step.evaluate(alternate_head)
        assert value_only.gradient is None and value_only.prediction is None
        assert default.prediction is not None and other.metrics == {}
        np.testing.assert_allclose([value_only.loss, default.loss], loss, rtol=1e-6)
        for name, value in terms.items():
            np.testing.assert_allclose([value_only.metrics[name], default.metrics[name]], value)
        np.testing.assert_allclose(default.gradient, grad, rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(other.loss, other_loss, rtol=1e-6)
        np.testing.assert_allclose(other.gradient, other_grad, rtol=1e-5, atol=1e-7)
        assert np.linalg.norm(other.gradient) > 0
    assert len(carrier_calls) == 1 and model_keys == [tuple(key)]
    with pytest.raises(RuntimeError, match="outside its context"):
        step.evaluate()


def test_retained_state_is_local_and_released_on_error(key):
    backend, _, carrier_calls, model_keys = synthetic_backend()
    x = initial_logits(2, seed=8)
    controls = {"offset": np.array([1.], np.float32)}
    with pytest.raises(ValueError, match="loss must be scalar"):
        with backend.retained_prediction(x, key, controls) as step:
            first = step.evaluate()
            x *= -1
            controls["offset"][0] = 100
            key[1] += 1
            repeated = step.evaluate()
            assert repeated.loss == first.loss
            np.testing.assert_array_equal(repeated.gradient, first.gradient)
            step.evaluate(lambda p, c: p.sequence)
    with pytest.raises(RuntimeError, match="outside its context"):
        step.evaluate()
    with backend.retained_prediction(x, key, controls) as second:
        assert second.evaluate().loss > 99
    assert len(carrier_calls) == 2 and model_keys == [(0, 7), (0, 8)]


def test_retained_option_requires_boolean():
    with pytest.raises(ValueError, match="retain_pullback must be boolean"):
        AF3(input_json=None, design_chain=None, objective=None, model_dir=None,
            retain_pullback="false")


@pytest.mark.parametrize("gradient", [False, True])
def test_custom_head_cannot_mutate_later_heads(key, gradient):
    backend, _, _, _ = synthetic_backend()

    def local_edits(predicted, controls):
        return predicted.native.pop("single").mean() * controls.pop("offset")[0]

    with backend.retained_prediction(initial_logits(2), key, {"offset": np.array([2.])}) as step:
        before = step.evaluate(alternate_head)
        step.evaluate(local_edits, gradient=gradient)
        after = step.evaluate(alternate_head)
        np.testing.assert_array_equal(before.gradient, after.gradient)
        assert before.loss == after.loss
        assert np.isfinite(step.evaluate().loss)
