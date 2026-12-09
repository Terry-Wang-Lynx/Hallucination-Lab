"""CPU coverage for the native AF3 backend's objective/gradient boundary."""
import numpy as np
import pytest

from hallucination_lab.backends import af3_cuda
from hallucination_lab.types import Prediction


def _prediction(raw, pseudo):
    n = raw.shape[0]
    return Prediction(raw, np.zeros(63), np.ones(n), np.arange(n), np.zeros(n), pseudo, {})


def test_cuda_objective_includes_both_gradient_paths():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    logits = jnp.arange(20, dtype=jnp.float32)[None, :] / 20
    pseudo, pullback = jax.vjp(jax.nn.softmax, logits)
    raw = jnp.reshape(pseudo.sum(), (1, 1, 1))
    calls = []

    def native_backward(cot):
        calls.append(cot.copy())
        return {"grad_pseudo20": np.full((1, 20), cot.item(), dtype=np.float32)
                * np.arange(20, dtype=np.float32)}

    def objective(p, _):
        direct = p.sequence[0, 1]
        return 2 * p.logits[0, 0, 0] + direct, {"direct": direct}

    loss, metrics, grad = af3_cuda._evaluate_head(
        objective, _prediction, raw, pseudo, {}, pullback, native_backward)
    expected = jax.grad(lambda z: (2 * jnp.arange(20) * jax.nn.softmax(z)).sum()
                        + jax.nn.softmax(z)[0, 1])(logits)
    assert len(calls) == 1 and calls[0].item() == 2
    np.testing.assert_allclose(loss, 2 + metrics["direct"])
    np.testing.assert_allclose(grad, expected, atol=2e-6)


def test_cuda_skips_native_backward_for_direct_objective_and_scoring_only():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    pseudo, pullback = jax.vjp(jax.nn.softmax, jnp.zeros((1, 20), dtype=jnp.float32))

    def no_backward(_):
        raise AssertionError("Zero distogram cotangent does not need a CUDA backward pass")

    for gradient in (False, True):
        _, _, grad = af3_cuda._evaluate_head(lambda p, _: p.sequence[0, 0],
                                            _prediction, np.zeros((1, 1, 1), np.float32),
                                            pseudo, {}, pullback if gradient else None, no_backward)
        if gradient:
            assert grad.shape == (1, 20)
            assert float(grad[0, 0]) > 0
        else:
            assert grad is None


def test_cuda_scope_checks_ligand_and_templates_before_initializing():
    protein = {"protein": {"id": "A", "sequence": "AG", "templates": []}}
    ligand = {"ligand": {"id": "B", "ccdCodes": ["RIB"]}}
    af3_cuda._check_input({"sequences": [protein, ligand]})
    with pytest.raises(ValueError, match="empty templates"):
        af3_cuda._check_input({"sequences": [{"protein": dict(protein["protein"], templates=[{}])}]})
    with pytest.raises(ValueError, match="single copy"):
        af3_cuda._check_input({"sequences": [protein, {"ligand": dict(ligand["ligand"], id=["B", "C"])}]})
