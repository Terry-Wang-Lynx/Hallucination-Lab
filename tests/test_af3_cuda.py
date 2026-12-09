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


def test_cuda_routes_inline_homologs_and_fixed_target():
    def protein(chain, msa=""):
        return {"protein": {"id": chain, "sequence": "AG", "unpairedMsa": msa,
                            "pairedMsa": "", "templates": []}}

    target = protein("T", ">query\nAG\n>homolog\nAA\n")
    binder = protein("B", ">query\nAG\n")
    one_chain = {"sequences": [target]}
    two_chains = {"sequences": [binder, target]}
    assert af3_cuda._check_input(one_chain, "T") == "native"
    assert af3_cuda._check_input(two_chains, "B") == "native"
    assert af3_cuda._check_input({"sequences": [binder]}, "B") == "query_only"
    with pytest.raises(ValueError, match="only the fixed target"):
        af3_cuda._check_input(two_chains, "T")
    with pytest.raises(ValueError, match="unpaired MSA"):
        af3_cuda._check_input(
            {"sequences": [{"protein": {**target["protein"], "pairedMsa": ">query\nAG\n"}}]}, "T"
        )


def test_native_msa_selection_keeps_original_query_and_compacts_active_rows():
    from hallucination_lab.backends._cuda.msa import MsaRows

    mask = np.ones((33, 4), dtype=bool)
    mask[7::2] = False
    batch = {"msa_mask": mask, "msa": np.arange(mask.size).reshape(mask.shape),
             "aatype": np.arange(4), "is_protein": [True, True, False, False],
             "seq_mask": [True, True, True, False]}
    model_key = np.array([418, 9], np.uint32)
    selector = MsaRows(7)
    first_key, selected = selector.select(batch, model_key)
    assert selected[0] == 0
    assert len(np.unique(selected)) == 7
    assert mask[selected].any(axis=1).all()
    _, same_rows = selector.select(batch, model_key)
    assert selected is same_rows
    changed_key, changed_rows = selector.select(batch, np.array([418, 999], np.uint32))
    assert changed_key != first_key
    assert not np.array_equal(selected, changed_rows)
    mask = mask.copy()
    mask[selected[-1]] = False
    batch = {**batch, "msa_mask": mask}
    invalidated, replacement = selector.select(batch, model_key)
    assert invalidated != first_key
    assert mask[replacement].any(axis=1).all()
    _, all_rows = MsaRows(64).select(batch, model_key)
    np.testing.assert_array_equal(all_rows, np.flatnonzero(mask.any(axis=1)))
    broken = {**batch, "msa": batch["msa"].copy()}
    broken["msa"][0, 0] = 99
    with pytest.raises(ValueError, match="row zero"):
        selector.select(broken, model_key)


def test_native_carrier_gathers_msa_without_changing_full_profiles(monkeypatch):
    from hallucination_lab.backends._cuda import carrier

    msa = np.arange(18).reshape(6, 3)
    batch = {"aatype": np.arange(3), "msa": msa, "msa_mask": msa + 80,
             "deletion_matrix": msa + 43, "profile": np.ones((3, 31)),
             "deletion_mean": np.ones(3)}
    for gather in ("token_atoms_to_queries", "queries_to_keys", "queries_to_token_atoms",
                   "tokens_to_queries", "tokens_to_keys", "tokens_to_ligand_ligand_bonds",
                   "tokens_to_polymer_ligand_bonds"):
        batch[f"{gather}:gather_idxs"] = np.zeros((0, 2), np.int32)
        batch[f"{gather}:gather_mask"] = np.zeros((0, 2), bool)

    def inspect_features(packed, **options):
        assert not options["compact_query_only_msa"]
        return packed

    monkeypatch.setattr(carrier, "pack_af3_batch", inspect_features)
    chosen = np.array([0, 3, 4])
    packed = carrier.pack(batch, msa_rows=chosen)
    for field in ("msa", "msa_mask", "deletion_matrix"):
        np.testing.assert_array_equal(packed[field], batch[field][chosen])
    assert packed["profile"] is batch["profile"]
    assert packed["deletion_mean"] is batch["deletion_mean"]


def test_reference_cache_returns_fresh_coordinates_and_restores_native_on_error():
    from enum import IntFlag
    from types import SimpleNamespace

    from hallucination_lab.backends._cuda.reference_cache import ReferenceCache

    class Flags(IntFlag):
        AllProps = 1
        CoordsAsDouble = 2

    class Conformer:
        def __init__(self, n):
            self.xyz = np.zeros((n, 3))

        def SetAtomPosition(self, index, xyz):
            self.xyz[index] = xyz

        def GetPositions(self):
            return self.xyz.copy()

    calls = []

    def native(mol, seed, iterations, code):
        calls.append((mol, seed, iterations, code))
        conformer = Conformer(1)
        conformer.SetAtomPosition(0, (seed, 2.0, 3.0))
        return conformer

    seam = SimpleNamespace(get_random_conformer=native)
    chem = SimpleNamespace(PropertyPickleOptions=Flags, Conformer=Conformer)
    mol = SimpleNamespace(ToBinary=lambda flags: bytes([flags]))
    cache = ReferenceCache(seam, chem)
    with pytest.raises(RuntimeError, match="injected"):
        with cache.use():
            got = seam.get_random_conformer(mol, 1, None, "test")
            got.SetAtomPosition(0, (9., 9., 9.))
            np.testing.assert_array_equal(
                seam.get_random_conformer(mol, 1, None, "test").GetPositions(),
                [[1., 2., 3.]])
            assert seam.get_random_conformer(mol, 2, None, "test").GetPositions()[0, 0] == 2
            raise RuntimeError("injected")
    assert seam.get_random_conformer is native
    assert len(calls) == 2
