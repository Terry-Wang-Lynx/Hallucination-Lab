"""Fixed-key hard scoring is independent of the training trajectory."""
import numpy as np
import pytest

from hallucination_lab import Evaluation
from hallucination_lab.assessment import score_hard_candidates
from hallucination_lab.sequence import decode


class CountingBackend:
    design_length = 1
    metadata = {"backend": "counting-fixture"}

    def __init__(self):
        self.calls = []

    def evaluate(self, logits, key, controls, *, gradient):
        assert not gradient
        assert controls["hard"] == controls["soft"] == 1
        np.testing.assert_array_equal(logits, np.eye(20, dtype=np.float32)[logits.argmax(-1)])
        self.calls.append((decode(logits), key.tolist()))
        loss = float(logits.argmax()) + float(key[1])
        return Evaluation(loss, {"term": loss})


def test_hard_candidates_share_only_current_inputs_and_keep_labels():
    backend = CountingBackend()
    eye = np.eye(20, dtype=np.float32)
    candidates = {"endpoint": eye[[1]], "other": eye[[0]], "tie": eye[[0]] * 3}
    key = np.array([1, 2], dtype=np.uint32)
    result = score_hard_candidates(backend, candidates, key=key, objective_id="quadratic-test")
    assert result["backend"] == backend.metadata and result["objective_id"] == "quadratic-test"
    assert backend.calls == [("R", [1, 2]), ("A", [1, 2])]
    assert result["best"] == "other" and result["unique_evaluations"] == 2
    a, b = (result["candidates"][n] for n in ("other", "tie"))
    assert a["source_logits_sha256"] != b["source_logits_sha256"]
    assert a["hard_input_sha256"] == b["hard_input_sha256"]
    assert result["candidates"]["endpoint"]["loss"] == 3.
    assert a["loss"] == b["loss"] == 2.
    key[1] = 7
    second = score_hard_candidates(backend, candidates, key=key)
    assert second["candidates"]["other"]["loss"] == 7. and len(backend.calls) == 4


def test_all_identities_checked_before_scoring():
    class Biased(CountingBackend):
        def sequence_from_logits(self, values, controls):
            biased = values.copy()
            biased[0, 1] += 1.5
            return decode(biased)

    backend = Biased()
    eye = np.eye(20, dtype=np.float32)
    with pytest.raises(ValueError, match="One-hot conversion"):
        score_hard_candidates(backend, {"valid": eye[[1]], "mismatch": eye[[0]] * 3},
                              key=np.zeros(2, np.uint32))
    assert backend.calls == []


def test_nonfinite_scores_fail():
    class Broken(CountingBackend):
        def evaluate(self, *args, **kwargs):
            return Evaluation(float("nan"), {})

    with pytest.raises(FloatingPointError, match="Nonfinite"):
        score_hard_candidates(Broken(), {"x": np.zeros((1, 20))}, key=np.zeros(2, np.uint32))
