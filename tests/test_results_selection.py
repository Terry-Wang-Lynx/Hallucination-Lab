"""Synthetic final/best selection, tie-breaking, dedup cache, and resume history tests."""

from __future__ import annotations

import math

import pytest

from hallucination_lab.contracts import (
    ErrorCode,
    HallucinationLabError,
    RunStatus,
    sha256_canonical_json,
)
from hallucination_lab.engine.alphabet import AF3_ALPHABET_DIGEST
from hallucination_lab.results import (
    HardEvalDedupCache,
    HardEvalPayload,
    ResultTracker,
    is_better_candidate,
    select_final_and_best,
    validate_resume_parent_history,
)


@pytest.mark.parametrize(
    ("direction", "scores", "expected_best_seq"),
    [
        ("minimize", (2.0, 0.7, 1.3, 0.9), 1),
        ("maximize", (0.5, 1.8, 1.2, 2.4), 3),
    ],
)
def test_select_final_and_best_direction(
    eval_protocol_factory,
    candidate_eval_factory,
    direction: str,
    scores: tuple[float, ...],
    expected_best_seq: int,
) -> None:
    proto = eval_protocol_factory(direction=direction)
    seqs = ("AC", "AD", "AE", "AF")
    history = [
        candidate_eval_factory(commit_seq=i, seq=s, score=sc, proto=proto)
        for i, (s, sc) in enumerate(zip(seqs, scores))
    ]
    final_ev, best_ev = select_final_and_best(
        history,
        proto,
        expected_alphabet_digest=AF3_ALPHABET_DIGEST,
        expected_state_ids=("state_0",),
    )
    assert final_ev.commit_seq == len(scores) - 1
    assert best_ev.commit_seq == expected_best_seq


def test_earliest_commit_tie_break_single_run_and_resume(
    eval_protocol_factory,
    candidate_eval_factory,
) -> None:
    proto = eval_protocol_factory(direction="minimize")
    e0 = candidate_eval_factory(commit_seq=0, seq="AC", score=1.0, proto=proto)
    e1 = candidate_eval_factory(commit_seq=1, seq="AD", score=0.5, proto=proto)
    e2 = candidate_eval_factory(commit_seq=2, seq="AE", score=0.5, proto=proto)

    assert not is_better_candidate(e2, e1)
    assert is_better_candidate(e1, e0)

    final_ev, best_ev = select_final_and_best([e0, e1, e2], proto)
    assert final_ev.commit_seq == 2
    assert best_ev.commit_seq == 1

    # Resume with parent history [e0, e1] and append another tied score at commit 2 -> still selects commit 1
    tracker = ResultTracker(
        proto,
        alphabet_digest=AF3_ALPHABET_DIGEST,
        parent_history=[e0, e1],
        expected_parent_last_commit=1,
        expected_state_ids=("state_0",),
        snapshot_final_eval=e1,
        snapshot_best_eval=e1,
    )
    tracker.record_commit(e2)
    final_res, best_res, diag = tracker.build_results(RunStatus.COMPLETED, expected_last_commit_seq=2)
    assert diag is None
    assert final_res is not None and final_res.commit_seq == 2
    assert best_res is not None and best_res.commit_seq == 1


def test_reject_non_finite_scores_and_protocol_mismatch(
    eval_protocol_factory,
    candidate_eval_factory,
) -> None:
    proto_a = eval_protocol_factory(direction="minimize", scope="scope.a")
    proto_b = eval_protocol_factory(direction="minimize", scope="scope.b")

    # Non-finite eval score rejected on CandidateEval creation or selection
    with pytest.raises((HallucinationLabError, ValueError)):
        bad = candidate_eval_factory(commit_seq=0, seq="AC", score=math.nan, proto=proto_a)
        select_final_and_best([bad], proto_a)

    # Protocol digest mismatch rejected
    ev_b = candidate_eval_factory(commit_seq=0, seq="AC", score=1.0, proto=proto_b)
    with pytest.raises(HallucinationLabError) as exc_p:
        select_final_and_best([ev_b], proto_a)
    assert exc_p.value.diagnostic.code in (ErrorCode.CONTRACT, ErrorCode.INTEGRITY)


def test_hard_eval_dedup_cache_hit_miss_and_rng_policy(
    eval_protocol_factory,
    candidate_factory,
) -> None:
    fixed_proto = eval_protocol_factory(eval_rng_policy="fixed")
    per_step_proto = eval_protocol_factory(eval_rng_policy="per_step")
    assert HardEvalDedupCache.is_cacheable(fixed_proto) is True
    assert HardEvalDedupCache.is_cacheable(per_step_proto) is False

    cache = HardEvalDedupCache()
    cand_a = candidate_factory("AC")
    cand_b = candidate_factory("AD")
    payload = HardEvalPayload(
        eval_score=0.42,
        eval_terms={"loss": 0.42},
        topology_digests={"state_0": sha256_canonical_json({"topo": "state_0"})},
        atom_map_digests={"state_0": sha256_canonical_json({"atom": "AC"})},
        identity_digests={"state_0": sha256_canonical_json({"ident": "AC"})},
        distogram_refs={},
    )
    cache.put(tier0_key="t0", eval_protocol=fixed_proto, eval_rng_identity="rng0", candidate=cand_a, payload=payload)

    hit = cache.get(tier0_key="t0", eval_protocol=fixed_proto, eval_rng_identity="rng0", candidate=cand_a)
    assert hit is not None and hit.eval_score == pytest.approx(0.42)
    assert cache.get(tier0_key="t0", eval_protocol=fixed_proto, eval_rng_identity="rng0", candidate=cand_b) is None
    assert cache.get(tier0_key="t0", eval_protocol=fixed_proto, eval_rng_identity="rng1", candidate=cand_a) is None

    ev = HardEvalDedupCache.materialize_candidate_eval(
        hit,
        commit_seq=3,
        source_step=3,
        candidate=cand_a,
        eval_protocol=fixed_proto,
        expected_alphabet_digest=AF3_ALPHABET_DIGEST,
        expected_state_ids=("state_0",),
    )
    assert ev.cache_hit is True
    assert ev.commit_seq == 3
    assert ev.eval_score == pytest.approx(0.42)


def test_validate_resume_parent_history_rejects_gaps_and_tampered_best(
    eval_protocol_factory,
    candidate_eval_factory,
) -> None:
    proto = eval_protocol_factory(direction="minimize")
    e0 = candidate_eval_factory(commit_seq=0, seq="AC", score=1.0, proto=proto)
    e1 = candidate_eval_factory(commit_seq=1, seq="AD", score=0.4, proto=proto)
    e2_gap = candidate_eval_factory(commit_seq=2, seq="AE", score=0.8, proto=proto)

    # Missing commit 1 in parent history -> rejected
    with pytest.raises(HallucinationLabError):
        validate_resume_parent_history([e0, e2_gap], proto, expected_last_commit_seq=2)

    # Snapshot claims wrong best commit -> rejected
    with pytest.raises(HallucinationLabError):
        validate_resume_parent_history(
            [e0, e1],
            proto,
            expected_last_commit_seq=1,
            snapshot_final_eval=e1,
            snapshot_best_eval=e0,
        )
