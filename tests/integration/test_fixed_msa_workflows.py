"""End-to-end CPU integration tests for model.msa_sampling = af3 | fixed.

Covers:
1. Core engine/backward/loss: Joint vs Two-Pass VJP parity on 2-state over-budget MSA,
   HardEvalDedupCache isolation, adapter validation (plus legacy compatibility), in-memory
   resume continuity & strategy-change rejection, and non-MSA RNG remaining active.
2. Unified Python API & CLI parity: check, score (same-seed repeatability and cross-eval_seed
   background invariance), run, status, export (summary.json + report.md), CLI --set (quoted &
   unquoted + invalid value rejection), and independent audit verification of recorded
   msa_selection metadata.
3. Cross-process OS subprocess continuous vs checkpoint+stop+resume continuity with
   row-and-order-sensitive MsaAwareCpuAdapter proving identical MSA inputs across processes.
4. Strict resume incompatibility rejection (af3<->fixed adapter, mismatched num_msa,
   tampered resolved_config/problem_spec/snapshot, and legacy snapshot missing msa_sampling)
   with zero partial output_dir creation.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hallucination_lab import ExtensionBindings, ExtensionRef, Request, check, export, resume, run, score, status
from hallucination_lab.contracts import (
    DesignBinding,
    ErrorCode,
    EvalProtocol,
    HallucinationLabError,
    HardEvalDedupCache,
    LossMetadata,
    PrecisionPolicy,
    canonical_typed_json_equal,
    derive_fixed_msa_seed,
)
from hallucination_lab.core.backward import BackwardEngine
from hallucination_lab.core.engine import InMemoryHooks, evaluate_hard_candidate, run_loop
from hallucination_lab.core.features import FeatureStrategy, make_step_masks
from hallucination_lab.core.inputs import InputPrepare, ProblemInputSpec, ProteinChainInput, StateInputSpec
from hallucination_lab.core.loss import FunctionalLoss, validate_adapter_msa_sampling
from hallucination_lab.core.multistate import MultistateBinder
from hallucination_lab.core.optimizer import AdamOptimizer
from hallucination_lab.core.representation import SequenceRepresentation
from hallucination_lab.api import _prepare_resume_components
from hallucination_lab.core.schedule import PhasedSchedule, SchedulePhaseSpec
from hallucination_lab.runtime import prepare_and_verify_resume_state
from hallucination_lab.storage import load_run_state
from tests.m4_fixtures.adapter import ContractCpuAdapter
from tests.m4_fixtures.configs import (
    assert_diagnostic_redacted,
    make_compact_single_state_config,
    normalize_receipt_for_parity,
    snapshot_tree_hashes,
    write_toml_config,
)
from tests.m4_fixtures.extensions import make_pure_hard_loss
from tests.m4_fixtures.fixed_msa_adapter import MsaAwareCpuAdapter

SOURCE_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = SOURCE_ROOT / "src"
PURE_HARD_LOSS_REF = "tests.m4_fixtures.extensions:make_pure_hard_loss"
_AA = "ACDEFGHIKLMNPQRSTVWY"


def _make_overbudget_a3m(seq: str, n_hom: int = 12, tag: str = "h") -> str:
    lines = [">q", seq]
    L = len(seq)
    for i in range(n_hom):
        c = list(seq)
        c[i % L] = _AA[(i * 5 + 2) % 20]
        c[(i * 3 + 1) % L] = "-" if i % 4 == 3 else _AA[(i * 7 + 1) % 20]
        p = (i % (L - 1)) + 1
        lines.extend([f">{tag}_{i:02d}", "".join(c[:p]) + ("a" * ((i % 3) + 1)) + "".join(c[p:])])
    return "\n".join(lines) + "\n"


def _cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
    pp = [str(SRC_DIR), str(SOURCE_ROOT)]
    if env.get("PYTHONPATH"):
        pp.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pp)
    return env


def _run_cli(args: Sequence[str], *, adapter_spec: Mapping[str, Any] | None = None, timeout_s: float = 90.0) -> subprocess.CompletedProcess[str]:
    if adapter_spec is None:
        cmd = [sys.executable, "-m", "hallucination_lab", *args]
    else:
        cmd = [sys.executable, "-m", "tests.m4_fixtures.fixed_msa_adapter", "--adapter-spec", json.dumps(dict(adapter_spec)), "--", *args]
    return subprocess.run(cmd, cwd=str(SOURCE_ROOT), env=_cpu_env(), text=True, capture_output=True, timeout=timeout_s)


def _spawn_worker_cli(args: Sequence[str], *, adapter_spec: Mapping[str, Any]) -> subprocess.Popen[str]:
    cmd = [sys.executable, "-m", "tests.m4_fixtures.fixed_msa_adapter", "--adapter-spec", json.dumps(dict(adapter_spec)), "--", *args]
    return subprocess.Popen(cmd, cwd=str(SOURCE_ROOT), env=_cpu_env(), text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _parse_json(raw: str) -> dict[str, Any]:
    text = raw.strip()
    assert text, "Expected JSON output"
    obj, end = json.JSONDecoder().raw_decode(text)
    assert not text[end:].strip(), f"Trailing output: {text[end:]!r}"
    assert isinstance(obj, dict)
    return obj


def _make_multistate_config(
    tmp_path: Path,
    *,
    msa_sampling: str | None = "fixed",
    num_msa: int = 5,
    total_steps: int = 4,
    root_seed: int = 31,
    eval_rng_policy: str = "fixed",
) -> tuple[dict[str, Any], Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    a3m_s0 = tmp_path / "s0.a3m"
    a3m_s1 = tmp_path / "s1.a3m"
    a3m_s0.write_text(_make_overbudget_a3m("ACDEFG", 12, "s0"), encoding="utf-8")
    a3m_s1.write_text(_make_overbudget_a3m("ACDEFG", 12, "s1"), encoding="utf-8")
    weights = tmp_path / "dummy_weights.bin"
    weights.write_bytes(b"synthetic-cpu-test-weights")

    cfg = make_compact_single_state_config(
        total_steps=total_steps,
        root_seed=root_seed,
        eval_seed=root_seed,
        eval_rng_policy=eval_rng_policy,
        weights_path=str(weights),
        retain_distograms=True,
    )
    cfg["model"]["num_msa"] = num_msa
    if msa_sampling is not None:
        cfg["model"]["msa_sampling"] = msa_sampling
    for ph in cfg["schedule"]["phases"]:
        ph["recycle_count"] = 1
    cfg["eval"]["recycle_count"] = 1

    st0 = cfg["problem"]["states"][0]
    st0["state_id"] = "state_a"
    st0["msa_crop_size"] = 16
    st0["chains"][0]["unpaired_msa_path"] = str(a3m_s0)

    st1 = copy.deepcopy(st0)
    st1["state_id"] = "state_b"
    st1["feature_seed"] = 19
    st1["chains"][0]["unpaired_msa_path"] = str(a3m_s1)
    cfg["problem"]["states"] = [st0, st1]

    toml_path = write_toml_config(tmp_path / f"cfg_{msa_sampling or 'default'}.toml", cfg)
    return cfg, toml_path


# ---------------------------------------------------------------------------
# 1. Core Engine: Joint vs Two-Pass VJP, Dedup Cache, In-Memory Resume & Non-MSA RNG
# ---------------------------------------------------------------------------

def test_engine_joint_vs_twopass_dedup_cache_inmemory_resume_and_non_msa_rng() -> None:
    a3m_a = _make_overbudget_a3m("ACDEFG", 12, "a")
    a3m_b = _make_overbudget_a3m("ACDEFG", 12, "b")

    def _prep(mode: str, num_msa: int = 5):
        return InputPrepare().prepare(
            ProblemInputSpec(
                states=[
                    StateInputSpec(
                        state_id="sa",
                        chains=[ProteinChainInput(chain_id="A", sequence="ACDEFG", unpaired_msa=a3m_a)],
                        design_bindings=[DesignBinding(var_id="v0", var_indices=(0, 1, 2), chain_id="A", residue_indices=(1, 2, 3))],
                        token_buckets=(8,),
                        msa_crop_size=16,
                    ),
                    StateInputSpec(
                        state_id="sb",
                        chains=[ProteinChainInput(chain_id="A", sequence="ACDEFG", unpaired_msa=a3m_b)],
                        design_bindings=[DesignBinding(var_id="v0", var_indices=(0, 1, 2), chain_id="A", residue_indices=(1, 2, 3))],
                        token_buckets=(8,),
                        msa_crop_size=16,
                    ),
                ],
                design_vars={"v0": 3},
                precision_policy=PrecisionPolicy.fp32_verification(),
                root_seed=23,
                msa_sampling=mode,  # type: ignore[arg-type]
                msa_num_msa=num_msa,
            )
        )

    prep_fix = _prep("fixed", 5)
    prep_af3 = _prep("af3", 5)
    ad_fix = MsaAwareCpuAdapter(msa_sampling="fixed", num_msa=5)
    ad_af3 = MsaAwareCpuAdapter(msa_sampling="af3", num_msa=5)
    ad_legacy = ContractCpuAdapter(num_msa=5)  # no msa_sampling attribute

    # Adapter validation: rejects mismatches and forbids silent legacy fallback in fixed mode.
    assert validate_adapter_msa_sampling(prep_fix, ad_fix) == "fixed"
    assert validate_adapter_msa_sampling(prep_af3, ad_legacy) == "af3"
    with pytest.raises(HallucinationLabError) as exc_leg:
        validate_adapter_msa_sampling(prep_fix, ad_legacy)
    assert exc_leg.value.diagnostic.code == ErrorCode.CONTRACT
    with pytest.raises(HallucinationLabError) as exc_m:
        validate_adapter_msa_sampling(prep_fix, ad_af3)
    assert exc_m.value.diagnostic.code == ErrorCode.CONTRACT
    with pytest.raises(HallucinationLabError):
        validate_adapter_msa_sampling(prep_fix, MsaAwareCpuAdapter(msa_sampling="fixed", num_msa=6))

    loss_fn = FunctionalLoss(
        metadata=LossMetadata(
            loss_id="fixed_msa_2state",
            loss_version="1.0.0",
            params={},
            term_descriptions={"sa_l": "sa logits l2", "sb_l": "sb logits l2"},
            direction="minimize",
            comparability_scope="fixed_msa_2state_v1",
        ),
        fn=lambda inp: (
            jnp.mean(inp.states["sa"].distogram.logits ** 2) + 0.7 * jnp.mean(inp.states["sb"].distogram.logits ** 2),
            {
                "sa_l": jnp.mean(inp.states["sa"].distogram.logits ** 2),
                "sb_l": jnp.mean(inp.states["sb"].distogram.logits ** 2),
            },
        ),
    )

    # Joint vs Two-Pass VJP parity under fixed MSA (recycles=1).
    sched = PhasedSchedule(
        phases=(
            SchedulePhaseSpec(
                phase_id="p0",
                steps=3,
                mode="soft",
                alpha=1.0,
                temperature=1.0,
                soft_weight=1.0,
                hard_weight=0.0,
                atomic_feature_mode="fixed_x",
                recycle_count=1,
                recycle_grad_mode="full",
                learning_rate=0.3,
            ),
        )
    )
    S0 = sched.initial_state()
    rep_eng, binder, fs, bwd = SequenceRepresentation(), MultistateBinder(), FeatureStrategy(), BackwardEngine()
    hd0 = rep_eng.project_hard(prep_fix.init_vars, prep_fix.design_space, prep_fix.state_statics, prep_fix.topology_maps, S0, jax.random.PRNGKey(0), "d0")
    atom_maps = {sid: fs.prepare_atom_map(prep_fix.state_statics[sid], prep_fix.topology_maps[sid], hd0, "fixed_x") for sid in ("sa", "sb")}
    idents = {sid: fs.build_model_identity(prep_fix.state_statics[sid], prep_fix.topology_maps[sid], hd0) for sid in ("sa", "sb")}
    masks = {sid: make_step_masks(prep_fix.static_masks[sid], atom_maps[sid]) for sid in ("sa", "sb")}
    fkeys = {"sa": jax.random.PRNGKey(10), "sb": jax.random.PRNGKey(20)}

    lj, gj, _, _ = bwd.value_and_grad(
        prep_fix.init_vars, prepared=prep_fix, sched_state=S0, hard_decision=hd0,
        atom_maps=atom_maps, identities=idents, model_keys=fkeys, rep_key=jax.random.PRNGKey(0),
        representation=rep_eng, binder=binder, feature_strategy=fs,
        adapter=ad_fix, loss_fn=loss_fn, vjp_mode="joint",
    )
    lt, gt, _, _ = bwd.value_and_grad(
        prep_fix.init_vars, prepared=prep_fix, sched_state=S0, hard_decision=hd0,
        atom_maps=atom_maps, identities=idents, model_keys=fkeys, rep_key=jax.random.PRNGKey(0),
        representation=rep_eng, binder=binder, feature_strategy=fs,
        adapter=ad_fix, loss_fn=loss_fn, vjp_mode="two_pass",
    )
    np.testing.assert_allclose(float(lj.total_loss), float(lt.total_loss), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(gj["v0"]), np.asarray(gt["v0"]), atol=1e-6, rtol=1e-6)

    # HardEvalDedupCache isolation between af3 and fixed adapters.
    proto = EvalProtocol(
        atomic_feature_mode="fixed_x",
        recycle_count=1,
        eval_rng_policy="fixed",
        eval_direction="minimize",
        precision_policy=PrecisionPolicy.fp32_verification(),
        loss_id=loss_fn.metadata.loss_id,
        loss_version=loss_fn.metadata.loss_version,
        loss_params={},
        comparability_scope=loss_fn.metadata.comparability_scope,
    )
    cache = HardEvalDedupCache()
    ev_fix = evaluate_hard_candidate(
        prepared=prep_fix, candidate=hd0.discrete_candidate, hard_decision=hd0, eval_protocol=proto,
        eval_loss_fn=loss_fn, binder=binder, feature_strategy=fs, adapter=ad_fix,
        commit_seq=0, source_step=0, eval_seed=23, hard_eval_cache=cache,
    )
    ev_af3 = evaluate_hard_candidate(
        prepared=prep_af3, candidate=hd0.discrete_candidate, hard_decision=hd0, eval_protocol=proto,
        eval_loss_fn=loss_fn, binder=binder, feature_strategy=fs, adapter=ad_af3,
        commit_seq=0, source_step=0, eval_seed=23, hard_eval_cache=cache,
    )
    assert cache.misses == 2 and cache.hits == 0
    assert abs(ev_fix.eval_score - ev_af3.eval_score) > 1e-4

    # In-memory continuous vs resume continuity + strategy-mismatch rejection.
    res_cont = run_loop(
        prepared=prep_fix, schedule=sched, opt_loss_fn=loss_fn, eval_loss_fn=loss_fn,
        eval_protocol=proto, optimizer=AdamOptimizer(learning_rate=0.3),
        adapter=MsaAwareCpuAdapter(msa_sampling="fixed", num_msa=5),
        root_seed=23, eval_seed=23, representation=rep_eng, binder=binder, feature_strategy=fs, backward=bwd, precision_policy=PrecisionPolicy.fp32_verification(), vjp_mode="two_pass",
    )
    assert res_cont.final_loop_state.msa_sampling == "fixed"
    assert res_cont.final_loop_state.problem_digest == prep_fix.problem_digest

    # Capture mid-run LoopState at step 1 via standard InMemoryHooks.
    hooks = InMemoryHooks(stop_after_commit=1, checkpoint_at_commits=(1,))
    res_part = run_loop(
        prepared=prep_fix, schedule=sched, opt_loss_fn=loss_fn, eval_loss_fn=loss_fn,
        eval_protocol=proto, optimizer=AdamOptimizer(learning_rate=0.3),
        adapter=MsaAwareCpuAdapter(msa_sampling="fixed", num_msa=5),
        root_seed=23, eval_seed=23, representation=rep_eng, binder=binder, feature_strategy=fs, backward=bwd, precision_policy=PrecisionPolicy.fp32_verification(), vjp_mode="two_pass", hooks=hooks,
    )
    assert len(hooks.checkpoint_states) == 1
    saved = hooks.checkpoint_states
    res_resumed = run_loop(
        prepared=prep_fix, schedule=sched, opt_loss_fn=loss_fn, eval_loss_fn=loss_fn,
        eval_protocol=proto, optimizer=AdamOptimizer(learning_rate=0.3),
        adapter=MsaAwareCpuAdapter(msa_sampling="fixed", num_msa=5),
        root_seed=23, eval_seed=23, representation=rep_eng, binder=binder, feature_strategy=fs, backward=bwd, precision_policy=PrecisionPolicy.fp32_verification(), vjp_mode="two_pass",
        initial_loop_state=saved[0], parent_history=res_part.commit_history,
    )
    assert [c.candidate.seq_digest for c in res_resumed.commit_history] == [c.candidate.seq_digest for c in res_cont.commit_history]
    np.testing.assert_allclose(
        [c.eval_score for c in res_resumed.commit_history],
        [c.eval_score for c in res_cont.commit_history],
        atol=1e-6,
    )
    # Switching strategy on in-memory resume MUST fail with INTEGRITY.
    with pytest.raises(HallucinationLabError) as exc_sw:
        run_loop(
            prepared=prep_af3, schedule=sched, opt_loss_fn=loss_fn, eval_loss_fn=loss_fn,
            eval_protocol=proto, optimizer=AdamOptimizer(learning_rate=0.3),
            adapter=MsaAwareCpuAdapter(msa_sampling="af3", num_msa=5),
            root_seed=23, eval_seed=23, representation=rep_eng, binder=binder, feature_strategy=fs, backward=bwd, precision_policy=PrecisionPolicy.fp32_verification(), vjp_mode="two_pass",
            initial_loop_state=saved[0], parent_history=res_part.commit_history,
        )
    assert exc_sw.value.diagnostic.code == ErrorCode.INTEGRITY
    assert exc_sw.value.diagnostic.phase == "engine.resume"

    # Non-MSA randomness is NOT frozen under fixed MSA (eval_rng_policy="per_step" + rng_sensitive=True).
    proto_per_step = dataclasses.replace(proto, eval_rng_policy="per_step", eval_protocol_digest="")
    ad_rng = MsaAwareCpuAdapter(msa_sampling="fixed", num_msa=5, rng_sensitive=True)
    res_rng_ps = run_loop(
        prepared=prep_fix, schedule=sched, opt_loss_fn=loss_fn, eval_loss_fn=loss_fn,
        eval_protocol=proto_per_step, optimizer=AdamOptimizer(learning_rate=0.3),
        adapter=ad_rng, root_seed=23, eval_seed=23, representation=rep_eng, binder=binder, feature_strategy=fs, backward=bwd, precision_policy=PrecisionPolicy.fp32_verification(), vjp_mode="two_pass",
    )
    res_rng_fx = run_loop(
        prepared=prep_fix, schedule=sched, opt_loss_fn=loss_fn, eval_loss_fn=loss_fn,
        eval_protocol=proto, optimizer=AdamOptimizer(learning_rate=0.3),
        adapter=MsaAwareCpuAdapter(msa_sampling="fixed", num_msa=5, rng_sensitive=True),
        root_seed=23, eval_seed=23, representation=rep_eng, binder=binder, feature_strategy=fs, backward=bwd, precision_policy=PrecisionPolicy.fp32_verification(), vjp_mode="two_pass",
    )
    sa_hashes = {e["msa_prefix_sha256"] for e in ad_rng.call_log if e["state_id"] == "sa" and e["msa_prefix_sha256"]}
    sa_rngs = {tuple(e["rng_key_data"]) for e in ad_rng.call_log if e["state_id"] == "sa" and e["rng_key_data"]}
    assert len(sa_hashes) == 1, "Fixed MSA rows drifted across steps!"
    assert len(sa_rngs) > 1, "Non-MSA rng_key was frozen across steps!"
    assert abs(res_rng_ps.commit_history[-1].eval_score - res_rng_fx.commit_history[-1].eval_score) > 1e-4


# ---------------------------------------------------------------------------
# 2. Unified API & CLI Parity, Provenance, Score Consistency & Export
# ---------------------------------------------------------------------------

def test_public_api_cli_parity_provenance_score_and_export(tmp_path: Path) -> None:
    cfg_def, toml_def = _make_multistate_config(tmp_path / "def", msa_sampling=None, total_steps=2)
    cfg_fix, toml_fix = _make_multistate_config(tmp_path / "fix", msa_sampling="fixed", total_steps=2)
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))

    # Default check -> af3, null selection digests.
    chk_def = check(
        Request(operation="check", inputs={"target_operation": "run", "config_path": str(toml_def)}),
        extensions=exts,
    )
    assert chk_def.request_status == "DONE"
    assert chk_def.payload["problem_summary"]["msa_sampling"] == "af3"
    assert all(v is None for v in chk_def.payload["problem_summary"]["msa_selection_digests"].values())

    # Fixed check via TOML, Python mapping+override, CLI unquoted & quoted --set -> identical digests.
    chk_api_toml = check(
        Request(operation="check", inputs={"target_operation": "run", "config_path": str(toml_fix)}),
        extensions=exts,
    )
    chk_api_ovr = check(
        Request(
            operation="check",
            inputs={"target_operation": "run"},
            config=cfg_def,
            overrides={"model": {"msa_sampling": "fixed"}},
        ),
        extensions=exts,
    )
    p_cli_bare = _run_cli(
        ["check", "--operation", "run", "--config", str(toml_def), "--set", "model.msa_sampling=fixed", "--loss-impl", PURE_HARD_LOSS_REF]
    )
    p_cli_quoted = _run_cli(
        ["check", "--operation", "run", "--config", str(toml_def), "--set", "model.msa_sampling=\"fixed\"", "--loss-impl", PURE_HARD_LOSS_REF]
    )
    assert p_cli_bare.returncode == 0, p_cli_bare.stderr
    assert p_cli_quoted.returncode == 0, p_cli_quoted.stderr
    d_cli_bare = _parse_json(p_cli_bare.stdout)
    d_cli_quoted = _parse_json(p_cli_quoted.stdout)
    assert normalize_receipt_for_parity(d_cli_bare) == normalize_receipt_for_parity(d_cli_quoted)
    assert d_cli_bare["payload"]["problem_summary"]["msa_sampling"] == "fixed"
    sel_digs = d_cli_bare["payload"]["problem_summary"]["msa_selection_digests"]
    assert set(sel_digs.keys()) == {"state_a", "state_b"}
    assert all(isinstance(v, str) and len(v) == 64 for v in sel_digs.values())
    assert sel_digs["state_a"] != sel_digs["state_b"]
    assert chk_api_toml.payload["problem_summary"]["msa_selection_digests"] == sel_digs
    assert chk_api_ovr.payload["problem_summary"]["msa_selection_digests"] == sel_digs

    # Invalid CLI --set rejected with CONFIG exit code (2) and redacted error receipt.
    p_bad = _run_cli(
        ["check", "--operation", "run", "--config", str(toml_def), "--set", "model.msa_sampling=bogus_mode", "--loss-impl", PURE_HARD_LOSS_REF]
    )
    assert p_bad.returncode == 2
    err_rec = _parse_json(p_bad.stderr)
    assert err_rec["error"]["code"] == "CONFIG"
    assert err_rec["error"]["field"] == "model.msa_sampling"
    assert_diagnostic_redacted(err_rec["error"], forbidden_substrings=("bogus_mode",))

    # Score repeatability & parity with run commit_0 pure-hard eval.
    ad_s = MsaAwareCpuAdapter(msa_sampling="fixed", num_msa=5)
    sc1 = score(
        Request(operation="score", inputs={"config_path": str(toml_fix), "candidate": {"var_seqs": {"v_core": "CDEF"}}}),
        extensions=exts,
        adapter=ad_s,
    )
    sc2 = score(
        Request(operation="score", inputs={"config_path": str(toml_fix), "candidate": {"var_seqs": {"v_core": "CDEF"}}}),
        extensions=exts,
        adapter=MsaAwareCpuAdapter(msa_sampling="fixed", num_msa=5),
    )
    assert sc1.request_status == "DONE" and sc2.request_status == "DONE"
    assert sc1.payload["msa_sampling"] == "fixed"
    assert sc1.payload["msa_selection_digests"] == sel_digs
    assert sc1.payload["eval_score"] == sc2.payload["eval_score"]

    # Changing run.eval_seed in public score() alters per-state eval RNG keys while keeping
    # fixed-MSA selection digests and actual background MSA records unchanged for both states.
    ad_eval_a = MsaAwareCpuAdapter(msa_sampling="fixed", num_msa=5, rng_sensitive=True)
    ad_eval_b = MsaAwareCpuAdapter(msa_sampling="fixed", num_msa=5, rng_sensitive=True)
    sc_eval_a = score(
        Request(
            operation="score",
            inputs={"config_path": str(toml_fix), "candidate": {"var_seqs": {"v_core": "CDEF"}}},
            overrides={"run": {"eval_seed": 101}},
        ),
        extensions=exts,
        adapter=ad_eval_a,
    )
    sc_eval_b = score(
        Request(
            operation="score",
            inputs={"config_path": str(toml_fix), "candidate": {"var_seqs": {"v_core": "CDEF"}}},
            overrides={"run": {"eval_seed": 909}},
        ),
        extensions=exts,
        adapter=ad_eval_b,
    )
    assert sc_eval_a.request_status == "DONE" and sc_eval_b.request_status == "DONE"
    assert sc_eval_a.payload["msa_sampling"] == "fixed" and sc_eval_b.payload["msa_sampling"] == "fixed"
    assert sc_eval_a.payload["config_digest"] != sc_eval_b.payload["config_digest"]
    assert sc_eval_a.payload["msa_selection_digests"] == sel_digs
    assert sc_eval_b.payload["msa_selection_digests"] == sel_digs
    assert len(ad_eval_a.call_log) == 2 and len(ad_eval_b.call_log) == 2
    log_eval_a = {e["state_id"]: e for e in ad_eval_a.call_log}
    log_eval_b = {e["state_id"]: e for e in ad_eval_b.call_log}
    assert set(log_eval_a.keys()) == set(log_eval_b.keys()) == {"state_a", "state_b"}
    for sid in ("state_a", "state_b"):
        assert log_eval_a[sid]["rng_key_data"] is not None and log_eval_b[sid]["rng_key_data"] is not None
        assert log_eval_a[sid]["rng_key_data"] != log_eval_b[sid]["rng_key_data"]
        assert log_eval_a[sid]["msa_selection_digest"] == sel_digs[sid]
        assert log_eval_b[sid]["msa_selection_digest"] == sel_digs[sid]
        assert isinstance(log_eval_a[sid]["msa_prefix_sha256"], str) and len(log_eval_a[sid]["msa_prefix_sha256"]) == 64
        assert log_eval_a[sid]["msa_prefix_sha256"] == log_eval_b[sid]["msa_prefix_sha256"]

    # Run + manifest/problem_spec/snapshot provenance + export report.md/summary.json.
    run_dir = tmp_path / "run_out"
    r_run = run(
        Request(operation="run", inputs={"config_path": str(toml_fix), "output_dir": str(run_dir)}),
        extensions=exts,
        adapter=MsaAwareCpuAdapter(msa_sampling="fixed", num_msa=5),
    )
    assert r_run.request_status == "DONE"
    commit0 = json.loads((run_dir / "commits" / "commit_000000.json").read_text(encoding="utf-8"))
    assert commit0["eval_score"] == sc1.payload["eval_score"]

    pspec = json.loads((run_dir / "config" / "problem_spec.json").read_text(encoding="utf-8"))
    assert pspec["msa_sampling"] == "fixed" and pspec["msa_num_msa"] == 5

    manifest = load_run_state(run_dir).manifest
    m_model = manifest["provenance"]["model"]
    assert m_model["msa_sampling"] == "fixed" and m_model["num_msa"] == 5
    for sid in ("state_a", "state_b"):
        ms = m_model["msa_selection"][sid]
        assert ms["msa_sampling"] == "fixed"
        assert ms["msa_budget"] == 5
        assert ms["source_num_alignments"] == 14
        assert ms["selected_num_alignments"] == 5
        assert ms["msa_selection_seed"] == derive_fixed_msa_seed(31, sid)
        assert ms["msa_selection_digest"] == sel_digs[sid]

    exp_dir = tmp_path / "exp_md"
    r_exp = export(Request(operation="export", inputs={"run_dir": str(run_dir), "output_dir": str(exp_dir), "format": "markdown"}))
    assert r_exp.request_status == "DONE"
    summary = json.loads((exp_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["provenance"]["model"]["msa_sampling"] == "fixed"
    assert summary["provenance"]["model"]["msa_selection"] == m_model["msa_selection"]
    md = (exp_dir / "report.md").read_text(encoding="utf-8")
    assert "MSA Sampling" in md and sel_digs["state_a"] in md and sel_digs["state_b"] in md


# ---------------------------------------------------------------------------
# 3. Cross-Process Checkpoint + Stop + Resume Continuity (Order-Sensitive Adapter)
# ---------------------------------------------------------------------------

def test_cross_process_checkpoint_stop_resume_continuity_fixed_msa(tmp_path: Path) -> None:
    _, toml_fix = _make_multistate_config(tmp_path / "cfg", msa_sampling="fixed", num_msa=5, total_steps=4, root_seed=41)
    run_cont = tmp_path / "run_cont"
    run_parent = tmp_path / "run_parent"
    run_child = tmp_path / "run_child"
    trace_cont = tmp_path / "trace_cont.jsonl"
    trace_parent = tmp_path / "trace_parent.jsonl"
    trace_child = tmp_path / "trace_child.jsonl"

    # (A) Continuous 4-step run in child OS process.
    p_cont = _run_cli(
        ["run", "--config", str(toml_fix), "--output", str(run_cont), "--loss-impl", PURE_HARD_LOSS_REF],
        adapter_spec={"msa_sampling": "fixed", "num_msa": 5, "trace_jsonl": str(trace_cont)},
    )
    assert p_cont.returncode == 0, p_cont.stderr

    # (B) Parent process pauses on eager call 5 (step 2 eval) -> CLI checkpoint + stop -> release.
    ready = tmp_path / "ready.json"
    release = tmp_path / "release.flag"
    proc = _spawn_worker_cli(
        ["run", "--config", str(toml_fix), "--output", str(run_parent), "--loss-impl", PURE_HARD_LOSS_REF],
        adapter_spec={
            "msa_sampling": "fixed",
            "num_msa": 5,
            "pause_on_eager_call": 5,
            "ready_file": str(ready),
            "release_file": str(release),
            "trace_jsonl": str(trace_parent),
        },
    )
    try:
        deadline = time.monotonic() + 60.0
        while not ready.exists():
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=5.0)
                raise AssertionError(f"Parent exited before barrier (rc={proc.returncode}):\n{out}\n{err}")
            assert time.monotonic() < deadline, "Timed out waiting for parent barrier"
            time.sleep(0.05)

        assert _run_cli(["checkpoint", "--run-dir", str(run_parent)]).returncode == 0
        assert _run_cli(["stop", "--run-dir", str(run_parent)]).returncode == 0
        release.write_text("go", encoding="utf-8")
        out_p, err_p = proc.communicate(timeout=60.0)
        assert proc.returncode == 0, f"{out_p}\n{err_p}"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)

    d_parent = _parse_json(out_p)
    assert d_parent["run_status"] == "STOPPED"
    snap_id = d_parent["payload"]["snapshots"][0]["snapshot_id"]
    parent_hashes_before = snapshot_tree_hashes(run_parent)

    # (C) Cross-process resume in a third OS process.
    p_child = _run_cli(
        ["resume", "--run-dir", str(run_parent), "--snapshot-id", snap_id, "--output", str(run_child), "--loss-impl", PURE_HARD_LOSS_REF],
        adapter_spec={"msa_sampling": "fixed", "num_msa": 5, "trace_jsonl": str(trace_child)},
    )
    assert p_child.returncode == 0, p_child.stderr
    assert snapshot_tree_hashes(run_parent) == parent_hashes_before

    # Verify exact continuity across commits, opt_steps, manifest msa_selection, and adapter MSA hashes.
    commits_cont = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_cont / "commits").glob("commit_*.json"))]
    commits_child = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_child / "commits").glob("commit_*.json"))]
    assert len(commits_cont) == len(commits_child) == 5
    for c0, c1 in zip(commits_cont, commits_child):
        assert c0["candidate"]["seq_digest"] == c1["candidate"]["seq_digest"]
        np.testing.assert_allclose(c0["eval_score"], c1["eval_score"], atol=1e-6, rtol=1e-6)

    opts_cont = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_cont / "opt_steps").glob("step_*.json"))]
    opts_child = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_child / "opt_steps").glob("step_*.json"))]
    assert len(opts_cont) == len(opts_child) == 4
    for o0, o1 in zip(opts_cont, opts_child):
        np.testing.assert_allclose(o0["opt_loss"], o1["opt_loss"], atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(o0["grad_record"]["grad_norms"]["v_core"], o1["grad_record"]["grad_norms"]["v_core"], atol=1e-6)

    man_cont = load_run_state(run_cont).manifest
    man_child = load_run_state(run_child).manifest
    assert man_cont["provenance"]["model"]["msa_selection"] == man_child["provenance"]["model"]["msa_selection"]

    # Every forward call across continuous, parent, and resumed child saw the exact same per-state MSA prefix hash.
    for sid in ("state_a", "state_b"):
        hashes = set()
        for tfile in (trace_cont, trace_parent, trace_child):
            for line in tfile.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                if rec["state_id"] == sid and rec["msa_prefix_sha256"]:
                    hashes.add(rec["msa_prefix_sha256"])
        assert len(hashes) == 1, f"Cross-process MSA mismatch for {sid}: {hashes}"


# ---------------------------------------------------------------------------
# 4. Strict Resume Incompatibility Rejection (Cannot Silently Change Strategy)
# ---------------------------------------------------------------------------

def _make_stopped_parent_with_snapshot(tmp_path: Path, *, mode: str, num_msa: int = 5) -> tuple[Path, str, Path]:
    _, toml_path = _make_multistate_config(tmp_path / f"cfg_{mode}", msa_sampling=mode, num_msa=num_msa, total_steps=3, root_seed=53)
    run_dir = tmp_path / f"parent_{mode}"
    ready = tmp_path / f"ready_{mode}.json"
    release = tmp_path / f"release_{mode}.flag"
    proc = _spawn_worker_cli(
        ["run", "--config", str(toml_path), "--output", str(run_dir), "--loss-impl", PURE_HARD_LOSS_REF],
        adapter_spec={
            "msa_sampling": mode,
            "num_msa": num_msa,
            "pause_on_eager_call": 3,
            "ready_file": str(ready),
            "release_file": str(release),
        },
    )
    try:
        deadline = time.monotonic() + 60.0
        while not ready.exists():
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
        assert _run_cli(["checkpoint", "--run-dir", str(run_dir)]).returncode == 0
        assert _run_cli(["stop", "--run-dir", str(run_dir)]).returncode == 0
        release.write_text("go", encoding="utf-8")
        out, err = proc.communicate(timeout=60.0)
        assert proc.returncode == 0, f"{out}\n{err}"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)
    snap_id = _parse_json(out)["payload"]["snapshots"][0]["snapshot_id"]
    return run_dir, snap_id, toml_path


def test_resume_rejects_strategy_changes_tampering_and_legacy_missing_field(tmp_path: Path) -> None:
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))
    parent_af3, snap_af3, _ = _make_stopped_parent_with_snapshot(tmp_path, mode="af3", num_msa=5)
    parent_fix, snap_fix, _ = _make_stopped_parent_with_snapshot(tmp_path, mode="fixed", num_msa=5)

    # 1. af3 snapshot resumed with fixed adapter -> INTEGRITY, no output_dir created.
    out1 = tmp_path / "bad_af3_to_fixed"
    with pytest.raises(HallucinationLabError) as e1:
        resume(
            Request(operation="resume", inputs={"run_dir": str(parent_af3), "snapshot_id": snap_af3, "output_dir": str(out1)}),
            extensions=exts,
            adapter=MsaAwareCpuAdapter(msa_sampling="fixed", num_msa=5),
        )
    assert e1.value.diagnostic.code == ErrorCode.INTEGRITY
    assert e1.value.diagnostic.field == "snapshot.compatibility.model.msa_sampling"
    assert not out1.exists()

    # 2. fixed snapshot resumed with af3 adapter -> INTEGRITY, no output_dir created.
    out2 = tmp_path / "bad_fixed_to_af3"
    with pytest.raises(HallucinationLabError) as e2:
        resume(
            Request(operation="resume", inputs={"run_dir": str(parent_fix), "snapshot_id": snap_fix, "output_dir": str(out2)}),
            extensions=exts,
            adapter=MsaAwareCpuAdapter(msa_sampling="af3", num_msa=5),
        )
    assert e2.value.diagnostic.code == ErrorCode.INTEGRITY
    assert e2.value.diagnostic.field == "snapshot.compatibility.model.msa_sampling"
    assert not out2.exists()

    # 3. fixed snapshot resumed with mismatched num_msa -> INTEGRITY, no output_dir created.
    out3 = tmp_path / "bad_num_msa"
    with pytest.raises(HallucinationLabError) as e3:
        resume(
            Request(operation="resume", inputs={"run_dir": str(parent_fix), "snapshot_id": snap_fix, "output_dir": str(out3)}),
            extensions=exts,
            adapter=MsaAwareCpuAdapter(msa_sampling="fixed", num_msa=6),
        )
    assert e3.value.diagnostic.code == ErrorCode.INTEGRITY
    assert e3.value.diagnostic.field == "snapshot.compatibility.model.num_msa"
    assert not out3.exists()

    # 4. Tampered config/problem_spec.json flipping msa_sampling -> INTEGRITY.
    tampered_cfg = tmp_path / "tampered_cfg_parent"
    subprocess.run(["cp", "-r", str(parent_fix), str(tampered_cfg)], check=True)
    ps_path = tampered_cfg / "config" / "problem_spec.json"
    ps_doc = json.loads(ps_path.read_text(encoding="utf-8"))
    ps_doc["msa_sampling"] = "af3"
    ps_path.write_text(json.dumps(ps_doc), encoding="utf-8")
    out4 = tmp_path / "bad_tampered_cfg"
    with pytest.raises(HallucinationLabError) as e4:
        resume(
            Request(operation="resume", inputs={"run_dir": str(tampered_cfg), "snapshot_id": snap_fix, "output_dir": str(out4)}),
            extensions=exts,
            adapter=MsaAwareCpuAdapter(msa_sampling="fixed", num_msa=5),
        )
    assert e4.value.diagnostic.code == ErrorCode.INTEGRITY
    assert not out4.exists()

    # 5. Tampered snapshot.json compatibility msa_selection_digests -> INTEGRITY.
    tampered_snap = tmp_path / "tampered_snap_parent"
    subprocess.run(["cp", "-r", str(parent_fix), str(tampered_snap)], check=True)
    snap_json_path = tampered_snap / "snapshots" / snap_fix / "snapshot.json"
    snap_doc = json.loads(snap_json_path.read_text(encoding="utf-8"))
    snap_doc["compatibility"]["model"]["msa_selection_digests"]["state_a"] = "0" * 64
    snap_json_path.write_text(json.dumps(snap_doc), encoding="utf-8")
    out5 = tmp_path / "bad_tampered_snap"
    with pytest.raises(HallucinationLabError) as e5:
        resume(
            Request(operation="resume", inputs={"run_dir": str(tampered_snap), "snapshot_id": snap_fix, "output_dir": str(out5)}),
            extensions=exts,
            adapter=MsaAwareCpuAdapter(msa_sampling="fixed", num_msa=5),
        )
    assert e5.value.diagnostic.code == ErrorCode.INTEGRITY
    assert not out5.exists()

    # 6. Legacy snapshot missing compatibility.model.msa_sampling resumed under fixed -> INTEGRITY.
    # Positive control: _prepare_resume_components reconstructs from real parent_fix and verifies full
    # compatibility cleanly; then remove ONLY compatibility.model.msa_sampling while keeping every
    # other field (including adapter_class) strictly identical.
    ad_fix_6 = MsaAwareCpuAdapter(msa_sampling="fixed", num_msa=5)
    (
        bundle,
        resolved_6,
        prepared_6,
        schedule_6,
        eval_proto_6,
        _opt_loss_6,
        _eval_loss_6,
        optimizer_6,
        ext_ids_6,
        _resume_ctx_6,
    ) = _prepare_resume_components(
        inputs={"run_dir": str(parent_fix), "snapshot_id": snap_fix},
        extensions=exts,
        adapter=ad_fix_6,
        load_weights=False,
    )
    run_cfg_6 = resolved_6.effective["run"]
    root_seed_6 = int(run_cfg_6["root_seed"])
    eval_seed_6 = root_seed_6 if run_cfg_6.get("eval_seed") is None else int(run_cfg_6["eval_seed"])

    legacy_doc = copy.deepcopy(dict(bundle.snapshot_doc))
    removed_strategy = legacy_doc["compatibility"]["model"].pop("msa_sampling")
    assert removed_strategy == "fixed"
    assert "msa_sampling" not in legacy_doc["compatibility"]["model"]
    assert canonical_typed_json_equal(
        {
            **legacy_doc["compatibility"],
            "model": {**legacy_doc["compatibility"]["model"], "msa_sampling": removed_strategy},
        },
        bundle.snapshot_doc["compatibility"],
    )

    legacy_bundle = dataclasses.replace(bundle, snapshot_doc=legacy_doc)
    with pytest.raises(HallucinationLabError) as e6:
        prepare_and_verify_resume_state(
            snapshot_bundle=legacy_bundle,
            resolved_config=resolved_6,
            prepared=prepared_6,
            schedule=schedule_6,
            eval_protocol=eval_proto_6,
            optimizer=optimizer_6,
            adapter=ad_fix_6,
            extensions_identities=ext_ids_6,
            root_seed=root_seed_6,
            eval_seed=eval_seed_6,
        )
    assert e6.value.diagnostic.code == ErrorCode.INTEGRITY
    assert e6.value.diagnostic.phase == "runtime.resume.compatibility"
    assert e6.value.diagnostic.field == "snapshot.compatibility.model.msa_sampling"
