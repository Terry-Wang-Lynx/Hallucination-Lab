"""Independent M4 repair-v12 cross-module integration tests.

Validates the v12 integration regression groups through real public Python API,
unmodified CLI (`cli.main` & `python -B -m hallucination_lab`), real `JobStore`
first-time publisher paths, and real `cli_worker` CPU runs (CPU-only, <=2
threads, zero AF3 weights/GPU, zero writes outside `tmp_path`):

  G1. Distogram reference atomic binding (`relpath` + `sha256` vs `content_digest`
      / `.meta.json` / NPZ):
      - First-time publisher (`write_commit` / `write_snapshot` / `publish_revision`)
        rejects mismatched distogram refs WITHOUT relying on post-hoc re-signing;
      - Disk-tampered (re-signed) `commit` / `final` / `best` / snapshot `parent_history`
        mismatches are rejected `INTEGRITY` (CLI exit 4) across `load_run_state`,
        `load_and_verify_snapshot`, `status`, `check(export)`, `export` (JSON & MD),
        `check(resume)`, and `resume` (zero adapter forward calls, no bogus export,
        source directory untouched);
      - Positive controls: same sequence with different logits (distinct distograms),
        multi-state runs (`state_0`, `state_1`), and real CPU run+export+resume all pass.
  G2. Committed manifest required provenance & input fingerprint (`input_digest`,
      `provenance`):
      - Missing or malformed `input_digest` / `provenance` in a real manifest (with
        re-signed `current.json`) is rejected `INTEGRITY` (CLI exit 4) across `status`,
        `check(status)`, `check(export)`, `export` (JSON & MD), `check(resume)`, and
        `resume`, leaving source untouched and creating no export/child output;
      - Positive control: valid real run preserves non-empty 64-hex `input_digest`
        and `provenance` mapping in `status` and exported `summary.json`.
  G3. Error classification on corrupted pointers and oversized decimal integers:
      - `current.json` `manifest_relpath` containing `\u0000` or unencodable lone
        surrogate `\ud800` rejects with `INTEGRITY` (exit 4), never `INTERNAL` (1);
      - 4,301-digit decimal integers in TOML config files and CLI `--set` overrides
        reject with `CONFIG` (exit 2), never `INTERNAL` (1);
      - Positive controls: normal integers, legal Unicode + spaces paths, and legal
        POSIX raw-byte `surrogateescape` paths (`os.fsdecode(b'v12_run_\x80')`) succeed.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Mapping

import numpy as np
import pytest

from hallucination_lab import (
    api,
    cli,
    config as hl_config,
    storage as hl_storage,
)
from hallucination_lab.contracts import (
    CandidateEval,
    DiscreteCandidate,
    DistogramOutput,
    ErrorCode,
    EvalProtocol,
    ExtensionBindings,
    ExtensionRef,
    HallucinationLabError,
    HardDecision,
    PrecisionPolicy,
    Request,
    RequestStatus,
    Result,
    RunStatus,
    SCHEMA_VERSION,
    diagnostic_to_dict,
    sha256_canonical_json,
)
from hallucination_lab.storage import (
    JobStore,
    candidate_eval_to_dict,
    eval_protocol_to_dict,
    load_and_verify_snapshot,
    load_run_state,
    result_to_dict,
)
from tests.m4_fixtures.adapter import LoadedParamsShapedCpuAdapter
from tests.m4_fixtures.configs import (
    assert_diagnostic_redacted,
    make_compact_single_state_config,
    make_valid_snapshot_schedule_and_rng,
    snapshot_tree_hashes,
    write_toml_config,
)

SOURCE_DIR = Path(__file__).resolve().parents[2]
PURE_HARD_LOSS_REF = "tests.m4_fixtures.extensions:make_pure_hard_loss"
OBS_MOMENTUM_OPT_REF = "tests.m4_fixtures.extensions:make_obs_momentum_optimizer"
AF3_ALPHABET = tuple("ACDEFGHIKLMNPQRSTVWY")
AF3_ALPHABET_DIGEST = sha256_canonical_json(list(AF3_ALPHABET))


# ---------------------------------------------------------------------------
# Subprocess, CLI, hashing, and fixture helpers (pure CPU, <=2 threads)
# ---------------------------------------------------------------------------


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _cpu_subprocess_env(*, tmp_dir: Path | None = None) -> dict[str, str]:
    env = os.environ.copy()
    active_pkg_parent = str(Path(hl_config.__file__).resolve().parents[1])
    parts: list[str] = [active_pkg_parent, str(SOURCE_DIR)]
    existing_pp = env.get("PYTHONPATH", "")
    if existing_pp:
        parts.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = "cpu"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["NUMEXPR_NUM_THREADS"] = "2"
    env["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
    if tmp_dir is not None:
        env["TMPDIR"] = str(tmp_dir)
        env["TEMP"] = str(tmp_dir)
        env["TMP"] = str(tmp_dir)
    return env


def _run_cli_inproc(argv: list[str]) -> tuple[int, dict[str, Any]]:
    out = io.StringIO()
    err = io.StringIO()
    rc = cli.main(argv, stdout=out, stderr=err)
    raw = out.getvalue().strip() or err.getvalue().strip()
    assert raw, f"Empty CLI output for argv={argv!r} (rc={rc})"
    return rc, json.loads(raw)


def _run_real_cli_bytes(
    args: list[str | bytes],
    *,
    tmp_dir: Path | None = None,
    timeout: float = 90.0,
) -> subprocess.CompletedProcess[bytes]:
    cmd: list[str | bytes] = [sys.executable, "-B", "-m", "hallucination_lab", *args]
    return subprocess.run(
        cmd,
        cwd=str(SOURCE_DIR),
        env=_cpu_subprocess_env(tmp_dir=tmp_dir),
        capture_output=True,
        timeout=timeout,
    )


def _spawn_worker_cli(
    cli_args: list[str],
    *,
    adapter_spec: Mapping[str, Any],
    tmp_dir: Path | None = None,
) -> subprocess.Popen[str]:
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "tests.m4_fixtures.cli_worker",
        "--adapter-spec",
        json.dumps(dict(adapter_spec)),
        "--",
        *cli_args,
    ]
    return subprocess.Popen(
        cmd,
        cwd=str(SOURCE_DIR),
        env=_cpu_subprocess_env(tmp_dir=tmp_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _wait_for_file(path: Path, *, proc: subprocess.Popen[str], timeout_s: float = 60.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.exists():
            return
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=5.0)
            raise AssertionError(
                f"Worker exited early (rc={proc.returncode}) before creating {path}.\n"
                f"STDOUT:\n{out}\nSTDERR:\n{err}"
            )
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for worker barrier file {path}")


def _parse_single_json(raw: str) -> dict[str, Any]:
    s = raw.strip()
    assert s, "Expected JSON output, got empty string."
    return json.loads(s)


def _assert_api_raises(
    fn: Callable[..., Any],
    *args: Any,
    expected_code: ErrorCode,
    label: str,
    **kwargs: Any,
) -> HallucinationLabError:
    with pytest.raises(HallucinationLabError) as ei:
        fn(*args, **kwargs)
    diag = ei.value.diagnostic
    assert diag.code == expected_code, f"[{label}] expected {expected_code.value}, got {diag}"
    assert_diagnostic_redacted(diagnostic_to_dict(diag))
    return ei.value


def _assert_cli_fails(
    argv: list[str],
    *,
    expected_rc: int,
    expected_code: ErrorCode,
    label: str,
) -> dict[str, Any]:
    rc, doc = _run_cli_inproc(argv)
    assert rc == expected_rc, f"[{label}] expected rc={expected_rc}, got rc={rc}, doc={doc}"
    assert doc.get("request_status") == RequestStatus.FAILED.value, f"[{label}] doc={doc}"
    err = doc.get("error") or {}
    assert err.get("code") == expected_code.value, f"[{label}] expected {expected_code.value}, got {err}"
    assert_diagnostic_redacted(err)
    return doc


def _resign_manifest_and_pointer(run_dir: Path, manifest: dict[str, Any]) -> None:
    ptr_path = run_dir / "current.json"
    ptr = json.loads(ptr_path.read_text(encoding="utf-8"))
    man_rel = str(ptr["manifest_relpath"])
    man_bytes = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")
    (run_dir / man_rel).write_bytes(man_bytes)
    ptr["manifest_sha256"] = _sha256_bytes(man_bytes)
    ptr_path.write_bytes((json.dumps(ptr, sort_keys=True, indent=2) + "\n").encode("utf-8"))


def _resign_all_commits_snapshots_and_manifest(run_dir: Path) -> None:
    ptr = json.loads((run_dir / "current.json").read_text(encoding="utf-8"))
    man = json.loads((run_dir / ptr["manifest_relpath"]).read_text(encoding="utf-8"))
    for c_entry in man["artifacts"]["commits"]:
        c_entry["sha256"] = _sha256_file(run_dir / c_entry["relpath"])
    for o_entry in man["artifacts"]["opt_steps"]:
        o_entry["sha256"] = _sha256_file(run_dir / o_entry["relpath"])
    for s_entry in man["artifacts"]["snapshots"]:
        snap_path = run_dir / s_entry["manifest_relpath"]
        snap_doc = json.loads(snap_path.read_text(encoding="utf-8"))
        for rel in list(snap_doc["file_hashes"].keys()):
            snap_doc["file_hashes"][rel] = _sha256_file(run_dir / rel)
        body = {k: v for k, v in snap_doc.items() if k != "integrity_digest"}
        snap_doc["integrity_digest"] = sha256_canonical_json(body)
        snap_bytes = (json.dumps(snap_doc, sort_keys=True, indent=2) + "\n").encode("utf-8")
        snap_path.write_bytes(snap_bytes)
        s_entry["manifest_sha256"] = _sha256_bytes(snap_bytes)
        s_entry["integrity_digest"] = snap_doc["integrity_digest"]
    _resign_manifest_and_pointer(run_dir, man)


# ---------------------------------------------------------------------------
# Controlled JobStore 2-commit fixture (supports multi-state & same-seq logits)
# ---------------------------------------------------------------------------


def _make_proto() -> EvalProtocol:
    return EvalProtocol(
        atomic_feature_mode="dynamic_argmax",
        recycle_count=0,
        eval_rng_policy="fixed",
        eval_direction="minimize",
        precision_policy=PrecisionPolicy.fp32_verification(),
        loss_id="m4_fixture.pure_hard_loss",
        loss_version="1.0.0",
        loss_params={"weight": 1.0},
        comparability_scope="m4_v12_scope_v1",
    )


def _make_static_docs(
    proto: EvalProtocol,
    *,
    total_steps: int = 1,
    state_ids: tuple[str, ...] = ("state_0",),
    root_seed: int = 17,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str, str]:
    sched_cfg: dict[str, Any] = {
        "kind": "phased",
        "phases": [{"phase_id": "p0", "steps": total_steps, "mode": "soft"}],
        "terminal_rule": "last_phase_end",
    }
    effective: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "run": {"root_seed": root_seed},
        "schedule": copy.deepcopy(sched_cfg),
    }
    cfg_digest = sha256_canonical_json(effective)
    resolved_cfg: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "config_digest": cfg_digest,
        "raw": copy.deepcopy(effective),
        "effective": effective,
        "sources": {"run.root_seed": "config"},
    }
    prob_doc: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "aa_alphabet": list(AF3_ALPHABET),
        "root_seed": root_seed,
        "init_mode": "normal",
        "init_std": 0.1,
        "init_sequence_logit": 0.0,
        "init_sequences": None,
        "init_vars": None,
        "init_vars_blob_rel": None,
        "design_vars": {"v0": 2},
        "states": [{"state_id": sid, "chains": []} for sid in state_ids],
        "allow_zero_design_vars": False,
    }
    prob_digest = sha256_canonical_json(prob_doc)
    prob_doc["problem_digest"] = prob_digest
    sched_doc: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        **copy.deepcopy(sched_cfg),
        "planned_total_steps": total_steps,
    }
    return resolved_cfg, prob_doc, sched_doc, cfg_digest, prob_digest


def _make_ce_and_distos(
    proto: EvalProtocol,
    *,
    seq_idx: int,
    aa_pair: str,
    score: float,
    logit_scale: float,
    state_ids: tuple[str, ...] = ("state_0",),
) -> tuple[DiscreteCandidate, CandidateEval, dict[str, DistogramOutput]]:
    cand = DiscreteCandidate(
        var_seqs={"v0": aa_pair},
        state_chain_seqs={sid: {"A": aa_pair} for sid in state_ids},
        ligand_digests={sid: {} for sid in state_ids},
        alphabet_digest=AF3_ALPHABET_DIGEST,
    )
    distos: dict[str, DistogramOutput] = {}
    for s_i, sid in enumerate(state_ids):
        logits = np.full((2, 2, 64), float(logit_scale + s_i * 0.13), dtype=np.float32)
        distos[sid] = DistogramOutput(
            logits=logits,
            probs=np.full((2, 2, 64), 1.0 / 64.0, dtype=np.float32),
            bin_edges=np.linspace(2.3125, 21.6875, 63, dtype=np.float32),
            contact_probs=np.full((2, 2), 19.0 / 64.0, dtype=np.float32),
            pair_valid_mask=np.ones((2, 2), dtype=bool),
            topology_digest="a" * 64,
            atom_map_digest="b" * 64,
            identity_digest="c" * 64,
        )
    ev = CandidateEval(
        commit_seq=seq_idx,
        source_step=seq_idx,
        candidate=cand,
        eval_score=float(score),
        eval_terms={"main": float(score)},
        eval_direction="minimize",
        eval_protocol_digest=proto.eval_protocol_digest,
        topology_digests={sid: "a" * 64 for sid in state_ids},
        atom_map_digests={sid: "b" * 64 for sid in state_ids},
        identity_digests={sid: "c" * 64 for sid in state_ids},
        distogram_refs={},
        cache_hit=False,
    )
    return cand, ev, distos


def _make_opt_step(source_step: int, opt_loss: float) -> dict[str, Any]:
    return {
        "version": SCHEMA_VERSION,
        "source_step": source_step,
        "commit_seq": source_step + 1,
        "opt_loss": float(opt_loss),
        "opt_terms": {"main": float(opt_loss)},
        "phase_id": "p0",
        "seq_rep_mode": "soft",
        "atomic_feature_mode": "dynamic_argmax",
        "recycle_count": 0,
        "grad_record": None,
    }


def _build_valid_jobstore_run(
    run_dir: Path,
    *,
    run_id: str,
    scores: tuple[float, float] = (0.2, 0.8),
    aa_pairs: tuple[str, str] = ("AC", "AD"),
    logit_scales: tuple[float, float] = (0.0, 0.01),
    state_ids: tuple[str, ...] = ("state_0",),
    with_snapshot: bool = True,
) -> dict[str, Any]:
    """Create a schema-valid 2-commit COMPLETED run with distinct distograms & optional snapshot."""
    proto = _make_proto()
    resolved_cfg, prob_doc, sched_doc, cfg_dig, prob_dig = _make_static_docs(
        proto, total_steps=1, state_ids=state_ids
    )
    store = JobStore.create_exclusive(run_dir, run_id=run_id)
    try:
        store.write_static_json("config/resolved_config.json", resolved_cfg)
        store.write_static_json("config/problem_spec.json", prob_doc)
        store.write_static_json("config/schedule_spec.json", sched_doc)
        store.write_static_json("config/eval_protocol.json", eval_protocol_to_dict(proto))

        c0, e0, d0 = _make_ce_and_distos(
            proto, seq_idx=0, aa_pair=aa_pairs[0], score=scores[0], logit_scale=logit_scales[0], state_ids=state_ids
        )
        drefs0 = {
            sid: store.save_distogram_artifact(
                sid, d0[sid], seq_digest=c0.seq_digest, eval_protocol_digest=proto.eval_protocol_digest
            )
            for sid in state_ids
        }
        store.write_commit(e0, distogram_file_refs=drefs0)

        c1, e1, d1 = _make_ce_and_distos(
            proto, seq_idx=1, aa_pair=aa_pairs[1], score=scores[1], logit_scale=logit_scales[1], state_ids=state_ids
        )
        drefs1 = {
            sid: store.save_distogram_artifact(
                sid, d1[sid], seq_digest=c1.seq_digest, eval_protocol_digest=proto.eval_protocol_digest
            )
            for sid in state_ids
        }
        store.write_opt_step(0, _make_opt_step(0, scores[1]))
        store.write_commit(e1, distogram_file_refs=drefs1)

        ev0_d = candidate_eval_to_dict(e0, distogram_file_refs=drefs0)
        ev1_d = candidate_eval_to_dict(e1, distogram_file_refs=drefs1)
        best_ev, best_drefs, best_d = (e0, drefs0, ev0_d) if scores[0] <= scores[1] else (e1, drefs1, ev1_d)

        snap = None
        if with_snapshot:
            sched_host, rng_host = make_valid_snapshot_schedule_and_rng(step_index=1, total_steps=1, root_seed=17)
            hd = HardDecision(
                step_index=1,
                var_hard_aa_ids={"v0": tuple(AF3_ALPHABET.index(ch) for ch in aa_pairs[1])},
                discrete_candidate=c1,
                projection_mode="logits_argmax",
                schedule_digest=sched_host["schedule_digest"],
                rng_key_digest=rng_host["rep_key_digest"],
            )
            snap = store.write_snapshot(
                commit_seq=1,
                step_index=1,
                design_vars={"v0": np.zeros((2, 20), dtype=np.float32)},
                optimizer_state_host={"step": 1},
                schedule_state_host=sched_host,
                schedule_extra_arrays=None,
                rng_state=rng_host,
                hard_decision=hd,
                parent_history_dicts=[ev0_d, ev1_d],
                final_eval_dict=ev1_d,
                best_eval_dict=best_d,
                compatibility={"extensions": {}},
                eval_protocol_digest=proto.eval_protocol_digest,
                alphabet_digest=AF3_ALPHABET_DIGEST,
                precision_policy_digest=proto.precision_policy.policy_digest,
            )

        res_final = Result(
            result_id="res_final_1",
            role="final",
            commit_seq=1,
            candidate_eval=e1,
            comparability_scope=proto.comparability_scope,
            available=True,
            valid_scope="completed",
        )
        res_best = Result(
            result_id=f"res_best_{best_ev.commit_seq}",
            role="best",
            commit_seq=best_ev.commit_seq,
            candidate_eval=best_ev,
            comparability_scope=proto.comparability_scope,
            available=True,
            valid_scope="completed",
        )
        store.publish_revision(
            run_status=RunStatus.COMPLETED,
            config_digest=cfg_dig,
            input_digest=prob_dig,
            eval_protocol_digest=proto.eval_protocol_digest,
            provenance={"source": "v12_integration_fixture"},
            resumable=with_snapshot,
            non_resumable_reasons=() if with_snapshot else ("no_snapshot",),
            parent_ref=None,
            latest_commit_seq=1,
            num_commits=2,
            num_opt_steps=1,
            final_result=result_to_dict(res_final, distogram_file_refs=drefs1),
            best_result=result_to_dict(res_best, distogram_file_refs=best_drefs),
            results_status_note="completed",
            stopped_early=False,
            stop_reason=None,
            exportable=True,
            elapsed_seconds=0.1,
            diagnostic=None,
            control_requests=[],
        )
        return {"drefs0": drefs0, "drefs1": drefs1, "snap": snap, "input_digest": prob_dig}
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Shared module-scoped real CPU COMPLETED run with confirmed snapshot
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_completed_run_with_snapshot(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Produce ONE real synthetic CPU COMPLETED run (total_steps=2, snap_000001) with real distograms."""
    root = tmp_path_factory.mktemp("v12_real_base")
    weights = root / "dummy_weights.bin"
    weights.write_bytes(b"v12-dummy-weights")
    cfg = make_compact_single_state_config(
        total_steps=2,
        eval_rng_policy="per_step",
        root_seed=17,
        eval_seed=17,
        learning_rate=0.8,
        weights_path=str(weights),
        retain_distograms=True,
        optimizer_id="m4_fixture.obs_momentum",
        optimizer_version="1.0.0",
        optimizer_params={"learning_rate": 0.8, "beta": 0.2},
        optimizer_state_version=1,
        optimizer_restore_compatibility="m4_fixture.obs_momentum:v1",
    )
    cfg_path = write_toml_config(root / "base.toml", cfg)
    run_dir = root / "base_run"
    ready_f = root / "base.ready"
    release_f = root / "base.release"

    proc = _spawn_worker_cli(
        [
            "run",
            "--config",
            str(cfg_path),
            "--output",
            str(run_dir),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
            "--optimizer-impl",
            OBS_MOMENTUM_OPT_REF,
        ],
        adapter_spec={
            "adapter_shape": "loaded_params",
            "precision_preset": "fp32_verification",
            "pause_on_eager_call": 2,
            "ready_file": str(ready_f),
            "release_file": str(release_f),
            "barrier_timeout_s": 60.0,
        },
        tmp_dir=root,
    )
    try:
        _wait_for_file(ready_f, proc=proc)
        cp_rec = api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(run_dir)}))
        assert cp_rec.request_status in (RequestStatus.ACCEPTED, RequestStatus.DONE)
        release_f.write_text("go\n", encoding="utf-8")
        out, err = proc.communicate(timeout=120.0)
        assert proc.returncode == 0, f"Worker failed rc={proc.returncode}\nSTDOUT:\n{out}\nSTDERR:\n{err}"
        fin = _parse_single_json(out)
        assert fin["run_status"] == RunStatus.COMPLETED.value
        assert fin["payload"]["num_commits"] == 3
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)

    snap_id = "snap_000001"
    exts = ExtensionBindings(
        opt_loss=ExtensionRef(PURE_HARD_LOSS_REF),
        optimizer=ExtensionRef(OBS_MOMENTUM_OPT_REF),
    )
    return {
        "run_dir": run_dir,
        "snap_id": snap_id,
        "exts": exts,
        "cfg_path": cfg_path,
        "weights_path": weights,
    }


# ===========================================================================
# G1: Distogram ref mismatch — first-time publisher + disk/export/check/resume
# ===========================================================================


def test_v12_g1_distogram_ref_binding_first_publish_disk_export_resume_and_controls(
    tmp_path: Path,
    real_completed_run_with_snapshot: dict[str, Any],
) -> None:
    """Mismatched distogram ref fails on first publish AND all read/export/resume paths."""
    # ------------------------------------------------------------------
    # 1A. FIRST-TIME publisher mismatch (NO post-hoc re-signing!)
    #     Commit 1 borrows commit 0's relpath+sha256 while keeping commit 1's content_digest.
    # ------------------------------------------------------------------
    proto = _make_proto()
    resolved_cfg, prob_doc, sched_doc, cfg_dig, prob_dig = _make_static_docs(proto, total_steps=1)

    d_first = tmp_path / "g1_first_publish_mismatch"
    store = JobStore.create_exclusive(d_first, run_id="run-g1-first")
    try:
        store.write_static_json("config/resolved_config.json", resolved_cfg)
        store.write_static_json("config/problem_spec.json", prob_doc)
        store.write_static_json("config/schedule_spec.json", sched_doc)
        store.write_static_json("config/eval_protocol.json", eval_protocol_to_dict(proto))

        c0, e0, d0 = _make_ce_and_distos(proto, seq_idx=0, aa_pair="AC", score=1.0, logit_scale=0.0)
        ref0 = store.save_distogram_artifact(
            "state_0", d0["state_0"], seq_digest=c0.seq_digest, eval_protocol_digest=proto.eval_protocol_digest
        )
        store.write_commit(e0, distogram_file_refs={"state_0": ref0})

        c1, e1, d1 = _make_ce_and_distos(proto, seq_idx=1, aa_pair="AD", score=0.5, logit_scale=0.01)
        ref1 = store.save_distogram_artifact(
            "state_0", d1["state_0"], seq_digest=c1.seq_digest, eval_protocol_digest=proto.eval_protocol_digest
        )
        assert ref0["content_digest"] != ref1["content_digest"]
        assert ref0["relpath"] != ref1["relpath"]

        bad_ref1 = dict(ref1)
        bad_ref1["relpath"] = ref0["relpath"]
        bad_ref1["sha256"] = ref0["sha256"]
        bad_drefs1 = {"state_0": bad_ref1}

        store.write_opt_step(0, _make_opt_step(0, 0.5))

        res_final = Result(
            result_id="res_final_1", role="final", commit_seq=1, candidate_eval=e1,
            comparability_scope=proto.comparability_scope, available=True, valid_scope="completed",
        )
        res_best = Result(
            result_id="res_best_1", role="best", commit_seq=1, candidate_eval=e1,
            comparability_scope=proto.comparability_scope, available=True, valid_scope="completed",
        )

        # First-time publisher sequence MUST fail INTEGRITY (at write_commit or publish_revision)
        with pytest.raises(HallucinationLabError) as ei_first:
            store.write_commit(e1, distogram_file_refs=bad_drefs1)
            store.publish_revision(
                run_status=RunStatus.COMPLETED,
                config_digest=cfg_dig,
                input_digest=prob_dig,
                eval_protocol_digest=proto.eval_protocol_digest,
                provenance={"source": "g1_first"},
                resumable=False,
                non_resumable_reasons=("no_snapshot",),
                parent_ref=None,
                latest_commit_seq=1,
                num_commits=2,
                num_opt_steps=1,
                final_result=result_to_dict(res_final, distogram_file_refs=bad_drefs1),
                best_result=result_to_dict(res_best, distogram_file_refs=bad_drefs1),
                results_status_note="completed",
                stopped_early=False,
                stop_reason=None,
                exportable=True,
                elapsed_seconds=0.05,
                diagnostic=None,
                control_requests=[],
            )
        assert ei_first.value.diagnostic.code == ErrorCode.INTEGRITY
        assert not (d_first / "current.json").exists(), "Mismatched first publish MUST NOT commit current.json"
    finally:
        store.close()

    # 1B. First-time publish_revision & write_snapshot with VALID commits on disk,
    #     but mismatched final_result / best_result / snapshot parent_history_dicts
    d_first_res = tmp_path / "g1_first_publish_result_mismatch"
    store2 = JobStore.create_exclusive(d_first_res, run_id="run-g1-first-res")
    try:
        store2.write_static_json("config/resolved_config.json", resolved_cfg)
        store2.write_static_json("config/problem_spec.json", prob_doc)
        store2.write_static_json("config/schedule_spec.json", sched_doc)
        store2.write_static_json("config/eval_protocol.json", eval_protocol_to_dict(proto))

        c0, e0, d0 = _make_ce_and_distos(proto, seq_idx=0, aa_pair="AC", score=0.2, logit_scale=0.0)
        ref0 = store2.save_distogram_artifact(
            "state_0", d0["state_0"], seq_digest=c0.seq_digest, eval_protocol_digest=proto.eval_protocol_digest
        )
        store2.write_commit(e0, distogram_file_refs={"state_0": ref0})

        c1, e1, d1 = _make_ce_and_distos(proto, seq_idx=1, aa_pair="AD", score=0.8, logit_scale=0.01)
        ref1 = store2.save_distogram_artifact(
            "state_0", d1["state_0"], seq_digest=c1.seq_digest, eval_protocol_digest=proto.eval_protocol_digest
        )
        store2.write_opt_step(0, _make_opt_step(0, 0.8))
        store2.write_commit(e1, distogram_file_refs={"state_0": ref1})

        bad_ref1 = dict(ref1, relpath=ref0["relpath"], sha256=ref0["sha256"])
        bad_ref0 = dict(ref0, relpath=ref1["relpath"], sha256=ref1["sha256"])
        ev0_ok = candidate_eval_to_dict(e0, distogram_file_refs={"state_0": ref0})
        ev1_ok = candidate_eval_to_dict(e1, distogram_file_refs={"state_0": ref1})
        ev1_bad = candidate_eval_to_dict(e1, distogram_file_refs={"state_0": bad_ref1})

        # write_snapshot with mismatched parent_history_dicts MUST reject INTEGRITY
        sched_host, rng_host = make_valid_snapshot_schedule_and_rng(step_index=1, total_steps=1, root_seed=17)
        hd = HardDecision(
            step_index=1, var_hard_aa_ids={"v0": (0, 2)}, discrete_candidate=c1,
            projection_mode="logits_argmax",
            schedule_digest=sched_host["schedule_digest"], rng_key_digest=rng_host["rep_key_digest"],
        )
        _assert_api_raises(
            store2.write_snapshot,
            commit_seq=1, step_index=1,
            design_vars={"v0": np.zeros((2, 20), dtype=np.float32)},
            optimizer_state_host={"step": 1},
            schedule_state_host=sched_host, schedule_extra_arrays=None,
            rng_state=rng_host, hard_decision=hd,
            parent_history_dicts=[ev0_ok, ev1_bad],
            final_eval_dict=ev1_ok, best_eval_dict=ev0_ok,
            compatibility={"extensions": {}},
            eval_protocol_digest=proto.eval_protocol_digest,
            alphabet_digest=AF3_ALPHABET_DIGEST,
            precision_policy_digest=proto.precision_policy.policy_digest,
            expected_code=ErrorCode.INTEGRITY,
            label="g1_write_snapshot_bad_history",
        )

        # publish_revision with mismatched final_result OR best_result MUST reject INTEGRITY
        res_f = Result(
            result_id="res_final_1", role="final", commit_seq=1, candidate_eval=e1,
            comparability_scope=proto.comparability_scope, available=True, valid_scope="completed",
        )
        res_b = Result(
            result_id="res_best_0", role="best", commit_seq=0, candidate_eval=e0,
            comparability_scope=proto.comparability_scope, available=True, valid_scope="completed",
        )
        for tag, f_dref, b_dref in (
            ("bad_final", {"state_0": bad_ref1}, {"state_0": ref0}),
            ("bad_best", {"state_0": ref1}, {"state_0": bad_ref0}),
        ):
            _assert_api_raises(
                store2.publish_revision,
                run_status=RunStatus.COMPLETED,
                config_digest=cfg_dig,
                input_digest=prob_dig,
                eval_protocol_digest=proto.eval_protocol_digest,
                provenance={"source": tag},
                resumable=False,
                non_resumable_reasons=("no_snapshot",),
                parent_ref=None,
                latest_commit_seq=1,
                num_commits=2,
                num_opt_steps=1,
                final_result=result_to_dict(res_f, distogram_file_refs=f_dref),
                best_result=result_to_dict(res_b, distogram_file_refs=b_dref),
                results_status_note="completed",
                stopped_early=False,
                stop_reason=None,
                exportable=True,
                elapsed_seconds=0.05,
                diagnostic=None,
                control_requests=[],
                expected_code=ErrorCode.INTEGRITY,
                label=f"g1_first_publish_{tag}",
            )
            assert not (d_first_res / "current.json").exists()
    finally:
        store2.close()

    # ------------------------------------------------------------------
    # 2. Disk-tampered (re-signed) mismatch across commit/final/best/parent_history
    #    on BOTH controlled best!=final run AND real production-emitted CPU run (with resume!)
    # ------------------------------------------------------------------
    base_js = tmp_path / "g1_valid_best_ne_final"
    js_info = _build_valid_jobstore_run(
        base_js, run_id="run-g1-valid", scores=(0.2, 0.8), aa_pairs=("AC", "AD"), logit_scales=(0.0, 0.01), with_snapshot=True
    )
    snap_js = js_info["snap"]["snapshot_id"]

    # Case 2a: Tamper commit_000001 + manifest.final_result (swap relpath+sha256 -> commit 0)
    d_bad_final = tmp_path / "g1_disk_bad_final"
    shutil.copytree(base_js, d_bad_final)
    c1_p = d_bad_final / "commits/commit_000001.json"
    c1_doc = json.loads(c1_p.read_text(encoding="utf-8"))
    c1_doc["distogram_refs"]["state_0"]["relpath"] = js_info["drefs0"]["state_0"]["relpath"]
    c1_doc["distogram_refs"]["state_0"]["sha256"] = js_info["drefs0"]["state_0"]["sha256"]
    c1_p.write_bytes((json.dumps(c1_doc, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    ptr_f = json.loads((d_bad_final / "current.json").read_text(encoding="utf-8"))
    man_f = json.loads((d_bad_final / ptr_f["manifest_relpath"]).read_text(encoding="utf-8"))
    man_f["final_result"]["candidate_eval"]["distogram_refs"]["state_0"]["relpath"] = js_info["drefs0"]["state_0"]["relpath"]
    man_f["final_result"]["candidate_eval"]["distogram_refs"]["state_0"]["sha256"] = js_info["drefs0"]["state_0"]["sha256"]
    (d_bad_final / ptr_f["manifest_relpath"]).write_bytes((json.dumps(man_f, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    _resign_all_commits_snapshots_and_manifest(d_bad_final)

    # Case 2b: Tamper commit_000000 + manifest.best_result (swap relpath+sha256 -> commit 1)
    d_bad_best = tmp_path / "g1_disk_bad_best"
    shutil.copytree(base_js, d_bad_best)
    c0_p = d_bad_best / "commits/commit_000000.json"
    c0_doc = json.loads(c0_p.read_text(encoding="utf-8"))
    c0_doc["distogram_refs"]["state_0"]["relpath"] = js_info["drefs1"]["state_0"]["relpath"]
    c0_doc["distogram_refs"]["state_0"]["sha256"] = js_info["drefs1"]["state_0"]["sha256"]
    c0_p.write_bytes((json.dumps(c0_doc, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    ptr_b = json.loads((d_bad_best / "current.json").read_text(encoding="utf-8"))
    man_b = json.loads((d_bad_best / ptr_b["manifest_relpath"]).read_text(encoding="utf-8"))
    man_b["best_result"]["candidate_eval"]["distogram_refs"]["state_0"]["relpath"] = js_info["drefs1"]["state_0"]["relpath"]
    man_b["best_result"]["candidate_eval"]["distogram_refs"]["state_0"]["sha256"] = js_info["drefs1"]["state_0"]["sha256"]
    (d_bad_best / ptr_b["manifest_relpath"]).write_bytes((json.dumps(man_b, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    _resign_all_commits_snapshots_and_manifest(d_bad_best)

    # Case 2c: Tamper snapshot parent_history.json ONLY (re-signed)
    d_bad_hist = tmp_path / "g1_disk_bad_snap_history"
    shutil.copytree(base_js, d_bad_hist)
    ph_p = d_bad_hist / "snapshots" / snap_js / "parent_history.json"
    ph_doc = json.loads(ph_p.read_text(encoding="utf-8"))
    ph_doc["commits"][1]["distogram_refs"]["state_0"]["relpath"] = js_info["drefs0"]["state_0"]["relpath"]
    ph_doc["commits"][1]["distogram_refs"]["state_0"]["sha256"] = js_info["drefs0"]["state_0"]["sha256"]
    ph_p.write_bytes((json.dumps(ph_doc, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    _resign_all_commits_snapshots_and_manifest(d_bad_hist)

    for tag, bad_dir in (("disk_bad_final", d_bad_final), ("disk_bad_best", d_bad_best), ("disk_bad_snap_history", d_bad_hist)):
        before = snapshot_tree_hashes(bad_dir)
        _assert_api_raises(
            load_run_state, bad_dir, verify_artifacts=True,
            expected_code=ErrorCode.INTEGRITY, label=f"{tag}/load_run_state",
        )
        _assert_api_raises(
            api.status, Request(operation="status", inputs={"run_dir": str(bad_dir)}),
            expected_code=ErrorCode.INTEGRITY, label=f"{tag}/api.status",
        )
        _assert_cli_fails(["status", "--run-dir", str(bad_dir)], expected_rc=4, expected_code=ErrorCode.INTEGRITY, label=f"{tag}/cli.status")
        out_j = tmp_path / f"g1_exp_fail_json_{tag}"
        out_m = tmp_path / f"g1_exp_fail_md_{tag}"
        _assert_api_raises(
            api.check,
            Request(operation="check", inputs={"target_operation": "export", "run_dir": str(bad_dir), "output_dir": str(out_j), "format": "json"}),
            expected_code=ErrorCode.INTEGRITY, label=f"{tag}/check_export",
        )
        _assert_cli_fails(
            ["export", "--run-dir", str(bad_dir), "--output", str(out_j), "--format", "json"],
            expected_rc=4, expected_code=ErrorCode.INTEGRITY, label=f"{tag}/cli.export_json",
        )
        _assert_api_raises(
            api.export,
            Request(operation="export", inputs={"run_dir": str(bad_dir), "output_dir": str(out_m), "format": "markdown"}),
            expected_code=ErrorCode.INTEGRITY, label=f"{tag}/api.export_md",
        )
        _assert_api_raises(
            load_and_verify_snapshot, run_dir=bad_dir, snapshot_id=snap_js,
            expected_code=ErrorCode.INTEGRITY, label=f"{tag}/load_snapshot",
        )
        assert not out_j.exists() and not out_m.exists()
        assert snapshot_tree_hashes(bad_dir) == before

    # Case 2d: Real production-emitted CPU run + confirmed snapshot -> check(resume) & resume!
    real_dir: Path = real_completed_run_with_snapshot["run_dir"]
    real_snap: str = real_completed_run_with_snapshot["snap_id"]
    real_exts: ExtensionBindings = real_completed_run_with_snapshot["exts"]

    # Positive control on real production-emitted run: check(resume), resume, and export all PASS
    a_pos_chk = LoadedParamsShapedCpuAdapter()
    chk_res_ok = api.check(
        Request(operation="check", inputs={"target_operation": "resume", "run_dir": str(real_dir), "snapshot_id": real_snap}),
        extensions=real_exts,
        adapter=a_pos_chk,
    )
    assert chk_res_ok.request_status == RequestStatus.DONE
    assert a_pos_chk._inner.call_count == 0

    real_child_ok = tmp_path / "g1_real_resume_ok"
    res_ok = api.resume(
        Request(operation="resume", inputs={"run_dir": str(real_dir), "snapshot_id": real_snap, "output_dir": str(real_child_ok)}),
        extensions=real_exts,
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert res_ok.run_status == RunStatus.COMPLETED

    # Inject a distinct second distogram artifact in a copy of the real run if commit 0 & commit 1 deduped,
    # or use the real run's two distinct distograms, then mismatch commit 1 in BOTH commit_000001 and parent_history!
    d_real_bad = tmp_path / "g1_real_resume_mismatch"
    shutil.copytree(real_dir, d_real_bad)
    rc0 = json.loads((d_real_bad / "commits/commit_000000.json").read_text(encoding="utf-8"))
    rc1 = json.loads((d_real_bad / "commits/commit_000001.json").read_text(encoding="utf-8"))
    rc2 = json.loads((d_real_bad / "commits/commit_000002.json").read_text(encoding="utf-8"))
    s0_key = next(iter(rc0["distogram_refs"].keys()))
    r0_ref, r1_ref, r2_ref = rc0["distogram_refs"][s0_key], rc1["distogram_refs"][s0_key], rc2["distogram_refs"][s0_key]
    # Pick a donor ref distinct from commit 1's distogram (or commit 0/2); if all deduped, tamper commit 1's content_digest
    donor_ref = r0_ref if r0_ref["relpath"] != r1_ref["relpath"] else (r2_ref if r2_ref["relpath"] != r1_ref["relpath"] else None)
    if donor_ref is not None:
        rc1["distogram_refs"][s0_key]["relpath"] = donor_ref["relpath"]
        rc1["distogram_refs"][s0_key]["sha256"] = donor_ref["sha256"]
    else:
        rc1["distogram_refs"][s0_key]["content_digest"] = "0" * 64 if r1_ref["content_digest"] != "0" * 64 else "1" * 64
    (d_real_bad / "commits/commit_000001.json").write_bytes((json.dumps(rc1, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    rph_p = d_real_bad / "snapshots" / real_snap / "parent_history.json"
    rph = json.loads(rph_p.read_text(encoding="utf-8"))
    rph["commits"][1]["distogram_refs"][s0_key] = copy.deepcopy(rc1["distogram_refs"][s0_key])
    rph_p.write_bytes((json.dumps(rph, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    _resign_all_commits_snapshots_and_manifest(d_real_bad)
    real_bad_before = snapshot_tree_hashes(d_real_bad)

    a_bad_chk = LoadedParamsShapedCpuAdapter()
    _assert_api_raises(
        api.check,
        Request(operation="check", inputs={"target_operation": "resume", "run_dir": str(d_real_bad), "snapshot_id": real_snap}),
        extensions=real_exts,
        adapter=a_bad_chk,
        expected_code=ErrorCode.INTEGRITY,
        label="g1_real_check_resume_mismatch",
    )
    assert a_bad_chk._inner.call_count == 0

    a_bad_res = LoadedParamsShapedCpuAdapter()
    real_child_fail = tmp_path / "g1_real_resume_fail"
    _assert_api_raises(
        api.resume,
        Request(operation="resume", inputs={"run_dir": str(d_real_bad), "snapshot_id": real_snap, "output_dir": str(real_child_fail)}),
        extensions=real_exts,
        adapter=a_bad_res,
        expected_code=ErrorCode.INTEGRITY,
        label="g1_real_resume_mismatch",
    )
    assert a_bad_res._inner.call_count == 0
    assert not real_child_fail.exists()
    assert snapshot_tree_hashes(d_real_bad) == real_bad_before

    # ------------------------------------------------------------------
    # 3. Positive controls: same-seq different-logits & multi-state runs
    # ------------------------------------------------------------------
    d_same_seq = tmp_path / "g1_pos_same_seq_diff_logits"
    same_info = _build_valid_jobstore_run(
        d_same_seq,
        run_id="run-g1-sameseq",
        scores=(1.0, 0.4),
        aa_pairs=("AC", "AC"),  # IDENTICAL sequence!
        logit_scales=(0.0, 0.25),  # DISTINCT logits!
        state_ids=("state_0",),
        with_snapshot=True,
    )
    assert same_info["drefs0"]["state_0"]["relpath"] != same_info["drefs1"]["state_0"]["relpath"]
    assert same_info["drefs0"]["state_0"]["content_digest"] != same_info["drefs1"]["state_0"]["content_digest"]

    st_ss = api.status(Request(operation="status", inputs={"run_dir": str(d_same_seq)}))
    assert st_ss.run_status == RunStatus.COMPLETED and st_ss.payload["exportable"] is True
    exp_ss = tmp_path / "g1_exp_sameseq_json"
    rc_ss, doc_ss = _run_cli_inproc(["export", "--run-dir", str(d_same_seq), "--output", str(exp_ss), "--format", "json"])
    assert rc_ss == 0 and doc_ss["request_status"] == RequestStatus.DONE.value
    sum_ss = json.loads((exp_ss / "summary.json").read_text(encoding="utf-8"))
    assert sum_ss["final"]["candidate_eval"]["distogram_refs"]["state_0"]["content_digest"] == same_info["drefs1"]["state_0"]["content_digest"]
    exp_ss_npz = exp_ss / sum_ss["final"]["candidate_eval"]["distogram_refs"]["state_0"]["relpath"]
    assert _sha256_file(exp_ss_npz) == same_info["drefs1"]["state_0"]["sha256"]
    assert load_and_verify_snapshot(run_dir=d_same_seq, snapshot_id=same_info["snap"]["snapshot_id"]).snapshot_id == "snap_000001"

    d_multi = tmp_path / "g1_pos_multistate"
    ms_info = _build_valid_jobstore_run(
        d_multi,
        run_id="run-g1-multistate",
        scores=(0.9, 0.3),
        aa_pairs=("AC", "AD"),
        logit_scales=(0.0, 0.05),
        state_ids=("state_0", "state_1"),
        with_snapshot=True,
    )
    assert ms_info["drefs1"]["state_0"]["content_digest"] != ms_info["drefs1"]["state_1"]["content_digest"]
    exp_ms_j = tmp_path / "g1_exp_multistate_json"
    exp_ms_m = tmp_path / "g1_exp_multistate_md"
    rc_ms, doc_ms = _run_cli_inproc(["export", "--run-dir", str(d_multi), "--output", str(exp_ms_j), "--format", "json"])
    assert rc_ms == 0 and doc_ms["request_status"] == RequestStatus.DONE.value
    rec_ms_m = api.export(Request(operation="export", inputs={"run_dir": str(d_multi), "output_dir": str(exp_ms_m), "format": "markdown"}))
    assert rec_ms_m.request_status == RequestStatus.DONE
    sum_ms = json.loads((exp_ms_j / "summary.json").read_text(encoding="utf-8"))
    for sid in ("state_0", "state_1"):
        ref_exp = sum_ms["final"]["candidate_eval"]["distogram_refs"][sid]
        assert ref_exp["content_digest"] == ms_info["drefs1"][sid]["content_digest"]
        assert _sha256_file(exp_ms_j / ref_exp["relpath"]) == ms_info["drefs1"][sid]["sha256"]
    assert load_and_verify_snapshot(run_dir=d_multi, snapshot_id=ms_info["snap"]["snapshot_id"]).snapshot_id == "snap_000001"


# ===========================================================================
# G2: Missing or malformed manifest input_digest / provenance
# ===========================================================================


def test_v12_g2_missing_or_invalid_manifest_input_digest_and_provenance(
    tmp_path: Path,
    real_completed_run_with_snapshot: dict[str, Any],
) -> None:
    """Missing/invalid input_digest or provenance fails INTEGRITY with no bogus export."""
    real_dir: Path = real_completed_run_with_snapshot["run_dir"]
    real_snap: str = real_completed_run_with_snapshot["snap_id"]
    real_exts: ExtensionBindings = real_completed_run_with_snapshot["exts"]

    # Positive control: intact real run exports exact non-empty 64-hex input_digest and provenance mapping
    exp_ok = tmp_path / "g2_exp_ok"
    rc_ok, doc_ok = _run_cli_inproc(["export", "--run-dir", str(real_dir), "--output", str(exp_ok), "--format", "json"])
    assert rc_ok == 0 and doc_ok["request_status"] == RequestStatus.DONE.value
    sum_ok = json.loads((exp_ok / "summary.json").read_text(encoding="utf-8"))
    assert isinstance(sum_ok["input_digest"], str) and len(sum_ok["input_digest"]) == 64
    assert isinstance(sum_ok["provenance"], dict) and len(sum_ok["provenance"]) > 0
    prob_ok = json.loads((real_dir / "config/problem_spec.json").read_text(encoding="utf-8"))
    assert prob_ok.get("problem_digest") == sum_ok["input_digest"]

    mutations: list[tuple[str, Callable[[dict[str, Any]], None]]] = [
        ("missing_input_digest", lambda m: m.pop("input_digest", None)),
        ("empty_input_digest", lambda m: m.__setitem__("input_digest", "")),
        ("non_hex_input_digest", lambda m: m.__setitem__("input_digest", "i" * 64)),
        ("missing_provenance", lambda m: m.pop("provenance", None)),
        ("empty_provenance", lambda m: m.__setitem__("provenance", {})),
        ("null_provenance", lambda m: m.__setitem__("provenance", None)),
        ("list_provenance", lambda m: m.__setitem__("provenance", ["not", "a", "mapping"])),
    ]

    for tag, mut_fn in mutations:
        d_mut = tmp_path / f"g2_{tag}"
        shutil.copytree(real_dir, d_mut)
        ptr = json.loads((d_mut / "current.json").read_text(encoding="utf-8"))
        man = json.loads((d_mut / ptr["manifest_relpath"]).read_text(encoding="utf-8"))
        mut_fn(man)
        _resign_manifest_and_pointer(d_mut, man)
        before = snapshot_tree_hashes(d_mut)

        # status & check(status) — Python API & CLI
        _assert_api_raises(
            api.status, Request(operation="status", inputs={"run_dir": str(d_mut)}),
            expected_code=ErrorCode.INTEGRITY, label=f"{tag}/api.status",
        )
        _assert_cli_fails(["status", "--run-dir", str(d_mut)], expected_rc=4, expected_code=ErrorCode.INTEGRITY, label=f"{tag}/cli.status")
        _assert_cli_fails(
            ["check", "--operation", "status", "--run-dir", str(d_mut)],
            expected_rc=4, expected_code=ErrorCode.INTEGRITY, label=f"{tag}/cli.check_status",
        )

        # check(export) & export (JSON + Markdown) — Python API & CLI; no export dir created!
        out_j = tmp_path / f"g2_exp_json_{tag}"
        out_m = tmp_path / f"g2_exp_md_{tag}"
        _assert_api_raises(
            api.check,
            Request(operation="check", inputs={"target_operation": "export", "run_dir": str(d_mut), "output_dir": str(out_j), "format": "json"}),
            expected_code=ErrorCode.INTEGRITY, label=f"{tag}/api.check_export",
        )
        _assert_cli_fails(
            ["export", "--run-dir", str(d_mut), "--output", str(out_j), "--format", "json"],
            expected_rc=4, expected_code=ErrorCode.INTEGRITY, label=f"{tag}/cli.export_json",
        )
        _assert_api_raises(
            api.export,
            Request(operation="export", inputs={"run_dir": str(d_mut), "output_dir": str(out_m), "format": "markdown"}),
            expected_code=ErrorCode.INTEGRITY, label=f"{tag}/api.export_md",
        )
        assert not out_j.exists() and not out_m.exists()

        # check(resume) & resume — zero adapter forward calls, no child dir created!
        a_chk = LoadedParamsShapedCpuAdapter()
        _assert_api_raises(
            api.check,
            Request(operation="check", inputs={"target_operation": "resume", "run_dir": str(d_mut), "snapshot_id": real_snap}),
            extensions=real_exts, adapter=a_chk,
            expected_code=ErrorCode.INTEGRITY, label=f"{tag}/api.check_resume",
        )
        assert a_chk._inner.call_count == 0

        a_res = LoadedParamsShapedCpuAdapter()
        child_out = tmp_path / f"g2_child_{tag}"
        _assert_api_raises(
            api.resume,
            Request(operation="resume", inputs={"run_dir": str(d_mut), "snapshot_id": real_snap, "output_dir": str(child_out)}),
            extensions=real_exts, adapter=a_res,
            expected_code=ErrorCode.INTEGRITY, label=f"{tag}/api.resume",
        )
        assert a_res._inner.call_count == 0
        assert not child_out.exists()
        assert snapshot_tree_hashes(d_mut) == before


# ===========================================================================
# G3: Corrupted current.json pointer -> INTEGRITY/4; 4301-digit int -> CONFIG/2
# ===========================================================================


def test_v12_g3_corrupted_pointer_and_oversized_int_error_classification_and_controls(
    tmp_path: Path,
    real_completed_run_with_snapshot: dict[str, Any],
) -> None:
    """Pointer NUL/surrogate -> INTEGRITY/4, 4301-digit TOML/--set -> CONFIG/2, controls pass."""
    real_dir: Path = real_completed_run_with_snapshot["run_dir"]
    real_snap: str = real_completed_run_with_snapshot["snap_id"]
    real_exts: ExtensionBindings = real_completed_run_with_snapshot["exts"]
    valid_cfg_path: Path = real_completed_run_with_snapshot["cfg_path"]

    # ------------------------------------------------------------------
    # 1. Corrupted current.json manifest_relpath (NUL & lone surrogate \ud800) -> INTEGRITY/4
    # ------------------------------------------------------------------
    for label, raw_rel_json in (
        ("nul", '"manifests/rev_000001.json\\u0000bad"'),
        ("lone_surrogate_ud800", '"manifests/rev_\\ud800.json"'),
    ):
        d_ptr = tmp_path / f"g3_ptr_{label}"
        shutil.copytree(real_dir, d_ptr)
        ptr = json.loads((d_ptr / "current.json").read_text(encoding="utf-8"))
        ptr_text = (
            "{\n"
            f'  "version": {ptr["version"]},\n'
            f'  "run_id": {json.dumps(ptr["run_id"])},\n'
            f'  "revision": {ptr["revision"]},\n'
            f'  "run_status": {json.dumps(ptr["run_status"])},\n'
            f'  "manifest_relpath": {raw_rel_json},\n'
            f'  "manifest_sha256": {json.dumps(ptr["manifest_sha256"])}\n'
            "}\n"
        )
        (d_ptr / "current.json").write_text(ptr_text, encoding="utf-8")
        before = snapshot_tree_hashes(d_ptr)

        _assert_api_raises(
            api.status, Request(operation="status", inputs={"run_dir": str(d_ptr)}),
            expected_code=ErrorCode.INTEGRITY, label=f"ptr_{label}/api.status",
        )
        _assert_cli_fails(["status", "--run-dir", str(d_ptr)], expected_rc=4, expected_code=ErrorCode.INTEGRITY, label=f"ptr_{label}/cli.status")
        _assert_cli_fails(
            ["check", "--operation", "status", "--run-dir", str(d_ptr)],
            expected_rc=4, expected_code=ErrorCode.INTEGRITY, label=f"ptr_{label}/cli.check_status",
        )

        out_exp = tmp_path / f"g3_ptr_exp_{label}"
        _assert_cli_fails(
            ["check", "--operation", "export", "--run-dir", str(d_ptr), "--output", str(out_exp), "--format", "json"],
            expected_rc=4, expected_code=ErrorCode.INTEGRITY, label=f"ptr_{label}/cli.check_export",
        )
        _assert_cli_fails(
            ["export", "--run-dir", str(d_ptr), "--output", str(out_exp), "--format", "json"],
            expected_rc=4, expected_code=ErrorCode.INTEGRITY, label=f"ptr_{label}/cli.export",
        )
        assert not out_exp.exists()

        a_res = LoadedParamsShapedCpuAdapter()
        out_res = tmp_path / f"g3_ptr_res_{label}"
        _assert_api_raises(
            api.resume,
            Request(operation="resume", inputs={"run_dir": str(d_ptr), "snapshot_id": real_snap, "output_dir": str(out_res)}),
            extensions=real_exts, adapter=a_res,
            expected_code=ErrorCode.INTEGRITY, label=f"ptr_{label}/api.resume",
        )
        assert a_res._inner.call_count == 0
        assert not out_res.exists()
        assert snapshot_tree_hashes(d_ptr) == before

    # ------------------------------------------------------------------
    # 2. 4,301-digit decimal integer in TOML config file and CLI --set -> CONFIG/2
    # ------------------------------------------------------------------
    raw_valid_toml = valid_cfg_path.read_text(encoding="utf-8")
    assert "root_seed = 17" in raw_valid_toml

    for sign_tag, big_literal in (("pos4301", "1" * 4301), ("neg4301", "-" + "9" * 4301)):
        bad_toml = tmp_path / f"g3_big_{sign_tag}.toml"
        bad_toml.write_text(raw_valid_toml.replace("root_seed = 17", f"root_seed = {big_literal}", 1), encoding="utf-8")
        out_t = tmp_path / f"g3_out_toml_{sign_tag}"

        _assert_api_raises(
            api.check,
            Request(operation="check", inputs={"target_operation": "run", "config_path": str(bad_toml), "output_dir": str(out_t)}),
            extensions=real_exts,
            expected_code=ErrorCode.CONFIG,
            label=f"toml_{sign_tag}/api.check",
        )
        _assert_cli_fails(
            ["check", "--operation", "run", "--config", str(bad_toml), "--output", str(out_t), "--loss-impl", PURE_HARD_LOSS_REF, "--optimizer-impl", OBS_MOMENTUM_OPT_REF],
            expected_rc=2, expected_code=ErrorCode.CONFIG, label=f"toml_{sign_tag}/cli.check",
        )
        _assert_cli_fails(
            ["run", "--config", str(bad_toml), "--output", str(out_t), "--loss-impl", PURE_HARD_LOSS_REF, "--optimizer-impl", OBS_MOMENTUM_OPT_REF],
            expected_rc=2, expected_code=ErrorCode.CONFIG, label=f"toml_{sign_tag}/cli.run",
        )
        _assert_cli_fails(
            ["score", "--config", str(bad_toml), "--var-seq", "v0=ACDE", "--loss-impl", PURE_HARD_LOSS_REF],
            expected_rc=2, expected_code=ErrorCode.CONFIG, label=f"toml_{sign_tag}/cli.score",
        )
        assert not out_t.exists()

        # CLI --set override with 4,301-digit integer -> CONFIG/2
        out_s = tmp_path / f"g3_out_set_{sign_tag}"
        _assert_cli_fails(
            [
                "check", "--operation", "run",
                "--config", str(valid_cfg_path),
                "--output", str(out_s),
                "--loss-impl", PURE_HARD_LOSS_REF,
                "--optimizer-impl", OBS_MOMENTUM_OPT_REF,
                "--set", f"run.root_seed={big_literal}",
            ],
            expected_rc=2, expected_code=ErrorCode.CONFIG, label=f"set_{sign_tag}/cli.check",
        )
        _assert_cli_fails(
            [
                "run",
                "--config", str(valid_cfg_path),
                "--output", str(out_s),
                "--loss-impl", PURE_HARD_LOSS_REF,
                "--optimizer-impl", OBS_MOMENTUM_OPT_REF,
                "--set", f"run.root_seed={big_literal}",
            ],
            expected_rc=2, expected_code=ErrorCode.CONFIG, label=f"set_{sign_tag}/cli.run",
        )
        _assert_cli_fails(
            [
                "score",
                "--config", str(valid_cfg_path),
                "--var-seq", "v0=ACDE",
                "--loss-impl", PURE_HARD_LOSS_REF,
                "--set", f"run.root_seed={big_literal}",
            ],
            expected_rc=2, expected_code=ErrorCode.CONFIG, label=f"set_{sign_tag}/cli.score",
        )
        assert not out_s.exists()

    # ------------------------------------------------------------------
    # 3. Positive controls: normal ints, legal Unicode+spaces, POSIX surrogateescape path
    # ------------------------------------------------------------------
    # 3a. Normal integers via TOML and CLI --set
    rc_int, doc_int = _run_cli_inproc([
        "check", "--operation", "run",
        "--config", str(valid_cfg_path),
        "--output", str(tmp_path / "g3_pos_int_out"),
        "--loss-impl", PURE_HARD_LOSS_REF,
        "--optimizer-impl", OBS_MOMENTUM_OPT_REF,
        "--set", "run.root_seed=123456789",
    ])
    assert rc_int == 0 and doc_int["request_status"] == RequestStatus.DONE.value

    # 3b. Legal Unicode + spaces path (full real run + status + export)
    uni_dir = tmp_path / "αβ 测试 run dir"
    uni_w = tmp_path / "权重 weights file.bin"
    uni_w.write_bytes(b"weights")
    uni_cfg = make_compact_single_state_config(total_steps=1, weights_path=str(uni_w), root_seed=42)
    exts_simple = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))
    rec_uni = api.run(
        Request(operation="run", inputs={"output_dir": str(uni_dir)}, config=uni_cfg),
        extensions=exts_simple,
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert rec_uni.run_status == RunStatus.COMPLETED
    rc_ust, doc_ust = _run_cli_inproc(["status", "--run-dir", str(uni_dir)])
    assert rc_ust == 0 and doc_ust["run_status"] == RunStatus.COMPLETED.value
    uni_exp = tmp_path / "αβ 导出 out"
    rc_uex, doc_uex = _run_cli_inproc(["export", "--run-dir", str(uni_dir), "--output", str(uni_exp), "--format", "json"])
    assert rc_uex == 0 and doc_uex["request_status"] == RequestStatus.DONE.value

    # 3c. Legal POSIX raw-byte surrogateescape path (real run + OS subprocess CLI status + export)
    surr_dir = tmp_path / os.fsdecode(b"v12_run_\x80")
    surr_w = tmp_path / os.fsdecode(b"v12_w_\x80.bin")
    surr_w.write_bytes(b"weights")
    surr_cfg = make_compact_single_state_config(total_steps=1, weights_path=str(surr_w), root_seed=7)
    rec_surr = api.run(
        Request(operation="run", inputs={"output_dir": str(surr_dir)}, config=surr_cfg),
        extensions=exts_simple,
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert rec_surr.run_status == RunStatus.COMPLETED
    p_st = _run_real_cli_bytes(["status", "--run-dir", os.fsencode(str(surr_dir))], tmp_dir=tmp_path)
    assert p_st.returncode == 0, f"surrogateescape status failed: {p_st.stderr!r}"
    assert b"\x80" not in p_st.stdout
    st_parsed = json.loads(p_st.stdout.decode("utf-8", errors="strict"))
    assert st_parsed["run_status"] == RunStatus.COMPLETED.value
    assert st_parsed["payload"]["run_dir"] == str(surr_dir.resolve())

    surr_exp = tmp_path / os.fsdecode(b"v12_exp_\x80")
    p_ex = _run_real_cli_bytes(
        ["export", "--run-dir", os.fsencode(str(surr_dir)), "--output", os.fsencode(str(surr_exp)), "--format", "json"],
        tmp_dir=tmp_path,
    )
    assert p_ex.returncode == 0, f"surrogateescape export failed: {p_ex.stderr!r}"
    assert b"\x80" not in p_ex.stdout
    assert (surr_exp / "summary.json").is_file()


# ===========================================================================
# G4: Schedule fixed-mode + curve / single-sided weight preflight constraints
# ===========================================================================


def test_v12_g4_schedule_curve_mode_constraints_and_endpoint_controls(
    tmp_path: Path,
) -> None:
    """Fixed-mode weight curves & single-sided base errors fail CONFIG/2 preflight."""
    weights = tmp_path / "g4_weights.bin"
    weights.write_bytes(b"g4-weights")
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))

    def _cfg_with_schedule(sched: dict[str, Any]) -> dict[str, Any]:
        c = make_compact_single_state_config(total_steps=2, weights_path=str(weights), root_seed=17)
        c["schedule"] = sched
        return c

    # ------------------------------------------------------------------
    # 1. Negative cases: MUST reject CONFIG/2 in config.base or config.merged
    #    with 0 adapter forward calls and NO output_dir created (API & CLI)
    # ------------------------------------------------------------------
    negative_cases: list[tuple[str, dict[str, Any], dict[str, Any], list[str], str]] = [
        (
            "logits_sw_0_to_1_late_step",
            _cfg_with_schedule({
                "kind": "phased",
                "phases": [{
                    "phase_id": "p0", "steps": 2, "mode": "logits",
                    "alpha": 1.0, "temperature": 1.0,
                    "soft_weight": {"start": 0.0, "end": 1.0}, "hard_weight": 0.0,
                    "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0, "learning_rate": 0.1,
                }],
            }),
            {},
            [],
            "config.",
        ),
        (
            "terminal_hard_curve_override_end_0",
            _cfg_with_schedule({
                "kind": "phased",
                "phases": [{
                    "phase_id": "p0", "steps": 1, "mode": "logits",
                    "alpha": 1.0, "temperature": 1.0, "soft_weight": 0.0, "hard_weight": 0.0,
                    "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0, "learning_rate": 0.1,
                }],
                "terminal_rule": "explicit",
                "terminal_spec": {
                    "phase_id": "term", "mode": "hard", "alpha": 1.0, "temperature": 1.0,
                    "soft_weight": 0.0, "hard_weight": {"start": 0.5, "end": 1.0},
                    "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0,
                },
            }),
            {"schedule": {"terminal_spec": {"hard_weight": {"end": 0.0}}}},
            ["--set", "schedule.terminal_spec.hard_weight.end=0.0"],
            "config.merged",
        ),
        (
            "hard_omitted_hw_with_sw_curve",
            _cfg_with_schedule({
                "kind": "phased",
                "phases": [{
                    "phase_id": "p0", "steps": 2, "mode": "hard",
                    "alpha": 1.0, "temperature": 1.0,
                    "soft_weight": {"start": 0.0, "end": 1.0},
                    "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0, "learning_rate": 0.1,
                }],
            }),
            {},
            [],
            "config.",
        ),
        (
            "soft_sw_0.5_to_1_initial_illegal",
            _cfg_with_schedule({
                "kind": "phased",
                "phases": [{
                    "phase_id": "p0", "steps": 2, "mode": "soft",
                    "alpha": 1.0, "temperature": 1.0,
                    "soft_weight": {"start": 0.5, "end": 1.0}, "hard_weight": 0.0,
                    "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0, "learning_rate": 0.1,
                }],
            }),
            {},
            [],
            "config.",
        ),
        (
            "constant_hard_hw0_omitted_sw_masked_by_override",
            _cfg_with_schedule({
                "kind": "constant", "total_steps": 1, "mode": "hard",
                "alpha": 1.0, "temperature": 1.0, "hard_weight": 0.0,
                "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0, "learning_rate": 0.1,
            }),
            {"schedule": {"hard_weight": 1.0}},
            ["--set", "schedule.hard_weight=1.0"],
            "config.base",
        ),
        (
            "terminal_hard_hw0_omitted_sw_masked_by_override",
            _cfg_with_schedule({
                "kind": "phased",
                "phases": [{
                    "phase_id": "p0", "steps": 1, "mode": "logits",
                    "alpha": 1.0, "temperature": 1.0, "soft_weight": 0.0, "hard_weight": 0.0,
                    "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0, "learning_rate": 0.1,
                }],
                "terminal_rule": "explicit",
                "terminal_spec": {
                    "phase_id": "term", "mode": "hard", "alpha": 1.0, "temperature": 1.0, "hard_weight": 0.0,
                    "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0,
                },
            }),
            {"schedule": {"terminal_spec": {"hard_weight": 1.0}}},
            ["--set", "schedule.terminal_spec.hard_weight=1.0"],
            "config.base",
        ),
        (
            "steps1_zero_to_one_last_phase_end_violates_terminal",
            _cfg_with_schedule({
                "kind": "phased",
                "phases": [{
                    "phase_id": "p0", "steps": 1, "mode": "logits",
                    "alpha": 1.0, "temperature": 1.0,
                    "soft_weight": {"start": 0.0, "end": 1.0, "endpoint_convention": "zero_to_one"},
                    "hard_weight": 0.0,
                    "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0, "learning_rate": 0.1,
                }],
                "terminal_rule": "last_phase_end",
            }),
            {},
            [],
            "config.base",
        ),
        (
            # Case 1a: explicit base last_phase_end steps=1 zero_to_one MUST fail config.base even if override replaces phases
            "v13_steps1_zero_to_one_explicit_last_phase_end_not_masked_by_override",
            _cfg_with_schedule({
                "kind": "phased",
                "terminal_rule": "last_phase_end",
                "phases": [{
                    "phase_id": "p0", "steps": 1, "mode": "logits",
                    "alpha": 1.0, "temperature": 1.0,
                    "soft_weight": {"start": 0.0, "end": 1.0, "curve": "linear", "endpoint_convention": "zero_to_one"},
                    "hard_weight": 0.0,
                    "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0, "learning_rate": 0.1,
                }],
            }),
            {
                "schedule": {
                    "phases": [{
                        "phase_id": "p0", "steps": 1, "mode": "logits",
                        "alpha": 1.0, "temperature": 1.0, "soft_weight": 0.0, "hard_weight": 0.0,
                        "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0, "learning_rate": 0.1,
                    }],
                },
            },
            [
                "--set",
                'schedule.phases=[{phase_id="p0",steps=1,mode="logits",alpha=1.0,temperature=1.0,soft_weight=0.0,hard_weight=0.0,atomic_feature_mode="dynamic_argmax",recycle_count=0,learning_rate=0.1}]',
            ],
            "config.base",
        ),
        (
            # Case 1b: explicit base last_phase_end steps=2 switchcraft_0based MUST fail config.base even if override replaces phases
            "v13_steps2_switchcraft_0based_explicit_last_phase_end_not_masked_by_override",
            _cfg_with_schedule({
                "kind": "phased",
                "terminal_rule": "last_phase_end",
                "phases": [{
                    "phase_id": "p0", "steps": 2, "mode": "logits",
                    "alpha": 1.0, "temperature": 1.0,
                    "soft_weight": {"start": 0.0, "end": 1.0, "curve": "linear", "endpoint_convention": "switchcraft_0based"},
                    "hard_weight": 0.0,
                    "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0, "learning_rate": 0.1,
                }],
            }),
            {
                "schedule": {
                    "phases": [{
                        "phase_id": "p0", "steps": 2, "mode": "logits",
                        "alpha": 1.0, "temperature": 1.0, "soft_weight": 0.0, "hard_weight": 0.0,
                        "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0, "learning_rate": 0.1,
                    }],
                },
            },
            [
                "--set",
                'schedule.phases=[{phase_id="p0",steps=2,mode="logits",alpha=1.0,temperature=1.0,soft_weight=0.0,hard_weight=0.0,atomic_feature_mode="dynamic_argmax",recycle_count=0,learning_rate=0.1}]',
            ],
            "config.base",
        ),
        (
            # Multi-phase variant: last phase is index 1 -> field MUST report schedule.phases[1].mode in config.base
            "v13_multiphase_last_idx1_explicit_last_phase_end_not_masked_by_override",
            _cfg_with_schedule({
                "kind": "phased",
                "terminal_rule": "last_phase_end",
                "phases": [
                    {
                        "phase_id": "p0", "steps": 1, "mode": "logits",
                        "alpha": 1.0, "temperature": 1.0, "soft_weight": 0.0, "hard_weight": 0.0,
                        "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0, "learning_rate": 0.1,
                    },
                    {
                        "phase_id": "p1", "steps": 2, "mode": "logits",
                        "alpha": 1.0, "temperature": 1.0,
                        "soft_weight": {"start": 0.0, "end": 1.0, "curve": "linear", "endpoint_convention": "switchcraft_0based"},
                        "hard_weight": 0.0,
                        "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0, "learning_rate": 0.1,
                    },
                ],
            }),
            {
                "schedule": {
                    "phases": [{
                        "phase_id": "p0", "steps": 1, "mode": "logits",
                        "alpha": 1.0, "temperature": 1.0, "soft_weight": 0.0, "hard_weight": 0.0,
                        "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0, "learning_rate": 0.1,
                    }],
                },
            },
            [
                "--set",
                'schedule.phases=[{phase_id="p0",steps=1,mode="logits",alpha=1.0,temperature=1.0,soft_weight=0.0,hard_weight=0.0,atomic_feature_mode="dynamic_argmax",recycle_count=0,learning_rate=0.1}]',
            ],
            "config.base",
        ),
        (
            "zero_to_one_hard_hw_0_to_1_violates_step0",
            _cfg_with_schedule({
                "kind": "phased",
                "phases": [{
                    "phase_id": "p0", "steps": 2, "mode": "hard",
                    "alpha": 1.0, "temperature": 1.0,
                    "soft_weight": 0.0,
                    "hard_weight": {"start": 0.0, "end": 1.0, "endpoint_convention": "zero_to_one"},
                    "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0, "learning_rate": 0.1,
                }],
                "terminal_rule": "last_phase_end",
            }),
            {},
            [],
            "config.",
        ),
    ]

    expected_field_by_tag: dict[str, str] = {
        "steps1_zero_to_one_last_phase_end_violates_terminal": "schedule.phases[0].mode",
        "v13_steps1_zero_to_one_explicit_last_phase_end_not_masked_by_override": "schedule.phases[0].mode",
        "v13_steps2_switchcraft_0based_explicit_last_phase_end_not_masked_by_override": "schedule.phases[0].mode",
        "v13_multiphase_last_idx1_explicit_last_phase_end_not_masked_by_override": "schedule.phases[1].mode",
    }

    for tag, cfg_dict, py_overrides, cli_set_args, phase_prefix in negative_cases:
        toml_p = write_toml_config(tmp_path / f"g4_neg_{tag}.toml", cfg_dict)
        out_chk = tmp_path / f"g4_out_chk_{tag}"
        out_run = tmp_path / f"g4_out_run_{tag}"
        out_cli = tmp_path / f"g4_out_cli_{tag}"
        exp_field = expected_field_by_tag.get(tag)

        # (a) Pure host resolve_config rejects at config.* phase (never waits for runtime)
        err_res = _assert_api_raises(
            hl_config.resolve_config,
            config=cfg_dict,
            overrides=py_overrides,
            operation="run",
            expected_code=ErrorCode.CONFIG,
            label=f"g4_{tag}/resolve_config",
        )
        assert err_res.diagnostic.phase.startswith(phase_prefix), (
            f"[{tag}] expected phase prefix {phase_prefix!r}, got {err_res.diagnostic.phase!r}"
        )
        if exp_field is not None:
            assert err_res.diagnostic.field == exp_field, f"[{tag}] field={err_res.diagnostic.field!r}"

        # (b) api.check(run) rejects CONFIG before adapter execution
        a_chk = LoadedParamsShapedCpuAdapter()
        err_chk = _assert_api_raises(
            api.check,
            Request(
                operation="check",
                inputs={"target_operation": "run", "output_dir": str(out_chk)},
                config=cfg_dict,
                overrides=py_overrides,
            ),
            extensions=exts,
            adapter=a_chk,
            expected_code=ErrorCode.CONFIG,
            label=f"g4_{tag}/api.check",
        )
        assert err_chk.diagnostic.phase.startswith(phase_prefix)
        if exp_field is not None:
            assert err_chk.diagnostic.field == exp_field
        assert a_chk._inner.call_count == 0
        assert not out_chk.exists()

        # (c) api.run rejects CONFIG before claiming output_dir or executing adapter
        a_run = LoadedParamsShapedCpuAdapter()
        err_run = _assert_api_raises(
            api.run,
            Request(
                operation="run",
                inputs={"output_dir": str(out_run)},
                config=cfg_dict,
                overrides=py_overrides,
            ),
            extensions=exts,
            adapter=a_run,
            expected_code=ErrorCode.CONFIG,
            label=f"g4_{tag}/api.run",
        )
        assert err_run.diagnostic.phase.startswith(phase_prefix)
        if exp_field is not None:
            assert err_run.diagnostic.field == exp_field
        assert a_run._inner.call_count == 0
        assert not out_run.exists()

        # (d) CLI check & run reject exit code 2 / CONFIG without creating output_dir
        cli_chk_doc = _assert_cli_fails(
            ["check", "--operation", "run", "--config", str(toml_p), "--output", str(out_cli), "--loss-impl", PURE_HARD_LOSS_REF, *cli_set_args],
            expected_rc=2, expected_code=ErrorCode.CONFIG, label=f"g4_{tag}/cli.check",
        )
        cli_run_doc = _assert_cli_fails(
            ["run", "--config", str(toml_p), "--output", str(out_cli), "--loss-impl", PURE_HARD_LOSS_REF, *cli_set_args],
            expected_rc=2, expected_code=ErrorCode.CONFIG, label=f"g4_{tag}/cli.run",
        )
        if exp_field is not None:
            assert (cli_chk_doc.get("error") or {}).get("phase") == phase_prefix
            assert (cli_chk_doc.get("error") or {}).get("field") == exp_field
            assert (cli_run_doc.get("error") or {}).get("phase") == phase_prefix
            assert (cli_run_doc.get("error") or {}).get("field") == exp_field
        assert not out_cli.exists()

    # ------------------------------------------------------------------
    # 2. Positive controls: MUST pass preflight AND complete real CPU runs
    #    (colabdesign_1based, non-final unused end, explicit terminal_spec, sparse override)
    # ------------------------------------------------------------------
    positive_cases: list[tuple[str, dict[str, Any], dict[str, Any], list[str], int]] = [
        (
            # colabdesign_1based never evaluates u=0 (start=0.0): steps=2 evaluates u=0.5 -> 0.5 and u=1.0 -> 1.0 (> 0)
            "colabdesign_1based_hard_hw_0_to_1",
            _cfg_with_schedule({
                "kind": "phased",
                "phases": [{
                    "phase_id": "p0", "steps": 2, "mode": "hard",
                    "alpha": 1.0, "temperature": 1.0,
                    "soft_weight": 0.0,
                    "hard_weight": {"start": 0.0, "end": 1.0, "endpoint_convention": "colabdesign_1based"},
                    "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0, "learning_rate": 0.1,
                }],
                "terminal_rule": "last_phase_end",
            }),
            {},
            [],
            3,
        ),
        (
            # Non-final phase unused end=1.0 under last_phase_end: phases[0] never executes terminal u=1 -> LEGAL
            "v13_nonfinal_unused_end_with_last_phase_end",
            _cfg_with_schedule({
                "kind": "phased",
                "terminal_rule": "last_phase_end",
                "phases": [
                    {
                        "phase_id": "p0", "steps": 1, "mode": "logits",
                        "alpha": 1.0, "temperature": 1.0,
                        "soft_weight": {"start": 0.0, "end": 1.0, "curve": "linear", "endpoint_convention": "zero_to_one"},
                        "hard_weight": 0.0,
                        "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0, "learning_rate": 0.1,
                    },
                    {
                        "phase_id": "p1", "steps": 1, "mode": "hard",
                        "alpha": 1.0, "temperature": 1.0, "soft_weight": 0.0, "hard_weight": 1.0,
                        "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0, "learning_rate": 0.1,
                    },
                ],
            }),
            {},
            [],
            3,
        ),
        (
            # steps=1 zero_to_one evaluates ONLY u=0 (soft_weight=0.0 < 1.0), NOT unexecuted end=1.0;
            # explicit terminal_spec evaluates ONLY end (hard_weight=1.0 > 0.0), NOT unexecuted start=0.0!
            "steps1_zero_to_one_and_terminal_only_end",
            _cfg_with_schedule({
                "kind": "phased",
                "phases": [{
                    "phase_id": "p0", "steps": 1, "mode": "logits",
                    "alpha": 1.0, "temperature": 1.0,
                    "soft_weight": {"start": 0.0, "end": 1.0, "endpoint_convention": "zero_to_one"},
                    "hard_weight": 0.0,
                    "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0, "learning_rate": 0.1,
                }],
                "terminal_rule": "explicit",
                "terminal_spec": {
                    "phase_id": "term", "mode": "hard", "alpha": 1.0, "temperature": 1.0,
                    "soft_weight": 0.0, "hard_weight": {"start": 0.0, "end": 1.0},
                    "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0,
                },
            }),
            {},
            [],
            2,
        ),
        (
            # switchcraft_0based steps=2 evaluates u=0.0 and u=0.5 (<1.0), with independent explicit terminal_spec -> LEGAL
            "v13_steps2_switchcraft_with_explicit_terminal_spec",
            _cfg_with_schedule({
                "kind": "phased",
                "phases": [{
                    "phase_id": "p0", "steps": 2, "mode": "logits",
                    "alpha": 1.0, "temperature": 1.0,
                    "soft_weight": {"start": 0.0, "end": 1.0, "curve": "linear", "endpoint_convention": "switchcraft_0based"},
                    "hard_weight": 0.0,
                    "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0, "learning_rate": 0.1,
                }],
                "terminal_rule": "explicit",
                "terminal_spec": {
                    "phase_id": "term", "mode": "hard", "alpha": 1.0, "temperature": 1.0,
                    "soft_weight": 0.0, "hard_weight": 1.0,
                    "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0,
                },
            }),
            {},
            [],
            3,
        ),
        (
            # Legal sparse override: base omits terminal_rule (does NOT assert last_phase_end); override supplies explicit + terminal_spec
            "v13_sparse_override_omitted_terminal_rule_to_explicit",
            _cfg_with_schedule({
                "kind": "phased",
                "phases": [{
                    "phase_id": "p0", "steps": 1, "mode": "logits",
                    "alpha": 1.0, "temperature": 1.0,
                    "soft_weight": {"start": 0.0, "end": 1.0, "curve": "linear", "endpoint_convention": "zero_to_one"},
                    "hard_weight": 0.0,
                    "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0, "learning_rate": 0.1,
                }],
            }),
            {
                "schedule": {
                    "terminal_rule": "explicit",
                    "terminal_spec": {
                        "phase_id": "term", "mode": "hard", "alpha": 1.0, "temperature": 1.0,
                        "soft_weight": 0.0, "hard_weight": 1.0,
                        "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0,
                    },
                },
            },
            [
                "--set", 'schedule.terminal_rule="explicit"',
                "--set", 'schedule.terminal_spec={phase_id="term",mode="hard",alpha=1.0,temperature=1.0,soft_weight=0.0,hard_weight=1.0,atomic_feature_mode="dynamic_argmax",recycle_count=0}',
            ],
            2,
        ),
        (
            # Standard legal curves in both phase and terminal_spec
            "legal_logits_curve_and_hard_terminal_curve",
            _cfg_with_schedule({
                "kind": "phased",
                "phases": [{
                    "phase_id": "p0", "steps": 2, "mode": "logits",
                    "alpha": 1.0, "temperature": 1.0,
                    "soft_weight": {"start": 0.0, "end": 0.8}, "hard_weight": 0.0,
                    "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0, "learning_rate": 0.1,
                }],
                "terminal_rule": "explicit",
                "terminal_spec": {
                    "phase_id": "term", "mode": "hard", "alpha": 1.0, "temperature": 1.0,
                    "soft_weight": 0.0, "hard_weight": {"start": 0.5, "end": 1.0},
                    "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0,
                },
            }),
            {},
            [],
            3,
        ),
    ]

    for tag, cfg_dict, py_overrides, cli_set_args, expected_commits in positive_cases:
        toml_p = write_toml_config(tmp_path / f"g4_pos_{tag}.toml", cfg_dict)
        out_dir = tmp_path / f"g4_pos_run_{tag}"

        rc_ck, doc_ck = _run_cli_inproc([
            "check", "--operation", "run",
            "--config", str(toml_p),
            "--output", str(out_dir),
            "--loss-impl", PURE_HARD_LOSS_REF,
            *cli_set_args,
        ])
        assert rc_ck == 0 and doc_ck["request_status"] == RequestStatus.DONE.value, f"[{tag}] check failed: {doc_ck}"
        assert not out_dir.exists()

        rec = api.run(
            Request(operation="run", inputs={"output_dir": str(out_dir)}, config=cfg_dict, overrides=py_overrides),
            extensions=exts,
            adapter=LoadedParamsShapedCpuAdapter(),
        )
        assert rec.run_status == RunStatus.COMPLETED, f"[{tag}] run failed: {rec}"
        assert rec.payload["num_commits"] == expected_commits
        rc_st, doc_st = _run_cli_inproc(["status", "--run-dir", str(out_dir)])
        assert rc_st == 0 and doc_st["run_status"] == RunStatus.COMPLETED.value
