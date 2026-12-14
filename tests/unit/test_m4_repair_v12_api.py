"""M4 v12 unit tests: Distogram atomic binding & required input_digest/provenance.

Pure CPU-only tests (zero GPU, zero mocks skipping real storage/reports/api/CLI boundaries,
zero edits to old tests):
1. Distogram atomic binding across publish, status, check, stop, export, and resume:
   - Pre-publish real ``JobStore.save_distogram_artifact`` swap (commit 1 swaps
     ``relpath``+``sha256`` to commit 0's while keeping commit 1's ``content_digest``)
     MUST fail ``publish_revision(COMPLETED)`` with ``INTEGRITY``.
   - Post-publish tampered/re-signed runs on ``final``, ``best``, interior non-role
     ``history`` commits, paired ``.meta.json`` sidecars, and multistate cross-state swaps
     MUST fail ``INTEGRITY`` across ``reports.verify_exportable_run``,
     ``reports.export_run_bundle``, ``api.status``, ``api.check(export)``, ``api.export``,
     CLI ``export`` (rc=4), ``api.check(stop)``, and terminal ``api.stop``, with zero
     output_dir created, zero source mutation, and safe non-null ``diagnostic.field``.
   - Positive controls: real multistate (``holo`` + ``apo``), real same-sequence with
     DIFFERENT random distograms (``eval_rng_policy='per_step'`` + ``rng_sensitive=True``),
     and real same-sequence content-deduplicated identical distograms ALL pass ``run``,
     ``status``, ``check(export)``, ``export(json & markdown)``, and CLI ``export``.
2. Required ``input_digest`` & ``provenance`` + ``problem_spec.json`` binding:
   - Real ``api.run`` persists ``problem_digest == manifest["input_digest"]`` into
     ``config/problem_spec.json`` and exports verified non-empty ``input_digest`` and
     ``provenance`` in ``summary.json`` (never silent ``""`` / ``{}``).
   - Removing or corrupting ``input_digest``, ``provenance``,
     ``provenance.digests.problem_digest``, ``provenance.evidence_gaps``, or
     ``config/problem_spec.json["problem_digest"]`` (even with re-signed manifest &
     ``current.json`` SHA) fails ``INTEGRITY`` with exact safe fields across ``reports``,
     ``api.status``, ``api.check(export)``, ``api.export``, and CLI ``export`` (rc=4).
   - Legal non-complete / early-stopped / failed / resumed states (0-commit ``STOPPED``,
     exportable early ``STOPPED``, real ``FAILED``, and real ``checkpoint`` + ``resume``)
     continue to work without false positives; tampered parent snapshot ``problem_digest``
     or distogram ``.meta.json`` fails ``check(resume)``/``resume`` ``INTEGRITY`` before
     creating child ``output_dir``.
3. Hygiene: zero eager heavy imports (``jax``, ``jaxlib``, ``numpy``, ``alphafold3``,
   ``ml_dtypes``) and safe diagnostic field allowlist/projection with zero user ``state_id``
   leakage.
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
from typing import Any, Mapping

import numpy as np
import pytest

import hallucination_lab.api as api
import hallucination_lab.cli as cli
import hallucination_lab.contracts as contracts
import hallucination_lab.reports as reports
import hallucination_lab.runtime as runtime
from hallucination_lab.config import safe_schema_location
from hallucination_lab.contracts import (
    CandidateEval,
    DiscreteCandidate,
    DistogramOutput,
    ERROR_EXIT_CODES,
    ErrorCode,
    EvalProtocol,
    ExtensionBindings,
    ExtensionRef,
    HallucinationLabError,
    PrecisionPolicy,
    Request,
    RequestStatus,
    Result,
    RunStatus,
    SCHEMA_VERSION,
    sha256_canonical_json,
)
from hallucination_lab.storage import (
    JobStore,
    candidate_eval_to_dict,
    eval_protocol_to_dict,
    result_to_dict,
)
from tests.m4_fixtures.adapter import ContractCpuAdapter, LoadedParamsShapedCpuAdapter
from tests.m4_fixtures.configs import (
    make_compact_multistate_config,
    make_compact_single_state_config,
    write_toml_config,
)

AF3_ALPHABET_DIGEST = sha256_canonical_json(list("ARNDCQEGHILKMFPSTWYV"))
SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
REPO_ROOT = Path(__file__).resolve().parents[2]
PURE_HARD_LOSS_REF = "tests.m4_fixtures.extensions:make_pure_hard_loss"
OPT_HYBRID_LOSS_REF = "tests.m4_fixtures.extensions:make_opt_hybrid_loss"
OBS_MOMENTUM_OPT_REF = "tests.m4_fixtures.extensions:make_obs_momentum_optimizer"


# ---------------------------------------------------------------------------
# Helpers (pure real files / real serializers, zero mocks)
# ---------------------------------------------------------------------------

def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _snapshot_tree_hashes(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for dirpath, _dirnames, filenames in os.walk(root):
        for fname in filenames:
            full = Path(dirpath) / fname
            out[str(full.relative_to(root))] = _sha256_file(full)
    return dict(sorted(out.items()))


def _load_current_manifest(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any], Path]:
    ptr = json.loads((run_dir / "current.json").read_text(encoding="utf-8"))
    man_path = run_dir / ptr["manifest_relpath"]
    man = json.loads(man_path.read_text(encoding="utf-8"))
    return ptr, man, man_path


def _write_json_canonical(path: Path, doc: Mapping[str, Any]) -> str:
    raw = (json.dumps(doc, sort_keys=True, indent=2, ensure_ascii=True) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return _sha256_bytes(raw)


def _resign_manifest(run_dir: Path, manifest: dict[str, Any]) -> str:
    ptr = json.loads((run_dir / "current.json").read_text(encoding="utf-8"))
    man_path = run_dir / ptr["manifest_relpath"]
    man_sha = _write_json_canonical(man_path, manifest)
    ptr["manifest_sha256"] = man_sha
    _write_json_canonical(run_dir / "current.json", ptr)
    return man_sha


def _resign_commit_and_manifest(
    run_dir: Path,
    cseq: int,
    commit_doc: dict[str, Any],
    manifest: dict[str, Any],
) -> str:
    c_entry = manifest["artifacts"]["commits"][cseq]
    assert int(c_entry["commit_seq"]) == cseq
    c_sha = _write_json_canonical(run_dir / c_entry["relpath"], commit_doc)
    c_entry["sha256"] = c_sha
    c_entry["distogram_refs"] = copy.deepcopy(commit_doc["distogram_refs"])
    if isinstance(manifest.get("final_result"), dict) and int(manifest["final_result"]["commit_seq"]) == cseq:
        manifest["final_result"]["candidate_eval"]["distogram_refs"] = copy.deepcopy(commit_doc["distogram_refs"])
    if isinstance(manifest.get("best_result"), dict) and int(manifest["best_result"]["commit_seq"]) == cseq:
        manifest["best_result"]["candidate_eval"]["distogram_refs"] = copy.deepcopy(commit_doc["distogram_refs"])
    return _resign_manifest(run_dir, manifest)


def _run_cli_json(argv: list[str]) -> tuple[int, dict[str, Any]]:
    out_buf = io.BytesIO()
    err_buf = io.BytesIO()
    out_s = io.TextIOWrapper(out_buf, encoding="utf-8", errors="strict", newline="\n")
    err_s = io.TextIOWrapper(err_buf, encoding="utf-8", errors="strict", newline="\n")
    rc = cli.main(argv, stdout=out_s, stderr=err_s)
    out_s.flush()
    err_s.flush()
    out_text = out_buf.getvalue().decode("utf-8", errors="strict").strip()
    err_text = err_buf.getvalue().decode("utf-8", errors="strict").strip()
    if rc == 0:
        assert out_text and not err_text
        return rc, json.loads(out_text)
    assert err_text and not out_text
    return rc, json.loads(err_text)


def _assert_integrity_across_read_and_export(
    run_dir: Path,
    out_base: Path,
    *,
    expected_field: str | None = None,
    forbidden_field_substrings: tuple[str, ...] = (),
) -> None:
    """Assert tampered run fails INTEGRITY uniformly with zero output creation & zero source mutation."""
    before_tree = _snapshot_tree_hashes(run_dir)
    ptr, man, _ = _load_current_manifest(run_dir)

    # 1. Direct reports.verify_exportable_run
    with pytest.raises(HallucinationLabError) as exc_rep:
        reports.verify_exportable_run(run_dir=run_dir, manifest=man, export_format="json")
    assert exc_rep.value.diagnostic.code == ErrorCode.INTEGRITY

    # 2. Direct reports.export_run_bundle
    exp_direct = out_base / "exp_direct"
    with pytest.raises(HallucinationLabError) as exc_exp_dir:
        reports.export_run_bundle(
            run_dir=run_dir,
            manifest=man,
            manifest_sha256=ptr["manifest_sha256"],
            output_dir=exp_direct,
            export_format="json",
        )
    assert exc_exp_dir.value.diagnostic.code == ErrorCode.INTEGRITY
    assert not exp_direct.exists()

    # 3. api.status
    with pytest.raises(HallucinationLabError) as exc_st:
        api.status(Request(operation="status", inputs={"run_dir": str(run_dir)}))
    assert exc_st.value.diagnostic.code == ErrorCode.INTEGRITY
    assert exc_st.value.diagnostic.field is not None
    if expected_field is not None:
        assert exc_st.value.diagnostic.field == expected_field
    for bad in forbidden_field_substrings:
        assert bad not in exc_st.value.diagnostic.field

    # 4. api.check(export)
    exp_chk = out_base / "exp_chk"
    with pytest.raises(HallucinationLabError) as exc_chk:
        api.check(
            Request(
                operation="check",
                inputs={
                    "target_operation": "export",
                    "run_dir": str(run_dir),
                    "output_dir": str(exp_chk),
                    "format": "json",
                },
            )
        )
    assert exc_chk.value.diagnostic.code == ErrorCode.INTEGRITY
    assert exc_chk.value.diagnostic.field is not None
    if expected_field is not None:
        assert exc_chk.value.diagnostic.field == expected_field
    assert not exp_chk.exists()

    # 5. api.export
    exp_api = out_base / "exp_api"
    with pytest.raises(HallucinationLabError) as exc_api:
        api.export(
            Request(
                operation="export",
                inputs={"run_dir": str(run_dir), "output_dir": str(exp_api), "format": "json"},
            )
        )
    assert exc_api.value.diagnostic.code == ErrorCode.INTEGRITY
    assert exc_api.value.diagnostic.field is not None
    if expected_field is not None:
        assert exc_api.value.diagnostic.field == expected_field
    assert not exp_api.exists()

    # 6. CLI export -> exit code 4 (INTEGRITY), zero output created
    exp_cli = out_base / "exp_cli"
    rc, cli_doc = _run_cli_json(["export", "--run-dir", str(run_dir), "--output", str(exp_cli)])
    assert rc == int(ERROR_EXIT_CODES[ErrorCode.INTEGRITY])
    assert cli_doc["error"]["code"] == ErrorCode.INTEGRITY.value
    assert cli_doc["error"]["field"] is not None
    if expected_field is not None:
        assert cli_doc["error"]["field"] == expected_field
    assert not exp_cli.exists()

    # 7. api.check(stop) & terminal api.stop
    with pytest.raises(HallucinationLabError) as exc_cstop:
        api.check(Request(operation="check", inputs={"target_operation": "stop", "run_dir": str(run_dir)}))
    assert exc_cstop.value.diagnostic.code == ErrorCode.INTEGRITY
    with pytest.raises(HallucinationLabError) as exc_stop:
        api.stop(Request(operation="stop", inputs={"run_dir": str(run_dir)}))
    assert exc_stop.value.diagnostic.code == ErrorCode.INTEGRITY

    assert _snapshot_tree_hashes(run_dir) == before_tree


def _verify_export_dir_integrity(exp_dir: Path, *, expected_run_id: str, expect_markdown: bool) -> dict[str, Any]:
    man = json.loads((exp_dir / "export_manifest.json").read_text(encoding="utf-8"))
    assert man["run_id"] == expected_run_id
    body = {k: v for k, v in man.items() if k != "export_digest"}
    assert man["export_digest"] == sha256_canonical_json(body)
    for rel, expected_sha in man["file_hashes"].items():
        fp = exp_dir / rel
        assert fp.is_file(), f"Missing exported artifact {rel}"
        assert _sha256_file(fp) == expected_sha
    if expect_markdown:
        assert "report.md" in man["file_hashes"]
    summary = json.loads((exp_dir / "summary.json").read_text(encoding="utf-8"))
    assert isinstance(summary["input_digest"], str) and len(summary["input_digest"]) == 64
    assert isinstance(summary["provenance"], dict) and len(summary["provenance"]) > 0
    return summary


def _run_real_single_state(
    run_dir: Path,
    *,
    total_steps: int = 4,
    learning_rate: float = 0.8,
    eval_rng_policy: str = "fixed",
    rng_sensitive: bool = False,
    root_seed: int = 17,
    on_run_started: Any = None,
) -> api.Receipt:
    cfg = make_compact_single_state_config(
        total_steps=total_steps,
        learning_rate=learning_rate,
        eval_rng_policy=eval_rng_policy,
        root_seed=root_seed,
        eval_seed=root_seed,
    )
    adapter = ContractCpuAdapter(rng_sensitive=rng_sensitive) if rng_sensitive else LoadedParamsShapedCpuAdapter()
    return api.run(
        Request(operation="run", inputs={"output_dir": str(run_dir)}, config=cfg),
        extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
        adapter=adapter,
        on_run_started=on_run_started,
    )


# ---------------------------------------------------------------------------
# 1. Distogram Atomic Binding (Negative Controls)
# ---------------------------------------------------------------------------

def test_v12_finding1_prepublish_swapped_distogram_rejected_by_publish_revision(tmp_path: Path) -> None:
    """Swapping relpath+sha256 on commit 1 before
    write_commit while keeping commit 1's content_digest MUST fail publish_revision(COMPLETED)."""
    proto = EvalProtocol(
        atomic_feature_mode="dynamic_argmax",
        recycle_count=0,
        eval_rng_policy="fixed",
        eval_direction="minimize",
        precision_policy=PrecisionPolicy.fp32_verification(),
        loss_id="v12.unit_loss",
        loss_version="1.0.0",
        loss_params={"weight": 1.0},
        comparability_scope="v12.unit_scope",
    )
    prob_dig = "d" * 64
    sched_cfg = {"kind": "phased", "phases": [{"phase_id": "p0", "steps": 1, "mode": "soft"}], "terminal_rule": "last_phase_end"}
    effective = {"version": SCHEMA_VERSION, "run": {"root_seed": 17}, "schedule": sched_cfg}
    cfg_dig = sha256_canonical_json(effective)
    resolved_doc = {"version": SCHEMA_VERSION, "config_digest": cfg_dig, "raw": effective, "effective": effective, "sources": {}}
    prob_doc = {
        "version": SCHEMA_VERSION,
        "aa_alphabet": list("ARNDCQEGHILKMFPSTWYV"),
        "root_seed": 17,
        "init_mode": "random",
        "design_vars": {"v0": 2},
        "states": [{"state_id": "state_0", "chains": []}],
        "problem_digest": prob_dig,
    }
    sched_doc = {"version": SCHEMA_VERSION, "schedule_spec_digest": sha256_canonical_json(sched_cfg), "total_steps": 1}

    run_dir = tmp_path / "astra_prepublish_swap"
    store = JobStore.create_exclusive(run_dir, run_id="run-v12-swap")
    try:
        store.write_static_json("config/resolved_config.json", resolved_doc)
        store.write_static_json("config/problem_spec.json", prob_doc)
        store.write_static_json("config/schedule_spec.json", sched_doc)
        store.write_static_json("config/eval_protocol.json", eval_protocol_to_dict(proto))

        evals: list[CandidateEval] = []
        drefs_list: list[dict[str, dict[str, Any]]] = []
        for idx, (seq, score) in enumerate([("AA", 1.0), ("AC", 2.0)]):
            cand = DiscreteCandidate(
                var_seqs={"v0": seq},
                state_chain_seqs={"state_0": {"A": seq}},
                ligand_digests={},
                alphabet_digest=AF3_ALPHABET_DIGEST,
            )
            topo = sha256_canonical_json({"topo": "state_0"})
            atom = sha256_canonical_json({"atom": seq})
            ident = sha256_canonical_json({"ident": seq})
            logits = np.full((2, 2, 4), float(idx + 1), dtype=np.float32)
            probs = np.full((2, 2, 4), 0.25, dtype=np.float32)
            disto = DistogramOutput(
                logits=logits,
                probs=probs,
                bin_edges=np.asarray([2.0, 4.0, 6.0], dtype=np.float32),
                bin_endpoint_convention="half_open_left_closed",
                contact_probs=np.full((2, 2), 0.5, dtype=np.float32),
                pair_valid_mask=np.ones((2, 2), dtype=bool),
                topology_digest=topo,
                atom_map_digest=atom,
                identity_digest=ident,
            )
            ev = CandidateEval(
                commit_seq=idx,
                source_step=idx,
                candidate=cand,
                eval_score=score,
                eval_terms={"loss": score},
                eval_direction=proto.eval_direction,
                eval_protocol_digest=proto.eval_protocol_digest,
                distogram_refs={"state_0": {}},
                topology_digests={"state_0": topo},
                atom_map_digests={"state_0": atom},
                identity_digests={"state_0": ident},
                cache_hit=False,
            )
            dref = store.save_distogram_artifact(
                "state_0", disto, seq_digest=cand.seq_digest, eval_protocol_digest=proto.eval_protocol_digest
            )
            if idx == 1:
                # Swapped distogram ref: point commit 1 to commit 0's relpath & sha256 while keeping commit 1's content_digest
                swapped = dict(dref)
                swapped["relpath"] = drefs_list[0]["state_0"]["relpath"]
                swapped["sha256"] = drefs_list[0]["state_0"]["sha256"]
                with pytest.raises(HallucinationLabError) as exc_wc:
                    store.write_commit(ev, distogram_file_refs={"state_0": swapped})
                assert exc_wc.value.diagnostic.code == ErrorCode.INTEGRITY
                # Also verify publish_revision rejects a swapped staged commit even if written directly on disk
                drefs = {"state_0": dref}
                store.write_commit(ev, distogram_file_refs=drefs)
                staged_path = run_dir / "commits" / "commit_000001.json"
                staged_doc = json.loads(staged_path.read_text(encoding="utf-8"))
                staged_doc["distogram_refs"]["state_0"]["relpath"] = swapped["relpath"]
                staged_doc["distogram_refs"]["state_0"]["sha256"] = swapped["sha256"]
                staged_sha = _write_json_canonical(staged_path, staged_doc)
                store._commit_files[1]["sha256"] = staged_sha
                store._commit_files[1]["distogram_refs"] = {"state_0": swapped}
                drefs = {"state_0": swapped}
            else:
                drefs = {"state_0": dref}
                store.write_commit(ev, distogram_file_refs=drefs)
            if idx == 1:
                store.write_opt_step(
                    0,
                    {
                        "version": SCHEMA_VERSION,
                        "source_step": 0,
                        "commit_seq": 1,
                        "opt_loss": float(score),
                        "opt_terms": {"loss": float(score)},
                        "phase_id": "p0",
                        "seq_rep_mode": "soft",
                        "atomic_feature_mode": "dynamic_argmax",
                        "recycle_count": 0,
                        "grad_record": None,
                    },
                )
            evals.append(ev)
            drefs_list.append(drefs)

        final_res = result_to_dict(
            Result(
                result_id="res_final_1",
                role="final",
                commit_seq=1,
                candidate_eval=evals[1],
                comparability_scope=proto.comparability_scope,
                available=True,
                valid_scope="completed",
            ),
            distogram_file_refs=drefs_list[1],
        )
        best_res = result_to_dict(
            Result(
                result_id="res_best_0",
                role="best",
                commit_seq=0,
                candidate_eval=evals[0],
                comparability_scope=proto.comparability_scope,
                available=True,
                valid_scope="completed",
            ),
            distogram_file_refs=drefs_list[0],
        )

        with pytest.raises(HallucinationLabError) as exc:
            store.publish_revision(
                run_status=RunStatus.COMPLETED,
                config_digest=cfg_dig,
                input_digest=prob_dig,
                eval_protocol_digest=proto.eval_protocol_digest,
                provenance={"source": "v12_unit"},
                resumable=False,
                non_resumable_reasons=("no_snapshots",),
                parent_ref=None,
                latest_commit_seq=1,
                num_commits=2,
                num_opt_steps=1,
                final_result=final_res,
                best_result=best_res,
                results_status_note="Run completed with verified final and best results.",
                stopped_early=False,
                stop_reason=None,
                exportable=True,
            )
        assert exc.value.diagnostic.code == ErrorCode.INTEGRITY
        assert not (run_dir / "current.json").exists()
    finally:
        store.close()


def test_v12_finding1_tampered_final_best_history_and_sidecar_rejected_across_api_and_reports(tmp_path: Path) -> None:
    """Real completed run: tampering final, best, interior history commit, or .meta.json sidecar
    (even with re-signed SHAs) MUST fail INTEGRITY across reports, status, check, export, stop."""
    base_run = tmp_path / "base_run"
    rec = _run_real_single_state(base_run, total_steps=4, learning_rate=0.8)
    assert rec.request_status == RequestStatus.DONE
    assert rec.run_status == RunStatus.COMPLETED

    _, base_man, _ = _load_current_manifest(base_run)
    commit_entries = base_man["artifacts"]["commits"]
    assert len(commit_entries) == 5
    commit_docs = [
        json.loads((base_run / c["relpath"]).read_text(encoding="utf-8"))
        for c in commit_entries
    ]
    final_seq = int(base_man["final_result"]["commit_seq"])
    best_seq = int(base_man["best_result"]["commit_seq"])
    sid = next(iter(commit_docs[0]["distogram_refs"].keys()))

    # Find another commit with a strictly different distogram relpath & seq_digest
    def _find_alt(target_seq: int) -> int:
        t_ref = commit_docs[target_seq]["distogram_refs"][sid]
        t_sdig = commit_docs[target_seq]["candidate"]["seq_digest"]
        for i, cd in enumerate(commit_docs):
            if i != target_seq and cd["distogram_refs"][sid]["relpath"] != t_ref["relpath"] and cd["candidate"]["seq_digest"] != t_sdig:
                return i
        for i, cd in enumerate(commit_docs):
            if i != target_seq and cd["distogram_refs"][sid]["relpath"] != t_ref["relpath"]:
                return i
        pytest.fail("Expected at least two commits with distinct distograms in real 4-step run")

    # (a) Swap final commit's relpath + sha256 ONLY (keep final's content_digest)
    d_final = tmp_path / "tamper_final"
    shutil.copytree(base_run, d_final)
    _, m_f, _ = _load_current_manifest(d_final)
    alt_f = _find_alt(final_seq)
    cf = copy.deepcopy(commit_docs[final_seq])
    cf["distogram_refs"][sid]["relpath"] = commit_docs[alt_f]["distogram_refs"][sid]["relpath"]
    cf["distogram_refs"][sid]["sha256"] = commit_docs[alt_f]["distogram_refs"][sid]["sha256"]
    _resign_commit_and_manifest(d_final, final_seq, cf, m_f)
    _assert_integrity_across_read_and_export(d_final, tmp_path / "out_final", forbidden_field_substrings=(sid,))

    # (b) Swap best commit's ENTIRE distogram_refs[sid] dict from a different-seq_digest commit
    d_best = tmp_path / "tamper_best_full_ref"
    shutil.copytree(base_run, d_best)
    _, m_b, _ = _load_current_manifest(d_best)
    alt_b = _find_alt(best_seq)
    cb = copy.deepcopy(commit_docs[best_seq])
    cb["distogram_refs"][sid] = copy.deepcopy(commit_docs[alt_b]["distogram_refs"][sid])
    _resign_commit_and_manifest(d_best, best_seq, cb, m_b)
    _assert_integrity_across_read_and_export(d_best, tmp_path / "out_best", forbidden_field_substrings=(sid,))

    # (c) Swap an interior non-role history commit (neither final nor best)
    non_role_seqs = [i for i in range(len(commit_docs)) if i not in (final_seq, best_seq)]
    assert non_role_seqs
    mid_seq = non_role_seqs[0]
    alt_m = _find_alt(mid_seq)
    d_mid = tmp_path / "tamper_interior_history"
    shutil.copytree(base_run, d_mid)
    _, m_m, _ = _load_current_manifest(d_mid)
    cm = copy.deepcopy(commit_docs[mid_seq])
    cm["distogram_refs"][sid]["relpath"] = commit_docs[alt_m]["distogram_refs"][sid]["relpath"]
    cm["distogram_refs"][sid]["sha256"] = commit_docs[alt_m]["distogram_refs"][sid]["sha256"]
    _resign_commit_and_manifest(d_mid, mid_seq, cm, m_m)
    _assert_integrity_across_read_and_export(d_mid, tmp_path / "out_mid", forbidden_field_substrings=(sid,))

    # (d) Tamper paired .meta.json sidecar content_digest (re-signed in artifacts.distograms + manifest)
    d_meta = tmp_path / "tamper_meta_sidecar"
    shutil.copytree(base_run, d_meta)
    _, m_meta, _ = _load_current_manifest(d_meta)
    npz_rel = commit_docs[final_seq]["distogram_refs"][sid]["relpath"]
    meta_rel = npz_rel.removesuffix(".npz") + ".meta.json"
    meta_doc = json.loads((d_meta / meta_rel).read_text(encoding="utf-8"))
    meta_doc["content_digest"] = "0" * 64
    meta_sha = _write_json_canonical(d_meta / meta_rel, meta_doc)
    m_meta["artifacts"]["distograms"][meta_rel] = meta_sha
    _resign_manifest(d_meta, m_meta)
    _assert_integrity_across_read_and_export(d_meta, tmp_path / "out_meta", forbidden_field_substrings=(sid,))

    # (e) Drop .meta.json from artifacts.distograms index (re-signed manifest)
    d_drop_meta = tmp_path / "tamper_drop_meta"
    shutil.copytree(base_run, d_drop_meta)
    _, m_dm, _ = _load_current_manifest(d_drop_meta)
    assert meta_rel in m_dm["artifacts"]["distograms"]
    del m_dm["artifacts"]["distograms"][meta_rel]
    _resign_manifest(d_drop_meta, m_dm)
    _assert_integrity_across_read_and_export(d_drop_meta, tmp_path / "out_drop_meta", forbidden_field_substrings=(sid,))


# ---------------------------------------------------------------------------
# 2. Distogram Atomic Binding: Positive Controls (Multistate & Same-Seq Distinct-RNG / Dedup)
# ---------------------------------------------------------------------------

def test_v12_finding1_valid_multistate_and_cross_state_swap_negative(tmp_path: Path) -> None:
    """Real 2-state (holo + apo) run passes status/check/export(json & md)/CLI; cross-state swap fails INTEGRITY."""
    run_dir = tmp_path / "multistate_run"
    cfg = make_compact_multistate_config(total_steps=2)
    rec = api.run(
        Request(operation="run", inputs={"output_dir": str(run_dir)}, config=cfg),
        extensions=ExtensionBindings(
            opt_loss=ExtensionRef(OPT_HYBRID_LOSS_REF),
            eval_loss=ExtensionRef(PURE_HARD_LOSS_REF),
            optimizer=ExtensionRef(OBS_MOMENTUM_OPT_REF),
        ),
        adapter=ContractCpuAdapter(),
    )
    assert rec.request_status == RequestStatus.DONE
    assert rec.run_status == RunStatus.COMPLETED

    st = api.status(Request(operation="status", inputs={"run_dir": str(run_dir)}))
    assert st.request_status == RequestStatus.DONE
    assert st.payload["exportable"] is True

    exp_json = tmp_path / "ms_export_json"
    exp_md = tmp_path / "ms_export_md"
    r_chk = api.check(
        Request(
            operation="check",
            inputs={"target_operation": "export", "run_dir": str(run_dir), "output_dir": str(exp_json), "format": "json"},
        )
    )
    assert r_chk.request_status == RequestStatus.DONE
    r_exp_j = api.export(
        Request(operation="export", inputs={"run_dir": str(run_dir), "output_dir": str(exp_json), "format": "json"})
    )
    assert r_exp_j.request_status == RequestStatus.DONE
    sum_j = _verify_export_dir_integrity(exp_json, expected_run_id=rec.run_id, expect_markdown=False)
    assert sorted(sum_j["final"]["candidate_eval"]["distogram_refs"].keys()) == ["apo", "holo"]

    rc_md, md_doc = _run_cli_json(
        ["export", "--run-dir", str(run_dir), "--output", str(exp_md), "--format", "markdown"]
    )
    assert rc_md == 0 and md_doc["request_status"] == RequestStatus.DONE.value
    _verify_export_dir_integrity(exp_md, expected_run_id=rec.run_id, expect_markdown=True)

    # Negative control: cross-swap apo's relpath+sha256 to holo's on final commit -> INTEGRITY
    d_swap = tmp_path / "ms_cross_state_swap"
    shutil.copytree(run_dir, d_swap)
    _, man_s, _ = _load_current_manifest(d_swap)
    fseq = int(man_s["final_result"]["commit_seq"])
    c_doc = json.loads((d_swap / man_s["artifacts"]["commits"][fseq]["relpath"]).read_text(encoding="utf-8"))
    c_doc["distogram_refs"]["apo"]["relpath"] = c_doc["distogram_refs"]["holo"]["relpath"]
    c_doc["distogram_refs"]["apo"]["sha256"] = c_doc["distogram_refs"]["holo"]["sha256"]
    _resign_commit_and_manifest(d_swap, fseq, c_doc, man_s)
    _assert_integrity_across_read_and_export(d_swap, tmp_path / "out_ms_swap", forbidden_field_substrings=("apo", "holo"))


def test_v12_finding1_valid_same_sequence_distinct_rng_and_deduped_distograms(tmp_path: Path) -> None:
    """Identical seq_digest with DIFFERENT random distograms (per_step RNG) AND identical
    content-deduplicated distograms (fixed RNG) MUST both pass run, status, check, and export."""
    # Case A: Same seq_digest across commits, DIFFERENT random distogram content per step
    run_rng = tmp_path / "same_seq_diff_rng"
    rec_rng = _run_real_single_state(
        run_rng,
        total_steps=2,
        learning_rate=0.0,
        eval_rng_policy="per_step",
        rng_sensitive=True,
    )
    assert rec_rng.request_status == RequestStatus.DONE
    assert rec_rng.run_status == RunStatus.COMPLETED

    _, man_rng, _ = _load_current_manifest(run_rng)
    c_docs = [
        json.loads((run_rng / c["relpath"]).read_text(encoding="utf-8"))
        for c in man_rng["artifacts"]["commits"]
    ]
    seq_digests = {c["candidate"]["seq_digest"] for c in c_docs}
    content_digests = {c["distogram_refs"]["state_0"]["content_digest"] for c in c_docs}
    npz_rels = {c["distogram_refs"]["state_0"]["relpath"] for c in c_docs}
    assert len(seq_digests) == 1, f"Expected identical sequence across lr=0 commits, got {seq_digests}"
    assert len(content_digests) >= 2, f"Expected distinct random distograms under per_step RNG, got {content_digests}"
    assert len(npz_rels) == len(content_digests)

    st_rng = api.status(Request(operation="status", inputs={"run_dir": str(run_rng)}))
    assert st_rng.request_status == RequestStatus.DONE
    exp_rng = tmp_path / "exp_same_seq_diff_rng"
    r_exp = api.export(
        Request(operation="export", inputs={"run_dir": str(run_rng), "output_dir": str(exp_rng), "format": "markdown"})
    )
    assert r_exp.request_status == RequestStatus.DONE
    _verify_export_dir_integrity(exp_rng, expected_run_id=rec_rng.run_id, expect_markdown=True)

    # Case B: Same seq_digest across commits, IDENTICAL distogram content (content-deduplicated)
    run_dedup = tmp_path / "same_seq_dedup"
    rec_dedup = _run_real_single_state(
        run_dedup,
        total_steps=2,
        learning_rate=0.0,
        eval_rng_policy="fixed",
        rng_sensitive=False,
    )
    assert rec_dedup.request_status == RequestStatus.DONE
    _, man_dedup, _ = _load_current_manifest(run_dedup)
    c_dedup = [
        json.loads((run_dedup / c["relpath"]).read_text(encoding="utf-8"))
        for c in man_dedup["artifacts"]["commits"]
    ]
    assert len({c["candidate"]["seq_digest"] for c in c_dedup}) == 1
    assert len({c["distogram_refs"]["state_0"]["relpath"] for c in c_dedup}) == 1
    exp_dedup = tmp_path / "exp_same_seq_dedup"
    r_exp_d = api.export(
        Request(operation="export", inputs={"run_dir": str(run_dedup), "output_dir": str(exp_dedup), "format": "json"})
    )
    assert r_exp_d.request_status == RequestStatus.DONE
    _verify_export_dir_integrity(exp_dedup, expected_run_id=rec_dedup.run_id, expect_markdown=False)


# ---------------------------------------------------------------------------
# 3. Required input_digest & provenance + problem_spec.json Binding
# ---------------------------------------------------------------------------

def test_v12_finding2_required_input_digest_and_provenance_positive_and_negative(tmp_path: Path) -> None:
    """Real run persists problem_digest in config/problem_spec.json and exports real input_digest
    & provenance; deleting or corrupting any required field MUST fail INTEGRITY (never ''/{})."""
    base_run = tmp_path / "real_run_prov"
    rec = _run_real_single_state(base_run, total_steps=2)
    assert rec.request_status == RequestStatus.DONE
    assert rec.run_status == RunStatus.COMPLETED

    _, base_man, _ = _load_current_manifest(base_run)
    ps_doc = json.loads((base_run / "config" / "problem_spec.json").read_text(encoding="utf-8"))
    assert "problem_digest" in ps_doc
    assert ps_doc["problem_digest"] == base_man["input_digest"]
    assert len(base_man["input_digest"]) == 64

    exp_ok = tmp_path / "exp_prov_ok"
    r_ok = api.export(
        Request(operation="export", inputs={"run_dir": str(base_run), "output_dir": str(exp_ok), "format": "markdown"})
    )
    assert r_ok.request_status == RequestStatus.DONE
    summary_ok = _verify_export_dir_integrity(exp_ok, expected_run_id=rec.run_id, expect_markdown=True)
    assert summary_ok["input_digest"] == base_man["input_digest"]
    assert summary_ok["provenance"]["digests"]["problem_digest"] == summary_ok["input_digest"]
    assert summary_ok["provenance"] == base_man["provenance"]

    # Negative matrix (all re-signed so semantic validation is isolated)
    cases: list[tuple[str, Any, str]] = [
        ("missing_input_digest", lambda m: m.pop("input_digest", None), "input_digest"),
        ("empty_input_digest", lambda m: m.__setitem__("input_digest", ""), "input_digest"),
        ("malformed_input_digest", lambda m: m.__setitem__("input_digest", "not-a-sha256"), "input_digest"),
        ("missing_provenance", lambda m: m.pop("provenance", None), "provenance"),
        ("empty_provenance", lambda m: m.__setitem__("provenance", {}), "provenance"),
        ("null_provenance", lambda m: m.__setitem__("provenance", None), "provenance"),
        (
            "mismatched_prov_problem_digest",
            lambda m: m["provenance"]["digests"].__setitem__("problem_digest", "f" * 64),
            "provenance.digests.problem_digest",
        ),
        (
            "non_mapping_provenance",
            lambda m: m.__setitem__("provenance", ["not", "a", "mapping"]),
            "provenance",
        ),
    ]
    for name, mutator, expected_field in cases:
        d = tmp_path / f"neg_{name}"
        shutil.copytree(base_run, d)
        _, man, _ = _load_current_manifest(d)
        mutator(man)
        _resign_manifest(d, man)
        _assert_integrity_across_read_and_export(d, tmp_path / f"out_{name}", expected_field=expected_field)

    # Tamper config/problem_spec.json["problem_digest"] != manifest["input_digest"] (re-signed)
    d_ps = tmp_path / "neg_problem_spec_digest_mismatch"
    shutil.copytree(base_run, d_ps)
    _, man_ps, _ = _load_current_manifest(d_ps)
    ps_bad = json.loads((d_ps / "config" / "problem_spec.json").read_text(encoding="utf-8"))
    ps_bad["problem_digest"] = "0" * 64
    ps_sha = _write_json_canonical(d_ps / "config" / "problem_spec.json", ps_bad)
    man_ps["artifacts"]["static_files"]["config/problem_spec.json"] = ps_sha
    _resign_manifest(d_ps, man_ps)
    _assert_integrity_across_read_and_export(d_ps, tmp_path / "out_ps_mismatch", expected_field="input_digest")


# ---------------------------------------------------------------------------
# 4. Legal Non-Complete / Early-Stopped / Failed / Resumed States
# ---------------------------------------------------------------------------

def test_v12_legal_early_stopped_failed_and_resume_states_preserved(tmp_path: Path) -> None:
    """Legal 0-commit STOPPED, exportable early STOPPED, FAILED, and checkpoint->resume runs
    MUST work cleanly; tampering parent snapshot problem_digest or distogram .meta.json MUST fail resume."""
    # (a) 0-commit STOPPED (stop arrives immediately on run start -> non-exportable CONTRACT, valid status)
    d_stop0 = tmp_path / "stopped_zero"
    rec_s0 = _run_real_single_state(
        d_stop0,
        total_steps=3,
        on_run_started=lambda _rid, rdir: api.stop(Request(operation="stop", inputs={"run_dir": str(rdir)})),
    )
    assert rec_s0.request_status == RequestStatus.DONE
    assert rec_s0.run_status == RunStatus.STOPPED
    st_s0 = api.status(Request(operation="status", inputs={"run_dir": str(d_stop0)}))
    assert st_s0.request_status == RequestStatus.DONE
    assert st_s0.run_status == RunStatus.STOPPED
    assert st_s0.payload["exportable"] is False
    with pytest.raises(HallucinationLabError) as exc_s0_exp:
        api.export(Request(operation="export", inputs={"run_dir": str(d_stop0), "output_dir": str(tmp_path / "exp_s0")}))
    assert exc_s0_exp.value.diagnostic.code == ErrorCode.CONTRACT

    # (b) Real FAILED run (adapter raises runtime error during forward -> valid FAILED status, CONTRACT on export)
    class _FailingAdapter(LoadedParamsShapedCpuAdapter):
        def forward(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("simulated runtime failure for v12 FAILED state test")

    d_fail = tmp_path / "real_failed"
    cfg_fail = make_compact_single_state_config(total_steps=2)
    with pytest.raises(HallucinationLabError) as exc_run_fail:
        api.run(
            Request(operation="run", inputs={"output_dir": str(d_fail)}, config=cfg_fail),
            extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
            adapter=_FailingAdapter(),
        )
    assert exc_run_fail.value.diagnostic.code == ErrorCode.INTERNAL
    st_fail = api.status(Request(operation="status", inputs={"run_dir": str(d_fail)}))
    assert st_fail.request_status == RequestStatus.DONE
    assert st_fail.run_status == RunStatus.FAILED
    assert st_fail.payload["exportable"] is False
    with pytest.raises(HallucinationLabError) as exc_fail_exp:
        api.export(Request(operation="export", inputs={"run_dir": str(d_fail), "output_dir": str(tmp_path / "exp_fail")}))
    assert exc_fail_exp.value.diagnostic.code == ErrorCode.CONTRACT

    # (c) Real checkpoint + early STOPPED (exportable=True) -> export + resume + child export
    d_parent = tmp_path / "parent_cp_stop"
    orig_poll = runtime.RuntimeLoopHooks.poll_control
    trig = {"done": False}

    def _poll_cp_then_stop(self: runtime.RuntimeLoopHooks, loop_state: Any) -> str:
        if not trig["done"] and loop_state.step_index == 0 and self.store.run_dir == d_parent.resolve():
            trig["done"] = True
            api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(d_parent)}))
            api.stop(Request(operation="stop", inputs={"run_dir": str(d_parent)}))
        return orig_poll(self, loop_state)

    runtime.RuntimeLoopHooks.poll_control = _poll_cp_then_stop  # type: ignore[method-assign]
    try:
        rec_p = _run_real_single_state(d_parent, total_steps=3)
    finally:
        runtime.RuntimeLoopHooks.poll_control = orig_poll  # type: ignore[method-assign]
    assert rec_p.request_status == RequestStatus.DONE
    assert rec_p.run_status == RunStatus.STOPPED

    st_p = api.status(Request(operation="status", inputs={"run_dir": str(d_parent)}))
    assert st_p.payload["exportable"] is True
    assert st_p.payload["stopped_early"] is True
    snap_id = st_p.payload["snapshots"][0]["snapshot_id"]

    exp_p = tmp_path / "exp_parent_stopped"
    r_exp_p = api.export(
        Request(operation="export", inputs={"run_dir": str(d_parent), "output_dir": str(exp_p), "format": "markdown"})
    )
    assert r_exp_p.request_status == RequestStatus.DONE
    sum_p = _verify_export_dir_integrity(exp_p, expected_run_id=rec_p.run_id, expect_markdown=True)
    assert sum_p["stopped_early"] is True

    # Resume into child dir
    d_child = tmp_path / "child_resumed"
    r_chk_res = api.check(
        Request(
            operation="check",
            inputs={
                "target_operation": "resume",
                "run_dir": str(d_parent),
                "snapshot_id": snap_id,
                "output_dir": str(d_child),
            },
        ),
        extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert r_chk_res.request_status == RequestStatus.DONE
    rec_c = api.resume(
        Request(
            operation="resume",
            inputs={"run_dir": str(d_parent), "snapshot_id": snap_id, "output_dir": str(d_child)},
        ),
        extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert rec_c.request_status == RequestStatus.DONE
    assert rec_c.run_status == RunStatus.COMPLETED
    _, child_man, _ = _load_current_manifest(d_child)
    child_ps = json.loads((d_child / "config" / "problem_spec.json").read_text(encoding="utf-8"))
    assert child_ps["problem_digest"] == child_man["input_digest"]
    exp_c = tmp_path / "exp_child"
    r_exp_c = api.export(
        Request(operation="export", inputs={"run_dir": str(d_child), "output_dir": str(exp_c), "format": "json"})
    )
    assert r_exp_c.request_status == RequestStatus.DONE
    _verify_export_dir_integrity(exp_c, expected_run_id=rec_c.run_id, expect_markdown=False)

    # Negative resume control: tamper parent's distogram .meta.json -> check(resume) & resume fail INTEGRITY before mkdir
    d_parent_bad = tmp_path / "parent_bad_meta"
    shutil.copytree(d_parent, d_parent_bad)
    _, pman_bad, _ = _load_current_manifest(d_parent_bad)
    c0_doc = json.loads((d_parent_bad / pman_bad["artifacts"]["commits"][0]["relpath"]).read_text(encoding="utf-8"))
    p_sid = next(iter(c0_doc["distogram_refs"].keys()))
    p_meta_rel = c0_doc["distogram_refs"][p_sid]["relpath"].removesuffix(".npz") + ".meta.json"
    p_meta = json.loads((d_parent_bad / p_meta_rel).read_text(encoding="utf-8"))
    p_meta["content_digest"] = "0" * 64
    p_meta_sha = _write_json_canonical(d_parent_bad / p_meta_rel, p_meta)
    pman_bad["artifacts"]["distograms"][p_meta_rel] = p_meta_sha
    _resign_manifest(d_parent_bad, pman_bad)

    d_child_bad = tmp_path / "child_must_not_exist"
    with pytest.raises(HallucinationLabError) as exc_cr:
        api.check(
            Request(
                operation="check",
                inputs={
                    "target_operation": "resume",
                    "run_dir": str(d_parent_bad),
                    "snapshot_id": snap_id,
                    "output_dir": str(d_child_bad),
                },
            ),
            extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
            adapter=LoadedParamsShapedCpuAdapter(),
        )
    assert exc_cr.value.diagnostic.code == ErrorCode.INTEGRITY
    with pytest.raises(HallucinationLabError) as exc_res:
        api.resume(
            Request(
                operation="resume",
                inputs={"run_dir": str(d_parent_bad), "snapshot_id": snap_id, "output_dir": str(d_child_bad)},
            ),
            extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
            adapter=LoadedParamsShapedCpuAdapter(),
        )
    assert exc_res.value.diagnostic.code == ErrorCode.INTEGRITY
    assert not d_child_bad.exists()


# ---------------------------------------------------------------------------
# 5. Hygiene: Zero Eager Heavy Imports & Safe Diagnostic Fields
# ---------------------------------------------------------------------------

def test_v12_zero_heavy_imports_and_safe_diagnostic_fields() -> None:
    """Importing top-level M4 modules must not load heavy ML/array packages, and new error fields stay safe."""
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = "cpu"
    env["PYTHONPATH"] = os.pathsep.join([str(SRC_ROOT), str(REPO_ROOT)])
    code = (
        "import sys; "
        "import hallucination_lab, hallucination_lab.contracts, hallucination_lab.config, "
        "hallucination_lab.storage, hallucination_lab.reports, hallucination_lab.runtime, "
        "hallucination_lab.api, hallucination_lab.cli; "
        "bad = [m for m in ('jax', 'jaxlib', 'numpy', 'alphafold3', 'ml_dtypes') if m in sys.modules]; "
        "assert not bad, f'Unexpected heavy imports: {bad}'; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-P", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
    assert proc.stdout.strip() == "OK"

    # Safe field projection checks (preserve fixed fields, never leak user state_id)
    for exact in (
        "input_digest",
        "config_digest",
        "provenance",
        "provenance.digests",
        "provenance.digests.problem_digest",
        "provenance.evidence_gaps",
        "commits[0].distogram_refs",
        "current.json",
    ):
        assert runtime._project_safe_field(exact, field_projector=safe_schema_location) == exact

    assert (
        runtime._project_safe_field(
            "commits[3].distogram_refs.SECRET_USER_STATE.content_digest",
            field_projector=safe_schema_location,
        )
        == "commits[3].distogram_refs"
    )
    assert (
        runtime._project_safe_field(
            "commits/commit_000001.json.distogram_refs.SECRET_USER_STATE.relpath",
            field_projector=safe_schema_location,
        )
        == "commits/commit_000001.json.distogram_refs"
    )
    assert (
        runtime._project_safe_field(
            "snapshot.distogram_refs.SECRET_USER_STATE",
            field_projector=safe_schema_location,
        )
        == "snapshot.distogram_refs"
    )
    assert (
        runtime._project_safe_field(
            "artifacts/distograms/SECRET_USER_STATE_0123456789abcdef.meta.json",
            field_projector=safe_schema_location,
        )
        == "artifacts.distograms"
    )


# ---------------------------------------------------------------------------
# 6. CB-interface #2: candidate_path TOML 4,301-digit integer -> CONFIG (not INTERNAL)
# ---------------------------------------------------------------------------

def test_v12_candidate_path_toml_int_digits_limit_config_not_internal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real TOML candidate_path with 4,301-digit integer MUST fail CONFIG/2 on inputs.candidate_path
    across Python API & CLI (check(score) & score), without weights load / forward / destination writes;
    valid TOML candidate passes; unrelated ValueError is NOT swallowed into CONFIG."""
    orig_limit = sys.get_int_max_str_digits()
    missing_weights = tmp_path / "nonexistent_weights.bin"
    cfg_path = write_toml_config(
        tmp_path / "score_cfg.toml",
        make_compact_single_state_config(total_steps=2, weights_path=str(missing_weights)),
    )

    good_cand = tmp_path / "good_candidate.toml"
    good_cand.write_text('version = 1\n[var_seqs]\nv_core = "CDEF"\n', encoding="utf-8")

    huge_int = "1" + ("0" * 4300)
    assert len(huge_int) == 4301
    bad_cand = tmp_path / "huge_int_candidate.toml"
    bad_cand.write_text(
        f'version = 1\nextra = {huge_int}\n[var_seqs]\nv_core = "CDEF"\n',
        encoding="utf-8",
    )

    # 1. Positive control: valid TOML candidate_path passes check(score) and score
    rec_chk_ok = api.check(
        Request(
            operation="check",
            inputs={
                "target_operation": "score",
                "config_path": str(cfg_path),
                "candidate_path": str(good_cand),
            },
        ),
        extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert rec_chk_ok.request_status == RequestStatus.DONE
    rec_score_ok = api.score(
        Request(
            operation="score",
            inputs={
                "config_path": str(cfg_path),
                "candidate_path": str(good_cand),
            },
        ),
        extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert rec_score_ok.request_status == RequestStatus.DONE

    # 2. Negative control: 4,301-digit integer in TOML candidate_path -> CONFIG/2, zero forward/weights/writes
    forward_calls = 0

    class _NoForwardSpyAdapter(LoadedParamsShapedCpuAdapter):
        def forward(self, *args: Any, **kwargs: Any) -> Any:
            nonlocal forward_calls
            forward_calls += 1
            raise AssertionError("Adapter forward must not run on candidate_path TOML CONFIG error")

    before_entries = sorted(entry.name for entry in tmp_path.iterdir())
    for op_call in (
        lambda: api.check(
            Request(
                operation="check",
                inputs={
                    "target_operation": "score",
                    "config_path": str(cfg_path),
                    "candidate_path": str(bad_cand),
                },
            ),
            extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
            adapter=_NoForwardSpyAdapter(),
        ),
        lambda: api.score(
            Request(
                operation="score",
                inputs={
                    "config_path": str(cfg_path),
                    "candidate_path": str(bad_cand),
                },
            ),
            extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
            adapter=_NoForwardSpyAdapter(),
        ),
    ):
        with pytest.raises(HallucinationLabError) as exc_info:
            op_call()
        diag = exc_info.value.diagnostic
        assert diag.code == ErrorCode.CONFIG
        assert diag.field == "inputs.candidate_path"
        assert diag.phase == "config.syntax"
        assert huge_int not in diag.message

    # CLI check(score) & score (missing_weights proves CONFIG/2 fires BEFORE weights READ/3 & forward)
    for cli_argv in (
        [
            "check",
            "--operation",
            "score",
            "--config",
            str(cfg_path),
            "--candidate",
            str(bad_cand),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ],
        [
            "score",
            "--config",
            str(cfg_path),
            "--candidate",
            str(bad_cand),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ],
    ):
        rc, doc = _run_cli_json(cli_argv)
        assert rc == int(ERROR_EXIT_CODES[ErrorCode.CONFIG])
        assert doc["error"]["code"] == ErrorCode.CONFIG.value
        assert doc["error"]["field"] == "inputs.candidate_path"
        assert doc["error"]["phase"] == "config.syntax"
        assert huge_int not in doc["error"]["message"]

    assert forward_calls == 0
    assert sorted(entry.name for entry in tmp_path.iterdir()) == before_entries
    assert sys.get_int_max_str_digits() == orig_limit

    # 3. Non-swallow control: unrelated ValueError during TOML parse MUST remain INTERNAL/1
    def _raise_unrelated_value_error(_text: str) -> Any:
        raise ValueError("simulated unrelated internal ValueError")

    monkeypatch.setattr(api.tomllib, "loads", _raise_unrelated_value_error)
    with pytest.raises(HallucinationLabError) as exc_int:
        api.check(
            Request(
                operation="check",
                inputs={
                    "target_operation": "score",
                    "config_path": str(cfg_path),
                    "candidate_path": str(good_cand),
                },
            ),
            extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
            adapter=_NoForwardSpyAdapter(),
        )
    assert exc_int.value.diagnostic.code == ErrorCode.INTERNAL
    rc_int, doc_int = _run_cli_json(
        [
            "check",
            "--operation",
            "score",
            "--config",
            str(cfg_path),
            "--candidate",
            str(good_cand),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ]
    )
    assert rc_int == int(ERROR_EXIT_CODES[ErrorCode.INTERNAL])
    assert doc_int["error"]["code"] == ErrorCode.INTERNAL.value
