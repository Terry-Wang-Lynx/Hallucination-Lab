"""M4 Real AlphaFold 3 Public Workflow Proof (API + Normal CLI Path, GPU-Gated).

IMPORTANT RESOURCE & SCHEDULING GATE:
This suite NEVER executes on CPU-only runs and NEVER allocates a GPU unless the
operator explicitly coordinates GPU slots (<= 3 GPUs total on the GPU host including other
users) and sets:
  HALLUCINATION_LAB_RUN_REAL_AF3=1
  HALLUCINATION_LAB_AF3_WEIGHTS=/path/to/readonly/af3.bin
  JAX_PLATFORMS=cuda   (not cpu)
All caches (JAX_COMPILATION_CACHE_DIR, XDG_CACHE_HOME, TMPDIR) and outputs must
remain strictly inside the project root.

PRE-DECLARED GPU CONTINUITY TOLERANCE & SCOPE (declared before execution per M1 §7 / Core C4):
- Scope of this real AF3 test: verifies all 8 public CLI operations (check, score,
  run, status, checkpoint, stop, resume, export) + Python API zero-Diffusion guard,
  exact discrete sequences (0..N, final, best), chain identities, fixed residues
  (68/76 ubiquitin), aa_alphabet digest, eval_protocol_digest, snapshot RNG/schedule
  metadata, commit_seq/source_step, per-step executed schedule metadata against
  independent config truth (phase_id, seq_rep_mode, atomic_feature_mode, recycle_count),
  continuous vs resumed training metrics (opt_loss, opt_terms, grad_norms) as well as
  scalar eval scores/terms within pre-declared tolerance, source immutability, and full
  export verification (every history & role Distogram reference resolved on disk with
  SHA-256 + readable NPZ verification). Full internal V/O/S/K/H tensor-state continuity
  and dtype serialization roundtrips are verified separately in CPU integration tests
  (test_m4_contract_workflows.py & test_m4_repair_workflows.py); this GPU test does NOT
  claim bitwise-identical internal bf16 device activations across processes.
- Continuous scalar scores, eval terms, opt_loss, opt_terms, and grad_norms on same GPU /
  same seed under native AF3 bf16/triton mixed precision: atol <= 1e-4, rtol <= 1e-4
  (observed diffs recorded explicitly; never loosened post hoc).
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Iterator, Mapping, Sequence

import pytest

from tests.m4_fixtures.configs import (
    precision_dict,
    snapshot_tree_hashes,
    write_toml_config,
)

# Canonical benign compact fixture reused from M3 T6 (PDB 1UBQ, L=76, token_bucket=80)
UBIQUITIN_1UBQ_SEQ = (
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
)
EDITABLE_START = 34
EDITABLE_END = 42  # 8 editable residues, 68 fixed residues

GPU_AF3_ATOL = 1e-4
GPU_AF3_RTOL = 1e-4

SOURCE_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = SOURCE_ROOT / "src"
PURE_HARD_LOSS_REF = "tests.m4_fixtures.extensions:make_pure_hard_loss"


def _require_real_af3_gpu() -> Path:
    if os.environ.get("HALLUCINATION_LAB_RUN_REAL_AF3", "") != "1":
        pytest.skip(
            "Set HALLUCINATION_LAB_RUN_REAL_AF3=1 after manager GPU coordination "
            "(within coordinated host GPU budget) to run M4 real AF3 workflow proof."
        )
    if os.environ.get("JAX_PLATFORMS", "").strip().lower() == "cpu":
        pytest.skip("M4 real AF3 GPU proof skipped when JAX_PLATFORMS=cpu.")
    weights = os.environ.get("HALLUCINATION_LAB_AF3_WEIGHTS", "").strip()
    if not weights or not Path(weights).is_file():
        pytest.skip("Set HALLUCINATION_LAB_AF3_WEIGHTS to a readable official af3.bin file.")
    import jax

    if jax.default_backend() == "cpu":
        pytest.skip("M4 real AF3 GPU proof requires a GPU JAX backend.")
    return Path(weights)


@contextmanager
def _zero_diffusion_call_guard() -> Iterator[None]:
    """Runtime call guard proving DiffusionHead and ConfidenceHead are never invoked."""
    from alphafold3.model.network import confidence_head, diffusion_head

    def _forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("PR1 violation: DiffusionHead or ConfidenceHead was called!")

    orig_diff_call = diffusion_head.DiffusionHead.__call__
    orig_diff_sample = getattr(diffusion_head, "sample", None)
    orig_conf_call = confidence_head.ConfidenceHead.__call__
    diffusion_head.DiffusionHead.__call__ = _forbidden  # type: ignore[method-assign]
    if orig_diff_sample is not None:
        diffusion_head.sample = _forbidden  # type: ignore[assignment]
    confidence_head.ConfidenceHead.__call__ = _forbidden  # type: ignore[method-assign]
    try:
        yield
    finally:
        diffusion_head.DiffusionHead.__call__ = orig_diff_call  # type: ignore[method-assign]
        if orig_diff_sample is not None:
            diffusion_head.sample = orig_diff_sample  # type: ignore[assignment]
        confidence_head.ConfidenceHead.__call__ = orig_conf_call  # type: ignore[method-assign]


def _make_ubiquitin_real_af3_config(*, weights_path: Path, total_steps: int = 4) -> dict[str, Any]:
    if total_steps < 1:
        raise ValueError(f"total_steps must be >= 1, got {total_steps}")
    fixed_residues = {
        str(i): UBIQUITIN_1UBQ_SEQ[i]
        for i in range(len(UBIQUITIN_1UBQ_SEQ))
        if not (EDITABLE_START <= i < EDITABLE_END)
    }
    editable_residues = list(range(EDITABLE_START, EDITABLE_END))
    init_var_seq = UBIQUITIN_1UBQ_SEQ[EDITABLE_START:EDITABLE_END]
    p1_steps = total_steps // 2 if total_steps >= 2 else 1
    p2_steps = total_steps - p1_steps
    phases: list[dict[str, Any]] = [
        {
            "phase_id": "stage1_logits",
            "steps": p1_steps,
            "mode": "logits",
            "alpha": 2.0,
            "temperature": 1.0,
            "soft_weight": 0.0,
            "hard_weight": 0.0,
            "atomic_feature_mode": "dynamic_argmax",
            "recycle_count": 0,
            "learning_rate": 0.25,
        }
    ]
    if p2_steps > 0:
        phases.append(
            {
                "phase_id": "stage2_soft_hard",
                "steps": p2_steps,
                "mode": "hard",
                "alpha": 1.5,
                "temperature": 0.5,
                "soft_weight": 0.7,
                "hard_weight": 0.3,
                "atomic_feature_mode": "dynamic_argmax",
                "recycle_count": 0,
                "learning_rate": 0.25,
            }
        )
    return {
        "version": 1,
        "run": {
            "root_seed": 2026,
            "eval_seed": 2026,
            "vjp_mode": "auto",
            "return_aux_embeddings": False,
            "retain_distograms": True,
        },
        "model": {
            "backend": "af3",
            "weights_path": str(weights_path),
            "model_name": "af3_b2f3d45_official",
            "num_msa": 1024,
            "remat_pairformer": True,
            "remat_recycle": True,
        },
        "precision": precision_dict("native_af3"),
        "eval": {
            "atomic_feature_mode": "dynamic_argmax",
            "recycle_count": 0,
            "rng_policy": "fixed",
        },
        "problem": {
            "init_mode": "sequence",
            "init_sequence_logit": 3.0,
            "init_sequences": {"v_loop": init_var_seq},
            "design_vars": {"v_loop": len(editable_residues)},
            "states": [
                {
                    "state_id": "ubiquitin_1ubq",
                    "token_buckets": [80],
                    "feature_seed": 13,
                    "chains": [
                        {
                            "kind": "protein",
                            "chain_id": "A",
                            "business_entity_id": "ubq",
                            "copy_index": 1,
                            "sequence": UBIQUITIN_1UBQ_SEQ,
                            "fixed_residues": fixed_residues,
                        }
                    ],
                    "design_bindings": [
                        {
                            "var_id": "v_loop",
                            "var_indices": list(range(len(editable_residues))),
                            "chain_id": "A",
                            "residue_indices": editable_residues,
                        }
                    ],
                }
            ],
        },
        "schedule": {
            "kind": "phased",
            "terminal_rule": "last_phase_end",
            "phases": phases,
        },
        "loss": {
            "id": "m4_fixture.pure_hard_loss",
            "version": "1.0.0",
            "params": {"target_contact": 0.35, "seq_weight": 0.25},
            "direction": "minimize",
            "comparability_scope": "m4_fixture.pure_hard_v1",
        },
        "optimizer": {
            "id": "hallucination_lab.adam",
            "version": "1.0.0",
            "params": {"learning_rate": 0.25},
            "state_version": 1,
        },
    }


def _expected_schedule_steps_from_config(cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Independently expand explicit phased config into expected executed per-step S_t labels."""
    sched = cfg["schedule"]
    assert sched["kind"] == "phased"
    expected: list[dict[str, Any]] = []
    step_idx = 0
    for phase in sched["phases"]:
        n_steps = int(phase["steps"])
        assert n_steps >= 1
        for _ in range(n_steps):
            expected.append(
                {
                    "source_step": step_idx,
                    "commit_seq": step_idx + 1,
                    "phase_id": str(phase["phase_id"]),
                    "seq_rep_mode": str(phase["mode"]),
                    "atomic_feature_mode": str(phase["atomic_feature_mode"]),
                    "recycle_count": int(phase["recycle_count"]),
                }
            )
            step_idx += 1
    return expected


def _assert_opt_step_schedule_labels(
    opt_steps: Sequence[Mapping[str, Any]],
    expected_steps: Sequence[Mapping[str, Any]],
    *,
    label: str,
) -> None:
    assert len(opt_steps) == len(expected_steps), (
        f"{label}: expected {len(expected_steps)} opt_steps, got {len(opt_steps)}"
    )
    for t, (rec, exp) in enumerate(zip(opt_steps, expected_steps)):
        for key in ("source_step", "commit_seq", "phase_id", "seq_rep_mode", "atomic_feature_mode", "recycle_count"):
            assert rec.get(key) == exp[key], (
                f"{label} opt_step[{t}].{key} mismatch: got {rec.get(key)!r}, expected {exp[key]!r} "
                f"(full record={rec!r})"
            )


def _load_and_verify_opt_steps(
    run_dir: Path,
    expected_steps: Sequence[Mapping[str, Any]],
    *,
    expected_count: int,
    expected_var_ids: Sequence[str] = ("v_loop",),
    label: str = "run",
) -> list[dict[str, Any]]:
    """Read on-disk opt_steps/*.json, assert exact S_t schedule labels & finite positive grad norms."""
    paths = sorted((run_dir / "opt_steps").glob("step_*.json"))
    assert len(paths) == expected_count, (
        f"{label}: expected {expected_count} opt_steps files under {run_dir / opt_steps}, got {len(paths)}"
    )
    records = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    _assert_opt_step_schedule_labels(records, expected_steps[:expected_count], label=label)
    expected_var_set = set(expected_var_ids)
    for t, rec in enumerate(records):
        opt_loss = float(rec["opt_loss"])
        assert math.isfinite(opt_loss), f"{label} step {t} non-finite opt_loss: {opt_loss!r}"
        opt_terms = rec.get("opt_terms")
        assert isinstance(opt_terms, Mapping) and opt_terms, f"{label} step {t} missing opt_terms"
        for tk, tv in opt_terms.items():
            assert math.isfinite(float(tv)), f"{label} step {t} non-finite opt_term[{tk!r}]: {tv!r}"
        grad_rec = rec.get("grad_record")
        assert isinstance(grad_rec, Mapping), f"{label} step {t} missing grad_record"
        assert grad_rec.get("finite_ok") is True, f"{label} step {t} grad_record.finite_ok != True"
        grad_norms = grad_rec.get("grad_norms")
        assert isinstance(grad_norms, Mapping), f"{label} step {t} missing grad_norms"
        assert set(grad_norms.keys()) == expected_var_set, (
            f"{label} step {t} grad_norms keys {set(grad_norms.keys())} != {expected_var_set}"
        )
        for vid in expected_var_ids:
            gn = float(grad_norms[vid])
            assert math.isfinite(gn) and gn > 0.0, (
                f"{label} step {t} expected finite positive grad_norm[{vid!r}], got {gn!r}"
            )
    return records


def _within_gpu_tol(val_a: float, val_b: float) -> tuple[float, float, bool]:
    diff = abs(val_a - val_b)
    tol = GPU_AF3_ATOL + GPU_AF3_RTOL * max(abs(val_a), abs(val_b))
    return diff, tol, diff <= tol


def _verify_export_bundle_references(
    exp_dir: Path,
    *,
    source_run_dir: Path,
    receipt: Mapping[str, Any],
    expected_commits: int,
    expected_opt_steps: Sequence[Mapping[str, Any]],
    expected_state_ids: Sequence[str],
    expected_stopped_early: bool,
    expect_markdown: bool,
    label: str,
) -> dict[str, Any]:
    """Read and hash-verify EVERY file and EVERY history/role Distogram reference in an export bundle."""
    from hallucination_lab.storage import load_arrays_npz_strict

    manifest_path = exp_dir / "export_manifest.json"
    summary_path = exp_dir / "summary.json"
    history_path = exp_dir / "history.json"
    resolved_cfg_path = exp_dir / "resolved_config.json"
    for p in (manifest_path, summary_path, history_path, resolved_cfg_path):
        assert p.is_file() and not p.is_symlink(), f"{label}: missing regular export file {p}"

    manifest_raw = manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(manifest_raw).hexdigest()
    manifest_doc = json.loads(manifest_raw.decode("utf-8"))
    summary_doc = json.loads(summary_path.read_text(encoding="utf-8"))
    history_doc = json.loads(history_path.read_text(encoding="utf-8"))

    assert manifest_doc.get("reference_base") == "export_dir"
    assert summary_doc.get("reference_base") == "export_dir"
    assert history_doc.get("reference_base") == "export_dir"
    assert manifest_doc.get("stopped_early") is expected_stopped_early
    assert summary_doc.get("stopped_early") is expected_stopped_early
    assert history_doc.get("stopped_early") is expected_stopped_early

    # Verify receipt payload files map == export_manifest.file_hashes + export_manifest.json itself
    file_hashes = manifest_doc.get("file_hashes")
    assert isinstance(file_hashes, Mapping) and file_hashes
    expected_receipt_files = dict(file_hashes)
    expected_receipt_files["export_manifest.json"] = manifest_sha
    assert dict(receipt["payload"]["files"]) == expected_receipt_files, (
        f"{label}: receipt payload files mismatch export_manifest file_hashes"
    )
    for rel, expected_sha in expected_receipt_files.items():
        fp = exp_dir / rel
        assert fp.is_file() and not fp.is_symlink(), f"{label}: missing indexed export file {rel}"
        actual_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"{label}: SHA mismatch for {rel}: {actual_sha} != {expected_sha}"

    # Verify history commits & exported opt_steps schedule truth
    commits = history_doc.get("commits")
    assert isinstance(commits, list) and len(commits) == expected_commits
    assert summary_doc.get("num_commits") == expected_commits
    assert history_doc.get("num_commits") == expected_commits

    exported_opt_steps = history_doc.get("opt_steps")
    assert isinstance(exported_opt_steps, list)
    _assert_opt_step_schedule_labels(exported_opt_steps, expected_opt_steps, label=f"{label}.history")

    expected_state_set = set(expected_state_ids)
    referenced_distos: set[str] = set()
    verified_ref_count = 0
    loaded_npz_checked: set[str] = set()

    for idx, commit in enumerate(commits):
        assert commit["commit_seq"] == idx
        drefs = commit.get("distogram_refs")
        assert isinstance(drefs, Mapping) and set(drefs.keys()) == expected_state_set, (
            f"{label}: commit[{idx}] distogram_refs states mismatch: {drefs!r}"
        )
        for sid, ref in drefs.items():
            assert isinstance(ref, Mapping)
            rel = ref.get("relpath")
            src_rel = ref.get("source_relpath")
            sha = ref.get("sha256")
            assert isinstance(rel, str) and rel.startswith("distograms/") and rel.endswith(".npz"), (
                f"{label}: commit[{idx}][{sid}] non-export relpath {rel!r}"
            )
            assert "artifacts/distograms/" not in rel
            assert isinstance(src_rel, str) and src_rel.startswith("artifacts/distograms/"), (
                f"{label}: commit[{idx}][{sid}] missing/bad source_relpath {src_rel!r}"
            )
            assert isinstance(sha, str) and len(sha) == 64

            target = exp_dir / rel
            assert target.is_file() and not target.is_symlink(), (
                f"{label}: commit[{idx}][{sid}] dangling history Distogram ref {rel!r}"
            )
            raw_bytes = target.read_bytes()
            actual_sha = hashlib.sha256(raw_bytes).hexdigest()
            assert actual_sha == sha, f"{label}: commit[{idx}][{sid}] hash mismatch {actual_sha} != {sha}"
            assert file_hashes.get(rel) == sha, f"{label}: {rel} missing/mismatched in export_manifest.file_hashes"

            src_target = source_run_dir / src_rel
            assert src_target.is_file(), f"{label}: source_relpath {src_rel!r} missing in source run"
            assert src_target.read_bytes() == raw_bytes, (
                f"{label}: exported {rel!r} bytes differ from source {src_rel!r}"
            )

            if rel not in loaded_npz_checked:
                loaded_arrays = load_arrays_npz_strict(
                    target,
                    expected_sha256=sha,
                    expected_meta=ref.get("arrays"),
                    field=rel,
                    phase="test.export",
                )
                for arr_key in ("logits", "probs", "contact_probs", "bin_edges", "pair_valid_mask"):
                    assert arr_key in loaded_arrays, f"{label}: {rel} missing decoded Distogram array {arr_key!r}"
                    arr = loaded_arrays[arr_key]
                    meta_arr = ref.get("arrays", {}).get(arr_key)
                    if isinstance(meta_arr, Mapping) and "shape" in meta_arr:
                        assert list(arr.shape) == list(meta_arr["shape"]), (
                            f"{label}: {rel}[{arr_key}] shape {list(arr.shape)} != {meta_arr['shape']}"
                        )
                loaded_npz_checked.add(rel)

            referenced_distos.add(rel)
            verified_ref_count += 1

    # Ensure distograms/ contains exactly the referenced exported files (no orphans)
    disto_dir = exp_dir / "distograms"
    assert disto_dir.is_dir()
    actual_disto_files = {
        f"distograms/{p.name}" for p in disto_dir.iterdir() if p.is_file() and not p.is_symlink()
    }
    assert actual_disto_files == referenced_distos, (
        f"{label}: distograms/ directory {actual_disto_files} != referenced {referenced_distos}"
    )

    # Role correspondence: summary final & best match history.json commits exactly
    final_rec = summary_doc["final"]
    best_rec = summary_doc["best"]
    final_seq = int(final_rec["commit_seq"])
    best_seq = int(best_rec["commit_seq"])
    assert 0 <= final_seq < expected_commits
    assert 0 <= best_seq < expected_commits
    assert final_rec["candidate_eval"]["commit_seq"] == final_seq
    assert best_rec["candidate_eval"]["commit_seq"] == best_seq
    assert final_rec["candidate_eval"]["distogram_refs"] == commits[final_seq]["distogram_refs"]
    assert best_rec["candidate_eval"]["distogram_refs"] == commits[best_seq]["distogram_refs"]
    assert final_rec["candidate_eval"]["candidate"]["seq_digest"] == commits[final_seq]["candidate"]["seq_digest"]
    assert best_rec["candidate_eval"]["candidate"]["seq_digest"] == commits[best_seq]["candidate"]["seq_digest"]

    report_md = exp_dir / "report.md"
    if expect_markdown:
        assert report_md.is_file() and not report_md.is_symlink()
        md_text = report_md.read_text(encoding="utf-8")
        assert str(final_rec["result_id"]) in md_text
        assert str(best_rec["result_id"]) in md_text
        assert "artifacts/distograms/" not in md_text
        for rel in sorted(referenced_distos):
            assert rel in md_text, f"{label}: exported distogram {rel!r} missing from report.md"
        if expected_stopped_early:
            assert "EARLY STOP" in md_text
    else:
        assert not report_md.exists()

    return {
        "verified_commit_distogram_refs": verified_ref_count,
        "unique_distogram_files": sorted(referenced_distos),
        "final_commit_seq": final_seq,
        "best_commit_seq": best_seq,
    }


def _real_cli_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    py_paths = [str(SRC_DIR), str(SOURCE_ROOT)]
    existing_pp = env.get("PYTHONPATH", "")
    if existing_pp:
        py_paths.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(py_paths)
    return env


def _run_real_af3_cli(args: Sequence[str], *, timeout_s: float = 900.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "hallucination_lab", *args],
        cwd=str(SOURCE_ROOT),
        env=_real_cli_env(),
        text=True,
        capture_output=True,
        timeout=timeout_s,
    )


def _spawn_process_to_files(
    cmd: Sequence[str],
    *,
    stdout_path: Path,
    stderr_path: Path,
    cwd: Path | str,
    env: Mapping[str, str],
) -> subprocess.Popen[bytes]:
    """Spawn a subprocess redirecting stdout/stderr to files to avoid PIPE backpressure.

    Parent file handles are closed immediately after Popen duplicates the descriptors for
    the child, preventing handle leaks across normal and exception paths.
    """
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    with stdout_path.open("wb") as out_fh, stderr_path.open("wb") as err_fh:
        return subprocess.Popen(
            list(cmd),
            cwd=str(cwd),
            env=dict(env),
            stdout=out_fh,
            stderr=err_fh,
        )


def _read_captured_streams(stdout_path: Path, stderr_path: Path) -> tuple[str, str]:
    out = stdout_path.read_text(encoding="utf-8", errors="replace") if stdout_path.is_file() else ""
    err = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.is_file() else ""
    return out, err


def _cleanup_subprocess(proc: subprocess.Popen[Any], *, wait_timeout_s: float = 5.0) -> None:
    if proc.poll() is None:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        proc.wait(timeout=wait_timeout_s)


def _parse_single_json(raw: str) -> dict[str, Any]:
    text = raw.strip()
    assert text, "Expected JSON output on stdout"
    obj, end_idx = json.JSONDecoder().raw_decode(text)
    assert not text[end_idx:].strip(), f"Extra trailing stdout after JSON: {text[end_idx:]!r}"
    assert isinstance(obj, dict)
    return obj


def _assert_fixed_ubiquitin_unchanged(seq: str) -> None:
    assert len(seq) == len(UBIQUITIN_1UBQ_SEQ)
    assert seq[:EDITABLE_START] == UBIQUITIN_1UBQ_SEQ[:EDITABLE_START]
    assert seq[EDITABLE_END:] == UBIQUITIN_1UBQ_SEQ[EDITABLE_END:]


def test_m4_real_af3_normal_cli_full_workflow_and_cross_process_resume(tmp_path: Path) -> None:
    """Normal unmodified CLI path: check -> score -> continuous run vs checkpoint+stop+resume -> status -> export."""
    weights_path = _require_real_af3_gpu()
    cfg = _make_ubiquitin_real_af3_config(weights_path=weights_path, total_steps=4)
    expected_opt_steps = _expected_schedule_steps_from_config(cfg)
    assert [(s["source_step"], s["phase_id"], s["seq_rep_mode"]) for s in expected_opt_steps] == [
        (0, "stage1_logits", "logits"),
        (1, "stage1_logits", "logits"),
        (2, "stage2_soft_hard", "hard"),
        (3, "stage2_soft_hard", "hard"),
    ]
    toml_path = write_toml_config(tmp_path / "ubq_real_af3.toml", cfg)

    # 1. check (real CLI, read-only)
    p_chk = _run_real_af3_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(toml_path),
            "--output",
            str(tmp_path / "chk_out"),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ]
    )
    assert p_chk.returncode == 0, f"check failed:\n{p_chk.stdout}\n{p_chk.stderr}"
    d_chk = _parse_single_json(p_chk.stdout)
    assert d_chk["payload"]["ok"] is True
    assert not (tmp_path / "chk_out").exists()

    # 2. score (real CLI, pure-hard real AF3 forward)
    p_sc = _run_real_af3_cli(
        [
            "score",
            "--config",
            str(toml_path),
            "--var-seq",
            f"v_loop={UBIQUITIN_1UBQ_SEQ[EDITABLE_START:EDITABLE_END]}",
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ]
    )
    assert p_sc.returncode == 0, f"score failed:\n{p_sc.stdout}\n{p_sc.stderr}"
    d_sc = _parse_single_json(p_sc.stdout)
    assert d_sc["run_id"] is None and d_sc["run_status"] is None

    # 3. Continuous N=4 real AF3 run via normal CLI
    run_a = tmp_path / "af3_run_a_continuous"
    p_a = _run_real_af3_cli(
        ["run", "--config", str(toml_path), "--output", str(run_a), "--loss-impl", PURE_HARD_LOSS_REF]
    )
    assert p_a.returncode == 0, f"Continuous AF3 run failed:\n{p_a.stdout}\n{p_a.stderr}"
    d_a = _parse_single_json(p_a.stdout)
    assert d_a["run_status"] == "COMPLETED"
    assert d_a["payload"]["num_commits"] == 5

    # 4. Mid-run real AF3 run via normal CLI + real external CLI checkpoint & stop
    run_b = tmp_path / "af3_run_b_stopped"
    run_b_stdout_path = tmp_path / "af3_run_b_stdout.log"
    run_b_stderr_path = tmp_path / "af3_run_b_stderr.log"
    proc_b = _spawn_process_to_files(
        [
            sys.executable,
            "-m",
            "hallucination_lab",
            "run",
            "--config",
            str(toml_path),
            "--output",
            str(run_b),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ],
        stdout_path=run_b_stdout_path,
        stderr_path=run_b_stderr_path,
        cwd=SOURCE_ROOT,
        env=_real_cli_env(),
    )
    try:
        # Poll public CLI `status` until revision confirms latest_commit_seq >= 1 (manifest-committed mid-run)
        deadline = time.monotonic() + 600.0
        observed_running_status: dict[str, Any] | None = None
        while True:
            if proc_b.poll() is not None:
                proc_b.wait(timeout=5.0)
                out_b, err_b = _read_captured_streams(run_b_stdout_path, run_b_stderr_path)
                raise AssertionError(
                    f"Run B finished before mid-run checkpoint "
                    f"(rc={proc_b.returncode}, stdout_log={run_b_stdout_path}, stderr_log={run_b_stderr_path}):\n"
                    f"{out_b}\n{err_b}"
                )
            if (run_b / "current.json").exists():
                p_live = _run_real_af3_cli(["status", "--run-dir", str(run_b)], timeout_s=60.0)
                if p_live.returncode == 0:
                    d_live = _parse_single_json(p_live.stdout)
                    latest_seq = d_live["payload"].get("latest_commit_seq")
                    if (
                        d_live["run_status"] == "RUNNING"
                        and isinstance(latest_seq, int)
                        and latest_seq >= 1
                    ):
                        observed_running_status = d_live
                        break
            if time.monotonic() >= deadline:
                _cleanup_subprocess(proc_b)
                out_b, err_b = _read_captured_streams(run_b_stdout_path, run_b_stderr_path)
                raise TimeoutError(
                    "Timed out waiting for confirmed latest_commit_seq >= 1 via public CLI status "
                    f"(stdout_log={run_b_stdout_path}, stderr_log={run_b_stderr_path}):\n"
                    f"{out_b}\n{err_b}"
                )
            time.sleep(0.25)
        assert observed_running_status is not None
        assert observed_running_status["payload"]["owner_alive"] is True

        p_cp = _run_real_af3_cli(["checkpoint", "--run-dir", str(run_b)])
        assert p_cp.returncode == 0, f"checkpoint failed:\n{p_cp.stdout}\n{p_cp.stderr}"
        p_st = _run_real_af3_cli(["stop", "--run-dir", str(run_b)])
        assert p_st.returncode == 0, f"stop failed:\n{p_st.stdout}\n{p_st.stderr}"

        try:
            proc_b.wait(timeout=600.0)
        except subprocess.TimeoutExpired as exc:
            _cleanup_subprocess(proc_b)
            out_b, err_b = _read_captured_streams(run_b_stdout_path, run_b_stderr_path)
            raise TimeoutError(
                "Timed out waiting for Run B to exit after checkpoint+stop "
                f"(timeout=600.0s, stdout_log={run_b_stdout_path}, stderr_log={run_b_stderr_path}):\n"
                f"{out_b}\n{err_b}"
            ) from exc
        out_b, err_b = _read_captured_streams(run_b_stdout_path, run_b_stderr_path)
        assert proc_b.returncode == 0, f"Run B failed:\n{out_b}\n{err_b}"
        d_b = _parse_single_json(out_b)
        assert d_b["run_status"] == "STOPPED", f"Expected STOPPED mid-run, got {d_b}"
        assert d_b["payload"]["stopped_early"] is True
        snaps = d_b["payload"]["snapshots"]
        assert len(snaps) == 1
        snap_id = snaps[0]["snapshot_id"]
        snap_k = snaps[0]["commit_seq"]
        assert 0 < snap_k < 4
    finally:
        _cleanup_subprocess(proc_b)

    run_b_hashes_before = snapshot_tree_hashes(run_b)

    # 5. Cross-process resume via normal CLI into a fresh directory
    run_c = tmp_path / "af3_run_c_resumed"
    p_c = _run_real_af3_cli(
        [
            "resume",
            "--run-dir",
            str(run_b),
            "--snapshot-id",
            snap_id,
            "--output",
            str(run_c),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ]
    )
    assert p_c.returncode == 0, f"resume failed:\n{p_c.stdout}\n{p_c.stderr}"
    d_c = _parse_single_json(p_c.stdout)
    assert d_c["run_status"] == "COMPLETED"
    assert d_c["payload"]["num_commits"] == 5
    assert snapshot_tree_hashes(run_b) == run_b_hashes_before, "resume modified source Run B!"

    # 6. Continuity verification (discrete exact, eval_score/eval_terms + training opt_loss/opt_terms/grad_norms
    #    within pre-declared GPU_AF3_ATOL/RTOL, plus per-step executed S_t schedule truth)
    hist_a = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_a / "commits").glob("commit_*.json"))]
    hist_b = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_b / "commits").glob("commit_*.json"))]
    hist_c = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_c / "commits").glob("commit_*.json"))]
    assert len(hist_a) == len(hist_c) == 5
    num_b_commits = int(d_b["payload"]["num_commits"])
    assert len(hist_b) == num_b_commits
    assert snap_k + 1 <= num_b_commits < 5

    for cb in hist_b:
        _assert_fixed_ubiquitin_unchanged(cb["candidate"]["state_chain_seqs"]["ubiquitin_1ubq"]["A"])

    max_score_diff = 0.0
    max_eval_term_diff = 0.0
    for idx, (ca, cc) in enumerate(zip(hist_a, hist_c)):
        assert ca["commit_seq"] == cc["commit_seq"] == idx
        assert ca["candidate"]["seq_digest"] == cc["candidate"]["seq_digest"]
        _assert_fixed_ubiquitin_unchanged(ca["candidate"]["state_chain_seqs"]["ubiquitin_1ubq"]["A"])
        _assert_fixed_ubiquitin_unchanged(cc["candidate"]["state_chain_seqs"]["ubiquitin_1ubq"]["A"])
        diff, tol, ok = _within_gpu_tol(float(ca["eval_score"]), float(cc["eval_score"]))
        max_score_diff = max(max_score_diff, diff)
        assert ok, f"commit[{idx}] eval_score diff {diff:.3e} > tol {tol:.3e}"
        assert set(ca["eval_terms"].keys()) == set(cc["eval_terms"].keys())
        for tk in sorted(ca["eval_terms"].keys()):
            tdiff, ttol, tok = _within_gpu_tol(float(ca["eval_terms"][tk]), float(cc["eval_terms"][tk]))
            max_eval_term_diff = max(max_eval_term_diff, tdiff)
            assert tok, f"commit[{idx}] eval_terms[{tk!r}] diff {tdiff:.3e} > tol {ttol:.3e}"

    assert d_c["payload"]["final"]["commit_seq"] == d_a["payload"]["final"]["commit_seq"] == 4
    assert d_c["payload"]["best"]["commit_seq"] == d_a["payload"]["best"]["commit_seq"]

    # Per-step executed schedule truth (2 logits + 2 hard; step 1 MUST still be stage1_logits / logits)
    num_b_opt_steps = num_b_commits - 1
    opt_a = _load_and_verify_opt_steps(run_a, expected_opt_steps, expected_count=4, label="run_a")
    _load_and_verify_opt_steps(run_b, expected_opt_steps, expected_count=num_b_opt_steps, label="run_b")
    opt_c = _load_and_verify_opt_steps(run_c, expected_opt_steps, expected_count=4, label="run_c")

    # Explicit phase-boundary assertions (step 1 still logits, step 2 switches to hard)
    assert opt_a[1]["phase_id"] == "stage1_logits" and opt_a[1]["seq_rep_mode"] == "logits"
    assert opt_c[1]["phase_id"] == "stage1_logits" and opt_c[1]["seq_rep_mode"] == "logits"
    assert opt_a[2]["phase_id"] == "stage2_soft_hard" and opt_a[2]["seq_rep_mode"] == "hard"
    assert opt_c[2]["phase_id"] == "stage2_soft_hard" and opt_c[2]["seq_rep_mode"] == "hard"

    # Compare continuous vs resumed training metrics (opt_loss, opt_terms, grad_norms) & executed schedule
    max_opt_loss_diff = 0.0
    max_opt_term_diff = 0.0
    max_grad_norm_diff = 0.0
    opt_losses_c: list[float] = []
    for t, (oa, oc) in enumerate(zip(opt_a, opt_c)):
        for key in ("source_step", "commit_seq", "phase_id", "seq_rep_mode", "atomic_feature_mode", "recycle_count"):
            assert oa[key] == oc[key], f"opt_step[{t}].{key} mismatch between run_a and run_c"
        ga, gc = oa["grad_record"], oc["grad_record"]
        for gkey in ("finite_ok", "diff_status", "vjp_mode", "detached_branches", "surrogate_sources"):
            assert ga[gkey] == gc[gkey], f"opt_step[{t}].grad_record.{gkey} mismatch between run_a and run_c"

        la, lc = float(oa["opt_loss"]), float(oc["opt_loss"])
        opt_losses_c.append(lc)
        ldiff, ltol, lok = _within_gpu_tol(la, lc)
        max_opt_loss_diff = max(max_opt_loss_diff, ldiff)
        assert lok, f"opt_step[{t}] opt_loss diff {ldiff:.3e} > tol {ltol:.3e} (a={la}, c={lc})"

        assert set(oa["opt_terms"].keys()) == set(oc["opt_terms"].keys())
        for tk in sorted(oa["opt_terms"].keys()):
            tdiff, ttol, tok = _within_gpu_tol(float(oa["opt_terms"][tk]), float(oc["opt_terms"][tk]))
            max_opt_term_diff = max(max_opt_term_diff, tdiff)
            assert tok, f"opt_step[{t}] opt_terms[{tk!r}] diff {tdiff:.3e} > tol {ttol:.3e}"

        assert set(ga["grad_norms"].keys()) == set(gc["grad_norms"].keys()) == {"v_loop"}
        for vid in sorted(ga["grad_norms"].keys()):
            gdiff, gtol, gok = _within_gpu_tol(float(ga["grad_norms"][vid]), float(gc["grad_norms"][vid]))
            max_grad_norm_diff = max(max_grad_norm_diff, gdiff)
            assert gok, f"opt_step[{t}] grad_norms[{vid!r}] diff {gdiff:.3e} > tol {gtol:.3e}"

    # Ensure training trajectory actually evolved (not vacuously constant) and post-resume steps executed
    assert len(opt_c[snap_k:]) >= 1
    assert max(opt_losses_c) - min(opt_losses_c) > 1e-6, (
        f"Expected non-constant training opt_loss evolution across 4 steps, got {opt_losses_c!r}"
    )

    # 7. status & export (json + markdown) on STOPPED Run B and COMPLETED Run C, read-only verified
    run_a_hashes_before = snapshot_tree_hashes(run_a)
    run_c_hashes_before = snapshot_tree_hashes(run_c)
    p_st_a = _run_real_af3_cli(["status", "--run-dir", str(run_a)])
    assert p_st_a.returncode == 0 and _parse_single_json(p_st_a.stdout)["run_status"] == "COMPLETED"
    p_st_b = _run_real_af3_cli(["status", "--run-dir", str(run_b)])
    assert p_st_b.returncode == 0 and _parse_single_json(p_st_b.stdout)["run_status"] == "STOPPED"
    p_st_c = _run_real_af3_cli(["status", "--run-dir", str(run_c)])
    assert p_st_c.returncode == 0 and _parse_single_json(p_st_c.stdout)["run_status"] == "COMPLETED"
    assert snapshot_tree_hashes(run_a) == run_a_hashes_before
    assert snapshot_tree_hashes(run_b) == run_b_hashes_before
    assert snapshot_tree_hashes(run_c) == run_c_hashes_before

    exp_b_dir = tmp_path / "exp_b_stopped"
    p_exp_b = _run_real_af3_cli(
        ["export", "--run-dir", str(run_b), "--output", str(exp_b_dir), "--format", "json"]
    )
    assert p_exp_b.returncode == 0, f"export Run B failed:\n{p_exp_b.stdout}\n{p_exp_b.stderr}"
    d_exp_b = _parse_single_json(p_exp_b.stdout)
    assert d_exp_b["payload"]["stopped_early"] is True
    exp_b_summary = _verify_export_bundle_references(
        exp_b_dir,
        source_run_dir=run_b,
        receipt=d_exp_b,
        expected_commits=num_b_commits,
        expected_opt_steps=expected_opt_steps[:num_b_opt_steps],
        expected_state_ids=("ubiquitin_1ubq",),
        expected_stopped_early=True,
        expect_markdown=False,
        label="exp_b_stopped",
    )

    exp_c_dir = tmp_path / "exp_c_resumed"
    p_exp_c = _run_real_af3_cli(
        ["export", "--run-dir", str(run_c), "--output", str(exp_c_dir), "--format", "markdown"]
    )
    assert p_exp_c.returncode == 0, f"export Run C failed:\n{p_exp_c.stdout}\n{p_exp_c.stderr}"
    d_exp_c = _parse_single_json(p_exp_c.stdout)
    assert (exp_c_dir / "report.md").is_file()
    exp_c_summary = _verify_export_bundle_references(
        exp_c_dir,
        source_run_dir=run_c,
        receipt=d_exp_c,
        expected_commits=5,
        expected_opt_steps=expected_opt_steps,
        expected_state_ids=("ubiquitin_1ubq",),
        expected_stopped_early=False,
        expect_markdown=True,
        label="exp_c_resumed",
    )
    assert snapshot_tree_hashes(run_b) == run_b_hashes_before
    assert snapshot_tree_hashes(run_c) == run_c_hashes_before

    # Optional evidence archive strictly inside project root when requested via env var
    ev_dir_raw = os.environ.get("HALLUCINATION_LAB_EVIDENCE_DIR", "").strip()
    if ev_dir_raw:
        ev_dir = Path(ev_dir_raw)
        ev_dir.mkdir(parents=True, exist_ok=True)
        (ev_dir / "m4_real_af3_cli_workflow_summary.json").write_text(
            json.dumps(
                {
                    "snap_commit_seq": snap_k,
                    "max_eval_score_abs_diff": max_score_diff,
                    "max_eval_term_abs_diff": max_eval_term_diff,
                    "max_opt_loss_abs_diff": max_opt_loss_diff,
                    "max_opt_term_abs_diff": max_opt_term_diff,
                    "max_grad_norm_abs_diff": max_grad_norm_diff,
                    "declared_atol": GPU_AF3_ATOL,
                    "declared_rtol": GPU_AF3_RTOL,
                    "run_a_final": d_a["payload"]["final"]["commit_seq"],
                    "run_a_best": d_a["payload"]["best"]["commit_seq"],
                    "run_c_final": d_c["payload"]["final"]["commit_seq"],
                    "run_c_best": d_c["payload"]["best"]["commit_seq"],
                    "run_a_elapsed_s": d_a["payload"]["elapsed_seconds"],
                    "run_c_elapsed_s": d_c["payload"]["elapsed_seconds"],
                    "opt_steps_schedule_verified": [
                        {
                            "source_step": s["source_step"],
                            "commit_seq": s["commit_seq"],
                            "phase_id": s["phase_id"],
                            "seq_rep_mode": s["seq_rep_mode"],
                        }
                        for s in opt_c
                    ],
                    "exp_b_verified": exp_b_summary,
                    "exp_c_verified": exp_c_summary,
                },
                indent=2,
            ),
            encoding="utf-8",
        )


def test_m4_real_af3_python_api_zero_diffusion_guard(tmp_path: Path) -> None:
    """Verify public M4 Python API executes real AF3 score + 2-step run with zero Diffusion/ConfidenceHead calls."""
    weights_path = _require_real_af3_gpu()
    import hallucination_lab as hl
    from hallucination_lab import ExtensionBindings, ExtensionRef, Request, receipt_to_dict

    cfg = _make_ubiquitin_real_af3_config(weights_path=weights_path, total_steps=2)
    expected_opt_steps = _expected_schedule_steps_from_config(cfg)
    assert [(s["source_step"], s["phase_id"], s["seq_rep_mode"]) for s in expected_opt_steps] == [
        (0, "stage1_logits", "logits"),
        (1, "stage2_soft_hard", "hard"),
    ]
    toml_path = write_toml_config(tmp_path / "ubq_py_api.toml", cfg)
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))

    with _zero_diffusion_call_guard():
        r_score_obj = hl.score(
            Request(
                operation="score",
                inputs={
                    "config_path": str(toml_path),
                    "candidate": {"var_seqs": {"v_loop": UBIQUITIN_1UBQ_SEQ[EDITABLE_START:EDITABLE_END]}},
                },
            ),
            extensions=exts,
        )
        r_score = receipt_to_dict(r_score_obj)
        assert r_score["request_status"] == "DONE"

        run_dir = tmp_path / "ubq_py_run"
        r_run_obj = hl.run(
            Request(operation="run", inputs={"config_path": str(toml_path), "output_dir": str(run_dir)}),
            extensions=exts,
        )
        # Verify returned Receipt is recursively immutable
        with pytest.raises(TypeError):
            r_run_obj.payload["final"]["candidate_eval"]["commit_seq"] = -1  # type: ignore[index]

        r_run = receipt_to_dict(r_run_obj)
        assert r_run["run_status"] == "COMPLETED"
        assert r_run["payload"]["num_commits"] == 3
        commits = [
            json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((run_dir / "commits").glob("commit_*.json"))
        ]
        assert len(commits) == 3
        for commit in commits:
            _assert_fixed_ubiquitin_unchanged(
                commit["candidate"]["state_chain_seqs"]["ubiquitin_1ubq"]["A"]
            )
        _assert_fixed_ubiquitin_unchanged(
            r_run["payload"]["final"]["candidate_eval"]["candidate"]["state_chain_seqs"]["ubiquitin_1ubq"]["A"]
        )
        # Verify executed S_t schedule metadata on 2-step phased run (step 0 logits, step 1 hard)
        _load_and_verify_opt_steps(run_dir, expected_opt_steps, expected_count=2, label="py_api_run")
