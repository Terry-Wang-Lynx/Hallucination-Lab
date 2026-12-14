"""Independent M4 repair-v9 cross-module integration tests.

Validates all 7 v9 integration regression groups through real public Python API,
unmodified CLI (`python -m hallucination_lab`), real subprocesses, and
project-local disk artifacts (CPU-only, <=6 threads, zero production edits):

  G1. Candidate typed-object vs mapping version parity (bool/float rejected identically)
  G2. Ad-hoc runtime module attribute alias rejected; persistent re-export alias,
      module-level closure, PEP 420 namespace & PYTHONPATH resume across processes;
      no cross-request LRU cache
  G3. Pre-publish on-disk loss/corruption before COMPLETED & snapshot confirmation
      blocks forged COMPLETED / confirmed snapshot without per-step full scan
  G4. Persisted JSON duplicate keys, strict non-bool int/bool headers, pointer vs
      manifest mismatch, commit-index score/seq_digest mismatch, COMPLETED stop
      DONE/ACCEPTED, valid_scope production-template conflict, HardDecision &
      compatibility strict scalar typing (preserving custom valid_scope & real 1/1.0)
  G5. init_sequences unknown-key rejection & legal partial fallback; active init_mode
      scalar/inline/file param_dtype preflight (config.merged) & post-prepare_problem
      actual prepared.init_vars non-finite guard (config.inputs) before weights/output
  G6. Mutually exclusive problem.init_vars <-> problem.init_vars_path override
      provenance & ghost-descendant cleanup (strictly default/config/override)
  G7. Same-stage multi-error ordering across complete candidate API/CLI & CLI empty
      --config=/--output= vs bad --set via shared api.collect_request_usage_errors
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping

import numpy as np
import pytest

from hallucination_lab import api, config as hl_config, storage as hl_storage
from hallucination_lab.contracts import (
    DiscreteCandidate,
    ErrorCode,
    ExtensionBindings,
    ExtensionRef,
    HallucinationLabError,
    PrecisionPolicy,
    Request,
    RequestStatus,
    RunStatus,
    SCHEMA_VERSION,
    canonical_typed_json_equal,
    diagnostic_to_dict,
    sha256_canonical_json,
)
from hallucination_lab.core.alphabet import AF3_ALPHABET_DIGEST
from tests.m4_fixtures.adapter import LoadedParamsShapedCpuAdapter
from tests.m4_fixtures.configs import (
    assert_diagnostic_redacted,
    make_compact_single_state_config,
    snapshot_tree_hashes,
    write_toml_config,
)

SOURCE_DIR = Path(__file__).resolve().parents[2]
PURE_HARD_LOSS_REF = "tests.m4_fixtures.extensions:make_pure_hard_loss"


# ---------------------------------------------------------------------------
# Compact subprocess, manifest, and snapshot helpers
# ---------------------------------------------------------------------------


def _cpu_subprocess_env(*, extra_pythonpath: list[Path] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    active_pkg_parent = str(Path(hl_config.__file__).resolve().parents[1])
    parts: list[str] = [active_pkg_parent, str(SOURCE_DIR)]
    if extra_pythonpath:
        parts.extend(str(p) for p in extra_pythonpath)
    existing_pp = env.get("PYTHONPATH", "")
    if existing_pp:
        parts.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = "cpu"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "6"
    env["OPENBLAS_NUM_THREADS"] = "6"
    env["MKL_NUM_THREADS"] = "6"
    env["NUMEXPR_NUM_THREADS"] = "6"
    return env


def _run_real_cli(
    args: list[str],
    *,
    extra_pythonpath: list[Path] | None = None,
    timeout: float = 90.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", "-m", "hallucination_lab", *args],
        cwd=str(SOURCE_DIR),
        env=_cpu_subprocess_env(extra_pythonpath=extra_pythonpath),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _run_worker_cli(
    args: list[str],
    *,
    adapter_spec: Mapping[str, Any],
    extra_pythonpath: list[Path] | None = None,
    timeout: float = 120.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "tests.m4_fixtures.cli_worker",
            "--adapter-spec",
            json.dumps(dict(adapter_spec)),
            "--",
            *args,
        ],
        cwd=str(SOURCE_DIR),
        env=_cpu_subprocess_env(extra_pythonpath=extra_pythonpath),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _spawn_worker_cli(
    args: list[str],
    *,
    adapter_spec: Mapping[str, Any],
    extra_pythonpath: list[Path] | None = None,
) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-m",
            "tests.m4_fixtures.cli_worker",
            "--adapter-spec",
            json.dumps(dict(adapter_spec)),
            "--",
            *args,
        ],
        cwd=str(SOURCE_DIR),
        env=_cpu_subprocess_env(extra_pythonpath=extra_pythonpath),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _wait_for_file(path: Path, *, proc: subprocess.Popen[str], timeout: float = 90.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file():
            return
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=5.0)
            raise AssertionError(
                f"Worker exited prematurely (rc={proc.returncode}):\nSTDOUT:\n{out}\nSTDERR:\n{err}"
            )
        time.sleep(0.03)
    raise AssertionError(f"Timed out waiting for ready file {path}")


def _parse_single_json(raw: str) -> dict[str, Any]:
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.startswith("{") and ln.endswith("}"):
            parsed = json.loads(ln)
            if isinstance(parsed, dict) and "operation" in parsed and "request_status" in parsed:
                return parsed
    raise AssertionError(f"Expected single JSON receipt in output, got:\n{raw!r}")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_manifest(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    ptr = json.loads((run_dir / "current.json").read_text(encoding="utf-8"))
    man = json.loads((run_dir / ptr["manifest_relpath"]).read_text(encoding="utf-8"))
    return ptr, man


def _resign_manifest(run_dir: Path, manifest: Mapping[str, Any], *, update_ptr_status: bool = True) -> None:
    ptr = json.loads((run_dir / "current.json").read_text(encoding="utf-8"))
    rel = str(ptr["manifest_relpath"])
    raw = (json.dumps(dict(manifest), indent=2, sort_keys=True) + "\n").encode("utf-8")
    (run_dir / rel).write_bytes(raw)
    ptr_new = dict(ptr)
    if update_ptr_status:
        ptr_new["run_status"] = manifest["run_status"]
        ptr_new["revision"] = manifest["revision"]
    ptr_new["manifest_sha256"] = _sha256_bytes(raw)
    (run_dir / "current.json").write_bytes((json.dumps(ptr_new, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def _resign_snapshot_and_manifest(run_dir: Path, snap_id: str) -> None:
    _, man = _load_manifest(run_dir)
    snap_entry = next(s for s in man["artifacts"]["snapshots"] if s["snapshot_id"] == snap_id)
    snap_path = run_dir / str(snap_entry["manifest_relpath"])
    snap_doc = json.loads(snap_path.read_text(encoding="utf-8"))

    snap_doc["file_hashes"] = {
        rel: _sha256_bytes((run_dir / rel).read_bytes()) for rel in sorted(snap_doc["file_hashes"].keys())
    }
    digest_body = {k: v for k, v in snap_doc.items() if k != "integrity_digest"}
    snap_doc["integrity_digest"] = sha256_canonical_json(digest_body)
    snap_raw = (json.dumps(snap_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
    snap_path.write_bytes(snap_raw)
    snap_entry["manifest_sha256"] = _sha256_bytes(snap_raw)
    snap_entry["integrity_digest"] = snap_doc["integrity_digest"]
    _resign_manifest(run_dir, man)


def _spawn_checkpoint_run(
    tmp_path: Path,
    *,
    tag: str,
    cfg: Mapping[str, Any],
    loss_ref: str = PURE_HARD_LOSS_REF,
    opt_ref: str | None = None,
    extra_pythonpath: list[Path] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Run cli_worker with deterministic per-step eager barrier (k=1) + checkpoint."""
    cfg_path = write_toml_config(tmp_path / f"{tag}.toml", cfg)
    run_dir = tmp_path / f"run_{tag}"
    ready = tmp_path / f"{tag}.ready"
    release = tmp_path / f"{tag}.release"
    cli_args = ["run", "--config", str(cfg_path), "--output", str(run_dir), "--loss-impl", loss_ref]
    if opt_ref is not None:
        cli_args.extend(["--optimizer-impl", opt_ref])

    proc = _spawn_worker_cli(
        cli_args,
        adapter_spec={
            "adapter_shape": "loaded_params",
            "precision_preset": "fp32_verification",
            "pause_on_eager_call": 2,
            "ready_file": str(ready),
            "release_file": str(release),
        },
        extra_pythonpath=extra_pythonpath,
    )
    try:
        _wait_for_file(ready, proc=proc)
        cp_rec = api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(run_dir)}))
        assert cp_rec.request_status in (RequestStatus.ACCEPTED, RequestStatus.DONE)
        release.write_text("go\n", encoding="utf-8")
        out, err = proc.communicate(timeout=120.0)
        assert proc.returncode == 0, f"[{tag}] worker rc={proc.returncode}\nSTDOUT:\n{out}\nSTDERR:\n{err}"
        return run_dir, _parse_single_json(out)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)


# ===========================================================================
# GROUP 1: Candidate Version Typed Object vs Mapping Parity
# ===========================================================================


def test_v9_g1_candidate_version_typed_object_vs_mapping_parity(tmp_path: Path) -> None:
    """Typed DiscreteCandidate and mapping candidate reject bool/float versions identically."""
    cfg = make_compact_single_state_config(total_steps=1, root_seed=19)
    cfg_toml = write_toml_config(tmp_path / "g1.toml", cfg)
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))
    adapter = LoadedParamsShapedCpuAdapter()

    base_kwargs = dict(
        var_seqs={"v_core": "CDEF"},
        state_chain_seqs={"state_0": {"A": "ACDEFG"}},
        ligand_digests={"state_0": {}},
        alphabet_digest=AF3_ALPHABET_DIGEST,
    )
    cand_ok = DiscreteCandidate(**base_kwargs)

    # 1. Constructor rejects bool / float versions directly (never assume dataclasses.replace yields invalid objects)
    for bad_ver in (True, False, 1.0):
        with pytest.raises((ValueError, TypeError)):
            DiscreteCandidate(**base_kwargs, version=bad_ver)  # type: ignore[arg-type]

    # 2. Tampered in-memory DiscreteCandidate objects (via object.__setattr__) MUST match mapping & CLI parity
    for bad_ver, clear_digest in ((True, False), (True, True), (1.0, False), (1.0, True)):
        tampered = DiscreteCandidate(**base_kwargs)
        object.__setattr__(tampered, "version", bad_ver)
        if clear_digest:
            object.__setattr__(tampered, "seq_digest", "")

        # (a) Typed DiscreteCandidate on api.check(score) and api.score
        for op_label, fn in (
            (
                "check(score)",
                lambda t=tampered: api.check(
                    Request(operation="check", inputs={"target_operation": "score", "candidate": t}, config=cfg),
                    extensions=exts,
                    adapter=adapter,
                ),
            ),
            (
                "score",
                lambda t=tampered: api.score(
                    Request(operation="score", inputs={"candidate": t}, config=cfg),
                    extensions=exts,
                    adapter=adapter,
                ),
            ),
        ):
            with pytest.raises(HallucinationLabError) as ei_obj:
                fn()
            assert ei_obj.value.diagnostic.code == ErrorCode.CONFIG, f"[{op_label} {bad_ver!r}] {ei_obj.value.diagnostic}"
            assert ei_obj.value.diagnostic.phase == "config.version"
            assert ei_obj.value.diagnostic.field == "inputs.candidate.version"

        # (b) Mapping form exported from valid cand_ok then mutated -> identical CONFIG/config.version/inputs.candidate.version
        cand_map = hl_storage.candidate_to_dict(cand_ok)
        cand_map["version"] = bad_ver
        if clear_digest:
            cand_map["seq_digest"] = ""
        with pytest.raises(HallucinationLabError) as ei_map:
            api.check(
                Request(operation="check", inputs={"target_operation": "score", "candidate": cand_map}, config=cfg),
                extensions=exts,
                adapter=adapter,
            )
        assert ei_map.value.diagnostic.code == ErrorCode.CONFIG
        assert ei_map.value.diagnostic.phase == "config.version"
        assert ei_map.value.diagnostic.field == "inputs.candidate.version"

    # (c) CLI candidate JSON parity for true / 1.0
    for tag, raw_json in (
        ("bool_true", '{"version": true, "var_seqs": {"v_core": "CDEF"}}'),
        ("float_one", '{"version": 1.0, "var_seqs": {"v_core": "CDEF"}}'),
    ):
        cp = tmp_path / f"cand_{tag}.json"
        cp.write_text(raw_json, encoding="utf-8")
        res = _run_real_cli(
            ["check", "--operation", "score", "--config", str(cfg_toml), "--candidate", str(cp), "--loss-impl", PURE_HARD_LOSS_REF]
        )
        assert res.returncode == 2, f"[{tag}] rc={res.returncode} stderr={res.stderr}"
        err = _parse_single_json(res.stderr)["error"]
        assert err["code"] == "CONFIG"
        assert err["phase"] == "config.version"
        assert err["field"] == "inputs.candidate.version"

    # 3. Positive controls: canonical DiscreteCandidate, plain mapping, version=1 mapping, scientific int/float equality
    assert api.check(
        Request(operation="check", inputs={"target_operation": "score", "candidate": cand_ok}, config=cfg),
        extensions=exts,
        adapter=adapter,
    ).request_status == RequestStatus.DONE
    rec_score = api.score(
        Request(operation="score", inputs={"candidate": cand_ok}, config=cfg),
        extensions=exts,
        adapter=adapter,
    )
    assert rec_score.request_status == RequestStatus.DONE
    assert np.isfinite(float(rec_score.payload["eval_score"]))
    assert canonical_typed_json_equal(1, 1.0) is True
    for ok_map in ({"var_seqs": {"v_core": "CDEF"}}, {"version": 1, "var_seqs": {"v_core": "CDEF"}}):
        assert api.check(
            Request(operation="check", inputs={"target_operation": "score", "candidate": ok_map}, config=cfg),
            extensions=exts,
            adapter=adapter,
        ).request_status == RequestStatus.DONE


# ===========================================================================
# GROUP 2: Ad-Hoc Alias Rejection vs Persistent Cross-Process Resume
# ===========================================================================


_V9_REEXPORT_LOSS_SRC = '''
from __future__ import annotations
from typing import Any
from tests.m4_fixtures.extensions import ContractPureHardLoss

def _impl_loss(**params: Any) -> ContractPureHardLoss:
    return ContractPureHardLoss(
        params=params,
        loss_id="v9.reexport_loss",
        loss_version="1.0.0",
        comparability_scope="v9.reexport_v1",
    )

# Persistent module-level alias whose __name__ ("_impl_loss") != exported attribute ("make_loss_alias")
make_loss_alias = _impl_loss
'''

_V9_CLOSURE_OPT_SRC = '''
from __future__ import annotations
from typing import Any
from tests.m4_fixtures.extensions import ContractObsMomentumOptimizer

def _build_opt_factory(default_beta: float):
    def _closure(**params: Any) -> ContractObsMomentumOptimizer:
        merged = {"beta": default_beta, **params}
        return ContractObsMomentumOptimizer(params=merged)
    return _closure

# Persistent module-level closure (__qualname__ contains "<locals>")
make_closure_opt = _build_opt_factory(0.2)
'''

_V9_LRU_LOSS_SRC = '''
from __future__ import annotations
from typing import Any
from tests.m4_fixtures.extensions import ContractPureHardLoss

def make_lru_loss(**params: Any) -> ContractPureHardLoss:
    return ContractPureHardLoss(
        params=params,
        loss_id="v9.lru_loss",
        loss_version="1.0.0",
        comparability_scope="v9.lru_v1",
    )
'''


def test_v9_g2_extension_ad_hoc_alias_vs_persistent_cross_process_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runtime-patched module attr is non-resumable; persistent alias/closure/namespace/PYTHONPATH resumes."""
    import tests.m4_fixtures.extensions as ext_mod

    # 1. Negative: in-memory ad-hoc attribute on a real importable module -> NOT cross-process locatable
    alias_attr = "_v9_ad_hoc_runtime_alias"
    assert not hasattr(ext_mod, alias_attr)
    setattr(ext_mod, alias_attr, ext_mod.make_pure_hard_loss)
    try:
        cfg_eph = make_compact_single_state_config(total_steps=1, root_seed=23)
        eph_exts = ExtensionBindings(opt_loss=ExtensionRef(f"tests.m4_fixtures.extensions:{alias_attr}"))
        chk_eph = api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_eph),
            extensions=eph_exts,
            adapter=LoadedParamsShapedCpuAdapter(),
        )
        assert chk_eph.payload["resumable"] is False, f"Ad-hoc alias falsely resumable: {chk_eph.payload}"
        assert chk_eph.payload["extensions"]["opt_loss"]["cross_process_locatable"] is False
        assert chk_eph.payload["extensions"]["opt_loss"]["locator"] is None

        # In-process run still completes, while active checkpoint is rejected CONTRACT
        cp_err_box: list[ErrorCode] = []

        def _try_cp(_rid: str, rdir: Path) -> None:
            with pytest.raises(HallucinationLabError) as ei_cp:
                api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir)}))
            cp_err_box.append(ei_cp.value.diagnostic.code)

        run_eph = tmp_path / "run_ad_hoc_alias"
        rec_eph = api.run(
            Request(operation="run", inputs={"output_dir": str(run_eph)}, config=cfg_eph),
            extensions=eph_exts,
            adapter=LoadedParamsShapedCpuAdapter(),
            on_run_started=_try_cp,
        )
        assert rec_eph.run_status == RunStatus.COMPLETED
        assert cp_err_box == [ErrorCode.CONTRACT]
        st_eph = api.status(Request(operation="status", inputs={"run_dir": str(run_eph)}))
        assert st_eph.payload["resumable"] is False
        assert list(st_eph.payload["snapshots"]) == []
    finally:
        if hasattr(ext_mod, alias_attr):
            delattr(ext_mod, alias_attr)

    # 2. No cross-request LRU cache: modifying a file-backed module on disk changes next check(run) immediately
    lru_root = tmp_path / "ext_lru_root"
    lru_root.mkdir()
    lru_file = lru_root / "v9_lru_probe_mod.py"
    lru_file.write_text(_V9_LRU_LOSS_SRC, encoding="utf-8")
    monkeypatch.syspath_prepend(str(lru_root))
    try:
        cfg_lru = make_compact_single_state_config(total_steps=1, loss_id="v9.lru_loss", loss_scope="v9.lru_v1")
        lru_exts = ExtensionBindings(opt_loss=ExtensionRef("v9_lru_probe_mod:make_lru_loss"))
        chk_before = api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_lru),
            extensions=lru_exts,
            adapter=LoadedParamsShapedCpuAdapter(),
        )
        assert chk_before.payload["resumable"] is True
        # Remove export on disk while parent sys.modules still holds the loaded module & attribute
        lru_file.write_text("# export removed on disk\n", encoding="utf-8")
        chk_after = api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_lru),
            extensions=lru_exts,
            adapter=LoadedParamsShapedCpuAdapter(),
        )
        assert chk_after.payload["resumable"] is False, "Stale cross-request LRU cache hid disk export removal!"
    finally:
        sys.modules.pop("v9_lru_probe_mod", None)

    # 3. Positive: persistent re-export alias + module-level closure in PEP 420 namespace package on PYTHONPATH
    ext_root = tmp_path / "ext_v9_pos"
    ns_dir = ext_root / "v9_ns_pkg" / "sub"
    ns_dir.mkdir(parents=True)  # NO __init__.py -> PEP 420 implicit namespace package
    (ns_dir / "reexport_loss.py").write_text(_V9_REEXPORT_LOSS_SRC, encoding="utf-8")
    (ns_dir / "closure_opt.py").write_text(_V9_CLOSURE_OPT_SRC, encoding="utf-8")

    loss_ref = "v9_ns_pkg.sub.reexport_loss:make_loss_alias"
    opt_ref = "v9_ns_pkg.sub.closure_opt:make_closure_opt"
    cfg_pos = make_compact_single_state_config(
        total_steps=2,
        eval_rng_policy="per_step",
        loss_id="v9.reexport_loss",
        loss_scope="v9.reexport_v1",
        optimizer_id="m4_fixture.obs_momentum",
        optimizer_params={"learning_rate": 0.8, "beta": 0.2},
        optimizer_state_version=1,
        optimizer_restore_compatibility="m4_fixture.obs_momentum:v1",
        root_seed=31,
    )

    parent_dir, rec_parent = _spawn_checkpoint_run(
        tmp_path,
        tag="v9_ns_alias_closure",
        cfg=cfg_pos,
        loss_ref=loss_ref,
        opt_ref=opt_ref,
        extra_pythonpath=[ext_root],
    )
    assert rec_parent["run_status"] == RunStatus.COMPLETED.value
    st_parent = api.status(Request(operation="status", inputs={"run_dir": str(parent_dir)}))
    assert st_parent.payload["resumable"] is True
    assert [s["snapshot_id"] for s in st_parent.payload["snapshots"]] == ["snap_000001"]

    parent_before = snapshot_tree_hashes(parent_dir)
    chk_res = _run_worker_cli(
        [
            "check",
            "--operation",
            "resume",
            "--run-dir",
            str(parent_dir),
            "--snapshot-id",
            "snap_000001",
            "--loss-impl",
            loss_ref,
            "--optimizer-impl",
            opt_ref,
        ],
        adapter_spec={"adapter_shape": "loaded_params", "precision_preset": "fp32_verification"},
        extra_pythonpath=[ext_root],
    )
    assert chk_res.returncode == 0, f"check(resume) failed: {chk_res.stderr}"
    chk_doc = _parse_single_json(chk_res.stdout)
    assert chk_doc["payload"]["resumable"] is True
    assert chk_doc["payload"]["extensions"]["opt_loss"]["locator"] == loss_ref
    assert chk_doc["payload"]["extensions"]["optimizer"]["locator"] == opt_ref

    child_dir = tmp_path / "resumed_v9_ns_alias_closure"
    res_child = _run_worker_cli(
        [
            "resume",
            "--run-dir",
            str(parent_dir),
            "--snapshot-id",
            "snap_000001",
            "--output",
            str(child_dir),
            "--loss-impl",
            loss_ref,
            "--optimizer-impl",
            opt_ref,
        ],
        adapter_spec={"adapter_shape": "loaded_params", "precision_preset": "fp32_verification"},
        extra_pythonpath=[ext_root],
    )
    assert res_child.returncode == 0, f"resume failed: {res_child.stderr}"
    child_doc = _parse_single_json(res_child.stdout)
    assert child_doc["run_status"] == RunStatus.COMPLETED.value
    assert child_doc["payload"]["num_commits"] == 3
    assert snapshot_tree_hashes(parent_dir) == parent_before


# ===========================================================================
# GROUP 3: Pre-Publish On-Disk Loss/Corruption Gates
# ===========================================================================


def test_v9_g3_pre_publish_disk_loss_blocks_forged_completed_and_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Disk loss/corruption before COMPLETED or snapshot confirmation MUST raise INTEGRITY & never forge."""
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))
    cfg = make_compact_single_state_config(total_steps=1, eval_rng_policy="per_step", root_seed=43)
    orig_pub = hl_storage.JobStore.publish_revision
    orig_snap = hl_storage.JobStore.write_snapshot

    # 3a. Delete commits/commit_000000.json right before COMPLETED publish -> rejects INTEGRITY, never publishes COMPLETED
    run_lost_commit = tmp_path / "g3_lost_commit"
    fired_commit = {"done": False}

    def _pub_drop_commit(self: Any, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("run_status") == RunStatus.COMPLETED and not fired_commit["done"]:
            fired_commit["done"] = True
            (self.run_dir / "commits" / "commit_000000.json").unlink()
        return orig_pub(self, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(hl_storage.JobStore, "publish_revision", _pub_drop_commit)
        with pytest.raises(HallucinationLabError) as ei_c:
            api.run(
                Request(operation="run", inputs={"output_dir": str(run_lost_commit)}, config=cfg),
                extensions=exts,
                adapter=LoadedParamsShapedCpuAdapter(),
            )
    assert fired_commit["done"] is True
    assert ei_c.value.diagnostic.code == ErrorCode.INTEGRITY
    ptr_c, man_c = _load_manifest(run_lost_commit)
    assert ptr_c["run_status"] != RunStatus.COMPLETED.value
    assert man_c["run_status"] != RunStatus.COMPLETED.value
    assert man_c.get("exportable") is not True
    # Honest status: either INTEGRITY (damaged history) or non-COMPLETED non-exportable; NEVER COMPLETED
    try:
        st_c = api.status(Request(operation="status", inputs={"run_dir": str(run_lost_commit)}))
        assert st_c.run_status != RunStatus.COMPLETED
        assert st_c.payload["exportable"] is False
    except HallucinationLabError as exc_st:
        assert exc_st.diagnostic.code == ErrorCode.INTEGRITY

    # 3b. Corrupt a distogram .npz right before COMPLETED publish -> rejects INTEGRITY, never publishes COMPLETED
    run_bad_disto = tmp_path / "g3_corrupt_disto"
    fired_disto = {"done": False}

    def _pub_corrupt_disto(self: Any, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("run_status") == RunStatus.COMPLETED and not fired_disto["done"]:
            fired_disto["done"] = True
            npzs = sorted((self.run_dir / "artifacts" / "distograms").glob("*.npz"))
            assert npzs, "Expected at least one persisted distogram .npz"
            npzs[0].write_bytes(b"corrupted-distogram")
        return orig_pub(self, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(hl_storage.JobStore, "publish_revision", _pub_corrupt_disto)
        with pytest.raises(HallucinationLabError) as ei_d:
            api.run(
                Request(operation="run", inputs={"output_dir": str(run_bad_disto)}, config=cfg),
                extensions=exts,
                adapter=LoadedParamsShapedCpuAdapter(),
            )
    assert fired_disto["done"] is True
    assert ei_d.value.diagnostic.code == ErrorCode.INTEGRITY
    _, man_d = _load_manifest(run_bad_disto)
    assert man_d["run_status"] != RunStatus.COMPLETED.value
    assert man_d.get("exportable") is not True

    # 3c. Delete commits/commit_000000.json right before write_snapshot confirmation -> rejects INTEGRITY, 0 snapshots
    run_lost_snap = tmp_path / "g3_lost_snap_commit"
    fired_snap = {"done": False}

    def _snap_drop_commit(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not fired_snap["done"]:
            fired_snap["done"] = True
            (self.run_dir / "commits" / "commit_000000.json").unlink()
        return orig_snap(self, *args, **kwargs)

    cp_sent = {"done": False}

    def _req_cp(_rid: str, rdir: Path) -> None:
        if not cp_sent["done"]:
            cp_sent["done"] = True
            api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir)}))

    with monkeypatch.context() as mp:
        mp.setattr(hl_storage.JobStore, "write_snapshot", _snap_drop_commit)
        with pytest.raises(HallucinationLabError) as ei_s:
            api.run(
                Request(operation="run", inputs={"output_dir": str(run_lost_snap)}, config=cfg),
                extensions=exts,
                adapter=LoadedParamsShapedCpuAdapter(),
                on_run_started=_req_cp,
            )
    assert fired_snap["done"] is True
    assert ei_s.value.diagnostic.code == ErrorCode.INTEGRITY
    _, man_s = _load_manifest(run_lost_snap)
    assert man_s["run_status"] != RunStatus.COMPLETED.value
    assert man_s["artifacts"]["snapshots"] == []

    # 3d. Positive control: untampered run with checkpoint completes, confirms snapshot, and exports cleanly
    run_ok = tmp_path / "g3_positive_ok"
    cp_ok_sent = {"done": False}

    def _req_cp_ok(_rid: str, rdir: Path) -> None:
        if not cp_ok_sent["done"]:
            cp_ok_sent["done"] = True
            api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir)}))

    rec_ok = api.run(
        Request(operation="run", inputs={"output_dir": str(run_ok)}, config=cfg),
        extensions=exts,
        adapter=LoadedParamsShapedCpuAdapter(),
        on_run_started=_req_cp_ok,
    )
    assert rec_ok.run_status == RunStatus.COMPLETED
    assert len(rec_ok.payload["snapshots"]) == 1
    exp_ok = tmp_path / "g3_exp_ok"
    assert api.export(Request(operation="export", inputs={"run_dir": str(run_ok), "output_dir": str(exp_ok)})).request_status == RequestStatus.DONE


# ===========================================================================
# GROUP 4: Persisted JSON Strict Types, Pointer/Index/Control/Compat/ValidScope
# ===========================================================================


def test_v9_g4_persisted_json_strict_types_pointer_index_control_compat_valid_scope(tmp_path: Path) -> None:
    """Duplicate keys, typed header/pointer/index/control/compat/HardDecision & valid_scope checks."""
    cfg = make_compact_single_state_config(total_steps=2, eval_rng_policy="per_step", root_seed=53)
    base_run, rec_base = _spawn_checkpoint_run(tmp_path, tag="g4_base", cfg=cfg)
    assert rec_base["run_status"] == RunStatus.COMPLETED.value
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))

    def _assert_status_and_export_integrity(d: Path, label: str) -> None:
        before = snapshot_tree_hashes(d)
        for op_name, req in (
            ("status", Request(operation="status", inputs={"run_dir": str(d)})),
            ("check(export)", Request(operation="check", inputs={"target_operation": "export", "run_dir": str(d)})),
        ):
            with pytest.raises(HallucinationLabError) as ei:
                api.execute(req)
            assert ei.value.diagnostic.code == ErrorCode.INTEGRITY, f"[{label}/{op_name}] got {ei.value.diagnostic}"
        assert snapshot_tree_hashes(d) == before

    # 1. current.json duplicate key, version=1.0, revision=True, run_status="FAILED" vs COMPLETED manifest
    d_dup = tmp_path / "g4_cur_dup_key"
    shutil.copytree(base_run, d_dup)
    ptr_orig, _ = _load_manifest(d_dup)
    dup_text = (
        '{"version": 1, "run_id": '
        + json.dumps(ptr_orig["run_id"])
        + ', "revision": 1, "revision": '
        + str(ptr_orig["revision"])
        + ', "run_status": "COMPLETED", "manifest_relpath": '
        + json.dumps(ptr_orig["manifest_relpath"])
        + ', "manifest_sha256": '
        + json.dumps(ptr_orig["manifest_sha256"])
        + "}\n"
    )
    (d_dup / "current.json").write_text(dup_text, encoding="utf-8")
    _assert_status_and_export_integrity(d_dup, "current_dup_key")

    for tag, mut_key, mut_val in (
        ("cur_ver_float", "version", 1.0),
        ("cur_rev_bool", "revision", True),
        ("cur_status_mismatch", "run_status", "FAILED"),
    ):
        d_cur = tmp_path / f"g4_{tag}"
        shutil.copytree(base_run, d_cur)
        ptr_c, _ = _load_manifest(d_cur)
        ptr_c[mut_key] = mut_val
        (d_cur / "current.json").write_bytes((json.dumps(ptr_c, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        _assert_status_and_export_integrity(d_cur, tag)

    # 2. Commit index eval_score & seq_digest mismatch vs actual commit file
    for tag, field_k, bad_v in (
        ("idx_score_mismatch", "eval_score", 999.25),
        ("idx_seq_digest_mismatch", "seq_digest", "f" * 64),
    ):
        d_idx = tmp_path / f"g4_{tag}"
        shutil.copytree(base_run, d_idx)
        _, man_i = _load_manifest(d_idx)
        man_i["artifacts"]["commits"][0][field_k] = bad_v
        _resign_manifest(d_idx, man_i)
        _assert_status_and_export_integrity(d_idx, tag)

    # 3. Manifest resumable="false" (string instead of bool -> MUST reject INTEGRITY, never report True)
    d_res_str = tmp_path / "g4_resumable_str"
    shutil.copytree(base_run, d_res_str)
    _, man_rs = _load_manifest(d_res_str)
    man_rs["resumable"] = "false"
    _resign_manifest(d_res_str, man_rs)
    _assert_status_and_export_integrity(d_res_str, "resumable_str_false")

    # 4. COMPLETED manifest retaining stop=DONE or stop=ACCEPTED
    for st_val in ("DONE", "ACCEPTED"):
        d_ctl = tmp_path / f"g4_completed_stop_{st_val}"
        shutil.copytree(base_run, d_ctl)
        _, man_ctl = _load_manifest(d_ctl)
        man_ctl["control_requests"] = [
            {
                "version": SCHEMA_VERSION,
                "request_id": f"req-stop-{st_val.lower()}",
                "kind": "stop",
                "status": st_val,
                "created_at_utc": "2026-12-13T00:00:00Z",
                "updated_at_utc": "2026-12-13T00:00:01Z",
                "manifest_revision": man_ctl["revision"],
                "commit_seq": None,
                "snapshot_id": None,
                "reason": None,
            }
        ]
        _resign_manifest(d_ctl, man_ctl)
        _assert_status_and_export_integrity(d_ctl, f"completed_stop_{st_val}")

    # 5. Opposing known production valid_scope templates on same COMPLETED run
    d_vs = tmp_path / "g4_valid_scope_conflict"
    shutil.copytree(base_run, d_vs)
    _, man_vs = _load_manifest(d_vs)
    man_vs["final_result"]["valid_scope"] = "completed_full_trajectory[0..2]"
    man_vs["best_result"]["valid_scope"] = "stopped_early_partial_trajectory[0..2]"
    _resign_manifest(d_vs, man_vs)
    _assert_status_and_export_integrity(d_vs, "valid_scope_conflict")

    # 6. Snapshot HardDecision bad types (version=1.9, step_index=0.5, ids=[False, 1.9]) -> check(resume) INTEGRITY
    d_hd = tmp_path / "g4_hard_decision_bad_types"
    shutil.copytree(base_run, d_hd)
    hd_path = d_hd / "snapshots" / "snap_000001" / "hard_decision.json"
    hd_doc = json.loads(hd_path.read_text(encoding="utf-8"))
    hd_doc["version"] = 1.9
    hd_doc["step_index"] = 0.5
    hd_doc["var_hard_aa_ids"] = {"v_core": [False, 1.9, 2, 3]}
    hd_path.write_bytes((json.dumps(hd_doc, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    _resign_snapshot_and_manifest(d_hd, "snap_000001")
    with pytest.raises(HallucinationLabError) as ei_hd:
        api.check(
            Request(
                operation="check",
                inputs={"target_operation": "resume", "run_dir": str(d_hd), "snapshot_id": "snap_000001"},
            ),
            extensions=exts,
            adapter=LoadedParamsShapedCpuAdapter(),
        )
    assert ei_hd.value.diagnostic.code == ErrorCode.INTEGRITY

    # 7. Snapshot header version=1.0 & compatibility declared integer fields = bool/float (schema_version=True, total_steps=1.0)
    for tag, mut_fn in (
        ("snap_version_float", lambda d: d.__setitem__("version", 1.0)),
        ("compat_schema_bool", lambda d: d["compatibility"].__setitem__("schema_version", True)),
        ("compat_steps_float", lambda d: d["compatibility"].__setitem__("total_steps", 1.0)),
    ):
        d_cm = tmp_path / f"g4_{tag}"
        shutil.copytree(base_run, d_cm)
        snap_p = d_cm / "snapshots" / "snap_000001" / "snapshot.json"
        snap_doc = json.loads(snap_p.read_text(encoding="utf-8"))
        mut_fn(snap_doc)
        snap_p.write_bytes((json.dumps(snap_doc, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        _resign_snapshot_and_manifest(d_cm, "snap_000001")
        with pytest.raises(HallucinationLabError) as ei_cm:
            api.check(
                Request(
                    operation="check",
                    inputs={"target_operation": "resume", "run_dir": str(d_cm), "snapshot_id": "snap_000001"},
                ),
                extensions=exts,
                adapter=LoadedParamsShapedCpuAdapter(),
            )
        assert ei_cm.value.diagnostic.code == ErrorCode.INTEGRITY, f"[{tag}] got {ei_cm.value.diagnostic}"

    # 8. Positive controls: intact run + custom non-template valid_scope + bool resumable=False + CLI status parity
    assert api.status(Request(operation="status", inputs={"run_dir": str(base_run)})).run_status == RunStatus.COMPLETED
    d_custom_vs = tmp_path / "g4_custom_valid_scope_ok"
    shutil.copytree(base_run, d_custom_vs)
    _, man_cv = _load_manifest(d_custom_vs)
    man_cv["final_result"]["valid_scope"] = "custom_project_scope_v1"
    man_cv["best_result"]["valid_scope"] = "custom_project_scope_v1"
    man_cv["resumable"] = False
    _resign_manifest(d_custom_vs, man_cv)
    st_cv = api.status(Request(operation="status", inputs={"run_dir": str(d_custom_vs)}))
    assert st_cv.run_status == RunStatus.COMPLETED
    assert st_cv.payload["resumable"] is False
    assert api.check(Request(operation="check", inputs={"target_operation": "export", "run_dir": str(d_custom_vs)})).request_status == RequestStatus.DONE


# ===========================================================================
# GROUP 5: init_sequences Unknown Key + Active init_mode param_dtype Preflight
#          + Post-prepare_problem Actual prepared.init_vars Guard
# ===========================================================================


def test_v9_g5_init_sequences_unknown_key_and_init_param_dtype_preflight_guard(tmp_path: Path) -> None:
    """Unknown init_sequences key rejected (partial fallback kept); active init overflow caught early."""
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))
    adapter = LoadedParamsShapedCpuAdapter()
    dummy_weights = tmp_path / "dummy_not_real_af3_weights.bin"
    dummy_weights.write_bytes(b"not-real-af3-weights")

    import builtins as _builtins

    _target_w = dummy_weights.resolve()
    _orig_open = _builtins.open
    _orig_path_open = Path.open

    class _NoReadWeightsHandle:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __enter__(self) -> Any:
            self._inner.__enter__()
            return self

        def __exit__(self, *args: Any) -> Any:
            return self._inner.__exit__(*args)

        def close(self) -> None:
            self._inner.close()

        def read(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Weight contents must not be read during preflight CONFIG rejection")

        read1 = readinto = readline = readlines = __iter__ = read

    def _guard_weights_no_read(mp: pytest.MonkeyPatch) -> None:
        def _g_open(file: Any, *args: Any, **kwargs: Any) -> Any:
            h = _orig_open(file, *args, **kwargs)
            try:
                if isinstance(file, (str, os.PathLike)) and Path(os.fspath(file)).resolve() == _target_w:
                    return _NoReadWeightsHandle(h)
            except OSError:
                pass
            return h

        def _g_path_open(self_p: Path, *args: Any, **kwargs: Any) -> Any:
            h = _orig_path_open(self_p, *args, **kwargs)
            try:
                if self_p.resolve() == _target_w:
                    return _NoReadWeightsHandle(h)
            except OSError:
                pass
            return h

        mp.setattr(_builtins, "open", _g_open)
        mp.setattr(Path, "open", _g_path_open)

    # 1. Unknown init_sequences key rejected (API custom & default AF3 + CLI with readable dummy weights, zero echo)
    secret_var = "SECRET_VAR_TYPO_9911"
    for bad_key in ("v_cor", secret_var):
        cfg_bad_seq = make_compact_single_state_config(total_steps=2, root_seed=19, weights_path=str(dummy_weights))
        cfg_bad_seq["problem"]["init_sequences"] = {bad_key: "AAAA"}
        with pytest.raises(HallucinationLabError) as ei_seq:
            api.check(
                Request(operation="check", inputs={"target_operation": "run"}, config=cfg_bad_seq),
                extensions=exts,
                adapter=adapter,
            )
        assert ei_seq.value.diagnostic.code == ErrorCode.CONFIG
        assert ei_seq.value.diagnostic.phase == "config.merged"
        assert ei_seq.value.diagnostic.field == "problem.init_sequences"
        assert_diagnostic_redacted(diagnostic_to_dict(ei_seq.value.diagnostic), forbidden_substrings=(secret_var,))

        with pytest.MonkeyPatch.context() as mp_w:
            _guard_weights_no_read(mp_w)
            with pytest.raises(HallucinationLabError) as ei_seq_af3:
                api.check(
                    Request(operation="check", inputs={"target_operation": "run"}, config=cfg_bad_seq),
                    extensions=exts,
                )
        assert ei_seq_af3.value.diagnostic.code == ErrorCode.CONFIG
        assert ei_seq_af3.value.diagnostic.phase == "config.merged"
        assert ei_seq_af3.value.diagnostic.field == "problem.init_sequences"
        assert_diagnostic_redacted(diagnostic_to_dict(ei_seq_af3.value.diagnostic), forbidden_substrings=(secret_var,))

    toml_bad_seq = write_toml_config(tmp_path / "g5_bad_seq.toml", cfg_bad_seq)
    cli_seq = _run_real_cli(["check", "--operation", "run", "--config", str(toml_bad_seq), "--loss-impl", PURE_HARD_LOSS_REF])
    assert cli_seq.returncode == 2
    err_seq = _parse_single_json(cli_seq.stderr)["error"]
    assert err_seq["code"] == "CONFIG" and err_seq["field"] == "problem.init_sequences"
    assert secret_var not in cli_seq.stderr

    # M1 §5 multi-error precedence on default AF3:
    # - omitted weights_path (None) + bad init_sequences -> CONFIG(config.merged, model.weights_path) lexically first;
    # - missing weights_path file + bad init_sequences -> READ(model.weights_path) precedes CONFIG.
    cfg_seq_no_w = copy.deepcopy(cfg_bad_seq)
    cfg_seq_no_w["model"]["weights_path"] = None
    with pytest.raises(HallucinationLabError) as ei_seq_nw:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=cfg_seq_no_w), extensions=exts)
    assert ei_seq_nw.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_seq_nw.value.diagnostic.phase == "config.merged"
    assert ei_seq_nw.value.diagnostic.field == "model.weights_path"

    cfg_seq_miss_w = copy.deepcopy(cfg_bad_seq)
    cfg_seq_miss_w["model"]["weights_path"] = str(tmp_path / "missing_g5_weights.bin")
    with pytest.raises(HallucinationLabError) as ei_seq_mw:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=cfg_seq_miss_w), extensions=exts)
    assert ei_seq_mw.value.diagnostic.code == ErrorCode.READ
    assert ei_seq_mw.value.diagnostic.field == "model.weights_path"

    # 2. Positive: legal partial init_sequences fallback on 2-variable config (omitted v_b falls back to chain "EF")
    cfg_partial = make_compact_single_state_config(total_steps=1, root_seed=19)
    cfg_partial["schedule"] = {
        "kind": "constant",
        "total_steps": 0,
        "mode": "hard",
        "alpha": 1.0,
        "temperature": 1.0,
        "soft_weight": 0.0,
        "hard_weight": 1.0,
        "atomic_feature_mode": "dynamic_argmax",
        "recycle_count": 0,
    }
    cfg_partial["problem"]["design_vars"] = {"v_a": 2, "v_b": 2}
    cfg_partial["problem"]["states"][0]["design_bindings"] = [
        {"var_id": "v_a", "chain_id": "A", "residue_indices": [1, 2], "var_indices": [0, 1]},
        {"var_id": "v_b", "chain_id": "A", "residue_indices": [3, 4], "var_indices": [0, 1]},
    ]
    cfg_partial["problem"]["init_sequences"] = {"v_a": "GG"}  # v_b omitted -> falls back to chain slice "EF"
    run_partial = tmp_path / "g5_partial_fallback"
    rec_partial = api.run(
        Request(operation="run", inputs={"output_dir": str(run_partial)}, config=cfg_partial),
        extensions=exts,
        adapter=adapter,
    )
    assert rec_partial.run_status == RunStatus.COMPLETED
    assert dict(rec_partial.payload["final"]["candidate_eval"]["candidate"]["var_seqs"]) == {"v_a": "GG", "v_b": "EF"}

    # 3. Direct config cast overflows (C: CONFIG config.merged on specific field before AF3 weight-content read & output_dir)
    cfg_logit_ovf = make_compact_single_state_config(total_steps=1, root_seed=19, weights_path=str(dummy_weights))
    cfg_logit_ovf["problem"]["init_mode"] = "sequence"
    cfg_logit_ovf["problem"]["init_sequence_logit"] = 1e100

    cfg_std_ovf = make_compact_single_state_config(total_steps=1, root_seed=19, weights_path=str(dummy_weights))
    cfg_std_ovf["problem"]["init_mode"] = "random"
    cfg_std_ovf["problem"]["init_std"] = 1e100
    cfg_std_ovf["problem"].pop("init_sequences", None)

    cfg_inline_ovf = make_compact_single_state_config(total_steps=1, root_seed=19, weights_path=str(dummy_weights))
    cfg_inline_ovf["problem"]["init_mode"] = "explicit"
    cfg_inline_ovf["problem"].pop("init_sequences", None)
    cfg_inline_ovf["problem"]["init_vars"] = {"v_core": [[1e100] * 20 for _ in range(4)]}

    for tag, bad_cfg, exp_field in (
        ("logit_1e100", cfg_logit_ovf, "problem.init_sequence_logit"),
        ("std_1e100", cfg_std_ovf, "problem.init_std"),
        ("inline_1e100", cfg_inline_ovf, "problem.init_vars"),
    ):
        out_dir = tmp_path / f"g5_no_create_{tag}"
        with pytest.MonkeyPatch.context() as mp_w:
            _guard_weights_no_read(mp_w)
            with pytest.raises(HallucinationLabError) as ei:
                api.run(Request(operation="run", inputs={"output_dir": str(out_dir)}, config=bad_cfg), extensions=exts)
        assert ei.value.diagnostic.code == ErrorCode.CONFIG, f"[{tag}] {ei.value.diagnostic}"
        assert ei.value.diagnostic.phase == "config.merged", f"[{tag}] {ei.value.diagnostic}"
        assert ei.value.diagnostic.field == exp_field, f"[{tag}] {ei.value.diagnostic}"
        assert not out_dir.exists()

    # With weights_path=None + init_sequence_logit=1e100: default AF3 lexically reports model.weights_path,
    # while explicit custom adapter ignores weights_path and reports problem.init_sequence_logit.
    cfg_logit_no_w = copy.deepcopy(cfg_logit_ovf)
    cfg_logit_no_w["model"]["weights_path"] = None
    out_nw = tmp_path / "g5_no_create_logit_no_w"
    with pytest.raises(HallucinationLabError) as ei_lnw:
        api.run(Request(operation="run", inputs={"output_dir": str(out_nw)}, config=cfg_logit_no_w), extensions=exts)
    assert ei_lnw.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_lnw.value.diagnostic.phase == "config.merged"
    assert ei_lnw.value.diagnostic.field == "model.weights_path"
    assert not out_nw.exists()

    with pytest.raises(HallucinationLabError) as ei_lnw_custom:
        api.run(
            Request(operation="run", inputs={"output_dir": str(out_nw)}, config=cfg_logit_no_w),
            extensions=exts,
            adapter=adapter,
        )
    assert ei_lnw_custom.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_lnw_custom.value.diagnostic.phase == "config.merged"
    assert ei_lnw_custom.value.diagnostic.field == "problem.init_sequence_logit"
    assert not out_nw.exists()

    # 4. File-backed init_vars_path (.json and .npz) 1e100 overflow in float32 -> CONFIG before AF3 weights load & output_dir
    ovf_json = tmp_path / "ovf_init_vars.json"
    ovf_json.write_text(json.dumps({"v_core": [[1e100] * 20 for _ in range(4)]}), encoding="utf-8")
    ovf_npz = tmp_path / "ovf_init_vars.npz"
    np.savez(ovf_npz, v_core=np.full((4, 20), 1e100, dtype=np.float64))

    for tag, fpath in (("file_json", ovf_json), ("file_npz", ovf_npz)):
        cfg_file = make_compact_single_state_config(total_steps=1, root_seed=19, weights_path=str(dummy_weights))
        cfg_file["problem"]["init_mode"] = "explicit"
        cfg_file["problem"].pop("init_sequences", None)
        cfg_file["problem"]["init_vars_path"] = str(fpath)
        out_f = tmp_path / f"g5_no_create_{tag}"
        with pytest.raises(HallucinationLabError) as ei_f:
            api.run(Request(operation="run", inputs={"output_dir": str(out_f)}, config=cfg_file), extensions=exts)
        assert ei_f.value.diagnostic.code == ErrorCode.CONFIG, f"[{tag}] {ei_f.value.diagnostic}"
        assert ei_f.value.diagnostic.phase == "config.inputs", f"[{tag}] {ei_f.value.diagnostic}"
        assert ei_f.value.diagnostic.field == "problem.init_vars_path", f"[{tag}] {ei_f.value.diagnostic}"
        assert not out_f.exists()

    # 5. Distinct post-prepare_problem guard (B: CONFIG config.inputs problem.init_vars BEFORE AF3 weights load & output_dir):
    #    init_std=3.0e38 IS finite in float32 (passes C's config.merged check), but Gaussian draw * 3.0e38
    #    overflows float32 to inf in prepared.init_vars!
    cfg_prep_ovf = make_compact_single_state_config(total_steps=1, root_seed=19, weights_path=str(dummy_weights))
    cfg_prep_ovf["problem"]["init_mode"] = "random"
    cfg_prep_ovf["problem"]["init_std"] = 3.0e38
    cfg_prep_ovf["problem"].pop("init_sequences", None)
    cfg_prep_ovf["problem"].pop("init_sequence_logit", None)
    # Confirm C's config.merged accepts finite float32 scalar 3.0e38
    hl_config.resolve_config(config=cfg_prep_ovf, operation="run")
    out_prep = tmp_path / "g5_no_create_prep_ovf"
    for label, fn in (
        (
            "check(run)",
            lambda: api.check(Request(operation="check", inputs={"target_operation": "run"}, config=cfg_prep_ovf), extensions=exts),
        ),
        (
            "run",
            lambda: api.run(Request(operation="run", inputs={"output_dir": str(out_prep)}, config=cfg_prep_ovf), extensions=exts),
        ),
    ):
        with pytest.raises(HallucinationLabError) as ei_p:
            fn()
        assert ei_p.value.diagnostic.code == ErrorCode.CONFIG, f"[{label}] {ei_p.value.diagnostic}"
        assert ei_p.value.diagnostic.phase == "config.inputs", f"[{label}] {ei_p.value.diagnostic}"
        assert ei_p.value.diagnostic.field == "problem.init_vars", f"[{label}] {ei_p.value.diagnostic}"
    assert not out_prep.exists()

    # 6. Positive controls: 0.0 scalars, fp64_unit 1e100, and inactive init_std/init_sequence_logit under explicit mode
    cfg_zero_std = make_compact_single_state_config(total_steps=1, root_seed=19)
    cfg_zero_std["problem"]["init_mode"] = "random"
    cfg_zero_std["problem"]["init_std"] = 0.0
    cfg_zero_std["problem"].pop("init_sequences", None)
    assert api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=cfg_zero_std),
        extensions=exts,
        adapter=adapter,
    ).request_status == RequestStatus.DONE

    cfg_zero_logit = make_compact_single_state_config(total_steps=1, root_seed=19)
    cfg_zero_logit["problem"]["init_sequence_logit"] = 0.0
    assert api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=cfg_zero_logit),
        extensions=exts,
        adapter=adapter,
    ).request_status == RequestStatus.DONE

    cfg_fp64 = make_compact_single_state_config(total_steps=1, precision_preset="fp64_unit", root_seed=19)
    cfg_fp64["problem"]["init_sequence_logit"] = 1e100
    assert api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=cfg_fp64),
        extensions=exts,
        adapter=LoadedParamsShapedCpuAdapter(precision_policy=PrecisionPolicy.fp64_unit()),
    ).request_status == RequestStatus.DONE

    cfg_explicit_unused = make_compact_single_state_config(total_steps=1, root_seed=19)
    cfg_explicit_unused["problem"]["init_mode"] = "explicit"
    cfg_explicit_unused["problem"]["init_vars"] = {"v_core": [[0.1] * 20 for _ in range(4)]}
    cfg_explicit_unused["problem"]["init_std"] = 1e100
    cfg_explicit_unused["problem"]["init_sequence_logit"] = 1e100
    cfg_explicit_unused["problem"].pop("init_sequences", None)
    assert api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=cfg_explicit_unused),
        extensions=exts,
        adapter=adapter,
    ).request_status == RequestStatus.DONE


# ===========================================================================
# GROUP 6: Mutually Exclusive init_vars <-> init_vars_path Provenance
# ===========================================================================


def test_v9_g6_mutually_exclusive_init_vars_override_provenance_no_ghosts(tmp_path: Path) -> None:
    """Mutually exclusive overrides clear ghost descendants & record accurate default/config/override sources."""
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))
    adapter = LoadedParamsShapedCpuAdapter()
    iv_vals = [[0.25] * 20 for _ in range(4)]
    iv_file = tmp_path / "g6_init_vars.json"
    iv_file.write_text(json.dumps({"v_core": iv_vals}), encoding="utf-8")

    # Direction A: base has inline problem.init_vars -> override sets problem.init_vars_path
    cfg_a = make_compact_single_state_config(total_steps=1, root_seed=19)
    cfg_a["problem"]["init_mode"] = "explicit"
    cfg_a["problem"].pop("init_sequences", None)
    cfg_a["problem"]["init_vars"] = {"v_core": iv_vals}
    chk_a = api.check(
        Request(
            operation="check",
            inputs={"target_operation": "run"},
            config=cfg_a,
            overrides={"problem": {"init_vars_path": str(iv_file)}},
        ),
        extensions=exts,
        adapter=adapter,
    )
    rc_a = chk_a.payload["resolved_config"]
    assert rc_a["effective"]["problem"]["init_vars"] is None
    assert rc_a["effective"]["problem"]["init_vars_path"] == str(iv_file)
    assert "problem.init_vars.v_core" not in rc_a["sources"], f"Ghost descendant remained: {rc_a['sources']}"
    assert rc_a["sources"]["problem.init_vars"] == "override"
    assert rc_a["sources"]["problem.init_vars_path"] == "override"
    assert set(rc_a["sources"].values()) <= {"default", "config", "override"}

    # CLI parity for Direction A
    toml_a = write_toml_config(tmp_path / "g6_a.toml", cfg_a)
    cli_a = _run_worker_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(toml_a),
            "--set",
            f"problem.init_vars_path={json.dumps(str(iv_file))}",
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ],
        adapter_spec={"adapter_shape": "loaded_params", "precision_preset": "fp32_verification"},
    )
    assert cli_a.returncode == 0, f"CLI Direction A failed: {cli_a.stderr}"
    cli_rc_a = _parse_single_json(cli_a.stdout)["payload"]["resolved_config"]
    assert cli_rc_a["effective"]["problem"]["init_vars"] is None
    assert "problem.init_vars.v_core" not in cli_rc_a["sources"]
    assert cli_rc_a["sources"]["problem.init_vars"] == "override"
    assert cli_rc_a["sources"]["problem.init_vars_path"] == "override"

    # Direction B: base has problem.init_vars_path -> override sets inline problem.init_vars
    cfg_b = make_compact_single_state_config(total_steps=1, root_seed=19)
    cfg_b["problem"]["init_mode"] = "explicit"
    cfg_b["problem"].pop("init_sequences", None)
    cfg_b["problem"]["init_vars_path"] = str(iv_file)
    chk_b = api.check(
        Request(
            operation="check",
            inputs={"target_operation": "run"},
            config=cfg_b,
            overrides={"problem": {"init_vars": {"v_core": iv_vals}}},
        ),
        extensions=exts,
        adapter=adapter,
    )
    rc_b = chk_b.payload["resolved_config"]
    assert rc_b["effective"]["problem"]["init_vars_path"] is None
    assert rc_b["sources"]["problem.init_vars_path"] == "override"
    assert rc_b["sources"]["problem.init_vars.v_core"] == "override"
    assert set(rc_b["sources"].values()) <= {"default", "config", "override"}

    # Positive control: overriding init_vars when init_vars_path was already None ("default") preserves "default"
    cfg_c = make_compact_single_state_config(total_steps=1, root_seed=19)
    chk_c = api.check(
        Request(
            operation="check",
            inputs={"target_operation": "run"},
            config=cfg_c,
            overrides={"problem": {"init_mode": "explicit", "init_vars": {"v_core": iv_vals}}},
        ),
        extensions=exts,
        adapter=adapter,
    )
    assert chk_c.payload["resolved_config"]["sources"]["problem.init_vars_path"] == "default"


# ===========================================================================
# GROUP 7: Same-Stage Multi-Error Ordering (Candidate API & CLI USAGE)
# ===========================================================================


def test_v9_g7_same_stage_multi_error_ordering_cli_and_candidate_api(tmp_path: Path) -> None:
    """Complete candidate 5-field error selects alphabet_digest; CLI empty paths beat bad --set."""
    cfg = make_compact_single_state_config(total_steps=1, root_seed=19)
    cfg_toml = write_toml_config(tmp_path / "g7.toml", cfg)
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))
    adapter = LoadedParamsShapedCpuAdapter()

    # 1. Complete candidate with ALL 5 fields simultaneously invalid -> lexicographically first: alphabet_digest
    bad_full_cand = {
        "alphabet_digest": 12345,
        "ligand_digests": "not_a_mapping",
        "seq_digest": 67890,
        "state_chain_seqs": "not_a_mapping",
        "var_seqs": "not_a_mapping",
    }
    for op_name, fn in (
        (
            "check(score)",
            lambda: api.check(
                Request(operation="check", inputs={"target_operation": "score", "candidate": bad_full_cand}, config=cfg),
                extensions=exts,
                adapter=adapter,
            ),
        ),
        (
            "score",
            lambda: api.score(
                Request(operation="score", inputs={"candidate": bad_full_cand}, config=cfg),
                extensions=exts,
                adapter=adapter,
            ),
        ),
    ):
        with pytest.raises(HallucinationLabError) as ei:
            fn()
        assert ei.value.diagnostic.code == ErrorCode.CONFIG, f"[{op_name}] {ei.value.diagnostic}"
        assert ei.value.diagnostic.field == "inputs.candidate.alphabet_digest", (
            f"[{op_name}] expected inputs.candidate.alphabet_digest, got {ei.value.diagnostic}"
        )

    bad_cand_file = tmp_path / "g7_bad_full_cand.json"
    bad_cand_file.write_text(json.dumps(bad_full_cand), encoding="utf-8")
    cli_cand = _run_real_cli(
        ["check", "--operation", "score", "--config", str(cfg_toml), "--candidate", str(bad_cand_file), "--loss-impl", PURE_HARD_LOSS_REF]
    )
    assert cli_cand.returncode == 2
    err_cand = _parse_single_json(cli_cand.stderr)["error"]
    assert err_cand["code"] == "CONFIG"
    assert err_cand["field"] == "inputs.candidate.alphabet_digest"

    # 2. CLI Stage 1 USAGE ordering: empty --config= / --output= + bad --set MUST report inputs.config_path
    secret = "V9_SECRET_SET_TOKEN_4455"
    for argv in (
        ["run", "--config=", "--output=", "--set", f"badset_{secret}"],
        ["run", "--set", f"badset_{secret}", "--output=", "--config="],
        ["run", "--output=", "--set", f"badset_{secret}", "--config="],
        ["run", "--config=", "--output="],
    ):
        res = _run_real_cli(argv)
        assert res.returncode == 2, f"argv={argv} rc={res.returncode} stderr={res.stderr}"
        assert res.stdout == ""
        assert secret not in res.stderr
        err = _parse_single_json(res.stderr)["error"]
        assert err["code"] == "USAGE", f"argv={argv} got {err}"
        assert err["field"] == "inputs.config_path", f"argv={argv} expected inputs.config_path, got {err}"

    # 3. Shared api.collect_request_usage_errors contract: returns sorted (sort_key, Diagnostic) tuples
    collected = api.collect_request_usage_errors(
        Request(operation="run", inputs={"config_path": "", "output_dir": ""}, overrides={"x": 1})
    )
    assert isinstance(collected, list) and len(collected) >= 2
    first_key, first_diag = collected[0]
    assert first_key == "inputs.config_path"
    assert first_diag.code == ErrorCode.USAGE
    assert first_diag.field == "inputs.config_path"
