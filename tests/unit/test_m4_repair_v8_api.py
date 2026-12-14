"""M4 v8 unit tests: api.py + runtime.py contract repairs.

Self-contained CPU-only test suite (zero GPU, zero sleeps/timing flakiness) covering:
1. M1 §1 DAG + zero eager heavy imports + safe field/phase boundary.
2. B1 — Independent cross-process locatability (M1 §6): normal local package,
   PEP 420 namespace parents, re-exported symbols (`factory.__module__ != outer`),
   PYTHONPATH, vs `spec_from_file_location` sys.modules alias, origin-shadowed module,
   `__main__`, spec-less `types.ModuleType`, and monkeypatched non-locatable symbol;
   in-process run (`resumable=False, locator=None`) vs cross-process checkpoint/resume reject.
3. B2 — Candidate JSON unique interpretation (M1 §4 / PR1 §4.1): strict duplicate-key
   rejection (API + CLI), unknown extra keys (zero secret/path echo), unsupported version
   (`2`, `True`, `"1"`), partial full-record rejection, pure `var_seqs` positive, full
   `DiscreteCandidate` record positive & tampered identity negative, zero-var no-candidate,
   M1 §5 stage ordering (`READ > decode > syntax > version > candidate > CONTRACT > INTEGRITY`).
4. B3 — Unified integrity wiring: terminal `stop()` parity with `status()` & `check(stop)`
   on tampered `final` score (strictly read-only, zero mutation), and parent `opt_steps`
   strict prefix/schema/commit_seq validation on `check(resume)` & `resume` strictly before
   destination check/creation (`INTEGRITY > DESTINATION`, parent read-only).
5. B4 — Static `config/schedule_spec.json` (`planned_total_steps` + `schedule_spec_digest`
   matching `contracts.SCHEDULE_SPEC_METADATA_KEYS`) and explicit pre-cast type validation
   for file-loaded `init_vars_path` / `coordinates_path` / `atom_mask` / `aa_bias` /
   `allowed_aa_mask` (zero silent bool/str coercion).
6. B5 — Deterministic abnormal-terminal staged-index reconciliation in `runtime.py`:
   (a) commit written -> `write_opt_step` OSError -> clean `FAILED` at last confirmed commit
   (orphan commit file preserved, prior revision untouched, status/verify passes);
   (b) `write_opt_step` written -> `_SignalInterrupted` before confirmation -> clean
   `INTERRUPTED` at last confirmed commit (orphan commit & opt_step preserved, prior
   revisions untouched, status/verify passes);
   (c) genuine I/O failure during abnormal terminal publish -> honestly unconfirmed (no fake FAILED).
7. B6 & B7 — Explicit injected adapter `validate_adapter_precision_policy` across `check`,
   `score`, `run`, `resume` (zero forward passes in `check`), and stop/control reason
   allowlist parity (`stop_requested_before_first_commit`, `no_confirmed_commit_before_stop`,
   `run_stopped_before_checkpoint`) while still sanitizing untrusted strings.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import types
from typing import Any, Mapping

import ml_dtypes
import numpy as np
import pytest

import hallucination_lab.api as api
import hallucination_lab.cli as cli
import hallucination_lab.config as config
import hallucination_lab.contracts as contracts
import hallucination_lab.reports as reports
import hallucination_lab.runtime as runtime
import hallucination_lab.storage as storage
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
)
from tests.m4_fixtures.adapter import LoadedParamsShapedCpuAdapter
from tests.m4_fixtures.configs import make_compact_single_state_config, write_toml_config

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
TESTS_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC_PARENT = Path(__file__).resolve().parents[2]
PURE_HARD_LOSS_REF = "tests.m4_fixtures.extensions:make_pure_hard_loss"
EXAMPLE_LOSS_REF = "examples.m4_custom_extensions:build_contact_loss"


def _dir_tree_hashes(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _run_cli_inproc(argv: list[str], *, capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    rc = cli.main(argv)
    cap = capsys.readouterr()
    stream = cap.out if rc == 0 else cap.err
    return rc, json.loads(stream)


# ---------------------------------------------------------------------------
# 1. DAG & Zero-Eager-Heavy-Imports Hygiene
# ---------------------------------------------------------------------------

def test_v8_dag_and_zero_eager_heavy_imports() -> None:
    """Verify M1 §1 one-way DAG for api/runtime and zero eager heavy imports in a fresh process."""
    rt_ast = ast.parse((SRC_ROOT / "hallucination_lab" / "runtime.py").read_text(encoding="utf-8"))
    for node in ast.walk(rt_ast):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("hallucination_lab.config"), f"DAG violation: {alias.name}"
                assert not alias.name.startswith("hallucination_lab.api"), f"DAG violation: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("hallucination_lab.config"), f"DAG violation: {node.module}"
            assert not node.module.startswith("hallucination_lab.api"), f"DAG violation: {node.module}"

    for fname in ("api.py", "runtime.py"):
        mod_ast = ast.parse((SRC_ROOT / "hallucination_lab" / fname).read_text(encoding="utf-8"))
        for stmt in mod_ast.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    top = alias.name.split(".")[0]
                    assert top not in ("jax", "numpy", "ml_dtypes", "alphafold3"), f"Eager heavy import {top} in {fname}"
            elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                top = stmt.module.split(".")[0]
                assert top not in ("jax", "numpy", "ml_dtypes", "alphafold3"), f"Eager heavy import {top} in {fname}"

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{SRC_ROOT}{os.pathsep}{REPO_SRC_PARENT}"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = "cpu"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    probe = (
        "import sys, json; "
        "import hallucination_lab, hallucination_lab.api, hallucination_lab.runtime, "
        "hallucination_lab.config, hallucination_lab.contracts, hallucination_lab.storage, "
        "hallucination_lab.reports, hallucination_lab.cli; "
        "heavy = {k: (k in sys.modules) for k in ('jax', 'numpy', 'ml_dtypes', 'alphafold3')}; "
        "print(json.dumps(heavy))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    heavy = json.loads(proc.stdout.strip())
    assert heavy == {"jax": False, "numpy": False, "ml_dtypes": False, "alphafold3": False}, heavy


# ---------------------------------------------------------------------------
# 2. B1 — Independent Cross-Process Locatability (M1 §6)
# ---------------------------------------------------------------------------

def test_v8_b1_independent_cross_process_locatability(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify independent local path lookup for extensions without relying solely on sys.modules."""
    # 2a. Positive controls: real local extensions via namespace parents (examples.*, tests.m4_fixtures.*)
    _, loc_ex = api._import_and_instantiate_ref(ExtensionRef(EXAMPLE_LOSS_REF), params={}, role="opt_loss")
    assert loc_ex is True
    _, loc_fix = api._import_and_instantiate_ref(ExtensionRef(PURE_HARD_LOSS_REF), params={}, role="eval_loss")
    assert loc_fix is True

    # 2b. Positive control: PEP 420 namespace parent + re-exported symbol (factory.__module__ != outer_mod) + PYTHONPATH
    ns_root = tmp_path / "ext_path_root"
    pkg_dir = ns_root / "v8_ns_parent" / "subpkg"
    pkg_dir.mkdir(parents=True)
    # Intentionally NO v8_ns_parent/__init__.py -> PEP 420 namespace parent!
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "_impl.py").write_text(
        "from tests.m4_fixtures.extensions import ContractPureHardLoss\n"
        "def make_impl_loss(**params):\n"
        "    return ContractPureHardLoss(**params)\n"
        "def _build_closure_factory():\n"
        "    def _factory(**params):\n"
        "        return ContractPureHardLoss(**params)\n"
        "    return _factory\n"
        "closure_factory = _build_closure_factory()\n",
        encoding="utf-8",
    )
    (pkg_dir / "reexport.py").write_text(
        "from v8_ns_parent.subpkg._impl import make_impl_loss as PublicReexportedLoss, closure_factory\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(ns_root))
    try:
        reexport_mod = importlib.import_module("v8_ns_parent.subpkg.reexport")
        assert reexport_mod.PublicReexportedLoss.__module__ == "v8_ns_parent.subpkg._impl"
        assert reexport_mod.PublicReexportedLoss.__module__ != "v8_ns_parent.subpkg.reexport"

        _, loc_reexp = api._import_and_instantiate_ref(
            ExtensionRef("v8_ns_parent.subpkg.reexport:PublicReexportedLoss"),
            params={},
            role="eval_loss",
        )
        assert loc_reexp is True
        _, loc_closure = api._import_and_instantiate_ref(
            ExtensionRef("v8_ns_parent.subpkg.reexport:closure_factory"),
            params={},
            role="eval_loss",
        )
        assert loc_closure is True
    finally:
        for k in list(sys.modules):
            if k == "v8_ns_parent" or k.startswith("v8_ns_parent."):
                sys.modules.pop(k, None)

    # 2c. Negative: spec_from_file_location alias in sys.modules (PathFinder.find_spec is None!)
    ext_file = TESTS_ROOT / "m4_fixtures" / "extensions.py"
    alias_name = "isolated_v8_extensions"
    spec = importlib.util.spec_from_file_location(alias_name, str(ext_file))
    assert spec is not None and spec.loader is not None
    alias_mod = importlib.util.module_from_spec(spec)
    sys.modules[alias_name] = alias_mod
    spec.loader.exec_module(alias_mod)
    try:
        assert importlib.machinery.PathFinder.find_spec(alias_name) is None
        assert api._is_module_cross_process_locatable(alias_name, alias_mod) is False
        _, loc_alias = api._import_and_instantiate_ref(
            ExtensionRef(f"{alias_name}:make_pure_hard_loss"),
            params={},
            role="opt_loss",
        )
        assert loc_alias is False

        # In-process check(run) and run() succeed with locator=None, resumable=False
        cfg = make_compact_single_state_config(total_steps=1, root_seed=11)
        chk = api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg),
            extensions=ExtensionBindings(opt_loss=ExtensionRef(f"{alias_name}:make_pure_hard_loss")),
            adapter=LoadedParamsShapedCpuAdapter(),
        )
        assert chk.payload["ok"] is True
        assert chk.payload["resumable"] is False
        assert chk.payload["extensions"]["opt_loss"]["cross_process_locatable"] is False
        assert chk.payload["extensions"]["opt_loss"]["locator"] is None
        assert len(chk.payload["non_resumable_reasons"]) >= 1

        run_dir = tmp_path / "run_isolated_alias"
        rec = api.run(
            Request(operation="run", inputs={"output_dir": str(run_dir)}, config=cfg),
            extensions=ExtensionBindings(opt_loss=ExtensionRef(f"{alias_name}:make_pure_hard_loss")),
            adapter=LoadedParamsShapedCpuAdapter(),
        )
        assert rec.run_status == RunStatus.COMPLETED
        st = api.status(Request(operation="status", inputs={"run_dir": str(run_dir)}))
        assert st.payload["resumable"] is False

        # Cross-process checkpoint rejected on an active run with non-locatable extension
        cp_dir = tmp_path / "run_isolated_cp_reject"
        cp_check_err: list[ErrorCode] = []

        def _try_cp(_rid: str, rdir: Path) -> None:
            with pytest.raises(HallucinationLabError) as ei_chk:
                api.check(Request(operation="check", inputs={"target_operation": "checkpoint", "run_dir": str(rdir)}))
            cp_check_err.append(ei_chk.value.diagnostic.code)
            with pytest.raises(HallucinationLabError) as ei_cp:
                api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir)}))
            cp_check_err.append(ei_cp.value.diagnostic.code)

        api.run(
            Request(operation="run", inputs={"output_dir": str(cp_dir)}, config=cfg),
            extensions=ExtensionBindings(opt_loss=ExtensionRef(f"{alias_name}:make_pure_hard_loss")),
            adapter=LoadedParamsShapedCpuAdapter(),
            on_run_started=_try_cp,
        )
        assert cp_check_err == [ErrorCode.CONTRACT, ErrorCode.CONTRACT]

        # Cross-process resume rejected with CONTRACT if supplied an isolated alias locator
        resumable_dir = tmp_path / "run_resumable_parent"
        orig_poll_b1 = runtime.RuntimeLoopHooks.poll_control
        b1_trig = {"done": False}

        def _poll_cp_b1(self: runtime.RuntimeLoopHooks, loop_state: Any) -> str:
            if not b1_trig["done"] and loop_state.step_index == 0 and self.store.run_dir == resumable_dir.resolve():
                b1_trig["done"] = True
                api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(resumable_dir)}))
                api.stop(Request(operation="stop", inputs={"run_dir": str(resumable_dir)}))
            return orig_poll_b1(self, loop_state)

        cfg2 = make_compact_single_state_config(total_steps=3, root_seed=11)
        runtime.RuntimeLoopHooks.poll_control = _poll_cp_b1  # type: ignore[method-assign]
        try:
            api.run(
                Request(operation="run", inputs={"output_dir": str(resumable_dir)}, config=cfg2),
                extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
                adapter=LoadedParamsShapedCpuAdapter(),
            )
        finally:
            runtime.RuntimeLoopHooks.poll_control = orig_poll_b1  # type: ignore[method-assign]
        st_parent = api.status(Request(operation="status", inputs={"run_dir": str(resumable_dir)}))
        snap_id = st_parent.payload["snapshots"][0]["snapshot_id"]
        with pytest.raises(HallucinationLabError) as ei_res:
            api.check(
                Request(
                    operation="check",
                    inputs={
                        "target_operation": "resume",
                        "run_dir": str(resumable_dir),
                        "snapshot_id": snap_id,
                        "output_dir": str(tmp_path / "child_rejected"),
                    },
                ),
                extensions=ExtensionBindings(opt_loss=ExtensionRef(f"{alias_name}:make_pure_hard_loss")),
                adapter=LoadedParamsShapedCpuAdapter(),
            )
        assert ei_res.value.diagnostic.code == ErrorCode.CONTRACT
        assert not (tmp_path / "child_rejected").exists()

        # Monkeypatching an isolated-module symbol onto a real locatable module -> non-locatable!
        real_mod = importlib.import_module("tests.m4_fixtures.extensions")
        monkeypatch.setattr(real_mod, "_v8_injected_isolated_loss", alias_mod.make_pure_hard_loss, raising=False)
        _, loc_patched = api._import_and_instantiate_ref(
            ExtensionRef("tests.m4_fixtures.extensions:_v8_injected_isolated_loss"),
            params={},
            role="eval_loss",
        )
        assert loc_patched is False
    finally:
        sys.modules.pop(alias_name, None)

    # 2d. Negative: __main__, spec-less ModuleType, and origin-shadowed module in sys.modules
    main_mod = sys.modules["__main__"]
    assert api._is_module_cross_process_locatable("__main__", main_mod) is False

    specless = types.ModuleType("v8_specless_ephemeral")
    assert api._is_module_cross_process_locatable("v8_specless_ephemeral", specless) is False

    shadow_file = tmp_path / "shadow_ext.py"
    shadow_file.write_text("X = 1\n", encoding="utf-8")
    shadow_spec = importlib.util.spec_from_file_location("examples.m4_custom_extensions", str(shadow_file))
    assert shadow_spec is not None and shadow_spec.loader is not None
    shadow_mod = importlib.util.module_from_spec(shadow_spec)
    shadow_spec.loader.exec_module(shadow_mod)
    assert api._is_module_cross_process_locatable("examples.m4_custom_extensions", shadow_mod) is False


# ---------------------------------------------------------------------------
# 3. B2 — Candidate JSON Unique Interpretation (M1 §4 / PR1 §4.1) + API/CLI
# ---------------------------------------------------------------------------

def test_v8_b2_candidate_json_unique_interpretation_and_cli_parity(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject duplicate JSON keys, unknown keys, unsupported version, partial records; support pure & full."""
    cfg = make_compact_single_state_config(total_steps=2, root_seed=19)
    cfg_toml = tmp_path / "score_cfg.toml"
    write_toml_config(cfg_toml, cfg)
    adapter = LoadedParamsShapedCpuAdapter()
    ext = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))

    # Build a genuine full DiscreteCandidate record for positive & tampered identity tests
    resolved = config.resolve_config(config=cfg, operation="score")
    prob_spec, _, _ = api._build_problem_input_spec(
        resolved.effective,
        precision_policy=resolved.precision_policy,
        allow_zero_design_vars=True,
    )
    from hallucination_lab.core.inputs import prepare_problem
    prepared = prepare_problem(prob_spec)
    vid = next(iter(prepared.design_space.vars.keys()))
    vlen = prepared.design_space.vars[vid]
    seq_a = "A" * vlen
    seq_c = "C" * vlen
    valid_cand = api.build_candidate_from_var_seqs(prepared, {vid: seq_a})
    full_cand_dict = storage.candidate_to_dict(valid_cand)

    # 3a. Duplicate var_id JSON -> CONFIG (config.syntax) in BOTH API & CLI, zero echo
    dup_json = tmp_path / "dup_var.json"
    dup_json.write_text(
        f'{{"var_seqs": {{"{vid}": "{seq_a}", "{vid}": "{seq_c}"}}}}',
        encoding="utf-8",
    )
    for fn in (
        lambda: api.check(
            Request(operation="check", inputs={"target_operation": "score", "config_path": str(cfg_toml), "candidate_path": str(dup_json)}),
            extensions=ext,
            adapter=adapter,
        ),
        lambda: api.score(
            Request(operation="score", inputs={"config_path": str(cfg_toml), "candidate_path": str(dup_json)}),
            extensions=ext,
            adapter=adapter,
        ),
    ):
        with pytest.raises(HallucinationLabError) as ei:
            fn()
        assert ei.value.diagnostic.code == ErrorCode.CONFIG
        assert ei.value.diagnostic.phase == "config.syntax"
        assert ei.value.diagnostic.field == "inputs.candidate_path"
        assert seq_a not in ei.value.diagnostic.message and seq_c not in ei.value.diagnostic.message

    rc_cli, out_cli = _run_cli_inproc(
        ["check", "--operation", "score", "--config", str(cfg_toml), "--candidate", str(dup_json), "--loss-impl", PURE_HARD_LOSS_REF],
        capsys=capsys,
    )
    assert rc_cli != 0
    assert out_cli["error"]["code"] == "CONFIG"
    assert out_cli["error"]["phase"] == "config.syntax"
    assert out_cli["error"]["field"] == "inputs.candidate_path"

    # Duplicate top-level key in candidate JSON
    dup_top = tmp_path / "dup_top.json"
    dup_top.write_text(
        f'{{"var_seqs": {{"{vid}": "{seq_a}"}}, "var_seqs": {{"{vid}": "{seq_c}"}}}}',
        encoding="utf-8",
    )
    with pytest.raises(HallucinationLabError) as ei_dt:
        api.check(
            Request(operation="check", inputs={"target_operation": "score", "config_path": str(cfg_toml), "candidate_path": str(dup_top)}),
            extensions=ext,
            adapter=adapter,
        )
    assert ei_dt.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_dt.value.diagnostic.phase == "config.syntax"

    # 3b. Extra unknown key (including path-like secret key) -> CONFIG (config.candidate), zero echo!
    for secret_key in ("extra_ignored", "/secret/PRIVATE_CAND_KEY_88"):
        extra_json = tmp_path / f"extra_{abs(hash(secret_key))}.json"
        extra_json.write_text(json.dumps({"var_seqs": {vid: seq_a}, secret_key: 123}), encoding="utf-8")
        with pytest.raises(HallucinationLabError) as ei_ex:
            api.check(
                Request(operation="check", inputs={"target_operation": "score", "config_path": str(cfg_toml), "candidate_path": str(extra_json)}),
                extensions=ext,
                adapter=adapter,
            )
        assert ei_ex.value.diagnostic.code == ErrorCode.CONFIG
        assert ei_ex.value.diagnostic.phase == "config.candidate"
        assert ei_ex.value.diagnostic.field == "inputs.candidate"
        assert secret_key not in str(ei_ex.value.diagnostic.field)
        assert secret_key not in ei_ex.value.diagnostic.message

        rc_ex, out_ex = _run_cli_inproc(
            ["check", "--operation", "score", "--config", str(cfg_toml), "--candidate", str(extra_json), "--loss-impl", PURE_HARD_LOSS_REF],
            capsys=capsys,
        )
        assert rc_ex != 0 and out_ex["error"]["code"] == "CONFIG"
        assert secret_key not in json.dumps(out_ex)

    # 3c. Unsupported / invalid candidate version (2, True, "1", None) -> CONFIG (config.version)
    for bad_ver in (2, True, "1", None):
        ver_json = tmp_path / f"ver_{type(bad_ver).__name__}_{bad_ver}.json"
        ver_json.write_text(json.dumps({"version": bad_ver, "var_seqs": {vid: seq_a}}), encoding="utf-8")
        with pytest.raises(HallucinationLabError) as ei_v:
            api.check(
                Request(operation="check", inputs={"target_operation": "score", "config_path": str(cfg_toml), "candidate_path": str(ver_json)}),
                extensions=ext,
                adapter=adapter,
            )
        assert ei_v.value.diagnostic.code == ErrorCode.CONFIG
        assert ei_v.value.diagnostic.phase == "config.version"
        assert ei_v.value.diagnostic.field == "inputs.candidate.version"

    # Stage order: candidate version=2 beats config.base unknown key, while config syntax beats candidate version=2!
    ver2_json = tmp_path / "ver2.json"
    ver2_json.write_text(json.dumps({"version": 2, "var_seqs": {vid: seq_a}}), encoding="utf-8")
    bad_schema_toml = tmp_path / "bad_schema.toml"
    bad_schema_toml.write_text('version = 1\nunknown_top_key = 9\n', encoding="utf-8")
    with pytest.raises(HallucinationLabError) as ei_vs:
        api.check(
            Request(operation="check", inputs={"target_operation": "score", "config_path": str(bad_schema_toml), "candidate_path": str(ver2_json)}),
            extensions=ext,
            adapter=adapter,
        )
    assert ei_vs.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_vs.value.diagnostic.phase == "config.version"

    bad_syntax_toml = tmp_path / "bad_syntax.toml"
    bad_syntax_toml.write_text("version = [unterminated\n", encoding="utf-8")
    with pytest.raises(HallucinationLabError) as ei_sv:
        api.check(
            Request(operation="check", inputs={"target_operation": "score", "config_path": str(bad_syntax_toml), "candidate_path": str(ver2_json)}),
            extensions=ext,
            adapter=adapter,
        )
    assert ei_sv.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_sv.value.diagnostic.phase == "config.syntax"

    # 3d. Partial full-record dict -> CONFIG (never silently drops alphabet_digest/state_chain_seqs!)
    partial_json = tmp_path / "partial.json"
    partial_json.write_text(
        json.dumps({"var_seqs": {vid: seq_a}, "alphabet_digest": "0" * 64}),
        encoding="utf-8",
    )
    with pytest.raises(HallucinationLabError) as ei_p:
        api.check(
            Request(operation="check", inputs={"target_operation": "score", "config_path": str(cfg_toml), "candidate_path": str(partial_json)}),
            extensions=ext,
            adapter=adapter,
        )
    assert ei_p.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_p.value.diagnostic.phase == "config.candidate"

    # 3e. Positive: pure var_seqs (with & without version=1) AND full DiscreteCandidate record match identically!
    pure_v1_json = tmp_path / "pure_v1.json"
    pure_v1_json.write_text(json.dumps({"version": 1, "var_seqs": {vid: seq_a}}), encoding="utf-8")
    full_json = tmp_path / "full_cand.json"
    full_json.write_text(json.dumps(full_cand_dict), encoding="utf-8")

    sc_pure = api.score(
        Request(operation="score", inputs={"config_path": str(cfg_toml), "candidate_path": str(pure_v1_json)}),
        extensions=ext,
        adapter=adapter,
    )
    sc_full = api.score(
        Request(operation="score", inputs={"config_path": str(cfg_toml), "candidate_path": str(full_json)}),
        extensions=ext,
        adapter=adapter,
    )
    assert sc_pure.payload["eval_score"] == sc_full.payload["eval_score"]
    assert sc_full.payload["candidate"]["seq_digest"] == valid_cand.seq_digest
    # Round-trip score() receipt candidate payload (without version key) directly back into score!
    sc_rt = api.score(
        Request(operation="score", inputs={"config_path": str(cfg_toml), "candidate": dict(sc_full.payload["candidate"])}),
        extensions=ext,
        adapter=adapter,
    )
    assert sc_rt.payload["eval_score"] == sc_full.payload["eval_score"]

    # 3f. Negative: tampered full DiscreteCandidate seq_digest -> INTEGRITY (and prepare_problem CONTRACT beats INTEGRITY!)
    bad_dig = copy.deepcopy(full_cand_dict)
    bad_dig["seq_digest"] = "0" * 64
    bad_dig_json = tmp_path / "bad_dig.json"
    bad_dig_json.write_text(json.dumps(bad_dig), encoding="utf-8")
    with pytest.raises(HallucinationLabError) as ei_dig:
        api.check(
            Request(operation="check", inputs={"target_operation": "score", "config_path": str(cfg_toml), "candidate_path": str(bad_dig_json)}),
            extensions=ext,
            adapter=adapter,
        )
    assert ei_dig.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_dig.value.diagnostic.field == "candidate.seq_digest"

    # Tampered state_chain_seqs even with recomputed valid seq_digest -> rejected against PreparedProblem!
    s0 = next(iter(full_cand_dict["state_chain_seqs"].keys()))
    c0 = next(iter(full_cand_dict["state_chain_seqs"][s0].keys()))
    tampered_chains = copy.deepcopy(full_cand_dict["state_chain_seqs"])
    tampered_chains[s0][c0] = "G" * len(tampered_chains[s0][c0])
    recomputed_wrong = DiscreteCandidate(
        version=1,
        var_seqs=full_cand_dict["var_seqs"],
        state_chain_seqs=tampered_chains,
        ligand_digests=full_cand_dict["ligand_digests"],
        alphabet_digest=full_cand_dict["alphabet_digest"],
    )
    wrong_chain_json = tmp_path / "wrong_chain.json"
    wrong_chain_json.write_text(json.dumps(storage.candidate_to_dict(recomputed_wrong)), encoding="utf-8")
    with pytest.raises(HallucinationLabError) as ei_wc:
        api.check(
            Request(operation="check", inputs={"target_operation": "score", "config_path": str(cfg_toml), "candidate_path": str(wrong_chain_json)}),
            extensions=ext,
            adapter=adapter,
        )
    assert ei_wc.value.diagnostic.code == ErrorCode.CONTRACT

    # 3g. Stage ordering: candidate CONFIG beats prepare_problem CONTRACT; prepare_problem CONTRACT beats seq_digest INTEGRITY
    import hallucination_lab.core.inputs as core_inputs_mod

    def _fail_prepare(_spec: Any) -> Any:
        raise HallucinationLabError(
            contracts.Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="input_prepare",
                field="problem.states",
                impact="Simulated prepare_problem failure.",
                message="Simulated prepare_problem failure.",
            )
        )

    monkeypatch.setattr(core_inputs_mod, "prepare_problem", _fail_prepare)
    with pytest.raises(HallucinationLabError) as ei_ord1:
        api.check(
            Request(operation="check", inputs={"target_operation": "score", "config_path": str(cfg_toml), "candidate_path": str(partial_json)}),
            extensions=ext,
            adapter=adapter,
        )
    assert ei_ord1.value.diagnostic.code == ErrorCode.CONFIG
    with pytest.raises(HallucinationLabError) as ei_ord2:
        api.check(
            Request(operation="check", inputs={"target_operation": "score", "config_path": str(cfg_toml), "candidate_path": str(bad_dig_json)}),
            extensions=ext,
            adapter=adapter,
        )
    assert ei_ord2.value.diagnostic.code == ErrorCode.CONTRACT

    # 3h. Zero-variable no-candidate scoring preserved!
    monkeypatch.undo()
    cfg_zero = copy.deepcopy(cfg)
    cfg_zero["problem"]["design_vars"] = {}
    cfg_zero["problem"].pop("init_sequences", None)
    cfg_zero["problem"]["states"][0]["design_bindings"] = []
    cfg_zero["problem"]["states"][0]["chains"][0]["sequence"] = "ACDEFGHIKL"
    cfg_zero["problem"]["states"][0]["chains"][0].pop("length", None)
    cfg_zero["problem"]["states"][0]["chains"][0].pop("fixed_residues", None)
    sc_zero = api.score(
        Request(operation="score", inputs={}, config=cfg_zero),
        extensions=ext,
        adapter=adapter,
    )
    assert sc_zero.request_status == RequestStatus.DONE
    assert sc_zero.payload["candidate"]["var_seqs"] == {}


# ---------------------------------------------------------------------------
# 4. B3 — Unified Integrity Wiring: terminal stop() parity & parent opt_steps
# ---------------------------------------------------------------------------

def test_v8_b3_terminal_stop_integrity_and_parent_opt_steps_strict(tmp_path: Path) -> None:
    """Verify terminal stop matches status/check(stop) read-only, and resume rejects corrupt parent opt_steps."""
    cfg = make_compact_single_state_config(total_steps=3, root_seed=23)
    ext = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))
    adapter = LoadedParamsShapedCpuAdapter()

    # 4a. Completed run: untampered stop() is read-only DONE/COMPLETED; tampered final score -> INTEGRITY everywhere
    run_ok = tmp_path / "run_completed"
    rec = api.run(
        Request(operation="run", inputs={"output_dir": str(run_ok)}, config=cfg),
        extensions=ext,
        adapter=adapter,
    )
    assert rec.run_status == RunStatus.COMPLETED
    before_hashes = _dir_tree_hashes(run_ok)
    stop_ok = api.stop(Request(operation="stop", inputs={"run_dir": str(run_ok)}))
    assert stop_ok.request_status == RequestStatus.DONE
    assert stop_ok.run_status == RunStatus.COMPLETED
    assert stop_ok.payload["already_terminal"] is True
    assert _dir_tree_hashes(run_ok) == before_hashes, "Terminal stop mutated completed run directory!"

    tampered = tmp_path / "run_tampered_final"
    shutil.copytree(run_ok, tampered)
    cur_doc = json.loads((tampered / "current.json").read_text(encoding="utf-8"))
    man_path = tampered / cur_doc["manifest_relpath"]
    man_doc = json.loads(man_path.read_text(encoding="utf-8"))
    man_doc["final_result"]["candidate_eval"]["eval_score"] = -12345.0
    man_bytes = (json.dumps(man_doc, sort_keys=True, indent=2) + "\n").encode("utf-8")
    man_path.write_bytes(man_bytes)
    cur_doc["manifest_sha256"] = hashlib.sha256(man_bytes).hexdigest()
    (tampered / "current.json").write_text(json.dumps(cur_doc, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    tampered_before = _dir_tree_hashes(tampered)

    for op_call in (
        lambda: api.status(Request(operation="status", inputs={"run_dir": str(tampered)})),
        lambda: api.check(Request(operation="check", inputs={"target_operation": "stop", "run_dir": str(tampered)})),
        lambda: api.stop(Request(operation="stop", inputs={"run_dir": str(tampered)})),
    ):
        with pytest.raises(HallucinationLabError) as ei:
            op_call()
        assert ei.value.diagnostic.code == ErrorCode.INTEGRITY
    assert _dir_tree_hashes(tampered) == tampered_before, "Failed terminal stop mutated directory!"

    # 4b. Parent run with confirmed snapshot at step >= 1: corrupt opt_steps/step_000000.json commit_seq=5
    parent_dir = tmp_path / "parent_with_snap"
    # Trigger checkpoint after commit 1 (so step_index >= 1 and opt_steps/step_000000.json is in snapshot!)
    orig_write_opt = storage.JobStore.write_opt_step

    def _trigger_cp_after_first_opt(self: storage.JobStore, source_step: int, payload: Mapping[str, Any]) -> dict[str, Any]:
        entry = orig_write_opt(self, source_step, payload)
        if source_step == 0 and self.run_dir == parent_dir.resolve():
            # Enqueue checkpoint/stop via direct control file before poll_control runs
            pass
        return entry

    # Simpler deterministic trigger: run to step 1 by intercepting poll_control on step_index == 1
    orig_poll = runtime.RuntimeLoopHooks.poll_control
    triggered = {"done": False}

    def _poll_trigger(self: runtime.RuntimeLoopHooks, loop_state: Any) -> str:
        if not triggered["done"] and loop_state.step_index == 1 and self.store.run_dir == parent_dir.resolve():
            triggered["done"] = True
            api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(parent_dir)}))
            api.stop(Request(operation="stop", inputs={"run_dir": str(parent_dir)}))
        return orig_poll(self, loop_state)

    runtime.RuntimeLoopHooks.poll_control = _poll_trigger  # type: ignore[method-assign]
    try:
        res_p = api.run(
            Request(operation="run", inputs={"output_dir": str(parent_dir)}, config=cfg),
            extensions=ext,
            adapter=adapter,
        )
    finally:
        runtime.RuntimeLoopHooks.poll_control = orig_poll  # type: ignore[method-assign]
    assert res_p.run_status == RunStatus.STOPPED
    st_p = api.status(Request(operation="status", inputs={"run_dir": str(parent_dir)}))
    snap_info = st_p.payload["snapshots"][0]
    snap_id = snap_info["snapshot_id"]
    assert snap_info["step_index"] == 1

    # Positive control: clean resume succeeds
    child_ok = tmp_path / "child_ok"
    rec_res = api.resume(
        Request(operation="resume", inputs={"run_dir": str(parent_dir), "snapshot_id": snap_id, "output_dir": str(child_ok)}),
        extensions=ext,
        adapter=adapter,
    )
    assert rec_res.run_status == RunStatus.COMPLETED

    # Negative: tamper opt_steps/step_000000.json commit_seq=5 with recomputed snapshot & manifest hashes!
    bad_parent = tmp_path / "parent_bad_opt_commit_seq"
    shutil.copytree(parent_dir, bad_parent)
    p_cur = json.loads((bad_parent / "current.json").read_text(encoding="utf-8"))
    p_man_path = bad_parent / p_cur["manifest_relpath"]
    p_man = json.loads(p_man_path.read_text(encoding="utf-8"))
    opt0_rel = p_man["artifacts"]["opt_steps"][0]["relpath"]
    opt0_path = bad_parent / opt0_rel
    opt0_doc = json.loads(opt0_path.read_text(encoding="utf-8"))
    opt0_doc["commit_seq"] = 5
    opt0_bytes = (json.dumps(opt0_doc, sort_keys=True, indent=2) + "\n").encode("utf-8")
    opt0_path.write_bytes(opt0_bytes)
    opt0_sha = hashlib.sha256(opt0_bytes).hexdigest()
    p_man["artifacts"]["opt_steps"][0]["sha256"] = opt0_sha

    # Also update snapshot.json file_hashes + integrity_digest so ONLY schema/commit_seq fails (proving B3b!)
    snap_entry = p_man["artifacts"]["snapshots"][0]
    snap_json_path = bad_parent / snap_entry["manifest_relpath"]
    snap_doc = json.loads(snap_json_path.read_text(encoding="utf-8"))
    if opt0_rel in snap_doc.get("file_hashes", {}):
        snap_doc["file_hashes"][opt0_rel] = opt0_sha
        dig_payload = {k: v for k, v in snap_doc.items() if k != "integrity_digest"}
        snap_doc["integrity_digest"] = contracts.sha256_canonical_json(dig_payload)
        snap_bytes = (json.dumps(snap_doc, sort_keys=True, indent=2) + "\n").encode("utf-8")
        snap_json_path.write_bytes(snap_bytes)
        snap_entry["manifest_sha256"] = hashlib.sha256(snap_bytes).hexdigest()
        snap_entry["integrity_digest"] = snap_doc["integrity_digest"]

    p_man_bytes = (json.dumps(p_man, sort_keys=True, indent=2) + "\n").encode("utf-8")
    p_man_path.write_bytes(p_man_bytes)
    p_cur["manifest_sha256"] = hashlib.sha256(p_man_bytes).hexdigest()
    (bad_parent / "current.json").write_text(json.dumps(p_cur, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    bad_parent_before = _dir_tree_hashes(bad_parent)

    # Pre-create existing destination to prove INTEGRITY beats DESTINATION and leaves parent/dest untouched!
    existing_dest = tmp_path / "existing_dest_dir"
    existing_dest.mkdir()
    fresh_dest = tmp_path / "fresh_dest_never_created"

    for dest in (existing_dest, fresh_dest):
        with pytest.raises(HallucinationLabError) as ei_rchk:
            api.check(
                Request(
                    operation="check",
                    inputs={"target_operation": "resume", "run_dir": str(bad_parent), "snapshot_id": snap_id, "output_dir": str(dest)},
                ),
                extensions=ext,
                adapter=adapter,
            )
        assert ei_rchk.value.diagnostic.code == ErrorCode.INTEGRITY

        with pytest.raises(HallucinationLabError) as ei_res:
            api.resume(
                Request(
                    operation="resume",
                    inputs={"run_dir": str(bad_parent), "snapshot_id": snap_id, "output_dir": str(dest)},
                ),
                extensions=ext,
                adapter=adapter,
            )
        assert ei_res.value.diagnostic.code == ErrorCode.INTEGRITY

    assert not fresh_dest.exists(), "Failed resume created destination directory!"
    assert _dir_tree_hashes(bad_parent) == bad_parent_before, "Failed resume mutated parent directory!"


# ---------------------------------------------------------------------------
# 5. B4 — Static schedule_spec.json Binding & Explicit Type Conversion Hygiene
# ---------------------------------------------------------------------------

def test_v8_b4_static_schedule_binding_and_explicit_type_conversions(tmp_path: Path) -> None:
    """Verify planned_total_steps + schedule_spec_digest in schedule_spec.json and zero silent coercions."""
    cfg = make_compact_single_state_config(total_steps=2, root_seed=31)
    ext = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))
    adapter = LoadedParamsShapedCpuAdapter()

    # 5a. Static schedule_spec.json binds planned_total_steps & schedule_spec_digest matching effective["schedule"]
    run_dir = tmp_path / "run_sched_static"
    rec = api.run(
        Request(operation="run", inputs={"output_dir": str(run_dir)}, config=cfg),
        extensions=ext,
        adapter=adapter,
    )
    assert rec.run_status == RunStatus.COMPLETED
    sched_doc = json.loads((run_dir / "config" / "schedule_spec.json").read_text(encoding="utf-8"))
    rcfg_doc = json.loads((run_dir / "config" / "resolved_config.json").read_text(encoding="utf-8"))
    assert sched_doc["planned_total_steps"] == 2
    assert isinstance(sched_doc["schedule_spec_digest"], str) and len(sched_doc["schedule_spec_digest"]) == 64
    stripped = {k: v for k, v in sched_doc.items() if k not in contracts.SCHEDULE_SPEC_METADATA_KEYS}
    assert contracts.canonical_typed_json_equal(stripped, rcfg_doc["effective"]["schedule"])

    # 5b. File-loaded init_vars_path: bool .npz, mixed [true, 0.0] .json, duplicate-key .json all rejected at CONFIG!
    vid = next(iter(cfg["problem"]["design_vars"].keys()))
    vlen = int(cfg["problem"]["design_vars"][vid])
    bool_npz = tmp_path / "bool_init.npz"
    storage.save_arrays_npz_atomic(bool_npz, {vid: np.ones((vlen, 20), dtype=np.bool_)})
    cfg_bn = copy.deepcopy(cfg)
    cfg_bn["problem"]["init_mode"] = "explicit"
    cfg_bn["problem"]["init_vars_path"] = str(bool_npz)
    with pytest.raises(HallucinationLabError) as ei_bn:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=cfg_bn), extensions=ext, adapter=adapter)
    assert ei_bn.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_bn.value.diagnostic.phase == "config.inputs"

    mixed_json = tmp_path / "mixed_bool_init.json"
    mixed_rows = [[True] + [0.0] * 19] + [[0.0] * 20 for _ in range(vlen - 1)]
    mixed_json.write_text(json.dumps({vid: mixed_rows}), encoding="utf-8")
    cfg_mj = copy.deepcopy(cfg)
    cfg_mj["problem"]["init_mode"] = "explicit"
    cfg_mj["problem"]["init_vars_path"] = str(mixed_json)
    with pytest.raises(HallucinationLabError) as ei_mj:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=cfg_mj), extensions=ext, adapter=adapter)
    assert ei_mj.value.diagnostic.code == ErrorCode.CONFIG

    dup_init_json = tmp_path / "dup_init.json"
    row_str = json.dumps([[0.0] * 20 for _ in range(vlen)])
    dup_init_json.write_text(f'{{"{vid}": {row_str}, "{vid}": {row_str}}}', encoding="utf-8")
    cfg_dj = copy.deepcopy(cfg)
    cfg_dj["problem"]["init_mode"] = "explicit"
    cfg_dj["problem"]["init_vars_path"] = str(dup_init_json)
    with pytest.raises(HallucinationLabError) as ei_dj:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=cfg_dj), extensions=ext, adapter=adapter)
    assert ei_dj.value.diagnostic.code == ErrorCode.CONFIG

    # Positive: valid BF16 NPZ init_vars_path still passes cleanly
    bf_npz = tmp_path / "valid_bf16_init.npz"
    storage.save_arrays_npz_atomic(bf_npz, {vid: np.zeros((vlen, 20), dtype=ml_dtypes.bfloat16)})
    cfg_bf = copy.deepcopy(cfg)
    cfg_bf["problem"]["init_mode"] = "explicit"
    cfg_bf["problem"]["init_vars_path"] = str(bf_npz)
    chk_bf = api.check(Request(operation="check", inputs={"target_operation": "run"}, config=cfg_bf), extensions=ext, adapter=adapter)
    assert chk_bf.payload["ok"] is True

    # 5c. File-loaded reference_structures coordinates_path: bool coords, str ["false"] atom_mask rejected at CONFIG!
    bad_ref_json = tmp_path / "bad_ref_mask.json"
    bad_ref_json.write_text(
        json.dumps({"coordinates": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], "atom_mask": ["false", "true"]}),
        encoding="utf-8",
    )
    cfg_ref = copy.deepcopy(cfg)
    cfg_ref["problem"]["states"][0]["reference_structures"] = {
        "ref0": {"coordinates_path": str(bad_ref_json)}
    }
    with pytest.raises(HallucinationLabError) as ei_rm:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=cfg_ref), extensions=ext, adapter=adapter)
    assert ei_rm.value.diagnostic.code == ErrorCode.CONFIG

    bad_ref_npz = tmp_path / "bad_ref_bool_coords.npz"
    storage.save_arrays_npz_atomic(
        bad_ref_npz,
        {"coordinates": np.ones((2, 3), dtype=np.bool_), "atom_mask": np.ones((2,), dtype=np.bool_)},
    )
    cfg_ref_np = copy.deepcopy(cfg)
    cfg_ref_np["problem"]["states"][0]["reference_structures"] = {
        "ref0": {"coordinates_path": str(bad_ref_npz)}
    }
    with pytest.raises(HallucinationLabError) as ei_rc:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=cfg_ref_np), extensions=ext, adapter=adapter)
    assert ei_rc.value.diagnostic.code == ErrorCode.CONFIG

    # 5d. Direct _coerce_aa_bias / _coerce_allowed_aa_mask reject bool/int/str silent coercions
    for bad_bias in ([[True] * 20], [[True] + [0.0] * 19], [["1.0"] * 20], np.ones((4, 20), dtype=np.bool_)):
        with pytest.raises(HallucinationLabError) as ei_b:
            api._coerce_aa_bias(bad_bias, param_dtype_name="float32")
        assert ei_b.value.diagnostic.code == ErrorCode.CONFIG
    for bad_mask in ({"binder": [["false"] * 20]}, {"binder": [[1] * 20]}, {"binder": np.ones((4, 20), dtype=np.int32)}):
        with pytest.raises(HallucinationLabError) as ei_m:
            api._coerce_allowed_aa_mask(bad_mask)
        assert ei_m.value.diagnostic.code == ErrorCode.CONFIG

    good_bias = api._coerce_aa_bias({"binder": [[0.5] * 20]}, param_dtype_name="float64")
    assert good_bias["binder"].dtype == np.float64
    good_mask = api._coerce_allowed_aa_mask({"binder": [[True] * 20]})
    assert good_mask["binder"].dtype == np.bool_


# ---------------------------------------------------------------------------
# 6. B5 — Deterministic Abnormal-Terminal Staged-Index Reconciliation
# ---------------------------------------------------------------------------

def test_v8_b5_deterministic_abnormal_terminal_staged_reconciliation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deterministically inject post-commit opt_step I/O error and pre-confirm signal; verify clean terminal state."""
    cfg = make_compact_single_state_config(total_steps=2, root_seed=37)
    ext = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))
    adapter = LoadedParamsShapedCpuAdapter()

    # 6a. Case 1: write_commit succeeds for commit 1, then write_opt_step raises OSError
    dir_io = tmp_path / "run_b5_opt_io_fail"
    orig_write_opt = storage.JobStore.write_opt_step
    orig_publish = storage.JobStore.publish_revision
    prior_rev_snapshot: dict[str, bytes] = {}

    def _capture_prior_rev(self: storage.JobStore, *args: Any, **kwargs: Any) -> tuple[int, str]:
        res = orig_publish(self, *args, **kwargs)
        if self.run_dir == dir_io.resolve() and res[0] == 2:
            r2 = self.run_dir / "revisions" / "manifest_r000002.json"
            prior_rev_snapshot["r2"] = r2.read_bytes()
        return res

    def _fail_opt_io(self: storage.JobStore, source_step: int, payload: Mapping[str, Any]) -> dict[str, Any]:
        if self.run_dir == dir_io.resolve() and source_step == 0:
            raise OSError("Deterministic write_opt_step I/O failure")
        return orig_write_opt(self, source_step, payload)

    monkeypatch.setattr(storage.JobStore, "publish_revision", _capture_prior_rev)
    monkeypatch.setattr(storage.JobStore, "write_opt_step", _fail_opt_io)
    with pytest.raises(HallucinationLabError) as ei_io:
        api.run(Request(operation="run", inputs={"output_dir": str(dir_io)}, config=cfg), extensions=ext, adapter=adapter)
    monkeypatch.undo()

    assert ei_io.value.diagnostic.related_ids.get("committed_run_status") == "FAILED"
    assert (dir_io / "commits" / "commit_000001.json").is_file(), "Orphan commit file must NOT be deleted!"
    assert (dir_io / "revisions" / "manifest_r000002.json").read_bytes() == prior_rev_snapshot["r2"], "Prior revision mutated!"
    st_io = api.status(Request(operation="status", inputs={"run_dir": str(dir_io)}))
    assert st_io.run_status == RunStatus.FAILED
    assert st_io.payload["num_commits"] == 1
    assert st_io.payload["num_opt_steps"] == 0
    assert st_io.payload["latest_commit_seq"] == 0
    loaded_io = storage.load_run_state(dir_io, verify_artifacts=True)
    assert loaded_io.run_status == RunStatus.FAILED

    # 6b. Case 2: write_opt_step succeeds (staging both commit 1 & opt_step 0), THEN signal fires before confirm!
    dir_sig = tmp_path / "run_b5_post_opt_signal"
    prior_sig_snapshot: dict[str, bytes] = {}

    def _capture_prior_sig(self: storage.JobStore, *args: Any, **kwargs: Any) -> tuple[int, str]:
        res = orig_publish(self, *args, **kwargs)
        if self.run_dir == dir_sig.resolve() and res[0] == 2:
            r2 = self.run_dir / "revisions" / "manifest_r000002.json"
            prior_sig_snapshot["r2"] = r2.read_bytes()
        return res

    def _signal_after_opt(self: storage.JobStore, source_step: int, payload: Mapping[str, Any]) -> dict[str, Any]:
        entry = orig_write_opt(self, source_step, payload)
        if self.run_dir == dir_sig.resolve() and source_step == 0:
            raise runtime._SignalInterrupted(signal.SIGTERM)
        return entry

    monkeypatch.setattr(storage.JobStore, "publish_revision", _capture_prior_sig)
    monkeypatch.setattr(storage.JobStore, "write_opt_step", _signal_after_opt)
    with pytest.raises(HallucinationLabError) as ei_sig:
        api.run(Request(operation="run", inputs={"output_dir": str(dir_sig)}, config=cfg), extensions=ext, adapter=adapter)
    monkeypatch.undo()

    assert ei_sig.value.diagnostic.related_ids.get("committed_run_status") == "INTERRUPTED"
    assert (dir_sig / "commits" / "commit_000001.json").is_file(), "Orphan commit must NOT be deleted!"
    assert (dir_sig / "opt_steps" / "step_000000.json").is_file(), "Orphan opt_step must NOT be deleted!"
    assert (dir_sig / "revisions" / "manifest_r000002.json").read_bytes() == prior_sig_snapshot["r2"], "Prior revision mutated!"
    st_sig = api.status(Request(operation="status", inputs={"run_dir": str(dir_sig)}))
    assert st_sig.run_status == RunStatus.INTERRUPTED
    assert st_sig.payload["num_commits"] == 1
    assert st_sig.payload["num_opt_steps"] == 0
    assert st_sig.payload["latest_commit_seq"] == 0
    loaded_sig = storage.load_run_state(dir_sig, verify_artifacts=True)
    assert loaded_sig.run_status == RunStatus.INTERRUPTED

    # 6c. Case 3: Genuine I/O failure during abnormal terminal publish stays honestly unconfirmed (no fake FAILED!)
    dir_double = tmp_path / "run_b5_real_publish_io_fail"

    def _fail_opt_and_terminal_publish(self: storage.JobStore, *args: Any, **kwargs: Any) -> tuple[int, str]:
        if self.run_dir == dir_double.resolve() and kwargs.get("run_status") == RunStatus.FAILED:
            raise OSError("Simulated real disk failure on abnormal terminal publish")
        return orig_publish(self, *args, **kwargs)

    def _fail_opt_double(self: storage.JobStore, source_step: int, payload: Mapping[str, Any]) -> dict[str, Any]:
        if self.run_dir == dir_double.resolve() and source_step == 0:
            raise OSError("Initial opt_step I/O failure")
        return orig_write_opt(self, source_step, payload)

    monkeypatch.setattr(storage.JobStore, "publish_revision", _fail_opt_and_terminal_publish)
    monkeypatch.setattr(storage.JobStore, "write_opt_step", _fail_opt_double)
    with pytest.raises(HallucinationLabError) as ei_dbl:
        api.run(Request(operation="run", inputs={"output_dir": str(dir_double)}, config=cfg), extensions=ext, adapter=adapter)
    monkeypatch.undo()

    # Must honestly report last confirmed on-disk RUNNING (NOT fabricated FAILED!)
    assert ei_dbl.value.diagnostic.related_ids.get("committed_run_status") == "RUNNING"
    st_dbl = storage.load_run_state(dir_double, verify_artifacts=True)
    assert st_dbl.run_status == RunStatus.RUNNING


# ---------------------------------------------------------------------------
# 7. B6 (Injected Adapter Policy) & B7 (Stop/Control Reason Allowlist Parity)
# ---------------------------------------------------------------------------

def test_v8_b6_injected_adapter_precision_policy_and_b7_stop_reason_allowlists(tmp_path: Path) -> None:
    """Verify injected adapter policy checked across check/score/run/resume (0 forwards in check) and allowlists."""
    cfg = make_compact_single_state_config(total_steps=2, root_seed=41)
    ext = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))

    class _CountingAdapter(LoadedParamsShapedCpuAdapter):
        def __init__(self, *, precision_policy: PrecisionPolicy) -> None:
            super().__init__(precision_policy=precision_policy)
            self.forward_calls = 0

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            self.forward_calls += 1
            return super().forward(*args, **kwargs)

    mismatched = _CountingAdapter(precision_policy=PrecisionPolicy.native_af3())
    matching = _CountingAdapter(precision_policy=PrecisionPolicy.fp32_verification())

    # 7a. check(run), run, check(score), score all reject mismatched injected adapter with CONTRACT (0 forwards!)
    with pytest.raises(HallucinationLabError) as ei_cr:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=cfg), extensions=ext, adapter=mismatched)
    assert ei_cr.value.diagnostic.code == ErrorCode.CONTRACT
    assert ei_cr.value.diagnostic.field == "adapter.precision_policy"
    assert mismatched.forward_calls == 0

    with pytest.raises(HallucinationLabError) as ei_r:
        api.run(
            Request(operation="run", inputs={"output_dir": str(tmp_path / "never_created_run")}, config=cfg),
            extensions=ext,
            adapter=mismatched,
        )
    assert ei_r.value.diagnostic.code == ErrorCode.CONTRACT
    assert ei_r.value.diagnostic.field == "adapter.precision_policy"
    assert mismatched.forward_calls == 0
    assert not (tmp_path / "never_created_run").exists()

    vid = next(iter(cfg["problem"]["design_vars"].keys()))
    vlen = int(cfg["problem"]["design_vars"][vid])
    cand_in = {"var_seqs": {vid: "A" * vlen}}
    for fn in (
        lambda: api.check(
            Request(operation="check", inputs={"target_operation": "score", "candidate": cand_in}, config=cfg),
            extensions=ext,
            adapter=mismatched,
        ),
        lambda: api.score(
            Request(operation="score", inputs={"candidate": cand_in}, config=cfg),
            extensions=ext,
            adapter=mismatched,
        ),
    ):
        with pytest.raises(HallucinationLabError) as ei_sc:
            fn()
        assert ei_sc.value.diagnostic.code == ErrorCode.CONTRACT
        assert ei_sc.value.diagnostic.field == "adapter.precision_policy"
        assert mismatched.forward_calls == 0

    # Matching adapter passes check(run) with 0 forwards!
    ok_chk = api.check(Request(operation="check", inputs={"target_operation": "run"}, config=cfg), extensions=ext, adapter=matching)
    assert ok_chk.payload["ok"] is True
    assert matching.forward_calls == 0

    # 7b. B7: Runtime stop_reason and control request reason constants preserved in status & check(status)!
    # Case 1: stop + checkpoint requested before commit 0 -> stop_requested_before_first_commit + no_confirmed_commit_before_stop
    dir_early = tmp_path / "run_stop_before_commit0"

    def _early_cp_and_stop(_rid: str, rdir: Path) -> None:
        api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir)}))
        api.stop(Request(operation="stop", inputs={"run_dir": str(rdir)}))

    rec_early = api.run(
        Request(operation="run", inputs={"output_dir": str(dir_early)}, config=cfg),
        extensions=ext,
        adapter=matching,
        on_run_started=_early_cp_and_stop,
    )
    assert rec_early.run_status == RunStatus.STOPPED
    st_early = api.status(Request(operation="status", inputs={"run_dir": str(dir_early)}))
    assert st_early.payload["stop_reason"] == "stop_requested_before_first_commit"
    cp_reasons = [r.get("reason") for r in st_early.payload["control_requests"] if r.get("kind") == "checkpoint"]
    assert "no_confirmed_commit_before_stop" in cp_reasons

    # Case 2: run_stopped_before_checkpoint preserved via check(status) / status & untrusted string still sanitized
    assert "run_stopped_before_checkpoint" in api._ALLOWED_CONTROL_REASON_CODES
    fake_loaded_manifest = {
        "stop_reason": "UNTRUSTED_SECRET_STOP_REASON_99",
        "control_requests": [
            {"request_id": "ctl_1", "kind": "checkpoint", "status": "REJECTED", "reason": "run_stopped_before_checkpoint"},
            {"request_id": "ctl_2", "kind": "checkpoint", "status": "REJECTED", "reason": "UNTRUSTED_SECRET_CTRL_99"},
        ],
    }
    safe_reqs = api._sanitize_control_requests_for_status(fake_loaded_manifest["control_requests"])
    assert safe_reqs[0]["reason"] == "run_stopped_before_checkpoint"
    assert safe_reqs[1]["reason"] == "settled"
    assert "UNTRUSTED_SECRET_CTRL_99" not in json.dumps(safe_reqs)

    # Also check check(resume) & resume with mismatched injected adapter
    dir_snap = tmp_path / "run_for_resume_adapter_check"
    orig_poll = runtime.RuntimeLoopHooks.poll_control
    trig = {"done": False}

    def _poll_snap(self: runtime.RuntimeLoopHooks, loop_state: Any) -> str:
        if not trig["done"] and loop_state.step_index == 0 and self.store.run_dir == dir_snap.resolve():
            trig["done"] = True
            api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(dir_snap)}))
            api.stop(Request(operation="stop", inputs={"run_dir": str(dir_snap)}))
        return orig_poll(self, loop_state)

    runtime.RuntimeLoopHooks.poll_control = _poll_snap  # type: ignore[method-assign]
    try:
        api.run(Request(operation="run", inputs={"output_dir": str(dir_snap)}, config=cfg), extensions=ext, adapter=matching)
    finally:
        runtime.RuntimeLoopHooks.poll_control = orig_poll  # type: ignore[method-assign]
    snap_id = api.status(Request(operation="status", inputs={"run_dir": str(dir_snap)})).payload["snapshots"][0]["snapshot_id"]

    with pytest.raises(HallucinationLabError) as ei_res_ad:
        api.check(
            Request(
                operation="check",
                inputs={"target_operation": "resume", "run_dir": str(dir_snap), "snapshot_id": snap_id, "output_dir": str(tmp_path / "res_ad_out")},
            ),
            extensions=ext,
            adapter=mismatched,
        )
    assert ei_res_ad.value.diagnostic.code == ErrorCode.CONTRACT
    assert ei_res_ad.value.diagnostic.field == "adapter.precision_policy"
    assert mismatched.forward_calls == 0
