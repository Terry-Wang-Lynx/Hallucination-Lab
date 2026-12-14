"""M4 v9 unit tests: api.py + runtime.py contract repairs.

Self-contained CPU-only test suite (zero GPU, zero sleeps/timing flakiness) covering:
1. M1 §1 DAG, zero eager heavy imports, zero subprocesses on import, and safe diagnostic fields.
2. Shared candidate contract parity (`DiscreteCandidate` object vs mapping),
   strict non-bool int `version`, strict alphabetical 5-field multi-error ordering, and positive controls.
3. Clean-subprocess batch locator probe:
   - Rejects in-memory ad-hoc aliases (`m.ad_hoc_alias = m.make_pure_hard_loss`), in-memory symbol
     replacement (`m.make_pure_hard_loss = local_fn`), `spec_from_file_location` aliases, `__main__`,
     spec-less modules, and probe failures/timeouts with zero raw output leaks.
   - Accepts real local extensions, persistent re-export aliases (`__name__ != attr_leaf`),
     module-level closures, `functools.partial`, PEP 420 namespace parents, stdout-noisy imports,
     and explicit `PYTHONPATH` subprocesses.
   - Verifies single batched subprocess per request, zero cross-request LRU caching, and verbatim
     caller environment inheritance (no forced CPU override in production probe).
4. Strict typed compatibility scalars & snapshot indices in `runtime.py`,
   strict resolved_config reconstruction, and strict manifest bool/int validation in `status`/`check`
   (never coercing `"false"` -> `True` or `True` -> `1`).
5. Frozen shared `api.collect_request_usage_errors` across all 8 operations, unknown
   input lexical ordering, non-applicable `overrides` sentinel redaction, and CLI Stage 1 parity.
6. `runtime.py` honest `INTEGRITY` propagation when confirmed disk history
   is corrupted before terminal `COMPLETED` publish or snapshot confirmation.
7. Post-`prepare_problem` actual `prepared.init_vars` finiteness guard
   (including float32/bfloat16 Gaussian tail overflow) + file-loaded `init_vars_path` (`param_dtype`)
   + `init_sequences` unknown-key check, all rejected BEFORE weights load and destination creation.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import types
from typing import Any

import ml_dtypes
import numpy as np
import pytest

import hallucination_lab.api as api
import hallucination_lab.cli as cli
import hallucination_lab.config as config
import hallucination_lab.contracts as contracts
import hallucination_lab.runtime as runtime
import hallucination_lab.storage as storage
from hallucination_lab.contracts import (
    Diagnostic,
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
)
from tests.m4_fixtures.adapter import LoadedParamsShapedCpuAdapter
from tests.m4_fixtures.configs import (
    make_compact_single_state_config,
    make_zero_var_score_config,
    precision_dict,
    write_toml_config,
)

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
TESTS_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC_PARENT = Path(__file__).resolve().parents[2]
PURE_HARD_LOSS_REF = "tests.m4_fixtures.extensions:make_pure_hard_loss"
OBS_MOMENTUM_REF = "tests.m4_fixtures.extensions:make_obs_momentum_optimizer"
EXAMPLE_LOSS_REF = "examples.m4_custom_extensions:build_contact_loss"
EXAMPLE_OPT_REF = "examples.m4_custom_extensions:build_clipped_rmsprop"


def _assert_done(rec: Any) -> None:
    assert rec.request_status == RequestStatus.DONE and rec.error is None


def _run_cli_inproc(
    argv: list[str],
    *,
    capsys: pytest.CaptureFixture[str],
) -> tuple[int, dict[str, Any]]:
    rc = cli.main(argv)
    captured = capsys.readouterr()
    if rc == 0:
        assert captured.out.strip()
        return rc, json.loads(captured.out)
    assert captured.out == ""
    assert captured.err.strip()
    return rc, json.loads(captured.err)


def _run_and_take_snapshot(
    run_dir: Path,
    *,
    total_steps: int = 3,
    root_seed: int = 17,
    loss_ref: str = PURE_HARD_LOSS_REF,
) -> tuple[dict[str, Any], str]:
    cfg = make_compact_single_state_config(total_steps=total_steps, root_seed=root_seed)
    orig_poll = runtime.RuntimeLoopHooks.poll_control
    trig = {"done": False}

    def _poll_snap(self: runtime.RuntimeLoopHooks, loop_state: Any) -> str:
        if not trig["done"] and loop_state.step_index == 0 and self.store.run_dir == run_dir.resolve():
            trig["done"] = True
            api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(run_dir)}))
            api.stop(Request(operation="stop", inputs={"run_dir": str(run_dir)}))
        return orig_poll(self, loop_state)

    runtime.RuntimeLoopHooks.poll_control = _poll_snap  # type: ignore[method-assign]
    try:
        api.run(
            Request(operation="run", inputs={"output_dir": str(run_dir)}, config=cfg),
            extensions=ExtensionBindings(opt_loss=ExtensionRef(loss_ref)),
            adapter=LoadedParamsShapedCpuAdapter(),
        )
    finally:
        runtime.RuntimeLoopHooks.poll_control = orig_poll  # type: ignore[method-assign]
    st = api.status(Request(operation="status", inputs={"run_dir": str(run_dir)}))
    _assert_done(st)
    snap_id = st.payload["snapshots"][0]["snapshot_id"]
    return cfg, snap_id


def _resign_current_manifest(run_dir: Path, manifest: dict[str, Any]) -> None:
    cur_path = run_dir / "current.json"
    cur = json.loads(cur_path.read_text(encoding="utf-8"))
    man_path = run_dir / cur["manifest_relpath"]
    raw_bytes = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")
    man_path.write_bytes(raw_bytes)
    cur["manifest_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    cur_path.write_text(json.dumps(cur, sort_keys=True, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. M1 §1 DAG, zero eager heavy imports, zero probe on import, safe fields
# ---------------------------------------------------------------------------


def test_v9_dag_zero_eager_imports_and_safe_fields() -> None:
    forbidden_top = {"numpy", "jax", "ml_dtypes", "alphafold3", "optax"}
    for fname in ("api.py", "runtime.py"):
        tree = ast.parse((SRC_ROOT / "hallucination_lab" / fname).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden_top, f"Eager top-level import {root} in {fname}"
                    if fname == "runtime.py":
                        assert not alias.name.startswith("hallucination_lab.config")
                        assert not alias.name.startswith("hallucination_lab.api")
                        assert not alias.name.startswith("hallucination_lab.cli")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden_top, f"Eager top-level import {root} in {fname}"
                if fname == "runtime.py":
                    assert not node.module.startswith("hallucination_lab.config")
                    assert not node.module.startswith("hallucination_lab.api")
                    assert not node.module.startswith("hallucination_lab.cli")

    # Fresh child process: import api + runtime must import zero heavy libs and spawn zero subprocesses
    probe = (
        "import json, subprocess, sys; "
        "calls = []; "
        "_orig = subprocess.run; "
        "subprocess.run = lambda *a, **k: (calls.append(a), _orig(*a, **k))[1]; "
        "import hallucination_lab.api, hallucination_lab.runtime; "
        "loaded = [m for m in ('jax', 'numpy', 'ml_dtypes', 'alphafold3', 'optax') if m in sys.modules]; "
        "print(json.dumps({'loaded': loaded, 'subprocs': len(calls)}))"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    data = json.loads(proc.stdout.strip())
    assert data == {"loaded": [], "subprocs": 0}

    # Safe field preservation for new v9 diagnostics
    for fld, phase in (
        ("resumable", "api.integrity"),
        ("problem.init_vars", "config.inputs"),
        ("problem.init_sequences", "config.merged"),
        ("inputs.candidate.alphabet_digest", "config.candidate"),
        ("inputs.candidate.version", "config.version"),
        ("snapshot.compatibility.schema_version", "runtime.resume.compatibility"),
        ("step_index", "runtime.resume"),
        ("commit_seq", "runtime.resume"),
    ):
        d = Diagnostic(code=ErrorCode.INTEGRITY, phase=phase, field=fld, message="invalid value")
        s = runtime.sanitize_public_diagnostic(
            d, source_trusted=True, field_projector=config.safe_schema_location
        )
        assert s.phase == phase, f"phase altered for {phase}: {s.phase}"
        assert s.field == fld, f"field altered for {fld}: {s.field}"


# ---------------------------------------------------------------------------
# 2. Shared candidate parity & lexical multi-error ordering
# ---------------------------------------------------------------------------


def test_v9_candidate_typed_object_and_mapping_version_parity() -> None:
    cfg = make_compact_single_state_config(total_steps=2, root_seed=17)
    ext = ExtensionBindings(eval_loss=ExtensionRef(PURE_HARD_LOSS_REF))
    adapter = LoadedParamsShapedCpuAdapter()

    score_rec = api.score(
        Request(operation="score", inputs={"candidate": {"var_seqs": {"v_core": "AAAA"}}}, config=cfg),
        extensions=ext,
        adapter=adapter,
    )
    _assert_done(score_rec)
    full_dict = api._thaw_api(score_rec.payload["candidate"])
    full_dict_ver = {**full_dict, "version": SCHEMA_VERSION}
    valid_obj = storage.candidate_from_dict(full_dict_ver)

    # Positive controls: typed DiscreteCandidate, full dict with version=1, full dict without version, pure var_seqs
    for cand_in in (
        valid_obj,
        full_dict_ver,
        {k: v for k, v in full_dict.items() if k != "version"},
        {"var_seqs": {"v_core": "AAAA"}},
    ):
        chk = api.check(
            Request(operation="check", inputs={"target_operation": "score", "candidate": cand_in}, config=cfg),
            extensions=ext,
            adapter=adapter,
        )
        _assert_done(chk)

    # Zero-var no-candidate positive control
    zcfg = make_zero_var_score_config()
    zrec = api.score(Request(operation="score", inputs={}, config=zcfg), extensions=ext, adapter=adapter)
    _assert_done(zrec)

    # Tampered version on BOTH DiscreteCandidate object and mapping must fail identically
    for bad_ver in (True, False, 1.0, "1", 2, None):
        tampered_obj = storage.candidate_from_dict(full_dict_ver)
        object.__setattr__(tampered_obj, "version", bad_ver)
        tampered_map = dict(full_dict)
        tampered_map["version"] = bad_ver

        for cand_bad in (tampered_obj, tampered_map):
            with pytest.raises(HallucinationLabError) as ei:
                api.check(
                    Request(
                        operation="check",
                        inputs={"target_operation": "score", "candidate": cand_bad},
                        config=cfg,
                    ),
                    extensions=ext,
                    adapter=adapter,
                )
            assert ei.value.diagnostic.code == ErrorCode.CONFIG
            assert ei.value.diagnostic.phase == "config.version"
            assert ei.value.diagnostic.field == "inputs.candidate.version"

            # Must ALSO beat a config.base error (M1 §5 version > config.base)
            bad_cfg = copy.deepcopy(cfg)
            bad_cfg["run"]["unknown_extra_key"] = 123
            with pytest.raises(HallucinationLabError) as ei2:
                api.check(
                    Request(
                        operation="check",
                        inputs={"target_operation": "score", "candidate": cand_bad},
                        config=bad_cfg,
                    ),
                    extensions=ext,
                    adapter=adapter,
                )
            assert ei2.value.diagnostic.code == ErrorCode.CONFIG
            assert ei2.value.diagnostic.phase == "config.version"
            assert ei2.value.diagnostic.field == "inputs.candidate.version"


def test_v9_candidate_full_record_lexical_multi_error_ordering() -> None:
    cfg = make_compact_single_state_config(total_steps=2, root_seed=17)
    ext = ExtensionBindings(eval_loss=ExtensionRef(PURE_HARD_LOSS_REF))
    adapter = LoadedParamsShapedCpuAdapter()

    score_rec = api.score(
        Request(operation="score", inputs={"candidate": {"var_seqs": {"v_core": "AAAA"}}}, config=cfg),
        extensions=ext,
        adapter=adapter,
    )
    good = api._thaw_api(score_rec.payload["candidate"])

    # 1) Raw full mapping with all 5 fields broken: fixing one-by-one must step lexically
    bad_map: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "alphabet_digest": 123,
        "ligand_digests": "bad",
        "seq_digest": 456,
        "state_chain_seqs": "bad",
        "var_seqs": "bad",
    }
    expected_order = [
        "alphabet_digest",
        "ligand_digests",
        "seq_digest",
        "state_chain_seqs",
        "var_seqs",
    ]
    for fld in expected_order:
        with pytest.raises(HallucinationLabError) as ei:
            api.check(
                Request(operation="check", inputs={"target_operation": "score", "candidate": bad_map}, config=cfg),
                extensions=ext,
                adapter=adapter,
            )
        assert ei.value.diagnostic.code == ErrorCode.CONFIG
        assert ei.value.diagnostic.phase == "config.candidate"
        assert ei.value.diagnostic.field == f"inputs.candidate.{fld}"
        bad_map[fld] = good[fld]
    assert api.check(
        Request(operation="check", inputs={"target_operation": "score", "candidate": bad_map}, config=cfg),
        extensions=ext,
        adapter=adapter,
    ).request_status == RequestStatus.DONE

    # 2) Post-init tampered DiscreteCandidate object must follow the EXACT same 5-field lexical order
    good_ver = {**good, "version": SCHEMA_VERSION}
    bad_obj = storage.candidate_from_dict(good_ver)
    object.__setattr__(bad_obj, "alphabet_digest", 123)
    object.__setattr__(bad_obj, "ligand_digests", "bad")
    object.__setattr__(bad_obj, "seq_digest", 456)
    object.__setattr__(bad_obj, "state_chain_seqs", "bad")
    object.__setattr__(bad_obj, "var_seqs", "bad")
    good_obj = storage.candidate_from_dict(good_ver)
    for fld in expected_order:
        with pytest.raises(HallucinationLabError) as ei:
            api.check(
                Request(operation="check", inputs={"target_operation": "score", "candidate": bad_obj}, config=cfg),
                extensions=ext,
                adapter=adapter,
            )
        assert ei.value.diagnostic.code == ErrorCode.CONFIG
        assert ei.value.diagnostic.phase == "config.candidate"
        assert ei.value.diagnostic.field == f"inputs.candidate.{fld}"
        object.__setattr__(bad_obj, fld, getattr(good_obj, fld))
    assert api.check(
        Request(operation="check", inputs={"target_operation": "score", "candidate": bad_obj}, config=cfg),
        extensions=ext,
        adapter=adapter,
    ).request_status == RequestStatus.DONE


# ---------------------------------------------------------------------------
# 3. Clean-subprocess batch locator probe
# ---------------------------------------------------------------------------


def test_v9_locator_probe_rejects_aliases_replacements_and_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = make_compact_single_state_config(total_steps=2, root_seed=17)
    adapter = LoadedParamsShapedCpuAdapter()

    # (a) Case 1: ad-hoc attribute alias attached to a real module
    ext_mod = importlib.import_module("tests.m4_fixtures.extensions")
    monkeypatch.setattr(ext_mod, "v9_ad_hoc_alias", ext_mod.make_pure_hard_loss, raising=False)
    alias_ref = ExtensionRef("tests.m4_fixtures.extensions:v9_ad_hoc_alias")

    chk = api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=cfg),
        extensions=ExtensionBindings(opt_loss=alias_ref),
        adapter=adapter,
    )
    _assert_done(chk)
    assert chk.payload["resumable"] is False
    assert chk.payload["extensions"]["opt_loss"]["locator"] is None

    # In-process run succeeds with resumable=False, locator=None; checkpoint rejected CONTRACT
    run_dir = tmp_path / "run_ad_hoc_alias"
    rec = api.run(
        Request(operation="run", inputs={"output_dir": str(run_dir)}, config=cfg),
        extensions=ExtensionBindings(opt_loss=alias_ref),
        adapter=adapter,
    )
    _assert_done(rec)
    st = api.status(Request(operation="status", inputs={"run_dir": str(run_dir)}))
    assert st.payload["resumable"] is False
    with pytest.raises(HallucinationLabError) as ei_cp:
        api.check(Request(operation="check", inputs={"target_operation": "checkpoint", "run_dir": str(run_dir)}))
    assert ei_cp.value.diagnostic.code == ErrorCode.CONTRACT

    # Cross-process resume rejects ad-hoc alias with CONTRACT before destination creation
    parent_dir = tmp_path / "parent_for_alias_resume"
    _, snap_id = _run_and_take_snapshot(parent_dir, total_steps=3, root_seed=17)
    child_dir = tmp_path / "child_alias_rejected"
    with pytest.raises(HallucinationLabError) as ei_res:
        api.check(
            Request(
                operation="check",
                inputs={
                    "target_operation": "resume",
                    "run_dir": str(parent_dir),
                    "snapshot_id": snap_id,
                    "output_dir": str(child_dir),
                },
            ),
            extensions=ExtensionBindings(opt_loss=alias_ref),
            adapter=adapter,
        )
    assert ei_res.value.diagnostic.code == ErrorCode.CONTRACT
    assert not child_dir.exists()

    # (b) Case 2: in-memory replacement of an existing exported symbol
    orig_fn = ext_mod.make_pure_hard_loss

    def _local_replacement(**kwargs: Any) -> Any:
        return orig_fn(**kwargs)

    monkeypatch.setattr(ext_mod, "make_pure_hard_loss", _local_replacement)
    chk_repl = api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=cfg),
        extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
        adapter=adapter,
    )
    _assert_done(chk_repl)
    assert chk_repl.payload["resumable"] is False
    assert chk_repl.payload["extensions"]["opt_loss"]["locator"] is None
    monkeypatch.setattr(ext_mod, "make_pure_hard_loss", orig_fn)

    # (c) Fast path: spec_from_file_location alias, __main__, spec-less module -> 0 subprocesses spawned
    probe_calls: list[Any] = []
    real_subproc_run = api.subprocess.run

    def _spy_run(*args: Any, **kwargs: Any) -> Any:
        probe_calls.append((args, kwargs))
        return real_subproc_run(*args, **kwargs)

    monkeypatch.setattr(api.subprocess, "run", _spy_run)

    # spec_from_file_location alias
    iso_name = "v9_isolated_file_loc_alias"
    iso_spec = importlib.util.spec_from_file_location(iso_name, TESTS_ROOT / "m4_fixtures" / "extensions.py")
    assert iso_spec is not None and iso_spec.loader is not None
    iso_mod = importlib.util.module_from_spec(iso_spec)
    iso_spec.loader.exec_module(iso_mod)
    monkeypatch.setitem(sys.modules, iso_name, iso_mod)

    # spec-less module
    specless = types.ModuleType("v9_specless_mem_mod")
    specless.make_pure_hard_loss = orig_fn  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "v9_specless_mem_mod", specless)

    # __main__
    main_mod = sys.modules["__main__"]
    monkeypatch.setattr(main_mod, "v9_main_loss", orig_fn, raising=False)

    for non_loc_spec in (
        f"{iso_name}:make_pure_hard_loss",
        "v9_specless_mem_mod:make_pure_hard_loss",
        "__main__:v9_main_loss",
    ):
        chk_nl = api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg),
            extensions=ExtensionBindings(opt_loss=ExtensionRef(non_loc_spec)),
            adapter=adapter,
        )
        _assert_done(chk_nl)
        assert chk_nl.payload["resumable"] is False
        assert chk_nl.payload["extensions"]["opt_loss"]["locator"] is None
    assert len(probe_calls) == 0, "Fast path must not spawn subprocess for obviously non-locatable modules"

    # (d) Probe timeout / non-zero exit / corrupt JSON -> safe resumable=False, zero raw output leak
    secret_marker = "SECRET_PROBE_LEAK_TOKEN_9981"

    def _timeout_run(*args: Any, **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd="probe", timeout=15.0, output=secret_marker, stderr=secret_marker)

    def _nonzero_run(*args: Any, **kwargs: Any) -> Any:
        return subprocess.CompletedProcess(args=["probe"], returncode=1, stdout=secret_marker, stderr=secret_marker)

    def _badjson_run(*args: Any, **kwargs: Any) -> Any:
        return subprocess.CompletedProcess(args=["probe"], returncode=0, stdout=f"NOT_JSON {secret_marker}", stderr="")

    for fake_run in (_timeout_run, _nonzero_run, _badjson_run):
        monkeypatch.setattr(api.subprocess, "run", fake_run)
        chk_fail = api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg),
            extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
            adapter=adapter,
        )
        _assert_done(chk_fail)
        assert chk_fail.payload["resumable"] is False
        assert chk_fail.payload["extensions"]["opt_loss"]["locator"] is None
        assert secret_marker not in json.dumps(api._thaw_api(chk_fail.payload))


def test_v9_locator_probe_positives_batch_env_no_cache_and_reexports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = LoadedParamsShapedCpuAdapter()

    # (a) Multi-role batch: 1 single subprocess per request across opt_loss + eval_loss + optimizer
    cfg_batch = make_compact_single_state_config(
        total_steps=2,
        root_seed=17,
        loss_id="m4_fixture.pure_hard_loss",
        eval_loss={
            "id": "m4_fixture.pure_hard_loss",
            "version": "1.0.0",
            "direction": "minimize",
            "comparability_scope": "m4_fixture.pure_hard_v1",
            "params": {},
        },
        optimizer_id="m4_fixture.obs_momentum",
        optimizer_version="1.0.0",
        optimizer_state_version=1,
        optimizer_restore_compatibility="m4_fixture.obs_momentum:v1",
    )
    calls: list[dict[str, Any]] = []
    real_run = api.subprocess.run

    def _spy_batch(*args: Any, **kwargs: Any) -> Any:
        calls.append({"args": args, "env": dict(kwargs.get("env", {}))})
        return real_run(*args, **kwargs)

    monkeypatch.setattr(api.subprocess, "run", _spy_batch)
    chk_batch = api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=cfg_batch),
        extensions=ExtensionBindings(
            opt_loss=ExtensionRef(PURE_HARD_LOSS_REF),
            eval_loss=ExtensionRef("tests.m4_fixtures.extensions:make_pure_hard_loss"),
            optimizer=ExtensionRef(OBS_MOMENTUM_REF),
        ),
        adapter=adapter,
    )
    _assert_done(chk_batch)
    assert chk_batch.payload["resumable"] is True
    assert chk_batch.payload["extensions"]["opt_loss"]["locator"] == PURE_HARD_LOSS_REF
    assert chk_batch.payload["extensions"]["optimizer"]["locator"] == OBS_MOMENTUM_REF
    assert len(calls) == 1, f"Expected exactly 1 batched probe subprocess, got {len(calls)}"

    # (b) Local temp package: persistent re-export alias (__name__ != leaf), closure, partial,
    #     PEP 420 namespace parent, stdout-noisy import, caller env inheritance, and zero LRU cache!
    ext_root = tmp_path / "local_ext_root"
    ns_dir = ext_root / "v9_ns_parent"
    ns_dir.mkdir(parents=True)  # No __init__.py -> PEP 420 namespace package!
    (ns_dir / "_impl.py").write_text(
        "from tests.m4_fixtures.extensions import make_pure_hard_loss as _real_make\n"
        "def impl_loss(**params):\n"
        "    return _real_make(**params)\n",
        encoding="utf-8",
    )
    (ns_dir / "exported.py").write_text(
        "import functools, os\n"
        "print('NOISY_STDOUT_ON_IMPORT')\n"
        "from v9_ns_parent._impl import impl_loss as public_reexport_alias\n"
        "def _make_closure():\n"
        "    def _closed(**params):\n"
        "        return public_reexport_alias(**params)\n"
        "    return _closed\n"
        "closure_loss = _make_closure()\n"
        "partial_loss = functools.partial(public_reexport_alias)\n"
        "if os.environ.get('HL_V9_ENV_GATE') == 'ON':\n"
        "    env_gated_loss = public_reexport_alias\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(ext_root))
    monkeypatch.setenv("HL_V9_ENV_GATE", "ON")
    try:
        cfg_simple = make_compact_single_state_config(total_steps=2, root_seed=17)
        for attr in ("public_reexport_alias", "closure_loss", "partial_loss", "env_gated_loss"):
            spec_str = f"v9_ns_parent.exported:{attr}"
            chk_ok = api.check(
                Request(operation="check", inputs={"target_operation": "run"}, config=cfg_simple),
                extensions=ExtensionBindings(opt_loss=ExtensionRef(spec_str)),
                adapter=adapter,
            )
            _assert_done(chk_ok)
            assert chk_ok.payload["resumable"] is True, f"Expected resumable=True for {spec_str}"
            assert chk_ok.payload["extensions"]["opt_loss"]["locator"] == spec_str

        # Zero cross-request LRU cache: delete env_gated_loss by clearing env var while parent module stays cached!
        monkeypatch.delenv("HL_V9_ENV_GATE")
        chk_uncached = api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_simple),
            extensions=ExtensionBindings(opt_loss=ExtensionRef("v9_ns_parent.exported:env_gated_loss")),
            adapter=adapter,
        )
        _assert_done(chk_uncached)
        assert chk_uncached.payload["resumable"] is False
        assert chk_uncached.payload["extensions"]["opt_loss"]["locator"] is None

        # Verify production probe does NOT inject CUDA_VISIBLE_DEVICES / JAX_PLATFORMS when absent in caller env
        calls.clear()
        orig_cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
        orig_jaxp = os.environ.get("JAX_PLATFORMS")
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        monkeypatch.delenv("JAX_PLATFORMS", raising=False)
        # Stub subprocess.run so child does not touch GPU even with CUDA env cleared!
        captured_env: dict[str, str] = {}

        def _capture_env_only(*args: Any, **kwargs: Any) -> Any:
            captured_env.update(kwargs.get("env", {}))
            return subprocess.CompletedProcess(args=["probe"], returncode=1, stdout="", stderr="")

        monkeypatch.setattr(api.subprocess, "run", _capture_env_only)
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_simple),
            extensions=ExtensionBindings(opt_loss=ExtensionRef("v9_ns_parent.exported:public_reexport_alias")),
            adapter=adapter,
        )
        assert "CUDA_VISIBLE_DEVICES" not in captured_env
        assert "JAX_PLATFORMS" not in captured_env
        if orig_cuda is not None:
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", orig_cuda)
        if orig_jaxp is not None:
            monkeypatch.setenv("JAX_PLATFORMS", orig_jaxp)
        monkeypatch.setattr(api.subprocess, "run", real_run)

        # (c) Explicit PYTHONPATH subprocess verification (extension outside cwd)
        py_script = (
            "import json; "
            "import hallucination_lab.api as api; "
            "from hallucination_lab.contracts import ExtensionBindings, ExtensionRef, Request; "
            "from tests.m4_fixtures.adapter import LoadedParamsShapedCpuAdapter; "
            "from tests.m4_fixtures.configs import make_compact_single_state_config; "
            "cfg = make_compact_single_state_config(total_steps=2, root_seed=17); "
            "rec = api.check(Request(operation='check', inputs={'target_operation': 'run'}, config=cfg), "
            "extensions=ExtensionBindings(opt_loss=ExtensionRef('v9_ns_parent.exported:public_reexport_alias')), "
            "adapter=LoadedParamsShapedCpuAdapter()); "
            "print(json.dumps({'done': rec.request_status.value, 'resumable': rec.payload['resumable'], "
            "'locator': rec.payload['extensions']['opt_loss']['locator']}))"
        )
        sub_env = dict(os.environ)
        sub_env["PYTHONPATH"] = os.pathsep.join([str(ext_root), str(SRC_ROOT), str(REPO_SRC_PARENT)])
        sub_env["PYTHONDONTWRITEBYTECODE"] = "1"
        sub_proc = subprocess.run(
            [sys.executable, "-c", py_script],
            cwd=str(tmp_path),
            env=sub_env,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        sub_out = json.loads(sub_proc.stdout.strip().splitlines()[-1])
        assert sub_out == {
            "done": "DONE",
            "resumable": True,
            "locator": "v9_ns_parent.exported:public_reexport_alias",
        }
    finally:
        for mod_k in list(sys.modules):
            if mod_k == "v9_ns_parent" or mod_k.startswith("v9_ns_parent."):
                sys.modules.pop(mod_k, None)


# ---------------------------------------------------------------------------
# 4. Strict typed compat & manifest status display
# ---------------------------------------------------------------------------


def test_v9_compat_strict_typed_scalars_and_reconstruct_config(tmp_path: Path) -> None:
    parent_dir = tmp_path / "parent_compat"
    _, snap_id = _run_and_take_snapshot(parent_dir, total_steps=3, root_seed=17)

    # Positive control: clean check(resume) & resume succeed
    res_dir = tmp_path / "child_compat_ok"
    chk = api.check(
        Request(
            operation="check",
            inputs={
                "target_operation": "resume",
                "run_dir": str(parent_dir),
                "snapshot_id": snap_id,
                "output_dir": str(res_dir),
            },
        ),
        extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    _assert_done(chk)

    bundle = storage.load_and_verify_snapshot(run_dir=parent_dir, snapshot_id=snap_id)
    base_compat = json.loads(json.dumps(bundle.snapshot_doc["compatibility"]))
    # Sanity: clean dict passes
    runtime._verify_compatibility_dict(base_compat, copy.deepcopy(base_compat), field_prefix="snapshot.compatibility")

    # Declared int/bool/str violations must ALL fail INTEGRITY (even though canonical_typed_json_equal(1, 1.0) is True!)
    bad_mutations = [
        ("schema_version", True),
        ("schema_version", 1.0),
        ("total_steps", True),
        ("total_steps", float(base_compat["total_steps"])),
        ("root_seed", True),
        ("root_seed", float(base_compat["root_seed"])),
        ("eval_seed", True),
        ("eval_seed", float(base_compat["eval_seed"])),
    ]
    for key, bad_val in bad_mutations:
        mut = copy.deepcopy(base_compat)
        mut[key] = bad_val
        with pytest.raises(HallucinationLabError) as ei:
            runtime._verify_compatibility_dict(mut, copy.deepcopy(base_compat), field_prefix="snapshot.compatibility")
        assert ei.value.diagnostic.code == ErrorCode.INTEGRITY, f"Failed to reject {key}={bad_val!r}"

    # Nested environment.jax_enable_x64=1 (int instead of bool) & model.model_name=123
    mut_env = copy.deepcopy(base_compat)
    mut_env["environment"]["jax_enable_x64"] = int(mut_env["environment"]["jax_enable_x64"])
    with pytest.raises(HallucinationLabError) as ei_env:
        runtime._verify_compatibility_dict(mut_env, copy.deepcopy(base_compat), field_prefix="snapshot.compatibility")
    assert ei_env.value.diagnostic.code == ErrorCode.INTEGRITY

    mut_model = copy.deepcopy(base_compat)
    mut_model["model"]["model_name"] = 123
    with pytest.raises(HallucinationLabError) as ei_m:
        runtime._verify_compatibility_dict(mut_model, copy.deepcopy(base_compat), field_prefix="snapshot.compatibility")
    assert ei_m.value.diagnostic.code == ErrorCode.INTEGRITY

    # _reconstruct_resolved_config_from_doc rejects version=True / 1.0 / precision.version=True / non-str sources
    good_rc_doc = json.loads((parent_dir / "config" / "resolved_config.json").read_text(encoding="utf-8"))
    rc_ok = api._reconstruct_resolved_config_from_doc(good_rc_doc)
    assert rc_ok.version == SCHEMA_VERSION
    for mutate_rc in (
        lambda d: d.__setitem__("version", True),
        lambda d: d.__setitem__("version", 1.0),
        lambda d: d["effective"]["precision"].__setitem__("version", True),
        lambda d: d.__setitem__("sources", {"run.seed": 123}),
    ):
        bad_rc = copy.deepcopy(good_rc_doc)
        mutate_rc(bad_rc)
        with pytest.raises(HallucinationLabError) as ei_rc:
            api._reconstruct_resolved_config_from_doc(bad_rc)
        assert ei_rc.value.diagnostic.code == ErrorCode.INTEGRITY


def test_v9_status_and_check_reject_non_bool_and_non_int_manifest_fields(tmp_path: Path) -> None:
    cfg = make_compact_single_state_config(total_steps=2, root_seed=17)
    adapter = LoadedParamsShapedCpuAdapter()

    # Positive control: genuine resumable=False run reports False cleanly
    non_res_dir = tmp_path / "run_non_resumable"
    from tests.m4_fixtures.extensions import make_pure_hard_loss

    api.run(
        Request(operation="run", inputs={"output_dir": str(non_res_dir)}, config=cfg),
        extensions=ExtensionBindings(opt_loss=make_pure_hard_loss(**cfg['loss']['params'])),
        adapter=adapter,
    )
    st_nr = api.status(Request(operation="status", inputs={"run_dir": str(non_res_dir)}))
    _assert_done(st_nr)
    assert st_nr.payload["resumable"] is False

    # Build a clean completed run, then test tampering manifest bool/int fields
    ok_dir = tmp_path / "run_manifest_tamper"
    api.run(
        Request(operation="run", inputs={"output_dir": str(ok_dir)}, config=cfg),
        extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
        adapter=adapter,
    )
    cur = json.loads((ok_dir / "current.json").read_text(encoding="utf-8"))
    orig_manifest = json.loads((ok_dir / cur["manifest_relpath"]).read_text(encoding="utf-8"))

    # Helper-level + public API check: resumable="false", exportable="false", stopped_early="false", num_commits=True
    for bad_key, bad_val in (
        ("resumable", "false"),
        ("exportable", "false"),
        ("stopped_early", "false"),
        ("num_commits", True),
        ("num_opt_steps", 1.0),
        ("latest_commit_seq", True),
    ):
        tampered = copy.deepcopy(orig_manifest)
        tampered[bad_key] = bad_val
        _resign_current_manifest(ok_dir, tampered)
        with pytest.raises(HallucinationLabError) as ei:
            api.status(Request(operation="status", inputs={"run_dir": str(ok_dir)}))
        assert ei.value.diagnostic.code == ErrorCode.INTEGRITY, f"status failed to reject {bad_key}={bad_val!r}"
        with pytest.raises(HallucinationLabError) as ei_chk:
            api.check(Request(operation="check", inputs={"target_operation": "status", "run_dir": str(ok_dir)}))
        assert ei_chk.value.diagnostic.code == ErrorCode.INTEGRITY

    # Restore clean manifest -> status succeeds again
    _resign_current_manifest(ok_dir, orig_manifest)
    assert api.status(Request(operation="status", inputs={"run_dir": str(ok_dir)})).request_status == RequestStatus.DONE


# ---------------------------------------------------------------------------
# 5. Frozen shared api.collect_request_usage_errors & CLI parity
# ---------------------------------------------------------------------------


def test_v9_collect_request_usage_errors_and_cli_parity(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Envelope errors
    errs_non_req = api.collect_request_usage_errors("not_a_request")  # type: ignore[arg-type]
    assert errs_non_req[0][0] == "request"
    assert errs_non_req[0][1].code == ErrorCode.USAGE

    errs_bad_op = api.collect_request_usage_errors(Request(operation="bogus_op", inputs={}))
    assert errs_bad_op[0][0] == "operation"
    assert errs_bad_op[0][1].code == ErrorCode.USAGE

    errs_mismatch = api.collect_request_usage_errors(
        Request(operation="status", inputs={"run_dir": "/tmp/x"}),
        expected_operation="run",
    )
    assert errs_mismatch[0][0] == "operation"

    # check with invalid target_operation
    errs_chk = api.collect_request_usage_errors(
        Request(operation="check", inputs={"target_operation": "not_a_target"})
    )
    assert errs_chk[0][0] == "inputs.target_operation"
    assert errs_chk[0][1].field == "inputs.target_operation"

    # Unknown input key sorts by internal `inputs.<k>` while safe display field == `inputs` and never echoes key
    secret_key = "aaa_TOPSECRET_FIELD_KEY"
    errs_unk = api.collect_request_usage_errors(
        Request(operation="run", inputs={secret_key: 1, "config_path": "", "output_dir": ""})
    )
    assert errs_unk[0][0] == f"inputs.{secret_key}"
    assert errs_unk[0][1].field == "inputs"
    assert secret_key not in errs_unk[0][1].message

    # Non-applicable overrides sentinel on status / check(status) -> never echoes sentinel key/value!
    sentinel_key = "__cli_override_present__"
    sentinel_val = "SECRET_OVERRIDE_SENTINEL_771"
    errs_ov = api.collect_request_usage_errors(
        Request(
            operation="check",
            inputs={"target_operation": "status", "run_dir": "/tmp/fake"},
            overrides={sentinel_key: sentinel_val},
        )
    )
    assert any(k == "overrides" for k, _ in errs_ov)
    for _, diag in errs_ov:
        assert sentinel_key not in (diag.field or "")
        assert sentinel_key not in diag.message
        assert sentinel_val not in diag.message

    # CLI Stage 1 parity: `run --config= --output= --set bad` -> USAGE inputs.config_path (beats overrides!)
    rc, rec = _run_cli_inproc(["run", "--config=", "--output=", "--set", "bad"], capsys=capsys)
    assert rc == 2
    assert rec["error"]["code"] == "USAGE"
    assert rec["error"]["field"] == "inputs.config_path"

    # CLI Stage 1 parity: `check --operation status --run-dir= --set bad` -> USAGE inputs.run_dir, no sentinel leak
    rc2, rec2 = _run_cli_inproc(
        ["check", "--operation", "status", "--run-dir=", "--set", "bad"], capsys=capsys
    )
    assert rc2 == 2
    assert rec2["error"]["code"] == "USAGE"
    assert rec2["error"]["field"] == "inputs.run_dir"
    assert "__cli_override" not in json.dumps(rec2)


# ---------------------------------------------------------------------------
# 6. runtime.py honest propagation on corrupt history
# ---------------------------------------------------------------------------


def test_v9_runtime_propagates_integrity_on_deleted_commit_before_publish(tmp_path: Path) -> None:
    cfg = make_compact_single_state_config(total_steps=2, root_seed=17)
    run_dir = tmp_path / "run_corrupt_midflight"
    orig_on_commit = runtime.RuntimeLoopHooks.on_commit
    deleted = {"done": False}

    def _corrupt_before_terminal(self: runtime.RuntimeLoopHooks, loop_state: Any, candidate_eval: Any, *args: Any, **kwargs: Any) -> Any:
        res = orig_on_commit(self, loop_state, candidate_eval, *args, **kwargs)
        if not deleted["done"] and self.store.run_dir == run_dir.resolve() and candidate_eval.commit_seq >= 2:
            deleted["done"] = True
            commit0 = self.store.run_dir / "commits" / "commit_000000.json"
            if commit0.exists():
                commit0.unlink()
        return res

    runtime.RuntimeLoopHooks.on_commit = _corrupt_before_terminal  # type: ignore[method-assign]
    try:
        with pytest.raises(HallucinationLabError) as ei:
            api.run(
                Request(operation="run", inputs={"output_dir": str(run_dir)}, config=cfg),
                extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
                adapter=LoadedParamsShapedCpuAdapter(),
            )
    finally:
        runtime.RuntimeLoopHooks.on_commit = orig_on_commit  # type: ignore[method-assign]

    assert deleted["done"] is True
    assert ei.value.diagnostic.code == ErrorCode.INTEGRITY
    # Must NEVER have published a COMPLETED current.json pointer!
    cur_path = run_dir / "current.json"
    if cur_path.exists():
        cur = json.loads(cur_path.read_text(encoding="utf-8"))
        assert cur.get("run_status") != RunStatus.COMPLETED.value


# ---------------------------------------------------------------------------
# 7. init_vars finiteness, init_vars_path dtype, init_sequences
# ---------------------------------------------------------------------------


def test_v9_init_vars_overflow_and_init_sequences_before_weights_and_dest(tmp_path: Path) -> None:
    ext = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))
    ext_score = ExtensionBindings(eval_loss=ExtensionRef(PURE_HARD_LOSS_REF))

    class _NoForwardAdapter(LoadedParamsShapedCpuAdapter):
        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Adapter forward must not run on invalid init_vars config")

    # (a) Post-prepare_problem Gaussian tail-draw overflow in float32 (init_std=3.3e38 is finite in float32,
    #     so scalar preflight passes, while N(0, 3.3e38) draws exceed float32 max -> inf in prepared.init_vars!)
    cfg_tail = make_compact_single_state_config(total_steps=2, root_seed=17, precision_preset="fp32_verification")
    cfg_tail["problem"]["init_mode"] = "random"
    cfg_tail["problem"]["init_std"] = 3.3e38

    dest_tail = tmp_path / "dest_tail_should_not_exist"
    for req, op_fn in (
        (Request(operation="check", inputs={"target_operation": "run"}, config=cfg_tail), api.check),
        (Request(operation="run", inputs={"output_dir": str(dest_tail)}, config=cfg_tail), api.run),
    ):
        with pytest.raises(HallucinationLabError) as ei:
            op_fn(req, extensions=ext, adapter=_NoForwardAdapter())
        assert ei.value.diagnostic.code == ErrorCode.CONFIG
        assert ei.value.diagnostic.phase == "config.inputs"
        assert ei.value.diagnostic.field == "problem.init_vars"
    assert not dest_tail.exists()

    # Same post-prepare guard on check(score) & score!
    for req, op_fn in (
        (
            Request(
                operation="check",
                inputs={"target_operation": "score", "candidate": {"var_seqs": {"v_core": "AAAA"}}},
                config=cfg_tail,
            ),
            api.check,
        ),
        (
            Request(
                operation="score",
                inputs={"candidate": {"var_seqs": {"v_core": "AAAA"}}},
                config=cfg_tail,
            ),
            api.score,
        ),
    ):
        with pytest.raises(HallucinationLabError) as ei:
            op_fn(req, extensions=ext_score, adapter=_NoForwardAdapter())
        assert ei.value.diagnostic.code == ErrorCode.CONFIG
        assert ei.value.diagnostic.phase == "config.inputs"
        assert ei.value.diagnostic.field == "problem.init_vars"

    # (b) Explicit scalar overflow in sequence & random modes (config.merged before weights/dest)
    cfg_seq_ov = make_compact_single_state_config(total_steps=2, root_seed=17, precision_preset="fp32_verification")
    cfg_seq_ov["problem"]["init_mode"] = "sequence"
    cfg_seq_ov["problem"]["init_sequence_logit"] = 1e100
    dest_seq = tmp_path / "dest_seq_ov"
    with pytest.raises(HallucinationLabError) as ei_seq:
        api.run(
            Request(operation="run", inputs={"output_dir": str(dest_seq)}, config=cfg_seq_ov),
            extensions=ext,
            adapter=_NoForwardAdapter(),
        )
    assert ei_seq.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_seq.value.diagnostic.field == "problem.init_sequence_logit"
    assert not dest_seq.exists()

    # (c) File-loaded init_vars_path (.json and .npz) with float32 & bfloat16 overflow vs float64/unused positive
    huge_json = tmp_path / "init_vars_huge.json"
    huge_json.write_text(json.dumps({"v_core": [[1e100] * 20 for _ in range(4)]}), encoding="utf-8")
    huge_npz = tmp_path / "init_vars_huge.npz"
    np.savez(huge_npz, v_core=np.full((4, 20), 1e100, dtype=np.float64))
    bf16_edge_json = tmp_path / "init_vars_bf16_edge.json"
    bf16_edge_json.write_text(json.dumps({"v_core": [[3.40e38] * 20 for _ in range(4)]}), encoding="utf-8")
    bf16_finite_edge_json = tmp_path / "init_vars_bf16_finite_edge.json"
    bf16_finite_edge_json.write_text(json.dumps({"v_core": [[3.395e38] * 20 for _ in range(4)]}), encoding="utf-8")

    # Reject .json and .npz overflow in float32 explicit mode
    for p_iv in (huge_json, huge_npz):
        cfg_iv = make_compact_single_state_config(total_steps=2, root_seed=17, precision_preset="fp32_verification")
        cfg_iv["problem"]["init_mode"] = "explicit"
        cfg_iv["problem"]["init_vars_path"] = str(p_iv)
        dest_iv = tmp_path / f"dest_iv_{p_iv.stem}"
        with pytest.raises(HallucinationLabError) as ei_iv:
            api.run(
                Request(operation="run", inputs={"output_dir": str(dest_iv)}, config=cfg_iv),
                extensions=ext,
                adapter=_NoForwardAdapter(),
            )
        assert ei_iv.value.diagnostic.code == ErrorCode.CONFIG
        assert ei_iv.value.diagnostic.phase == "config.inputs"
        assert ei_iv.value.diagnostic.field == "problem.init_vars_path"
        assert not dest_iv.exists()

    # Reject 3.395e38 (finite in float32, overflows bfloat16!) under param_dtype=bfloat16
    cfg_bf16 = make_compact_single_state_config(
        total_steps=2,
        root_seed=17,
        precision_preset="fp32_verification",
        optimizer_id="hallucination_lab.sgd",
        optimizer_params={"momentum": 0.0, "nesterov": False},
    )
    cfg_bf16["precision"]["param_dtype"] = "bfloat16"
    cfg_bf16["problem"]["init_mode"] = "explicit"
    cfg_bf16["problem"]["init_vars_path"] = str(bf16_edge_json)
    bf16_policy = PrecisionPolicy(**cfg_bf16["precision"])
    with pytest.raises(HallucinationLabError) as ei_bf16:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_bf16),
            extensions=ext,
            adapter=_NoForwardAdapter(precision_policy=bf16_policy),
        )
    assert ei_bf16.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_bf16.value.diagnostic.phase == "config.inputs"
    assert ei_bf16.value.diagnostic.field == "problem.init_vars_path"

    # Positive controls:
    #   1) 1e100 in float64 explicit mode PASSES check(run)
    cfg_f64 = make_compact_single_state_config(total_steps=2, root_seed=17, precision_preset="fp64_unit")
    cfg_f64["problem"]["init_mode"] = "explicit"
    cfg_f64["problem"]["init_vars_path"] = str(huge_json)
    f64_policy = PrecisionPolicy(**precision_dict("fp64_unit"))
    assert api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=cfg_f64),
        extensions=ext,
        adapter=_NoForwardAdapter(precision_policy=f64_policy),
    ).request_status == RequestStatus.DONE

    #   2) Unused huge init_vars_path when init_mode="random" PASSES check(run) (zero false positive!)
    cfg_unused = make_compact_single_state_config(total_steps=2, root_seed=17, precision_preset="fp32_verification")
    cfg_unused["problem"]["init_mode"] = "random"
    cfg_unused["problem"]["init_vars_path"] = str(huge_json)
    assert api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=cfg_unused),
        extensions=ext,
        adapter=_NoForwardAdapter(),
    ).request_status == RequestStatus.DONE

    #   3) IEEE-754 RNE boundary: 3.395e38 rounds to finite 3.38953e38 in bfloat16 and PASSES;
    #      finite bf16 .npz also passes check(run)
    cfg_bf16_rne = copy.deepcopy(cfg_bf16)
    cfg_bf16_rne["problem"]["init_vars_path"] = str(bf16_finite_edge_json)
    assert api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=cfg_bf16_rne),
        extensions=ext,
        adapter=_NoForwardAdapter(precision_policy=bf16_policy),
    ).request_status == RequestStatus.DONE
    ok_bf16_npz = tmp_path / "init_vars_bf16_ok.npz"
    storage.save_arrays_npz_atomic(ok_bf16_npz, {"v_core": np.full((4, 20), 0.25, dtype=ml_dtypes.bfloat16)})
    cfg_bf16_ok = copy.deepcopy(cfg_bf16)
    cfg_bf16_ok["problem"]["init_vars_path"] = str(ok_bf16_npz)
    assert api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=cfg_bf16_ok),
        extensions=ext,
        adapter=_NoForwardAdapter(precision_policy=bf16_policy),
    ).request_status == RequestStatus.DONE

    # (d) init_sequences unknown key rejected; valid subset accepted
    cfg_bad_seq = make_compact_single_state_config(total_steps=2, root_seed=17)
    cfg_bad_seq["problem"]["init_mode"] = "sequence"
    cfg_bad_seq["problem"]["init_sequences"] = {"undeclared_var": "AAAA"}
    with pytest.raises(HallucinationLabError) as ei_unk_seq:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_bad_seq),
            extensions=ext,
            adapter=_NoForwardAdapter(),
        )
    assert ei_unk_seq.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_unk_seq.value.diagnostic.field == "problem.init_sequences"

    cfg_good_seq = make_compact_single_state_config(total_steps=2, root_seed=17)
    cfg_good_seq["problem"]["init_mode"] = "sequence"
    cfg_good_seq["problem"]["init_sequences"] = {"v_core": "ACDE"}
    assert api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=cfg_good_seq),
        extensions=ext,
        adapter=_NoForwardAdapter(),
    ).request_status == RequestStatus.DONE

    # (e) Resume snapshot defense-in-depth: tampered problem_spec.json init_sequences -> INTEGRITY before dest creation
    parent_dir = tmp_path / "parent_init_seq_defense"
    _, snap_id = _run_and_take_snapshot(parent_dir, total_steps=3, root_seed=17)
    prob_spec_path = parent_dir / "config" / "problem_spec.json"
    prob_doc = json.loads(prob_spec_path.read_text(encoding="utf-8"))
    prob_doc["init_sequences"] = {"rogue_var": "AAAA"}
    # Direct _build_problem_input_spec snapshot defense check (no manifest bypass needed)
    with pytest.raises(HallucinationLabError) as ei_snap_def:
        api._build_problem_input_spec(
            json.loads((parent_dir / "config" / "resolved_config.json").read_text(encoding="utf-8"))["effective"],
            precision_policy=PrecisionPolicy(**precision_dict("fp32_verification")),
            from_snapshot_problem_doc=prob_doc,
            parent_run_dir=parent_dir,
        )
    assert ei_snap_def.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_snap_def.value.diagnostic.phase == "resume.integrity"


def test_v9_nested_pep420_namespace_first_reference_in_fresh_subprocesses(tmp_path: Path) -> None:
    """First-reference resolution of multi-level PEP 420 namespace re-export + closure in brand-new processes.

    Verifies that when neither the top-level namespace package, nested namespace package, nor
    leaf modules are in ``sys.modules``, both explicit ``PYTHONPATH`` and ``sys.path`` prepend
    resolve ``resumable=True`` in a single batched clean probe subprocess, while in-memory
    submodules and ad-hoc aliases under the same namespace remain ``resumable=False``.
    """
    ext_root = tmp_path / "ext_nested_ns_root"
    sub_dir = ext_root / "v9_fresh_ns" / "sub"
    sub_dir.mkdir(parents=True)  # NO __init__.py at either level -> 2-level PEP 420 namespace

    (sub_dir / "reexport_loss.py").write_text(
        "from __future__ import annotations\n"
        "from typing import Any\n"
        "from tests.m4_fixtures.extensions import ContractPureHardLoss\n"
        "def _impl_loss(**params: Any) -> ContractPureHardLoss:\n"
        "    return ContractPureHardLoss(\n"
        "        params=params,\n"
        "        loss_id='v9.fresh_ns_reexport',\n"
        "        loss_version='1.0.0',\n"
        "        comparability_scope='v9.fresh_ns_v1',\n"
        "    )\n"
        "make_loss_alias = _impl_loss\n",
        encoding="utf-8",
    )
    (sub_dir / "closure_opt.py").write_text(
        "from __future__ import annotations\n"
        "from typing import Any\n"
        "from tests.m4_fixtures.extensions import ContractObsMomentumOptimizer\n"
        "def _build_opt(default_beta: float):\n"
        "    def _closed(**params: Any) -> ContractObsMomentumOptimizer:\n"
        "        return ContractObsMomentumOptimizer(params={'beta': default_beta, **params})\n"
        "    return _closed\n"
        "make_closure_opt = _build_opt(0.2)\n",
        encoding="utf-8",
    )

    # 1) Positive first-reference in brand-new Python processes (both PYTHONPATH and sys.path prepend)
    pos_script = (
        "import json, os, sys\n"
        "if os.environ.get('USE_SYSPATH_PREPEND') == '1':\n"
        "    sys.path.insert(0, os.environ['EXT_ROOT'])\n"
        "assert not any(k == 'v9_fresh_ns' or k.startswith('v9_fresh_ns.') for k in sys.modules)\n"
        "import hallucination_lab.api as api\n"
        "from hallucination_lab.contracts import ExtensionBindings, ExtensionRef, Request\n"
        "from tests.m4_fixtures.adapter import LoadedParamsShapedCpuAdapter\n"
        "from tests.m4_fixtures.configs import make_compact_single_state_config\n"
        "assert not any(k == 'v9_fresh_ns' or k.startswith('v9_fresh_ns.') for k in sys.modules)\n"
        "probe_calls = []\n"
        "_orig_run = api.subprocess.run\n"
        "def _spy(*a, **k):\n"
        "    probe_calls.append(len(a))\n"
        "    return _orig_run(*a, **k)\n"
        "api.subprocess.run = _spy\n"
        "cfg = make_compact_single_state_config(\n"
        "    total_steps=2,\n"
        "    loss_id='v9.fresh_ns_reexport',\n"
        "    loss_scope='v9.fresh_ns_v1',\n"
        "    optimizer_id='m4_fixture.obs_momentum',\n"
        "    optimizer_params={'learning_rate': 0.8, 'beta': 0.2},\n"
        "    optimizer_state_version=1,\n"
        "    optimizer_restore_compatibility='m4_fixture.obs_momentum:v1',\n"
        "    root_seed=31,\n"
        ")\n"
        "rec = api.check(\n"
        "    Request(operation='check', inputs={'target_operation': 'run'}, config=cfg),\n"
        "    extensions=ExtensionBindings(\n"
        "        opt_loss=ExtensionRef('v9_fresh_ns.sub.reexport_loss:make_loss_alias'),\n"
        "        optimizer=ExtensionRef('v9_fresh_ns.sub.closure_opt:make_closure_opt'),\n"
        "    ),\n"
        "    adapter=LoadedParamsShapedCpuAdapter(),\n"
        ")\n"
        "print(json.dumps({\n"
        "    'status': rec.request_status.value,\n"
        "    'resumable': rec.payload['resumable'],\n"
        "    'reasons': list(rec.payload['non_resumable_reasons']),\n"
        "    'loss_loc': rec.payload['extensions']['opt_loss']['locator'],\n"
        "    'opt_loc': rec.payload['extensions']['optimizer']['locator'],\n"
        "    'probe_calls': len(probe_calls),\n"
        "}))\n"
    )

    for mode in ("PYTHONPATH", "SYSPATH_PREPEND"):
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["EXT_ROOT"] = str(ext_root)
        if mode == "PYTHONPATH":
            env["PYTHONPATH"] = os.pathsep.join([str(ext_root), str(SRC_ROOT), str(REPO_SRC_PARENT)])
            env["USE_SYSPATH_PREPEND"] = "0"
        else:
            env["PYTHONPATH"] = os.pathsep.join([str(SRC_ROOT), str(REPO_SRC_PARENT)])
            env["USE_SYSPATH_PREPEND"] = "1"
        proc = subprocess.run(
            [sys.executable, "-c", pos_script],
            cwd=str(tmp_path),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        assert out == {
            "status": "DONE",
            "resumable": True,
            "reasons": [],
            "loss_loc": "v9_fresh_ns.sub.reexport_loss:make_loss_alias",
            "opt_loc": "v9_fresh_ns.sub.closure_opt:make_closure_opt",
            "probe_calls": 1,
        }, f"Unexpected {mode} result: {out}"

    # 2) Negatives in a brand-new process: in-memory submodule under real top-level namespace,
    #    in-memory ad-hoc alias on real nested-namespace leaf, and spec-less module -> all non-resumable
    neg_script = (
        "import importlib, importlib.util, json, os, sys, types\n"
        "import hallucination_lab.api as api\n"
        "from hallucination_lab.contracts import ExtensionBindings, ExtensionRef, Request\n"
        "from tests.m4_fixtures.adapter import LoadedParamsShapedCpuAdapter\n"
        "from tests.m4_fixtures.configs import make_compact_single_state_config\n"
        "cfg = make_compact_single_state_config(\n"
        "    total_steps=2, loss_id='v9.fresh_ns_reexport', loss_scope='v9.fresh_ns_v1', root_seed=31\n"
        ")\n"
        "adapter = LoadedParamsShapedCpuAdapter()\n"
        "# (a) Ad-hoc runtime alias attached to real nested namespace module\n"
        "real_leaf = importlib.import_module('v9_fresh_ns.sub.reexport_loss')\n"
        "real_leaf.ad_hoc_ns_alias = real_leaf.make_loss_alias\n"
        "r_alias = api.check(\n"
        "    Request(operation='check', inputs={'target_operation': 'run'}, config=cfg),\n"
        "    extensions=ExtensionBindings(opt_loss=ExtensionRef('v9_fresh_ns.sub.reexport_loss:ad_hoc_ns_alias')),\n"
        "    adapter=adapter,\n"
        ")\n"
        "# (b) In-memory spec_from_file_location submodule injected under real top-level namespace\n"
        "fake_name = 'v9_fresh_ns.sub.inmem_only_mod'\n"
        "sp = importlib.util.spec_from_file_location(fake_name, real_leaf.__file__)\n"
        "fm = importlib.util.module_from_spec(sp)\n"
        "sp.loader.exec_module(fm)\n"
        "sys.modules[fake_name] = fm\n"
        "r_inmem = api.check(\n"
        "    Request(operation='check', inputs={'target_operation': 'run'}, config=cfg),\n"
        "    extensions=ExtensionBindings(opt_loss=ExtensionRef(f'{fake_name}:make_loss_alias')),\n"
        "    adapter=adapter,\n"
        ")\n"
        "# (c) Spec-less in-memory module -> 0 subprocesses spawned\n"
        "sl = types.ModuleType('v9_specless_fresh')\n"
        "sl.make_loss_alias = real_leaf.make_loss_alias\n"
        "sys.modules['v9_specless_fresh'] = sl\n"
        "calls = []\n"
        "_orig = api.subprocess.run\n"
        "api.subprocess.run = lambda *a, **k: (calls.append(1), _orig(*a, **k))[1]\n"
        "r_sl = api.check(\n"
        "    Request(operation='check', inputs={'target_operation': 'run'}, config=cfg),\n"
        "    extensions=ExtensionBindings(opt_loss=ExtensionRef('v9_specless_fresh:make_loss_alias')),\n"
        "    adapter=adapter,\n"
        ")\n"
        "print(json.dumps({\n"
        "    'alias_resumable': r_alias.payload['resumable'],\n"
        "    'alias_loc': r_alias.payload['extensions']['opt_loss']['locator'],\n"
        "    'inmem_resumable': r_inmem.payload['resumable'],\n"
        "    'inmem_loc': r_inmem.payload['extensions']['opt_loss']['locator'],\n"
        "    'sl_resumable': r_sl.payload['resumable'],\n"
        "    'sl_loc': r_sl.payload['extensions']['opt_loss']['locator'],\n"
        "    'sl_subprocs': len(calls),\n"
        "}))\n"
    )
    neg_env = dict(os.environ)
    neg_env["PYTHONDONTWRITEBYTECODE"] = "1"
    neg_env["PYTHONPATH"] = os.pathsep.join([str(ext_root), str(SRC_ROOT), str(REPO_SRC_PARENT)])
    neg_proc = subprocess.run(
        [sys.executable, "-c", neg_script],
        cwd=str(tmp_path),
        env=neg_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    neg_out = json.loads(neg_proc.stdout.strip().splitlines()[-1])
    assert neg_out == {
        "alias_resumable": False,
        "alias_loc": None,
        "inmem_resumable": False,
        "inmem_loc": None,
        "sl_resumable": False,
        "sl_loc": None,
        "sl_subprocs": 0,
    }, f"Unexpected negative result: {neg_out}"
