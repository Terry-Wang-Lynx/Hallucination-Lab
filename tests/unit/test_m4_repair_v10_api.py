"""M4 v10 unit tests: api.py path validation, USAGE ordering, extension resolution, and locator probing.

Self-contained CPU-only unit test suite (zero GPU, zero sleeps, zero edits to old tests):
1. M1 §1 DAG, zero eager heavy imports, single shared rules (contracts.validate_path_value,
   single Stage 1 collector across all 8 operations + execute + CLI).
2. Request path arguments (all 8 ops + execute + CLI) and resume inputs.snapshot_id
   reject NUL bytes, broken PathLike.__fspath__, bytes PathLike, and OS-unencodable lone
   surrogates with structured Stage 1 USAGE and exact inputs.* field (never INTERNAL/field=None,
   never leaking raw paths), while preserving valid str/Path/PathLike/Unicode/spaces/symbols/
   POSIX surrogateescape and existing M1 §5 stage priorities.
3. Single-pass Stage 1 USAGE collection across all 8 operations,
   execute(), and cli.main(): never early-returns on envelope errors (e.g. overrides=None) to
   hide earlier inputs.* errors inside valid Mapping sub-structures; preserves uninspectable
   container boundaries (non-Request, non-Mapping inputs, operation mismatch, invalid
   check.target_operation); eliminates api.check vs collect_request_usage_errors divergence.
4. _resolve_extensions pure-host declaration/missing-implementation/in-process-
   instance collection and lexicographic sorting with explicit [eval.loss] vs default opt_loss
   reuse dependency semantics (never fabricating downstream eval.loss errors for upstream
   opt_loss failures, never executing arbitrary user code after a failure to collect extra errors).
5. Clean-subprocess locator probe using ``sys.executable -P -c`` + exact normalized
   parent ``sys.path`` via JSON payload (no unconditional cwd injection, no PYTHONPATH rewrite
   or post-site-packages elevation): covers script/-P caller, conflicting cwd false-negative,
   spec_from_file_location shadow false-positive, post-site-packages precedence (all 3 directions),
   cold multi-level PEP 420 namespace, relative sys.path, explicit "" in sys.path, single batched
   subprocess, verbatim caller env inheritance, and zero cross-request caching.
"""

from __future__ import annotations

import ast
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import types
from typing import Any

import pytest

import hallucination_lab.api as api
import hallucination_lab.cli as cli
import hallucination_lab.config as config
from hallucination_lab.contracts import (
    ErrorCode,
    ExtensionBindings,
    ExtensionRef,
    HallucinationLabError,
    Request,
    RequestStatus,
    SCHEMA_VERSION,
)
from tests.m4_fixtures.adapter import LoadedParamsShapedCpuAdapter
from tests.m4_fixtures.configs import make_compact_single_state_config

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
REPO_ROOT = Path(__file__).resolve().parents[2]
PURE_HARD_LOSS_REF = "tests.m4_fixtures.extensions:make_pure_hard_loss"
OBS_MOMENTUM_REF = "tests.m4_fixtures.extensions:make_obs_momentum_optimizer"


def _run_cli(argv: list[str], *, extensions: ExtensionBindings | None = None) -> tuple[int, dict[str, Any]]:
    out, err = io.StringIO(), io.StringIO()
    rc = cli.main(argv, extensions=extensions, stdout=out, stderr=err)
    if rc == 0:
        assert out.getvalue().strip()
        return rc, json.loads(out.getvalue())
    assert out.getvalue() == ""
    assert err.getvalue().strip()
    return rc, json.loads(err.getvalue())


def _child_env(extra_pythonpath: list[Path] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = "cpu"
    env["OMP_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["NUMEXPR_NUM_THREADS"] = "2"
    pp = [str(p) for p in (extra_pythonpath or [])] + [str(SRC_ROOT), str(REPO_ROOT)]
    env["PYTHONPATH"] = os.pathsep.join(pp)
    return env


def _write_ext_module(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "import functools, os\n"
        "from tests.m4_fixtures.extensions import make_pure_hard_loss as _base_loss\n"
        "def make_loss(**params):\n"
        "    return _base_loss(**params)\n"
        "make_loss_alias = make_loss\n"
        "def _make_closed():\n"
        "    def _inner(**params):\n"
        "        return make_loss(**params)\n"
        "    return _inner\n"
        "closure_loss = _make_closed()\n"
        "partial_loss = functools.partial(make_loss)\n"
        "if os.environ.get('HL_V10_B1_GATE') == 'ON':\n"
        "    env_gated_loss = make_loss\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# 1. Structural & Zero-Heavy-Import Invariants
# ---------------------------------------------------------------------------


def test_v10_api_single_source_ast_and_zero_eager_heavy_imports() -> None:
    api_src = (SRC_ROOT / "hallucination_lab" / "api.py").read_text(encoding="utf-8")
    tree = ast.parse(api_src, filename="api.py")
    top_defs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert "_validate_request_stage1" in top_defs
    assert "_collect_normalized_sys_path" in top_defs
    assert "_validate_request_envelope" not in top_defs
    assert "_validate_operation_inputs" not in top_defs
    assert "_collect_normalized_local_search_paths" not in top_defs

    imported_from_contracts: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "hallucination_lab.contracts":
            imported_from_contracts.update(alias.name for alias in node.names)
    assert "validate_path_value" in imported_from_contracts

    # Fresh -P subprocess import check: zero heavy libraries and zero subprocess calls on import
    script = (
        "import json, subprocess, sys\n"
        "calls = []\n"
        "_orig = subprocess.run\n"
        "subprocess.run = lambda *a, **k: (calls.append(a), _orig(*a, **k))[1]\n"
        "import hallucination_lab, hallucination_lab.api, hallucination_lab.cli, "
        "hallucination_lab.contracts, hallucination_lab.runtime\n"
        "heavy = [m for m in ('jax', 'jaxlib', 'numpy', 'alphafold3', 'ml_dtypes') if m in sys.modules]\n"
        "print(json.dumps({'heavy': heavy, 'subprocs': len(calls)}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-P", "-c", script],
        env=_child_env(),
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out == {"heavy": [], "subprocs": 0}


# ---------------------------------------------------------------------------
# 2. Structured Request Path & snapshot_id Validation
# ---------------------------------------------------------------------------


class _NulPathLike:
    def __init__(self, raw: str) -> None:
        self._raw = raw

    def __fspath__(self) -> str:
        return self._raw


class _BadIntPathLike:
    def __fspath__(self) -> Any:
        return 123


class _BytesPathLike:
    def __fspath__(self) -> bytes:
        return b"/tmp/bytes_not_allowed"


class _ValidPathLike:
    def __init__(self, raw: str) -> None:
        self._raw = raw

    def __fspath__(self) -> str:
        return self._raw


@pytest.mark.parametrize(
    "bad_path",
    [
        "SECRET_PATH_901\x00tail",
        Path("SECRET_PATH_902\x00tail"),
        _NulPathLike("SECRET_PATH_903\x00tail"),
        _BadIntPathLike(),
        _BytesPathLike(),
        "SECRET_PATH_904\ud800tail",
    ],
)
def test_v10_issue3_request_path_invalid_values_structured_usage_all_ops(
    bad_path: Any,
    tmp_path: Path,
) -> None:
    valid_dir = str(tmp_path)
    valid_out = str(tmp_path / "new_out")
    valid_cfg = str(tmp_path / "cfg.toml")
    cases: list[tuple[Any, Request, str]] = [
        (api.status, Request(operation="status", inputs={"run_dir": bad_path}), "inputs.run_dir"),
        (api.checkpoint, Request(operation="checkpoint", inputs={"run_dir": bad_path}), "inputs.run_dir"),
        (api.stop, Request(operation="stop", inputs={"run_dir": bad_path}), "inputs.run_dir"),
        (
            api.export,
            Request(operation="export", inputs={"run_dir": bad_path, "output_dir": valid_out}),
            "inputs.run_dir",
        ),
        (
            api.export,
            Request(operation="export", inputs={"run_dir": valid_dir, "output_dir": bad_path}),
            "inputs.output_dir",
        ),
        (
            api.run,
            Request(operation="run", inputs={"config_path": bad_path, "output_dir": valid_out}),
            "inputs.config_path",
        ),
        (
            api.run,
            Request(operation="run", inputs={"config_path": valid_cfg, "output_dir": bad_path}),
            "inputs.output_dir",
        ),
        (
            api.run,
            Request(operation="run", inputs={"base_dir": bad_path, "config_path": valid_cfg, "output_dir": valid_out}),
            "inputs.base_dir",
        ),
        (
            api.score,
            Request(operation="score", inputs={"config_path": bad_path}),
            "inputs.config_path",
        ),
        (
            api.score,
            Request(operation="score", inputs={"config_path": valid_cfg, "candidate_path": bad_path}),
            "inputs.candidate_path",
        ),
        (
            api.score,
            Request(operation="score", inputs={"base_dir": bad_path, "config_path": valid_cfg}),
            "inputs.base_dir",
        ),
        (
            api.resume,
            Request(operation="resume", inputs={"snapshot_ref": bad_path, "output_dir": valid_out}),
            "inputs.snapshot_ref",
        ),
        (
            api.resume,
            Request(operation="resume", inputs={"run_dir": bad_path, "snapshot_id": "snap_000001", "output_dir": valid_out}),
            "inputs.run_dir",
        ),
        (
            api.resume,
            Request(operation="resume", inputs={"run_dir": valid_dir, "snapshot_id": "snap_000001", "output_dir": bad_path}),
            "inputs.output_dir",
        ),
        (
            api.check,
            Request(operation="check", inputs={"target_operation": "status", "run_dir": bad_path}),
            "inputs.run_dir",
        ),
        (
            api.execute,
            Request(operation="status", inputs={"run_dir": bad_path}),
            "inputs.run_dir",
        ),
    ]
    for fn, req, expected_field in cases:
        with pytest.raises(HallucinationLabError) as ei:
            fn(req)
        d = ei.value.diagnostic
        assert d.code == ErrorCode.USAGE, f"{fn.__name__} got {d.code} for {bad_path!r}"
        assert d.field == expected_field, f"{fn.__name__} got field={d.field!r}, expected {expected_field!r}"
        assert "SECRET_PATH_" not in d.message


@pytest.mark.parametrize("bad_sid", ["bad\x00snap", "bad\ud800snap", Path("snap_000001")])
def test_v10_issue3_resume_snapshot_id_nul_and_surrogate_structured_usage(
    bad_sid: Any,
    tmp_path: Path,
) -> None:
    req = Request(
        operation="resume",
        inputs={"run_dir": str(tmp_path), "snapshot_id": bad_sid, "output_dir": str(tmp_path / "out")},
    )
    for fn in (api.resume, api.execute):
        with pytest.raises(HallucinationLabError) as ei:
            fn(req)
        assert ei.value.diagnostic.code == ErrorCode.USAGE
        assert ei.value.diagnostic.field == "inputs.snapshot_id"

    chk_req = Request(
        operation="check",
        inputs={"target_operation": "resume", "run_dir": str(tmp_path), "snapshot_id": bad_sid},
    )
    with pytest.raises(HallucinationLabError) as ei_chk:
        api.check(chk_req)
    assert ei_chk.value.diagnostic.code == ErrorCode.USAGE
    assert ei_chk.value.diagnostic.field == "inputs.snapshot_id"


def test_v10_issue3_valid_paths_pathlike_surrogateescape_and_cli_parity(tmp_path: Path) -> None:
    # Positive controls: Unicode, spaces, punctuation, valid PathLike, and OS-legal surrogateescape
    # MUST pass Stage 1 USAGE and reach Stage 2 READ (missing) — zero arbitrary character blacklist!
    legal_paths: list[Any] = [
        str(tmp_path / "测试_αβγ_dir"),
        str(tmp_path / "dir with spaces:and?chars*1"),
        _ValidPathLike(str(tmp_path / "via_pathlike_dir")),
        str(tmp_path / "legal_surrogate_\udc80_dir"),
    ]
    for lp in legal_paths:
        with pytest.raises(HallucinationLabError) as ei:
            api.status(Request(operation="status", inputs={"run_dir": lp}))
        assert ei.value.diagnostic.code == ErrorCode.READ, f"Legal path {lp!r} wrongly rejected at {ei.value.diagnostic}"
        assert ei.value.diagnostic.field == "inputs.run_dir"
        assert ei.value.diagnostic.related_ids.get("reason") == "missing"

    # Stage priority preserved: USAGE (NUL output_dir) beats READ (missing config_path)
    with pytest.raises(HallucinationLabError) as ei_prio:
        api.run(
            Request(
                operation="run",
                inputs={"config_path": str(tmp_path / "missing.toml"), "output_dir": "bad\x00out"},
            )
        )
    assert ei_prio.value.diagnostic.code == ErrorCode.USAGE
    assert ei_prio.value.diagnostic.field == "inputs.output_dir"

    # CLI parity for Request NUL path
    rc, rec = _run_cli(["status", "--run-dir", "SECRET_CLI_NUL\x00dir"])
    assert rc == 2
    assert rec["error"]["code"] == "USAGE"
    assert rec["error"]["field"] == "inputs.run_dir"
    assert "SECRET_CLI_NUL" not in json.dumps(rec)

    rc2, rec2 = _run_cli(["run", "--config", "bad\x00.toml", "--output", str(tmp_path / "o"), "--set", "bad_expr"])
    assert rc2 == 2
    assert rec2["error"]["code"] == "USAGE"
    assert rec2["error"]["field"] == "inputs.config_path"


# ---------------------------------------------------------------------------
# 3. Single-Pass Stage 1 USAGE Collector
# ---------------------------------------------------------------------------


def test_v10_issue4a_stage1_no_envelope_early_exit_across_all_ops(tmp_path: Path) -> None:
    valid_out = str(tmp_path / "out")
    valid_cfg = str(tmp_path / "cfg.toml")

    # Envelope + inputs multi-error collection across all 8 ops + execute
    cases: list[tuple[Any, Request, dict[str, Any], str]] = [
        (
            api.status,
            Request(operation="status", inputs={"run_dir": 42}, overrides=None),  # type: ignore[arg-type]
            {},
            "inputs.run_dir",
        ),
        (
            api.checkpoint,
            Request(operation="checkpoint", inputs={"run_dir": 42}, overrides=None),  # type: ignore[arg-type]
            {},
            "inputs.run_dir",
        ),
        (
            api.stop,
            Request(operation="stop", inputs={"run_dir": 42}, overrides=None),  # type: ignore[arg-type]
            {},
            "inputs.run_dir",
        ),
        (
            api.export,
            Request(operation="export", inputs={"run_dir": 42, "output_dir": valid_out}, overrides=None),  # type: ignore[arg-type]
            {},
            "inputs.run_dir",
        ),
        (
            api.run,
            Request(operation="run", inputs={"config_path": "bad\x00.toml", "output_dir": valid_out}, overrides=None),  # type: ignore[arg-type]
            {},
            "inputs.config_path",
        ),
        (
            api.score,
            Request(operation="score", inputs={"config_path": valid_cfg, "candidate_path": 99}, overrides=None),  # type: ignore[arg-type]
            {},
            "inputs.candidate_path",
        ),
        (
            api.resume,
            Request(
                operation="resume",
                inputs={"run_dir": "bad\x00r", "snapshot_id": "s0", "output_dir": valid_out},
                overrides=None,  # type: ignore[arg-type]
            ),
            {},
            "inputs.run_dir",
        ),
        (
            api.check,
            Request(operation="check", inputs={"target_operation": "status", "run_dir": 42}, overrides=None),  # type: ignore[arg-type]
            {},
            "inputs.run_dir",
        ),
        (
            api.execute,
            Request(operation="status", inputs={"run_dir": 42}, overrides=None),  # type: ignore[arg-type]
            {},
            "inputs.run_dir",
        ),
        (
            api.execute,
            Request(operation="status", inputs={"run_dir": 42}, overrides=None),  # type: ignore[arg-type]
            {"extensions": "bad_ext"},
            "extensions",
        ),
    ]
    for fn, req, kwargs, expected_field in cases:
        with pytest.raises(HallucinationLabError) as ei:
            fn(req, **kwargs)
        assert ei.value.diagnostic.code == ErrorCode.USAGE
        assert ei.value.diagnostic.field == expected_field, f"{fn.__name__} got {ei.value.diagnostic.field!r}"

    # api.check and collect_request_usage_errors must agree on non-str key + bad target_op
    req_div = Request(operation="check", inputs={123: "x", "target_operation": "bogus"})  # type: ignore[dict-item]
    collected_div = api.collect_request_usage_errors(req_div)
    assert [k for k, _ in collected_div] == ["inputs", "inputs.target_operation"]
    with pytest.raises(HallucinationLabError) as ei_div:
        api.check(req_div)
    assert ei_div.value.diagnostic.code == ErrorCode.USAGE
    assert ei_div.value.diagnostic.field == "inputs"

    # config=None on run: collects config + inputs.* without crashing on len(config) or duplicating config
    req_cfg_none = Request(
        operation="run",
        inputs={"config_path": "bad\x00.toml", "output_dir": ""},
        config=None,  # type: ignore[arg-type]
        overrides=None,  # type: ignore[arg-type]
    )
    errs_cfg_none = api.collect_request_usage_errors(req_cfg_none)
    keys_cfg_none = [k for k, _ in errs_cfg_none]
    assert keys_cfg_none.count("config") == 1
    assert keys_cfg_none == ["config", "inputs.config_path", "inputs.output_dir", "overrides"]

    # Truly uninspectable container boundaries preserved (no fabricated dependent errors)
    errs_non_req = api.collect_request_usage_errors("not_a_request")  # type: ignore[arg-type]
    assert [k for k, _ in errs_non_req] == ["request"]

    errs_non_req_ext = api.collect_request_usage_errors("not_a_request", extensions="bad")  # type: ignore[arg-type]
    assert [k for k, _ in errs_non_req_ext] == ["extensions", "request"]

    errs_mismatch = api.collect_request_usage_errors(
        Request(operation="status", inputs={"run_dir": "/tmp/x"}),
        expected_operation="run",
    )
    assert [k for k, _ in errs_mismatch] == ["operation"]

    errs_chk_inputs_none = api.collect_request_usage_errors(
        Request(operation="check", inputs=None, overrides=None)  # type: ignore[arg-type]
    )
    assert [k for k, _ in errs_chk_inputs_none] == ["inputs", "overrides"]

    errs_status_inputs_none = api.collect_request_usage_errors(
        Request(operation="status", inputs=None, config={"a": 1}, overrides={"b": 2})  # type: ignore[arg-type]
    )
    assert [k for k, _ in errs_status_inputs_none] == ["config", "inputs", "overrides"]


# ---------------------------------------------------------------------------
# 4. _resolve_extensions Pure-Host Collection & Dependency Rules
# ---------------------------------------------------------------------------


def test_v10_issue4b_resolve_extensions_host_ordering_and_dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_explicit = make_compact_single_state_config(total_steps=1, root_seed=7)
    cfg_explicit["eval"]["loss"] = {
        "id": "custom.eval",
        "version": "1.0.0",
        "params": {},
        "direction": "minimize",
        "comparability_scope": "custom.eval.v1",
    }
    eff_explicit = config.resolve_config(config=cfg_explicit, operation="run").effective

    cfg_default = make_compact_single_state_config(total_steps=1, root_seed=7)
    eff_default = config.resolve_config(config=cfg_default, operation="run").effective

    cfg_custom_opt = copy.deepcopy(cfg_default)
    cfg_custom_opt["optimizer"] = {
        "id": "custom.opt",
        "version": "1.0.0",
        "params": {},
        "state_version": 1,
        "restore_compatibility": "custom.opt.v1",
    }
    eff_custom_opt = config.resolve_config(config=cfg_custom_opt, operation="run").effective

    # Spy subprocess.run to prove pure-host errors fire with ZERO subprocess probes
    probe_calls: list[Any] = []
    real_run = api.subprocess.run
    monkeypatch.setattr(
        api.subprocess,
        "run",
        lambda *a, **k: (probe_calls.append(1), real_run(*a, **k))[1],
    )

    # (a) Explicit loss + explicit eval.loss both missing -> eval.loss
    with pytest.raises(HallucinationLabError) as ei_both:
        api._resolve_extensions(
            effective_cfg=eff_explicit,
            inputs={},
            bindings=None,
            need_opt_loss=True,
            need_optimizer=True,
        )
    assert ei_both.value.diagnostic.code == ErrorCode.CONTRACT
    assert ei_both.value.diagnostic.phase == "extensions.resolve"
    assert ei_both.value.diagnostic.field == "eval.loss"
    assert probe_calls == []

    # Same via public api.check(run)
    with pytest.raises(HallucinationLabError) as ei_pub:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_explicit),
            extensions=None,
            adapter=LoadedParamsShapedCpuAdapter(),
        )
    assert ei_pub.value.diagnostic.code == ErrorCode.CONTRACT
    assert ei_pub.value.diagnostic.phase == "extensions.resolve"
    assert ei_pub.value.diagnostic.field == "eval.loss"

    # (b) Default reuse positive control: no [eval.loss], missing opt_loss -> MUST report loss (never fabricate eval.loss!)
    with pytest.raises(HallucinationLabError) as ei_reuse:
        api._resolve_extensions(
            effective_cfg=eff_default,
            inputs={},
            bindings=None,
            need_opt_loss=True,
            need_optimizer=True,
        )
    assert ei_reuse.value.diagnostic.code == ErrorCode.CONTRACT
    assert ei_reuse.value.diagnostic.phase == "extensions.resolve"
    assert ei_reuse.value.diagnostic.field == "loss"

    # (c) Default reuse + custom optimizer both missing -> loss (< optimizer), never eval.loss
    with pytest.raises(HallucinationLabError) as ei_lo:
        api._resolve_extensions(
            effective_cfg=eff_custom_opt,
            inputs={},
            bindings=None,
            need_opt_loss=True,
            need_optimizer=True,
        )
    assert ei_lo.value.diagnostic.field == "loss"

    # (d) resume: in-process opt_loss instance + explicit eval.loss missing -> eval.loss
    with pytest.raises(HallucinationLabError) as ei_res1:
        api._resolve_extensions(
            effective_cfg=eff_explicit,
            inputs={},
            bindings=ExtensionBindings(opt_loss=object()),  # type: ignore[arg-type]
            need_opt_loss=True,
            need_optimizer=True,
            require_cross_process_locatable=True,
        )
    assert ei_res1.value.diagnostic.field == "eval.loss"

    # (e) resume: in-process opt_loss + in-process eval_loss -> extensions.eval_loss
    with pytest.raises(HallucinationLabError) as ei_res2:
        api._resolve_extensions(
            effective_cfg=eff_explicit,
            inputs={},
            bindings=ExtensionBindings(opt_loss=object(), eval_loss=object()),  # type: ignore[arg-type]
            need_opt_loss=True,
            need_optimizer=True,
            require_cross_process_locatable=True,
        )
    assert ei_res2.value.diagnostic.field == "extensions.eval_loss"

    # (f) resume default reuse (no [eval.loss]): in-process opt_loss only -> extensions.opt_loss (never fabricate eval_loss!)
    with pytest.raises(HallucinationLabError) as ei_res3:
        api._resolve_extensions(
            effective_cfg=eff_default,
            inputs={},
            bindings=ExtensionBindings(opt_loss=object()),  # type: ignore[arg-type]
            need_opt_loss=True,
            need_optimizer=True,
            require_cross_process_locatable=True,
        )
    assert ei_res3.value.diagnostic.field == "extensions.opt_loss"

    # (g) resume: valid ExtensionRef opt_loss + in-process custom optimizer -> extensions.optimizer with 0 probes!
    with pytest.raises(HallucinationLabError) as ei_res4:
        api._resolve_extensions(
            effective_cfg=eff_custom_opt,
            inputs={"loss_impl": PURE_HARD_LOSS_REF},
            bindings=ExtensionBindings(optimizer=object()),  # type: ignore[arg-type]
            need_opt_loss=True,
            need_optimizer=True,
            require_cross_process_locatable=True,
        )
    assert ei_res4.value.diagnostic.field == "extensions.optimizer"
    assert probe_calls == []

    # (h) score with explicit [eval.loss] + only loss_impl supplied -> eval.loss
    with pytest.raises(HallucinationLabError) as ei_score:
        api._resolve_extensions(
            effective_cfg=eff_explicit,
            inputs={"loss_impl": PURE_HARD_LOSS_REF},
            bindings=None,
            need_opt_loss=False,
            need_optimizer=False,
        )
    assert ei_score.value.diagnostic.field == "eval.loss"

    # (i) Direct _resolve_extensions USAGE sorting: invalid loss_impl + invalid eval_loss_impl -> inputs.eval_loss_impl
    with pytest.raises(HallucinationLabError) as ei_usage:
        api._resolve_extensions(
            effective_cfg=eff_explicit,
            inputs={"loss_impl": "bad_syntax", "eval_loss_impl": "also_bad"},
            bindings=None,
            need_opt_loss=True,
            need_optimizer=True,
        )
    assert ei_usage.value.diagnostic.code == ErrorCode.USAGE
    assert ei_usage.value.diagnostic.field == "inputs.eval_loss_impl"

    # (j) No side-effect enumeration: failing eval_loss stops before instantiating opt_loss
    side_effects: list[str] = []
    se_mod = types.ModuleType("_v10_side_effect_mod")

    def _boom_eval(**_p: Any) -> Any:
        side_effects.append("eval")
        raise RuntimeError("boom_eval")

    def _record_opt(**_p: Any) -> Any:
        side_effects.append("opt")
        raise RuntimeError("boom_opt")

    se_mod.boom_eval = _boom_eval  # type: ignore[attr-defined]
    se_mod.record_opt = _record_opt  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "_v10_side_effect_mod", se_mod)
    with pytest.raises(HallucinationLabError) as ei_se:
        api._resolve_extensions(
            effective_cfg=eff_explicit,
            inputs={
                "loss_impl": "_v10_side_effect_mod:record_opt",
                "eval_loss_impl": "_v10_side_effect_mod:boom_eval",
            },
            bindings=None,
            need_opt_loss=True,
            need_optimizer=False,
        )
    assert ei_se.value.diagnostic.code == ErrorCode.CONTRACT
    assert ei_se.value.diagnostic.field == "extensions.eval_loss"
    assert side_effects == ["eval"], f"opt_loss must not run after eval_loss failed: {side_effects}"


# ---------------------------------------------------------------------------
# 5. Clean Locator Probe (-P + Exact Normalized Parent sys.path)
# ---------------------------------------------------------------------------


def test_v10_neon_b1_script_and_dash_p_conflicting_cwd_false_negative_and_shadow_false_positive(
    tmp_path: Path,
) -> None:
    ext_good = tmp_path / "ext_good"
    ext_shadow = tmp_path / "ext_shadow"
    _write_ext_module(ext_good / "b1_conflict_pkg" / "ext_mod.py")
    _write_ext_module(ext_shadow / "b1_conflict_pkg" / "ext_mod.py")

    driver_code = (
        "import importlib.util, json, os, pathlib, sys\n"
        "import hallucination_lab.api as api\n"
        "from hallucination_lab.contracts import ExtensionBindings, ExtensionRef, Request\n"
        "from tests.m4_fixtures.adapter import LoadedParamsShapedCpuAdapter\n"
        "from tests.m4_fixtures.configs import make_compact_single_state_config\n"
        "assert '' not in sys.path, f'Expected no empty cwd entry on sys.path: {sys.path[:3]}'\n"
        "cfg = make_compact_single_state_config(total_steps=1, root_seed=19)\n"
        "adapter = LoadedParamsShapedCpuAdapter()\n"
        "probe_meta = []\n"
        "_orig_run = api.subprocess.run\n"
        "def _spy(*a, **k):\n"
        "    probe_meta.append({'cmd': list(a[0][:3]), 'pp': k.get('env', {}).get('PYTHONPATH')})\n"
        "    return _orig_run(*a, **k)\n"
        "api.subprocess.run = _spy\n"
        "# (1) Conflicting cwd false-negative fix: parent resolves ext_good despite cwd=ext_shadow\n"
        "r_good = api.check(\n"
        "    Request(operation='check', inputs={'target_operation': 'run'}, config=cfg),\n"
        "    extensions=ExtensionBindings(opt_loss=ExtensionRef('b1_conflict_pkg.ext_mod:make_loss')),\n"
        "    adapter=adapter,\n"
        ")\n"
        "# (2) spec_from_file_location shadow false-positive fix: inject cwd shadow into sys.modules\n"
        "shadow_file = pathlib.Path(os.getcwd()) / 'b1_conflict_pkg' / 'ext_mod.py'\n"
        "sp = importlib.util.spec_from_file_location('b1_conflict_pkg.ext_mod', shadow_file)\n"
        "sm = importlib.util.module_from_spec(sp)\n"
        "sp.loader.exec_module(sm)\n"
        "sys.modules['b1_conflict_pkg.ext_mod'] = sm\n"
        "r_shadow = api.check(\n"
        "    Request(operation='check', inputs={'target_operation': 'run'}, config=cfg),\n"
        "    extensions=ExtensionBindings(opt_loss=ExtensionRef('b1_conflict_pkg.ext_mod:make_loss')),\n"
        "    adapter=adapter,\n"
        ")\n"
        "print(json.dumps({\n"
        "    'good_resumable': r_good.payload['resumable'],\n"
        "    'good_locator': r_good.payload['extensions']['opt_loss']['locator'],\n"
        "    'shadow_resumable': r_shadow.payload['resumable'],\n"
        "    'shadow_locator': r_shadow.payload['extensions']['opt_loss']['locator'],\n"
        "    'probe_cmds': [m['cmd'] for m in probe_meta],\n"
        "    'pp_unchanged': all(m['pp'] == os.environ.get('PYTHONPATH') for m in probe_meta),\n"
        "}))\n"
    )
    driver_script = tmp_path / "driver_b1.py"
    driver_script.write_text(driver_code, encoding="utf-8")

    # Test BOTH actual script invocation (python driver.py) AND explicit -P (-P -c) from conflicting cwd!
    for mode, cmd in (
        ("script", [sys.executable, str(driver_script)]),
        ("dash_p", [sys.executable, "-P", "-c", driver_code]),
    ):
        proc = subprocess.run(
            cmd,
            cwd=str(ext_shadow),
            env=_child_env([ext_good]),
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        assert out["good_resumable"] is True, f"[{mode}] false negative: {out}"
        assert out["good_locator"] == "b1_conflict_pkg.ext_mod:make_loss", f"[{mode}] {out}"
        assert out["shadow_resumable"] is False, f"[{mode}] false positive on shadow: {out}"
        assert out["shadow_locator"] is None, f"[{mode}] {out}"
        assert all(c[1:3] == ["-P", "-c"] for c in out["probe_cmds"]), f"[{mode}] missing -P: {out}"
        assert out["pp_unchanged"] is True, f"[{mode}] PYTHONPATH was mutated: {out}"


def test_v10_neon_b1_post_site_packages_precedence_all_directions(tmp_path: Path) -> None:
    early_dir = tmp_path / "early_before_site"
    post_dir = tmp_path / "post_after_site"
    _write_ext_module(early_dir / "b1_prec_pkg" / "mod.py")
    _write_ext_module(post_dir / "b1_prec_pkg" / "mod.py")
    _write_ext_module(post_dir / "b1_post_only_pkg" / "mod.py")

    script = (
        "import importlib.util, json, pathlib, sys\n"
        "import hallucination_lab.api as api\n"
        "from hallucination_lab.contracts import ExtensionBindings, ExtensionRef, Request\n"
        "from tests.m4_fixtures.adapter import LoadedParamsShapedCpuAdapter\n"
        "from tests.m4_fixtures.configs import make_compact_single_state_config\n"
        f"early_dir = {str(early_dir)!r}\n"
        f"post_dir = {str(post_dir)!r}\n"
        "# Place early_dir before site-packages and post_dir strictly AFTER site-packages\n"
        "sys.path.insert(0, early_dir)\n"
        "sys.path.append(post_dir)\n"
        "norm_sp = api._collect_normalized_sys_path()\n"
        "site_idx = next(i for i, p in enumerate(norm_sp) if 'site-packages' in p)\n"
        "early_idx = norm_sp.index(early_dir)\n"
        "post_idx = norm_sp.index(post_dir)\n"
        "assert early_idx < site_idx < post_idx, (early_idx, site_idx, post_idx)\n"
        "cfg = make_compact_single_state_config(total_steps=1, root_seed=23)\n"
        "adapter = LoadedParamsShapedCpuAdapter()\n"
        "# 1) Legitimate post-site-packages module (like editable .pth / sys.path.append)\n"
        "r_post_only = api.check(\n"
        "    Request(operation='check', inputs={'target_operation': 'run'}, config=cfg),\n"
        "    extensions=ExtensionBindings(opt_loss=ExtensionRef('b1_post_only_pkg.mod:make_loss')),\n"
        "    adapter=adapter,\n"
        ")\n"
        "# 2) Earlier-dir module with conflicting post-site-packages duplicate -> MUST NOT be shadowed!\n"
        "r_early = api.check(\n"
        "    Request(operation='check', inputs={'target_operation': 'run'}, config=cfg),\n"
        "    extensions=ExtensionBindings(opt_loss=ExtensionRef('b1_prec_pkg.mod:make_loss')),\n"
        "    adapter=adapter,\n"
        ")\n"
        "# 3) spec_from_file_location loads post_dir duplicate into sys.modules -> MUST reject (early wins)!\n"
        "sp = importlib.util.spec_from_file_location('b1_prec_pkg.mod', pathlib.Path(post_dir) / 'b1_prec_pkg' / 'mod.py')\n"
        "sm = importlib.util.module_from_spec(sp)\n"
        "sp.loader.exec_module(sm)\n"
        "sys.modules['b1_prec_pkg.mod'] = sm\n"
        "r_post_shadow = api.check(\n"
        "    Request(operation='check', inputs={'target_operation': 'run'}, config=cfg),\n"
        "    extensions=ExtensionBindings(opt_loss=ExtensionRef('b1_prec_pkg.mod:make_loss')),\n"
        "    adapter=adapter,\n"
        ")\n"
        "print(json.dumps({\n"
        "    'post_only_resumable': r_post_only.payload['resumable'],\n"
        "    'post_only_loc': r_post_only.payload['extensions']['opt_loss']['locator'],\n"
        "    'early_resumable': r_early.payload['resumable'],\n"
        "    'early_loc': r_early.payload['extensions']['opt_loss']['locator'],\n"
        "    'post_shadow_resumable': r_post_shadow.payload['resumable'],\n"
        "    'post_shadow_loc': r_post_shadow.payload['extensions']['opt_loss']['locator'],\n"
        "}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-P", "-c", script],
        cwd=str(tmp_path),
        env=_child_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out == {
        "post_only_resumable": True,
        "post_only_loc": "b1_post_only_pkg.mod:make_loss",
        "early_resumable": True,
        "early_loc": "b1_prec_pkg.mod:make_loss",
        "post_shadow_resumable": False,
        "post_shadow_loc": None,
    }, f"Unexpected precedence result: {out}"


def test_v10_neon_b1_cold_namespace_batch_relative_empty_and_no_cache(tmp_path: Path) -> None:
    ns_root = tmp_path / "ns_root"
    # Multi-level PEP 420 namespace package (no __init__.py at either level)
    _write_ext_module(ns_root / "b1_cold_ns" / "lvl2" / "mod.py")

    rel_parent = tmp_path / "rel_cwd"
    rel_sub = rel_parent / "rel_ext"
    _write_ext_module(rel_sub / "b1_rel_pkg" / "mod.py")

    cwd_ext_dir = tmp_path / "explicit_empty_cwd"
    _write_ext_module(cwd_ext_dir / "b1_cwd_pkg" / "mod.py")

    # (a) Cold PEP 420 multi-level namespace + alias/closure/partial + single batch probe + env gate + no cache under -P
    script_ns = (
        "import json, os, sys\n"
        "import hallucination_lab.api as api\n"
        "from hallucination_lab.contracts import ExtensionBindings, ExtensionRef, Request\n"
        "from tests.m4_fixtures.adapter import LoadedParamsShapedCpuAdapter\n"
        "from tests.m4_fixtures.configs import make_compact_single_state_config\n"
        "assert '' not in sys.path\n"
        "cfg = make_compact_single_state_config(\n"
        "    total_steps=1, root_seed=29,\n"
        "    eval_loss={'id': 'm4_fixture.pure_hard_loss', 'version': '1.0.0', 'params': {}, "
        "'direction': 'minimize', 'comparability_scope': 'm4_fixture.pure_hard_v1'},\n"
        "    optimizer_id='m4_fixture.obs_momentum', optimizer_version='1.0.0',\n"
        "    optimizer_state_version=1, optimizer_restore_compatibility='m4_fixture.obs_momentum:v1',\n"
        ")\n"
        "adapter = LoadedParamsShapedCpuAdapter()\n"
        "calls = []\n"
        "_orig = api.subprocess.run\n"
        "api.subprocess.run = lambda *a, **k: (calls.append(1), _orig(*a, **k))[1]\n"
        "os.environ['HL_V10_B1_GATE'] = 'ON'\n"
        "r_batch = api.check(\n"
        "    Request(operation='check', inputs={'target_operation': 'run'}, config=cfg),\n"
        "    extensions=ExtensionBindings(\n"
        "        opt_loss=ExtensionRef('b1_cold_ns.lvl2.mod:make_loss_alias'),\n"
        "        eval_loss=ExtensionRef('b1_cold_ns.lvl2.mod:closure_loss'),\n"
        "        optimizer=ExtensionRef('tests.m4_fixtures.extensions:make_obs_momentum_optimizer'),\n"
        "    ),\n"
        "    adapter=adapter,\n"
        ")\n"
        "batch_calls = len(calls)\n"
        "cfg_s = make_compact_single_state_config(total_steps=1, root_seed=29)\n"
        "r_part = api.check(\n"
        "    Request(operation='check', inputs={'target_operation': 'run'}, config=cfg_s),\n"
        "    extensions=ExtensionBindings(opt_loss=ExtensionRef('b1_cold_ns.lvl2.mod:partial_loss')),\n"
        "    adapter=adapter,\n"
        ")\n"
        "r_gate_on = api.check(\n"
        "    Request(operation='check', inputs={'target_operation': 'run'}, config=cfg_s),\n"
        "    extensions=ExtensionBindings(opt_loss=ExtensionRef('b1_cold_ns.lvl2.mod:env_gated_loss')),\n"
        "    adapter=adapter,\n"
        ")\n"
        "os.environ.pop('HL_V10_B1_GATE', None)\n"
        "r_gate_off = api.check(\n"
        "    Request(operation='check', inputs={'target_operation': 'run'}, config=cfg_s),\n"
        "    extensions=ExtensionBindings(opt_loss=ExtensionRef('b1_cold_ns.lvl2.mod:env_gated_loss')),\n"
        "    adapter=adapter,\n"
        ")\n"
        "print(json.dumps({\n"
        "    'batch_resumable': r_batch.payload['resumable'],\n"
        "    'batch_calls': batch_calls,\n"
        "    'part_resumable': r_part.payload['resumable'],\n"
        "    'gate_on': r_gate_on.payload['resumable'],\n"
        "    'gate_off': r_gate_off.payload['resumable'],\n"
        "}))\n"
    )
    proc_ns = subprocess.run(
        [sys.executable, "-P", "-c", script_ns],
        cwd=str(tmp_path),
        env=_child_env([ns_root]),
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert json.loads(proc_ns.stdout.strip().splitlines()[-1]) == {
        "batch_resumable": True,
        "batch_calls": 1,
        "part_resumable": True,
        "gate_on": True,
        "gate_off": False,
    }

    # (b) Relative entry on parent sys.path resolved against parent cwd
    script_rel = (
        "import json, sys\n"
        "import hallucination_lab.api as api\n"
        "from hallucination_lab.contracts import ExtensionBindings, ExtensionRef, Request\n"
        "from tests.m4_fixtures.adapter import LoadedParamsShapedCpuAdapter\n"
        "from tests.m4_fixtures.configs import make_compact_single_state_config\n"
        "sys.path.append('rel_ext')\n"
        "cfg = make_compact_single_state_config(total_steps=1, root_seed=31)\n"
        "rec = api.check(\n"
        "    Request(operation='check', inputs={'target_operation': 'run'}, config=cfg),\n"
        "    extensions=ExtensionBindings(opt_loss=ExtensionRef('b1_rel_pkg.mod:make_loss')),\n"
        "    adapter=LoadedParamsShapedCpuAdapter(),\n"
        ")\n"
        "print(json.dumps({'resumable': rec.payload['resumable'], 'loc': rec.payload['extensions']['opt_loss']['locator']}))\n"
    )
    proc_rel = subprocess.run(
        [sys.executable, "-P", "-c", script_rel],
        cwd=str(rel_parent),
        env=_child_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert json.loads(proc_rel.stdout.strip().splitlines()[-1]) == {
        "resumable": True,
        "loc": "b1_rel_pkg.mod:make_loss",
    }

    # (c) Explicit "" present in parent sys.path resolves to parent cwd in exact order
    script_empty = (
        "import json, sys\n"
        "import hallucination_lab.api as api\n"
        "from hallucination_lab.contracts import ExtensionBindings, ExtensionRef, Request\n"
        "from tests.m4_fixtures.adapter import LoadedParamsShapedCpuAdapter\n"
        "from tests.m4_fixtures.configs import make_compact_single_state_config\n"
        "assert '' in sys.path\n"
        "cfg = make_compact_single_state_config(total_steps=1, root_seed=33)\n"
        "rec = api.check(\n"
        "    Request(operation='check', inputs={'target_operation': 'run'}, config=cfg),\n"
        "    extensions=ExtensionBindings(opt_loss=ExtensionRef('b1_cwd_pkg.mod:make_loss')),\n"
        "    adapter=LoadedParamsShapedCpuAdapter(),\n"
        ")\n"
        "print(json.dumps({'resumable': rec.payload['resumable'], 'loc': rec.payload['extensions']['opt_loss']['locator']}))\n"
    )
    proc_empty = subprocess.run(
        [sys.executable, "-c", script_empty],
        cwd=str(cwd_ext_dir),
        env=_child_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert json.loads(proc_empty.stdout.strip().splitlines()[-1]) == {
        "resumable": True,
        "loc": "b1_cwd_pkg.mod:make_loss",
    }
