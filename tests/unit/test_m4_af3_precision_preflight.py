"""Bounded CPU unit/contract tests for default AF3 precision preflight (M4).

Verifies:
1. Default AF3 (``adapter=None``) rejects unsupported precision policies (``fp64_unit``
   and standalone ``float64`` fields) at weightless preflight with ``ErrorCode.CONFIG``
   (CLI exit 2), ``phase="config.merged"``, exact lexicographically first ``precision.*``
   field, strictly BEFORE ``CONTRACT``, ``DESTINATION``, weight-content reads, and JAX/AF3
   imports, with zero destination directory/file writes across ``check(run)``, ``run``,
   ``check(score)``, ``score``, ``check(resume)``, and ``resume``.
2. ``USAGE`` and ``READ`` (both top-level declared sources AND missing/unreadable
   ``model.weights_path``) still precede ``precision.*`` ``CONFIG`` (never masked), while
   readable ``model.weights_path`` performs only existence/permission open+close with zero
   weight-content bytes read.
3. Same-stage lexicographical field priority (``model.weights_path`` < ``optimizer.params.*``
   < ``precision.model_compute_dtype`` < ``precision.model_weights_storage_dtype`` <
   ``precision.output_dtype`` < ``precision.param_dtype``), including the float32-compute vs
   storage cross-constraint preceding ``output_dtype``/``param_dtype``, is exact.
4. Explicit compatible custom FP64 adapters continue to pass ``check`` / ``run`` /
   ``score`` / ``resume`` (even with ``weights_path=None`` or nonexistent weights path),
   valid default-AF3 profiles (``native_af3``, ``fp32_verification``) stay unaffected,
   and secondary validation in ``AF3Adapter`` remains active.
"""

from __future__ import annotations

import builtins
import copy
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from typing import Any

import pytest

import hallucination_lab.api as api
import hallucination_lab.cli as cli
from hallucination_lab.contracts import (
    ErrorCode,
    ExtensionBindings,
    ExtensionRef,
    HallucinationLabError,
    PrecisionPolicy,
    Request,
    RunStatus,
    find_af3_precision_policy_violation,
    validate_af3_precision_policy_contract,
)
from tests.unit.test_m4_reports_runtime_api_cli import (
    _LoadedParamsOnlyAdapter,
    _example_extensions,
    _make_base_config,
)
from tests.unit.test_m4_repair_v6_runtime import (
    _tree_hashes,
    _write_minimal_toml_config,
)


REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_cli(
    argv: list[str],
    *,
    extensions: ExtensionBindings | None = None,
    adapter: Any = None,
) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    rc = cli.main(argv, extensions=extensions, adapter=adapter, stdout=out, stderr=err)
    return rc, out.getvalue(), err.getvalue()


def _policy_dict(pol: PrecisionPolicy) -> dict[str, Any]:
    return {
        "param_dtype": pol.param_dtype,
        "model_weights_storage_dtype": pol.model_weights_storage_dtype,
        "model_compute_dtype": pol.model_compute_dtype,
        "output_dtype": pol.output_dtype,
        "loss_dtype": pol.loss_dtype,
        "matmul_precision": pol.matmul_precision,
        "flash_attention_implementation": pol.flash_attention_implementation,
        "use_glu_kernel": pol.use_glu_kernel,
        "index_dtype": pol.index_dtype,
        "mask_dtype": pol.mask_dtype,
    }


def _make_cfg(
    *,
    policy: PrecisionPolicy,
    weights_path: str | None,
    steps: int = 2,
) -> dict[str, Any]:
    cfg = _make_base_config(
        steps=steps,
        param_dtype=policy.param_dtype,
        weights_path=weights_path,
    )
    cfg["precision"] = _policy_dict(policy)
    return cfg


class _NoReadFileProxy:
    """File proxy permitting read-only open/close permission check while forbidding any byte reads."""

    def __init__(self, inner: Any, target: Path) -> None:
        self._inner = inner
        self._target = target

    def __enter__(self) -> _NoReadFileProxy:
        self._inner.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        return self._inner.__exit__(exc_type, exc, tb)

    def close(self) -> None:
        self._inner.close()

    def _forbid(self, op: str) -> Any:
        raise AssertionError(f"Weights file contents must NOT be read ({op}) during preflight: {self._target}")

    def read(self, *args: Any, **kwargs: Any) -> Any:
        return self._forbid("read")

    def read1(self, *args: Any, **kwargs: Any) -> Any:
        return self._forbid("read1")

    def readinto(self, *args: Any, **kwargs: Any) -> Any:
        return self._forbid("readinto")

    def readline(self, *args: Any, **kwargs: Any) -> Any:
        return self._forbid("readline")

    def readlines(self, *args: Any, **kwargs: Any) -> Any:
        return self._forbid("readlines")

    def __iter__(self) -> Any:
        return self._forbid("__iter__")


def _guard_weights_contents_not_read(
    monkeypatch: pytest.MonkeyPatch,
    weights_path: Path,
) -> None:
    """Permit existence/permission open+close on ``weights_path`` while forbidding any content read."""
    target = weights_path.resolve()
    orig_builtin_open = builtins.open
    orig_path_open = Path.open

    def _matches(file_arg: Any) -> bool:
        if isinstance(file_arg, (str, os.PathLike)):
            try:
                return Path(os.fspath(file_arg)).resolve() == target
            except OSError:
                return False
        return False

    def _guarded_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        handle = orig_builtin_open(file, *args, **kwargs)
        if _matches(file):
            return _NoReadFileProxy(handle, target)
        return handle

    def _guarded_path_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        handle = orig_path_open(self, *args, **kwargs)
        if _matches(self):
            return _NoReadFileProxy(handle, target)
        return handle

    monkeypatch.setattr(builtins, "open", _guarded_open)
    monkeypatch.setattr(Path, "open", _guarded_path_open)


def _construct_raw_precision_policy(
    *,
    param_dtype: str,
    model_weights_storage_dtype: str,
    model_compute_dtype: str,
    output_dtype: str,
    loss_dtype: str = "float32",
) -> PrecisionPolicy:
    """Construct a digest-valid PrecisionPolicy bypassing __post_init__ to test cross-field lexical ordering."""
    pol = object.__new__(PrecisionPolicy)
    object.__setattr__(pol, "param_dtype", param_dtype)
    object.__setattr__(pol, "model_weights_storage_dtype", model_weights_storage_dtype)
    object.__setattr__(pol, "model_compute_dtype", model_compute_dtype)
    object.__setattr__(pol, "output_dtype", output_dtype)
    object.__setattr__(pol, "loss_dtype", loss_dtype)
    object.__setattr__(pol, "matmul_precision", "default")
    object.__setattr__(pol, "flash_attention_implementation", "triton")
    object.__setattr__(pol, "use_glu_kernel", True)
    object.__setattr__(pol, "index_dtype", "int32")
    object.__setattr__(pol, "mask_dtype", "bool")
    object.__setattr__(pol, "version", 1)
    object.__setattr__(pol, "policy_digest", pol.compute_digest())
    return pol


# ---------------------------------------------------------------------------
# 1. Single source of truth, lexical cross-rule, secondary guard, zero JAX import
# ---------------------------------------------------------------------------

def test_default_af3_precision_single_source_secondary_adapter_and_zero_jax_import(
    tmp_path: Path,
) -> None:
    """Stdlib validator reports exact lexical field, AF3Adapter secondary guard stays active, preflight imports 0 JAX."""
    cases: list[tuple[str, PrecisionPolicy, str]] = [
        ("fp64_unit", PrecisionPolicy.fp64_unit(), "precision.model_compute_dtype"),
        (
            "standalone_compute_f64",
            PrecisionPolicy(model_compute_dtype="float64"),
            "precision.model_compute_dtype",
        ),
        (
            "standalone_storage_f64_with_fp32_compute",
            PrecisionPolicy(
                param_dtype="float32",
                model_weights_storage_dtype="float64",
                model_compute_dtype="float32",
                output_dtype="float32",
                loss_dtype="float32",
            ),
            "precision.model_weights_storage_dtype",
        ),
        (
            "cross_compute32_storage_native_mixed_with_output_and_param_f64_lexical",
            _construct_raw_precision_policy(
                param_dtype="float64",
                model_weights_storage_dtype="native_mixed_bf16_fp32",
                model_compute_dtype="float32",
                output_dtype="float64",
                loss_dtype="float32",
            ),
            "precision.model_weights_storage_dtype",
        ),
        (
            "standalone_output_f64",
            PrecisionPolicy(
                param_dtype="float32",
                model_weights_storage_dtype="float32",
                model_compute_dtype="float32",
                output_dtype="float64",
                loss_dtype="float32",
            ),
            "precision.output_dtype",
        ),
        (
            "standalone_param_f64",
            PrecisionPolicy(
                param_dtype="float64",
                model_weights_storage_dtype="float32",
                model_compute_dtype="float32",
                output_dtype="float32",
                loss_dtype="float32",
            ),
            "precision.param_dtype",
        ),
        (
            "multi_output_and_param_f64_lexical",
            PrecisionPolicy(
                param_dtype="float64",
                model_weights_storage_dtype="float32",
                model_compute_dtype="float32",
                output_dtype="float64",
                loss_dtype="float32",
            ),
            "precision.output_dtype",
        ),
    ]
    for label, pol, expected_field in cases:
        viol = find_af3_precision_policy_violation(pol)
        assert viol is not None, label
        assert viol[0] == expected_field, (label, viol)
        with pytest.raises(ValueError) as ei_c:
            validate_af3_precision_policy_contract(pol)
        assert str(ei_c.value) == viol[1], label

    # Explicitly assert the cross-constraint message for compute32 + native_mixed + output/param f64
    cross_viol = find_af3_precision_policy_violation(cases[3][1])
    assert cross_viol == (
        "precision.model_weights_storage_dtype",
        "AF3Adapter float32 compute requires model_weights_storage_dtype='float32'.",
    )

    # Valid AF3 profiles pass cleanly
    for valid_pol in (PrecisionPolicy.native_af3(), PrecisionPolicy.fp32_verification()):
        assert find_af3_precision_policy_violation(valid_pol) is None
        validate_af3_precision_policy_contract(valid_pol)

    # Secondary validation in AF3Adapter.from_weights / load_af3_distogram_params stays intact
    from hallucination_lab.core import af3_adapter

    nonexistent_weights = tmp_path / "never_read_weights.bin"
    for label, pol, _field in cases[:2]:
        with pytest.raises(ValueError, match="model_compute_dtype"):
            af3_adapter.AF3Adapter.from_weights(nonexistent_weights, pol)
        with pytest.raises(ValueError, match="model_compute_dtype"):
            af3_adapter.load_af3_distogram_params(nonexistent_weights, pol)

    # Fresh subprocess: rejecting fp64_unit on adapter=None imports ZERO jax/numpy/af3_adapter
    dummy_weights = tmp_path / "dummy_weights.bin"
    dummy_weights.write_bytes(b"corrupt-not-af3-bytes")
    cfg = _make_cfg(policy=PrecisionPolicy.fp64_unit(), weights_path=str(dummy_weights), steps=1)
    toml_path = _write_minimal_toml_config(tmp_path / "fp64_unit.toml", cfg)
    out_dir = tmp_path / "subproc_out_never_created"

    script = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT / "src")!r})
import hallucination_lab.api as api
from hallucination_lab.contracts import ErrorCode, HallucinationLabError, Request

for req in [
    Request(operation="check", inputs={{"target_operation": "run", "config_path": {str(toml_path)!r}, "output_dir": {str(out_dir)!r}}}),
    Request(operation="run", inputs={{"config_path": {str(toml_path)!r}, "output_dir": {str(out_dir)!r}}}),
    Request(operation="check", inputs={{"target_operation": "score", "config_path": {str(toml_path)!r}, "candidate": {{"var_seqs": {{"binder": "ACDE"}}}}}}),
    Request(operation="score", inputs={{"config_path": {str(toml_path)!r}, "candidate": {{"var_seqs": {{"binder": "ACDE"}}}}}}),
]:
    try:
        api.execute(req, extensions=None, adapter=None)
    except HallucinationLabError as exc:
        assert exc.diagnostic.code == ErrorCode.CONFIG, exc.diagnostic
        assert exc.diagnostic.phase == "config.merged", exc.diagnostic
        assert exc.diagnostic.field == "precision.model_compute_dtype", exc.diagnostic
    else:
        raise AssertionError(f"Expected CONFIG rejection for {{req.operation}}")

for forbidden in ("jax", "numpy", "hallucination_lab.core.af3_adapter"):
    assert forbidden not in sys.modules, f"Forbidden eager import during stdlib preflight: {{forbidden}}"
print("STDLIB_PREFLIGHT_ZERO_JAX_OK")
"""
    env = {k: v for k, v in os.environ.items() if k != "JAX_ENABLE_X64"}
    env["JAX_PLATFORMS"] = "cpu"
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "STDLIB_PREFLIGHT_ZERO_JAX_OK" in proc.stdout
    assert not out_dir.exists()


# ---------------------------------------------------------------------------
# 2. check(run) & run: Rejection category/field, precedence, zero content reads/writes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("label", "policy", "expected_field"),
    [
        ("fp64_unit", PrecisionPolicy.fp64_unit(), "precision.model_compute_dtype"),
        ("compute_f64", PrecisionPolicy(model_compute_dtype="float64"), "precision.model_compute_dtype"),
        (
            "storage_f64_fp32_compute",
            PrecisionPolicy(
                param_dtype="float32",
                model_weights_storage_dtype="float64",
                model_compute_dtype="float32",
                output_dtype="float32",
                loss_dtype="float32",
            ),
            "precision.model_weights_storage_dtype",
        ),
        (
            "output_f64",
            PrecisionPolicy(
                param_dtype="float32",
                model_weights_storage_dtype="float32",
                model_compute_dtype="float32",
                output_dtype="float64",
                loss_dtype="float32",
            ),
            "precision.output_dtype",
        ),
        (
            "param_f64",
            PrecisionPolicy(
                param_dtype="float64",
                model_weights_storage_dtype="float32",
                model_compute_dtype="float32",
                output_dtype="float32",
                loss_dtype="float32",
            ),
            "precision.param_dtype",
        ),
        (
            "output_and_param_f64_lexical",
            PrecisionPolicy(
                param_dtype="float64",
                model_weights_storage_dtype="float32",
                model_compute_dtype="float32",
                output_dtype="float64",
                loss_dtype="float32",
            ),
            "precision.output_dtype",
        ),
    ],
)
def test_default_af3_run_and_check_run_reject_unsupported_precision_api_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    policy: PrecisionPolicy,
    expected_field: str,
) -> None:
    """Default AF3 check(run) & run reject unsupported precision as CONFIG before CONTRACT/DESTINATION/weights read."""
    dummy_weights = tmp_path / f"weights_{label}.bin"
    dummy_weights.write_bytes(b"corrupt-non-af3-payload")
    existing_dest = tmp_path / f"existing_{label}"
    existing_dest.mkdir()
    absent_dest = tmp_path / f"absent_{label}"

    cfg = _make_cfg(policy=policy, weights_path=str(dummy_weights), steps=2)
    toml_path = _write_minimal_toml_config(tmp_path / f"{label}.toml", cfg)

    _guard_weights_contents_not_read(monkeypatch, dummy_weights)

    # API check(run) & run: missing extensions (CONTRACT) + existing output_dir (DESTINATION) -> CONFIG wins
    for req in (
        Request(
            operation="check",
            inputs={"target_operation": "run", "output_dir": str(existing_dest)},
            config=copy.deepcopy(cfg),
        ),
        Request(
            operation="run",
            inputs={"output_dir": str(existing_dest)},
            config=copy.deepcopy(cfg),
        ),
        Request(
            operation="run",
            inputs={"output_dir": str(absent_dest)},
            config=copy.deepcopy(cfg),
        ),
    ):
        with pytest.raises(HallucinationLabError) as ei:
            api.execute(req, extensions=None, adapter=None)
        assert ei.value.diagnostic.code == ErrorCode.CONFIG, label
        assert ei.value.diagnostic.phase == "config.merged", label
        assert ei.value.diagnostic.field == expected_field, label

    # CLI check(run) & run parity: exit 2, empty stdout, single safe JSON Receipt on stderr
    for argv in (
        ["check", "--operation", "run", "--config", str(toml_path), "--output", str(existing_dest)],
        ["run", "--config", str(toml_path), "--output", str(existing_dest)],
        ["run", "--config", str(toml_path), "--output", str(absent_dest)],
    ):
        rc, out, err = _run_cli(argv, extensions=None, adapter=None)
        assert rc == 2 and out == "", (label, rc, out, err)
        doc = json.loads(err)
        assert doc["error"]["code"] == "CONFIG", (label, doc)
        assert doc["error"]["phase"] == "config.merged", (label, doc)
        assert doc["error"]["field"] == expected_field, (label, doc)

    assert not absent_dest.exists()


def test_default_af3_run_precedence_usage_read_weights_and_same_stage_lexical_order(
    tmp_path: Path,
) -> None:
    """USAGE and READ (config_path + missing/unreadable weights_path) beat precision.* CONFIG; lexical order holds."""
    dummy_weights = tmp_path / "weights.bin"
    dummy_weights.write_bytes(b"placeholder")
    cfg_f64 = _make_cfg(policy=PrecisionPolicy.fp64_unit(), weights_path=str(dummy_weights), steps=2)
    toml_path = _write_minimal_toml_config(tmp_path / "f64.toml", cfg_f64)

    # 1. USAGE (colliding extension declarations) beats READ & CONFIG
    with pytest.raises(HallucinationLabError) as ei_usage:
        api.check(
            Request(
                operation="check",
                inputs={"target_operation": "run", "config_path": str(toml_path), "loss_impl": "a.b:c"},
            ),
            extensions=ExtensionBindings(opt_loss=ExtensionRef("a.b:d")),
            adapter=None,
        )
    assert ei_usage.value.diagnostic.code == ErrorCode.USAGE
    assert ei_usage.value.diagnostic.field == "inputs.loss_impl"

    # 2. Top-level READ (missing config_path) beats CONFIG
    with pytest.raises(HallucinationLabError) as ei_read:
        api.run(
            Request(
                operation="run",
                inputs={"config_path": str(tmp_path / "missing.toml"), "output_dir": str(tmp_path / "no_out")},
                overrides={"precision": {"model_compute_dtype": "float64"}},
            ),
            adapter=None,
        )
    assert ei_read.value.diagnostic.code == ErrorCode.READ
    assert ei_read.value.diagnostic.field == "inputs.config_path"

    # 3. Missing model.weights_path on disk (READ) MUST NOT be masked by unsupported precision.* (CONFIG)!
    missing_weights = tmp_path / "does_not_exist_af3.bin"
    cfg_missing_w_f64 = _make_cfg(policy=PrecisionPolicy.fp64_unit(), weights_path=str(missing_weights), steps=2)
    missing_w_toml = _write_minimal_toml_config(tmp_path / "missing_w_f64.toml", cfg_missing_w_f64)
    absent_dest = tmp_path / "absent_missing_w"
    for req in (
        Request(operation="check", inputs={"target_operation": "run"}, config=copy.deepcopy(cfg_missing_w_f64)),
        Request(operation="run", inputs={"output_dir": str(absent_dest)}, config=copy.deepcopy(cfg_missing_w_f64)),
    ):
        with pytest.raises(HallucinationLabError) as ei_mw_read:
            api.execute(req, extensions=None, adapter=None)
        assert ei_mw_read.value.diagnostic.code == ErrorCode.READ
        assert ei_mw_read.value.diagnostic.field == "model.weights_path"
        assert ei_mw_read.value.diagnostic.related_ids.get("reason") == "missing"

    rc_mw, out_mw, err_mw = _run_cli(["check", "--operation", "run", "--config", str(missing_w_toml)])
    assert rc_mw == 3 and out_mw == ""
    doc_mw = json.loads(err_mw)
    assert doc_mw["error"]["code"] == "READ"
    assert doc_mw["error"]["field"] == "model.weights_path"
    assert not absent_dest.exists()

    # 4. Unreadable (permission denied) model.weights_path (READ) also beats unsupported precision.* (CONFIG)
    if os.geteuid() != 0:
        unreadable_w = tmp_path / "unreadable_af3.bin"
        unreadable_w.write_bytes(b"secret")
        os.chmod(unreadable_w, 0)
        try:
            cfg_perm_f64 = _make_cfg(policy=PrecisionPolicy.fp64_unit(), weights_path=str(unreadable_w), steps=2)
            with pytest.raises(HallucinationLabError) as ei_perm:
                api.check(
                    Request(operation="check", inputs={"target_operation": "run"}, config=cfg_perm_f64),
                    extensions=None,
                    adapter=None,
                )
            assert ei_perm.value.diagnostic.code == ErrorCode.READ
            assert ei_perm.value.diagnostic.field == "model.weights_path"
            assert ei_perm.value.diagnostic.related_ids.get("reason") == "permission"
        finally:
            os.chmod(unreadable_w, stat.S_IRUSR | stat.S_IWUSR)

    # 5. Same-stage CONFIG lexical order: model.weights_path (None) < precision.model_compute_dtype
    cfg_no_weights_f64 = _make_cfg(policy=PrecisionPolicy.fp64_unit(), weights_path=None, steps=2)
    with pytest.raises(HallucinationLabError) as ei_mw:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_no_weights_f64),
            extensions=None,
            adapter=None,
        )
    assert ei_mw.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_mw.value.diagnostic.phase == "config.merged"
    assert ei_mw.value.diagnostic.field == "model.weights_path"

    # 6. Same-stage CONFIG lexical order: optimizer.params.b2 < precision.output_dtype
    pol_bf_out_f64 = PrecisionPolicy(
        param_dtype="bfloat16",
        model_weights_storage_dtype="native_mixed_bf16_fp32",
        model_compute_dtype="bfloat16",
        output_dtype="float64",
        loss_dtype="float32",
    )
    cfg_opt_vs_prec = _make_cfg(policy=pol_bf_out_f64, weights_path=str(dummy_weights), steps=2)
    cfg_opt_vs_prec["optimizer"] = {"id": "hallucination_lab.adam", "version": "1.0.0", "params": {"learning_rate": 0.1}}
    with pytest.raises(HallucinationLabError) as ei_opt:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_opt_vs_prec),
            extensions=None,
            adapter=None,
        )
    assert ei_opt.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_opt.value.diagnostic.phase == "config.merged"
    assert ei_opt.value.diagnostic.field == "optimizer.params.b2"


# ---------------------------------------------------------------------------
# 3. check(score) & score: Rejection category/field, precedence, zero content reads
# ---------------------------------------------------------------------------

def test_default_af3_score_and_check_score_reject_fp64_before_contract_and_weights(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default AF3 check(score) & score reject fp64_unit and standalone float64 fields as CONFIG."""
    dummy_weights = tmp_path / "score_weights.bin"
    dummy_weights.write_bytes(b"corrupt-non-af3-payload")
    cand = {"var_seqs": {"binder": "ACDE"}}

    _guard_weights_contents_not_read(monkeypatch, dummy_weights)

    for label, policy, expected_field in (
        ("fp64_unit", PrecisionPolicy.fp64_unit(), "precision.model_compute_dtype"),
        ("compute_f64", PrecisionPolicy(model_compute_dtype="float64"), "precision.model_compute_dtype"),
        (
            "output_f64",
            PrecisionPolicy(
                param_dtype="float32",
                model_weights_storage_dtype="float32",
                model_compute_dtype="float32",
                output_dtype="float64",
                loss_dtype="float32",
            ),
            "precision.output_dtype",
        ),
        (
            "param_f64",
            PrecisionPolicy(
                param_dtype="float64",
                model_weights_storage_dtype="float32",
                model_compute_dtype="float32",
                output_dtype="float32",
                loss_dtype="float32",
            ),
            "precision.param_dtype",
        ),
    ):
        cfg = _make_cfg(policy=policy, weights_path=str(dummy_weights), steps=1)
        toml_path = _write_minimal_toml_config(tmp_path / f"score_{label}.toml", cfg)

        # API check(score) & score with extensions=None (CONTRACT) -> CONFIG wins
        for req in (
            Request(
                operation="check",
                inputs={"target_operation": "score", "candidate": cand},
                config=copy.deepcopy(cfg),
            ),
            Request(
                operation="score",
                inputs={"candidate": cand},
                config=copy.deepcopy(cfg),
            ),
        ):
            with pytest.raises(HallucinationLabError) as ei:
                api.execute(req, extensions=None, adapter=None)
            assert ei.value.diagnostic.code == ErrorCode.CONFIG, label
            assert ei.value.diagnostic.phase == "config.merged", label
            assert ei.value.diagnostic.field == expected_field, label

        # CLI check(score) & score parity
        for argv in (
            ["check", "--operation", "score", "--config", str(toml_path), "--var-seq", "binder=ACDE"],
            ["score", "--config", str(toml_path), "--var-seq", "binder=ACDE"],
        ):
            rc, out, err = _run_cli(argv, extensions=None, adapter=None)
            assert rc == 2 and out == "", (label, rc, out, err)
            doc = json.loads(err)
            assert doc["error"]["code"] == "CONFIG", (label, doc)
            assert doc["error"]["phase"] == "config.merged", (label, doc)
            assert doc["error"]["field"] == expected_field, (label, doc)

    # Missing weights_path on score (READ) beats precision.* CONFIG (never masked)
    cfg_missing_w = _make_cfg(
        policy=PrecisionPolicy.fp64_unit(),
        weights_path=str(tmp_path / "missing_score_weights.bin"),
        steps=1,
    )
    with pytest.raises(HallucinationLabError) as ei_w_read:
        api.score(Request(operation="score", inputs={"candidate": cand}, config=cfg_missing_w), adapter=None)
    assert ei_w_read.value.diagnostic.code == ErrorCode.READ
    assert ei_w_read.value.diagnostic.field == "model.weights_path"

    # Top-level READ (missing candidate_path) still beats CONFIG (precision.*)
    cfg_f64 = _make_cfg(policy=PrecisionPolicy.fp64_unit(), weights_path=str(dummy_weights), steps=1)
    with pytest.raises(HallucinationLabError) as ei_read:
        api.score(
            Request(
                operation="score",
                inputs={"candidate_path": str(tmp_path / "missing_cand.json")},
                config=cfg_f64,
            ),
            extensions=None,
            adapter=None,
        )
    assert ei_read.value.diagnostic.code == ErrorCode.READ
    assert ei_read.value.diagnostic.field == "inputs.candidate_path"

    # Candidate CONFIG (inputs.candidate < precision.*) still beats precision.*
    with pytest.raises(HallucinationLabError) as ei_cand:
        api.check(
            Request(
                operation="check",
                inputs={"target_operation": "score", "candidate": {"bad_key": 1}},
                config=cfg_f64,
            ),
            extensions=None,
            adapter=None,
        )
    assert ei_cand.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_cand.value.diagnostic.field is not None and ei_cand.value.diagnostic.field.startswith("inputs.candidate")


# ---------------------------------------------------------------------------
# 4. check(resume) & resume: Rejection before CONTRACT/DESTINATION/weights + READ precedence
# ---------------------------------------------------------------------------

def test_default_af3_resume_and_check_resume_reject_fp64_before_contract_dest_weights(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default AF3 check(resume) & resume reject fp64_unit snapshots as CONFIG before CONTRACT/DESTINATION/weights."""
    dummy_weights = tmp_path / "resume_weights.bin"
    dummy_weights.write_bytes(b"corrupt-non-af3-payload")
    pol_f64 = PrecisionPolicy.fp64_unit()
    cfg_f64 = _make_cfg(policy=pol_f64, weights_path=str(dummy_weights), steps=3)
    parent_dir = tmp_path / "parent_fp64"

    def _on_fwd(call_n: int) -> None:
        if call_n == 1:
            api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(parent_dir)}))
            api.stop(Request(operation="stop", inputs={"run_dir": str(parent_dir)}))

    parent_adapter = _LoadedParamsOnlyAdapter(precision_policy=pol_f64, on_forward_call=_on_fwd)
    r_parent = api.run(
        Request(operation="run", inputs={"output_dir": str(parent_dir)}, config=cfg_f64),
        extensions=_example_extensions(),
        adapter=parent_adapter,
    )
    assert r_parent.run_status == RunStatus.STOPPED
    snap_id = r_parent.payload["snapshots"][0]["snapshot_id"]
    parent_hashes_before = _tree_hashes(parent_dir)

    existing_dest = tmp_path / "existing_resume_dest"
    existing_dest.mkdir()
    absent_dest = tmp_path / "absent_resume_dest"

    _guard_weights_contents_not_read(monkeypatch, dummy_weights)

    # API check(resume) & resume with adapter=None, extensions=None (CONTRACT), existing/absent output_dir (DESTINATION)
    for req in (
        Request(
            operation="check",
            inputs={
                "target_operation": "resume",
                "run_dir": str(parent_dir),
                "snapshot_id": snap_id,
                "output_dir": str(existing_dest),
            },
        ),
        Request(
            operation="resume",
            inputs={
                "run_dir": str(parent_dir),
                "snapshot_id": snap_id,
                "output_dir": str(existing_dest),
            },
        ),
        Request(
            operation="resume",
            inputs={
                "run_dir": str(parent_dir),
                "snapshot_id": snap_id,
                "output_dir": str(absent_dest),
            },
        ),
    ):
        with pytest.raises(HallucinationLabError) as ei:
            api.execute(req, extensions=None, adapter=None)
        assert ei.value.diagnostic.code == ErrorCode.CONFIG
        assert ei.value.diagnostic.phase == "config.merged"
        assert ei.value.diagnostic.field == "precision.model_compute_dtype"

    # CLI check(resume) & resume parity (exit 2 CONFIG, zero writes)
    for argv in (
        [
            "check",
            "--operation",
            "resume",
            "--run-dir",
            str(parent_dir),
            "--snapshot-id",
            snap_id,
            "--output",
            str(existing_dest),
        ],
        [
            "resume",
            "--run-dir",
            str(parent_dir),
            "--snapshot-id",
            snap_id,
            "--output",
            str(absent_dest),
        ],
    ):
        rc, out, err = _run_cli(argv, extensions=None, adapter=None)
        assert rc == 2 and out == "", (argv, rc, out, err)
        doc = json.loads(err)
        assert doc["error"]["code"] == "CONFIG"
        assert doc["error"]["phase"] == "config.merged"
        assert doc["error"]["field"] == "precision.model_compute_dtype"

    assert not absent_dest.exists()
    assert _tree_hashes(parent_dir) == parent_hashes_before

    # Precedence on resume: USAGE and top-level READ still beat CONFIG
    with pytest.raises(HallucinationLabError) as ei_usage:
        api.check(
            Request(
                operation="check",
                inputs={
                    "target_operation": "resume",
                    "run_dir": str(parent_dir),
                    "snapshot_id": snap_id,
                    "loss_impl": "a.b:c",
                },
            ),
            extensions=ExtensionBindings(opt_loss=ExtensionRef("a.b:d")),
            adapter=None,
        )
    assert ei_usage.value.diagnostic.code == ErrorCode.USAGE
    assert ei_usage.value.diagnostic.field == "inputs.loss_impl"

    with pytest.raises(HallucinationLabError) as ei_read:
        api.resume(
            Request(
                operation="resume",
                inputs={
                    "run_dir": str(tmp_path / "missing_parent_dir"),
                    "snapshot_id": snap_id,
                    "output_dir": str(existing_dest),
                },
            ),
            adapter=None,
        )
    assert ei_read.value.diagnostic.code == ErrorCode.READ

    # If the snapshot weights file is removed, READ (model.weights_path) beats precision.* CONFIG under adapter=None
    dummy_weights.unlink()
    with pytest.raises(HallucinationLabError) as ei_w_gone:
        api.check(
            Request(
                operation="check",
                inputs={
                    "target_operation": "resume",
                    "run_dir": str(parent_dir),
                    "snapshot_id": snap_id,
                },
            ),
            extensions=None,
            adapter=None,
        )
    assert ei_w_gone.value.diagnostic.code == ErrorCode.READ
    assert ei_w_gone.value.diagnostic.field == "model.weights_path"
    assert ei_w_gone.value.diagnostic.related_ids.get("reason") == "missing"

    # Explicit compatible custom FP64 adapter STILL resumes cleanly even after weights file is removed!
    child_custom = tmp_path / "child_custom_fp64_no_weights"
    res_ok = api.resume(
        Request(
            operation="resume",
            inputs={
                "run_dir": str(parent_dir),
                "snapshot_id": snap_id,
                "output_dir": str(child_custom),
            },
        ),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(precision_policy=pol_f64),
    )
    assert res_ok.run_status == RunStatus.COMPLETED


# ---------------------------------------------------------------------------
# 5. Positive controls: custom FP64 adapter & valid default-AF3 preflight
# ---------------------------------------------------------------------------

def test_custom_fp64_adapter_positive_controls_and_valid_default_af3_preflight(
    tmp_path: Path,
) -> None:
    """Explicit compatible custom FP64 adapter passes check/run/score/resume; valid AF3 profiles pass adapter=None."""
    pol_f64 = PrecisionPolicy.fp64_unit()
    exts = _example_extensions()
    custom_fp64 = _LoadedParamsOnlyAdapter(precision_policy=pol_f64)
    # Explicit custom FP64 adapter works with weights_path=None AND nonexistent weights_path
    cfg_f64 = _make_cfg(policy=pol_f64, weights_path=None, steps=3)
    cfg_f64_nonexist_w = _make_cfg(
        policy=pol_f64,
        weights_path=str(tmp_path / "unused_nonexistent_weights.bin"),
        steps=3,
    )

    # 1. Custom FP64: check(run), check(score), score
    for cfg_case in (cfg_f64, cfg_f64_nonexist_w):
        chk_run = api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_case),
            extensions=exts,
            adapter=custom_fp64,
        )
        assert chk_run.payload["ok"] is True

    cand = {"var_seqs": {"binder": "ACDE"}}
    chk_score = api.check(
        Request(operation="check", inputs={"target_operation": "score", "candidate": cand}, config=cfg_f64),
        extensions=exts,
        adapter=custom_fp64,
    )
    assert chk_score.payload["ok"] is True

    scored = api.score(
        Request(operation="score", inputs={"candidate": cand}, config=cfg_f64),
        extensions=exts,
        adapter=custom_fp64,
    )
    assert scored.payload["eval_score"] is not None

    # 2. Custom FP64: run -> checkpoint + stop -> check(resume) -> resume COMPLETED
    parent_dir = tmp_path / "custom_fp64_parent"

    def _on_fwd(call_n: int) -> None:
        if call_n == 1:
            api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(parent_dir)}))
            api.stop(Request(operation="stop", inputs={"run_dir": str(parent_dir)}))

    r_parent = api.run(
        Request(operation="run", inputs={"output_dir": str(parent_dir)}, config=cfg_f64),
        extensions=exts,
        adapter=_LoadedParamsOnlyAdapter(precision_policy=pol_f64, on_forward_call=_on_fwd),
    )
    assert r_parent.run_status == RunStatus.STOPPED
    snap_id = r_parent.payload["snapshots"][0]["snapshot_id"]

    chk_res = api.check(
        Request(
            operation="check",
            inputs={"target_operation": "resume", "run_dir": str(parent_dir), "snapshot_id": snap_id},
        ),
        extensions=exts,
        adapter=_LoadedParamsOnlyAdapter(precision_policy=pol_f64),
    )
    assert chk_res.payload["ok"] is True

    child_dir = tmp_path / "custom_fp64_child"
    r_res = api.resume(
        Request(
            operation="resume",
            inputs={
                "run_dir": str(parent_dir),
                "snapshot_id": snap_id,
                "output_dir": str(child_dir),
            },
        ),
        extensions=exts,
        adapter=_LoadedParamsOnlyAdapter(precision_policy=pol_f64),
    )
    assert r_res.run_status == RunStatus.COMPLETED

    # 3. Valid default-AF3 profiles (native_af3, fp32_verification) STILL pass check(run) & check(score) with adapter=None
    dummy_weights = tmp_path / "valid_af3_dummy.bin"
    dummy_weights.write_bytes(b"placeholder-weights")
    for valid_pol in (PrecisionPolicy.native_af3(), PrecisionPolicy.fp32_verification()):
        cfg_ok = _make_cfg(policy=valid_pol, weights_path=str(dummy_weights), steps=2)
        rec_run = api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_ok),
            extensions=exts,
            adapter=None,
        )
        assert rec_run.payload["ok"] is True
        rec_score = api.check(
            Request(operation="check", inputs={"target_operation": "score", "candidate": cand}, config=cfg_ok),
            extensions=exts,
            adapter=None,
        )
        assert rec_score.payload["ok"] is True


# ---------------------------------------------------------------------------
# 6. Problem external READ paths precede default AF3 precision CONFIG & self-contained resume
# ---------------------------------------------------------------------------

def _attach_problem_external_path(
    cfg: dict[str, Any],
    kind: str,
    target_path: Path,
) -> str:
    """Attach one schema-valid problem external file path and return its canonical diagnostic field."""
    state0 = cfg["problem"]["states"][0]
    chain0 = state0["chains"][0]
    if kind == "init_vars_path":
        cfg["problem"]["init_vars_path"] = str(target_path)
        return "problem.init_vars_path"
    if kind == "state_user_ccd_path":
        state0["user_ccd_path"] = str(target_path)
        return "problem.states[0].user_ccd_path"
    if kind == "paired_msa_path":
        chain0["paired_msa_path"] = str(target_path)
        return "problem.states[0].chains[0].paired_msa_path"
    if kind == "unpaired_msa_path":
        chain0["unpaired_msa_path"] = str(target_path)
        return "problem.states[0].chains[0].unpaired_msa_path"
    if kind == "template_mmcif_path":
        chain0["templates"] = [
            {
                "mmcif_path": str(target_path),
                "query_indices": [0, 1],
                "template_indices": [0, 1],
            }
        ]
        return "problem.states[0].chains[0].templates[0].mmcif_path"
    if kind == "ligand_user_ccd_path":
        lig_idx = len(state0["chains"])
        state0["chains"].append(
            {
                "chain_id": "L",
                "business_entity_id": "lig_ent",
                "copy_index": 1,
                "kind": "ligand",
                "ligand_kind": "user_ccd",
                "ccd_ids": ["MYL"],
                "user_ccd_path": str(target_path),
            }
        )
        return f"problem.states[0].chains[{lig_idx}].user_ccd_path"
    if kind == "reference_coordinates_path":
        state0["reference_structures"] = {
            "native_ref": {"coordinates_path": str(target_path)},
        }
        return "problem.states[0].reference_structures.<name>.coordinates_path"
    raise ValueError(f"Unknown path kind: {kind}")


@pytest.mark.parametrize(
    "path_kind",
    [
        "init_vars_path",
        "state_user_ccd_path",
        "paired_msa_path",
        "unpaired_msa_path",
        "template_mmcif_path",
        "ligand_user_ccd_path",
        "reference_coordinates_path",
    ],
)
def test_default_af3_problem_external_read_beats_unsupported_precision_all_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path_kind: str,
) -> None:
    """Missing problem external path (READ) MUST beat default AF3 precision CONFIG across all 7 path types."""
    dummy_weights = tmp_path / f"weights_{path_kind}.bin"
    dummy_weights.write_bytes(b"corrupt-non-af3-payload")
    missing_file = tmp_path / f"missing_{path_kind}.dat"
    absent_dest = tmp_path / f"absent_dest_{path_kind}"
    cand = {"var_seqs": {"binder": "ACDE"}}

    # Standalone model_compute_dtype="float64" rejection + readable weights
    cfg = _make_cfg(
        policy=PrecisionPolicy(model_compute_dtype="float64"),
        weights_path=str(dummy_weights),
        steps=2,
    )
    expected_field = _attach_problem_external_path(cfg, path_kind, missing_file)

    _guard_weights_contents_not_read(monkeypatch, dummy_weights)

    for req in (
        Request(
            operation="check",
            inputs={"target_operation": "run", "output_dir": str(absent_dest)},
            config=copy.deepcopy(cfg),
        ),
        Request(
            operation="run",
            inputs={"output_dir": str(absent_dest)},
            config=copy.deepcopy(cfg),
        ),
        Request(
            operation="check",
            inputs={"target_operation": "score", "candidate": cand},
            config=copy.deepcopy(cfg),
        ),
        Request(
            operation="score",
            inputs={"candidate": cand},
            config=copy.deepcopy(cfg),
        ),
    ):
        with pytest.raises(HallucinationLabError) as ei:
            api.execute(req, extensions=None, adapter=None)
        assert ei.value.diagnostic.code == ErrorCode.READ, (path_kind, req.operation, ei.value.diagnostic)
        assert ei.value.diagnostic.field == expected_field, (path_kind, req.operation, ei.value.diagnostic)
        assert ei.value.diagnostic.related_ids.get("reason") == "missing"

    assert not absent_dest.exists()

    # Once the external file exists & is readable, precision.* CONFIG fires cleanly with zero weight reads
    missing_file.write_bytes(b"placeholder-non-empty")
    with pytest.raises(HallucinationLabError) as ei_cfg:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=copy.deepcopy(cfg)),
            extensions=None,
            adapter=None,
        )
    assert ei_cfg.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_cfg.value.diagnostic.phase == "config.merged"
    assert ei_cfg.value.diagnostic.field == "precision.model_compute_dtype"


def test_default_af3_multiple_read_fields_lexical_order_unreadable_and_zero_jax_import(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify READ ordering (model.weights_path < problem.*), unreadable permission, wpath=None vs READ, and 0 JAX."""
    dummy_weights = tmp_path / "weights_lex.bin"
    dummy_weights.write_bytes(b"placeholder")
    _guard_weights_contents_not_read(monkeypatch, dummy_weights)

    # 1. Missing model.weights_path + missing problem.init_vars_path + missing unpaired_msa_path -> model.weights_path wins
    cfg_all = _make_cfg(
        policy=PrecisionPolicy.fp64_unit(),
        weights_path=str(tmp_path / "missing_weights.bin"),
        steps=2,
    )
    _attach_problem_external_path(cfg_all, "init_vars_path", tmp_path / "missing_iv.json")
    _attach_problem_external_path(cfg_all, "unpaired_msa_path", tmp_path / "missing_unp.a3m")
    with pytest.raises(HallucinationLabError) as ei_mw:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=cfg_all), adapter=None)
    assert ei_mw.value.diagnostic.code == ErrorCode.READ
    assert ei_mw.value.diagnostic.field == "model.weights_path"

    # 2. Readable weights + missing init_vars_path + missing unpaired_msa_path -> problem.init_vars_path wins
    cfg_prob = copy.deepcopy(cfg_all)
    cfg_prob["model"]["weights_path"] = str(dummy_weights)
    with pytest.raises(HallucinationLabError) as ei_iv:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=cfg_prob), adapter=None)
    assert ei_iv.value.diagnostic.code == ErrorCode.READ
    assert ei_iv.value.diagnostic.field == "problem.init_vars_path"

    # 3. Readable weights + missing paired_msa_path + missing unpaired_msa_path -> paired_msa_path wins
    cfg_msa = _make_cfg(policy=PrecisionPolicy(model_compute_dtype="float64"), weights_path=str(dummy_weights), steps=2)
    _attach_problem_external_path(cfg_msa, "paired_msa_path", tmp_path / "missing_paired.a3m")
    _attach_problem_external_path(cfg_msa, "unpaired_msa_path", tmp_path / "missing_unpaired.a3m")
    with pytest.raises(HallucinationLabError) as ei_pair:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=cfg_msa), adapter=None)
    assert ei_pair.value.diagnostic.code == ErrorCode.READ
    assert ei_pair.value.diagnostic.field == "problem.states[0].chains[0].paired_msa_path"

    # 4. model.weights_path=None (CONFIG) + missing unpaired_msa_path (READ) -> READ beats CONFIG
    cfg_none_w = _make_cfg(policy=PrecisionPolicy.fp64_unit(), weights_path=None, steps=2)
    _attach_problem_external_path(cfg_none_w, "unpaired_msa_path", tmp_path / "missing_unp_none_w.a3m")
    with pytest.raises(HallucinationLabError) as ei_none_w:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=cfg_none_w), adapter=None)
    assert ei_none_w.value.diagnostic.code == ErrorCode.READ
    assert ei_none_w.value.diagnostic.field == "problem.states[0].chains[0].unpaired_msa_path"

    # 5. Unreadable (chmod 000) unpaired_msa_path (READ permission) beats precision CONFIG (API + CLI exit 3)
    if os.geteuid() != 0:
        unreadable_msa = tmp_path / "unreadable.a3m"
        unreadable_msa.write_text(">q\nACDE\n", encoding="utf-8")
        os.chmod(unreadable_msa, 0)
        try:
            cfg_perm = _make_cfg(
                policy=PrecisionPolicy(model_compute_dtype="float64"),
                weights_path=str(dummy_weights),
                steps=2,
            )
            _attach_problem_external_path(cfg_perm, "unpaired_msa_path", unreadable_msa)
            with pytest.raises(HallucinationLabError) as ei_perm:
                api.check(Request(operation="check", inputs={"target_operation": "run"}, config=cfg_perm), adapter=None)
            assert ei_perm.value.diagnostic.code == ErrorCode.READ
            assert ei_perm.value.diagnostic.field == "problem.states[0].chains[0].unpaired_msa_path"
            assert ei_perm.value.diagnostic.related_ids.get("reason") == "permission"

            perm_toml = _write_minimal_toml_config(tmp_path / "perm_msa.toml", cfg_perm)
            rc, out, err = _run_cli(["check", "--operation", "run", "--config", str(perm_toml)])
            assert rc == 3 and out == ""
            doc = json.loads(err)
            assert doc["error"]["code"] == "READ"
            assert doc["error"]["field"] == "problem.states[0].chains[0].unpaired_msa_path"
        finally:
            os.chmod(unreadable_msa, stat.S_IRUSR | stat.S_IWUSR)

    # 6. Fresh subprocess: missing unpaired_msa_path + readable weights + model_compute_dtype="float64" -> READ with 0 JAX/NumPy import
    cfg_sub = _make_cfg(
        policy=PrecisionPolicy(model_compute_dtype="float64"),
        weights_path=str(dummy_weights),
        steps=1,
    )
    _attach_problem_external_path(cfg_sub, "unpaired_msa_path", tmp_path / "sub_missing.a3m")
    sub_toml = _write_minimal_toml_config(tmp_path / "sub_missing_msa.toml", cfg_sub)
    script = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT / "src")!r})
import hallucination_lab.api as api
from hallucination_lab.contracts import ErrorCode, HallucinationLabError, Request

try:
    api.check(
        Request(operation="check", inputs={{"target_operation": "run", "config_path": {str(sub_toml)!r}}}),
        adapter=None,
    )
except HallucinationLabError as exc:
    assert exc.diagnostic.code == ErrorCode.READ, exc.diagnostic
    assert exc.diagnostic.field == "problem.states[0].chains[0].unpaired_msa_path", exc.diagnostic
else:
    raise AssertionError("Expected READ error")

for forbidden in ("jax", "numpy", "hallucination_lab.core.af3_adapter"):
    assert forbidden not in sys.modules, f"Unexpected eager import: {{forbidden}}"
print("PROBLEM_READ_PREFLIGHT_ZERO_JAX_OK")
"""
    env = {k: v for k, v in os.environ.items() if k != "JAX_ENABLE_X64"}
    env["JAX_PLATFORMS"] = "cpu"
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "PROBLEM_READ_PREFLIGHT_ZERO_JAX_OK" in proc.stdout


def test_self_contained_resume_ignores_deleted_external_msa_and_preserves_custom_fp64(
    tmp_path: Path,
) -> None:
    """Self-contained resume MUST NOT require original external MSA files after snapshot archival."""
    exts = _example_extensions()
    dummy_weights = tmp_path / "sc_resume_weights.bin"
    dummy_weights.write_bytes(b"placeholder-weights")

    # 1. Valid default AF3 policy (fp32_verification) with external unpaired_msa_path -> delete MSA -> check(resume, adapter=None) PASSES
    pol_fp32 = PrecisionPolicy.fp32_verification()
    cfg_fp32 = _make_cfg(policy=pol_fp32, weights_path=str(dummy_weights), steps=3)
    chain0_seq = str(cfg_fp32["problem"]["states"][0]["chains"][0]["sequence"])
    hit_seq = "A" * len(chain0_seq)
    msa_text = f">query\n{chain0_seq}\n>hit1\n{hit_seq}\n"
    msa_fp32 = tmp_path / "orig_fp32.a3m"
    msa_fp32.write_text(msa_text, encoding="utf-8")
    cfg_fp32["problem"]["states"][0]["chains"][0]["unpaired_msa_path"] = str(msa_fp32)
    parent_fp32 = tmp_path / "parent_sc_fp32"

    def _on_fwd_fp32(call_n: int) -> None:
        if call_n == 1:
            api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(parent_fp32)}))
            api.stop(Request(operation="stop", inputs={"run_dir": str(parent_fp32)}))

    r_p32 = api.run(
        Request(operation="run", inputs={"output_dir": str(parent_fp32)}, config=cfg_fp32),
        extensions=exts,
        adapter=_LoadedParamsOnlyAdapter(precision_policy=pol_fp32, on_forward_call=_on_fwd_fp32),
    )
    assert r_p32.run_status == RunStatus.STOPPED
    snap_fp32 = r_p32.payload["snapshots"][0]["snapshot_id"]
    msa_fp32.unlink()  # Delete original external MSA file

    chk_sc_af3 = api.check(
        Request(
            operation="check",
            inputs={"target_operation": "resume", "run_dir": str(parent_fp32), "snapshot_id": snap_fp32},
        ),
        extensions=exts,
        adapter=None,
    )
    assert chk_sc_af3.payload["ok"] is True

    # 2. Custom FP64 parent with external unpaired_msa_path -> delete MSA ->
    #    - default AF3 (adapter=None) rejects CONFIG(precision.model_compute_dtype), NOT READ(unpaired_msa_path);
    #    - compatible custom FP64 adapter resumes to COMPLETED cleanly (even after deleting weights_path too).
    msa_fp64 = tmp_path / "orig_fp64.a3m"
    msa_fp64.write_text(msa_text, encoding="utf-8")
    pol_f64 = PrecisionPolicy.fp64_unit()
    cfg_f64 = _make_cfg(policy=pol_f64, weights_path=str(dummy_weights), steps=3)
    cfg_f64["problem"]["states"][0]["chains"][0]["unpaired_msa_path"] = str(msa_fp64)
    parent_f64 = tmp_path / "parent_sc_fp64"

    def _on_fwd_f64(call_n: int) -> None:
        if call_n == 1:
            api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(parent_f64)}))
            api.stop(Request(operation="stop", inputs={"run_dir": str(parent_f64)}))

    r_p64 = api.run(
        Request(operation="run", inputs={"output_dir": str(parent_f64)}, config=cfg_f64),
        extensions=exts,
        adapter=_LoadedParamsOnlyAdapter(precision_policy=pol_f64, on_forward_call=_on_fwd_f64),
    )
    assert r_p64.run_status == RunStatus.STOPPED
    snap_f64 = r_p64.payload["snapshots"][0]["snapshot_id"]
    msa_fp64.unlink()

    with pytest.raises(HallucinationLabError) as ei_af3:
        api.check(
            Request(
                operation="check",
                inputs={"target_operation": "resume", "run_dir": str(parent_f64), "snapshot_id": snap_f64},
            ),
            extensions=None,
            adapter=None,
        )
    assert ei_af3.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_af3.value.diagnostic.phase == "config.merged"
    assert ei_af3.value.diagnostic.field == "precision.model_compute_dtype"

    dummy_weights.unlink()
    child_f64 = tmp_path / "child_sc_fp64"
    res_f64 = api.resume(
        Request(
            operation="resume",
            inputs={
                "run_dir": str(parent_f64),
                "snapshot_id": snap_f64,
                "output_dir": str(child_f64),
            },
        ),
        extensions=exts,
        adapter=_LoadedParamsOnlyAdapter(precision_policy=pol_f64),
    )
    assert res_f64.run_status == RunStatus.COMPLETED




def test_read_precedes_merged_sgd_nesterov_and_other_merged_semantic_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Counterexamples #1a/#1b/#1c (M1 §5): declared external READ beats unrelated base/overrides/merged CONFIG.

    Verifies across built-in hallucination_lab.sgd:
    - config.merged: params={"nesterov": True} (omitting momentum -> defaults 0.0 at merge);
    - config.base: explicit params={"nesterov": True, "momentum": 0.0};
    - config.overrides: base momentum=0.9 + overrides params={"nesterov": True, "momentum": 0.0};
    - unrelated non-SGD errors (base run.total_steps=-1, merged fixed MSA crop < num_msa);
    - override-resolved effective paths (init_vars clearing init_vars_path; override origin_dir);
    - container/path-structure blockers still failing early in exact base -> overrides CONFIG order.
    """
    dummy_weights = tmp_path / "dummy_weights_ce1.bin"
    dummy_weights.write_bytes(b"weights-must-not-be-read")
    missing_msa = tmp_path / "missing_ce1.a3m"
    absent_dest = tmp_path / "dest_ce1_never_created"
    custom_adapter = _LoadedParamsOnlyAdapter(precision_policy=PrecisionPolicy.native_af3())

    _guard_weights_contents_not_read(monkeypatch, dummy_weights)

    # 1a. config.merged: built-in SGD omitting momentum (defaults 0.0 at merge) + missing MSA -> READ
    cfg_merged = _make_cfg(policy=PrecisionPolicy.native_af3(), weights_path=str(dummy_weights), steps=2)
    cfg_merged["optimizer"] = {"id": "hallucination_lab.sgd", "version": "1.0.0", "params": {"nesterov": True}}
    cfg_merged["problem"]["states"][0]["chains"][0]["unpaired_msa_path"] = str(missing_msa)
    toml_merged = _write_minimal_toml_config(tmp_path / "ce1_merged_sgd.toml", cfg_merged)

    # 1b. config.base: explicit params={"nesterov": True, "momentum": 0.0} + missing MSA -> READ
    cfg_base = _make_cfg(policy=PrecisionPolicy.native_af3(), weights_path=str(dummy_weights), steps=2)
    cfg_base["optimizer"] = {
        "id": "hallucination_lab.sgd",
        "version": "1.0.0",
        "params": {"nesterov": True, "momentum": 0.0},
    }
    cfg_base["problem"]["states"][0]["chains"][0]["unpaired_msa_path"] = str(missing_msa)
    toml_base = _write_minimal_toml_config(tmp_path / "ce1_base_sgd.toml", cfg_base)

    # 1c. config.overrides: valid base SGD (momentum=0.9) + overrides nesterov=True, momentum=0.0 + missing MSA -> READ
    cfg_ov_base = _make_cfg(policy=PrecisionPolicy.native_af3(), weights_path=str(dummy_weights), steps=2)
    cfg_ov_base["optimizer"] = {"id": "hallucination_lab.sgd", "version": "1.0.0", "params": {"momentum": 0.9}}
    cfg_ov_base["problem"]["states"][0]["chains"][0]["unpaired_msa_path"] = str(missing_msa)
    toml_ov_base = _write_minimal_toml_config(tmp_path / "ce1_ov_base_sgd.toml", cfg_ov_base)
    bad_sgd_override = {"optimizer": {"params": {"nesterov": True, "momentum": 0.0}}}

    for label, c_doc, ov_doc, toml_p, extra_cli in (
        ("merged", cfg_merged, {}, toml_merged, []),
        ("base", cfg_base, {}, toml_base, []),
        (
            "overrides",
            cfg_ov_base,
            bad_sgd_override,
            toml_ov_base,
            ["--set", "optimizer.params.nesterov=true", "--set", "optimizer.params.momentum=0.0"],
        ),
    ):
        for active_adapter in (None, custom_adapter):
            for req in (
                Request(
                    operation="check",
                    inputs={"target_operation": "run"},
                    config=copy.deepcopy(c_doc),
                    overrides=copy.deepcopy(ov_doc),
                ),
                Request(
                    operation="run",
                    inputs={"output_dir": str(absent_dest)},
                    config=copy.deepcopy(c_doc),
                    overrides=copy.deepcopy(ov_doc),
                ),
            ):
                with pytest.raises(HallucinationLabError) as ei:
                    api.execute(req, extensions=None, adapter=active_adapter)
                assert ei.value.diagnostic.code == ErrorCode.READ, label
                assert ei.value.diagnostic.field == "problem.states[0].chains[0].unpaired_msa_path", label

        for argv in (
            ["check", "--operation", "run", "--config", str(toml_p), *extra_cli],
            ["run", "--config", str(toml_p), "--output", str(absent_dest), *extra_cli],
        ):
            rc, out, err = _run_cli(argv, extensions=None, adapter=None)
            assert rc == 3 and out == "", (label, rc, out, err)
            doc = json.loads(err)
            assert doc["error"]["code"] == "READ", (label, doc)
            assert doc["error"]["field"] == "problem.states[0].chains[0].unpaired_msa_path", (label, doc)

    assert not absent_dest.exists()

    # Other problem external path kinds (template mmcif_path, init_vars_path) beat base/merged SGD nesterov
    for path_kind, expected_field in (
        ("template_mmcif_path", "problem.states[0].chains[0].templates[0].mmcif_path"),
        ("init_vars_path", "problem.init_vars_path"),
    ):
        cfg_other = _make_cfg(policy=PrecisionPolicy.native_af3(), weights_path=str(dummy_weights), steps=2)
        cfg_other["optimizer"] = {
            "id": "hallucination_lab.sgd",
            "version": "1.0.0",
            "params": {"nesterov": True, "momentum": 0.0},
        }
        _attach_problem_external_path(cfg_other, path_kind, str(tmp_path / f"missing_ce1_{path_kind}"))
        with pytest.raises(HallucinationLabError) as ei_other:
            api.check(
                Request(operation="check", inputs={"target_operation": "run"}, config=cfg_other),
                extensions=None,
                adapter=None,
            )
        assert ei_other.value.diagnostic.code == ErrorCode.READ, path_kind
        assert ei_other.value.diagnostic.field == expected_field, path_kind

    # Unrelated non-SGD errors (base run.seed=-1, merged fixed MSA crop < num_msa) also yield to missing MSA READ
    cfg_bad_run = _make_cfg(policy=PrecisionPolicy.native_af3(), weights_path=str(dummy_weights), steps=2)
    cfg_bad_run["run"]["seed"] = -5
    cfg_bad_run["problem"]["states"][0]["chains"][0]["unpaired_msa_path"] = str(missing_msa)
    with pytest.raises(HallucinationLabError) as ei_bad_run:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=cfg_bad_run), adapter=None)
    assert ei_bad_run.value.diagnostic.code == ErrorCode.READ
    assert ei_bad_run.value.diagnostic.field == "problem.states[0].chains[0].unpaired_msa_path"

    cfg_crop = _make_cfg(policy=PrecisionPolicy.native_af3(), weights_path=str(dummy_weights), steps=2)
    cfg_crop["model"]["msa_sampling"] = "fixed"
    cfg_crop["model"]["num_msa"] = 16
    cfg_crop["problem"]["states"][0]["msa_crop_size"] = 8
    cfg_crop["problem"]["states"][0]["chains"][0]["unpaired_msa_path"] = str(missing_msa)
    with pytest.raises(HallucinationLabError) as ei_crop:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=cfg_crop), adapter=None)
    assert ei_crop.value.diagnostic.code == ErrorCode.READ
    assert ei_crop.value.diagnostic.field == "problem.states[0].chains[0].unpaired_msa_path"

    # Missing model.weights_path + base/merged SGD nesterov:
    # - default AF3 (adapter=None) -> READ(model.weights_path)
    # - explicit custom adapter -> ignores weights_path and reports CONFIG(optimizer.params.nesterov)
    for expected_phase, sgd_params in (
        ("config.base", {"nesterov": True, "momentum": 0.0}),
        ("config.merged", {"nesterov": True}),
    ):
        cfg_miss_w = _make_cfg(
            policy=PrecisionPolicy.native_af3(),
            weights_path=str(tmp_path / "missing_ce1_weights.bin"),
            steps=2,
        )
        cfg_miss_w["optimizer"] = {"id": "hallucination_lab.sgd", "version": "1.0.0", "params": sgd_params}
        with pytest.raises(HallucinationLabError) as ei_mw_af3:
            api.check(
                Request(operation="check", inputs={"target_operation": "run"}, config=copy.deepcopy(cfg_miss_w)),
                extensions=None,
                adapter=None,
            )
        assert ei_mw_af3.value.diagnostic.code == ErrorCode.READ
        assert ei_mw_af3.value.diagnostic.field == "model.weights_path"

        with pytest.raises(HallucinationLabError) as ei_mw_custom:
            api.check(
                Request(operation="check", inputs={"target_operation": "run"}, config=copy.deepcopy(cfg_miss_w)),
                extensions=None,
                adapter=custom_adapter,
            )
        assert ei_mw_custom.value.diagnostic.code == ErrorCode.CONFIG
        assert ei_mw_custom.value.diagnostic.phase == expected_phase
        assert ei_mw_custom.value.diagnostic.field == "optimizer.params.nesterov"

    # Override clears mutually-exclusive base init_vars_path -> READ does NOT spuriously check cleared path
    cfg_iv_cleared = _make_cfg(policy=PrecisionPolicy.native_af3(), weights_path=str(dummy_weights), steps=2)
    cfg_iv_cleared["optimizer"] = {"id": "hallucination_lab.sgd", "version": "1.0.0", "params": {"momentum": 0.9}}
    cfg_iv_cleared["problem"]["init_vars_path"] = str(tmp_path / "missing_overridden_init_vars.json")
    with pytest.raises(HallucinationLabError) as ei_cleared:
        api.check(
            Request(
                operation="check",
                inputs={"target_operation": "run"},
                config=cfg_iv_cleared,
                overrides={
                    "problem": {"init_vars": {"binder": [[0.0] * 20] * 4}},
                    "optimizer": {"params": {"nesterov": True, "momentum": 0.0}},
                },
            ),
            adapter=None,
        )
    assert ei_cleared.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_cleared.value.diagnostic.phase == "config.overrides"
    assert ei_cleared.value.diagnostic.field == "optimizer.params.nesterov"

    # Override relative path resolves against override base_dir (not config_path.parent)
    cfg_dir = tmp_path / "cfg_origin"
    ov_dir = tmp_path / "ov_origin"
    cfg_dir.mkdir()
    ov_dir.mkdir()
    (cfg_dir / "rel_w.bin").write_bytes(b"exists-only-in-cfg-origin")
    cfg_rel = _make_cfg(policy=PrecisionPolicy.native_af3(), weights_path="rel_w.bin", steps=2)
    cfg_rel["optimizer"] = {"id": "hallucination_lab.sgd", "version": "1.0.0", "params": {"momentum": 0.9}}
    toml_rel = _write_minimal_toml_config(cfg_dir / "rel_cfg.toml", cfg_rel)
    with pytest.raises(HallucinationLabError) as ei_rel:
        api.check(
            Request(
                operation="check",
                inputs={"target_operation": "run", "config_path": str(toml_rel), "base_dir": str(ov_dir)},
                overrides={
                    "model": {"weights_path": "rel_w.bin"},
                    "optimizer": {"params": {"nesterov": True, "momentum": 0.0}},
                },
            ),
            adapter=None,
        )
    assert ei_rel.value.diagnostic.code == ErrorCode.READ
    assert ei_rel.value.diagnostic.field == "model.weights_path"

    # Once the MSA file exists and is readable, exact CONFIG sub-stage (base / overrides / merged) surfaces
    missing_msa.write_text(">q\nACDE\n", encoding="utf-8")
    for expected_phase, c_doc, ov_doc, toml_p, extra_cli in (
        ("config.merged", cfg_merged, {}, toml_merged, []),
        ("config.base", cfg_base, {}, toml_base, []),
        (
            "config.overrides",
            cfg_ov_base,
            bad_sgd_override,
            toml_ov_base,
            ["--set", "optimizer.params.nesterov=true", "--set", "optimizer.params.momentum=0.0"],
        ),
    ):
        for req in (
            Request(
                operation="check",
                inputs={"target_operation": "run"},
                config=copy.deepcopy(c_doc),
                overrides=copy.deepcopy(ov_doc),
            ),
            Request(
                operation="run",
                inputs={"output_dir": str(absent_dest)},
                config=copy.deepcopy(c_doc),
                overrides=copy.deepcopy(ov_doc),
            ),
        ):
            with pytest.raises(HallucinationLabError) as ei_cfg:
                api.execute(req, extensions=None, adapter=None)
            assert ei_cfg.value.diagnostic.code == ErrorCode.CONFIG, expected_phase
            assert ei_cfg.value.diagnostic.phase == expected_phase, expected_phase
            assert ei_cfg.value.diagnostic.field == "optimizer.params.nesterov", expected_phase

        rc2, out2, err2 = _run_cli(
            ["check", "--operation", "run", "--config", str(toml_p), *extra_cli],
            extensions=None,
            adapter=None,
        )
        assert rc2 == 2 and out2 == "", (expected_phase, rc2, out2, err2)
        doc2 = json.loads(err2)
        assert doc2["error"]["code"] == "CONFIG", (expected_phase, doc2)
        assert doc2["error"]["phase"] == expected_phase, (expected_phase, doc2)
        assert doc2["error"]["field"] == "optimizer.params.nesterov", (expected_phase, doc2)


def test_score_read_precedes_malformed_candidate_var_seqs_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Counterexample #2 (M1 §5): score/check(score) external READ precedes candidate & unrelated CONFIG.

    With a schema-valid config (or unrelated config.base error), readable weights_path, missing external
    MSA (or reference/weights path), and malformed candidate {"var_seqs": {"binder": 12345}}, check(score)
    and score MUST report READ first (both adapter=None and custom adapter, API and CLI exit 3, zero
    weight-content reads). Once all declared files are readable, CONFIG(phase="config.candidate",
    field="inputs.candidate.var_seqs") surfaces (and beats lexicographically later config.merged fields).
    """
    dummy_weights = tmp_path / "dummy_weights_ce2.bin"
    dummy_weights.write_bytes(b"weights-must-not-be-read")
    missing_msa = tmp_path / "missing_ce2.a3m"
    bad_cand = {"var_seqs": {"binder": 12345}}
    bad_cand_json = tmp_path / "bad_cand_ce2.json"
    bad_cand_json.write_text(json.dumps(bad_cand), encoding="utf-8")

    cfg = _make_cfg(policy=PrecisionPolicy.native_af3(), weights_path=str(dummy_weights), steps=1)
    cfg["problem"]["states"][0]["chains"][0]["unpaired_msa_path"] = str(missing_msa)
    toml_path = _write_minimal_toml_config(tmp_path / "ce2_score_msa.toml", cfg)

    custom_adapter = _LoadedParamsOnlyAdapter(precision_policy=PrecisionPolicy.native_af3())

    _guard_weights_contents_not_read(monkeypatch, dummy_weights)
    for active_adapter in (None, custom_adapter):
        for req in (
            Request(
                operation="check",
                inputs={"target_operation": "score", "candidate": bad_cand},
                config=copy.deepcopy(cfg),
            ),
            Request(
                operation="score",
                inputs={"candidate": bad_cand},
                config=copy.deepcopy(cfg),
            ),
        ):
            with pytest.raises(HallucinationLabError) as ei:
                api.execute(req, extensions=None, adapter=active_adapter)
            assert ei.value.diagnostic.code == ErrorCode.READ
            assert ei.value.diagnostic.field == "problem.states[0].chains[0].unpaired_msa_path"

    for argv in (
        ["check", "--operation", "score", "--config", str(toml_path), "--candidate", str(bad_cand_json)],
        ["score", "--config", str(toml_path), "--candidate", str(bad_cand_json)],
    ):
        rc, out, err = _run_cli(argv, extensions=None, adapter=None)
        assert rc == 3 and out == "", (rc, out, err)
        doc = json.loads(err)
        assert doc["error"]["code"] == "READ", doc
        assert doc["error"]["field"] == "problem.states[0].chains[0].unpaired_msa_path", doc

    # Unrelated config.base error + malformed candidate + missing MSA on score -> READ still wins
    cfg_base_err = copy.deepcopy(cfg)
    cfg_base_err["run"]["seed"] = -7
    with pytest.raises(HallucinationLabError) as ei_sc_base:
        api.score(
            Request(operation="score", inputs={"candidate": bad_cand}, config=cfg_base_err),
            extensions=None,
            adapter=None,
        )
    assert ei_sc_base.value.diagnostic.code == ErrorCode.READ
    assert ei_sc_base.value.diagnostic.field == "problem.states[0].chains[0].unpaired_msa_path"

    # Reference structure coordinates_path missing also beats malformed candidate CONFIG
    cfg_ref = _make_cfg(policy=PrecisionPolicy.native_af3(), weights_path=str(dummy_weights), steps=1)
    _attach_problem_external_path(cfg_ref, "reference_coordinates_path", str(tmp_path / "missing_ce2_ref.json"))
    with pytest.raises(HallucinationLabError) as ei_ref:
        api.score(
            Request(operation="score", inputs={"candidate": bad_cand}, config=cfg_ref),
            extensions=None,
            adapter=None,
        )
    assert ei_ref.value.diagnostic.code == ErrorCode.READ
    assert ei_ref.value.diagnostic.field == "problem.states[0].reference_structures.<name>.coordinates_path"

    # Missing model.weights_path + malformed candidate:
    # - default AF3 -> READ(model.weights_path)
    # - custom adapter -> ignores weights_path -> CONFIG(config.candidate, inputs.candidate.var_seqs)
    cfg_miss_w = _make_cfg(
        policy=PrecisionPolicy.native_af3(),
        weights_path=str(tmp_path / "missing_ce2_weights.bin"),
        steps=1,
    )
    with pytest.raises(HallucinationLabError) as ei_mw_af3:
        api.score(
            Request(operation="score", inputs={"candidate": bad_cand}, config=copy.deepcopy(cfg_miss_w)),
            extensions=None,
            adapter=None,
        )
    assert ei_mw_af3.value.diagnostic.code == ErrorCode.READ
    assert ei_mw_af3.value.diagnostic.field == "model.weights_path"

    with pytest.raises(HallucinationLabError) as ei_mw_custom:
        api.score(
            Request(operation="score", inputs={"candidate": bad_cand}, config=copy.deepcopy(cfg_miss_w)),
            extensions=None,
            adapter=custom_adapter,
        )
    assert ei_mw_custom.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_mw_custom.value.diagnostic.phase == "config.candidate"
    assert ei_mw_custom.value.diagnostic.field == "inputs.candidate.var_seqs"

    # Once MSA is readable, malformed candidate CONFIG surfaces (API & CLI exit 2)
    missing_msa.write_text(">q\nACDE\n", encoding="utf-8")
    for req in (
        Request(operation="check", inputs={"target_operation": "score", "candidate": bad_cand}, config=copy.deepcopy(cfg)),
        Request(operation="score", inputs={"candidate": bad_cand}, config=copy.deepcopy(cfg)),
    ):
        with pytest.raises(HallucinationLabError) as ei_cand:
            api.execute(req, extensions=None, adapter=None)
        assert ei_cand.value.diagnostic.code == ErrorCode.CONFIG
        assert ei_cand.value.diagnostic.phase == "config.candidate"
        assert ei_cand.value.diagnostic.field == "inputs.candidate.var_seqs"

    rc2, out2, err2 = _run_cli(
        ["check", "--operation", "score", "--config", str(toml_path), "--candidate", str(bad_cand_json)],
        extensions=None,
        adapter=None,
    )
    assert rc2 == 2 and out2 == "", (rc2, out2, err2)
    doc2 = json.loads(err2)
    assert doc2["error"]["code"] == "CONFIG"
    assert doc2["error"]["phase"] == "config.candidate"
    assert doc2["error"]["field"] == "inputs.candidate.var_seqs"

    # Same-stage CONFIG lexical order on score: inputs.candidate.var_seqs < precision.model_compute_dtype
    cfg_f64 = _make_cfg(policy=PrecisionPolicy.fp64_unit(), weights_path=str(dummy_weights), steps=1)
    with pytest.raises(HallucinationLabError) as ei_lex:
        api.check(
            Request(operation="check", inputs={"target_operation": "score", "candidate": bad_cand}, config=cfg_f64),
            extensions=None,
            adapter=None,
        )
    assert ei_lex.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_lex.value.diagnostic.phase == "config.candidate"
    assert ei_lex.value.diagnostic.field == "inputs.candidate.var_seqs"


def test_merged_stage_lexical_order_weights_optimizer_precision_schedule_and_raw_base_not_masked(
    tmp_path: Path,
) -> None:
    """Verify unified config.merged order, base-not-masked-by-overrides, and source-path structural blockers."""
    dummy_weights = tmp_path / "dummy_weights_lex.bin"
    dummy_weights.write_bytes(b"weights")
    readable_msa = tmp_path / "readable_lex.a3m"
    readable_msa.write_text(">q\nACDE\n", encoding="utf-8")
    custom_adapter = _LoadedParamsOnlyAdapter(precision_policy=PrecisionPolicy.native_af3())

    # 1. loss < model.weights_path (when adapter=None, [loss] omitted and weights_path is None)
    cfg_loss = _make_cfg(policy=PrecisionPolicy.fp64_unit(), weights_path=None, steps=2)
    cfg_loss.pop("loss")
    cfg_loss["optimizer"] = {"id": "hallucination_lab.sgd", "version": "1.0.0", "params": {"nesterov": True}}
    with pytest.raises(HallucinationLabError) as ei_loss:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=cfg_loss), adapter=None)
    assert ei_loss.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_loss.value.diagnostic.phase == "config.merged"
    assert ei_loss.value.diagnostic.field == "loss"

    # 2. model.weights_path < optimizer.params.nesterov < precision.model_compute_dtype
    cfg_w = _make_cfg(policy=PrecisionPolicy.fp64_unit(), weights_path=None, steps=2)
    cfg_w["optimizer"] = {"id": "hallucination_lab.sgd", "version": "1.0.0", "params": {"nesterov": True}}
    with pytest.raises(HallucinationLabError) as ei_w:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=cfg_w), adapter=None)
    assert ei_w.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_w.value.diagnostic.phase == "config.merged"
    assert ei_w.value.diagnostic.field == "model.weights_path"

    # 3. With readable weights_path: optimizer.params.nesterov < precision.model_compute_dtype
    cfg_opt = _make_cfg(policy=PrecisionPolicy.fp64_unit(), weights_path=str(dummy_weights), steps=2)
    cfg_opt["optimizer"] = {"id": "hallucination_lab.sgd", "version": "1.0.0", "params": {"nesterov": True}}
    with pytest.raises(HallucinationLabError) as ei_opt:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=cfg_opt), adapter=None)
    assert ei_opt.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_opt.value.diagnostic.phase == "config.merged"
    assert ei_opt.value.diagnostic.field == "optimizer.params.nesterov"

    # 4. precision.model_compute_dtype < schedule (missing schedule section)
    cfg_sched = _make_cfg(policy=PrecisionPolicy.fp64_unit(), weights_path=str(dummy_weights), steps=2)
    cfg_sched.pop("schedule")
    with pytest.raises(HallucinationLabError) as ei_sched:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=cfg_sched), adapter=None)
    assert ei_sched.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_sched.value.diagnostic.phase == "config.merged"
    assert ei_sched.value.diagnostic.field == "precision.model_compute_dtype"

    # 5. Raw base errors (type & cross-field) are NEVER masked by overrides once declared sources are readable
    for bad_params, expected_field in (
        ({"momentum": "not_a_float"}, "optimizer.params.momentum"),
        ({"nesterov": True, "momentum": 0.0}, "optimizer.params.nesterov"),
    ):
        cfg_bad_base = _make_cfg(policy=PrecisionPolicy.native_af3(), weights_path=str(dummy_weights), steps=2)
        cfg_bad_base["optimizer"] = {"id": "hallucination_lab.sgd", "version": "1.0.0", "params": bad_params}
        cfg_bad_base["problem"]["states"][0]["chains"][0]["unpaired_msa_path"] = str(readable_msa)
        with pytest.raises(HallucinationLabError) as ei_base:
            api.check(
                Request(
                    operation="check",
                    inputs={"target_operation": "run"},
                    config=cfg_bad_base,
                    overrides={"optimizer": {"params": {"momentum": 0.9}}},
                ),
                adapter=None,
            )
        assert ei_base.value.diagnostic.code == ErrorCode.CONFIG
        assert ei_base.value.diagnostic.phase == "config.base"
        assert ei_base.value.diagnostic.field == expected_field

    # 6. Container/path-structure errors blocking source interpretation reject early in original CONFIG order
    # 6a. Non-list problem.states in base (with readable weights) -> CONFIG(config.base, problem.states)
    cfg_bad_states = _make_cfg(policy=PrecisionPolicy.native_af3(), weights_path=str(dummy_weights), steps=2)
    cfg_bad_states["problem"]["states"] = "not_a_list"
    with pytest.raises(HallucinationLabError) as ei_st:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=cfg_bad_states), adapter=None)
    assert ei_st.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_st.value.diagnostic.phase == "config.base"
    assert ei_st.value.diagnostic.field == "problem.states"

    # 6b. Non-path type on unpaired_msa_path -> CONFIG(config.base, unpaired_msa_path)
    cfg_bad_msa_type = _make_cfg(policy=PrecisionPolicy.native_af3(), weights_path=str(dummy_weights), steps=2)
    cfg_bad_msa_type["problem"]["states"][0]["chains"][0]["unpaired_msa_path"] = 12345
    with pytest.raises(HallucinationLabError) as ei_mt:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=cfg_bad_msa_type), adapter=None)
    assert ei_mt.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_mt.value.diagnostic.phase == "config.base"
    assert ei_mt.value.diagnostic.field == "problem.states[0].chains[0].unpaired_msa_path"

    # 6c. Non-path type on model.weights_path + disjoint missing MSA:
    #     invalid weights_path must NOT mask independent determinable MSA READ (both default AF3 & custom adapter);
    #     once MSA is readable, CONFIG(config.base, model.weights_path) surfaces; and an invalid weights_path
    #     override must NOT read the replaced missing base weights_path.
    missing_bw_msa = tmp_path / "missing_bw.a3m"
    cfg_bad_w_type = _make_cfg(policy=PrecisionPolicy.native_af3(), weights_path=str(dummy_weights), steps=2)
    cfg_bad_w_type["model"]["weights_path"] = 12345
    cfg_bad_w_type["problem"]["states"][0]["chains"][0]["unpaired_msa_path"] = str(missing_bw_msa)
    for active_adapter in (None, custom_adapter):
        with pytest.raises(HallucinationLabError) as ei_bw_read:
            api.check(
                Request(operation="check", inputs={"target_operation": "run"}, config=copy.deepcopy(cfg_bad_w_type)),
                adapter=active_adapter,
            )
        assert ei_bw_read.value.diagnostic.code == ErrorCode.READ
        assert ei_bw_read.value.diagnostic.field == "problem.states[0].chains[0].unpaired_msa_path"

    missing_bw_msa.write_text(">q\nACDE\n", encoding="utf-8")
    for active_adapter in (None, custom_adapter):
        with pytest.raises(HallucinationLabError) as ei_bw_cfg:
            api.check(
                Request(operation="check", inputs={"target_operation": "run"}, config=copy.deepcopy(cfg_bad_w_type)),
                adapter=active_adapter,
            )
        assert ei_bw_cfg.value.diagnostic.code == ErrorCode.CONFIG
        assert ei_bw_cfg.value.diagnostic.phase == "config.base"
        assert ei_bw_cfg.value.diagnostic.field == "model.weights_path"

    cfg_ov_bad_w = _make_cfg(
        policy=PrecisionPolicy.native_af3(),
        weights_path=str(tmp_path / "missing_replaced_base_w.bin"),
        steps=2,
    )
    with pytest.raises(HallucinationLabError) as ei_ov_bw:
        api.check(
            Request(
                operation="check",
                inputs={"target_operation": "run"},
                config=cfg_ov_bad_w,
                overrides={"model": {"weights_path": 12345}},
            ),
            adapter=None,
        )
    assert ei_ov_bw.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_ov_bw.value.diagnostic.phase == "config.overrides"
    assert ei_ov_bw.value.diagnostic.field == "model.weights_path"

    # 6d. Broken problem.states override does NOT spuriously READ replaced base MSA; preserves base -> overrides order
    cfg_base_miss = _make_cfg(policy=PrecisionPolicy.native_af3(), weights_path=str(dummy_weights), steps=2)
    cfg_base_miss["problem"]["states"][0]["chains"][0]["unpaired_msa_path"] = str(tmp_path / "missing_replaced.a3m")
    with pytest.raises(HallucinationLabError) as ei_ov_st:
        api.check(
            Request(
                operation="check",
                inputs={"target_operation": "run"},
                config=copy.deepcopy(cfg_base_miss),
                overrides={"problem": {"states": "not_a_list"}},
            ),
            adapter=None,
        )
    assert ei_ov_st.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_ov_st.value.diagnostic.phase == "config.overrides"
    assert ei_ov_st.value.diagnostic.field == "problem.states"

    cfg_base_miss["optimizer"] = {
        "id": "hallucination_lab.sgd",
        "version": "1.0.0",
        "params": {"nesterov": True, "momentum": 0.0},
    }
    with pytest.raises(HallucinationLabError) as ei_bo_st:
        api.check(
            Request(
                operation="check",
                inputs={"target_operation": "run"},
                config=cfg_base_miss,
                overrides={"problem": {"states": "not_a_list"}},
            ),
            adapter=None,
        )
    assert ei_bo_st.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_bo_st.value.diagnostic.phase == "config.base"
    assert ei_bo_st.value.diagnostic.field == "optimizer.params.nesterov"

    # 6e. Mutually exclusive init_vars + init_vars_path in base -> CONFIG(config.base, problem.init_vars)
    cfg_mutex = _make_cfg(policy=PrecisionPolicy.native_af3(), weights_path=str(dummy_weights), steps=2)
    cfg_mutex["problem"]["init_vars"] = {"binder": [[0.0] * 20] * 4}
    cfg_mutex["problem"]["init_vars_path"] = str(tmp_path / "missing_mutex.json")
    with pytest.raises(HallucinationLabError) as ei_mx:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=cfg_mutex), adapter=None)
    assert ei_mx.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_mx.value.diagnostic.phase == "config.base"
    assert ei_mx.value.diagnostic.field == "problem.init_vars"

    # 6f. Disjoint determinable sources are NOT blocked by unrelated sibling/other-subtree blockers:
    # (i) Same protein chain has templates="bad" + missing unpaired_msa_path -> READ(unpaired_msa_path),
    #     then once MSA exists -> CONFIG(config.base, problem.states[0].chains[0].templates).
    missing_tpl_msa = tmp_path / "missing_tpl_sibling.a3m"
    cfg_tpl_msa = _make_cfg(policy=PrecisionPolicy.native_af3(), weights_path=str(dummy_weights), steps=2)
    cfg_tpl_msa["problem"]["states"][0]["chains"][0]["templates"] = "bad"
    cfg_tpl_msa["problem"]["states"][0]["chains"][0]["unpaired_msa_path"] = str(missing_tpl_msa)
    for active_adapter in (None, custom_adapter):
        with pytest.raises(HallucinationLabError) as ei_tm_read:
            api.check(
                Request(operation="check", inputs={"target_operation": "run"}, config=copy.deepcopy(cfg_tpl_msa)),
                adapter=active_adapter,
            )
        assert ei_tm_read.value.diagnostic.code == ErrorCode.READ
        assert ei_tm_read.value.diagnostic.field == "problem.states[0].chains[0].unpaired_msa_path"

    missing_tpl_msa.write_text(">q\nACDE\n", encoding="utf-8")
    with pytest.raises(HallucinationLabError) as ei_tm_cfg:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=copy.deepcopy(cfg_tpl_msa)),
            adapter=None,
        )
    assert ei_tm_cfg.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_tm_cfg.value.diagnostic.phase == "config.base"
    assert ei_tm_cfg.value.diagnostic.field == "problem.states[0].chains[0].templates"

    # (ii) Field-boundary safety: blocked chains[1] (invalid kind) MUST NOT match chains[10]
    missing_c10_msa = tmp_path / "missing_chain10.a3m"
    cfg_c10 = _make_cfg(policy=PrecisionPolicy.native_af3(), weights_path=str(dummy_weights), steps=2)
    extra_chains = [copy.deepcopy(cfg_c10["problem"]["states"][0]["chains"][0])]
    extra_chains.append({"kind": "rna", "chain_id": "B", "sequence": "ACDE"})  # index 1 -> blocker chains[1]
    for idx in range(2, 11):
        ch_entry = {
            "kind": "protein",
            "chain_id": f"P{idx}",
            "sequence": "ACDE",
        }
        if idx == 10:
            ch_entry["unpaired_msa_path"] = str(missing_c10_msa)
        extra_chains.append(ch_entry)
    cfg_c10["problem"]["states"][0]["chains"] = extra_chains
    with pytest.raises(HallucinationLabError) as ei_c10_read:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=copy.deepcopy(cfg_c10)), adapter=None)
    assert ei_c10_read.value.diagnostic.code == ErrorCode.READ
    assert ei_c10_read.value.diagnostic.field == "problem.states[0].chains[10].unpaired_msa_path"

    missing_c10_msa.write_text(">q\nACDE\n", encoding="utf-8")
    with pytest.raises(HallucinationLabError) as ei_c10_cfg:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=copy.deepcopy(cfg_c10)), adapter=None)
    assert ei_c10_cfg.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_c10_cfg.value.diagnostic.phase == "config.base"
    assert ei_c10_cfg.value.diagnostic.field == "problem.states[0].chains[1].kind"

    # (iii) Disjoint problem.init_vars_path missing STILL beats broken problem.states="not_a_list"
    missing_iv_disj = tmp_path / "missing_disjoint_iv.json"
    cfg_disj_iv = _make_cfg(policy=PrecisionPolicy.native_af3(), weights_path=str(dummy_weights), steps=2)
    cfg_disj_iv["problem"]["init_vars_path"] = str(missing_iv_disj)
    cfg_disj_iv["problem"]["states"] = "not_a_list"
    with pytest.raises(HallucinationLabError) as ei_div_read:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=copy.deepcopy(cfg_disj_iv)), adapter=None)
    assert ei_div_read.value.diagnostic.code == ErrorCode.READ
    assert ei_div_read.value.diagnostic.field == "problem.init_vars_path"

    missing_iv_disj.write_text("{}", encoding="utf-8")
    with pytest.raises(HallucinationLabError) as ei_div_cfg:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=copy.deepcopy(cfg_disj_iv)), adapter=None)
    assert ei_div_cfg.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_div_cfg.value.diagnostic.phase == "config.base"
    assert ei_div_cfg.value.diagnostic.field == "problem.states"
