"""Targeted M4 v12 unit & CLI contract tests (CPU-only).

Covers over-limit integer literals/values under Python's active
``sys.get_int_max_str_digits()`` limit):
1. 4,301-digit decimal integers in TOML config files and CLI ``--set`` literals
   are rejected as Stage 3 ``CONFIG`` (exit 2) with exact ``phase``/``field``
   and safe diagnostics (never echoing raw huge integers, never leaking
   ``ValueError`` as ``INTERNAL`` / exit 1).
2. Exact boundary & positive controls: 4,300-digit integers, standard seeds,
   quoted 4,301-digit strings, and hex literals within decimal-digit bounds
   remain accepted; ``sys.get_int_max_str_digits()`` is never mutated.
3. Shared numeric boundaries across TOML hex/oct/bin literals, Python mapping
   in-memory ``int``s (``run.root_seed``, ``loss.params``, ``problem.design_vars``,
   index keys in ``fixed_residues``, non-string mapping keys), and M3
   ``RunConfig`` / ``resolve_run_config``.
4. M1 §5 error precedence (``READ -> config.version -> config.base ->
   config.overrides``), flag-order-independent lexicographic sorting, and
   invalid-base non-masking by valid overrides.
5. Targeted guard verification: unrelated ``ValueError`` exceptions are NOT
   swallowed or misclassified as ``CONFIG``.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys
from typing import Any

import pytest

from hallucination_lab import cli as hl_cli
from hallucination_lab import config as hl_config
from hallucination_lab.contracts import (
    ErrorCode,
    ExtensionBindings,
    HallucinationLabError,
    LossMetadata,
)


_EXAMPLE_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "examples" / "m4_example_config.toml"
)


class _DummyLoss:
    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.metadata = LossMetadata(
            loss_id="demo.loss",
            loss_version="1.0.0",
            params={} if params is None else dict(params),
            direction="minimize",
            comparability_scope="demo.loss.v1",
            term_descriptions={"total": "dummy"},
        )

    def compute(self, loss_input: Any) -> Any:
        raise AssertionError("check must not execute loss")


def _minimal_valid_cfg(
    *,
    root_seed: Any = 42,
    loss_params: dict[str, Any] | None = None,
    fixed_residues: dict[Any, Any] | None = None,
    design_vars: dict[str, Any] | None = None,
) -> dict[str, Any]:
    chain: dict[str, Any] = {"kind": "protein", "chain_id": "A", "length": 4}
    if fixed_residues is not None:
        chain["fixed_residues"] = fixed_residues
    return {
        "version": 1,
        "model": {"backend": "af3"},
        "loss": {
            "id": "demo.loss",
            "version": "1.0.0",
            "comparability_scope": "demo.loss.v1",
            "params": {} if loss_params is None else loss_params,
        },
        "problem": {
            "design_vars": {"v_core": 4} if design_vars is None else design_vars,
            "states": [
                {
                    "state_id": "s0",
                    "chains": [chain],
                    "design_bindings": [
                        {
                            "var_id": "v_core",
                            "var_indices": [0, 1, 2, 3],
                            "chain_id": "A",
                            "residue_indices": [0, 1, 2, 3],
                        }
                    ],
                }
            ],
        },
        "optimizer": {"id": "hallucination_lab.adam", "version": "1.0.0"},
        "schedule": {
            "kind": "constant",
            "total_steps": 1,
            "mode": "soft",
            "alpha": 1.0,
            "temperature": 1.0,
        },
        "run": {"root_seed": root_seed},
    }


def _minimal_toml_text(
    *,
    root_seed_literal: str = "42",
    weights_path: Path | None = None,
    extra_loss_toml: str = "",
) -> str:
    weights_line = "" if weights_path is None else f"weights_path = {json.dumps(str(weights_path))}\n"
    return (
        "version = 1\n"
        "[model]\n"
        'backend = "af3"\n'
        f"{weights_line}"
        "[loss]\n"
        'id = "demo.loss"\n'
        'version = "1.0.0"\n'
        'comparability_scope = "demo.loss.v1"\n'
        f"{extra_loss_toml}"
        "[problem.design_vars]\n"
        "v_core = 4\n"
        "[[problem.states]]\n"
        'state_id = "s0"\n'
        "[[problem.states.chains]]\n"
        'kind = "protein"\n'
        'chain_id = "A"\n'
        "length = 4\n"
        "[[problem.states.design_bindings]]\n"
        'var_id = "v_core"\n'
        "var_indices = [0, 1, 2, 3]\n"
        'chain_id = "A"\n'
        "residue_indices = [0, 1, 2, 3]\n"
        "[optimizer]\n"
        'id = "hallucination_lab.adam"\n'
        'version = "1.0.0"\n'
        "[schedule]\n"
        'kind = "constant"\n'
        "total_steps = 1\n"
        'mode = "soft"\n'
        "alpha = 1.0\n"
        "temperature = 1.0\n"
        "[run]\n"
        f"root_seed = {root_seed_literal}\n"
    )


def _run_cli(
    argv: list[str],
    *,
    extensions: ExtensionBindings | None = None,
) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    rc = hl_cli.main(argv, extensions=extensions, stdout=out, stderr=err)
    return rc, out.getvalue(), err.getvalue()


def _assert_no_raw_huge_digits(text: str) -> None:
    assert "9999999999" not in text
    assert "0000000000" not in text
    assert "ffffffffff" not in text


# ---------------------------------------------------------------------------
# 1. Over-limit integer TOML & CLI --set boundaries (4301 rejected, 4300 ok)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_literal",
    [
        "9" * 4301,
        "-" + "9" * 4301,
        "+" + "9" * 4301,
        "1_" + "0" * 4300,
    ],
    ids=["pos_4301", "neg_4301", "plus_4301", "underscore_4301"],
)
def test_toml_file_4301_digit_integer_rejected_as_config_syntax(
    tmp_path: Path,
    bad_literal: str,
) -> None:
    limit_before = sys.get_int_max_str_digits()
    cfg_path = tmp_path / "overlimit.toml"
    cfg_path.write_text(_minimal_toml_text(root_seed_literal=bad_literal), encoding="utf-8")

    # Direct loader
    with pytest.raises(HallucinationLabError) as exc_info:
        hl_config.load_toml_config(cfg_path)
    diag = exc_info.value.diagnostic
    assert diag.code == ErrorCode.CONFIG
    assert diag.exit_code == 2
    assert diag.phase == "config.syntax"
    assert diag.field == "config_path"
    _assert_no_raw_huge_digits(diag.message)

    # Full resolve_config
    with pytest.raises(HallucinationLabError) as exc_res:
        hl_config.resolve_config(config_path=cfg_path)
    assert exc_res.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_res.value.diagnostic.phase == "config.syntax"
    assert exc_res.value.diagnostic.field == "config_path"
    _assert_no_raw_huge_digits(exc_res.value.diagnostic.message)

    # End-to-end CLI check for over-limit integer --set literal
    rc, stdout_s, stderr_s = _run_cli(["check", "--operation", "run", "--config", str(cfg_path)])
    assert rc == 2
    assert stdout_s == ""
    receipt = json.loads(stderr_s)
    err = receipt["error"]
    assert err["code"] == "CONFIG"
    assert err["exit_code"] == 2
    assert err["phase"] == "config.syntax"
    assert err["field"] == "config_path"
    _assert_no_raw_huge_digits(stderr_s)

    assert sys.get_int_max_str_digits() == limit_before


@pytest.mark.parametrize(
    "seed_literal",
    [
        "0",
        "42",
        "-7",
        str(2**63 - 1),
        "9" * 4300,
        "-" + "9" * 4300,
    ],
    ids=["zero", "std_42", "neg_7", "i64_max", "exact_4300", "neg_exact_4300"],
)
def test_toml_file_valid_and_4300_digit_boundary_accepted(
    tmp_path: Path,
    seed_literal: str,
) -> None:
    limit_before = sys.get_int_max_str_digits()
    dummy_weights = tmp_path / "af3.bin"
    dummy_weights.write_bytes(b"placeholder")
    cfg_path = tmp_path / "valid_seed.toml"
    cfg_path.write_text(
        _minimal_toml_text(root_seed_literal=seed_literal, weights_path=dummy_weights),
        encoding="utf-8",
    )

    resolved = hl_config.resolve_config(config_path=cfg_path)
    assert resolved.effective["run"]["root_seed"] == int(seed_literal)
    assert resolved.sources["run.root_seed"] == "config"
    assert len(resolved.config_digest) == 64

    # Real CLI check (TOML base) succeeds cleanly and produces valid JSON stdout receipt
    rc, stdout_s, stderr_s = _run_cli(
        ["check", "--operation", "run", "--config", str(cfg_path)],
        extensions=ExtensionBindings(opt_loss=_DummyLoss()),
    )
    assert rc == 0, stderr_s
    assert stderr_s == ""
    receipt = json.loads(stdout_s)
    assert receipt["request_status"] == "DONE"
    assert receipt["payload"]["resolved_config"]["effective"]["run"]["root_seed"] == int(seed_literal)
    assert receipt["payload"]["resolved_config"]["sources"]["run.root_seed"] == "config"

    # Real CLI check (--set override) succeeds cleanly with exact boundary seed
    base_cfg_path = tmp_path / "base_seed.toml"
    base_cfg_path.write_text(
        _minimal_toml_text(root_seed_literal="1", weights_path=dummy_weights),
        encoding="utf-8",
    )
    rc2, stdout_s2, stderr_s2 = _run_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(base_cfg_path),
            "--set",
            f"run.root_seed={seed_literal}",
        ],
        extensions=ExtensionBindings(opt_loss=_DummyLoss()),
    )
    assert rc2 == 0, stderr_s2
    assert stderr_s2 == ""
    receipt2 = json.loads(stdout_s2)
    assert receipt2["payload"]["resolved_config"]["effective"]["run"]["root_seed"] == int(seed_literal)
    assert receipt2["payload"]["resolved_config"]["sources"]["run.root_seed"] == "override"
    assert sys.get_int_max_str_digits() == limit_before


@pytest.mark.parametrize(
    ("set_expr", "expected_field"),
    [
        ("run.root_seed=" + "9" * 4301, "run.root_seed"),
        ("run.root_seed=-" + "9" * 4301, "run.root_seed"),
        ("run.root_seed=1_" + "0" * 4300, "run.root_seed"),
        ("loss.params={big=" + "9" * 4301 + "}", "loss.params"),
        ("loss.params.arr=[1," + "9" * 4301 + "]", "loss.params"),
        ("SECRET_UNKNOWN_KEY=" + "9" * 4301, "overrides"),
    ],
    ids=[
        "pos_4301",
        "neg_4301",
        "underscore_4301",
        "inline_table_4301",
        "array_4301",
        "unknown_key_redacted",
    ],
)
def test_cli_set_4301_digit_integer_rejected_as_config_overrides(
    set_expr: str,
    expected_field: str,
) -> None:
    limit_before = sys.get_int_max_str_digits()

    # Direct parse_override_assignment (non-deferred)
    with pytest.raises(HallucinationLabError) as exc_direct:
        hl_config.parse_override_assignment(set_expr)
    assert exc_direct.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_direct.value.diagnostic.phase == "config.overrides"
    assert exc_direct.value.diagnostic.field == expected_field
    assert "SECRET_UNKNOWN_KEY" not in exc_direct.value.diagnostic.message
    _assert_no_raw_huge_digits(exc_direct.value.diagnostic.message)

    # End-to-end CLI check (deferred literal decoding in Phase 3c)
    rc, stdout_s, stderr_s = _run_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(_EXAMPLE_CONFIG_PATH),
            "--set",
            set_expr,
        ]
    )
    assert rc == 2
    assert stdout_s == ""
    receipt = json.loads(stderr_s)
    err = receipt["error"]
    assert err["code"] == "CONFIG"
    assert err["exit_code"] == 2
    assert err["phase"] == "config.overrides"
    assert err["field"] == expected_field
    assert "SECRET_UNKNOWN_KEY" not in stderr_s
    _assert_no_raw_huge_digits(stderr_s)

    assert sys.get_int_max_str_digits() == limit_before


def test_cli_set_quoted_4301_digit_string_param_remains_accepted(tmp_path: Path) -> None:
    huge_str = "9" * 4301
    dummy_weights = tmp_path / "af3.bin"
    dummy_weights.write_bytes(b"placeholder")
    cfg_path = tmp_path / "base.toml"
    cfg_path.write_text(_minimal_toml_text(weights_path=dummy_weights), encoding="utf-8")

    rc, stdout_s, stderr_s = _run_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(cfg_path),
            "--set",
            f'loss.params.tag="{huge_str}"',
        ],
        extensions=ExtensionBindings(opt_loss=_DummyLoss(params={"tag": huge_str})),
    )
    assert rc == 0, stderr_s
    assert stderr_s == ""
    receipt = json.loads(stdout_s)
    assert receipt["payload"]["resolved_config"]["effective"]["loss"]["params"]["tag"] == huge_str


# ---------------------------------------------------------------------------
# 2. Hex/oct/bin TOML literals & Python mapping / M3 RunConfig int boundaries
# ---------------------------------------------------------------------------


def test_toml_hex_overlimit_and_within_limit_boundary(tmp_path: Path) -> None:
    # 0x + "f"*3600 has 4,334 decimal digits (> 4,300); tomllib parses it,
    # so validation MUST reject it as CONFIG before sha256_canonical_json.
    hex_over = "0x" + "f" * 3600
    cfg_over = tmp_path / "hex_over.toml"
    cfg_over.write_text(_minimal_toml_text(root_seed_literal=hex_over), encoding="utf-8")

    rc, stdout_s, stderr_s = _run_cli(["check", "--operation", "run", "--config", str(cfg_over)])
    assert rc == 2
    assert stdout_s == ""
    err = json.loads(stderr_s)["error"]
    assert err["code"] == "CONFIG"
    assert err["phase"] == "config.base"
    assert err["field"] == "run.root_seed"
    _assert_no_raw_huge_digits(stderr_s)

    # Same hex via CLI --set
    rc_ov, out_ov, err_ov = _run_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(_EXAMPLE_CONFIG_PATH),
            "--set",
            f"run.root_seed={hex_over}",
        ]
    )
    assert rc_ov == 2
    assert out_ov == ""
    err_ov_doc = json.loads(err_ov)["error"]
    assert err_ov_doc["code"] == "CONFIG"
    assert err_ov_doc["phase"] == "config.overrides"
    assert err_ov_doc["field"] == "run.root_seed"

    # Positive control: 0x + "f"*3500 has 4,215 decimal digits (<= 4,300) -> accepted
    hex_ok = "0x" + "f" * 3500
    cfg_ok = tmp_path / "hex_ok.toml"
    cfg_ok.write_text(_minimal_toml_text(root_seed_literal=hex_ok), encoding="utf-8")
    resolved = hl_config.resolve_config(config_path=cfg_ok)
    assert resolved.effective["run"]["root_seed"] == int(hex_ok, 16)


def test_python_mapping_overlimit_ints_across_all_integer_fields() -> None:
    over = 10**4300  # 4,301 decimal digits
    huge_fast = 10**50000  # exercises O(1) bit_length > 4*limit fast path

    cases: list[tuple[dict[str, Any], str]] = [
        (_minimal_valid_cfg(root_seed=over), "run.root_seed"),
        (_minimal_valid_cfg(root_seed=-over), "run.root_seed"),
        (_minimal_valid_cfg(root_seed=huge_fast), "run.root_seed"),
        (_minimal_valid_cfg(loss_params={"nested": [1, over]}), "loss.params"),
        (_minimal_valid_cfg(design_vars={"v_core": over}), "problem.design_vars"),
        (
            _minimal_valid_cfg(fixed_residues={"9" * 4301: "A"}),
            "problem.states[0].chains[0].fixed_residues",
        ),
        (
            _minimal_valid_cfg(fixed_residues={over: "A"}),
            "problem.states[0].chains[0].fixed_residues",
        ),
    ]
    for cfg, expected_field in cases:
        with pytest.raises(HallucinationLabError) as exc_info:
            hl_config.resolve_config(config=cfg)
        diag = exc_info.value.diagnostic
        assert diag.code == ErrorCode.CONFIG
        assert diag.phase == "config.base"
        assert diag.field == expected_field
        _assert_no_raw_huge_digits(diag.message)

    # Non-string huge int key at top level must not crash _safe_sorted_items
    bad_key_cfg: dict[Any, Any] = _minimal_valid_cfg()
    bad_key_cfg[over] = "x"
    with pytest.raises(HallucinationLabError) as exc_key:
        hl_config.resolve_config(config=bad_key_cfg)
    assert exc_key.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_key.value.diagnostic.phase == "config.base"
    _assert_no_raw_huge_digits(exc_key.value.diagnostic.message)

    # Positive boundary control: 4,300-digit ints in root_seed & loss.params succeed
    exact_ok = 10**4300 - 1
    res = hl_config.resolve_config(
        config=_minimal_valid_cfg(root_seed=exact_ok, loss_params={"big": -exact_ok})
    )
    assert res.effective["run"]["root_seed"] == exact_ok
    assert res.effective["loss"]["params"]["big"] == -exact_ok


def test_m3_run_config_and_resolve_run_config_overlimit_ints() -> None:
    over = 10**4300
    exact_ok = 10**4300 - 1

    with pytest.raises(HallucinationLabError) as exc_dc:
        hl_config.RunConfig(root_seed=over)
    assert exc_dc.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_dc.value.diagnostic.field == "root_seed"

    for field_name, bad_val in [
        ("root_seed", over),
        ("eval_seed", -over),
        ("eval_recycle_count", over),
    ]:
        with pytest.raises(HallucinationLabError) as exc_base:
            hl_config.resolve_run_config({field_name: bad_val})
        assert exc_base.value.diagnostic.code == ErrorCode.CONFIG
        assert exc_base.value.diagnostic.phase == "config.base"
        assert exc_base.value.diagnostic.field == field_name

        with pytest.raises(HallucinationLabError) as exc_ov:
            hl_config.resolve_run_config({"root_seed": 7}, overrides={field_name: bad_val})
        assert exc_ov.value.diagnostic.code == ErrorCode.CONFIG
        assert exc_ov.value.diagnostic.phase == "config.overrides"
        assert exc_ov.value.diagnostic.field == field_name

    # Positive boundary control
    eff, resolved = hl_config.resolve_run_config({"root_seed": exact_ok, "eval_seed": -exact_ok})
    assert eff.root_seed == exact_ok
    assert eff.eval_seed == -exact_ok
    assert len(resolved.config_digest) == 64


# ---------------------------------------------------------------------------
# 3. M1 §5 precedence, deterministic sorting, and invalid-base non-masking
# ---------------------------------------------------------------------------


def test_error_precedence_and_invalid_base_not_masked(tmp_path: Path) -> None:
    bad_set = "run.root_seed=" + "9" * 4301

    # Missing config -> READ (3) beats deferred --set overlimit CONFIG (2)
    missing_path = tmp_path / "does_not_exist.toml"
    rc_read, _, err_read = _run_cli(
        ["check", "--operation", "run", "--config", str(missing_path), "--set", bad_set]
    )
    assert rc_read == 3
    assert json.loads(err_read)["error"]["code"] == "READ"

    # Bad version -> config.version beats config.overrides
    bad_ver = tmp_path / "bad_ver.toml"
    bad_ver.write_text(_minimal_toml_text().replace("version = 1", "version = 99", 1), encoding="utf-8")
    rc_ver, _, err_ver = _run_cli(
        ["check", "--operation", "run", "--config", str(bad_ver), "--set", bad_set]
    )
    assert rc_ver == 2
    ver_err = json.loads(err_ver)["error"]
    assert ver_err["code"] == "CONFIG"
    assert ver_err["phase"] == "config.version"
    assert ver_err["field"] == "version"

    # Bad base field -> config.base beats config.overrides
    bad_base = tmp_path / "bad_base.toml"
    bad_base.write_text(_minimal_toml_text(root_seed_literal='"not_an_int"'), encoding="utf-8")
    rc_base, _, err_base = _run_cli(
        ["check", "--operation", "run", "--config", str(bad_base), "--set", bad_set]
    )
    assert rc_base == 2
    base_err = json.loads(err_base)["error"]
    assert base_err["code"] == "CONFIG"
    assert base_err["phase"] == "config.base"
    assert base_err["field"] == "run.root_seed"

    # Invalid base over-limit int CANNOT be masked by valid override run.root_seed=42
    # (a) TOML decimal 4301 digits -> config.syntax
    bad_dec = tmp_path / "bad_dec.toml"
    bad_dec.write_text(_minimal_toml_text(root_seed_literal="9" * 4301), encoding="utf-8")
    rc_m1, _, err_m1 = _run_cli(
        ["check", "--operation", "run", "--config", str(bad_dec), "--set", "run.root_seed=42"]
    )
    assert rc_m1 == 2
    assert json.loads(err_m1)["error"]["phase"] == "config.syntax"

    # (b) TOML hex >4300 decimal digits -> config.base
    bad_hex = tmp_path / "bad_hex.toml"
    bad_hex.write_text(_minimal_toml_text(root_seed_literal="0x" + "f" * 3600), encoding="utf-8")
    rc_m2, _, err_m2 = _run_cli(
        ["check", "--operation", "run", "--config", str(bad_hex), "--set", "run.root_seed=42"]
    )
    assert rc_m2 == 2
    m2_err = json.loads(err_m2)["error"]
    assert m2_err["phase"] == "config.base"
    assert m2_err["field"] == "run.root_seed"

    # (c) Python mapping over-limit int -> config.base
    with pytest.raises(HallucinationLabError) as exc_m3:
        hl_config.resolve_config(
            config=_minimal_valid_cfg(root_seed=10**4300),
            overrides={"run": {"root_seed": 42}},
        )
    assert exc_m3.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_m3.value.diagnostic.phase == "config.base"
    assert exc_m3.value.diagnostic.field == "run.root_seed"


def test_cli_set_overlimit_lexicographic_sorting_flag_order_independent() -> None:
    huge = "9" * 4301
    # "run.eval_seed" < "run.root_seed" regardless of CLI flag order
    rc1, _, err1 = _run_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(_EXAMPLE_CONFIG_PATH),
            "--set",
            f"run.root_seed={huge}",
            "--set",
            f"run.eval_seed={huge}",
        ]
    )
    rc2, _, err2 = _run_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(_EXAMPLE_CONFIG_PATH),
            "--set",
            f"run.eval_seed={huge}",
            "--set",
            f"run.root_seed={huge}",
        ]
    )
    assert rc1 == 2 and rc2 == 2
    e1 = json.loads(err1)["error"]
    e2 = json.loads(err2)["error"]
    assert e1["phase"] == "config.overrides"
    assert e1["field"] == "run.eval_seed"
    assert e2["field"] == "run.eval_seed"

    # Immutable "model.backend" < "run.root_seed"
    rc3, _, err3 = _run_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(_EXAMPLE_CONFIG_PATH),
            "--set",
            f"run.root_seed={huge}",
            "--set",
            "model.backend=other",
        ]
    )
    assert rc3 == 2
    e3 = json.loads(err3)["error"]
    assert e3["phase"] == "config.overrides"
    assert e3["field"] == "model.backend"


# ---------------------------------------------------------------------------
# 4. Guard specificity: unrelated ValueError is never swallowed as CONFIG
# ---------------------------------------------------------------------------


def test_unrelated_value_error_not_swallowed_as_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert hl_config._is_int_str_digits_limit_error(ValueError("unrelated internal bug")) is False
    assert (
        hl_config._is_int_str_digits_limit_error(
            ValueError("invalid literal for int() with base 10: 'abc'")
        )
        is False
    )

    def _boom(_text: str) -> dict[str, Any]:
        raise ValueError("synthetic internal tomllib failure")

    monkeypatch.setattr(hl_config.tomllib, "loads", _boom)

    cfg_path = tmp_path / "dummy.toml"
    cfg_path.write_text("version = 1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="synthetic internal tomllib failure"):
        hl_config.load_toml_config(cfg_path)

    with pytest.raises(ValueError, match="synthetic internal tomllib failure"):
        hl_config.parse_override_assignment("run.root_seed=42")

    # End-to-end CLI must classify genuine unexpected ValueError as INTERNAL (1)
    rc, stdout_s, stderr_s = _run_cli(["check", "--operation", "run", "--config", str(cfg_path)])
    assert rc == 1
    assert stdout_s == ""
    err = json.loads(stderr_s)["error"]
    assert err["code"] == "INTERNAL"
    assert err["exit_code"] == 1


# ---------------------------------------------------------------------------
# 5. Fixed mode vs ParamCurve / single-sided weight consistency
# ---------------------------------------------------------------------------


class _ZeroForwardAdapter:
    """Stub adapter that fails loudly if any forward call is ever attempted."""

    def __init__(self) -> None:
        self.call_count = 0

    @property
    def loaded_params(self) -> dict[str, Any]:
        return {"weights_digest": "a" * 64, "model_name": "af3_stub"}

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        self.call_count += 1
        raise AssertionError("Adapter forward must not be called when CONFIG preflight fails.")


def _cfg_with_schedule(
    sched: dict[str, Any],
    *,
    weights_path: Path | None = None,
) -> dict[str, Any]:
    cfg = _minimal_valid_cfg()
    if weights_path is not None:
        cfg["model"]["weights_path"] = str(weights_path)
    cfg["schedule"] = sched
    return cfg


def _eval_all_schedule_states(effective_cfg: dict[str, Any]) -> list[Any]:
    from hallucination_lab import api as hl_api

    sched, _ = hl_api._build_schedule(effective_cfg)
    state = sched.initial_state()
    states = [state]
    for _ in range(sched.total_steps):
        state = sched.advance(state)
        states.append(state)
    assert len(states) == sched.total_steps + 1
    assert states[0].step_index == 0
    assert states[-1].step_index == sched.total_steps
    assert states[-1].is_terminal is True
    return states


def _write_toml_from_dict(path: Path, data: dict[str, Any]) -> Path:
    """Minimal pure-stdlib TOML serializer for test schedule fixtures."""
    def _fmt(v: Any) -> str:
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, int):
            return str(v)
        if isinstance(v, float):
            return repr(v)
        if isinstance(v, str):
            return json.dumps(v)
        if isinstance(v, list):
            return "[" + ", ".join(_fmt(x) for x in v) + "]"
        if isinstance(v, dict):
            return "{ " + ", ".join(f"{json.dumps(str(k))} = {_fmt(val)}" for k, val in v.items()) + " }"
        raise TypeError(f"Unsupported TOML value: {type(v)}")

    lines: list[str] = []
    for k, v in data.items():
        if not isinstance(v, dict):
            lines.append(f"{k} = {_fmt(v)}")
    for k, v in data.items():
        if isinstance(v, dict):
            lines.append(f"\n[{k}]")
            for sk, sv in v.items():
                lines.append(f"{sk} = {_fmt(sv)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("case_id", "sched", "overrides", "cli_sets", "expected_phase", "expected_field"),
    [
        # Case A1: phases[0] mode='hard' with soft_weight curve and default hard_weight=0.0
        (
            "A1_hard_sw_curve_omitted_hw",
            {
                "kind": "phased",
                "phases": [
                    {
                        "phase_id": "p0",
                        "steps": 2,
                        "mode": "hard",
                        "soft_weight": {"start": 0.0, "end": 1.0},
                    }
                ],
            },
            None,
            [],
            "config.base",
            "schedule.phases[0].mode",
        ),
        # Case A2: phases[0] mode='soft' with soft_weight curve 0.5->1.0, hard_weight=0.0
        (
            "A2_soft_sw_curve_0.5_to_1",
            {
                "kind": "phased",
                "phases": [
                    {
                        "phase_id": "p0",
                        "steps": 2,
                        "mode": "soft",
                        "soft_weight": {"start": 0.5, "end": 1.0},
                        "hard_weight": 0.0,
                    }
                ],
            },
            None,
            [],
            "config.base",
            "schedule.phases[0].mode",
        ),
        # Case B1: mode='logits' with soft_weight curve 0.0->1.0 fails at step 1
        (
            "B1_logits_sw_curve_0_to_1",
            {
                "kind": "phased",
                "phases": [
                    {
                        "phase_id": "p0",
                        "steps": 2,
                        "mode": "logits",
                        "soft_weight": {"start": 0.0, "end": 1.0},
                        "hard_weight": 0.0,
                    }
                ],
            },
            None,
            [],
            "config.base",
            "schedule.phases[0].mode",
        ),
        # Case B2: terminal_spec mode='hard' hw curve 0.5->1.0 overridden to end=0.0
        (
            "B2_terminal_hard_curve_override_end_0",
            {
                "kind": "phased",
                "phases": [
                    {
                        "phase_id": "p0",
                        "steps": 1,
                        "mode": "logits",
                        "soft_weight": 0.0,
                        "hard_weight": 0.0,
                    }
                ],
                "terminal_rule": "explicit",
                "terminal_spec": {
                    "phase_id": "term",
                    "mode": "hard",
                    "soft_weight": 0.0,
                    "hard_weight": {"start": 0.5, "end": 1.0},
                },
            },
            {"schedule": {"terminal_spec": {"hard_weight": {"end": 0.0}}}},
            ["--set", "schedule.terminal_spec.hard_weight.end=0.0"],
            "config.merged",
            "schedule.terminal_spec.mode",
        ),
        # Case C1: constant mode='hard' hw=0.0 (soft_weight omitted) masked by override hw=1.0
        (
            "C1_constant_hard_hw0_omitted_sw_not_masked",
            {"kind": "constant", "total_steps": 2, "mode": "hard", "hard_weight": 0.0},
            {"schedule": {"hard_weight": 1.0}},
            ["--set", "schedule.hard_weight=1.0"],
            "config.base",
            "schedule.mode",
        ),
        # Case C2: terminal_spec mode='hard' hw=0.0 (soft_weight omitted) masked by override hw=1.0
        (
            "C2_terminal_hard_hw0_omitted_sw_not_masked",
            {
                "kind": "phased",
                "phases": [
                    {
                        "phase_id": "p0",
                        "steps": 1,
                        "mode": "logits",
                        "soft_weight": 0.0,
                        "hard_weight": 0.0,
                    }
                ],
                "terminal_rule": "explicit",
                "terminal_spec": {"phase_id": "term", "mode": "hard", "hard_weight": 0.0},
            },
            {"schedule": {"terminal_spec": {"hard_weight": 1.0}}},
            ["--set", "schedule.terminal_spec.hard_weight=1.0"],
            "config.base",
            "schedule.terminal_spec.mode",
        ),
        # Additional base non-masking & endpoint cases
        # Explicit terminal_rule='last_phase_end' + non-empty phases fully
        # defines terminal u=1.0 semantics in raw base, so M1 §4/§5 requires config.base rejection
        # (not config.merged) and forbids masking via phase/terminal_rule/terminal_spec overrides.
        (
            "D1_steps1_zero_to_one_last_phase_end_violates_terminal",
            {
                "kind": "phased",
                "terminal_rule": "last_phase_end",
                "phases": [
                    {
                        "phase_id": "p0",
                        "steps": 1,
                        "mode": "logits",
                        "soft_weight": {"start": 0.0, "end": 1.0, "endpoint_convention": "zero_to_one"},
                        "hard_weight": 0.0,
                    }
                ],
            },
            None,
            [],
            "config.base",
            "schedule.phases[0].mode",
        ),
        (
            "D1a_steps1_zero_to_one_last_phase_end_not_masked_by_phase_override",
            {
                "kind": "phased",
                "terminal_rule": "last_phase_end",
                "phases": [
                    {
                        "phase_id": "p0",
                        "steps": 1,
                        "mode": "logits",
                        "soft_weight": {"start": 0.0, "end": 1.0, "endpoint_convention": "zero_to_one"},
                        "hard_weight": 0.0,
                    }
                ],
            },
            {"schedule": {"phases": [{"phase_id": "p0", "steps": 1, "mode": "logits", "soft_weight": 0.0, "hard_weight": 0.0}]}},
            ["--set", 'schedule.phases=[{phase_id="p0",steps=1,mode="logits",soft_weight=0.0,hard_weight=0.0}]'],
            "config.base",
            "schedule.phases[0].mode",
        ),
        (
            "D1b_steps1_zero_to_one_last_phase_end_not_masked_by_explicit_rule_override",
            {
                "kind": "phased",
                "terminal_rule": "last_phase_end",
                "phases": [
                    {
                        "phase_id": "p0",
                        "steps": 1,
                        "mode": "logits",
                        "soft_weight": {"start": 0.0, "end": 1.0, "endpoint_convention": "zero_to_one"},
                        "hard_weight": 0.0,
                    }
                ],
            },
            {
                "schedule": {
                    "terminal_rule": "explicit",
                    "terminal_spec": {"phase_id": "term", "mode": "hard", "hard_weight": 1.0},
                }
            },
            [
                "--set",
                "schedule.terminal_rule=explicit",
                "--set",
                'schedule.terminal_spec={phase_id="term",mode="hard",hard_weight=1.0}',
            ],
            "config.base",
            "schedule.phases[0].mode",
        ),
        (
            "D2_switchcraft_0based_last_phase_end_violates_terminal",
            {
                "kind": "phased",
                "terminal_rule": "last_phase_end",
                "phases": [
                    {
                        "phase_id": "p0",
                        "steps": 2,
                        "mode": "logits",
                        "soft_weight": {"start": 0.0, "end": 1.0, "endpoint_convention": "switchcraft_0based"},
                        "hard_weight": 0.0,
                    }
                ],
            },
            None,
            [],
            "config.base",
            "schedule.phases[0].mode",
        ),
        (
            "D2a_switchcraft_0based_last_phase_end_not_masked_by_phase_override",
            {
                "kind": "phased",
                "terminal_rule": "last_phase_end",
                "phases": [
                    {
                        "phase_id": "p0",
                        "steps": 2,
                        "mode": "logits",
                        "soft_weight": {"start": 0.0, "end": 1.0, "endpoint_convention": "switchcraft_0based"},
                        "hard_weight": 0.0,
                    }
                ],
            },
            {"schedule": {"phases": [{"phase_id": "p0", "steps": 2, "mode": "logits", "soft_weight": 0.0, "hard_weight": 0.0}]}},
            ["--set", 'schedule.phases=[{phase_id="p0",steps=2,mode="logits",soft_weight=0.0,hard_weight=0.0}]'],
            "config.base",
            "schedule.phases[0].mode",
        ),
        (
            "D2b_switchcraft_0based_last_phase_end_not_masked_by_explicit_rule_override",
            {
                "kind": "phased",
                "terminal_rule": "last_phase_end",
                "phases": [
                    {
                        "phase_id": "p0",
                        "steps": 2,
                        "mode": "logits",
                        "soft_weight": {"start": 0.0, "end": 1.0, "endpoint_convention": "switchcraft_0based"},
                        "hard_weight": 0.0,
                    }
                ],
            },
            {
                "schedule": {
                    "terminal_rule": "explicit",
                    "terminal_spec": {"phase_id": "term", "mode": "hard", "hard_weight": 1.0},
                }
            },
            [
                "--set",
                "schedule.terminal_rule=explicit",
                "--set",
                'schedule.terminal_spec={phase_id="term",mode="hard",hard_weight=1.0}',
            ],
            "config.base",
            "schedule.phases[0].mode",
        ),
        (
            "D10_omitted_terminal_rule_defaults_to_last_phase_end_in_merged",
            {
                "kind": "phased",
                "phases": [
                    {
                        "phase_id": "p0",
                        "steps": 1,
                        "mode": "logits",
                        "soft_weight": {"start": 0.0, "end": 1.0, "endpoint_convention": "zero_to_one"},
                        "hard_weight": 0.0,
                    }
                ],
            },
            None,
            [],
            "config.merged",
            "schedule.phases[0].mode",
        ),
        (
            "D11_override_phases_only_violates_base_last_phase_end_in_merged",
            {
                "kind": "phased",
                "terminal_rule": "last_phase_end",
                "phases": [{"phase_id": "p0", "steps": 1, "mode": "logits", "soft_weight": 0.0, "hard_weight": 0.0}],
            },
            {
                "schedule": {
                    "phases": [
                        {
                            "phase_id": "p0",
                            "steps": 1,
                            "mode": "logits",
                            "soft_weight": {"start": 0.0, "end": 1.0, "endpoint_convention": "zero_to_one"},
                            "hard_weight": 0.0,
                        }
                    ]
                }
            },
            [
                "--set",
                'schedule.phases=[{phase_id="p0",steps=1,mode="logits",soft_weight={start=0.0,end=1.0,endpoint_convention="zero_to_one"},hard_weight=0.0}]',
            ],
            "config.merged",
            "schedule.phases[0].mode",
        ),
        (
            "D12_override_explicit_rule_and_null_terminal_spec_self_conflict",
            {
                "kind": "phased",
                "terminal_rule": "last_phase_end",
                "phases": [{"phase_id": "p0", "steps": 1, "mode": "soft"}],
            },
            {"schedule": {"terminal_rule": "explicit", "terminal_spec": None}},
            ["--set", "schedule.terminal_rule=explicit", "--set", "schedule.terminal_spec=null"],
            "config.overrides",
            "schedule.terminal_spec",
        ),
        (
            "D13_override_explicit_last_phase_end_and_bad_phases_self_conflict",
            {
                "kind": "phased",
                "terminal_rule": "explicit",
                "phases": [{"phase_id": "p0", "steps": 1, "mode": "soft"}],
                "terminal_spec": {"phase_id": "term", "mode": "hard", "hard_weight": 1.0},
            },
            {
                "schedule": {
                    "terminal_rule": "last_phase_end",
                    "phases": [
                        {
                            "phase_id": "p0",
                            "steps": 1,
                            "mode": "logits",
                            "soft_weight": {"start": 0.0, "end": 1.0, "endpoint_convention": "zero_to_one"},
                            "hard_weight": 0.0,
                        }
                    ],
                }
            },
            [
                "--set",
                "schedule.terminal_rule=last_phase_end",
                "--set",
                'schedule.phases=[{phase_id="p0",steps=1,mode="logits",soft_weight={start=0.0,end=1.0,endpoint_convention="zero_to_one"},hard_weight=0.0}]',
            ],
            "config.overrides",
            "schedule.phases[0].mode",
        ),
        (
            "D3_zero_to_one_hard_hw_0_to_1_violates_step0",
            {
                "kind": "phased",
                "phases": [
                    {
                        "phase_id": "p0",
                        "steps": 2,
                        "mode": "hard",
                        "soft_weight": 0.0,
                        "hard_weight": {"start": 0.0, "end": 1.0, "endpoint_convention": "zero_to_one"},
                    }
                ],
            },
            None,
            [],
            "config.base",
            "schedule.phases[0].mode",
        ),
        (
            "D4_steps1_colabdesign_1based_hard_hw_1_to_0_violates_u1",
            {
                "kind": "phased",
                "phases": [
                    {
                        "phase_id": "p0",
                        "steps": 1,
                        "mode": "hard",
                        "soft_weight": 0.0,
                        "hard_weight": {"start": 1.0, "end": 0.0, "endpoint_convention": "colabdesign_1based"},
                    }
                ],
            },
            None,
            [],
            "config.base",
            "schedule.phases[0].mode",
        ),
        (
            "D5_terminal_constant_curve_start0_end1_violates_hard",
            {
                "kind": "phased",
                "phases": [],
                "terminal_rule": "explicit",
                "terminal_spec": {
                    "phase_id": "term",
                    "mode": "hard",
                    "hard_weight": {"start": 0.0, "end": 1.0, "curve": "constant"},
                },
            },
            None,
            [],
            "config.base",
            "schedule.terminal_spec.mode",
        ),
        (
            "D6_terminal_curve_base_end0_not_masked_by_override_end1",
            {
                "kind": "phased",
                "phases": [],
                "terminal_rule": "explicit",
                "terminal_spec": {
                    "phase_id": "term",
                    "mode": "hard",
                    "hard_weight": {"start": 0.5, "end": 0.0},
                },
            },
            {"schedule": {"terminal_spec": {"hard_weight": {"end": 1.0}}}},
            ["--set", "schedule.terminal_spec.hard_weight.end=1.0"],
            "config.base",
            "schedule.terminal_spec.mode",
        ),
        (
            "D7_constant_logits_sw1_omitted_hw_not_masked",
            {"kind": "constant", "total_steps": 1, "mode": "logits", "soft_weight": 1.0},
            {"schedule": {"soft_weight": 0.5}},
            ["--set", "schedule.soft_weight=0.5"],
            "config.base",
            "schedule.mode",
        ),
        (
            "D8_constant_0step_hard_hw0",
            {"kind": "constant", "total_steps": 0, "mode": "hard", "hard_weight": 0.0},
            None,
            [],
            "config.base",
            "schedule.mode",
        ),
        (
            "D9_override_scalar_self_contradiction",
            {
                "kind": "phased",
                "phases": [],
                "terminal_rule": "explicit",
                "terminal_spec": {"phase_id": "term", "mode": "soft", "soft_weight": 1.0, "hard_weight": 0.0},
            },
            {"schedule": {"terminal_spec": {"mode": "hard", "hard_weight": 0.0}}},
            ["--set", "schedule.terminal_spec.mode=hard", "--set", "schedule.terminal_spec.hard_weight=0.0"],
            "config.overrides",
            "schedule.terminal_spec.mode",
        ),
    ],
)
def test_v12_neon1_fixed_mode_curve_and_single_sided_conflicts_rejected_config_zero_side_effects(
    tmp_path: Path,
    case_id: str,
    sched: dict[str, Any],
    overrides: dict[str, Any] | None,
    cli_sets: list[str],
    expected_phase: str,
    expected_field: str,
) -> None:
    from hallucination_lab import api as hl_api
    from hallucination_lab.contracts import Request

    dummy_weights = tmp_path / "af3.bin"
    dummy_weights.write_bytes(b"placeholder")
    cfg = _cfg_with_schedule(sched, weights_path=dummy_weights)
    exts = ExtensionBindings(opt_loss=_DummyLoss())

    # 1. Pure host resolve_config -> CONFIG / 2 with exact phase & field
    with pytest.raises(HallucinationLabError) as exc_res:
        hl_config.resolve_config(config=cfg, overrides=overrides, operation="run")
    d = exc_res.value.diagnostic
    assert d.code == ErrorCode.CONFIG, f"[{case_id}] {d}"
    assert d.exit_code == 2
    assert d.phase == expected_phase, f"[{case_id}] expected {expected_phase}, got {d.phase}"
    assert d.field == expected_field, f"[{case_id}] expected {expected_field}, got {d.field}"

    # 2. API check(run): rejects CONFIG, 0 adapter forwards, no directory created
    out_chk = tmp_path / f"out_chk_{case_id}"
    ad_chk = _ZeroForwardAdapter()
    with pytest.raises(HallucinationLabError) as exc_chk:
        hl_api.check(
            Request(
                operation="check",
                inputs={"target_operation": "run", "output_dir": str(out_chk)},
                config=cfg,
                overrides=overrides or {},
            ),
            extensions=exts,
            adapter=ad_chk,
        )
    d_chk = exc_chk.value.diagnostic
    assert d_chk.code == ErrorCode.CONFIG
    assert d_chk.exit_code == 2
    assert d_chk.phase == expected_phase
    assert d_chk.field == expected_field
    assert ad_chk.call_count == 0
    assert not out_chk.exists()

    # 3. API run: rejects CONFIG BEFORE creating output_dir or calling adapter
    out_run = tmp_path / f"out_run_{case_id}"
    ad_run = _ZeroForwardAdapter()
    with pytest.raises(HallucinationLabError) as exc_run:
        hl_api.run(
            Request(
                operation="run",
                inputs={"output_dir": str(out_run)},
                config=cfg,
                overrides=overrides or {},
            ),
            extensions=exts,
            adapter=ad_run,
        )
    d_run = exc_run.value.diagnostic
    assert d_run.code == ErrorCode.CONFIG
    assert d_run.exit_code == 2
    assert d_run.phase == expected_phase
    assert d_run.field == expected_field
    assert ad_run.call_count == 0
    assert not out_run.exists()

    # 4. CLI check & CLI run: exit 2, CONFIG, exact phase/field, no output_dir created
    toml_p = _write_toml_from_dict(tmp_path / f"{case_id}.toml", cfg)
    out_cli = tmp_path / f"out_cli_{case_id}"
    for subcmd in ("check", "run"):
        argv = (
            ["check", "--operation", "run", "--config", str(toml_p), "--output", str(out_cli), *cli_sets]
            if subcmd == "check"
            else ["run", "--config", str(toml_p), "--output", str(out_cli), *cli_sets]
        )
        rc, stdout_s, stderr_s = _run_cli(argv, extensions=exts)
        assert rc == 2, f"[{case_id}/{subcmd}] rc={rc}, stderr={stderr_s}"
        assert stdout_s == ""
        err_doc = json.loads(stderr_s)["error"]
        assert err_doc["code"] == "CONFIG"
        assert err_doc["exit_code"] == 2
        assert err_doc["phase"] == expected_phase
        assert err_doc["field"] == expected_field
        assert not out_cli.exists()


def test_v12_neon1_positive_controls_real_schedule_states_initial_middle_terminal(
    tmp_path: Path,
) -> None:
    """Valid curve conventions, steps=1, terminal-only end, 0-step, sparse overrides, presets, and adaptive_plateau."""
    from hallucination_lab.contracts import thaw_json_value

    dummy_weights = tmp_path / "af3.bin"
    dummy_weights.write_bytes(b"placeholder")
    exts = ExtensionBindings(opt_loss=_DummyLoss())

    positive_schedules: list[tuple[str, dict[str, Any], dict[str, Any] | None]] = [
        # 1. steps=1 zero_to_one (u=0 only; unexecuted end=1.0 NOT falsely rejected) + explicit terminal_spec (u=1 only; unexecuted start=0.0 NOT falsely rejected)
        (
            "steps1_zero_to_one_and_terminal_only_end",
            {
                "kind": "phased",
                "terminal_rule": "explicit",
                "phases": [
                    {
                        "phase_id": "p0",
                        "steps": 1,
                        "mode": "logits",
                        "soft_weight": {"start": 0.0, "end": 1.0, "endpoint_convention": "zero_to_one"},
                        "hard_weight": 0.0,
                    }
                ],
                "terminal_spec": {
                    "phase_id": "term",
                    "mode": "hard",
                    "soft_weight": 0.0,
                    "hard_weight": {"start": 0.0, "end": 1.0},
                },
            },
            None,
        ),
        # 2. colabdesign_1based with steps=3 (u=1/3, 2/3, 1.0; unexecuted start=0.0) across cosine & linear
        (
            "colabdesign_1based_hard_cosine_0_to_1",
            {
                "kind": "phased",
                "terminal_rule": "last_phase_end",
                "phases": [
                    {
                        "phase_id": "p0",
                        "steps": 3,
                        "mode": "hard",
                        "soft_weight": 0.0,
                        "hard_weight": {
                            "start": 0.0,
                            "end": 1.0,
                            "curve": "cosine",
                            "endpoint_convention": "colabdesign_1based",
                        },
                    }
                ],
            },
            None,
        ),
        # 3. steps=1 colabdesign_1based (u=1.0 only -> hw=1.0 > 0)
        (
            "steps1_colabdesign_1based_hard_0_to_1",
            {
                "kind": "phased",
                "terminal_rule": "last_phase_end",
                "phases": [
                    {
                        "phase_id": "p0",
                        "steps": 1,
                        "mode": "hard",
                        "soft_weight": 0.0,
                        "hard_weight": {"start": 0.0, "end": 1.0, "endpoint_convention": "colabdesign_1based"},
                    }
                ],
            },
            None,
        ),
        # 4. switchcraft_0based non-terminal phase (u=0, 1/3, 2/3 < 1.0; unexecuted end=1.0) followed by soft phase
        (
            "switchcraft_0based_nonterminal_logits_curve",
            {
                "kind": "phased",
                "terminal_rule": "last_phase_end",
                "phases": [
                    {
                        "phase_id": "p0",
                        "steps": 3,
                        "mode": "logits",
                        "soft_weight": {"start": 0.0, "end": 1.0, "endpoint_convention": "switchcraft_0based"},
                        "hard_weight": 0.0,
                    },
                    {
                        "phase_id": "p1",
                        "steps": 2,
                        "mode": "soft",
                        "soft_weight": 1.0,
                        "hard_weight": 0.0,
                    },
                ],
            },
            None,
        ),
        # 5. terminal_spec with curve='constant' uses start=0.5 even when end=0.0
        (
            "terminal_constant_curve_start0.5_end0",
            {
                "kind": "phased",
                "phases": [],
                "terminal_rule": "explicit",
                "terminal_spec": {
                    "phase_id": "term",
                    "mode": "hard",
                    "hard_weight": {"start": 0.5, "end": 0.0, "curve": "constant"},
                },
            },
            None,
        ),
        # 6. 0-step constant schedule
        (
            "constant_0step_hard",
            {"kind": "constant", "total_steps": 0, "mode": "hard", "soft_weight": 0.0, "hard_weight": 1.0},
            None,
        ),
        # 7. Sparse override on constant schedule must NOT fabricate default mode='soft'
        (
            "constant_sparse_override_sw_only",
            {"kind": "constant", "total_steps": 2, "mode": "hard", "soft_weight": 0.5, "hard_weight": 1.0},
            {"schedule": {"soft_weight": 0.2}},
        ),
        # 8. Sparse override on terminal_spec setting mode='hard' + start=0.0 while keeping base end=1.0
        (
            "terminal_sparse_override_mode_and_start0_keeps_base_end1",
            {
                "kind": "phased",
                "phases": [],
                "terminal_rule": "explicit",
                "terminal_spec": {
                    "phase_id": "term",
                    "mode": "auto",
                    "hard_weight": {"start": 0.5, "end": 1.0, "curve": "linear"},
                },
            },
            {"schedule": {"terminal_spec": {"mode": "hard", "hard_weight": {"start": 0.0}}}},
        ),
        # 9. Sparse override on terminal_spec with base curve='constant' start=0.5 + override mode='hard', end=0.0
        (
            "terminal_sparse_override_inherits_constant_curve",
            {
                "kind": "phased",
                "phases": [],
                "terminal_rule": "explicit",
                "terminal_spec": {
                    "phase_id": "term",
                    "mode": "auto",
                    "hard_weight": {"start": 0.5, "end": 0.2, "curve": "constant"},
                },
            },
            {"schedule": {"terminal_spec": {"mode": "hard", "hard_weight": {"end": 0.0}}}},
        ),
        # 10. Built-in presets + adaptive_plateau
        (
            "preset_colabdesign_with_adaptive",
            {
                "kind": "colabdesign_3stage",
                "soft_iters": 2,
                "temp_iters": 1,
                "hard_iters": 1,
                "adaptive_plateau": {"enabled": True, "patience": 2},
            },
            None,
        ),
        (
            "preset_bindcraft2",
            {"kind": "bindcraft2_3stage", "logit_iters": 2, "anneal_iters": 1, "hard_iters": 1},
            None,
        ),
        (
            "preset_switchcraft",
            {"kind": "switchcraft_4stage", "warmup_iters": 1, "explore_iters": 2, "anneal_iters": 1, "hard_iters": 1},
            None,
        ),
        # 11. Incomplete raw base omitting terminal_rule must NOT force-inject default last_phase_end before explicit override
        (
            "omitted_terminal_rule_overridden_to_explicit_with_steps1_zero_to_one",
            {
                "kind": "phased",
                "phases": [
                    {
                        "phase_id": "p0",
                        "steps": 1,
                        "mode": "logits",
                        "soft_weight": {"start": 0.0, "end": 1.0, "endpoint_convention": "zero_to_one"},
                        "hard_weight": 0.0,
                    }
                ],
            },
            {
                "schedule": {
                    "terminal_rule": "explicit",
                    "terminal_spec": {"phase_id": "term", "mode": "hard", "hard_weight": 1.0},
                }
            },
        ),
        # 12. Non-last phase with unexecuted end=1.0 (N=1 zero_to_one) followed by valid last phase under explicit last_phase_end
        (
            "nonlast_steps1_zero_to_one_with_valid_last_phase_end",
            {
                "kind": "phased",
                "terminal_rule": "last_phase_end",
                "phases": [
                    {
                        "phase_id": "p0",
                        "steps": 1,
                        "mode": "logits",
                        "soft_weight": {"start": 0.0, "end": 1.0, "endpoint_convention": "zero_to_one"},
                        "hard_weight": 0.0,
                    },
                    {
                        "phase_id": "p1",
                        "steps": 1,
                        "mode": "soft",
                        "soft_weight": 1.0,
                        "hard_weight": 0.0,
                    },
                ],
            },
            None,
        ),
        # 13. Valid explicit base + sparse override replacing only phases with steps=1 zero_to_one logits 0->1
        (
            "explicit_base_sparse_phases_override_unexecuted_end",
            {
                "kind": "phased",
                "terminal_rule": "explicit",
                "phases": [{"phase_id": "p0", "steps": 1, "mode": "soft"}],
                "terminal_spec": {"phase_id": "term", "mode": "hard", "hard_weight": 1.0},
            },
            {
                "schedule": {
                    "phases": [
                        {
                            "phase_id": "p0",
                            "steps": 1,
                            "mode": "logits",
                            "soft_weight": {"start": 0.0, "end": 1.0, "endpoint_convention": "zero_to_one"},
                            "hard_weight": 0.0,
                        }
                    ]
                }
            },
        ),
        # 14. Valid fully-defined last_phase_end with curve end < 1.0
        (
            "valid_fully_defined_last_phase_end_logits_0_to_0.8",
            {
                "kind": "phased",
                "terminal_rule": "last_phase_end",
                "phases": [
                    {
                        "phase_id": "p0",
                        "steps": 2,
                        "mode": "logits",
                        "soft_weight": {"start": 0.0, "end": 0.8, "endpoint_convention": "switchcraft_0based"},
                        "hard_weight": 0.0,
                    }
                ],
            },
            None,
        ),
    ]

    for tag, sched, ov in positive_schedules:
        cfg = _cfg_with_schedule(sched, weights_path=dummy_weights)
        resolved = hl_config.resolve_config(config=cfg, overrides=ov, operation="run")
        eff = thaw_json_value(resolved.effective)
        states = _eval_all_schedule_states(eff)
        # Verify v11 provenance preserved on sparse terminal curve override
        if tag == "terminal_sparse_override_mode_and_start0_keeps_base_end1":
            assert resolved.sources["schedule.terminal_spec.hard_weight.start"] == "override"
            assert resolved.sources["schedule.terminal_spec.hard_weight.end"] == "config"
            assert resolved.sources["schedule.terminal_spec.hard_weight.curve"] == "config"
            assert states[-1].rep_params.hard_weight == pytest.approx(1.0, abs=1e-12)
        if tag == "terminal_sparse_override_inherits_constant_curve":
            assert resolved.sources["schedule.terminal_spec.hard_weight.end"] == "override"
            assert resolved.sources["schedule.terminal_spec.hard_weight.start"] == "config"
            assert resolved.sources["schedule.terminal_spec.hard_weight.curve"] == "config"
            assert states[-1].rep_params.hard_weight == pytest.approx(0.5, abs=1e-12)
        if tag == "colabdesign_1based_hard_cosine_0_to_1":
            assert states[0].rep_params.hard_weight > 0.0
            assert states[1].rep_params.hard_weight > states[0].rep_params.hard_weight
            assert states[-1].rep_params.hard_weight == pytest.approx(1.0, abs=1e-12)
        if tag == "steps1_zero_to_one_and_terminal_only_end":
            assert states[0].rep_params.mode == "logits"
            assert states[0].rep_params.soft_weight == pytest.approx(0.0, abs=1e-12)
            assert states[-1].rep_params.mode == "hard"
            assert states[-1].rep_params.hard_weight == pytest.approx(1.0, abs=1e-12)

    # Also confirm CLI check passes (exit 0) for positive curve fixture
    toml_pos = _write_toml_from_dict(
        tmp_path / "pos_steps1.toml",
        _cfg_with_schedule(positive_schedules[0][1], weights_path=dummy_weights),
    )
    rc, stdout_s, stderr_s = _run_cli(
        ["check", "--operation", "run", "--config", str(toml_pos)],
        extensions=exts,
    )
    assert rc == 0, stderr_s
    assert stderr_s == ""
    assert json.loads(stdout_s)["request_status"] == "DONE"



def test_v13_explicit_terminal_rule_and_explicit_null_terminal_spec_base_not_masked(
    tmp_path: Path,
) -> None:
    """Explicit raw base terminal_rule='explicit' with explicit terminal_spec=None fails in config.base and cannot be masked."""
    from hallucination_lab import api as hl_api
    from hallucination_lab.contracts import Request

    dummy_weights = tmp_path / "af3.bin"
    dummy_weights.write_bytes(b"placeholder")
    cfg = _cfg_with_schedule(
        {
            "kind": "phased",
            "terminal_rule": "explicit",
            "terminal_spec": None,
            "phases": [{"phase_id": "p0", "steps": 1, "mode": "soft"}],
        },
        weights_path=dummy_weights,
    )
    ov = {"schedule": {"terminal_spec": {"phase_id": "term", "mode": "hard", "hard_weight": 1.0}}}

    with pytest.raises(HallucinationLabError) as exc_res:
        hl_config.resolve_config(config=cfg, overrides=ov, operation="run")
    assert exc_res.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_res.value.diagnostic.phase == "config.base"
    assert exc_res.value.diagnostic.field == "schedule.terminal_spec"

    out_run = tmp_path / "out_explicit_null"
    ad = _ZeroForwardAdapter()
    with pytest.raises(HallucinationLabError) as exc_run:
        hl_api.run(
            Request(operation="run", inputs={"output_dir": str(out_run)}, config=cfg, overrides=ov),
            extensions=ExtensionBindings(opt_loss=_DummyLoss()),
            adapter=ad,
        )
    assert exc_run.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_run.value.diagnostic.phase == "config.base"
    assert exc_run.value.diagnostic.field == "schedule.terminal_spec"
    assert ad.call_count == 0
    assert not out_run.exists()

    # Contrast: omitting terminal_spec in raw base + supplying via override remains valid (no forced default)
    cfg_omitted = _cfg_with_schedule(
        {
            "kind": "phased",
            "terminal_rule": "explicit",
            "phases": [{"phase_id": "p0", "steps": 1, "mode": "soft"}],
        },
        weights_path=dummy_weights,
    )
    resolved = hl_config.resolve_config(config=cfg_omitted, overrides=ov, operation="run")
    assert resolved.effective["schedule"]["terminal_spec"]["phase_id"] == "term"
