"""API & CLI preflight unit tests for built-in optimizer precision compatibility (M4 v6).

Verifies:
1. Built-in Adam/SGD coefficient degeneration/overflow in declared ``precision.param_dtype``
   fails with ``ErrorCode.CONFIG`` (CLI exit 2) across ``run``, ``check(run)``, ``resume``,
   and ``check(resume)`` strictly BEFORE ``CONTRACT``, ``DESTINATION`` writes, and AF3
   weight loading, while preserving ``USAGE > READ > CONFIG`` and same-stage merged
   lexicographic field ordering.
2. Exact IEEE-754 boundary neighbors checked against installed NumPy / ``ml_dtypes`` oracle
   in tests (production config/api guard remains pure stdlib, zero NumPy/JAX).
3. Normal profiles (default ``native_af3`` with ``param_dtype="float32"`` + model ``bfloat16``,
   ``fp32_verification``, ``fp64_unit``, valid ``bfloat16`` ``SGD`` and ``Adam(b2=0.99)``,
   standalone ``score``, and custom optimizers) remain unaffected.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any, Mapping

import ml_dtypes
import numpy as np
import pytest

import hallucination_lab.api as api
import hallucination_lab.cli as cli
from hallucination_lab.config import validate_builtin_optimizer_precision
from hallucination_lab.contracts import (
    ErrorCode,
    ExtensionBindings,
    ExtensionRef,
    HallucinationLabError,
    PrecisionPolicy,
    Request,
    RequestStatus,
    RunStatus,
    sha256_canonical_json,
)
import hallucination_lab.runtime as runtime
from tests.unit.test_m4_reports_runtime_api_cli import (
    _LoadedParamsOnlyAdapter,
    _example_extensions,
    _make_base_config,
)
from tests.unit.test_m4_repair_v6_runtime import (
    _tree_hashes,
    _write_minimal_toml_config,
)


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


def _bf16_policy() -> PrecisionPolicy:
    return PrecisionPolicy(
        param_dtype="bfloat16",
        model_weights_storage_dtype="native_mixed_bf16_fp32",
        model_compute_dtype="bfloat16",
        output_dtype="float32",
        loss_dtype="float32",
    )


def _policy_dict(pol: PrecisionPolicy) -> dict[str, Any]:
    return {
        "tier": pol.tier,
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


def _make_bf16_cfg(
    *,
    steps: int = 2,
    opt_id: str = "hallucination_lab.adam",
    opt_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pol = _bf16_policy()
    cfg = _make_base_config(steps=steps, param_dtype="bfloat16")
    cfg["precision"] = _policy_dict(pol)
    cfg["optimizer"] = {
        "id": opt_id,
        "version": "1.0.0",
        "params": {} if opt_params is None else dict(opt_params),
    }
    return cfg


class _FailIfTouchedAdapter(_LoadedParamsOnlyAdapter):
    """Sentinel adapter that fails the test if model forward or weights load is ever invoked."""

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Adapter forward() must never run when preflight CONFIG rejects!")


# ---------------------------------------------------------------------------
# 1. run / check(run): Error Precedence & API/CLI Parity
# ---------------------------------------------------------------------------

def test_bf16_default_adam_rejected_config_before_contract_dest_weights_api_and_cli(tmp_path: Path) -> None:
    """Default Adam (b2=0.999) under param_dtype='bfloat16' MUST fail CONFIG before CONTRACT/DESTINATION/AF3."""
    cfg = _make_bf16_cfg(opt_id="hallucination_lab.adam", opt_params={"learning_rate": 0.1})
    existing_dest = tmp_path / "already_exists"
    existing_dest.mkdir()
    absent_dest = tmp_path / "must_not_be_created"
    sentinel_adapter = _FailIfTouchedAdapter(precision_policy=_bf16_policy())

    # 1. API check(run): missing extensions (CONTRACT) + existing output_dir (DESTINATION) -> CONFIG beats both!
    with pytest.raises(HallucinationLabError) as ei:
        api.check(
            Request(operation="check", inputs={"target_operation": "run", "output_dir": str(existing_dest)}, config=copy.deepcopy(cfg)),
            extensions=None,
            adapter=sentinel_adapter,
        )
    assert ei.value.diagnostic.code == ErrorCode.CONFIG
    assert ei.value.diagnostic.phase == "config.merged"
    assert ei.value.diagnostic.field == "optimizer.params.b2"

    # 2. API run(): absent output_dir is NEVER created and sentinel adapter is NEVER invoked
    with pytest.raises(HallucinationLabError) as ei_run:
        api.run(
            Request(operation="run", inputs={"output_dir": str(absent_dest)}, config=copy.deepcopy(cfg)),
            extensions=None,
            adapter=sentinel_adapter,
        )
    assert ei_run.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_run.value.diagnostic.field == "optimizer.params.b2"
    assert not absent_dest.exists()

    # 3. CLI check(run) & run parity (exit code 2, stdout empty, stderr safe JSON with CONFIG)
    toml_path = _write_minimal_toml_config(tmp_path / "bf16_adam_default.toml", cfg)
    for argv in [
        ["check", "--operation", "run", "--config", str(toml_path), "--output", str(existing_dest)],
        ["run", "--config", str(toml_path), "--output", str(absent_dest)],
    ]:
        rc, out, err = _run_cli(argv, adapter=sentinel_adapter)
        assert rc == 2 and out == ""
        doc = json.loads(err)
        assert doc["error"]["code"] == "CONFIG"
        assert doc["error"]["field"] == "optimizer.params.b2"
    assert not absent_dest.exists()

    # 4. Stage precedence: USAGE (conflicting extensions) and READ (missing config) STILL beat CONFIG
    with pytest.raises(HallucinationLabError) as ei_usage:
        api.check(
            Request(
                operation="check",
                inputs={"target_operation": "run", "config_path": str(toml_path), "loss_impl": "a.b:c"},
            ),
            extensions=ExtensionBindings(opt_loss="a.b:d"),
            adapter=sentinel_adapter,
        )
    assert ei_usage.value.diagnostic.code == ErrorCode.USAGE
    assert ei_usage.value.diagnostic.field == "inputs.loss_impl"

    with pytest.raises(HallucinationLabError) as ei_read:
        api.check(
            Request(
                operation="check",
                inputs={"target_operation": "run", "config_path": str(tmp_path / "missing.toml")},
            ),
            adapter=sentinel_adapter,
        )
    assert ei_read.value.diagnostic.code == ErrorCode.READ

    # 5. Same-stage merged CONFIG lexicographic ordering with OTHER merged errors!
    # 5a-i. Missing [loss] ("loss" < "optimizer.params.b2") in config.merged beats optimizer.params.b2
    cfg_no_loss = copy.deepcopy(cfg)
    del cfg_no_loss["loss"]
    with pytest.raises(HallucinationLabError) as ei_loss:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_no_loss),
            extensions=None,
            adapter=sentinel_adapter,
        )
    assert ei_loss.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_loss.value.diagnostic.phase == "config.merged"
    assert ei_loss.value.diagnostic.field == "loss"

    # 5a-ii. Incomplete [loss] ("loss.version" < "optimizer.params.b2") beats optimizer.params.b2 even with extensions
    cfg_no_loss_ver = copy.deepcopy(cfg)
    del cfg_no_loss_ver["loss"]["version"]
    with pytest.raises(HallucinationLabError) as ei_lv:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_no_loss_ver),
            extensions=_example_extensions(),
            adapter=sentinel_adapter,
        )
    assert ei_lv.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_lv.value.diagnostic.phase == "config.merged"
    assert ei_lv.value.diagnostic.field == "loss.version"

    # 5b. optimizer.params.b2 < problem.init_vars and < schedule (both pure config.merged errors!)
    # First confirm problem.init_mode="explicit" without init_vars fires at config.merged when optimizer is valid:
    cfg_explicit_valid_opt = copy.deepcopy(cfg)
    cfg_explicit_valid_opt["optimizer"]["params"] = {"learning_rate": 0.1, "b1": 0.9, "b2": 0.99}
    cfg_explicit_valid_opt["problem"]["init_mode"] = "explicit"
    cfg_explicit_valid_opt["problem"].pop("init_vars", None)
    cfg_explicit_valid_opt["problem"].pop("init_vars_path", None)
    with pytest.raises(HallucinationLabError) as ei_pi_only:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_explicit_valid_opt),
            extensions=_example_extensions(),
            adapter=sentinel_adapter,
        )
    assert ei_pi_only.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_pi_only.value.diagnostic.phase == "config.merged"
    assert ei_pi_only.value.diagnostic.field == "problem.init_vars"

    # Now combine with bf16 default Adam (b2=0.999) + missing [schedule] -> optimizer.params.b2 wins!
    cfg_vs_merged_later = copy.deepcopy(cfg)
    cfg_vs_merged_later["problem"]["init_mode"] = "explicit"
    cfg_vs_merged_later["problem"].pop("init_vars", None)
    cfg_vs_merged_later["problem"].pop("init_vars_path", None)
    del cfg_vs_merged_later["schedule"]
    with pytest.raises(HallucinationLabError) as ei_ret:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_vs_merged_later),
            extensions=_example_extensions(),
            adapter=sentinel_adapter,
        )
    assert ei_ret.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_ret.value.diagnostic.phase == "config.merged"
    assert ei_ret.value.diagnostic.field == "optimizer.params.b2"

    # 5c. Both b1 and b2 degenerate under bf16 -> lexicographically earlier optimizer.params.b1 wins
    cfg_both_betas = _make_bf16_cfg(opt_id="hallucination_lab.adam", opt_params={"b1": 0.999, "b2": 0.999})
    with pytest.raises(HallucinationLabError) as ei_b1:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_both_betas),
            extensions=_example_extensions(),
            adapter=sentinel_adapter,
        )
    assert ei_b1.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_b1.value.diagnostic.field == "optimizer.params.b1"


# ---------------------------------------------------------------------------
# 2. Exact IEEE-754 Boundary Neighbors vs NumPy / ml_dtypes Oracle
# ---------------------------------------------------------------------------

def test_dtype_boundaries_match_numpy_ml_dtypes_oracle(tmp_path: Path) -> None:
    """Verify exact 1-ULP boundary neighbors across bfloat16, float32, float64 against NumPy/ml_dtypes oracle."""
    def _oracle_bf16(x: float) -> float:
        return float(np.asarray(x, dtype=ml_dtypes.bfloat16))

    def _oracle_f32(x: float) -> float:
        return float(np.asarray(x, dtype=np.float32))

    # --- bfloat16 upper boundary around 1 - 2^-9 - 2^-25 (double-rounding midpoint) ---
    bf16_mid_tie = (1.0 - 2.0**-9) - 2.0**-25  # 0.99804684519767761 -> rounds to 1.0 in f32->bf16
    bf16_below = math.nextafter(bf16_mid_tie, 0.0)
    assert _oracle_bf16(bf16_below) < 1.0
    assert _oracle_bf16(bf16_mid_tie) == 1.0

    # Valid neighbor below midpoint passes check(run)
    cfg_ok = _make_bf16_cfg(opt_id="hallucination_lab.adam", opt_params={"b1": 0.9, "b2": bf16_below, "eps": 1e-8})
    rec_ok = api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=cfg_ok),
        extensions=_example_extensions(),
        adapter=_FailIfTouchedAdapter(precision_policy=_bf16_policy()),
    )
    assert rec_ok.payload["ok"] is True

    # Exact tie rounding to 1.0 fails CONFIG
    cfg_bad = _make_bf16_cfg(opt_id="hallucination_lab.adam", opt_params={"b1": 0.9, "b2": bf16_mid_tie, "eps": 1e-8})
    with pytest.raises(HallucinationLabError) as ei:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_bad),
            extensions=_example_extensions(),
            adapter=_FailIfTouchedAdapter(precision_policy=_bf16_policy()),
        )
    assert ei.value.diagnostic.code == ErrorCode.CONFIG
    assert ei.value.diagnostic.field == "optimizer.params.b2"

    # --- bfloat16 lower underflow boundary around 2^-134 (exact 1-ULP double-rounding neighbor) ---
    bf16_zero_tie = 2.0**-134 + 2.0**-150  # f32 ties-to-even -> 2^-134 (0x00008000) -> bf16 ties-to-even -> 0.0
    bf16_above_zero = math.nextafter(bf16_zero_tie, math.inf)  # f32 -> 0x00008001 -> bf16 -> 2^-133 > 0.0
    assert _oracle_bf16(bf16_zero_tie) == 0.0
    assert _oracle_bf16(bf16_above_zero) > 0.0

    rec_eps_ok = api.check(
        Request(
            operation="check",
            inputs={"target_operation": "run"},
            config=_make_bf16_cfg(opt_id="hallucination_lab.adam", opt_params={"b1": 0.9, "b2": 0.99, "eps": bf16_above_zero}),
        ),
        extensions=_example_extensions(),
        adapter=_FailIfTouchedAdapter(precision_policy=_bf16_policy()),
    )
    assert rec_eps_ok.payload["ok"] is True

    with pytest.raises(HallucinationLabError) as ei_eps:
        api.check(
            Request(
                operation="check",
                inputs={"target_operation": "run"},
                config=_make_bf16_cfg(opt_id="hallucination_lab.adam", opt_params={"b1": 0.9, "b2": 0.99, "eps": bf16_zero_tie}),
            ),
            extensions=_example_extensions(),
            adapter=_FailIfTouchedAdapter(precision_policy=_bf16_policy()),
        )
    assert ei_eps.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_eps.value.diagnostic.field == "optimizer.params.eps"

    # Active norm_seq_grad=True with underflowing grad_norm_eps -> CONFIG; inactive norm_seq_grad=False -> OK
    with pytest.raises(HallucinationLabError) as ei_gne:
        api.check(
            Request(
                operation="check",
                inputs={"target_operation": "run"},
                config=_make_bf16_cfg(
                    opt_id="hallucination_lab.sgd",
                    opt_params={"norm_seq_grad": True, "grad_norm_eps": bf16_zero_tie},
                ),
            ),
            extensions=_example_extensions(),
            adapter=_FailIfTouchedAdapter(precision_policy=_bf16_policy()),
        )
    assert ei_gne.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_gne.value.diagnostic.field == "optimizer.params.grad_norm_eps"

    rec_inactive_gne = api.check(
        Request(
            operation="check",
            inputs={"target_operation": "run"},
            config=_make_bf16_cfg(
                opt_id="hallucination_lab.sgd",
                opt_params={"norm_seq_grad": False, "grad_norm_eps": bf16_zero_tie},
            ),
        ),
        extensions=_example_extensions(),
        adapter=_FailIfTouchedAdapter(precision_policy=_bf16_policy()),
    )
    assert rec_inactive_gne.payload["ok"] is True

    # --- SGD momentum boundaries & deliberate legal zeros ---
    # Legal deliberate zeros (lr=0.0, momentum=0.0, weight_decay=0.0) MUST remain allowed!
    rec_zeros = api.check(
        Request(
            operation="check",
            inputs={"target_operation": "run"},
            config=_make_bf16_cfg(
                opt_id="hallucination_lab.sgd",
                opt_params={"learning_rate": 0.0, "momentum": 0.0, "weight_decay": 0.0},
            ),
        ),
        extensions=_example_extensions(),
        adapter=_FailIfTouchedAdapter(precision_policy=_bf16_policy()),
    )
    assert rec_zeros.payload["ok"] is True

    # SGD momentum=0.999 rounds to 1.0 in bf16 -> CONFIG
    with pytest.raises(HallucinationLabError) as ei_mom1:
        api.check(
            Request(
                operation="check",
                inputs={"target_operation": "run"},
                config=_make_bf16_cfg(opt_id="hallucination_lab.sgd", opt_params={"momentum": 0.999}),
            ),
            extensions=_example_extensions(),
            adapter=_FailIfTouchedAdapter(precision_policy=_bf16_policy()),
        )
    assert ei_mom1.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_mom1.value.diagnostic.field == "optimizer.params.momentum"

    # SGD nesterov=True with momentum underflowing to 0.0 in bf16 -> CONFIG
    with pytest.raises(HallucinationLabError) as ei_nest:
        api.check(
            Request(
                operation="check",
                inputs={"target_operation": "run"},
                config=_make_bf16_cfg(
                    opt_id="hallucination_lab.sgd",
                    opt_params={"momentum": bf16_zero_tie, "nesterov": True},
                ),
            ),
            extensions=_example_extensions(),
            adapter=_FailIfTouchedAdapter(precision_policy=_bf16_policy()),
        )
    assert ei_nest.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_nest.value.diagnostic.field == "optimizer.params.momentum"

    # --- bfloat16 finite-to-inf overflow boundary (exact 1-ULP double-rounding neighbor) ---
    # 0x7F7F8000 = (2 - 2^-8)*2^127 is midpoint between max finite bf16 (0x7F7F) and +inf (0x7F80, even).
    bf16_ovf_tie = (2.0 - 2.0**-8) * (2.0**127) - (2.0**103)
    bf16_ovf_below = math.nextafter(bf16_ovf_tie, 0.0)
    assert math.isfinite(_oracle_f32(bf16_ovf_tie)) and math.isinf(_oracle_bf16(bf16_ovf_tie))
    assert math.isfinite(_oracle_bf16(bf16_ovf_below))
    # Unset schedule.learning_rate (0.2 in _make_base_config) so optimizer.params.learning_rate is active
    # under active effective-LR semantics.
    cfg_bf_ovf_ok = _make_bf16_cfg(opt_id="hallucination_lab.sgd", opt_params={"learning_rate": bf16_ovf_below})
    cfg_bf_ovf_ok["schedule"].pop("learning_rate", None)
    assert api.check(
        Request(
            operation="check",
            inputs={"target_operation": "run"},
            config=cfg_bf_ovf_ok,
        ),
        extensions=_example_extensions(),
        adapter=_FailIfTouchedAdapter(precision_policy=_bf16_policy()),
    ).payload["ok"] is True
    for coef_name in ("learning_rate", "weight_decay"):
        cfg_bf_ovf_bad = _make_bf16_cfg(opt_id="hallucination_lab.sgd", opt_params={coef_name: bf16_ovf_tie})
        if coef_name == "learning_rate":
            cfg_bf_ovf_bad["schedule"].pop("learning_rate", None)
        with pytest.raises(HallucinationLabError) as ei_ovf:
            api.check(
                Request(
                    operation="check",
                    inputs={"target_operation": "run"},
                    config=cfg_bf_ovf_bad,
                ),
                extensions=_example_extensions(),
                adapter=_FailIfTouchedAdapter(precision_policy=_bf16_policy()),
            )
        assert ei_ovf.value.diagnostic.code == ErrorCode.CONFIG
        assert ei_ovf.value.diagnostic.field == f"optimizer.params.{coef_name}"

    # --- float32 boundaries ---
    f32_b2_ok = 1.0 - 2.0**-24
    f32_b2_bad = 1.0 - 2.0**-25
    assert _oracle_f32(f32_b2_ok) < 1.0 and _oracle_f32(f32_b2_bad) == 1.0
    pol_nat = PrecisionPolicy.native_af3()

    cfg_f32_ok = _make_base_config(steps=1)
    cfg_f32_ok["precision"] = _policy_dict(pol_nat)
    cfg_f32_ok["optimizer"] = {"id": "hallucination_lab.adam", "version": "1.0.0", "params": {"b2": f32_b2_ok}}
    assert api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=cfg_f32_ok),
        extensions=_example_extensions(),
        adapter=_FailIfTouchedAdapter(precision_policy=pol_nat),
    ).payload["ok"] is True

    cfg_f32_bad = copy.deepcopy(cfg_f32_ok)
    cfg_f32_bad["optimizer"]["params"]["b2"] = f32_b2_bad
    with pytest.raises(HallucinationLabError) as ei_f32_b2:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_f32_bad),
            extensions=_example_extensions(),
            adapter=_FailIfTouchedAdapter(precision_policy=pol_nat),
        )
    assert ei_f32_b2.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_f32_b2.value.diagnostic.field == "optimizer.params.b2"

    # float32 eps underflow (1e-46 -> 0.0 in f32)
    assert _oracle_f32(1e-46) == 0.0 and _oracle_f32(1e-45) > 0.0
    cfg_f32_eps_bad = copy.deepcopy(cfg_f32_ok)
    cfg_f32_eps_bad["optimizer"]["params"] = {"b2": 0.999, "eps": 1e-46}
    with pytest.raises(HallucinationLabError) as ei_f32_eps:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_f32_eps_bad),
            extensions=_example_extensions(),
            adapter=_FailIfTouchedAdapter(precision_policy=pol_nat),
        )
    assert ei_f32_eps.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_f32_eps.value.diagnostic.field == "optimizer.params.eps"

    # float32 OverflowError (> 3.4028235e38); unset schedule.learning_rate so optimizer.params.learning_rate is active
    cfg_f32_ovf = copy.deepcopy(cfg_f32_ok)
    cfg_f32_ovf["schedule"].pop("learning_rate", None)
    cfg_f32_ovf["optimizer"]["params"] = {"learning_rate": 1e39}
    with pytest.raises(HallucinationLabError) as ei_f32_ovf:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_f32_ovf),
            extensions=_example_extensions(),
            adapter=_FailIfTouchedAdapter(precision_policy=pol_nat),
        )
    assert ei_f32_ovf.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_f32_ovf.value.diagnostic.field == "optimizer.params.learning_rate"


# ---------------------------------------------------------------------------
# 3. Normal Profiles, Standalone score, and Custom Optimizers Unaffected
# ---------------------------------------------------------------------------

def test_normal_profiles_score_and_custom_optimizers_unaffected(tmp_path: Path) -> None:
    """native_af3, fp32_verification, fp64_unit, valid bf16 SGD/Adam, score, and custom optimizers MUST work."""
    # 1. Default native_af3 (param_dtype="float32", model_compute_dtype="bfloat16") + default Adam
    pol_native = PrecisionPolicy.native_af3()
    cfg_nat = _make_base_config(steps=1)
    cfg_nat["precision"] = _policy_dict(pol_native)
    r_nat = api.run(
        Request(operation="run", inputs={"output_dir": str(tmp_path / "run_native")}, config=cfg_nat),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(precision_policy=pol_native),
    )
    assert r_nat.run_status == RunStatus.COMPLETED

    # 2. fp32_verification + default Adam
    pol_f32 = PrecisionPolicy.fp32_verification()
    cfg_f32 = _make_base_config(steps=1)
    cfg_f32["precision"] = _policy_dict(pol_f32)
    r_f32 = api.run(
        Request(operation="run", inputs={"output_dir": str(tmp_path / "run_f32")}, config=cfg_f32),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(precision_policy=pol_f32),
    )
    assert r_f32.run_status == RunStatus.COMPLETED

    # 3. fp64_unit + extreme float64-only Adam params (b2 = 1 - 1e-12, eps = 1e-100)
    pol_f64 = PrecisionPolicy.fp64_unit()
    cfg_f64 = _make_base_config(steps=1, param_dtype="float64")
    cfg_f64["precision"] = _policy_dict(pol_f64)
    cfg_f64["optimizer"] = {
        "id": "hallucination_lab.adam",
        "version": "1.0.0",
        "params": {"learning_rate": 0.1, "b1": 0.9, "b2": 1.0 - 1e-12, "eps": 1e-100},
    }
    ck_f64 = api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=cfg_f64),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(precision_policy=pol_f64),
    )
    assert ck_f64.payload["ok"] is True

    # 4. Valid param_dtype="bfloat16" + SGD and valid Adam(b1=0.9, b2=0.99)
    pol_bf = _bf16_policy()
    r_bf_sgd = api.run(
        Request(
            operation="run",
            inputs={"output_dir": str(tmp_path / "run_bf16_sgd")},
            config=_make_bf16_cfg(steps=1, opt_id="hallucination_lab.sgd", opt_params={"learning_rate": 0.1, "momentum": 0.9}),
        ),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(precision_policy=pol_bf),
    )
    assert r_bf_sgd.run_status == RunStatus.COMPLETED

    r_bf_adam = api.run(
        Request(
            operation="run",
            inputs={"output_dir": str(tmp_path / "run_bf16_adam99")},
            config=_make_bf16_cfg(steps=1, opt_id="hallucination_lab.adam", opt_params={"learning_rate": 0.1, "b1": 0.9, "b2": 0.99}),
        ),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(precision_policy=pol_bf),
    )
    assert r_bf_adam.run_status == RunStatus.COMPLETED

    # 5. Standalone score & check(score) with param_dtype="bfloat16" + default Adam MUST NOT be blocked
    cfg_score_bf = _make_bf16_cfg(opt_id="hallucination_lab.adam", opt_params={"learning_rate": 0.1})
    ck_score = api.check(
        Request(
            operation="check",
            inputs={"target_operation": "score", "candidate": {"var_seqs": {"binder": "AAAA"}}},
            config=copy.deepcopy(cfg_score_bf),
        ),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(precision_policy=pol_bf),
    )
    assert ck_score.payload["ok"] is True

    sc_rec = api.score(
        Request(
            operation="score",
            inputs={"candidate": {"var_seqs": {"binder": "AAAA"}}},
            config=copy.deepcopy(cfg_score_bf),
        ),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(precision_policy=pol_bf),
    )
    assert sc_rec.request_status == RequestStatus.DONE

    # 6. Custom user optimizer under param_dtype="bfloat16" MUST NOT be blocked by built-in guard
    cfg_custom_bf = _make_bf16_cfg(
        steps=1,
        opt_id="examples.clipped_rmsprop",
        opt_params={"learning_rate": 0.05, "decay": 0.999, "eps": 1e-8, "clip_norm": 5.0},
    )
    cfg_custom_bf["optimizer"]["state_version"] = 1
    cfg_custom_bf["optimizer"]["restore_compatibility"] = "examples.clipped_rmsprop.v1"
    ck_custom = api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=cfg_custom_bf),
        extensions=ExtensionBindings(
            opt_loss=ExtensionRef("examples.m4_custom_extensions:build_contact_loss"),
            optimizer=ExtensionRef("examples.m4_custom_extensions:build_clipped_rmsprop"),
        ),
        adapter=_LoadedParamsOnlyAdapter(precision_policy=pol_bf),
    )
    assert ck_custom.payload["ok"] is True


# ---------------------------------------------------------------------------
# 4. resume & check(resume): Shared Helper Rejects Incompatible Snapshot Before Destination
# ---------------------------------------------------------------------------

def test_resume_and_check_resume_reject_incompatible_bf16_adam_before_dest_api_and_cli(tmp_path: Path) -> None:
    """check(resume) and resume MUST call config.validate_builtin_optimizer_precision before CONTRACT/DESTINATION/AF3."""
    pol_bf = _bf16_policy()
    parent_dir = tmp_path / "valid_bf16_parent"
    orig_on_commit = runtime.RuntimeLoopHooks.on_commit

    def _cp_stop_c0(self: Any, loop_state: Any, *args: Any, **kwargs: Any) -> None:
        orig_on_commit(self, loop_state, *args, **kwargs)
        if self.store.run_dir == parent_dir.resolve() and int(loop_state.commit_seq) == 0:
            api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(parent_dir)}))
            api.stop(Request(operation="stop", inputs={"run_dir": str(parent_dir)}))

    mp = pytest.MonkeyPatch()
    mp.setattr(runtime.RuntimeLoopHooks, "on_commit", _cp_stop_c0)
    try:
        r_parent = api.run(
            Request(
                operation="run",
                inputs={"output_dir": str(parent_dir)},
                config=_make_bf16_cfg(steps=2, opt_id="hallucination_lab.adam", opt_params={"learning_rate": 0.1, "b1": 0.9, "b2": 0.99}),
            ),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(precision_policy=pol_bf),
        )
    finally:
        mp.undo()

    assert r_parent.run_status == RunStatus.STOPPED
    snap_id = r_parent.payload["snapshots"][0]["snapshot_id"]

    # Positive baseline: valid bfloat16 Adam(b2=0.99) snapshot passes check(resume) and resume cleanly!
    valid_child = tmp_path / "valid_bf16_child"
    r_child = api.resume(
        Request(operation="resume", inputs={"run_dir": str(parent_dir), "snapshot_id": snap_id, "output_dir": str(valid_child)}),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(precision_policy=pol_bf),
    )
    assert r_child.run_status == RunStatus.COMPLETED

    # Build a cryptographically intact legacy snapshot whose resolved_config.json has bf16 + Adam(b2=0.999)
    import shutil
    legacy_bad_parent = tmp_path / "legacy_bf16_adam999_parent"
    shutil.copytree(parent_dir, legacy_bad_parent)

    rc_path = legacy_bad_parent / "config" / "resolved_config.json"
    rc_doc = json.loads(rc_path.read_text(encoding="utf-8"))
    rc_doc["effective"]["optimizer"]["params"]["b2"] = 0.999
    new_cfg_digest = sha256_canonical_json(rc_doc["effective"])
    rc_doc["config_digest"] = new_cfg_digest
    rc_bytes = (json.dumps(rc_doc, sort_keys=True, indent=2) + "\n").encode("utf-8")
    rc_path.write_bytes(rc_bytes)
    new_rc_sha = hashlib.sha256(rc_bytes).hexdigest()

    # Re-seal snapshot.json, manifest, and current.json so snapshot passes INTEGRITY and reaches CONFIG guard!
    snap_json_path = legacy_bad_parent / "snapshots" / snap_id / "snapshot.json"
    snap_doc = json.loads(snap_json_path.read_text(encoding="utf-8"))
    snap_doc["file_hashes"]["config/resolved_config.json"] = new_rc_sha
    snap_doc["compatibility"]["config_digest"] = new_cfg_digest
    snap_doc["compatibility"]["extensions"]["optimizer"]["params"]["b2"] = 0.999
    snap_body = {k: v for k, v in snap_doc.items() if k != "integrity_digest"}
    new_snap_integrity = sha256_canonical_json(snap_body)
    snap_doc["integrity_digest"] = new_snap_integrity
    snap_bytes = (json.dumps(snap_doc, sort_keys=True, indent=2) + "\n").encode("utf-8")
    snap_json_path.write_bytes(snap_bytes)
    new_snap_sha = hashlib.sha256(snap_bytes).hexdigest()

    ptr_path = legacy_bad_parent / "current.json"
    ptr_doc = json.loads(ptr_path.read_text(encoding="utf-8"))
    man_path = legacy_bad_parent / ptr_doc["manifest_relpath"]
    man_doc = json.loads(man_path.read_text(encoding="utf-8"))
    man_doc["config_digest"] = new_cfg_digest
    man_doc["artifacts"]["static_files"]["config/resolved_config.json"] = new_rc_sha
    for se in man_doc["artifacts"]["snapshots"]:
        if se["snapshot_id"] == snap_id:
            se["manifest_sha256"] = new_snap_sha
            se["integrity_digest"] = new_snap_integrity
    man_bytes = (json.dumps(man_doc, sort_keys=True, indent=2) + "\n").encode("utf-8")
    man_path.write_bytes(man_bytes)
    ptr_doc["manifest_sha256"] = hashlib.sha256(man_bytes).hexdigest()
    ptr_path.write_text(json.dumps(ptr_doc, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    # Sanity: direct call to C's shared helper rejects the reconstructed effective config
    with pytest.raises(HallucinationLabError) as ei_direct:
        validate_builtin_optimizer_precision(rc_doc["effective"])
    assert ei_direct.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_direct.value.diagnostic.field == "optimizer.params.b2"

    parent_hashes_before = _tree_hashes(legacy_bad_parent)
    existing_dest = tmp_path / "existing_resume_dest"
    existing_dest.mkdir()
    absent_dest = tmp_path / "absent_resume_dest"
    sentinel_adapter = _FailIfTouchedAdapter(precision_policy=pol_bf)

    # API check(resume) & resume: CONFIG beats missing extensions (CONTRACT) & existing output_dir (DESTINATION)!
    for op_req in [
        Request(
            operation="check",
            inputs={
                "target_operation": "resume",
                "run_dir": str(legacy_bad_parent),
                "snapshot_id": snap_id,
                "output_dir": str(existing_dest),
            },
        ),
        Request(
            operation="resume",
            inputs={
                "run_dir": str(legacy_bad_parent),
                "snapshot_id": snap_id,
                "output_dir": str(existing_dest),
            },
        ),
        Request(
            operation="resume",
            inputs={
                "run_dir": str(legacy_bad_parent),
                "snapshot_id": snap_id,
                "output_dir": str(absent_dest),
            },
        ),
    ]:
        with pytest.raises(HallucinationLabError) as ei_res:
            api.execute(op_req, extensions=None, adapter=sentinel_adapter)
        assert ei_res.value.diagnostic.code == ErrorCode.CONFIG
        assert ei_res.value.diagnostic.field == "optimizer.params.b2"

    # CLI check(resume) & resume parity (exit 2 CONFIG, zero writes)
    for argv in [
        ["check", "--operation", "resume", "--run-dir", str(legacy_bad_parent), "--snapshot-id", snap_id, "--output", str(existing_dest)],
        ["resume", "--run-dir", str(legacy_bad_parent), "--snapshot-id", snap_id, "--output", str(absent_dest)],
    ]:
        rc, out, err = _run_cli(argv, adapter=sentinel_adapter)
        assert rc == 2 and out == ""
        doc = json.loads(err)
        assert doc["error"]["code"] == "CONFIG"
        assert doc["error"]["field"] == "optimizer.params.b2"

    assert not absent_dest.exists()
    assert _tree_hashes(legacy_bad_parent) == parent_hashes_before

    # Precedence on resume: USAGE (colliding extensions) and READ (missing run_dir) still beat CONFIG
    with pytest.raises(HallucinationLabError) as ei_res_usage:
        api.check(
            Request(
                operation="check",
                inputs={
                    "target_operation": "resume",
                    "run_dir": str(legacy_bad_parent),
                    "snapshot_id": snap_id,
                    "loss_impl": "a.b:c",
                },
            ),
            extensions=ExtensionBindings(opt_loss="a.b:d"),
            adapter=sentinel_adapter,
        )
    assert ei_res_usage.value.diagnostic.code == ErrorCode.USAGE
    assert ei_res_usage.value.diagnostic.field == "inputs.loss_impl"

    with pytest.raises(HallucinationLabError) as ei_res_read:
        api.resume(
            Request(
                operation="resume",
                inputs={
                    "run_dir": str(tmp_path / "does_not_exist_parent"),
                    "snapshot_id": snap_id,
                    "output_dir": str(existing_dest),
                },
            ),
            adapter=sentinel_adapter,
        )
    assert ei_res_read.value.diagnostic.code == ErrorCode.READ

    # Single-source-of-truth check: api.py imports and delegates to config.validate_builtin_optimizer_precision
    assert api.validate_builtin_optimizer_precision is validate_builtin_optimizer_precision
