"""Targeted M4 v11 unit & CLI/schedule-evaluation contract tests (CPU-only).

Covers sparse ParamCurve overrides & post-merge default materialization:
1. Python mapping and CLI --set parity for partial schedule.terminal_spec.* curve
   overrides (preserving unoverridden end/curve/endpoint_convention values & base
   provenance) verified through real api._build_schedule construction and step /
   terminal state evaluation.
2. Sparse base curves (only start) materializing dynamic end = effective_start and
   default curve/endpoint_convention with 'default' provenance (not 'config').
3. All 7 curve-capable SchedulePhaseSpec fields (alpha, temperature, soft_weight,
   hard_weight, recycle_count, learning_rate, step_scale) under terminal_spec and phases.
4. Scalar <-> curve replacement, null clearing, phases array whole-replacement,
   schedule.kind switching, unknown/bad base non-masking, and merged exponential checks.
"""

from __future__ import annotations

import copy
import io
import json
import math
from pathlib import Path
from typing import Any, Mapping

import pytest

from hallucination_lab import api as hl_api
from hallucination_lab import cli as hl_cli
from hallucination_lab import config as hl_config
from hallucination_lab.contracts import (
    ErrorCode,
    ExtensionBindings,
    HallucinationLabError,
    LossMetadata,
    OptimizerMetadata,
    thaw_json_value,
)


_EXAMPLE_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "examples" / "m4_example_config.toml"
)


def _phased_cfg(
    *,
    phases: list[dict[str, Any]] | None = None,
    terminal_rule: str = "explicit",
    terminal_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if phases is None:
        phases = [
            {
                "phase_id": "p0",
                "steps": 3,
                "mode": "soft",
                "alpha": 1.0,
                "temperature": {
                    "start": 3.0,
                    "end": 1.0,
                    "curve": "linear",
                    "endpoint_convention": "zero_to_one",
                },
                "soft_weight": 1.0,
                "hard_weight": 0.0,
            }
        ]
    sched: dict[str, Any] = {
        "kind": "phased",
        "terminal_rule": terminal_rule,
        "phases": phases,
    }
    if terminal_spec is not None:
        sched["terminal_spec"] = terminal_spec
    return {
        "version": 1,
        "model": {"backend": "af3"},
        "loss": {"id": "demo.loss", "version": "1.0.0", "params": {}},
        "problem": {
            "design_vars": {"v_core": 4},
            "states": [
                {
                    "state_id": "s0",
                    "chains": [{"kind": "protein", "chain_id": "A", "length": 4}],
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
        "schedule": sched,
    }


def _eval_terminal_rep_params(effective_cfg: Mapping[str, Any]) -> tuple[Any, list[Any]]:
    """Build real PhasedSchedule via api._build_schedule and step through all phases to terminal state."""
    sched, _ = hl_api._build_schedule(effective_cfg)
    state = sched.initial_state()
    step_states = [state]
    for _ in range(sched.total_steps):
        state = sched.advance(state)
        step_states.append(state)
    return state, step_states


# ---------------------------------------------------------------------------
# 1. Partial curve override: Python + CLI --set parity + real schedule eval
# ---------------------------------------------------------------------------

def test_v11_astra1_terminal_curve_partial_override_python_cli_and_real_schedule_eval(
    tmp_path: Path,
) -> None:
    """Overriding only start on terminal_spec.temperature preserves end/curve/endpoint_convention, sources, and real terminal temp."""
    base_term = {
        "phase_id": "term",
        "steps": 1,
        "mode": "hard",
        "soft_weight": 1.0,
        "hard_weight": 1.0,
        "temperature": {
            "start": 3,
            "end": 2,
            "curve": "cosine",
            "endpoint_convention": "colabdesign_1based",
        },
    }
    cfg = _phased_cfg(terminal_rule="explicit", terminal_spec=base_term)

    # A. Python mapping override: only start=5
    res_py = hl_config.resolve_config(
        config=cfg,
        overrides={"schedule": {"terminal_spec": {"temperature": {"start": 5}}}},
        operation="run",
    )
    eff_temp = thaw_json_value(res_py.effective["schedule"]["terminal_spec"]["temperature"])
    assert eff_temp == {
        "start": 5.0,
        "end": 2.0,
        "curve": "cosine",
        "endpoint_convention": "colabdesign_1based",
    }
    assert res_py.sources["schedule.terminal_spec.temperature.start"] == "override"
    assert res_py.sources["schedule.terminal_spec.temperature.end"] == "config"
    assert res_py.sources["schedule.terminal_spec.temperature.curve"] == "config"
    assert res_py.sources["schedule.terminal_spec.temperature.endpoint_convention"] == "config"

    # Real PhasedSchedule construction & execution:
    # Phase p0 (steps=3, linear 3->1, zero_to_one): steps 0,1,2 -> temps 3.0, 2.0, 1.0
    # Terminal step (step=3, colabdesign_1based with steps=1 => u=1.0): temp MUST be end=2.0 (NOT 5.0!)
    term_state, all_states = _eval_terminal_rep_params(res_py.effective)
    assert math.isclose(all_states[0].rep_params.temperature, 3.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(all_states[1].rep_params.temperature, 2.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(all_states[2].rep_params.temperature, 1.0, rel_tol=0.0, abs_tol=1e-12)
    assert term_state.phase_id == "term"
    assert math.isclose(term_state.rep_params.temperature, 2.0, rel_tol=0.0, abs_tol=1e-12)

    # Multi-step terminal_spec cosine evaluation (steps=3, colabdesign_1based: u=1/3, 2/3, 1.0)
    # Also test 0-step phased schedule (phases=[], terminal_rule='explicit') directly!
    cfg_zero = _phased_cfg(
        phases=[],
        terminal_rule="explicit",
        terminal_spec={**base_term, "steps": 3},
    )
    res_zero = hl_config.resolve_config(
        config=cfg_zero,
        overrides={"schedule": {"terminal_spec": {"temperature": {"start": 5}}}},
        operation="run",
    )
    sched_zero, _ = hl_api._build_schedule(res_zero.effective)
    tc = sched_zero.terminal_spec.temperature
    assert math.isclose(tc.evaluate(0, 3), 2.0 + 1.5 * (1.0 + math.cos(math.pi / 3.0)), abs_tol=1e-12)
    assert math.isclose(tc.evaluate(1, 3), 2.0 + 1.5 * (1.0 + math.cos(2.0 * math.pi / 3.0)), abs_tol=1e-12)
    assert math.isclose(tc.evaluate(2, 3), 2.0, abs_tol=1e-12)
    # Terminal initial state (steps=1 in 0-step terminal_spec evaluation via schedule.initial_state)
    cfg_zero_1 = _phased_cfg(phases=[], terminal_rule="explicit", terminal_spec=base_term)
    res_zero_1 = hl_config.resolve_config(
        config=cfg_zero_1,
        overrides={"schedule": {"terminal_spec": {"temperature": {"start": 5}}}},
        operation="run",
    )
    term_state_0, _ = _eval_terminal_rep_params(res_zero_1.effective)
    assert math.isclose(term_state_0.rep_params.temperature, 2.0, abs_tol=1e-12)

    # B. CLI --set parity against TOML config file (real cli.main check -> stdout Receipt JSON)
    class _DummyLoss:
        def __init__(self) -> None:
            self.metadata = LossMetadata(
                loss_id="examples.contact_entropy_loss",
                loss_version="1.0.0",
                params={"contact_weight": 1.0, "entropy_weight": 0.05},
                direction="minimize",
                comparability_scope="examples.contact_entropy_v1",
                term_descriptions={"total": "dummy"},
            )

        def compute(self, loss_input: Any) -> Any:
            raise AssertionError("check must not execute loss")

    class _DummyOpt:
        def __init__(self) -> None:
            self.metadata = OptimizerMetadata(
                optimizer_id="examples.clipped_rmsprop",
                optimizer_version="1.0.0",
                params={"learning_rate": 0.05, "decay": 0.9, "eps": 1e-8, "clip_norm": 5.0},
                state_version=1,
                restore_compatibility="examples.clipped_rmsprop.v1",
            )

        def init(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("check must not execute optimizer")

        def step(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("check must not execute optimizer")

        def serialize_state(self, state: Any) -> Any:
            raise AssertionError("check must not serialize")

        def deserialize_state(self, payload: Any) -> Any:
            raise AssertionError("check must not deserialize")

    dummy_weights = tmp_path / "af3.bin"
    dummy_weights.write_bytes(b"placeholder")
    toml_path = tmp_path / "term_curve.toml"
    toml_text = _EXAMPLE_CONFIG_PATH.read_text(encoding="utf-8").replace(
        'terminal_rule = "last_phase_end"',
        'terminal_rule = "explicit"\n\n'
        '[schedule.terminal_spec]\n'
        'phase_id = "term"\n'
        'steps = 1\n'
        'mode = "hard"\n'
        'soft_weight = 1.0\n'
        'hard_weight = 1.0\n'
        'temperature = { start = 3, end = 2, curve = "cosine", endpoint_convention = "colabdesign_1based" }',
    )
    toml_path.write_text(toml_text, encoding="utf-8")

    out_buf, err_buf = io.StringIO(), io.StringIO()
    rc = hl_cli.main(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(toml_path),
            "--set",
            f"model.weights_path={json.dumps(str(dummy_weights))}",
            "--set",
            "schedule.terminal_spec.temperature.start=5",
        ],
        extensions=ExtensionBindings(opt_loss=_DummyLoss(), optimizer=_DummyOpt()),
        stdout=out_buf,
        stderr=err_buf,
    )
    assert rc == 0, f"CLI check failed: rc={rc}, err={err_buf.getvalue()}"
    assert err_buf.getvalue() == ""
    receipt = json.loads(out_buf.getvalue())
    cli_rc = receipt["payload"]["resolved_config"]
    assert cli_rc["effective"]["schedule"]["terminal_spec"]["temperature"] == eff_temp
    assert cli_rc["sources"]["schedule.terminal_spec.temperature.start"] == "override"
    assert cli_rc["sources"]["schedule.terminal_spec.temperature.end"] == "config"
    assert cli_rc["sources"]["schedule.terminal_spec.temperature.curve"] == "config"
    assert cli_rc["sources"]["schedule.terminal_spec.temperature.endpoint_convention"] == "config"

    # Also verify CLI-produced effective evaluates to real terminal temp == 2.0
    cli_term_state, _ = _eval_terminal_rep_params(cli_rc["effective"])
    assert math.isclose(cli_term_state.rep_params.temperature, 2.0, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 2. Sparse base (only start), dynamic end=effective_start, single-field patches
# ---------------------------------------------------------------------------

def test_v11_sparse_curve_defaults_dynamic_end_and_single_field_overrides() -> None:
    """Omitted curve subfields get 'default' provenance; dynamic end follows effective start only when end is absent/null."""
    # A. Base provides ONLY start=3 -> end=3, linear, zero_to_one MUST all have source 'default' (NOT 'config')
    cfg_start_only = _phased_cfg(
        terminal_spec={"phase_id": "term", "temperature": {"start": 3}},
    )
    r_base = hl_config.resolve_config(config=cfg_start_only, operation="run")
    assert thaw_json_value(r_base.effective["schedule"]["terminal_spec"]["temperature"]) == {
        "start": 3.0,
        "end": 3.0,
        "curve": "linear",
        "endpoint_convention": "zero_to_one",
    }
    assert r_base.sources["schedule.terminal_spec.temperature.start"] == "config"
    assert r_base.sources["schedule.terminal_spec.temperature.end"] == "default"
    assert r_base.sources["schedule.terminal_spec.temperature.curve"] == "default"
    assert r_base.sources["schedule.terminal_spec.temperature.endpoint_convention"] == "default"
    st_base, _ = _eval_terminal_rep_params(r_base.effective)
    assert math.isclose(st_base.rep_params.temperature, 3.0, abs_tol=1e-12)

    # B. Base provides ONLY start=3, override provides ONLY start=5 -> dynamic end follows effective start=5 ('default')
    r_dyn_end = hl_config.resolve_config(
        config=cfg_start_only,
        overrides={"schedule": {"terminal_spec": {"temperature": {"start": 5}}}},
        operation="run",
    )
    assert thaw_json_value(r_dyn_end.effective["schedule"]["terminal_spec"]["temperature"]) == {
        "start": 5.0,
        "end": 5.0,
        "curve": "linear",
        "endpoint_convention": "zero_to_one",
    }
    assert r_dyn_end.sources["schedule.terminal_spec.temperature.start"] == "override"
    assert r_dyn_end.sources["schedule.terminal_spec.temperature.end"] == "default"
    assert r_dyn_end.sources["schedule.terminal_spec.temperature.curve"] == "default"
    assert r_dyn_end.sources["schedule.terminal_spec.temperature.endpoint_convention"] == "default"
    st_dyn, _ = _eval_terminal_rep_params(r_dyn_end.effective)
    assert math.isclose(st_dyn.rep_params.temperature, 5.0, abs_tol=1e-12)

    # C. Base provides ONLY start=3, override provides ONLY end=2 (no start in override)
    r_ov_end = hl_config.resolve_config(
        config=cfg_start_only,
        overrides={"schedule": {"terminal_spec": {"temperature": {"end": 2}}}},
        operation="run",
    )
    assert thaw_json_value(r_ov_end.effective["schedule"]["terminal_spec"]["temperature"]) == {
        "start": 3.0,
        "end": 2.0,
        "curve": "linear",
        "endpoint_convention": "zero_to_one",
    }
    assert r_ov_end.sources["schedule.terminal_spec.temperature.start"] == "config"
    assert r_ov_end.sources["schedule.terminal_spec.temperature.end"] == "override"
    assert r_ov_end.sources["schedule.terminal_spec.temperature.curve"] == "default"
    assert r_ov_end.sources["schedule.terminal_spec.temperature.endpoint_convention"] == "default"

    # D. Coexistence of all 3 provenance tags (override + config + default) in one curve
    cfg_three = _phased_cfg(
        terminal_spec={"phase_id": "term", "temperature": {"start": 3, "end": 2, "curve": "cosine"}},
    )
    r_three = hl_config.resolve_config(
        config=cfg_three,
        overrides={"schedule": {"terminal_spec": {"temperature": {"start": 5}}}},
        operation="run",
    )
    assert r_three.sources["schedule.terminal_spec.temperature.start"] == "override"
    assert r_three.sources["schedule.terminal_spec.temperature.end"] == "config"
    assert r_three.sources["schedule.terminal_spec.temperature.curve"] == "config"
    assert r_three.sources["schedule.terminal_spec.temperature.endpoint_convention"] == "default"

    # E. Single-field overrides of curve / endpoint_convention / explicit end=None (clears base end back to start)
    cfg_full = _phased_cfg(
        terminal_spec={
            "phase_id": "term",
            "temperature": {
                "start": 3,
                "end": 2,
                "curve": "cosine",
                "endpoint_convention": "colabdesign_1based",
            },
        },
    )
    r_ov_curve = hl_config.resolve_config(
        config=cfg_full,
        overrides={"schedule": {"terminal_spec": {"temperature": {"curve": "quadratic_decay"}}}},
        operation="run",
    )
    assert thaw_json_value(r_ov_curve.effective["schedule"]["terminal_spec"]["temperature"]) == {
        "start": 3.0,
        "end": 2.0,
        "curve": "quadratic_decay",
        "endpoint_convention": "colabdesign_1based",
    }
    assert r_ov_curve.sources["schedule.terminal_spec.temperature.curve"] == "override"
    assert r_ov_curve.sources["schedule.terminal_spec.temperature.start"] == "config"
    assert r_ov_curve.sources["schedule.terminal_spec.temperature.end"] == "config"
    assert r_ov_curve.sources["schedule.terminal_spec.temperature.endpoint_convention"] == "config"

    r_ov_ep = hl_config.resolve_config(
        config=cfg_full,
        overrides={"schedule": {"terminal_spec": {"temperature": {"endpoint_convention": "zero_to_one"}}}},
        operation="run",
    )
    assert r_ov_ep.sources["schedule.terminal_spec.temperature.endpoint_convention"] == "override"
    assert r_ov_ep.sources["schedule.terminal_spec.temperature.start"] == "config"
    # Verify real constructed ParamCurve uses overridden endpoint_convention (zero_to_one u=0 -> 3.0 at step 0, terminal -> 2.0)
    sched_ep, _ = hl_api._build_schedule(r_ov_ep.effective)
    assert sched_ep.terminal_spec.temperature.endpoint_convention == "zero_to_one"
    assert math.isclose(sched_ep.terminal_spec.temperature.evaluate(0, 3), 3.0, abs_tol=1e-12)
    st_ep, _ = _eval_terminal_rep_params(r_ov_ep.effective)
    assert math.isclose(st_ep.rep_params.temperature, 2.0, abs_tol=1e-12)

    # Override end=None clears base end=2 -> resolves dynamically to effective start=3.0, source='override'
    r_clear_end = hl_config.resolve_config(
        config=cfg_full,
        overrides={"schedule": {"terminal_spec": {"temperature": {"end": None}}}},
        operation="run",
    )
    assert r_clear_end.effective["schedule"]["terminal_spec"]["temperature"]["end"] == 3.0
    assert r_clear_end.sources["schedule.terminal_spec.temperature.end"] == "override"
    assert r_clear_end.sources["schedule.terminal_spec.temperature.start"] == "config"
    st_clr, _ = _eval_terminal_rep_params(r_clear_end.effective)
    assert math.isclose(st_clr.rep_params.temperature, 3.0, abs_tol=1e-12)

    # Full replacement of all 4 curve keys -> all 4 sources='override'
    r_rep_all = hl_config.resolve_config(
        config=cfg_full,
        overrides={
            "schedule": {
                "terminal_spec": {
                    "temperature": {
                        "start": 4,
                        "end": 1,
                        "curve": "linear",
                        "endpoint_convention": "switchcraft_0based",
                    }
                }
            }
        },
        operation="run",
    )
    for k in ("start", "end", "curve", "endpoint_convention"):
        assert r_rep_all.sources[f"schedule.terminal_spec.temperature.{k}"] == "override"
    assert thaw_json_value(r_rep_all.effective["schedule"]["terminal_spec"]["temperature"]) == {
        "start": 4.0,
        "end": 1.0,
        "curve": "linear",
        "endpoint_convention": "switchcraft_0based",
    }


# ---------------------------------------------------------------------------
# 3. All 7 curve-capable fields + phases nested sources + complete-config digest invariance
# ---------------------------------------------------------------------------

def test_v11_all_seven_curve_fields_and_phases_nested_provenance() -> None:
    """All 7 curve-capable fields share identical partial-merge & default-materialization rules across terminal_spec and phases."""
    full_curves = {
        "alpha": {"start": 2.0, "end": 1.0, "curve": "cosine", "endpoint_convention": "colabdesign_1based"},
        "temperature": {"start": 3.0, "end": 2.0, "curve": "cosine", "endpoint_convention": "colabdesign_1based"},
        "soft_weight": {"start": 1.0, "end": 0.5, "curve": "linear", "endpoint_convention": "colabdesign_1based"},
        "hard_weight": {"start": 0.0, "end": 1.0, "curve": "linear", "endpoint_convention": "colabdesign_1based"},
        "recycle_count": {"start": 0.0, "end": 2.0, "curve": "linear", "endpoint_convention": "colabdesign_1based"},
        "learning_rate": {"start": 0.1, "end": 0.01, "curve": "exponential", "endpoint_convention": "colabdesign_1based"},
        "step_scale": {"start": 1.0, "end": 0.25, "curve": "quadratic_decay", "endpoint_convention": "colabdesign_1based"},
    }
    cfg = _phased_cfg(
        phases=[
            {
                "phase_id": "p0",
                "steps": 2,
                "mode": "auto",
                "temperature": {"start": 4.0},  # sparse curve in phases[0]
                "learning_rate": {"start": 0.2, "end": 0.05},  # partial curve in phases[0]
            }
        ],
        terminal_spec={"phase_id": "term", "steps": 1, "mode": "auto", **copy.deepcopy(full_curves)},
    )
    overrides_start_only = {
        "schedule": {
            "terminal_spec": {
                "alpha": {"start": 4.0},
                "temperature": {"start": 5.0},
                "soft_weight": {"start": 0.8},
                "hard_weight": {"start": 0.2},
                "recycle_count": {"start": 1.0},
                "learning_rate": {"start": 0.2},
                "step_scale": {"start": 2.0},
            }
        }
    }
    res = hl_config.resolve_config(config=cfg, overrides=overrides_start_only, operation="run")

    # Verify all 7 terminal_spec curves kept base end/curve/endpoint_convention & exact sources
    for fname, orig in full_curves.items():
        eff_c = thaw_json_value(res.effective["schedule"]["terminal_spec"][fname])
        expected_start = float(overrides_start_only["schedule"]["terminal_spec"][fname]["start"])
        assert eff_c == {
            "start": expected_start,
            "end": orig["end"],
            "curve": orig["curve"],
            "endpoint_convention": orig["endpoint_convention"],
        }, f"Mismatch for {fname}: {eff_c}"
        assert res.sources[f"schedule.terminal_spec.{fname}.start"] == "override"
        assert res.sources[f"schedule.terminal_spec.{fname}.end"] == "config"
        assert res.sources[f"schedule.terminal_spec.{fname}.curve"] == "config"
        assert res.sources[f"schedule.terminal_spec.{fname}.endpoint_convention"] == "config"

    # Verify real constructed PhasedSchedule evaluates every terminal curve to its preserved base end (u=1.0)
    term_state, step_states = _eval_terminal_rep_params(res.effective)
    assert math.isclose(term_state.rep_params.alpha, 1.0, abs_tol=1e-12)
    assert math.isclose(term_state.rep_params.temperature, 2.0, abs_tol=1e-12)
    assert math.isclose(term_state.rep_params.soft_weight, 0.5, abs_tol=1e-12)
    assert math.isclose(term_state.rep_params.hard_weight, 1.0, abs_tol=1e-12)
    assert term_state.recycle_count == 2
    assert math.isclose(term_state.opt_params["learning_rate"], 0.01, abs_tol=1e-12)
    assert math.isclose(term_state.opt_params["lr_scale"], 0.25, abs_tol=1e-12)

    # Verify phases[0] nested sources & real step values
    assert res.sources["schedule.phases[0].temperature.start"] == "config"
    assert res.sources["schedule.phases[0].temperature.end"] == "default"
    assert res.sources["schedule.phases[0].temperature.curve"] == "default"
    assert res.sources["schedule.phases[0].temperature.endpoint_convention"] == "default"
    assert res.sources["schedule.phases[0].learning_rate.start"] == "config"
    assert res.sources["schedule.phases[0].learning_rate.end"] == "config"
    assert res.sources["schedule.phases[0].learning_rate.curve"] == "default"
    assert res.sources["schedule.phases[0].learning_rate.endpoint_convention"] == "default"
    assert math.isclose(step_states[0].rep_params.temperature, 4.0, abs_tol=1e-12)
    assert math.isclose(step_states[1].rep_params.temperature, 4.0, abs_tol=1e-12)
    assert math.isclose(step_states[0].opt_params["learning_rate"], 0.2, abs_tol=1e-12)
    assert math.isclose(step_states[1].opt_params["learning_rate"], 0.05, abs_tol=1e-12)

    # Array whole-replacement on schedule.phases replaces entire phase list and marks omitted curve fields 'default'
    res_ph_ov = hl_config.resolve_config(
        config=cfg,
        overrides={
            "schedule": {
                "phases": [
                    {"phase_id": "p_new", "steps": 2, "mode": "soft", "temperature": {"start": 2.5}}
                ]
            }
        },
        operation="run",
    )
    assert res_ph_ov.sources["schedule.phases"] == "override"
    assert res_ph_ov.sources["schedule.phases[0].temperature.start"] == "override"
    assert res_ph_ov.sources["schedule.phases[0].temperature.end"] == "default"
    assert res_ph_ov.sources["schedule.phases[0].temperature.curve"] == "default"
    assert res_ph_ov.sources["schedule.phases[0].temperature.endpoint_convention"] == "default"
    assert thaw_json_value(res_ph_ov.effective["schedule"]["phases"][0]["temperature"]) == {
        "start": 2.5,
        "end": 2.5,
        "curve": "linear",
        "endpoint_convention": "zero_to_one",
    }

    # Complete config digest & effective invariance: identical complete curve gives exact same digest
    cfg_complete = _phased_cfg(terminal_spec={"phase_id": "term", "steps": 1, "mode": "auto", **copy.deepcopy(full_curves)})
    r_c1 = hl_config.resolve_config(config=cfg_complete, operation="run")
    r_c2 = hl_config.resolve_config(config=copy.deepcopy(cfg_complete), operation="run")
    assert r_c1.config_digest == r_c2.config_digest


# ---------------------------------------------------------------------------
# 4. Scalar <-> curve swap, null clearing, bad base non-masking, merged validation
# ---------------------------------------------------------------------------

def test_v11_scalar_curve_swaps_and_bad_base_cannot_be_masked() -> None:
    """Scalar/curve replacements prune ghosts; invalid base curves cannot be masked; merged curve constraints enforced."""
    cfg_curve_base = _phased_cfg(
        terminal_spec={
            "phase_id": "term",
            "temperature": {"start": 3, "end": 2, "curve": "cosine", "endpoint_convention": "colabdesign_1based"},
            "learning_rate": {"start": 0.1, "end": 0.01, "curve": "linear"},
            "recycle_count": {"start": 0, "end": 2, "curve": "linear"},
        }
    )

    # A. Curve -> scalar & curve -> None (for nullable learning_rate) leave zero ghost subkeys
    r_to_scalar = hl_config.resolve_config(
        config=cfg_curve_base,
        overrides={"schedule": {"terminal_spec": {"temperature": 0.5, "learning_rate": None, "recycle_count": 1}}},
        operation="run",
    )
    assert r_to_scalar.effective["schedule"]["terminal_spec"]["temperature"] == 0.5
    assert r_to_scalar.effective["schedule"]["terminal_spec"]["learning_rate"] is None
    assert r_to_scalar.effective["schedule"]["terminal_spec"]["recycle_count"] == 1
    assert r_to_scalar.sources["schedule.terminal_spec.temperature"] == "override"
    assert r_to_scalar.sources["schedule.terminal_spec.learning_rate"] == "override"
    assert r_to_scalar.sources["schedule.terminal_spec.recycle_count"] == "override"
    for f in ("temperature", "learning_rate", "recycle_count"):
        assert not any(k.startswith(f"schedule.terminal_spec.{f}.") for k in r_to_scalar.sources)

    # B. Scalar -> sparse curve (start only) materializes dynamic end & defaults properly
    cfg_scalar_base = _phased_cfg(
        terminal_spec={"phase_id": "term", "temperature": 1.0, "recycle_count": 0},
    )
    r_to_curve = hl_config.resolve_config(
        config=cfg_scalar_base,
        overrides={"schedule": {"terminal_spec": {"temperature": {"start": 4.0}, "recycle_count": {"start": 1.0}}}},
        operation="run",
    )
    assert thaw_json_value(r_to_curve.effective["schedule"]["terminal_spec"]["temperature"]) == {
        "start": 4.0,
        "end": 4.0,
        "curve": "linear",
        "endpoint_convention": "zero_to_one",
    }
    assert r_to_curve.sources["schedule.terminal_spec.temperature.start"] == "override"
    assert r_to_curve.sources["schedule.terminal_spec.temperature.end"] == "default"
    assert r_to_curve.sources["schedule.terminal_spec.recycle_count.start"] == "override"
    assert r_to_curve.sources["schedule.terminal_spec.recycle_count.end"] == "default"

    # C. Scalar -> incomplete curve missing 'start' MUST fail at config.merged
    with pytest.raises(HallucinationLabError) as ei_miss_start:
        hl_config.resolve_config(
            config=cfg_scalar_base,
            overrides={"schedule": {"terminal_spec": {"temperature": {"end": 2.0}}}},
            operation="run",
        )
    assert ei_miss_start.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_miss_start.value.diagnostic.phase == "config.merged"
    assert ei_miss_start.value.diagnostic.field == "schedule.terminal_spec.temperature.start"

    # D. Bad base curves (unknown key, missing start, out-of-range, exponential<=0) CANNOT be masked by overrides!
    bad_bases: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
        (
            "schedule.terminal_spec.temperature",
            {"temperature": {"start": 3.0, "unknown_k": 1}},
            {"temperature": 0.5},
        ),
        (
            "schedule.terminal_spec.temperature.start",
            {"temperature": {"end": 2.0}},
            {"temperature": 0.5},
        ),
        (
            "schedule.terminal_spec.temperature.start",
            {"temperature": {"start": -1.0}},
            {"temperature": {"start": 5.0}},
        ),
        (
            "schedule.terminal_spec.soft_weight",
            {"soft_weight": {"start": 0.0, "curve": "exponential"}},
            {"soft_weight": {"curve": "linear"}},
        ),
    ]
    for expected_field, bad_term_fields, masking_ov in bad_bases:
        c_bad = _phased_cfg(terminal_spec={"phase_id": "term", **bad_term_fields})
        with pytest.raises(HallucinationLabError) as ei_bad:
            hl_config.resolve_config(
                config=c_bad,
                overrides={"schedule": {"terminal_spec": masking_ov}},
                operation="run",
            )
        diag = ei_bad.value.diagnostic
        assert diag.code == ErrorCode.CONFIG
        assert diag.phase == "config.base", f"Bad base masked or wrong phase for {expected_field}: {diag}"
        assert diag.field == expected_field

    # E. Merged exponential constraint: valid linear base (end=0.0) + override curve='exponential' -> rejected at config.merged
    c_lin_zero = _phased_cfg(
        terminal_spec={"phase_id": "term", "soft_weight": {"start": 1.0, "end": 0.0, "curve": "linear"}},
    )
    with pytest.raises(HallucinationLabError) as ei_exp:
        hl_config.resolve_config(
            config=c_lin_zero,
            overrides={"schedule": {"terminal_spec": {"soft_weight": {"curve": "exponential"}}}},
            operation="run",
        )
    assert ei_exp.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_exp.value.diagnostic.phase == "config.merged"
    assert ei_exp.value.diagnostic.field == "schedule.terminal_spec.soft_weight"
