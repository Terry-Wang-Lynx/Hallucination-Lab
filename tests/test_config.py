"""Static task configuration, including decisions shared by files and Python callers."""

from copy import deepcopy
import subprocess
import sys

import pytest

from hallucination_lab.config import resolve_config
from hallucination_lab.contracts import ErrorCode, HallucinationLabError, PrecisionPolicy


def test_config_import_and_resolution_stay_on_host(make_compact_config):
    script = f"""
import sys
from hallucination_lab.config import resolve_config
resolved = resolve_config(config={make_compact_config()!r})
assert not set(sys.modules).intersection(('numpy', 'jax', 'alphafold3'))
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_defaults_and_nested_data_are_independent(make_compact_config):
    raw = make_compact_config()
    del raw["eval"], raw["run"], raw["optimizer"]
    raw["loss"]["params"] = {"nested": [1, 2]}
    prior = deepcopy(raw)
    result = resolve_config(config=raw)
    assert raw == prior
    assert result.precision_policy == PrecisionPolicy.fp32_verification()
    effective = result.effective
    assert effective["model"]["implementation"] == "native"
    assert effective["eval"]["rng_policy"] == "fixed"
    assert effective["run"]["root_seed"] == 0
    assert effective["optimizer"]["params"]["learning_rate"] == 0.1
    assert resolve_config(config=effective).effective == effective
    effective["loss"]["params"]["nested"].pop()
    effective["optimizer"]["params"].clear()
    assert raw == prior
    assert resolve_config(config=raw).effective["optimizer"]["params"]


def test_nested_relative_sources_resolve_without_file_io(make_compact_config, tmp_path):
    raw = make_compact_config(weights_path="weights")
    raw["problem"].update(init_mode="explicit", init_vars_path="initial.npz", init_sequences=None)
    state = raw["problem"]["states"][0]
    state.update(reference_structures={"ref": {"coordinates_path": "ref.json"}}, user_ccd_path="extra.cif")
    chain = state["chains"][0]
    chain["unpaired_msa_path"] = "msa/a.a3m"
    chain["templates"] = [{"mmcif_path": "input.cif", "query_to_template_map": {0: 1}}]
    cfg = resolve_config(config=raw, base_dir=tmp_path).effective
    resolved = cfg["problem"]["states"][0]
    assert cfg["model"]["weights_path"] == str(tmp_path / "weights")
    assert cfg["problem"]["init_vars_path"] == str(tmp_path / "initial.npz")
    assert resolved["user_ccd_path"] == str(tmp_path / "extra.cif")
    assert resolved["reference_structures"]["ref"]["coordinates_path"] == str(tmp_path / "ref.json")
    assert resolved["chains"][0]["unpaired_msa_path"] == str(tmp_path / "msa/a.a3m")
    assert resolved["chains"][0]["templates"][0] == {
        "mmcif_path": str(tmp_path / "input.cif"), "query_to_template_map": {"0": 1},
    }
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("kind", [
    "constant", "colabdesign_3stage", "switchcraft_4stage", "bindcraft2_3stage", "phased",
])
def test_schedule_specific_defaults_and_round_trip(kind, make_compact_config):
    cfg = make_compact_config()
    cfg.pop("precision")
    opts = cfg["schedule"] = {"kind": kind, "adaptive_plateau": {"patience": 9}}
    if kind == "phased":
        opts["phases"] = [{"phase_id": "one", "steps": 3, "temperature": {"start": 1., "end": 0.2}}]
    elif kind == "constant":
        opts["total_steps"] = 0
    result = resolve_config(config=cfg)
    effective = result.effective
    assert result.precision_policy == PrecisionPolicy.balanced_af3()
    assert effective["model"]["cuda_grad_precision"] == "tf32"
    schedule = effective["schedule"]
    assert schedule["adaptive_plateau"]["patience"] == 9
    assert ("phases" in schedule) == (kind == "phased")
    phase = schedule["phases"][0] if kind == "phased" else schedule
    assert phase["recycle_grad_mode"] == "last_only"
    assert resolve_config(config=effective).effective == effective


def test_terminal_only_schedule_and_explicit_recycle_mode(make_compact_config):
    cfg = make_compact_config()
    cfg["schedule"] = {"terminal_rule": "explicit", "terminal_spec": {
        "phase_id": "done", "recycle_count": 2, "recycle_grad_mode": "full",
    }}
    del cfg["precision"]
    actual = resolve_config(config=cfg).effective["schedule"]
    assert actual["terminal_spec"]["recycle_grad_mode"] == "full"
    assert actual["phases"] == []


@pytest.mark.parametrize("key,value", [
    ("version", True), ("version", 2), ("unused", {}), ("run.root_seed", False),
    ("run.vjp_mode", "bad"), ("model.weights_path", "bad\0path"), ("eval.rng_policy", "bad"),
    ("precision.use_glu_kernel", 1), ("precision.param_dtype", "unknown"),
    ("model.implementation", "fast"), ("model.cuda_grad_precision", "fp32"),
    ("model.msa_sampling", "invalid"), ("problem.init_mode", "explicit"),
    ("problem.states.0.chains.0.length", 100), ("problem.states.0.chains.0.typo", 0),
    ("problem.states.0.design_bindings.0.var_indices", [1, 2, 3, 1]),
    ("problem.states.0.design_bindings.0.residue_indices", [0, 2, 3, 4]),
    ("problem.states.0.design_bindings.0.residue_indices", [1, 2, 2, 4]),
    ("schedule.terminal_rule", "explicit"), ("schedule.total_steps", -1),
    ("schedule.adaptive_plateau", {"patience": False}),
    ("schedule", {"phases": [{"phase_id": "a", "hard_weight": {"start": 0, "end": 1.1}}]}),
    ("schedule", {"phases": [{"phase_id": "a", "recycle_grad_mode": "bad"}]}),
    ("optimizer.params.b1", 0.99999999999), ("optimizer.params.eps", 1e-80),
    ("optimizer.params.weight_decay", 1e40), ("loss.params.invalid", float("nan")),
])
def test_invalid_fields_are_configuration_errors(key, value, make_compact_config):
    cfg = make_compact_config()
    *keys, last = key.split(".")
    target = cfg
    for part in keys:
        target = target[int(part)] if isinstance(target, list) else target[part]
    target[last] = value
    with pytest.raises(HallucinationLabError) as raised:
        resolve_config(config=cfg)
    assert raised.value.diagnostic.code == ErrorCode.CONFIG


def test_effective_learning_rate_range_after_overrides(make_compact_config):
    cfg = make_compact_config(learning_rate=1e45)
    with pytest.raises(HallucinationLabError, match="learning_rate"):
        resolve_config(config=cfg)
    cfg["schedule"]["learning_rate"] = 0.05
    resolve_config(config=cfg)
    cfg["schedule"]["opt_params"] = {"lr_scale": 1e50}
    with pytest.raises(HallucinationLabError, match="learning_rate"):
        resolve_config(config=cfg)
    # Opposing ramps peak between the phase boundary and its midpoint.
    cfg["schedule"] = {"phases": [{
        "phase_id": "ramp", "steps": 5,
        "learning_rate": {"start": 0.5, "end": 1.5},
        "step_scale": {"start": 6.2e38, "end": 0.0},
    }]}
    with pytest.raises(HallucinationLabError, match="learning_rate"):
        resolve_config(config=cfg)


def test_extension_params_preserve_user_fields_without_builtin_defaults(make_compact_config):
    cfg = make_compact_config()
    cfg["optimizer"] = {"id": "custom.opt", "version": "2", "params": {"flags": [1, 2]}}
    cfg["eval"]["loss"] = {"id": "custom.score", "version": "3", "direction": "maximize"}
    result = resolve_config(config=cfg).effective
    assert result["optimizer"]["params"] == {"flags": [1, 2]}
    assert result["eval"]["loss"]["direction"] == "maximize"


def test_small_phase_endpoint_and_zero_seed_survive_normalization(make_compact_config):
    config = make_compact_config()
    config["run"]["eval_seed"] = 0
    config["schedule"] = {"phases": [{
        "phase_id": "p", "steps": 2, "mode": "hard",
        "hard_weight": {"start": 1.0, "end": 1e-18},
    }]}
    cfg = resolve_config(config=config).effective
    assert cfg["schedule"]["phases"][0]["hard_weight"]["end"] == 1e-18
    assert cfg["run"]["eval_seed"] == 0
