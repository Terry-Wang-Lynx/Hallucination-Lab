"""File decoding and schedule conversion with synthetic arrays only."""

from pathlib import Path

import numpy as np
import pytest

from hallucination_lab.api.inputs import problem, schedule
from hallucination_lab.contracts import PrecisionPolicy, StepObs
from hallucination_lab.storage import pack, unpack


def _config(**overrides):
    return {
        "problem": {
            "design_vars": {"x": 1},
            "states": [
                {
                    "state_id": "s",
                    "chains": [{"kind": "protein", "chain_id": "a", "length": 1}],
                    "design_bindings": [
                        {"var_id": "x", "chain_id": "a", "var_indices": [0], "residue_indices": [0]}
                    ],
                }
            ],
            **overrides,
        },
        "run": {"root_seed": 42},
        "model": {"msa_sampling": "fixed", "num_msa": 5},
    }


def test_resolved_file_inputs_preserve_arrays_and_record_sources(tmp_path):
    initial = tmp_path / "initial.npz"
    ref = tmp_path / "reference.json"
    template = tmp_path / "template.cif"
    msa = tmp_path / "query.a3m"
    np.savez(initial, x=np.arange(20)[None, :])
    ref.write_text('{"coordinates":[[1,2,3]],"atom_mask":[0]}')
    template.write_text("data_mock")
    msa.write_text("dummy")
    config = _config(init_vars_path=initial, init_mode="explicit")
    state = config["problem"]["states"][0]
    state["chains"][0].update(
        unpaired_msa_path=msa,
        templates=[{"mmcif_path": template, "query_to_template_map": {"0": 1}}],
    )
    state["reference_structures"] = {"ref": {"coordinates_path": ref, "atom_mask": [True]}}
    files = []
    spec = problem(config, PrecisionPolicy.fp32_verification(), files)
    assert set(files) == {initial, ref, template, msa}
    assert all(isinstance(p, Path) for p in files)
    assert (spec.root_seed, spec.msa_sampling, spec.msa_num_msa) == (42, "fixed", 5)
    assert spec.states[0].chains[0].unpaired_msa == "dummy"
    assert spec.states[0].chains[0].templates[0].query_to_template_map == {0: 1}
    assert "unpaired_msa" not in state["chains"][0]
    np.testing.assert_array_equal(spec.init_vars["x"], np.arange(20)[None, :])
    ref_obj = spec.states[0].reference_structures["ref"]
    np.testing.assert_array_equal(ref_obj.coordinates, [[1, 2, 3]])
    np.testing.assert_array_equal(ref_obj.atom_mask, [True])


def test_reject_duplicate_and_non_numeric_inputs(tmp_path):
    initial = tmp_path / "initial.json"
    config = _config(init_mode="explicit", init_vars_path=initial)
    for data, message in [
        ('{"x":[],"x":[]}', "Duplicate"),
        ('{"x":[[1,true]]}', "booleans"),
        ('{"x":[["1"]]}', "real"),
    ]:
        initial.write_text(data)
        with pytest.raises(ValueError, match=message):
            problem(config, PrecisionPolicy.fp32_verification(), [])


def test_schedule_round_trip_preserves_curves_constraints_and_plateau_state():
    phase = {
        "phase_id": "a",
        "steps": 3,
        "temperature": {"start": 1, "end": 0.5},
        "aa_bias": list(range(20)),
        "allowed_aa_mask": {"x": [[True] * 20]},
    }
    cfg = _config()
    cfg["schedule"] = {"kind": "phased", "phases": [phase], "adaptive_plateau": {"patience": 1}}
    sched = schedule(cfg, PrecisionPolicy.fp32_verification())
    first = sched.initial_state()
    state = sched.advance(first, StepObs(step_index=0, total_loss=1.0, terms={}))
    restored = unpack(pack(state))
    assert restored.rep_params.temperature == 0.75
    assert restored.rep_params.aa_bias.dtype == np.float32
    assert restored.rep_params.allowed_aa_mask["x"].dtype == np.bool_
    assert restored.internal_state == state.internal_state
    next_state = sched.advance(restored, StepObs(step_index=1, total_loss=1.0, terms={}))
    assert next_state.opt_params["lr_scale"] == 0.5
    phase["allowed_aa_mask"]["x"] = [[False] * 20]
    with pytest.raises(ValueError, match="allowed_aa_mask"):
        schedule(cfg, PrecisionPolicy.fp32_verification())
