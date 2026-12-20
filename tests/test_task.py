"""Public task lifecycle using the existing CPU toy adapter and a numerical probe."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import signal

import pytest

import hallucination_lab as hl
from conftest import make_compact_config_dict
from hallucination_lab.api.task import NoMatchingRun

PROBE = hl.ExtensionRef("examples.engine.probe_loss:build_distogram_bin_probe")


@pytest.fixture
def probe(tmp_path, monkeypatch, repo_root):
    pytest.importorskip("jax")
    pytest.importorskip("alphafold3")
    monkeypatch.syspath_prepend(str(repo_root))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HL_WEIGHTS_PATH", "")
    config = make_compact_config_dict(total_steps=3)
    config["model"].pop("weights_path")
    config["model"].update(msa_sampling="fixed", num_msa=2, implementation="native")
    config["loss"].update(
        id="examples.distogram_bin_probe", params={"bin_index": 31},
        comparability_scope="examples.distogram_bin_probe_v1",
    )
    return hl.Task("denovo", "probe", backend="native", **config)


def _adapter(on_forward=None):
    from test_denovo_and_ligand_binder import _make_toy_adapter

    return _make_toy_adapter(on_forward=on_forward)


def _files(path):
    return {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()}


@pytest.mark.parametrize("name", ["", "..", "a/b", r"a\b", "/outside", "\x00"])
def test_name_is_one_directory(name):
    with pytest.raises(ValueError, match="name"):
        hl.Task("denovo", name=name)


@pytest.mark.parametrize("first_call", ["check", "run"])
def test_task_configures_xla_before_building_in_a_fresh_process(first_call):
    import os
    import subprocess
    import sys

    probe = """
import sys
from hallucination_lab import Task
from hallucination_lab.api import task_config
from hallucination_lab.contracts.env import inspect_xla_determinism_state

def before_build(*args, **kwargs):
    state = inspect_xla_determinism_state()
    assert state["configured_before_jax_import"] and not state["jax_already_imported"]
    assert state["conflicting_flags"] == {"--xla_gpu_autotune_level": "1"}
    raise SystemExit(0)

task_config.build_task = before_build
getattr(Task("denovo"), sys.argv[1])()
"""
    env = dict(os.environ, XLA_FLAGS="--xla_gpu_autotune_level=1", PYTHONPATH=str(Path(hl.__file__).parents[1]))
    subprocess.run([sys.executable, "-B", "-c", probe, first_call], env=env, check=True, timeout=30)


@pytest.mark.parametrize("module", ["alphafold3", "jax", "numpy"])
def test_static_checks_report_missing_module(monkeypatch, module):
    def missing(**kwargs):
        raise ModuleNotFoundError(name=module)

    monkeypatch.setattr("hallucination_lab.api.operations._prepare_run_components", missing)
    task = hl.Task("denovo", backend="native")
    adapter = object()
    plan = task.check(save=False, adapter=adapter)
    assert not plan["ready"] and module in plan["message"]
    assert "Using the supplied adapter" not in plan["message"]
    with pytest.raises(RuntimeError) as error:
        task.run(save=False, adapter=adapter)
    assert str(error.value) == plan["message"]

    monkeypatch.setenv("HL_WEIGHTS_PATH", "")
    monkeypatch.setattr("hallucination_lab.environment.doctor", lambda *_: {"native": False, "message": "Check setup."})
    message = task.check(save=False)["message"]
    assert module in message and "Check setup." in message


def test_load_checks_the_file_location_without_weights_or_an_output(probe, tmp_path):
    import tomli_w

    folder = tmp_path / "config"
    folder.mkdir()
    path = folder / "task.toml"
    chain = probe.options["problem"]["states"][0]["chains"][0]
    chain["unpaired_msa_path"] = "fixture.a3m"
    path.write_text(tomli_w.dumps(dict(task=probe.task, name=probe.name, backend=probe.backend, **probe.options)))
    task = hl.load(path)
    with pytest.raises((ValueError, OSError, hl.HallucinationLabError)) as error:
        task.check(loss=PROBE)
    assert "fixture.a3m" in str(error.value) or "unpaired_msa_path" in str(error.value)
    msa = folder / "fixture.a3m"
    msa.write_text(f">fixture\n{chain['sequence']}\n")
    checked = task.check(loss=PROBE)
    assert not checked["ready"]
    assert str(msa) in checked["inputs"]
    assert checked["output_dir"] == str(tmp_path / "runs/probe")
    assert not Path("runs").exists()


def test_memory_skips_destination_and_matches_saved_run(probe):
    adapter = _adapter()
    root = Path("runs")
    root.write_text("occupied")
    with pytest.raises((OSError, hl.HallucinationLabError)):
        probe.check(adapter=adapter, loss=PROBE)
    preview = probe.check(adapter=adapter, loss=PROBE, save=False)
    assert preview["output_dir"] is None and preview["attempt"] is None
    assert preview["total_steps"] == 3 and adapter._calls == 0
    before = _files(Path.cwd())
    memory = probe.run(adapter=adapter, loss=PROBE, save=False)
    assert memory.status == "COMPLETED" and memory.report_path is None
    assert adapter._calls > 0 and _files(Path.cwd()) == before
    root.unlink()
    plans = []
    result = probe.run(adapter=_adapter(), loss=PROBE, _on_checked=plans.append)
    assert len(plans) == 1 and plans[0]["action"] == "run" and plans[0]["attempt"] == 1
    assert result.backend == preview["backend"] == memory.backend == "native"
    assert result.final == memory.final and result.best == memory.best
    assert result.history == memory.history
    assert hl.open_run(root / "probe").history == result.history
    assert not list((root / "probe/.internal/000001/snapshots").iterdir())
    assert Path(probe.check(adapter=adapter, loss=PROBE)["output_dir"]).name == "probe-1"


def test_interrupted_resume_keeps_parent_and_skips_verified_completion(probe):
    directory = Path("runs/probe")
    parent = directory / ".internal/000001"

    def interrupt(*_):
        status = hl.open_run(directory)
        assert status.status == "RUNNING"
        if len(status.history) >= 2:
            # Exercise the OS handler after feature preparation, not a synthetic exception.
            signal.raise_signal(signal.SIGINT)

    previous = signal.getsignal(signal.SIGINT)
    with pytest.raises(hl.HallucinationLabError) as exc:
        probe.run(adapter=_adapter(interrupt), loss=PROBE)
    assert signal.getsignal(signal.SIGINT) is previous
    assert exc.value.receipt.run_status == hl.RunStatus.INTERRUPTED
    assert hl.open_run(directory).status == "INTERRUPTED"
    before = _files(parent)
    adapter = _adapter()
    checked = probe.check(resume=True, adapter=adapter, loss=PROBE)
    assert checked["action"] == "resume" and checked["resume_from_step"] == 1
    assert checked["attempt"] == 2
    assert adapter._calls == 0
    result = probe.run(resume=True, adapter=adapter, loss=PROBE)
    assert result.status == "COMPLETED" and [r.step for r in result.history] == [0, 1, 2, 3]
    assert _files(parent) == before
    assert json.loads((directory / ".internal/task.json").read_text())["attempt"] == 2
    before = _files(directory)
    quiet = _adapter()
    plans = []
    assert probe.run(resume=True, adapter=quiet, loss=PROBE, _on_checked=plans.append).history == result.history
    assert len(plans) == 1 and plans[0]["action"] == "skip" and plans[0]["attempt"] == 2
    assert quiet._calls == 0 and _files(directory) == before
    different_adapter = _adapter()
    different_adapter.weights_digest = "other-weights"
    with pytest.raises(ValueError, match="No matching"):
        probe.run(resume=True, adapter=different_adapter, loss=PROBE)
    (directory / "report.md").unlink()
    restored = probe.run(resume=True, adapter=quiet, loss=PROBE)
    assert restored.report_path.is_file() and quiet._calls == 0
    shutil.copytree(directory, "runs/probe-1")
    with pytest.raises(ValueError, match="Multiple"):
        probe.run(resume=True, adapter=quiet, loss=PROBE)
    assert probe.run(resume=directory, adapter=quiet, loss=PROBE).history == result.history
    assert quiet._calls == 0


def test_failed_before_first_step_can_retry_but_changed_input_cannot(probe):
    with pytest.raises(NoMatchingRun):
        probe.run(adapter=_adapter(), resume=True, loss=PROBE)

    def fail(*args):
        raise RuntimeError("injected failure")

    with pytest.raises(hl.HallucinationLabError):
        probe.run(adapter=_adapter(fail), loss=PROBE)
    directory = Path("runs/probe")
    assert hl.open_run(directory).status == "FAILED"
    assert probe.check(adapter=_adapter(), resume=True, loss=PROBE)["action"] == "restart"
    probe.options["run"]["root_seed"] += 1
    with pytest.raises(ValueError, match="No matching"):
        probe.run(adapter=_adapter(), resume=True, loss=PROBE)
    probe.options["run"]["root_seed"] -= 1
    assert probe.run(adapter=_adapter(), resume=True, loss=PROBE).status == "COMPLETED"


def test_python_callbacks_are_bound_once_and_not_resumable(probe):
    import jax.numpy as jnp

    observed = []

    def loss(step):
        value = jnp.mean(step.output["state_0"].distogram.probs[..., 0])
        return value, {"component": value}

    def evaluate(step):
        observed.append(step.index)
        return jnp.asarray(1.0)

    class KeepState:
        def init(self, params):
            return 0

        def step(self, params, grads, state):
            self.count = state + 1
            return params, self.count

    optimizer = KeepState()
    options = dict(adapter=_adapter(), loss=loss, extra_loss=lambda step: loss(step)[0],
                   eval_loss=evaluate, optimizer=optimizer)
    assert not probe.check(**options)["resumable"]
    assert not observed
    result = probe.run(**options)
    assert observed and all(index is None for index in observed)
    assert optimizer.count == 3
    assert result.best.step == 0 and result.final.score == 1.0
    with pytest.raises(ValueError, match="ExtensionRef"):
        probe.run(resume=True, **options)



def test_resume_after_interrupted_parent_copy_keeps_the_original_snapshot(probe, monkeypatch):
    from hallucination_lab.storage import JobStore, load_run_state

    directory = Path("runs/probe")
    internal = directory / ".internal"
    parent = internal / "000001"

    def interrupt(call, *_):
        if call == 2:
            raise KeyboardInterrupt

    with pytest.raises(hl.HallucinationLabError):
        probe.run(adapter=_adapter(interrupt), loss=PROBE)
    parent_state = load_run_state(parent)
    assert parent_state.run_status == hl.RunStatus.INTERRUPTED
    original = _files(parent)

    def interrupted_copy(*args, **kwargs):
        with pytest.raises(ValueError, match="preparing"):
            probe.check(resume=True, adapter=_adapter(), loss=PROBE)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(JobStore, "copy_verified_distogram_from_parent", interrupted_copy)
        with pytest.raises(hl.HallucinationLabError) as exc:
            probe.run(resume=True, adapter=_adapter(), loss=PROBE)
        assert exc.value.receipt.run_status == hl.RunStatus.INTERRUPTED

    incomplete = internal / "000002"
    abandoned = _files(incomplete)
    assert abandoned and json.loads((internal / "task.json").read_text())["attempt"] == 1
    plan = probe.check(resume=True, adapter=_adapter(), loss=PROBE)
    assert plan["attempt"] == 3 and plan["action"] == "resume"
    result = probe.run(resume=directory, adapter=_adapter(), loss=PROBE)
    assert result.status == "COMPLETED" and result.attempt == 3
    child = load_run_state(internal / "000003")
    assert child.manifest["parent_ref"]["parent_run_id"] == parent_state.run_id
    assert _files(parent) == original and _files(incomplete) == abandoned
