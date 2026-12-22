"""Public task lifecycle using the existing CPU toy adapter and a numerical probe."""

from __future__ import annotations

import json
from pathlib import Path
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
        id="examples.distogram_bin_probe",
        params={"bin_index": 31},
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


def test_load_checks_the_file_location_without_weights_or_an_output(probe, tmp_path):
    import tomli_w

    folder = tmp_path / "config"
    folder.mkdir()
    path = folder / "task.toml"
    chain = probe.options["problem"]["states"][0]["chains"][0]
    chain["unpaired_msa_path"] = "fixture.a3m"
    path.write_text(
        tomli_w.dumps(dict(task=probe.task, name=probe.name, backend=probe.backend, **probe.options))
    )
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


def test_memory_skips_destination_and_matches_saved_run(probe, monkeypatch):
    adapter = _adapter()
    root = Path("runs")
    root.write_text("occupied")
    with pytest.raises((OSError, hl.HallucinationLabError)):
        probe.check(adapter=adapter, loss=PROBE)
    preview = probe.check(adapter=adapter, loss=PROBE, save=False)
    assert preview["output_dir"] is None and preview["attempt"] is None
    assert preview["total_steps"] == 3 and adapter._calls == 0
    before = _files(Path.cwd())
    with monkeypatch.context() as patch:
        patch.setattr(
            "hallucination_lab.engine.loop._detach_distogram_to_host",
            lambda *_: pytest.fail("memory-only runs should not export arrays"),
        )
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
    copied = memory.export("copy")
    assert hl.open_run(copied.run_dir).history == result.history
    assert "resolved.toml" not in copied.report_path.read_text()
    assert (copied.run_dir / "history.svg").is_file()
    assert result.final.sequences.values() and all(
        seq in copied.sequences_path.read_text() for seq in result.final.sequences.values()
    )
    assert hl.load(result.config_path).check(adapter=_adapter(), loss=PROBE)["total_steps"] == 3
    score = probe.score({"v0": "CDEF"}, loss=PROBE, adapter=_adapter())
    assert score.score == memory.history[0].score
    with pytest.raises(TypeError):
        probe.score(None, loss=PROBE, adapter=_adapter())
    with pytest.raises(ValueError, match="either"):
        probe.run(loss=PROBE, adapter=_adapter(), runtime=object())
    assert hl.open_run(root / "probe").history == result.history
    assert not (root / "probe" / "checkpoint.npz").exists()
    assert Path(probe.check(adapter=adapter, loss=PROBE)["output_dir"]).name == "probe-1"


def test_supplied_adapter_must_match_task_and_identify_weights_for_resume(probe):
    probe.options["model"]["msa_sampling"] = "af3"
    adapter = _adapter()
    adapter.msa_sampling = "af3"
    adapter.num_msa = 1
    with pytest.raises(hl.HallucinationLabError, match="Expected budget"):
        probe.check(adapter=adapter, loss=PROBE)
    adapter.num_msa = 2
    adapter.weights_digest = None
    assert not probe.check(adapter=adapter, loss=PROBE)["resumable"]
    adapter.precision_policy = None
    with pytest.raises(hl.HallucinationLabError, match="PrecisionPolicy"):
        probe.check(adapter=adapter, loss=PROBE)


def test_failed_before_first_step_can_retry_but_changed_input_cannot(probe):
    with pytest.raises(NoMatchingRun):
        probe.run(adapter=_adapter(), resume=True, loss=PROBE)

    def fail(*args):
        raise RuntimeError("injected failure")

    with pytest.raises((RuntimeError, hl.HallucinationLabError)):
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
    options = dict(
        adapter=_adapter(),
        loss=loss,
        extra_loss=lambda step: loss(step)[0],
        eval_loss=evaluate,
        optimizer=optimizer,
    )
    assert not probe.check(**options)["resumable"]
    assert not observed
    result = probe.run(**options)
    assert observed and all(index is None for index in observed)
    assert optimizer.count == 3
    assert json.loads((result.run_dir / "task.json").read_text())["identity"] is None
    assert result.best.step == 0 and result.final.score == 1.0
    with pytest.raises(ValueError, match="ExtensionRef"):
        probe.run(resume=True, **options)


def test_signal_checkpoints_then_resume_matches_uninterrupted(probe):
    directory = Path("runs/probe")

    def interrupt(*_):
        status = hl.open_run(directory)
        assert status.status == "RUNNING"
        if status.final:
            signal.raise_signal(signal.SIGINT)

    previous = signal.getsignal(signal.SIGINT)
    stopped = probe.run(adapter=_adapter(interrupt), loss=PROBE)
    assert signal.getsignal(signal.SIGINT) is previous
    assert stopped.status == "INTERRUPTED"
    assert (directory / "checkpoint.npz").is_file()
    unrelated = directory.parent / "unrelated"
    unrelated.mkdir()
    (unrelated / "task.json").write_text("{")
    plan = probe.check(resume=True, adapter=_adapter(), loss=PROBE)
    assert plan["action"] == "resume" and plan["resume_from_step"] == stopped.step
    result = probe.run(resume=directory, adapter=_adapter(), loss=PROBE)
    expected = probe.run(save=False, adapter=_adapter(), loss=PROBE)
    assert result.history == expected.history
    assert result.opt_steps == expected.opt_steps
    assert result.best == expected.best
    assert result.status == "COMPLETED" and result.attempt == 2
    assert not (directory / "checkpoint.npz").exists()
    for item in result.history:
        output = directory / f"distograms-{item.step}.npz"
        assert output.is_file()
        if item.cache_hit:
            data = output.read_bytes()
            assert any(data == (directory / f"distograms-{i}.npz").read_bytes() for i in range(item.step))

    wrong = _adapter()
    wrong.weights_digest = "other-weights"
    with pytest.raises(NoMatchingRun):
        probe.run(resume=True, adapter=wrong, loss=PROBE)
    quiet = _adapter()
    result.report_path.unlink()
    restored = probe.run(resume=True, adapter=quiet, loss=PROBE)
    assert quiet._calls == 0 and restored.report_path.is_file()
    assert restored.history == result.history


def test_replacing_initial_values_and_missing_history(probe):
    import numpy as np

    problem = probe.options["problem"]
    problem.pop("init_sequences")
    problem.update(init_mode="explicit", init_vars_path="start.npz")
    np.savez("start.npz", v0=np.zeros((4, 20)))
    result = probe.run(adapter=_adapter(), loss=PROBE)
    summary = json.loads(result.summary_path.read_text())
    result.summary_path.write_text(json.dumps(dict(summary, best=None)))
    before = _files(result.run_dir)
    with pytest.raises(ValueError, match="Inconsistent"):
        probe.run(adapter=_adapter(), loss=PROBE, resume=True)
    assert before == _files(result.run_dir)
    result.summary_path.write_text(json.dumps(summary))
    result.history_path.unlink()
    with pytest.raises(FileNotFoundError):
        probe.run(adapter=_adapter(), loss=PROBE, resume=True)
    np.savez("start.npz", v0=np.ones((4, 20)))
    with pytest.raises(NoMatchingRun):
        probe.check(adapter=_adapter(), loss=PROBE, resume=True)


def test_replacing_weights_changes_run_identity(tmp_path):
    from hallucination_lab.environment import weight_key

    weights = tmp_path / "params.bin"
    model = {"weights_path": weights}
    weights.write_bytes(b"one")
    first = weight_key(model)
    weights.rename(tmp_path / "original.bin")
    weights.write_bytes(b"two")
    assert weight_key(model) != first


def test_control_files_and_checkpoint_preview(probe, monkeypatch):
    from hallucination_lab.storage import pack, unpack
    from examples.engine import probe_loss

    path = Path("runs/probe")
    with pytest.raises(ValueError, match="No active run"):
        hl.stop(path)

    def request(*_):
        if hl.open_run(path).final:
            hl.checkpoint(path)
            hl.stop(path)

    # Changing a factory default also changes the run when the parameter was omitted.
    probe.options["loss"]["params"].clear()
    result = probe.run(adapter=_adapter(request), loss=PROBE)
    assert result.stopped_early
    summary = json.loads(result.summary_path.read_text())
    summary.update(status="RUNNING", step=100)
    result.summary_path.write_text(json.dumps(summary))
    preview = probe.check(adapter=_adapter(), loss=PROBE, resume=True)
    assert preview["resume_from_step"] == result.step
    with monkeypatch.context() as patch:
        factory = probe_loss.build_distogram_bin_probe
        patch.setattr(probe_loss, "build_distogram_bin_probe", lambda **kw: factory(bin_index=30))
        with pytest.raises(NoMatchingRun):
            probe.check(adapter=_adapter(), loss=PROBE, resume=True)

    checkpoint = path / "checkpoint.npz"
    data = unpack(checkpoint.read_bytes())
    data["events"].pop()
    checkpoint.write_bytes(pack(data, step=result.step))
    before = _files(path)
    with pytest.raises(hl.HallucinationLabError, match="Inconsistent checkpoint"):
        probe.run(adapter=_adapter(), loss=PROBE, resume=True)
    assert _files(path) == before
    checkpoint.unlink()
    preview = probe.check(adapter=_adapter(), loss=PROBE, resume=True)
    assert preview["action"] == "restart" and preview["resume_from_step"] is None


def test_score_does_not_need_training_extensions(probe):
    probe.options["optimizer"] = {"id": "custom", "version": "1"}
    sequences = {"v0": "CDEF"}
    expected = probe.score(sequences, loss=PROBE, adapter=_adapter())
    probe.options.setdefault("eval", {})["loss"] = probe.options["loss"]
    probe.options["loss"] = {"id": "training", "version": "1"}
    assert probe.score(sequences, eval_loss=PROBE, adapter=_adapter()) == expected


def test_resume_uses_effective_optimizer_settings(probe, monkeypatch):
    from examples.engine import custom_extensions

    probe.options["optimizer"] = {"id": "examples.clipped_rmsprop", "version": "1.0.0"}
    ref = hl.ExtensionRef("examples.engine.custom_extensions:build_clipped_rmsprop")
    probe.run(adapter=_adapter(), loss=PROBE, optimizer=ref)
    assert probe.check(adapter=_adapter(), loss=PROBE, optimizer=ref, resume=True)["action"] == "skip"
    factory = custom_extensions.build_clipped_rmsprop
    monkeypatch.setattr(custom_extensions, "build_clipped_rmsprop", lambda: factory(learning_rate=0.2))
    with pytest.raises(NoMatchingRun):
        probe.check(adapter=_adapter(), loss=PROBE, optimizer=ref, resume=True)


def test_report_failure_does_not_repeat_completed_work(probe, monkeypatch):
    from hallucination_lab import results

    write = results.write

    def fail(path, data):
        if path.name == "report.md":
            raise OSError("cannot write report")
        write(path, data)

    def stop(*_):
        hl.stop("runs/probe")

    previous = probe.run(adapter=_adapter(stop), loss=PROBE)
    assert previous.status == "STOPPED" and previous.report_path.exists()
    with monkeypatch.context() as context:
        context.setattr(results, "write", fail)
        with pytest.raises(OSError, match="cannot write report"):
            probe.run(adapter=_adapter(), loss=PROBE, resume=True)
    done = hl.open_run("runs/probe")
    assert done.status == "COMPLETED" and done.report_path is None and done.sequences_path is None
    adapter = _adapter()
    result = probe.run(adapter=adapter, loss=PROBE, resume=True)
    assert adapter._calls == 0 and result.report_path.is_file()
    assert not (result.run_dir / "checkpoint.npz").exists()


@pytest.mark.parametrize("module", ["numpy", "jax", "alphafold3"])
def test_static_preview_without_computation_modules(probe, module, monkeypatch):
    def missing(*args, **kwargs):
        raise ModuleNotFoundError(name=module)

    monkeypatch.setattr("hallucination_lab.api.inputs.problem", missing)
    plan = probe.check(adapter=_adapter(), loss=PROBE)
    assert not plan["ready"] and module in plan["message"]
    with pytest.raises(RuntimeError, match=module):
        probe.run(adapter=_adapter(), loss=PROBE)
    assert not Path("runs").exists()


def test_flags_set_before_jax_import(repo_root):
    import os
    import subprocess
    import sys

    code = """
import sys, os
from hallucination_lab import Task, api
def check(*args, **kwargs):
    assert 'jax' not in sys.modules
    assert '--xla_gpu_autotune_level=1' in os.environ['XLA_FLAGS']
    assert '--xla_gpu_deterministic_ops=true' in os.environ['XLA_FLAGS']
    raise SystemExit(0)
api.task.build_task = check
Task('denovo').check()
raise AssertionError('task did not call the builder')
"""
    env = dict(os.environ, XLA_FLAGS="--xla_gpu_autotune_level=1", PYTHONPATH=str(repo_root / "src"))
    subprocess.run([sys.executable, "-B", "-c", code], env=env, check=True)
