"""Task configuration and backend previews without model calls."""

from pathlib import Path

import pytest

import hallucination_lab as hl
from hallucination_lab import environment
from hallucination_lab.config import resolve_config
from hallucination_lab.api.task_config import build_task, read_task
from hallucination_lab.applications import denovo
from hallucination_lab.contracts import build_execution_backend_preview


@pytest.fixture(autouse=True)
def no_local_resources(monkeypatch):
    monkeypatch.setenv("HL_WEIGHTS_PATH", "")
    monkeypatch.setattr(environment, "probe", lambda *_: environment.Resources(None, None, None, False))


def _config(options, backend="auto"):
    config, _, choice = build_task("denovo", options, base_dir=Path.cwd(), backend=backend)
    return config.effective, choice


def test_frozen_file_and_python_use_the_same_builder(tmp_path):
    path = tmp_path / "sample.toml"
    path.write_text("task = 'denovo'\nname = 'my-run'\nlength = 120\n")
    loaded = hl.load(path)
    inline = hl.Task("denovo", "my-run", length=120, base_dir=tmp_path)
    assert loaded.task == inline.task and loaded.name == inline.name
    assert loaded.backend == inline.backend and loaded.base_dir == inline.base_dir
    assert loaded.options == inline.options and loaded.source == path
    cfg, provider, chosen = build_task(
        loaded.task, loaded.options, base_dir=loaded.base_dir, backend=loaded.backend
    )
    assert provider.opt_loss.metadata.loss_id == denovo.LOSS_ID
    cfg = cfg.effective
    assert chosen == "native"
    expected = denovo.build_config(length=120, state_id="main")
    expected = resolve_config(config=expected).effective
    assert cfg["problem"] == expected["problem"] and cfg["loss"] == expected["loss"]
    assert (
        _config({"input": "example", "state_id": "custom"})[0]["problem"]["states"][0]["state_id"] == "custom"
    )


def test_full_engine_toml_preserves_explicit_state_and_implementation(repo_root):
    path = repo_root / "tests/fixtures/applications/denovo/monomer_100.toml"
    data = read_task(path)
    assert data.pop("task") == "denovo"
    data["model"]["implementation"] = "balanced_jax"
    cfg, chosen = _config(data)
    assert chosen == "balanced_jax" and cfg["model"]["implementation"] == chosen
    assert cfg["problem"]["states"][0]["state_id"] == data["problem"]["states"][0]["state_id"]
    assert _config(data, "native")[1] == "native"
    assert data["model"]["implementation"] == "balanced_jax"


def test_backend_selection_follows_resolved_engine_plan(monkeypatch):
    with pytest.raises(ValueError, match="CUDA components"):
        _config({}, "cuda")
    monkeypatch.setattr(environment, "probe", lambda *_: environment.Resources(None, (580, "89"), "single", True))
    effective, chosen = _config({})
    assert chosen == "cuda" and effective["model"]["implementation"] == "balanced_cuda"
    assert build_execution_backend_preview(effective)["planned_backend"] == "hl_cuda_r10"
    cfg, chosen = _config({"model": {"cuda_grad_precision": "fp32", "execution_mode": "memory"}}, "fast")
    assert chosen == "fast"
    assert cfg["model"]["cuda_grad_precision"] == "fp32" and cfg["model"]["execution_mode"] == "memory"
    unsupported = {"overrides": {"run": {"return_aux_embeddings": True}}}
    fallback, chosen = _config(unsupported)
    assert chosen == "native" and fallback["model"]["implementation"] == "native"
    assert build_execution_backend_preview(fallback)["planned_backend"] == "jax"
    with pytest.raises(ValueError, match="return_aux_embeddings"):
        _config(unsupported, "cuda")


def test_auto_preview_reports_config_fallback_without_usable_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("HL_WEIGHTS_PATH", str(tmp_path))
    task = hl.Task("denovo", length=20, overrides={"run": {"return_aux_embeddings": True}})
    plan = task.check()
    assert not plan["ready"] and plan["backend"] == "native"
    assert "return_aux_embeddings" in plan["execution_preview"]["config_fallback_reason"]


def test_relative_inputs_and_weights_use_the_config_parent(tmp_path, monkeypatch):
    monkeypatch.setenv("HL_WEIGHTS_PATH", str(tmp_path / "local.bin"))
    options = {"length": 25, "unpaired_msa_path": "data/input.a3m"}
    config, _, _ = build_task("denovo", options, base_dir=tmp_path, backend="native")
    effective = config.effective
    assert effective["model"]["weights_path"] == str(tmp_path / "local.bin")
    chain = effective["problem"]["states"][0]["chains"][0]
    assert chain["unpaired_msa_path"] == str(tmp_path / "data/input.a3m")
    assert options == {"length": 25, "unpaired_msa_path": "data/input.a3m"}


def test_bad_fields_and_syntax_have_repair_hints(tmp_path):
    with pytest.raises(ValueError, match="lenght.*length"):
        hl.Task("denovo", lenght=120).check()
    with pytest.raises(ValueError, match="Unknown task"):
        hl.Task("unregistered").check()
    with pytest.raises(ValueError, match="backend.*native"):
        _config({}, "unavailable")
    with pytest.raises(ValueError, match="example"):
        _config({"input": "typo"})
    path = tmp_path / "bad.toml"
    path.write_text("task = 'denovo'\nlength = !")
    with pytest.raises(ValueError, match=r"bad\.toml.*line 2"):
        hl.load(path)


def test_supplied_adapter_does_not_request_installed_gpu_or_weights(tmp_path, monkeypatch):
    def unexpected():
        pytest.fail("injected adapter must not probe host resources")

    monkeypatch.setattr(environment, "probe", unexpected)
    monkeypatch.setattr(environment, "weights_path", unexpected)
    cfg, _, chosen = build_task("denovo", {}, base_dir=tmp_path, backend="auto", adapter=object())
    assert chosen == "native"
    assert cfg.effective["model"].get("weights_path") is None


@pytest.mark.parametrize("model", ["compressed", "sharded"])
def test_cuda_probe_uses_selected_weights_and_model(tmp_path, monkeypatch, model):
    monkeypatch.setenv("HL_WEIGHTS_PATH", str(tmp_path / "default.bin"))
    calls = []

    def available(model_path=None, model_name=None):
        calls.append((model_path, model_name))
        return environment.Resources(model_path, (580, "89"), model_name, False)

    monkeypatch.setattr(environment, "probe", available)
    options = {"model": {"weights_path": "alternative", "model_name": model}}
    config, _, backend = build_task("denovo", options, base_dir=tmp_path, backend="auto")
    assert calls == [(str(tmp_path / "alternative"), model)]
    assert backend == config.effective["model"]["implementation"] == "native"
    with pytest.raises(ValueError, match="uncompressed"):
        build_task("denovo", options, base_dir=tmp_path, backend="cuda")


@pytest.mark.parametrize("backend", ["cached", "cached_remat"])
@pytest.mark.parametrize("precision", [{}, {"matmul_precision": "highest"}])
def test_low_level_backend_round_trip(backend, precision, tmp_path):
    from hallucination_lab.results import _export_config
    from hallucination_lab.contracts import thaw_json_value

    options = {"model": {"compute_backend": backend}, "precision": precision}
    with pytest.raises(hl.HallucinationLabError, match="Explicit native"):
        build_task("denovo", options, base_dir=tmp_path, backend="native")
    cfg, _, impl = build_task("denovo", options, base_dir=tmp_path, backend="auto")
    assert impl == "native"
    for _ in range(2):
        data = _export_config(thaw_json_value(cfg.effective), "denovo", "sample", impl)
        task = hl.Task(**data)
        new, _, impl = build_task(task.task, task.options, base_dir=tmp_path, backend=task.backend)
        assert new.effective == cfg.effective
        cfg = new


def test_switch_backend_from_exported_config(tmp_path, monkeypatch):
    from hallucination_lab.contracts import thaw_json_value
    from hallucination_lab.results import _export_config

    monkeypatch.setattr(environment, "probe", lambda *_: environment.Resources(None, (580, "89"), "single", True))
    cfg, chosen = _config({}, "native")
    for backend, grad in [("cuda", "tf32"), ("fast", "bf16"), ("native", None)]:
        task = hl.Task(**_export_config(thaw_json_value(cfg), "denovo", "demo", chosen))
        new, _, chosen = build_task(task.task, task.options, base_dir=tmp_path, backend=backend)
        cfg = new.effective
        assert chosen == backend and cfg["model"]["cuda_grad_precision"] == grad


def test_multistate_sequence_labels_must_be_unique(tmp_path):
    from copy import deepcopy
    from conftest import make_compact_config_dict

    config = make_compact_config_dict()
    states = config["problem"]["states"]
    states.append(deepcopy(states[0]))
    for state, (name, chain) in zip(states, [("a", "b:c"), ("a:b", "c")]):
        state["state_id"] = name
        state["chains"][0]["chain_id"] = state["design_bindings"][0]["chain_id"] = chain
    with pytest.raises(hl.HallucinationLabError, match="ambiguous state:chain"):
        resolve_config(config=config, base_dir=tmp_path, operation="run")
