"""Task configuration and backend previews without model calls."""

from pathlib import Path

import pytest

import hallucination_lab as hl
from hallucination_lab import environment
from hallucination_lab.api.task import _memory_config
from hallucination_lab.api.task_config import build_task, read_task
from hallucination_lab.applications import denovo
from hallucination_lab.config import RunConfig, resolve_run_config
from hallucination_lab.contracts import PrecisionPolicy, build_execution_backend_preview, thaw_json_value
from hallucination_lab.results.run import finish_run
from hallucination_lab.storage import atomic_write_json


@pytest.fixture(autouse=True)
def no_local_resources(monkeypatch):
    monkeypatch.setenv("HL_WEIGHTS_PATH", "")
    monkeypatch.setattr(environment, "cuda_available", lambda *_: False)


def _config(options, backend="auto"):
    config, _, choice = build_task("denovo", options, base_dir=Path.cwd(), backend=backend)
    return hl.resolve_config(config=config).effective, choice


def test_frozen_file_and_python_use_the_same_builder(tmp_path):
    path = tmp_path / "sample.toml"
    path.write_text("task = 'denovo'\nname = 'my-run'\nlength = 120\n")
    loaded = hl.load(path)
    inline = hl.Task("denovo", "my-run", length=120, base_dir=tmp_path)
    assert loaded.task == inline.task and loaded.name == inline.name
    assert loaded.backend == inline.backend and loaded.base_dir == inline.base_dir
    assert loaded.options == inline.options and loaded.source == path
    cfg, provider, chosen = build_task(loaded.task, loaded.options, base_dir=loaded.base_dir, backend=loaded.backend)
    assert provider == denovo.default_extensions()
    assert chosen == "native"
    expected = denovo.build_denovo_config(length=120, state_id="main")
    assert cfg["problem"] == expected["problem"] and cfg["loss"] == expected["loss"]
    assert _config({"input": "example", "state_id": "custom"})[0]["problem"]["states"][0]["state_id"] == "custom"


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
    monkeypatch.setattr(environment, "cuda_available", lambda *_: True)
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


def test_relative_inputs_and_weights_use_the_config_parent(tmp_path, monkeypatch):
    monkeypatch.setenv("HL_WEIGHTS_PATH", str(tmp_path / "local.bin"))
    options = {"length": 25, "unpaired_msa_path": "data/input.a3m"}
    config, _, _ = build_task("denovo", options, base_dir=tmp_path, backend="native")
    effective = hl.resolve_config(config=config, base_dir=tmp_path).effective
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

    monkeypatch.setattr(environment, "cuda_available", unexpected)
    monkeypatch.setattr(environment, "weights_path", unexpected)
    cfg, _, chosen = build_task("denovo", {}, base_dir=tmp_path, backend="auto", adapter=object())
    assert chosen == "native"
    assert "weights_path" not in cfg["model"]


@pytest.mark.parametrize("model", ["compressed", "sharded"])
def test_cuda_probe_uses_selected_weights_and_model(tmp_path, monkeypatch, model):
    monkeypatch.setenv("HL_WEIGHTS_PATH", str(tmp_path / "default.bin"))
    calls = []

    def available(model_path=None, model_name=None):
        calls.append((model_path, model_name))
        return model_name not in {"compressed", "sharded"}

    monkeypatch.setattr(environment, "cuda_available", available)
    options = {"model": {"weights_path": "alternative", "model_name": model}}
    config, _, backend = build_task("denovo", options, base_dir=tmp_path, backend="auto")
    assert calls == [(str(tmp_path / "alternative"), model)]
    assert backend == config["model"]["implementation"] == "native"
    with pytest.raises(ValueError, match="uncompressed"):
        build_task("denovo", options, base_dir=tmp_path, backend="cuda")


@pytest.mark.parametrize("compute_backend", ["pr2_m1", "pr2_m2"])
@pytest.mark.parametrize("precision", [{}, {"matmul_precision": "highest"}])
def test_implicit_native_survives_memory_and_repeated_export(tmp_path, build_complete_run, compute_backend, precision):
    options = {"model": {"compute_backend": compute_backend}, "overrides": {"precision": precision}}
    initial, _, backend = build_task("denovo", options, base_dir=tmp_path, backend="auto")
    original = hl.resolve_config(config=initial, base_dir=tmp_path)
    assert backend == "native" and original.precision_policy == PrecisionPolicy(**precision)
    memory, _ = resolve_run_config(_memory_config(original))
    assert memory.precision_policy == original.precision_policy
    assert memory.implementation == backend and memory.compute_backend == compute_backend

    info = dict(task="denovo", name="sample", backend=backend)
    internal = tmp_path / ".internal" / "000001"
    internal.parent.mkdir()
    atomic_write_json(internal.parent / "task.json", dict(**info, attempt=1, run_id="sample"))
    build_complete_run(internal, run_id="sample")
    current = original
    for _ in range(2):
        result = finish_run(tmp_path, **info, internal_dir=internal, config=thaw_json_value(current.effective))
        loaded = hl.load(result.config_path)
        cfg, _, selected = build_task(loaded.task, loaded.options, base_dir=loaded.base_dir, backend=loaded.backend)
        current = hl.resolve_config(config=cfg, base_dir=loaded.base_dir)
        assert selected == "native" and current.config_digest == original.config_digest
        assert current.sources["precision.tier"] == current.sources["model.implementation"] == "default"


@pytest.mark.parametrize("compute_backend", ["pr2_m1", "pr2_m2"])
def test_explicit_native_still_conflicts_with_accelerated_backend(compute_backend):
    with pytest.raises(hl.HallucinationLabError, match="Explicit precision_tier"):
        _config({"model": {"compute_backend": compute_backend}}, "native")
    with pytest.raises(hl.HallucinationLabError, match="Explicit precision_tier"):
        RunConfig(precision_policy=PrecisionPolicy(tier="native"), compute_backend=compute_backend)
    with pytest.raises(hl.HallucinationLabError, match="Explicit precision_tier"):
        RunConfig(implementation="native", compute_backend=compute_backend)
