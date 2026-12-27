"""Exercise CUDA policy and handle ownership without a real driver or weights."""

import ctypes
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("probe_result", [0, 5])
@pytest.mark.usefixtures("af3")
def test_grad_handle_released_on_startup_error(monkeypatch, probe_result: int) -> None:
    from hallucination_lab.backends import cuda_runtime as cuda

    def create(config, output):
        ctypes.cast(output, ctypes.POINTER(ctypes.c_void_p))[0] = 123
        return 0

    lib = Mock()
    lib.hl_grad_create.side_effect = create
    # The zero-initialized readiness struct also simulates unfrozen weights.
    lib.hl_grad_probe_readiness.return_value = probe_result
    lib.hl_grad_last_error.return_value = b"probe failure"
    monkeypatch.setattr(cuda, "_preload_cuda13_runtime", lambda _: None)
    monkeypatch.setattr(cuda, "_bind_grad_lib", lambda _: lib)
    monkeypatch.setattr(cuda, "trim_cuda_mempool", lambda *_: True)
    bundle = SimpleNamespace(cuda_dir=Path("."), grad_lib_path=Path("."), weight_bundle_dir=Path("."))

    expected = "probe failure" if probe_result else "weights frozen"
    with pytest.raises(RuntimeError, match=expected):
        cuda.CudaRuntime(bundle)
    lib.hl_grad_destroy.assert_called_once()
    assert lib.hl_grad_destroy.call_args.args[0].value == 123


@pytest.mark.usefixtures("af3")
def test_cuda_profile_rejects_fp64_as_string_and_enum() -> None:
    from hallucination_lab.backends import cuda_runtime as cuda

    for precision in ("fp64", cuda.GradPrecision.FP64):
        with pytest.raises(ValueError, match="FP64"):
            cuda.cuda_profile_for_implementation("balanced_cuda", grad_precision=precision)


@pytest.mark.parametrize("impl,forward,grad", [
    ("balanced_cuda", "FP16_BF16", "TF32"), ("fast", "FAST_FP8", "BF16"),
])
@pytest.mark.usefixtures("af3")
def test_cuda_profile_defaults_and_overrides(impl, forward, grad):
    from hallucination_lab.backends.cuda_runtime import cuda_profile_for_implementation

    profile = cuda_profile_for_implementation(impl)
    assert (profile.fwd_precision.name, profile.grad_precision.name) == (forward, grad)
    override = cuda_profile_for_implementation(impl, grad_precision="fp32", allow_cuda_graph=False)
    assert override.grad_precision.name == "FP32"
    assert not override.allow_cuda_graph


@pytest.mark.usefixtures("af3")
def test_resident_runtime_reuses_weights_and_closes_evicted_views(monkeypatch, make_compact_config):
    from hallucination_lab.backends import af3_adapter
    from hallucination_lab.backends.resident_runtime import ResidentRuntime
    from hallucination_lab.config import resolve_config

    load = Mock(return_value=SimpleNamespace(fast_cuda_bundle=None))
    create = Mock(side_effect=lambda *_args, **_kwargs: Mock())
    monkeypatch.setattr(af3_adapter, "load_af3_distogram_params", load)
    monkeypatch.setattr(af3_adapter, "AF3Adapter", create)
    raw = make_compact_config()
    with ResidentRuntime(adapter_cache_maxsize=1) as runtime:
        first = runtime.acquire_adapter(resolve_config(config=raw))
        assert runtime.acquire_adapter(resolve_config(config=raw)) is first
        raw["model"]["num_msa"] = 2
        second = runtime.acquire_adapter(resolve_config(config=raw))
        assert first is not second
        first.close.assert_called_once()
        load.assert_called_once()
        raw["model"]["model_name"] = "different"
        third = runtime.acquire_adapter(resolve_config(config=raw))
        assert load.call_count == 2
        second.close.assert_called_once()
    runtime.close()
    third.close.assert_called_once()
    with pytest.raises(RuntimeError, match="closed"):
        runtime.acquire_adapter(resolve_config(config=raw))


def test_resident_runtime_drops_scratch_after_oom():
    from hallucination_lab.backends.resident_runtime import ResidentRuntime

    cuda = Mock()
    with ResidentRuntime() as runtime:
        runtime._cuda_runtime = cuda
        task = dict(max_token_bucket=8, max_recycles=1)
        runtime.finish_task(**task)
        cuda.release_saved.assert_called_once()
        cuda.release_scratch.assert_not_called()
        error = RuntimeError("task failed")
        error.__cause__ = MemoryError()
        runtime.finish_task(**task, failed=True, exc=error)
        cuda.release_scratch.assert_called_once_with(release_fwd=True, clear_host_caches=True, trim_mempool=True)
        assert runtime.stats()["oom_recoveries"] == 1
    cuda.close.assert_called_once()


@pytest.mark.parametrize("cuda", [True, False])
@pytest.mark.usefixtures("af3")
def test_prepacked_dispatch_preserves_metadata_and_branch_choice(cuda):
    from hallucination_lab.backends.af3_adapter import AF3Adapter
    from hallucination_lab.contracts import DiffDeclaration, PrecisionPolicy

    adapter = AF3Adapter.__new__(AF3Adapter)
    adapter.msa_sampling = "fixed"
    adapter.num_msa = 2
    adapter.precision_policy = PrecisionPolicy()
    adapter.loaded_params = SimpleNamespace(model_digest="model", weights_digest="weights")
    adapter._empty_aux_skeleton = {}
    adapter._build_compile_key = Mock(return_value=("key",))
    adapter._try_run_fast_cuda_prepacked = Mock(return_value=("cuda", 1) if cuda else None)
    adapter._get_or_compile = Mock(return_value=Mock(return_value=("compiled", 2)))
    rows = SimpleNamespace(shape=(2,))
    bg = SimpleNamespace(static_rows=rows, msa_sampling="fixed", msa_selection_digest="rows")
    static = SimpleNamespace(token_bucket=4, templates=SimpleNamespace(aatype=rows), background_msa=bg)
    options = dict(
        diff=None, aux=None, atoms=None, identity=None, static_s=static,
        topo_s=SimpleNamespace(num_tokens=3, state_id="test", topology_digest="topology"),
        atom_map_s=SimpleNamespace(token_bucket=4, atom_bucket=4, atom_map_digest="atoms"),
        identity_s=SimpleNamespace(token_bucket=4, identity_digest="identity"),
        msa_query_grad=False, feats_diff_declaration=DiffDeclaration(diff_kind="analytic"),
        recycles=1, rng_key=0, recycle_grad_mode="last_only",
    )
    prefix = {}
    output, other, meta = adapter._forward_prepacked_diff(**options, detached_prefix_out=prefix)
    run = adapter._try_run_fast_cuda_prepacked if cuda else adapter._get_or_compile.return_value
    assert run.call_args.kwargs["detached_prefix_out"] is prefix
    assert (output, other) == (("cuda", 1) if cuda else ("compiled", 2))
    assert adapter._get_or_compile.called == (not cuda)
    assert meta.topology_digest == "topology" and meta.state_id == "test"
    assert set(meta.diff_declaration.detached_branches) == {"recycle_prev", "msa_query_grad_disabled"}
    bg.msa_selection_digest = None
    with pytest.raises(ValueError, match="selection digest"):
        adapter._forward_prepacked_diff(**options)


@pytest.mark.usefixtures("af3")
def test_lazy_jax_copy_is_shared_across_repeated_fallbacks(monkeypatch):
    from hallucination_lab.backends import af3_adapter, cuda_runtime
    from hallucination_lab.contracts import PrecisionPolicy

    bundle = SimpleNamespace(checkpoint_sha256="checkpoint", manifest_sha256="bundle",
                             grad_lib_sha256="grad", fwd_lib_sha256="fwd")
    monkeypatch.setattr(cuda_runtime, "try_resolve_verified_bundle", lambda *a, **kw: (bundle, None))
    stream = Mock(return_value=({"stub": "parameters"}, "hash", "model"))
    monkeypatch.setattr(af3_adapter, "_stream_af3_jax_params", stream)
    policy = PrecisionPolicy.balanced_af3()
    params = af3_adapter.load_af3_distogram_params("fixture", policy, model_name="test")
    assert params.fast_cuda_bundle is bundle
    stream.assert_not_called()
    assert params.jax_params() is params.jax_params()
    stream.assert_called_once_with(Path("fixture"), policy, model_name="test")


@pytest.mark.parametrize("num_inputs,num_fixed", [(1, 4), (2, 2), (2, 3), (4, 3), (4, 4)])
@pytest.mark.usefixtures("af3")
def test_wrappers_keep_fixed_inputs_and_auxiliary_outputs_out_of_gradients(num_inputs, num_fixed):
    import jax
    import jax.numpy as jnp
    from hallucination_lab.backends.af3_adapter import _recycle_vjp, _with_aux_vjp

    def toy(*args):
        return sum(args), 2. * args[0]

    args = tuple(jnp.float32(i + 1) for i in range(num_inputs + num_fixed))
    if num_inputs == 4:
        wrappers = _recycle_vjp(toy, num_fixed)
    else:
        wrappers = [_with_aux_vjp(toy, num_inputs, num_fixed)]
    expected = [1.] * num_inputs + [0.] * num_fixed
    if num_inputs == 4:
        expected[0] += 2.
    for fn in wrappers:
        output, pullback = jax.vjp(fn, *args)
        assert output == toy(*args)
        grads = pullback((jnp.float32(1.), jnp.float32(1.)))
        assert tuple(map(float, grads)) == tuple(expected)


@pytest.mark.usefixtures("af3")
def test_loader_preserves_weight_values_and_storage_precision(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    import numpy as np
    from hallucination_lab.backends import af3_adapter as backend

    path = tmp_path / "model.bin"
    path.write_bytes(b"fixture")
    raw = np.array([0, -0.25, 4, 17], dtype=np.float16)
    monkeypatch.setattr(backend, "EXPECTED_TRUNK_DISTOGRAM_SCOPE_COUNT", 1)
    monkeypatch.setattr(backend.af3_params, "open_for_reading", lambda *_: nullcontext())
    monkeypatch.setattr(backend.af3_params, "read_records", lambda _: [("diffuser/evoformer", "data", raw)])
    for mode in ("float32", "native_mixed_bf16_fp32"):
        policy = SimpleNamespace(model_weights_storage_dtype=mode)
        params, _, _ = backend._stream_af3_jax_params(path, policy)
        actual = np.asarray(params["diffuser/evoformer"]["data"])
        assert actual.dtype == (np.float32 if mode == "float32" else raw.dtype)
        np.testing.assert_array_equal(actual, raw)


@pytest.mark.usefixtures("af3")
def test_session_accounts_for_later_recycles_and_releases_when_scoring_fails():
    from hallucination_lab.runtime import use_adapter

    session = Mock()
    schedule = dict(phases=[dict(recycle_count=0), dict(recycle_count=dict(start=1, end=4))])
    resolved = SimpleNamespace(effective=dict(schedule=schedule))
    prepared = SimpleNamespace(state_statics={"main": SimpleNamespace(token_bucket=32)})
    with pytest.raises(ValueError, match="score failed"):
        with use_adapter(None, session, resolved, prepared):
            raise ValueError("score failed")
    session.prepare_for_task.assert_called_once_with(max_token_bucket=32, max_recycles=4)
    assert session.finish_task.call_args.kwargs["failed"]


@pytest.mark.usefixtures("af3")
def test_adapter_override_uses_public_forward():
    from hallucination_lab.backends.af3_adapter import AF3Adapter
    from hallucination_lab.engine.backward import can_pack
    from hallucination_lab.engine.features import FeatureStrategy
    from hallucination_lab.engine.multistate import MultistateBinder

    class Override(AF3Adapter):
        def forward(self, *args, **kwargs):
            return super().forward(*args, **kwargs)

    assert not can_pack(Override.__new__(Override), MultistateBinder(), FeatureStrategy())


def test_packed_output_preserves_custom_distogram_metadata():
    from hallucination_lab.contracts import DistogramOutput, StateForwardOutput
    from hallucination_lab.engine.pytree import pack_forward_output, unpack_forward_output

    distogram = DistogramOutput(
        logits=1., probs=1., bin_edges=1., contact_probs=1., pair_valid_mask=True,
        topology_digest="topology", atom_map_digest="atoms", identity_digest="identity",
    )
    output = StateForwardOutput(state_id="a", distogram=distogram, aux_outputs={"z": 2., "a": 1.})
    restored = unpack_forward_output(*pack_forward_output(output))
    assert tuple(restored.aux_outputs) == ("z", "a")
    assert restored.distogram == distogram
    assert restored.topology_digest == output.topology_digest


@pytest.mark.usefixtures("af3")
def test_pair_ticket_is_scoped_even_on_error():
    import threading
    from hallucination_lab.backends.cuda_runtime import CudaRuntime

    rt = object.__new__(CudaRuntime)
    rt._lock = threading.RLock()
    rt._traced_ctx_scopes = []
    rt._pending_pair = rt._parked_pair = None
    with pytest.raises(RuntimeError, match="aborted"):
        with rt.track_traced_ctx_scope() as outer:
            rt._parked_pair = SimpleNamespace(scope=outer)
            with rt.track_traced_ctx_scope() as inner:
                rt._pending_pair = SimpleNamespace(scope=inner)
            assert rt._pending_pair is None
            assert rt._parked_pair.scope is outer
            raise RuntimeError("aborted")
    assert rt._parked_pair is None
    assert rt._traced_ctx_scopes == []


@pytest.mark.usefixtures("af3")
@pytest.mark.parametrize("native_symbol", [False, True])
def test_pair_only_optional_abi(monkeypatch, native_symbol):
    from hallucination_lab.backends import cuda_runtime as cuda

    lib = Mock()
    if not native_symbol:
        del lib.hl_trunk_run_pair_only
        del lib.hl_grad_park_pairs
        del lib.hl_grad_vjp_parked
    monkeypatch.setattr(cuda.C, "CDLL", lambda _: lib)
    fwd = cuda._bind_fwd_lib(Path("."))
    grad = cuda._bind_grad_lib(Path("."))
    if native_symbol:
        assert fwd.hl_trunk_run.argtypes == fwd.hl_trunk_run_pair_only.argtypes
        assert grad.hl_grad_vjp_parked.argtypes == [*grad.hl_grad_vjp.argtypes, ctypes.c_uint64]
    else:
        assert not hasattr(fwd, "hl_trunk_run_pair_only")
        assert not hasattr(grad, "hl_grad_park_pairs")
