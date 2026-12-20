"""Exercise CUDA policy and handle ownership without a real driver or weights."""

import ctypes
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("probe_result", [0, 5])
def test_grad_handle_released_on_startup_error(monkeypatch, probe_result: int) -> None:
    pytest.importorskip("alphafold3")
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


def test_cuda_profile_rejects_fp64_as_string_and_enum() -> None:
    pytest.importorskip("alphafold3")
    from hallucination_lab.backends import cuda_runtime as cuda

    for precision in ("fp64", cuda.GradPrecision.FP64):
        with pytest.raises(ValueError, match="FP64"):
            cuda.cuda_profile_for_implementation("balanced_cuda", grad_precision=precision)
