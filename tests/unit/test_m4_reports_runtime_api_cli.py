"""Unit & contract tests for M4 reports, runtime, api, cli, and top-level exports.

Covers ``reports.py``, ``runtime.py``, ``api.py``, ``cli.py``, and top-level exports.
Runs strictly on CPU (``JAX_PLATFORMS=cpu``).
"""

from __future__ import annotations

import ast
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import MappingProxyType
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import hallucination_lab as hl
from hallucination_lab import (
    Diagnostic,
    ERROR_EXIT_CODES,
    ErrorCode,
    ExtensionBindings,
    ExtensionRef,
    HallucinationLabError,
    Receipt,
    Request,
    RequestStatus,
    RunStatus,
    check,
    checkpoint,
    execute,
    export,
    receipt_to_dict,
    resume,
    run,
    score,
    status,
    stop,
)
from hallucination_lab import cli as hl_cli
from hallucination_lab.contracts import (
    DiffDeclaration,
    DistogramOutput,
    LossInput,
    LossMetadata,
    LossOutput,
    PrecisionPolicy,
    StateForwardOutput,
)
from hallucination_lab.reports import export_run_bundle, verify_exportable_run
from hallucination_lab.runtime import (
    _collect_adapter_identity,
    _restore_array_with_dtype,
    compute_package_source_digest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_PKG = REPO_ROOT / "src" / "hallucination_lab"


# ---------------------------------------------------------------------------
# Lightweight deterministic CPU test adapter & helpers (test-local only)
# ---------------------------------------------------------------------------

class _FakeLoadedParams:
    """Matches M3 AF3Adapter.loaded_params layout (no direct attrs on adapter)."""

    def __init__(
        self,
        model_digest: str,
        weights_digest: str,
        identifier_hex: str = "abcd1234",
        precision_policy: PrecisionPolicy | None = None,
    ) -> None:
        self.model_digest = model_digest
        self.weights_digest = weights_digest
        self.identifier_hex = identifier_hex
        self.precision_policy = precision_policy or PrecisionPolicy.native_af3()


class _LoadedParamsOnlyAdapter:
    """Deterministic differentiable CPU adapter exposing identity ONLY on ``loaded_params``."""

    def __init__(
        self,
        *,
        model_digest: str = "test_af3_model_digest_v1",
        weights_digest: str = "test_af3_weights_digest_v1",
        step_sleep_s: float = 0.0,
        raise_on_call: int | None = None,
        interrupt_on_call: int | None = None,
        on_forward_call: Any = None,
        precision_policy: PrecisionPolicy | None = None,
    ) -> None:
        self.loaded_params = _FakeLoadedParams(
            model_digest,
            weights_digest,
            precision_policy=precision_policy,
        )
        self.precision_policy = self.loaded_params.precision_policy
        self.num_msa = 1024
        self.remat_pairformer = True
        self.remat_recycle = True
        self._step_sleep_s = float(step_sleep_s)
        self._raise_on_call = raise_on_call
        self._interrupt_on_call = interrupt_on_call
        self._on_forward_call = on_forward_call
        self._call_count = 0

    def forward(
        self,
        feats_s: Any,
        atom_map_s: Any,
        identity_s: Any,
        recycles: int,
        rng_key: Any,
        *,
        recycle_grad_mode: str = "full",
        return_aux_embeddings: bool = False,
    ) -> StateForwardOutput:
        del rng_key
        self._call_count += 1
        if self._step_sleep_s > 0.0:
            time.sleep(self._step_sleep_s)
        if self._on_forward_call is not None:
            self._on_forward_call(self._call_count)
        if self._interrupt_on_call is not None and self._call_count == self._interrupt_on_call:
            raise KeyboardInterrupt("simulated SIGINT")
        if self._raise_on_call is not None and self._call_count == self._raise_on_call:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.EXECUTION,
                    phase="test.forward",
                    field="forward",
                    impact="Simulated execution failure.",
                    message="Simulated forward failure.",
                )
            )

        out_dtype = jnp.dtype(self.precision_policy.output_dtype)
        work_dtype = jnp.float64 if out_dtype == jnp.float64 else jnp.float32
        n_tok = int(feats_s.num_tokens)
        t_seq = feats_s.aatype_feat[:n_tok, :20].astype(work_dtype)  # (T, 20)
        aa_weights = jnp.linspace(-0.5, 0.5, 20, dtype=work_dtype)
        tok_bias = jnp.sum(t_seq * aa_weights[None, :], axis=-1)  # (T,)
        pair_signal = (tok_bias[:, None] + tok_bias[None, :]) * 0.5 + 0.01 * float(recycles)
        bin_idx = jnp.linspace(-1.0, 1.0, 64, dtype=work_dtype)
        logits = (pair_signal[:, :, None] * bin_idx[None, None, :]).astype(out_dtype)
        probs = jax.nn.softmax(logits.astype(work_dtype), axis=-1).astype(out_dtype)
        contact_probs = jnp.sum(probs[:, :, :16], axis=-1).astype(out_dtype)
        bin_edges = jnp.linspace(2.3125, 21.6875, 63, dtype=work_dtype).astype(out_dtype)
        pair_valid_mask = jnp.ones((n_tok, n_tok), dtype=jnp.bool_)

        disto = DistogramOutput(
            logits=logits,
            probs=probs,
            bin_edges=bin_edges,
            contact_probs=contact_probs,
            pair_valid_mask=pair_valid_mask,
            topology_digest=feats_s.topology_digest,
            atom_map_digest=atom_map_s.atom_map_digest,
            identity_digest=identity_s.identity_digest,
        )
        return StateForwardOutput(
            state_id=feats_s.state_id,
            distogram=disto,
            aux_outputs={} if not return_aux_embeddings else {"single": t_seq.astype(out_dtype)},
            recycle_count=int(recycles),
            recycle_grad_mode=recycle_grad_mode,
            model_digest=self.loaded_params.model_digest,
            weights_digest=self.loaded_params.weights_digest,
            topology_digest=feats_s.topology_digest,
            atom_map_digest=atom_map_s.atom_map_digest,
            identity_digest=identity_s.identity_digest,
            precision_policy_digest=self.precision_policy.policy_digest,
            finite_ok=True,
        )

class _EmptyIdentityAdapter(_LoadedParamsOnlyAdapter):
    """Negative fixture: missing/empty model_digest & weights_digest."""

    def __init__(self) -> None:
        super().__init__(model_digest="", weights_digest="")


class _InProcessOnlyLoss:
    """In-process-only live Loss instance (no ExtensionRef locator)."""

    def __init__(self) -> None:
        self._meta = LossMetadata(
            loss_id="unit.inproc_loss",
            loss_version="1.0.0",
            params={},
            term_descriptions={"neg_contact": "Negative mean contact prob."},
            direction="minimize",
            comparability_scope="unit.inproc_v1",
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )

    @property
    def metadata(self) -> LossMetadata:
        return self._meta

    def compute(self, loss_input: LossInput) -> LossOutput:
        s0 = next(iter(loss_input.states.values()))
        val = -jnp.mean(s0.distogram.contact_probs.astype(jnp.float32))
        return LossOutput(total_loss=val, terms={"neg_contact": val}, metadata=self._meta)


def _make_base_config(
    *,
    steps: int = 4,
    use_custom_opt: bool = False,
    loss_id: str = "examples.contact_entropy_loss",
    loss_params: dict[str, Any] | None = None,
    param_dtype: str = "float32",
    weights_path: str | None = None,
) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "version": 1,
        "run": {
            "root_seed": 7,
            "eval_seed": 7,
            "vjp_mode": "auto",
            "return_aux_embeddings": False,
            "retain_distograms": True,
        },
        "model": {
            "backend": "af3",
            "weights_path": weights_path,
            "num_msa": 1024,
            "remat_pairformer": True,
            "remat_recycle": True,
        },
        "precision": {
            "tier": "native",
            "param_dtype": param_dtype,
            "model_weights_storage_dtype": "native_mixed_bf16_fp32",
            "model_compute_dtype": "bfloat16",
            "output_dtype": "float32",
            "loss_dtype": "float32",
            "matmul_precision": "default",
            "flash_attention_implementation": "triton",
            "use_glu_kernel": True,
            "index_dtype": "int32",
            "mask_dtype": "bool",
        },
        "eval": {
            "atomic_feature_mode": "dynamic_argmax",
            "recycle_count": 0,
            "rng_policy": "fixed",
        },
        "problem": {
            "init_mode": "random",
            "init_std": 0.1,
            "design_vars": {"binder": 4},
            "states": [
                {
                    "state_id": "s0",
                    "chains": [
                        {"kind": "protein", "chain_id": "A", "sequence": "ACDEF"},
                        {"kind": "protein", "chain_id": "B", "length": 4},
                    ],
                    "design_bindings": [
                        {
                            "var_id": "binder",
                            "var_indices": [0, 1, 2, 3],
                            "chain_id": "B",
                            "residue_indices": [0, 1, 2, 3],
                        }
                    ],
                }
            ],
        },
        "schedule": {
            "kind": "constant",
            "total_steps": steps,
            "mode": "soft",
            "soft_weight": 1.0,
            "hard_weight": 0.0,
            "temperature": 1.0,
            "atomic_feature_mode": "dynamic_argmax",
            "recycle_count": 0,
            "learning_rate": 0.2,
        },
        "loss": {
            "id": loss_id,
            "version": "1.0.0",
            "params": {"contact_weight": 1.0, "entropy_weight": 0.05} if loss_params is None else loss_params,
            "direction": "minimize",
        },
        "optimizer": (
            {
                "id": "examples.clipped_rmsprop",
                "version": "1.0.0",
                "state_version": 1,
                "restore_compatibility": "examples.clipped_rmsprop.v1",
                "params": {"learning_rate": 0.05, "decay": 0.9, "eps": 1e-8, "clip_norm": 5.0},
            }
            if use_custom_opt
            else {
                "id": "hallucination_lab.adam",
                "version": "1.0.0",
                "params": {"learning_rate": 0.2},
            }
        ),
    }
    return cfg


def _write_toml_from_base(path: Path, *, steps: int = 3, use_custom_opt: bool = True) -> Path:
    opt_block = (
        """[optimizer]
id = "examples.clipped_rmsprop"
version = "1.0.0"
state_version = 1
restore_compatibility = "examples.clipped_rmsprop.v1"

[optimizer.params]
learning_rate = 0.05
decay = 0.9
eps = 1e-8
clip_norm = 5.0
"""
        if use_custom_opt
        else """[optimizer]
id = "hallucination_lab.adam"
version = "1.0.0"

[optimizer.params]
learning_rate = 0.2
"""
    )
    toml_txt = f"""version = 1

[run]
root_seed = 7
eval_seed = 7
vjp_mode = "auto"
retain_distograms = true

[model]
backend = "af3"
num_msa = 1024

[precision]
tier = "native"

[eval]
atomic_feature_mode = "dynamic_argmax"
recycle_count = 0
rng_policy = "fixed"

[problem]
init_mode = "random"
init_std = 0.1

[problem.design_vars]
binder = 4

[[problem.states]]
state_id = "s0"

[[problem.states.chains]]
kind = "protein"
chain_id = "A"
sequence = "ACDEF"

[[problem.states.chains]]
kind = "protein"
chain_id = "B"
length = 4

[[problem.states.design_bindings]]
var_id = "binder"
var_indices = [0, 1, 2, 3]
chain_id = "B"
residue_indices = [0, 1, 2, 3]

[schedule]
kind = "constant"
total_steps = {steps}
mode = "soft"
soft_weight = 1.0
hard_weight = 0.0
temperature = 1.0
atomic_feature_mode = "dynamic_argmax"
recycle_count = 0
learning_rate = 0.2

[loss]
id = "examples.contact_entropy_loss"
version = "1.0.0"
direction = "minimize"

[loss.params]
contact_weight = 1.0
entropy_weight = 0.05

{opt_block}
"""
    path.write_text(toml_txt, encoding="utf-8")
    return path


def _example_extensions(*, custom_opt: bool = False) -> ExtensionBindings:
    return ExtensionBindings(
        opt_loss=ExtensionRef("examples.m4_custom_extensions:build_contact_loss"),
        optimizer=(
            ExtensionRef("examples.m4_custom_extensions:build_clipped_rmsprop")
            if custom_opt
            else None
        ),
    )


def _dir_snapshot_hashes(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


# ---------------------------------------------------------------------------
# 1. Architecture DAG & Zero-Eager-JAX Import Discipline (M1 §1)
# ---------------------------------------------------------------------------

def test_one_way_dependency_dag_and_stdlib_ast() -> None:
    """Verify M1 §1 one-way dependency rules dynamically across ALL package modules (including core/)."""
    allowed_top_level: dict[str, set[str]] = {
        "__init__.py": set(),
        "contracts.py": set(),
        "config.py": {"contracts"},
        "results.py": {"contracts"},
        "storage.py": {"contracts"},
        "reports.py": {"contracts"},
        "runtime.py": {"contracts", "results", "storage", "core"},
        "_batch.py": {"contracts", "config", "results", "storage", "runtime", "core"},
        "api.py": {"contracts", "config", "results", "storage", "reports", "runtime", "core", "_batch"},
        "cli.py": {"contracts", "api"},
        "__main__.py": {"cli"},
    }
    actual_top_level = {p.name for p in SRC_PKG.glob("*.py")}
    assert actual_top_level == set(allowed_top_level.keys()), (
        f"Unregistered top-level package modules detected: extra={actual_top_level - set(allowed_top_level.keys())}, "
        f"missing={set(allowed_top_level.keys()) - actual_top_level}"
    )

    def _check_file(py_path: Path, allowed: set[str], label: str) -> None:
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("hallucination_lab"):
                        parts = alias.name.split(".")
                        assert len(parts) >= 2 and parts[1] in allowed, f"{label} illegal import {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "hallucination_lab":
                    for alias in node.names:
                        assert alias.name in allowed, f"{label} illegal from-import {alias.name}"
                elif node.module.startswith("hallucination_lab."):
                    sub = node.module.split(".")[1]
                    assert sub in allowed, f"{label} illegal from-import {node.module}"

    for fname, allowed in allowed_top_level.items():
        _check_file(SRC_PKG / fname, allowed, fname)

    # Every module under core/ may ONLY import contracts or sibling core modules (zero reverse deps).
    core_dir = SRC_PKG / "core"
    core_files = sorted(core_dir.rglob("*.py"))
    assert core_files, "Expected core/ modules"
    for cpath in core_files:
        rel = cpath.relative_to(SRC_PKG).as_posix()
        allowed_core = set() if rel == "core/alphabet.py" else {"contracts", "core"}
        _check_file(cpath, allowed_core, rel)


def test_fresh_subprocess_zero_jax_numpy_eager_import() -> None:
    """Importing top-level package + all non-core modules must NOT import jax/numpy/af3."""
    code = """
import sys
import hallucination_lab as hl
import hallucination_lab.contracts
import hallucination_lab.config
import hallucination_lab.results
import hallucination_lab.storage
import hallucination_lab.reports
import hallucination_lab.runtime
import hallucination_lab.core.resident_runtime
import hallucination_lab._batch
import hallucination_lab.api
import hallucination_lab.cli
for name in hl.__all__:
    getattr(hl, name)
for forbidden in ("jax", "jaxlib", "numpy", "alphafold3"):
    assert forbidden not in sys.modules, f"Forbidden eager import: {forbidden}"
print("CLEAN_IMPORT_OK")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT}"
    env["JAX_PLATFORMS"] = "cpu"
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "CLEAN_IMPORT_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Reports Strict Verification (Item 17: zero fallback on missing index/SHA)
# ---------------------------------------------------------------------------

def test_reports_rejects_missing_index_or_sha_without_creating_output(tmp_path: Path) -> None:
    """Item 17: Missing manifest artifact index or SHA must raise INTEGRITY, never fallback."""
    run_dir = tmp_path / "run_completed"
    adapter = _LoadedParamsOnlyAdapter()
    r = run(
        Request(operation="run", inputs={"output_dir": str(run_dir)}, config=_make_base_config(steps=2)),
        extensions=_example_extensions(),
        adapter=adapter,
    )
    assert r.run_status == RunStatus.COMPLETED
    src_before = _dir_snapshot_hashes(run_dir)

    # Load real manifest and test 4 negative tampering/omission cases
    ptr = json.loads((run_dir / "current.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / ptr["manifest_relpath"]).read_text(encoding="utf-8"))
    msha = ptr["manifest_sha256"]

    # Case A: missing artifacts.static_files entry for config/resolved_config.json
    m_no_cfg = copy.deepcopy(manifest)
    m_no_cfg["artifacts"]["static_files"].pop("config/resolved_config.json")
    out_a = tmp_path / "exp_a"
    with pytest.raises(HallucinationLabError) as ei:
        export_run_bundle(run_dir=run_dir, manifest=m_no_cfg, manifest_sha256=msha, output_dir=out_a)
    assert ei.value.diagnostic.code == ErrorCode.INTEGRITY
    assert not out_a.exists()

    # Case B: missing commit entry in artifacts.commits
    m_no_commit = copy.deepcopy(manifest)
    m_no_commit["artifacts"]["commits"].pop()
    out_b = tmp_path / "exp_b"
    with pytest.raises(HallucinationLabError) as ei:
        export_run_bundle(run_dir=run_dir, manifest=m_no_commit, manifest_sha256=msha, output_dir=out_b)
    assert ei.value.diagnostic.code == ErrorCode.INTEGRITY
    assert not out_b.exists()

    # Case C: missing opt_steps entry SHA
    m_no_opt_sha = copy.deepcopy(manifest)
    m_no_opt_sha["artifacts"]["opt_steps"][0].pop("sha256")
    out_c = tmp_path / "exp_c"
    with pytest.raises(HallucinationLabError) as ei:
        export_run_bundle(run_dir=run_dir, manifest=m_no_opt_sha, manifest_sha256=msha, output_dir=out_c)
    assert ei.value.diagnostic.code == ErrorCode.INTEGRITY
    assert not out_c.exists()

    # Case D: missing artifacts.distograms index entry
    m_no_disto = copy.deepcopy(manifest)
    m_no_disto["artifacts"]["distograms"] = {}
    out_d = tmp_path / "exp_d"
    with pytest.raises(HallucinationLabError) as ei:
        export_run_bundle(run_dir=run_dir, manifest=m_no_disto, manifest_sha256=msha, output_dir=out_d)
    assert ei.value.diagnostic.code == ErrorCode.INTEGRITY
    assert not out_d.exists()

    # Positive control: intact manifest exports cleanly in both json and markdown without mutating source
    out_md = tmp_path / "exp_ok_md"
    exp_rec = export(
        Request(operation="export", inputs={"run_dir": str(run_dir), "output_dir": str(out_md), "format": "markdown"})
    )
    assert exp_rec.request_status == RequestStatus.DONE
    assert (out_md / "export_manifest.json").is_file()
    assert (out_md / "report.md").is_file()
    assert _dir_snapshot_hashes(run_dir) == src_before

    # Existing output_dir rejected with DESTINATION
    with pytest.raises(HallucinationLabError) as ei_dest:
        export(Request(operation="export", inputs={"run_dir": str(run_dir), "output_dir": str(out_md)}))
    assert ei_dest.value.diagnostic.code == ErrorCode.DESTINATION

    # Illegal export format rejected with CONFIG even if output_dir exists
    with pytest.raises(HallucinationLabError) as ei_fmt:
        export(Request(operation="export", inputs={"run_dir": str(run_dir), "output_dir": str(out_md), "format": "xml"}))
    assert ei_fmt.value.diagnostic.code == ErrorCode.CONFIG


# ---------------------------------------------------------------------------
# 3. Adapter loaded_params, Code/Env Identity & BF16 Restoration
# ---------------------------------------------------------------------------

def test_adapter_loaded_params_and_empty_identity_rejected(tmp_path: Path) -> None:
    """Item 18: Reads adapter.loaded_params digests and rejects empty digests."""
    ad = _LoadedParamsOnlyAdapter(model_digest="m_dig_A", weights_digest="w_dig_A")
    assert not hasattr(ad, "model_digest")
    info = _collect_adapter_identity(ad)
    assert info["model_digest"] == "m_dig_A"
    assert info["weights_digest"] == "w_dig_A"
    assert info["identifier_hex"] == "abcd1234"

    # Empty digests must be refused (never compare "" == "")
    bad_ad = _EmptyIdentityAdapter()
    with pytest.raises(HallucinationLabError) as ei:
        run(
            Request(operation="run", inputs={"output_dir": str(tmp_path / "bad_ad")}, config=_make_base_config(steps=1)),
            extensions=_example_extensions(),
            adapter=bad_ad,
        )
    assert ei.value.diagnostic.code == ErrorCode.INTEGRITY


def test_restore_array_with_dtype_supports_restored_bf16_and_uint16_and_0d() -> None:
    """Item 20: _restore_array_with_dtype preserves restored ml_dtypes.bfloat16, raw uint16 bits, and 0-D scalars."""
    vals = jnp.asarray([[1.5, -2.25, 0.0], [3.5, -0.5, 4.0]], dtype=jnp.bfloat16)

    # Path 1: already restored bfloat16 array (must NOT cast 1.5 -> uint16(1)!)
    np_bf16 = np.asarray(vals)
    assert str(np_bf16.dtype) == "bfloat16"
    r1 = _restore_array_with_dtype(np_bf16, "bfloat16")
    assert str(r1.dtype) == "bfloat16"
    assert jnp.array_equal(r1, vals)

    # Path 2: raw uint16 IEEE-754 bits
    raw_u16 = np.asarray(jax.lax.bitcast_convert_type(vals, jnp.uint16), dtype=np.uint16)
    r2 = _restore_array_with_dtype(raw_u16, "bfloat16")
    assert str(r2.dtype) == "bfloat16"
    assert jnp.array_equal(r2, vals)

    # Path 3: 0-D bfloat16 scalar shape preserved
    s0 = np.asarray(jnp.asarray(1.5, dtype=jnp.bfloat16))
    r3 = _restore_array_with_dtype(s0, "bfloat16")
    assert r3.shape == () and str(r3.dtype) == "bfloat16" and float(r3) == 1.5

    # Path 4: non-finite bfloat16 (NaN/Inf) rejected with INTEGRITY
    bad_u16 = np.asarray([0x7FC0, 0x7F80], dtype=np.uint16)
    with pytest.raises(HallucinationLabError) as ei:
        _restore_array_with_dtype(bad_u16, "bfloat16")
    assert ei.value.diagnostic.code == ErrorCode.INTEGRITY


def test_resume_rejects_code_env_weights_mismatch_before_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Items 18 & 19 + M1 §5 anti-example #3: code/env/weights mismatch -> INTEGRITY before DESTINATION."""
    parent_dir = tmp_path / "parent"
    adapter_a = _LoadedParamsOnlyAdapter(model_digest="m_A", weights_digest="w_A")

    def _request_cp_then_stop(run_id: str, rdir: Path) -> None:
        del run_id
        # Trigger checkpoint right after start -> executed after commit 0, followed by stop
        checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir)}))
        # Wait briefly? No: if stop is sent BEFORE commit 0, zero-commit stop fires!
        # Instead request checkpoint via on_forward_call after commit 0!

    def _on_fwd(call_n: int) -> None:
        if call_n == 1:
            checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(parent_dir)}))
            stop(Request(operation="stop", inputs={"run_dir": str(parent_dir)}))

    adapter_a._on_forward_call = _on_fwd
    r_parent = run(
        Request(operation="run", inputs={"output_dir": str(parent_dir)}, config=_make_base_config(steps=4)),
        extensions=_example_extensions(),
        adapter=adapter_a,
    )
    assert r_parent.run_status == RunStatus.STOPPED
    assert len(r_parent.payload["snapshots"]) == 1
    snap_id = r_parent.payload["snapshots"][0]["snapshot_id"]

    # Create existing output_dir to test M1 §5 anti-example #3 (INTEGRITY must beat DESTINATION!)
    existing_dest = tmp_path / "existing_dest"
    existing_dest.mkdir()

    # 1. Weights digest mismatch -> INTEGRITY (NOT DESTINATION!)
    adapter_b = _LoadedParamsOnlyAdapter(model_digest="m_A", weights_digest="w_DIFFERENT")
    with pytest.raises(HallucinationLabError) as ei_w:
        resume(
            Request(
                operation="resume",
                inputs={"run_dir": str(parent_dir), "snapshot_id": snap_id, "output_dir": str(existing_dest)},
            ),
            extensions=_example_extensions(),
            adapter=adapter_b,
        )
    assert ei_w.value.diagnostic.code == ErrorCode.INTEGRITY

    # 2. Code digest change -> INTEGRITY before DESTINATION!
    monkeypatch.setattr("hallucination_lab.runtime.compute_package_source_digest", lambda: "0" * 64)
    with pytest.raises(HallucinationLabError) as ei_c:
        resume(
            Request(
                operation="resume",
                inputs={"run_dir": str(parent_dir), "snapshot_id": snap_id, "output_dir": str(existing_dest)},
            ),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(model_digest="m_A", weights_digest="w_A"),
        )
    assert ei_c.value.diagnostic.code == ErrorCode.INTEGRITY
    monkeypatch.undo()

    # 3. Required environment change (e.g. device_platform cpu vs gpu) -> INTEGRITY before DESTINATION!
    orig_env = {
        "python_major_minor": f"{sys.version_info.major}.{sys.version_info.minor}",
        "jax_version": jax.__version__,
        "numpy_version": np.__version__,
        "jax_enable_x64": bool(jax.config.jax_enable_x64),
        "device_platform": "gpu",
    }
    monkeypatch.setattr("hallucination_lab.runtime.collect_required_environment_identity", lambda: orig_env)
    with pytest.raises(HallucinationLabError) as ei_e:
        resume(
            Request(
                operation="resume",
                inputs={"run_dir": str(parent_dir), "snapshot_id": snap_id, "output_dir": str(existing_dest)},
            ),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(model_digest="m_A", weights_digest="w_A"),
        )
    assert ei_e.value.diagnostic.code == ErrorCode.INTEGRITY
    monkeypatch.undo()

    # 4. Positive control: matching identity with existing_dest now hits DESTINATION (3)!
    with pytest.raises(HallucinationLabError) as ei_d:
        resume(
            Request(
                operation="resume",
                inputs={"run_dir": str(parent_dir), "snapshot_id": snap_id, "output_dir": str(existing_dest)},
            ),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(model_digest="m_A", weights_digest="w_A"),
        )
    assert ei_d.value.diagnostic.code == ErrorCode.DESTINATION


# ---------------------------------------------------------------------------
# 4. Continuous vs Checkpoint+Resume Exact Equivalence & Control Semantics
# ---------------------------------------------------------------------------

def test_continuous_vs_checkpoint_resume_custom_optimizer_and_readonly_parent(tmp_path: Path) -> None:
    """Full continuous vs checkpoint+resume equivalence with custom Loss + custom Optimizer."""
    cfg = _make_base_config(steps=4, use_custom_opt=True)
    exts = _example_extensions(custom_opt=True)

    # Continuous run
    cont_dir = tmp_path / "cont"
    r_cont = run(
        Request(operation="run", inputs={"output_dir": str(cont_dir)}, config=cfg),
        extensions=exts,
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert r_cont.run_status == RunStatus.COMPLETED
    assert r_cont.payload["num_commits"] == 5  # commits 0..4

    # Interrupted-via-control parent run: checkpoint + stop after commit 2 (call_count == 5: eval0 + fwd1 + eval1 + fwd2 + eval2)
    parent_dir = tmp_path / "parent"
    parent_adapter = _LoadedParamsOnlyAdapter()

    def _hook(call_n: int) -> None:
        if call_n == 5:
            # Duplicate checkpoint & stop should deduplicate cleanly
            c1 = checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(parent_dir)}))
            c2 = checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(parent_dir)}))
            assert c1.request_status == RequestStatus.ACCEPTED
            assert c2.payload["deduplicated"] is True
            assert c2.payload["control_request_id"] == c1.payload["control_request_id"]
            s1 = stop(Request(operation="stop", inputs={"run_dir": str(parent_dir)}))
            s2 = stop(Request(operation="stop", inputs={"run_dir": str(parent_dir)}))
            assert s1.request_status == RequestStatus.ACCEPTED
            assert s2.payload["deduplicated"] is True
            assert s2.payload["control_request_id"] == s1.payload["control_request_id"]

    parent_adapter._on_forward_call = _hook
    r_parent = run(
        Request(operation="run", inputs={"output_dir": str(parent_dir)}, config=cfg),
        extensions=exts,
        adapter=parent_adapter,
    )
    assert r_parent.run_status == RunStatus.STOPPED
    assert r_parent.payload["stopped_early"] is True
    assert r_parent.payload["exportable"] is True
    assert len(r_parent.payload["snapshots"]) == 1
    snap_id = r_parent.payload["snapshots"][0]["snapshot_id"]

    # Stop on already-terminal run returns DONE without mutation
    parent_hashes_before = _dir_snapshot_hashes(parent_dir)
    r_stop_again = stop(Request(operation="stop", inputs={"run_dir": str(parent_dir)}))
    assert r_stop_again.request_status == RequestStatus.DONE
    assert r_stop_again.run_status == RunStatus.STOPPED
    assert r_stop_again.payload["already_terminal"] is True
    assert _dir_snapshot_hashes(parent_dir) == parent_hashes_before

    # Export early-stopped parent preserves stopped_early markers in Markdown & JSON
    parent_exp = tmp_path / "parent_export"
    exp_stopped = export(
        Request(operation="export", inputs={"run_dir": str(parent_dir), "output_dir": str(parent_exp), "format": "markdown"})
    )
    assert exp_stopped.payload["stopped_early"] is True
    assert "EARLY STOP NOTICE" in (parent_exp / "report.md").read_text(encoding="utf-8")

    # Resume into new directory
    child_dir = tmp_path / "child"
    r_child = resume(
        Request(operation="resume", inputs={"run_dir": str(parent_dir), "snapshot_id": snap_id, "output_dir": str(child_dir)}),
        extensions=exts,
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert r_child.run_status == RunStatus.COMPLETED
    assert r_child.payload["num_commits"] == 5
    assert r_child.payload["parent_ref"]["parent_run_id"] == r_parent.run_id
    assert r_child.payload["parent_ref"]["parent_snapshot_id"] == snap_id

    # Parent must remain byte-for-byte untouched!
    assert _dir_snapshot_hashes(parent_dir) == parent_hashes_before

    # Exact equivalence of final, best, and complete commit history [0..4]
    assert r_child.payload["final"]["candidate_eval"]["candidate"]["seq_digest"] == r_cont.payload["final"]["candidate_eval"]["candidate"]["seq_digest"]
    assert r_child.payload["best"]["candidate_eval"]["candidate"]["seq_digest"] == r_cont.payload["best"]["candidate_eval"]["candidate"]["seq_digest"]
    assert r_child.payload["final"]["candidate_eval"]["eval_score"] == pytest.approx(
        r_cont.payload["final"]["candidate_eval"]["eval_score"], abs=1e-6
    )
    assert r_child.payload["best"]["candidate_eval"]["eval_score"] == pytest.approx(
        r_cont.payload["best"]["candidate_eval"]["eval_score"], abs=1e-6
    )

    # Export resumed child & compare full history [0..4]
    child_exp = tmp_path / "child_export"
    cont_exp = tmp_path / "cont_export"
    export(Request(operation="export", inputs={"run_dir": str(child_dir), "output_dir": str(child_exp)}))
    export(Request(operation="export", inputs={"run_dir": str(cont_dir), "output_dir": str(cont_exp)}))
    h_child = json.loads((child_exp / "history.json").read_text(encoding="utf-8"))["commits"]
    h_cont = json.loads((cont_exp / "history.json").read_text(encoding="utf-8"))["commits"]
    assert len(h_child) == len(h_cont) == 5
    for c_ch, c_co in zip(h_child, h_cont):
        assert c_ch["commit_seq"] == c_co["commit_seq"]
        assert c_ch["candidate"]["seq_digest"] == c_co["candidate"]["seq_digest"]
        assert c_ch["eval_score"] == pytest.approx(c_co["eval_score"], abs=1e-6)


def test_zero_commit_early_stop_interrupt_and_inprocess_non_resumable(tmp_path: Path) -> None:
    """Verify 0-commit stop, KeyboardInterrupt -> INTERRUPTED, and in-process extension rejection."""
    # 1. Zero-commit early stop (stop arrives right after on_run_started before commit 0)
    z_dir = tmp_path / "zero_stop"

    def _stop_immediately(_rid: str, rdir: Path) -> None:
        stop(Request(operation="stop", inputs={"run_dir": str(rdir)}))

    r_zero = run(
        Request(operation="run", inputs={"output_dir": str(z_dir)}, config=_make_base_config(steps=3)),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(),
        on_run_started=_stop_immediately,
    )
    assert r_zero.run_status == RunStatus.STOPPED
    assert r_zero.payload["num_commits"] == 0
    assert r_zero.payload["final"] is None
    assert r_zero.payload["best"] is None
    assert r_zero.payload["exportable"] is False
    with pytest.raises(HallucinationLabError) as ei_exp:
        export(Request(operation="export", inputs={"run_dir": str(z_dir), "output_dir": str(tmp_path / "z_exp")}))
    assert ei_exp.value.diagnostic.code == ErrorCode.CONTRACT

    # 2. Abnormal KeyboardInterrupt -> INTERRUPTED (non-exportable, status succeeds honestly)
    int_dir = tmp_path / "interrupted"
    with pytest.raises(HallucinationLabError) as ei_int:
        run(
            Request(operation="run", inputs={"output_dir": str(int_dir)}, config=_make_base_config(steps=3)),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(interrupt_on_call=2),
        )
    assert ei_int.value.diagnostic.code == ErrorCode.EXECUTION
    assert ei_int.value.receipt is not None and ei_int.value.receipt.run_status == RunStatus.INTERRUPTED
    st = status(Request(operation="status", inputs={"run_dir": str(int_dir)}))
    assert st.run_status == RunStatus.INTERRUPTED
    assert st.payload["exportable"] is False
    with pytest.raises(HallucinationLabError) as ei_int_exp:
        export(Request(operation="export", inputs={"run_dir": str(int_dir), "output_dir": str(tmp_path / "int_exp")}))
    assert ei_int_exp.value.diagnostic.code == ErrorCode.CONTRACT

    # 3. In-process-only live Loss allowed for check/run (resumable=False) but rejected for checkpoint
    inproc_cfg = _make_base_config(steps=2, loss_id="unit.inproc_loss", loss_params={})
    inproc_exts = ExtensionBindings(opt_loss=_InProcessOnlyLoss())
    chk = check(
        Request(operation="check", inputs={"target_operation": "run"}, config=inproc_cfg),
        extensions=inproc_exts,
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert chk.payload["ok"] is True and chk.payload["resumable"] is False
    assert chk.payload["non_resumable_reasons"]

    inproc_dir = tmp_path / "inproc_run"
    cp_err: list[ErrorCode] = []

    def _try_cp(_rid: str, rdir: Path) -> None:
        try:
            checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir)}))
        except HallucinationLabError as exc:
            cp_err.append(exc.diagnostic.code)

    r_inproc = run(
        Request(operation="run", inputs={"output_dir": str(inproc_dir)}, config=inproc_cfg),
        extensions=inproc_exts,
        adapter=_LoadedParamsOnlyAdapter(),
        on_run_started=_try_cp,
    )
    assert r_inproc.run_status == RunStatus.COMPLETED
    assert cp_err == [ErrorCode.CONTRACT]


# ---------------------------------------------------------------------------
# 5. Python API vs CLI Parity, Read-Only Check, & CLI Strict Guarantees
# ---------------------------------------------------------------------------

def test_python_vs_cli_parity_and_readonly_check_and_cli_errors(tmp_path: Path) -> None:
    """Verify Python API & CLI produce equivalent results across operations and enforce M1 §5."""
    cfg_path = _write_toml_from_base(tmp_path / "cfg.toml", steps=2, use_custom_opt=True)

    # 1. check is strictly read-only (creates zero files/dirs even when output_dir is given)
    check_out_dir = tmp_path / "never_created_by_check"
    before_entries = set(tmp_path.iterdir())
    py_chk = check(
        Request(
            operation="check",
            inputs={
                "target_operation": "run",
                "config_path": str(cfg_path),
                "output_dir": str(check_out_dir),
                "loss_impl": "examples.m4_custom_extensions:build_contact_loss",
                "optimizer_impl": "examples.m4_custom_extensions:build_clipped_rmsprop",
            },
        ),
        adapter=_LoadedParamsOnlyAdapter(),
    )
    out_buf, err_buf = io.StringIO(), io.StringIO()
    rc = hl_cli.main(
        [
            "check",
            "--operation", "run",
            "--config", str(cfg_path),
            "--output", str(check_out_dir),
            "--loss-impl", "examples.m4_custom_extensions:build_contact_loss",
            "--optimizer-impl", "examples.m4_custom_extensions:build_clipped_rmsprop",
        ],
        adapter=_LoadedParamsOnlyAdapter(),
        stdout=out_buf,
        stderr=err_buf,
    )
    assert rc == 0 and err_buf.getvalue() == ""
    cli_chk = json.loads(out_buf.getvalue())
    assert not check_out_dir.exists()
    assert set(tmp_path.iterdir()) == before_entries
    assert cli_chk["payload"]["resolved_config"]["config_digest"] == py_chk.payload["resolved_config"]["config_digest"]
    assert cli_chk["payload"]["eval_protocol_digest"] == py_chk.payload["eval_protocol_digest"]

    # 2. score Python vs CLI parity (no job dir created)
    py_sc = score(
        Request(
            operation="score",
            inputs={
                "config_path": str(cfg_path),
                "candidate": {"var_seqs": {"binder": "AAAA"}},
                "loss_impl": "examples.m4_custom_extensions:build_contact_loss",
            },
        ),
        adapter=_LoadedParamsOnlyAdapter(),
    )
    out_sc, err_sc = io.StringIO(), io.StringIO()
    rc_sc = hl_cli.main(
        [
            "score",
            "--config", str(cfg_path),
            "--var-seq", "binder=AAAA",
            "--loss-impl", "examples.m4_custom_extensions:build_contact_loss",
        ],
        adapter=_LoadedParamsOnlyAdapter(),
        stdout=out_sc,
        stderr=err_sc,
    )
    assert rc_sc == 0 and err_sc.getvalue() == ""
    cli_sc = json.loads(out_sc.getvalue())
    assert cli_sc["payload"]["eval_score"] == pytest.approx(py_sc.payload["eval_score"], abs=1e-7)
    assert cli_sc["payload"]["seq_digest"] == py_sc.payload["seq_digest"]
    assert cli_sc["run_id"] is None and cli_sc["run_status"] is None

    # 3. run Python vs CLI parity + status + export
    py_run_dir = tmp_path / "py_run"
    cli_run_dir = tmp_path / "cli_run"
    py_r = execute(
        Request(
            operation="run",
            inputs={
                "config_path": str(cfg_path),
                "output_dir": str(py_run_dir),
                "loss_impl": "examples.m4_custom_extensions:build_contact_loss",
                "optimizer_impl": "examples.m4_custom_extensions:build_clipped_rmsprop",
            },
        ),
        adapter=_LoadedParamsOnlyAdapter(),
    )
    out_r, err_r = io.StringIO(), io.StringIO()
    rc_r = hl_cli.main(
        [
            "run",
            "--config", str(cfg_path),
            "--output", str(cli_run_dir),
            "--loss-impl", "examples.m4_custom_extensions:build_contact_loss",
            "--optimizer-impl", "examples.m4_custom_extensions:build_clipped_rmsprop",
        ],
        adapter=_LoadedParamsOnlyAdapter(),
        stdout=out_r,
        stderr=err_r,
    )
    assert rc_r == 0 and err_r.getvalue() == ""
    cli_r = json.loads(out_r.getvalue())
    assert cli_r["run_status"] == py_r.run_status.value == "COMPLETED"
    assert cli_r["payload"]["final"]["candidate_eval"]["candidate"]["seq_digest"] == py_r.payload["final"]["candidate_eval"]["candidate"]["seq_digest"]
    assert cli_r["payload"]["best"]["candidate_eval"]["eval_score"] == pytest.approx(
        py_r.payload["best"]["candidate_eval"]["eval_score"], abs=1e-7
    )

    # 4. CLI error contracts: duplicate option, symmetric --set parent/child conflict, READ beats CONFIG
    for bad_argv, expected_rc, expected_code in [
        (["status", "--run-dir", str(cli_run_dir), "--run-dir", str(py_run_dir)], 2, "USAGE"),
        (["run", "--config", str(cfg_path), "--output", str(tmp_path / "x1"), "--set", "run.root_seed=1", "--set", "run.root_seed=2"], 2, "USAGE"),
        (["run", "--config", str(cfg_path), "--output", str(tmp_path / "x2"), "--set", "run=null", "--set", "run.root_seed=1"], 2, "USAGE"),
        (["run", "--config", str(cfg_path), "--output", str(tmp_path / "x3"), "--set", "run.root_seed=1", "--set", "run=null"], 2, "USAGE"),
        (["run", "--config", str(tmp_path / "missing.toml"), "--output", str(tmp_path / "x4"), "--set", "z_unknown=1"], 3, "READ"),
        (["export", "--run-dir", str(tmp_path / "no_run"), "--output", str(tmp_path / "x5"), "--format", "xml"], 3, "READ"),
        (["export", "--run-dir", str(cli_run_dir), "--output", str(tmp_path / "x6"), "--format", "xml"], 2, "CONFIG"),
    ]:
        ob, eb = io.StringIO(), io.StringIO()
        code = hl_cli.main(bad_argv, stdout=ob, stderr=eb)
        assert code == expected_rc, f"argv={bad_argv} got rc={code}, stderr={eb.getvalue()}"
        assert ob.getvalue() == ""
        parsed_err = json.loads(eb.getvalue())
        assert parsed_err["payload"] is None
        assert parsed_err["error"]["code"] == expected_code


# ---------------------------------------------------------------------------
# Artifact Integrity, Control Precedence & fp64_unit x64 Context Regression Tests
# ---------------------------------------------------------------------------

def _tree_sha_map(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for f in sorted(root.rglob("*")):
        if f.is_file():
            out[f.relative_to(root).as_posix()] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


def _resign_manifest(run_dir: Path, mutator: Any) -> None:
    cur_p = run_dir / "current.json"
    cur = json.loads(cur_p.read_text(encoding="utf-8"))
    man_p = run_dir / cur["manifest_relpath"]
    man = json.loads(man_p.read_text(encoding="utf-8"))
    mutator(man)
    raw = (json.dumps(man, indent=2, sort_keys=True) + "\n").encode("utf-8")
    man_p.write_bytes(raw)
    cur["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    cur_p.write_text(json.dumps(cur, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_item22_status_and_check_status_reject_missing_final_artifact(tmp_path: Path) -> None:
    """Deleting final distogram NPZ must make status() and check(status) reject INTEGRITY (never exportable=True)."""
    import shutil

    cfg = _make_base_config(steps=2)
    run_dir = tmp_path / "run_ok"
    r = run(
        Request(operation="run", inputs={"output_dir": str(run_dir)}, config=cfg),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert r.run_status == RunStatus.COMPLETED
    st_ok = status(Request(operation="status", inputs={"run_dir": str(run_dir)}))
    assert st_ok.payload["exportable"] is True
    chk_ok = check(Request(operation="check", inputs={"target_operation": "status", "run_dir": str(run_dir)}))
    assert chk_ok.payload["ok"] is True

    damaged = tmp_path / "run_damaged"
    shutil.copytree(run_dir, damaged)
    final_drefs = st_ok.payload["final"]["candidate_eval"]["distogram_refs"]
    rel = next(iter(final_drefs.values()))["relpath"]
    (damaged / rel).unlink()
    before_hashes = _tree_sha_map(damaged)

    with pytest.raises(HallucinationLabError) as exc_st:
        status(Request(operation="status", inputs={"run_dir": str(damaged)}))
    assert exc_st.value.diagnostic.code == ErrorCode.INTEGRITY
    assert _tree_sha_map(damaged) == before_hashes

    with pytest.raises(HallucinationLabError) as exc_chk:
        check(Request(operation="check", inputs={"target_operation": "status", "run_dir": str(damaged)}))
    assert exc_chk.value.diagnostic.code == ErrorCode.INTEGRITY
    assert _tree_sha_map(damaged) == before_hashes


def test_item23_post_terminal_and_post_checkpoint_control_write_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single terminal consistency and committed checkpoint DONE preservation."""
    from hallucination_lab.storage import JobStore

    orig_write_ctrl = JobStore.write_control_requests_unlocked

    # Part A: completed run where control/requests.json refresh fails AFTER COMPLETED manifest is published
    def _fail_after_terminal(self: JobStore, requests_list: Any) -> str:
        if getattr(self, "_terminal_committed", False):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.DESTINATION,
                    phase="storage.write",
                    field="control.requests",
                    impact="Simulated read-only control/ directory after terminal commit.",
                    message="Simulated PermissionError on control/requests.json.",
                )
            )
        return orig_write_ctrl(self, requests_list)

    monkeypatch.setattr(JobStore, "write_control_requests_unlocked", _fail_after_terminal)

    cfg = _make_base_config(steps=2)
    run_a = tmp_path / "post_term_completed"
    with pytest.raises(HallucinationLabError) as exc_a:
        run(
            Request(operation="run", inputs={"output_dir": str(run_a)}, config=cfg),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(),
        )
    assert exc_a.value.diagnostic.code == ErrorCode.DESTINATION
    assert exc_a.value.receipt is not None
    assert exc_a.value.receipt.request_status == RequestStatus.FAILED
    assert exc_a.value.receipt.run_status == RunStatus.COMPLETED
    st_a = status(Request(operation="status", inputs={"run_dir": str(run_a)}))
    assert st_a.run_status == RunStatus.COMPLETED
    assert st_a.payload["exportable"] is True
    term_manifests_a = [
        p for p in sorted((run_a / "revisions").glob("manifest_r*.json"))
        if json.loads(p.read_text(encoding="utf-8")).get("is_terminal")
    ]
    assert len(term_manifests_a) == 1

    # Part B: zero-commit early STOPPED run where control/requests.json refresh fails AFTER STOPPED publish
    run_b = tmp_path / "post_term_zero_stop"

    def _queue_stop_on_start(_rid: str, rdir: Path) -> None:
        stop(Request(operation="stop", inputs={"run_dir": str(rdir)}))

    with pytest.raises(HallucinationLabError) as exc_b:
        run(
            Request(operation="run", inputs={"output_dir": str(run_b)}, config=cfg),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(),
            on_run_started=_queue_stop_on_start,
        )
    assert exc_b.value.diagnostic.code == ErrorCode.DESTINATION
    assert exc_b.value.receipt is not None
    assert exc_b.value.receipt.request_status == RequestStatus.FAILED
    assert exc_b.value.receipt.run_status == RunStatus.STOPPED
    st_b = status(Request(operation="status", inputs={"run_dir": str(run_b)}))
    assert st_b.run_status == RunStatus.STOPPED
    assert st_b.payload["num_commits"] == 0
    term_manifests_b = [
        p for p in sorted((run_b / "revisions").glob("manifest_r*.json"))
        if json.loads(p.read_text(encoding="utf-8")).get("is_terminal")
    ]
    assert len(term_manifests_b) == 1

    # Part C (#23 addendum): checkpoint DONE published to manifest, then control/requests.json write fails ->
    # abnormal FAILED terminal must preserve the committed DONE checkpoint & confirmed snapshot!
    def _fail_on_checkpoint_ctrl_write(self: JobStore, requests_list: Any) -> str:
        if any(r.get("kind") == "checkpoint" and r.get("status") == "DONE" for r in requests_list):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.DESTINATION,
                    phase="storage.write",
                    field="control.requests",
                    impact="Simulated control refresh failure right after checkpoint publish.",
                    message="Simulated PermissionError after checkpoint manifest publish.",
                )
            )
        return orig_write_ctrl(self, requests_list)

    monkeypatch.setattr(JobStore, "write_control_requests_unlocked", _fail_on_checkpoint_ctrl_write)

    run_c = tmp_path / "post_cp_ctrl_fail"
    cp_req_id_holder: list[str] = []

    def _queue_cp_on_start(_rid: str, rdir: Path) -> None:
        cp_rec = checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir)}))
        cp_req_id_holder.append(cp_rec.payload["control_request_id"])

    with pytest.raises(HallucinationLabError) as exc_c:
        run(
            Request(operation="run", inputs={"output_dir": str(run_c)}, config=cfg),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(),
            on_run_started=_queue_cp_on_start,
        )
    assert exc_c.value.diagnostic.code == ErrorCode.DESTINATION
    assert exc_c.value.receipt is not None
    assert exc_c.value.receipt.run_status == RunStatus.FAILED
    st_c = status(Request(operation="status", inputs={"run_dir": str(run_c)}))
    assert st_c.run_status == RunStatus.FAILED
    assert len(st_c.payload["snapshots"]) >= 1
    snap_id = st_c.payload["snapshots"][0]["snapshot_id"]
    reqs_by_id = {r["request_id"]: r for r in st_c.payload["control_requests"]}
    assert reqs_by_id[cp_req_id_holder[0]]["status"] == "DONE"
    assert reqs_by_id[cp_req_id_holder[0]]["snapshot_id"] == snap_id


def test_item24_export_rejects_swapped_role_distogram_and_forged_best_ranking(tmp_path: Path) -> None:
    """export & status reject re-signed manifests with swapped role distograms or invalid best ranking."""
    import shutil

    cfg = _make_base_config(steps=4)
    cfg["schedule"]["learning_rate"] = 5.0
    base_run = tmp_path / "base_run"
    r = run(
        Request(operation="run", inputs={"output_dir": str(base_run)}, config=cfg),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert r.run_status == RunStatus.COMPLETED
    cur = json.loads((base_run / "current.json").read_text(encoding="utf-8"))
    man = json.loads((base_run / cur["manifest_relpath"]).read_text(encoding="utf-8"))
    commits = [
        json.loads((base_run / c["relpath"]).read_text(encoding="utf-8"))
        for c in man["artifacts"]["commits"]
    ]
    final_cseq = man["final_result"]["commit_seq"]
    best_cseq = man["best_result"]["commit_seq"]
    best_score = man["best_result"]["candidate_eval"]["eval_score"]

    alt_commit = next((c for c in commits if c["commit_seq"] != final_cseq), commits[0])
    assert alt_commit["commit_seq"] != final_cseq

    # Negative A: mutate final_result.candidate_eval.distogram_refs to another valid indexed commit's distogram
    swap_run = tmp_path / "swap_dref"
    shutil.copytree(base_run, swap_run)
    alt_drefs = copy.deepcopy(alt_commit["distogram_refs"])
    if alt_drefs == man["final_result"]["candidate_eval"]["distogram_refs"]:
        first_sid = next(iter(alt_drefs))
        alt_drefs[first_sid]["topology_digest"] = "0" * 64
    _resign_manifest(
        swap_run,
        lambda m: m["final_result"]["candidate_eval"].__setitem__("distogram_refs", alt_drefs),
    )
    swap_before = _tree_sha_map(swap_run)
    swap_out = tmp_path / "swap_out"
    with pytest.raises(HallucinationLabError) as exc_swap:
        export(Request(operation="export", inputs={"run_dir": str(swap_run), "output_dir": str(swap_out)}))
    assert exc_swap.value.diagnostic.code == ErrorCode.INTEGRITY
    assert not swap_out.exists()
    assert _tree_sha_map(swap_run) == swap_before
    with pytest.raises(HallucinationLabError) as exc_swap_st:
        status(Request(operation="status", inputs={"run_dir": str(swap_run)}))
    assert exc_swap_st.value.diagnostic.code == ErrorCode.INTEGRITY

    # Negative B: forge best_result to another commit with strictly worse score (or later tie commit)
    worse_commit = next(
        (c for c in commits if c["commit_seq"] != best_cseq and (c["eval_score"] > best_score or c["commit_seq"] > best_cseq)),
        None,
    )
    assert worse_commit is not None
    bad_best_run = tmp_path / "bad_best_run"
    shutil.copytree(base_run, bad_best_run)

    def _forge_best(m: dict[str, Any]) -> None:
        m["best_result"]["commit_seq"] = worse_commit["commit_seq"]
        m["best_result"]["candidate_eval"] = copy.deepcopy(worse_commit)

    _resign_manifest(bad_best_run, _forge_best)
    bb_before = _tree_sha_map(bad_best_run)
    bb_out = tmp_path / "bb_out"
    with pytest.raises(HallucinationLabError) as exc_bb:
        export(Request(operation="export", inputs={"run_dir": str(bad_best_run), "output_dir": str(bb_out)}))
    assert exc_bb.value.diagnostic.code == ErrorCode.INTEGRITY
    assert not bb_out.exists()
    assert _tree_sha_map(bad_best_run) == bb_before


def test_item25_resume_rejects_missing_or_swapped_parent_opt_step_before_destination(tmp_path: Path) -> None:
    """Missing or SHA-mismatched parent opt_steps reject INTEGRITY before output_dir check."""
    import shutil

    cfg = _make_base_config(steps=3)
    parent_dir = tmp_path / "parent_ok"
    cp_queued = {"done": False}
    rdir_box: list[Path] = []

    def _on_start(_rid: str, rdir: Path) -> None:
        rdir_box.append(rdir)

    def _on_fwd(call_n: int) -> None:
        if call_n == 3 and not cp_queued["done"] and rdir_box:
            cp_queued["done"] = True
            checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir_box[0])}))

    r = run(
        Request(operation="run", inputs={"output_dir": str(parent_dir)}, config=cfg),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(on_forward_call=_on_fwd),
        on_run_started=_on_start,
    )
    assert r.run_status == RunStatus.COMPLETED
    snaps = [s for s in r.payload["snapshots"] if int(s["step_index"]) >= 1]
    assert snaps, f"Expected snapshot with step_index >= 1, got {r.payload['snapshots']}"
    snap_id = snaps[0]["snapshot_id"]

    existing_out = tmp_path / "existing_child"
    existing_out.mkdir()

    parent_cur = json.loads((parent_dir / "current.json").read_text(encoding="utf-8"))
    parent_man = json.loads((parent_dir / parent_cur["manifest_relpath"]).read_text(encoding="utf-8"))
    opt0_rel = next(
        e["relpath"] for e in parent_man["artifacts"]["opt_steps"] if int(e["source_step"]) == 0
    )

    # Negative A: delete parent opt_step 0 -> INTEGRITY must beat DESTINATION
    del_parent = tmp_path / "parent_del_opt"
    shutil.copytree(parent_dir, del_parent)
    opt0 = del_parent / opt0_rel
    assert opt0.is_file()
    opt0.unlink()
    del_hashes = _tree_sha_map(del_parent)
    with pytest.raises(HallucinationLabError) as exc_del:
        resume(
            Request(
                operation="resume",
                inputs={
                    "run_dir": str(del_parent),
                    "snapshot_id": snap_id,
                    "output_dir": str(existing_out),
                },
            ),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(),
        )
    assert exc_del.value.diagnostic.code == ErrorCode.INTEGRITY
    assert _tree_sha_map(del_parent) == del_hashes

    # Negative B: replace parent opt_steps/step_000000.json with another valid JSON (same source_step, wrong SHA)
    swap_parent = tmp_path / "parent_swap_opt"
    shutil.copytree(parent_dir, swap_parent)
    opt0_sw = swap_parent / opt0_rel
    orig_obj = json.loads(opt0_sw.read_text(encoding="utf-8"))
    orig_obj["tampered_note"] = "forged_but_valid_json"
    opt0_sw.write_text(json.dumps(orig_obj, indent=2) + "\n", encoding="utf-8")
    swap_hashes = _tree_sha_map(swap_parent)
    with pytest.raises(HallucinationLabError) as exc_sw:
        resume(
            Request(
                operation="resume",
                inputs={
                    "run_dir": str(swap_parent),
                    "snapshot_id": snap_id,
                    "output_dir": str(existing_out),
                },
            ),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(),
        )
    assert exc_sw.value.diagnostic.code == ErrorCode.INTEGRITY
    assert _tree_sha_map(swap_parent) == swap_hashes


def test_item26_check_score_matches_score_required_candidate_and_error_order(tmp_path: Path) -> None:
    """check(score) and score() enforce identical required candidate & error ordering with 0 forwards in check."""
    cfg = _make_base_config(steps=1)

    probe = _LoadedParamsOnlyAdapter()
    chk_ok = check(
        Request(
            operation="check",
            inputs={"target_operation": "score", "candidate": {"var_seqs": {"binder": "ACDE"}}},
            config=cfg,
        ),
        extensions=_example_extensions(),
        adapter=probe,
    )
    assert chk_ok.payload["ok"] is True
    assert probe._call_count == 0

    with pytest.raises(HallucinationLabError) as exc_sc_a:
        score(Request(operation="score", config=cfg), extensions=_example_extensions(), adapter=_LoadedParamsOnlyAdapter())
    with pytest.raises(HallucinationLabError) as exc_chk_a:
        check(
            Request(operation="check", inputs={"target_operation": "score"}, config=cfg),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(),
        )
    assert exc_sc_a.value.diagnostic.code == exc_chk_a.value.diagnostic.code == ErrorCode.USAGE
    assert exc_sc_a.value.diagnostic.phase == exc_chk_a.value.diagnostic.phase
    assert exc_sc_a.value.diagnostic.field == exc_chk_a.value.diagnostic.field == "inputs.candidate"

    with pytest.raises(HallucinationLabError) as exc_sc_b:
        score(Request(operation="score", config=cfg), adapter=_LoadedParamsOnlyAdapter())
    with pytest.raises(HallucinationLabError) as exc_chk_b:
        check(
            Request(operation="check", inputs={"target_operation": "score"}, config=cfg),
            adapter=_LoadedParamsOnlyAdapter(),
        )
    assert exc_sc_b.value.diagnostic.code == exc_chk_b.value.diagnostic.code == ErrorCode.USAGE
    assert exc_sc_b.value.diagnostic.phase == exc_chk_b.value.diagnostic.phase
    assert exc_sc_b.value.diagnostic.field == exc_chk_b.value.diagnostic.field == "inputs.candidate"

    fixed_cfg = _make_base_config(steps=1)
    fixed_cfg["problem"]["design_vars"] = {}
    fixed_cfg["problem"]["states"][0]["chains"] = [{"kind": "protein", "chain_id": "A", "sequence": "ACDEF"}]
    fixed_cfg["problem"]["states"][0]["design_bindings"] = []
    probe_fixed = _LoadedParamsOnlyAdapter()
    chk_fix = check(
        Request(operation="check", inputs={"target_operation": "score"}, config=fixed_cfg),
        extensions=_example_extensions(),
        adapter=probe_fixed,
    )
    assert chk_fix.payload["ok"] is True
    assert probe_fixed._call_count == 0
    sc_fix = score(
        Request(operation="score", config=fixed_cfg),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert sc_fix.request_status == RequestStatus.DONE
    assert np.isfinite(sc_fix.payload["eval_score"])


def test_item27_internal_programming_error_not_wrapped_as_integrity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NameError inside _reconstruct_resolved_config_from_doc surfaces as INTERNAL, never INTEGRITY."""
    from hallucination_lab import api as hl_api

    with pytest.raises(HallucinationLabError) as exc_corrupt:
        hl_api._reconstruct_resolved_config_from_doc({"effective": {"precision": {"param_dtype": "bad"}}})
    assert exc_corrupt.value.diagnostic.code == ErrorCode.INTEGRITY

    def _boom_precision(**_kwargs: Any) -> Any:
        raise NameError("simulated missing import PrecisionPolicy")

    monkeypatch.setattr(hl_api, "PrecisionPolicy", _boom_precision)
    valid_doc = {
        "version": 1,
        "config_digest": "a" * 64,
        "raw": {},
        "sources": {},
        "effective": {"precision": {"param_dtype": "float32"}},
    }
    with pytest.raises(NameError):
        hl_api._reconstruct_resolved_config_from_doc(valid_doc)

    cfg = _make_base_config(steps=2)
    monkeypatch.undo()
    parent_dir = tmp_path / "p_item27"
    r = run(
        Request(operation="run", inputs={"output_dir": str(parent_dir)}, config=cfg),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(),
        on_run_started=lambda _rid, rdir: checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir)})),
    )
    snap_id = r.payload["snapshots"][0]["snapshot_id"]
    monkeypatch.setattr(hl_api, "PrecisionPolicy", _boom_precision)
    with pytest.raises(HallucinationLabError) as exc_pub:
        resume(
            Request(
                operation="resume",
                inputs={"run_dir": str(parent_dir), "snapshot_id": snap_id, "output_dir": str(tmp_path / "c_item27")},
            ),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(),
        )
    assert exc_pub.value.diagnostic.code == ErrorCode.INTERNAL
    assert exc_pub.value.diagnostic.exit_code == 1
    assert isinstance(exc_pub.value.__cause__, NameError)


def test_fp64_unit_runs_and_resumes_without_env_x64_in_fresh_subprocess(tmp_path: Path) -> None:
    """Explicit float64 PrecisionPolicy works cleanly without JAX_ENABLE_X64 env var and restores x64 flag."""
    script = f"""
import os, sys
from pathlib import Path
sys.path.insert(0, {str(REPO_ROOT / "src")!r})
sys.path.insert(0, {str(REPO_ROOT)!r})
import jax
assert not jax.config.jax_enable_x64, "Expected x64 initially False"
import hallucination_lab as hl
from hallucination_lab import Request, RunStatus
from hallucination_lab.contracts import PrecisionPolicy
from tests.unit.test_m4_reports_runtime_api_cli import _LoadedParamsOnlyAdapter, _example_extensions, _make_base_config

fp64 = PrecisionPolicy.fp64_unit()
cfg = _make_base_config(steps=3, param_dtype="float64")
cfg["precision"] = {{
    "param_dtype": fp64.param_dtype,
    "model_weights_storage_dtype": fp64.model_weights_storage_dtype,
    "model_compute_dtype": fp64.model_compute_dtype,
    "output_dtype": fp64.output_dtype,
    "loss_dtype": fp64.loss_dtype,
    "matmul_precision": fp64.matmul_precision,
    "flash_attention_implementation": fp64.flash_attention_implementation,
    "use_glu_kernel": fp64.use_glu_kernel,
    "index_dtype": fp64.index_dtype,
    "mask_dtype": fp64.mask_dtype,
}}
parent_dir = Path({str(tmp_path / "fp64_parent")!r})
child_dir = Path({str(tmp_path / "fp64_child")!r})
r = hl.run(
    Request(operation="run", inputs={{"output_dir": str(parent_dir)}}, config=cfg),
    extensions=_example_extensions(),
    adapter=_LoadedParamsOnlyAdapter(precision_policy=fp64),
    on_run_started=lambda _rid, rdir: hl.checkpoint(Request(operation="checkpoint", inputs={{"run_dir": str(rdir)}})),
)
assert r.run_status == RunStatus.COMPLETED
assert not jax.config.jax_enable_x64, "x64 must be restored to False after run()"
snap_id = r.payload["snapshots"][0]["snapshot_id"]
res = hl.resume(
    Request(operation="resume", inputs={{"run_dir": str(parent_dir), "snapshot_id": snap_id, "output_dir": str(child_dir)}}),
    extensions=_example_extensions(),
    adapter=_LoadedParamsOnlyAdapter(precision_policy=fp64),
)
assert res.run_status == RunStatus.COMPLETED
assert not jax.config.jax_enable_x64, "x64 must be restored to False after resume()"
assert abs(res.payload["final"]["candidate_eval"]["eval_score"] - r.payload["final"]["candidate_eval"]["eval_score"]) < 1e-12
print("FP64_SUBPROCESS_OK")
"""
    env = {k: v for k, v in os.environ.items() if k != "JAX_ENABLE_X64"}
    env["JAX_PLATFORMS"] = "cpu"
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"fp64 subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "FP64_SUBPROCESS_OK" in proc.stdout
