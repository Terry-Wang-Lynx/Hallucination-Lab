"""Unit tests for PR2 M5 single-GPU resident batch runtime, isolation, identity, failure/resume, bindings, and guards."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, Mapping

import jax.numpy as jnp
import pytest

import hallucination_lab as hl
from hallucination_lab import _batch as hl_batch
from hallucination_lab import api
from hallucination_lab import cli as hl_cli
from hallucination_lab.contracts import (
    DiffDeclaration,
    ERROR_EXIT_CODES,
    ErrorCode,
    ExtensionBindings,
    ExtensionRef,
    HallucinationLabError,
    LossMetadata,
    LossOutput,
    PrecisionPolicy,
    Request,
    RequestStatus,
    RunStatus,
    SCHEMA_VERSION,
)
from hallucination_lab.core.resident_runtime import ResidentRuntime
from tests.m4_fixtures.adapter import LoadedParamsShapedCpuAdapter as _LoadedParamsOnlyAdapter
from tests.m4_fixtures.configs import make_compact_single_state_config


class _SimpleTargetLoss:
    def __init__(self, target_bin: int = 10, scale: float = 1.0) -> None:
        self._target_bin = int(target_bin)
        self._scale = float(scale)
        self.metadata = LossMetadata(
            loss_id="m5.test_target_loss",
            loss_version="1.0.0",
            params={"target_bin": self._target_bin, "scale": self._scale},
            term_descriptions={"bin_loss": "Mean squared logit at target_bin"},
            comparability_scope="m5.test_target_loss.v1",
            direction="minimize",
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )

    def compute(self, loss_input: Any) -> LossOutput:
        s0 = next(iter(loss_input.states.values()))
        val = (jnp.mean(s0.distogram.logits[..., self._target_bin] ** 2) * self._scale).astype(jnp.float32)
        return LossOutput(total_loss=val, terms={"bin_loss": val}, metadata=self.metadata)


class _FailOnceLoss(_SimpleTargetLoss):
    def __init__(self, fail_on_calls: set[int]) -> None:
        super().__init__(target_bin=10, scale=1.0)
        self._fail_on_calls = set(fail_on_calls)
        self.calls = 0

    def compute(self, loss_input: Any) -> LossOutput:
        self.calls += 1
        if self.calls in self._fail_on_calls:
            raise RuntimeError(f"Injected failure on call {self.calls}")
        return super().compute(loss_input)


def _make_task_cfg(
    *,
    seed: int = 11,
    steps: int = 2,
    lr: float = 0.2,
    seq: str = "ACDEFGH",
    target_bin: int = 10,
    scale: float = 1.0,
) -> dict[str, Any]:
    cfg = make_compact_single_state_config(
        total_steps=steps,
        root_seed=seed,
        eval_seed=seed,
        precision_preset="fp32_verification",
        optimizer_id="hallucination_lab.sgd",
        optimizer_params={"learning_rate": lr},
    )
    st0 = cfg["problem"]["states"][0]
    ch0 = st0["chains"][0]
    ch0["sequence"] = seq
    ch0.pop("fixed_residues", None)
    st0.pop("fixed_residues", None)
    cfg["loss"] = {
        "id": "m5.test_target_loss",
        "version": "1.0.0",
        "direction": "minimize",
        "comparability_scope": "m5.test_target_loss.v1",
        "params": {"target_bin": target_bin, "scale": scale},
    }
    return cfg


def _write_toml_from_dict(path: Path, cfg: Mapping[str, Any]) -> Path:
    def _fmt(v: Any) -> str:
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, int):
            return str(v)
        if isinstance(v, float):
            return repr(v)
        if isinstance(v, str):
            return json.dumps(v)
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(_fmt(x) for x in v) + "]"
        if isinstance(v, Mapping):
            inner = ", ".join(f"{json.dumps(str(k))} = {_fmt(val)}" for k, val in v.items())
            return "{ " + inner + " }"
        raise TypeError(f"Unsupported TOML value: {type(v)}")

    lines: list[str] = []
    for k, v in cfg.items():
        if not isinstance(v, Mapping) and not (isinstance(v, list) and v and isinstance(v[0], Mapping)):
            lines.append(f"{k} = {_fmt(v)}")

    def _emit_table(prefix: str, tbl: Mapping[str, Any]) -> None:
        scalars, subtables, array_tables = [], [], []
        for k, v in tbl.items():
            if isinstance(v, Mapping):
                subtables.append((k, v))
            elif isinstance(v, list) and v and all(isinstance(x, Mapping) for x in v):
                array_tables.append((k, v))
            else:
                scalars.append((k, v))
        lines.append(f"\n[{prefix}]")
        for k, v in scalars:
            lines.append(f"{k} = {_fmt(v)}")
        for k, v in subtables:
            _emit_table(f"{prefix}.{k}", v)
        for k, arr in array_tables:
            for elem in arr:
                _emit_array_table(f"{prefix}.{k}", elem)

    def _emit_array_table(prefix: str, tbl: Mapping[str, Any]) -> None:
        scalars, subtables, array_tables = [], [], []
        for k, v in tbl.items():
            if isinstance(v, Mapping):
                subtables.append((k, v))
            elif isinstance(v, list) and v and all(isinstance(x, Mapping) for x in v):
                array_tables.append((k, v))
            else:
                scalars.append((k, v))
        lines.append(f"\n[[{prefix}]]")
        for k, v in scalars:
            lines.append(f"{k} = {_fmt(v)}")
        for k, v in subtables:
            _emit_table(f"{prefix}.{k}", v)
        for k, arr in array_tables:
            for elem in arr:
                _emit_array_table(f"{prefix}.{k}", elem)

    for k, v in cfg.items():
        if isinstance(v, Mapping):
            _emit_table(k, v)
        elif isinstance(v, list) and v and all(isinstance(x, Mapping) for x in v):
            for elem in v:
                _emit_array_table(k, elem)

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _build_simple_target_loss(*, target_bin: int = 10, scale: float = 1.0) -> _SimpleTargetLoss:
    return _SimpleTargetLoss(target_bin=target_bin, scale=scale)


def _make_mock_adapter() -> _LoadedParamsOnlyAdapter:
    return _LoadedParamsOnlyAdapter(precision_policy=PrecisionPolicy.fp32_verification())


# ---------------------------------------------------------------------------
# 1. Isolation, Numerical Parity, Reorder, Insertion, A-B-A, and Variant Change
# ---------------------------------------------------------------------------

def test_m5_batch_isolation_parity_reorder_insert_aba_and_variants(tmp_path: Path) -> None:
    loss_a = _SimpleTargetLoss(target_bin=10, scale=1.0)
    loss_b = _SimpleTargetLoss(target_bin=12, scale=1.5)
    loss_c = _SimpleTargetLoss(target_bin=8, scale=0.7)

    cfg_a = _make_task_cfg(seed=101, steps=2, lr=0.2, seq="ACDEFGH", target_bin=10, scale=1.0)
    cfg_b = _make_task_cfg(seed=202, steps=2, lr=0.3, seq="AHIKLMN", target_bin=12, scale=1.5)
    cfg_c = _make_task_cfg(seed=303, steps=2, lr=0.1, seq="AQRSTVW", target_bin=8, scale=0.7)

    api.run(
        Request(operation="run", inputs={"output_dir": str(tmp_path / "ind_a")}, config=cfg_a),
        extensions=ExtensionBindings(opt_loss=loss_a, eval_loss=loss_a),
        adapter=_make_mock_adapter(),
    )
    api.run(
        Request(operation="run", inputs={"output_dir": str(tmp_path / "ind_b")}, config=cfg_b),
        extensions=ExtensionBindings(opt_loss=loss_b, eval_loss=loss_b),
        adapter=_make_mock_adapter(),
    )
    insp_a = hl_batch._inspect_existing_run_dir(tmp_path / "ind_a")
    insp_b = hl_batch._inspect_existing_run_dir(tmp_path / "ind_b")
    ref_a = (insp_a["best"], insp_a["final"])
    ref_b = (insp_b["best"], insp_b["final"])

    def _run_queue(name: str, tasks: list[dict[str, Any]], t_exts: dict[str, ExtensionBindings]) -> dict[str, Any]:
        rec = hl.batch(
            Request(
                operation="batch",
                inputs={"output_dir": str(tmp_path / name)},
                config={"version": SCHEMA_VERSION, "tasks": tasks},
            ),
            task_extensions=t_exts,
            adapter=_make_mock_adapter(),
        )
        assert rec.request_status == RequestStatus.DONE
        assert rec.run_status == RunStatus.COMPLETED
        return {t["task_id"]: (t["best"], t["final"]) for t in rec.payload["tasks"]}

    out_aba = _run_queue(
        "q_aba",
        [
            {"task_id": "a1", "config": cfg_a},
            {"task_id": "b1", "config": cfg_b},
            {"task_id": "a2", "config": cfg_a},
        ],
        {
            "a1": ExtensionBindings(opt_loss=loss_a, eval_loss=loss_a),
            "b1": ExtensionBindings(opt_loss=loss_b, eval_loss=loss_b),
            "a2": ExtensionBindings(opt_loss=loss_a, eval_loss=loss_a),
        },
    )
    assert out_aba["a1"] == ref_a
    assert out_aba["b1"] == ref_b
    assert out_aba["a2"] == ref_a

    out_ba = _run_queue(
        "q_ba",
        [
            {"task_id": "b1", "config": cfg_b},
            {"task_id": "c_mid", "config": cfg_c},
            {"task_id": "a1", "config": cfg_a},
        ],
        {
            "b1": ExtensionBindings(opt_loss=loss_b, eval_loss=loss_b),
            "c_mid": ExtensionBindings(opt_loss=loss_c, eval_loss=loss_c),
            "a1": ExtensionBindings(opt_loss=loss_a, eval_loss=loss_a),
        },
    )
    assert out_ba["a1"] == ref_a
    assert out_ba["b1"] == ref_b

    cfg_a_var = _make_task_cfg(seed=101, steps=2, lr=0.2, seq="WWDEFGH", target_bin=10, scale=1.0)
    out_var = _run_queue(
        "q_var",
        [
            {"task_id": "a_base", "config": cfg_a},
            {"task_id": "a_mut", "config": cfg_a_var},
            {"task_id": "a_base2", "config": cfg_a},
        ],
        {
            "a_base": ExtensionBindings(opt_loss=loss_a, eval_loss=loss_a),
            "a_mut": ExtensionBindings(opt_loss=loss_a, eval_loss=loss_a),
            "a_base2": ExtensionBindings(opt_loss=loss_a, eval_loss=loss_a),
        },
    )
    assert out_var["a_base"] == ref_a
    assert out_var["a_base2"] == ref_a
    assert out_var["a_mut"] != ref_a


# ---------------------------------------------------------------------------
# 2. Failure Isolation, Pre-Directory Failure, Bounded Retry & Honest Throughput
# ---------------------------------------------------------------------------

def test_m5_batch_failure_isolation_pre_dir_failure_and_bounded_retry(tmp_path: Path) -> None:
    loss_ok = _SimpleTargetLoss(target_bin=10, scale=1.0)
    loss_flaky = _FailOnceLoss(fail_on_calls={1})

    # Part A: In-run failure + no auto-retry + honest resume throughput + explicit retry succeeds
    batch_dir = tmp_path / "batch_fail"
    spec = {
        "version": SCHEMA_VERSION,
        "batch": {"continue_on_error": True, "resume_mode": "auto", "retry_failed": False, "max_retries": 1},
        "tasks": [
            {"task_id": "t_ok_1", "config": _make_task_cfg(seed=1, steps=2)},
            {"task_id": "t_flaky", "config": _make_task_cfg(seed=2, steps=2)},
            {"task_id": "t_ok_2", "config": _make_task_cfg(seed=3, steps=2)},
        ],
    }
    t_exts = {
        "t_ok_1": ExtensionBindings(opt_loss=loss_ok, eval_loss=loss_ok),
        "t_flaky": ExtensionBindings(opt_loss=loss_flaky, eval_loss=loss_flaky),
        "t_ok_2": ExtensionBindings(opt_loss=loss_ok, eval_loss=loss_ok),
    }

    rec1 = hl.batch(
        Request(operation="batch", inputs={"output_dir": str(batch_dir)}, config=spec),
        task_extensions=t_exts,
        adapter=_make_mock_adapter(),
    )
    assert rec1.run_status == RunStatus.FAILED
    assert rec1.payload["batch_status"] == "COMPLETED_WITH_FAILURES"
    assert rec1.payload["counts"]["completed_tasks"] == 2
    assert rec1.payload["counts"]["failed_tasks"] == 1
    assert "throughput_total_completed_tasks_per_hour" not in rec1.payload["timing"]

    rec2 = hl.batch(
        Request(operation="batch", inputs={"output_dir": str(batch_dir), "resume_mode": "auto"}),
        task_extensions=t_exts,
        adapter=_make_mock_adapter(),
    )
    assert rec2.payload["counts"]["skipped_completed_tasks"] == 2
    assert rec2.payload["counts"]["newly_completed_tasks"] == 0
    assert rec2.payload["counts"]["failed_tasks"] == 1
    assert rec2.payload["timing"]["gpu_active_seconds"] == 0.0
    assert rec2.payload["timing"]["throughput_newly_completed_tasks_per_hour"] == 0.0
    by_id2 = {t["task_id"]: t for t in rec2.payload["tasks"]}
    assert len(by_id2["t_flaky"]["attempts"]) == 1

    rec3 = hl.batch(
        Request(
            operation="batch",
            inputs={"output_dir": str(batch_dir), "resume_mode": "auto", "retry_failed": True},
        ),
        task_extensions=t_exts,
        adapter=_make_mock_adapter(),
    )
    assert rec3.run_status == RunStatus.COMPLETED
    assert rec3.payload["counts"]["skipped_completed_tasks"] == 2
    assert rec3.payload["counts"]["newly_completed_tasks"] == 1

    # Part B: Pre-directory failure (missing config_path AND file blocking task_dir.mkdir)
    # Must isolate remaining tasks, NEVER auto-retry on default resume, and enforce max_retries strictly!
    blocker_file = tmp_path / "not_a_directory"
    blocker_file.write_text("blocks mkdir", encoding="utf-8")
    missing_cfg_path = tmp_path / "does_not_exist.toml"

    predir_batch = tmp_path / "batch_predir_fail"
    predir_spec = {
        "version": SCHEMA_VERSION,
        "batch": {"continue_on_error": True, "resume_mode": "auto", "retry_failed": False, "max_retries": 1},
        "tasks": [
            {"task_id": "t_bad_cfg", "config_path": str(missing_cfg_path)},
            {"task_id": "t_bad_mkdir", "config": _make_task_cfg(seed=9, steps=1), "output_dir": str(blocker_file / "sub")},
            {"task_id": "t_good", "config": _make_task_cfg(seed=10, steps=1)},
        ],
    }
    ext_all = ExtensionBindings(opt_loss=loss_ok, eval_loss=loss_ok)

    p1 = hl.batch(
        Request(operation="batch", inputs={"output_dir": str(predir_batch)}, config=predir_spec),
        extensions=ext_all,
        adapter=_make_mock_adapter(),
    )
    assert p1.run_status == RunStatus.FAILED
    assert p1.payload["batch_status"] == "COMPLETED_WITH_FAILURES"
    assert p1.payload["counts"]["completed_tasks"] == 1
    assert p1.payload["counts"]["failed_tasks"] == 2
    p1_by = {t["task_id"]: t for t in p1.payload["tasks"]}
    assert p1_by["t_good"]["status"] == "COMPLETED"
    assert p1_by["t_bad_cfg"]["status"] == "FAILED" and p1_by["t_bad_cfg"]["active_run_dir"] is None
    assert p1_by["t_bad_mkdir"]["status"] == "FAILED" and p1_by["t_bad_mkdir"]["active_run_dir"] is None
    assert len(p1_by["t_bad_cfg"]["attempts"]) == 1
    assert len(p1_by["t_bad_mkdir"]["attempts"]) == 1

    # Two consecutive default resumes -> MUST NOT retry pre-directory failures!
    for _ in range(2):
        p_def = hl.batch(
            Request(operation="batch", inputs={"output_dir": str(predir_batch), "resume_mode": "auto"}),
            extensions=ext_all,
            adapter=_make_mock_adapter(),
        )
        p_def_by = {t["task_id"]: t for t in p_def.payload["tasks"]}
        assert len(p_def_by["t_bad_cfg"]["attempts"]) == 1
        assert len(p_def_by["t_bad_mkdir"]["attempts"]) == 1
        assert p_def.payload["timing"]["gpu_active_seconds"] == 0.0

    # Explicit retry_failed=True with max_retries=1 -> retries ONCE (attempts=2), then stops on subsequent call!
    p_r1 = hl.batch(
        Request(operation="batch", inputs={"output_dir": str(predir_batch), "resume_mode": "auto", "retry_failed": True}),
        extensions=ext_all,
        adapter=_make_mock_adapter(),
    )
    p_r1_by = {t["task_id"]: t for t in p_r1.payload["tasks"]}
    assert len(p_r1_by["t_bad_cfg"]["attempts"]) == 2
    assert len(p_r1_by["t_bad_mkdir"]["attempts"]) == 2

    p_r2 = hl.batch(
        Request(operation="batch", inputs={"output_dir": str(predir_batch), "resume_mode": "auto", "retry_failed": True}),
        extensions=ext_all,
        adapter=_make_mock_adapter(),
    )
    p_r2_by = {t["task_id"]: t for t in p_r2.payload["tasks"]}
    assert len(p_r2_by["t_bad_cfg"]["attempts"]) == 2  # exhausted max_retries=1!
    assert len(p_r2_by["t_bad_mkdir"]["attempts"]) == 2


# ---------------------------------------------------------------------------
# 3. STOPPED Semantics Consistency & Confirmed-Snapshot Resume Parity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("crashed_resume", [False, True])
def test_m5_batch_stopped_semantics_and_resume_with_confirmed_snapshot(tmp_path: Path, crashed_resume: bool) -> None:
    base_cfg = _make_task_cfg(seed=77, steps=4, lr=0.2)

    ref_dir = tmp_path / "ref_full"
    ref_spec = {
        "version": SCHEMA_VERSION,
        "tasks": [
            {"task_id": "t1", "config": _make_task_cfg(seed=71, steps=4, lr=0.2)},
            {"task_id": "t2", "config": base_cfg},
            {"task_id": "t3", "config": _make_task_cfg(seed=73, steps=4, lr=0.2)},
        ],
    }
    ext_ref = ExtensionRef("tests.unit.test_pr2_m5_batch_and_runtime:_build_simple_target_loss")
    ext_all = ExtensionBindings(opt_loss=ext_ref, eval_loss=ext_ref)
    ref_rec = hl.batch(
        Request(operation="batch", inputs={"output_dir": str(ref_dir)}, config=ref_spec),
        extensions=ext_all,
        adapter=_make_mock_adapter(),
    )
    assert ref_rec.run_status == RunStatus.COMPLETED
    ref_by_id = {t["task_id"]: (t["best"], t["final"]) for t in ref_rec.payload["tasks"]}

    int_dir = tmp_path / "int_batch"
    stop_triggered = {"done": False, "t2_calls": 0}
    events_seen: list[tuple[str, str]] = []

    class _HookedAdapter(_LoadedParamsOnlyAdapter):
        def forward(self, *args: Any, **kwargs: Any) -> Any:
            t2_run = int_dir / "tasks" / "t2" / "run"
            if not stop_triggered["done"] and (t2_run / "current.json").is_file():
                stop_triggered["t2_calls"] += 1
                if stop_triggered["t2_calls"] == 2:
                    stop_triggered["done"] = True
                    api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(t2_run)}))
                    api.stop(Request(operation="stop", inputs={"run_dir": str(t2_run)}))
            return super().forward(*args, **kwargs)

    stop_adapter = _HookedAdapter(precision_policy=PrecisionPolicy.fp32_verification())
    rec_partial = hl.batch(
        Request(operation="batch", inputs={"output_dir": str(int_dir)}, config=ref_spec),
        extensions=ext_all,
        adapter=stop_adapter,
        on_task_event=lambda ev, st: events_seen.append((ev, st["task_id"])),
    )
    assert stop_triggered["done"] is True
    # STOPPED consistency across events, counts, batch_status, AND Receipt.run_status!
    assert ("task_stopped", "t2") in events_seen
    assert ("task_completed", "t2") not in events_seen
    c = rec_partial.payload["counts"]
    assert c["stopped_tasks"] == 1
    assert c["completed_tasks"] == 2
    assert c["completed_tasks"] + c["stopped_tasks"] + c["failed_tasks"] + c["interrupted_tasks"] + c["pending_tasks"] == c["total_tasks"]
    assert rec_partial.payload["batch_status"] == "STOPPED"
    assert rec_partial.run_status == RunStatus.STOPPED  # MUST NOT falsely report COMPLETED!

    by_id_p1 = {t["task_id"]: t for t in rec_partial.payload["tasks"]}
    assert by_id_p1["t2"]["status"] == "STOPPED"
    t1_run_id = by_id_p1["t1"]["run_id"]
    t3_run_id = by_id_p1["t3"]["run_id"]

    if crashed_resume:
        # Simulate an older writer exiting with a new path and the previous run_id.
        # A complete but unrelated result at the new path must stay untouched.
        state_path = int_dir / "batch_state.json"
        state = json.loads(state_path.read_text())
        orphan = int_dir / "tasks" / "t2" / "attempt_0002_resume"
        shutil.copytree(by_id_p1["t1"]["active_run_dir"], orphan)
        state["tasks"][1].update(status="RUNNING", active_run_dir=str(orphan))
        state_path.write_text(json.dumps(state))

    # Pass 2: Resume with resume_mode="auto" -> skips t1 & t3 untouched, resumes t2 from confirmed snapshot
    rec_resumed = hl.batch(
        Request(operation="batch", inputs={"output_dir": str(int_dir), "resume_mode": "auto"}),
        extensions=ext_all,
        adapter=_make_mock_adapter(),
    )
    assert rec_resumed.run_status == RunStatus.COMPLETED
    assert rec_resumed.payload["batch_status"] == "COMPLETED"
    assert rec_resumed.payload["counts"]["skipped_completed_tasks"] == 2
    assert rec_resumed.payload["counts"]["resumed_tasks"] == 1
    assert rec_resumed.payload["counts"]["stopped_tasks"] == 0
    by_id_p2 = {t["task_id"]: t for t in rec_resumed.payload["tasks"]}
    assert by_id_p2["t1"]["run_id"] == t1_run_id
    assert by_id_p2["t3"]["run_id"] == t3_run_id
    assert by_id_p2["t2"]["resumed_from_snapshot_id"] is not None
    if crashed_resume:
        assert Path(by_id_p2["t2"]["active_run_dir"]) != orphan
        assert hl_batch._inspect_existing_run_dir(orphan)["run_id"] == t1_run_id
    assert (by_id_p2["t2"]["best"], by_id_p2["t2"]["final"]) == ref_by_id["t2"]


# ---------------------------------------------------------------------------
# 4. Signal Arriving During Pre-Compute Initialization Aborts Without Starting Compute
# ---------------------------------------------------------------------------

def test_m5_batch_init_time_signal_aborts_before_compute(tmp_path: Path) -> None:
    loss_ok = _SimpleTargetLoss(target_bin=10, scale=1.0)
    ext_all = ExtensionBindings(opt_loss=loss_ok, eval_loss=loss_ok)
    compute_called = {"count": 0}

    class _GuardLoss(_SimpleTargetLoss):
        def compute(self, loss_input: Any) -> LossOutput:
            compute_called["count"] += 1
            return super().compute(loss_input)

    guard_loss = _GuardLoss()
    spec = {
        "version": SCHEMA_VERSION,
        "tasks": [
            {"task_id": "t_init_sig", "config": _make_task_cfg(seed=51, steps=2)},
            {"task_id": "t_never", "config": _make_task_cfg(seed=52, steps=2)},
        ],
    }
    bdir = tmp_path / "init_sig_batch"

    def _send_sig_on_start(ev: str, st: Mapping[str, Any]) -> None:
        if ev == "task_started" and st["task_id"] == "t_init_sig":
            os.kill(os.getpid(), signal.SIGTERM)

    with pytest.raises(HallucinationLabError) as exc_info:
        hl.batch(
            Request(operation="batch", inputs={"output_dir": str(bdir)}, config=spec),
            extensions=ExtensionBindings(opt_loss=guard_loss, eval_loss=guard_loss),
            adapter=_make_mock_adapter(),
            on_task_event=_send_sig_on_start,
        )
    assert exc_info.value.diagnostic.phase == "batch.interrupt"
    assert compute_called["count"] == 0  # GPU/loss compute NEVER started!
    bsum = json.loads((bdir / "batch_summary.json").read_text(encoding="utf-8"))
    assert bsum["batch_status"] == "INTERRUPTED"
    assert bsum["counts"]["interrupted_tasks"] == 1
    assert bsum["counts"]["pending_tasks"] == 1


# ---------------------------------------------------------------------------
# 5. Task Identity Negative Cases: Foreign Directory & Same-Path Config Edit & Tampered State
# ---------------------------------------------------------------------------

def test_m5_task_identity_foreign_dir_and_config_edit_rejected(tmp_path: Path) -> None:
    loss_a = _SimpleTargetLoss(target_bin=10, scale=1.0)
    loss_b = _SimpleTargetLoss(target_bin=12, scale=1.5)
    ext_a = ExtensionBindings(opt_loss=loss_a, eval_loss=loss_a)
    ext_b = ExtensionBindings(opt_loss=loss_b, eval_loss=loss_b)

    # A. Foreign completed run sitting in custom_out/run MUST NOT be adopted or overwritten by a brand-new PENDING task!
    foreign_parent = tmp_path / "foreign_task_dir"
    foreign_run_dir = foreign_parent / "run"
    api.run(
        Request(operation="run", inputs={"output_dir": str(foreign_run_dir)}, config=_make_task_cfg(seed=999, steps=1, seq="AHIKLMN", target_bin=12, scale=1.5)),
        extensions=ext_b,
        adapter=_make_mock_adapter(),
    )
    foreign_insp_before = hl_batch._inspect_existing_run_dir(foreign_run_dir)
    foreign_files_before = {
        fp.relative_to(foreign_run_dir).as_posix(): hashlib.sha256(fp.read_bytes()).hexdigest()
        for fp in sorted(foreign_run_dir.rglob("*"))
        if fp.is_file()
    }
    new_batch_dir = tmp_path / "new_batch_pointing_to_foreign"
    foreign_spec = {
        "version": SCHEMA_VERSION,
        "batch": {"continue_on_error": False, "resume_mode": "auto"},
        "tasks": [
            {
                "task_id": "gfp_new",
                "config": _make_task_cfg(seed=101, steps=1, seq="ACDEFGH", target_bin=10, scale=1.0),
                "output_dir": str(foreign_parent),
            }
        ],
    }
    rec_for = hl.batch(
        Request(operation="batch", inputs={"output_dir": str(new_batch_dir)}, config=foreign_spec),
        extensions=ext_a,
        adapter=_make_mock_adapter(),
    )
    t_for = rec_for.payload["tasks"][0]
    assert t_for["skipped_completed"] is False
    assert Path(t_for["active_run_dir"]) != foreign_run_dir
    new_insp = hl_batch._inspect_existing_run_dir(Path(t_for["active_run_dir"]))
    assert new_insp["verified_completed"] is True
    assert t_for["run_id"] == new_insp["run_id"]
    assert t_for["run_id"] != foreign_insp_before["run_id"]
    assert new_insp["config_digest"] != foreign_insp_before["config_digest"]
    assert t_for["resolved_config_digest"] == new_insp["config_digest"]
    foreign_files_after = {
        fp.relative_to(foreign_run_dir).as_posix(): hashlib.sha256(fp.read_bytes()).hexdigest()
        for fp in sorted(foreign_run_dir.rglob("*"))
        if fp.is_file()
    }
    assert foreign_files_after == foreign_files_before

    # B. Same-path TOML edit between runs MUST be detected and rejected with INTEGRITY!
    toml_a = _write_toml_from_dict(tmp_path / "task_a.toml", _make_task_cfg(seed=201, steps=1))
    toml_b = _write_toml_from_dict(tmp_path / "task_b.toml", _make_task_cfg(seed=202, steps=1))
    edit_batch = tmp_path / "edit_batch"
    b_spec = {
        "version": SCHEMA_VERSION,
        "batch": {"resume_mode": "auto", "continue_on_error": True},
        "tasks": [
            {"task_id": "ta", "config_path": str(toml_a)},
            {"task_id": "tb", "config_path": str(toml_b)},
        ],
    }
    r_ok = hl.batch(
        Request(operation="batch", inputs={"output_dir": str(edit_batch)}, config=b_spec),
        extensions=ext_a,
        adapter=_make_mock_adapter(),
    )
    assert r_ok.run_status == RunStatus.COMPLETED

    # Mutate task_a.toml IN PLACE (same path, different seed!)
    _write_toml_from_dict(toml_a, _make_task_cfg(seed=9999, steps=1))

    # Manifest-only resume must reject with INTEGRITY
    with pytest.raises(HallucinationLabError) as exc_m:
        hl.batch(
            Request(operation="batch", inputs={"output_dir": str(edit_batch), "resume_mode": "auto"}),
            extensions=ext_a,
            adapter=_make_mock_adapter(),
        )
    assert exc_m.value.diagnostic.code == ErrorCode.INTEGRITY

    # Spec-provided resume must reject with CONFLICT (queue_digest changed because file sha256 changed!)
    with pytest.raises(HallucinationLabError) as exc_s:
        hl.batch(
            Request(operation="batch", inputs={"output_dir": str(edit_batch)}, config=b_spec),
            extensions=ext_a,
            adapter=_make_mock_adapter(),
        )
    assert exc_s.value.diagnostic.code == ErrorCode.DESTINATION

    # Restore task_a.toml, then tamper batch_state.json task_identity_digest -> MUST reject with INTEGRITY!
    _write_toml_from_dict(toml_a, _make_task_cfg(seed=201, steps=1))
    st_p = edit_batch / "batch_state.json"
    st_doc = json.loads(st_p.read_text(encoding="utf-8"))
    st_doc["tasks"][0]["task_identity_digest"] = "0" * 64
    st_p.write_text(json.dumps(st_doc, indent=2), encoding="utf-8")
    with pytest.raises(HallucinationLabError) as exc_t:
        hl.batch(
            Request(operation="batch", inputs={"output_dir": str(edit_batch), "resume_mode": "auto"}),
            extensions=ext_a,
            adapter=_make_mock_adapter(),
        )
    assert exc_t.value.diagnostic.code == ErrorCode.INTEGRITY


# ---------------------------------------------------------------------------
# 6. PR1 Non-Executable Config Boundary & Explicit CLI/Python Bindings
# ---------------------------------------------------------------------------

def test_m5_non_executable_config_boundary_and_explicit_cli_bindings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Create an importable helper module with side-effect tracker to prove rejected configs NEVER import!
    sentinel = tmp_path / "imported_sentinel.txt"
    mod_dir = tmp_path / "ext_mod"
    mod_dir.mkdir()
    (mod_dir / "evil_probe.py").write_text(
        f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('IMPORTED')\n",
        encoding="utf-8",
    )
    (mod_dir / "legit_losses.py").write_text(
        """from __future__ import annotations
import jax.numpy as jnp
from hallucination_lab.contracts import DiffDeclaration, LossMetadata, LossOutput

class _NamedLoss:
    def __init__(self, target_bin: int = 10, scale: float = 1.0):
        self._b = int(target_bin)
        self._s = float(scale)
        self.metadata = LossMetadata(
            loss_id="m5.test_target_loss",
            loss_version="1.0.0",
            params={"target_bin": self._b, "scale": self._s},
            term_descriptions={"bin_loss": "test"},
            comparability_scope="m5.test_target_loss.v1",
            direction="minimize",
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )
    def compute(self, loss_input):
        s0 = next(iter(loss_input.states.values()))
        v = (jnp.mean(s0.distogram.logits[..., self._b] ** 2) * self._s).astype(jnp.float32)
        return LossOutput(total_loss=v, terms={"bin_loss": v}, metadata=self.metadata)

def make_loss_a(**kw):
    return _NamedLoss(target_bin=10, scale=1.0)

def make_loss_b(**kw):
    return _NamedLoss(target_bin=12, scale=1.5)
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(mod_dir))

    cfg_a = _write_toml_from_dict(tmp_path / "a.toml", _make_task_cfg(seed=11, steps=1, target_bin=10, scale=1.0))
    cfg_b = _write_toml_from_dict(tmp_path / "b.toml", _make_task_cfg(seed=22, steps=1, target_bin=12, scale=1.5))

    # A. Executable locator in batch JSON MUST be rejected as CONFIG BEFORE any import!
    bad_json = tmp_path / "bad_exec.json"
    bad_json.write_text(
        json.dumps({
            "version": 1,
            "tasks": [{"task_id": "t1", "config_path": str(cfg_a), "loss_impl": "evil_probe:make"}],
        }),
        encoding="utf-8",
    )
    with pytest.raises(HallucinationLabError) as exc_bad:
        hl.check(
            Request(
                operation="check",
                inputs={"target_operation": "batch", "batch_config_path": str(bad_json), "output_dir": str(tmp_path / "o1")},
            )
        )
    assert exc_bad.value.diagnostic.code == ErrorCode.CONFIG
    assert not sentinel.exists()

    # B. Colon/locator inside loss_ref MUST be rejected as CONFIG!
    bad_ref = tmp_path / "bad_ref.json"
    bad_ref.write_text(
        json.dumps({
            "version": 1,
            "tasks": [{"task_id": "t1", "config_path": str(cfg_a), "loss_ref": "evil_probe:make"}],
        }),
        encoding="utf-8",
    )
    with pytest.raises(HallucinationLabError) as exc_br:
        hl.check(
            Request(
                operation="check",
                inputs={"target_operation": "batch", "batch_config_path": str(bad_ref), "output_dir": str(tmp_path / "o2")},
            )
        )
    assert exc_br.value.diagnostic.code == ErrorCode.CONFIG
    assert not sentinel.exists()

    # C. Unbound loss_ref MUST be rejected as CONTRACT before importing!
    het_json = tmp_path / "het_batch.json"
    het_json.write_text(
        json.dumps({
            "version": 1,
            "tasks": [
                {"task_id": "ta", "config_path": str(cfg_a), "loss_ref": "loss_a"},
                {"task_id": "tb", "config_path": str(cfg_b), "loss_ref": "loss_b"},
            ],
        }),
        encoding="utf-8",
    )
    with pytest.raises(HallucinationLabError) as exc_ub:
        hl.check(
            Request(
                operation="check",
                inputs={"target_operation": "batch", "batch_config_path": str(het_json), "output_dir": str(tmp_path / "o3")},
            )
        )
    assert exc_ub.value.diagnostic.code == ErrorCode.CONTRACT

    # D. Explicit CLI --bind-loss NAME=MOD:ATTR works for check AND batch (and manifest has zero locators!)
    out_chk = io.StringIO()
    err_chk = io.StringIO()
    rc_chk = hl_cli.main(
        [
            "check",
            "--operation", "batch",
            "--batch-config", str(het_json),
            "--output", str(tmp_path / "cli_het_out"),
            "--bind-loss", "loss_a=legit_losses:make_loss_a",
            "--bind-loss", "loss_b=legit_losses:make_loss_b",
        ],
        stdout=out_chk,
        stderr=err_chk,
    )
    assert rc_chk == 0, err_chk.getvalue()
    chk_doc = json.loads(out_chk.getvalue())
    assert chk_doc["payload"]["batch_preview"]["task_ids"] == ["ta", "tb"]

    # Execute via Python API using named_extensions (matching CLI explicit bindings)
    rec_named = hl.batch(
        Request(
            operation="batch",
            inputs={"batch_config_path": str(het_json), "output_dir": str(tmp_path / "py_het_out")},
        ),
        named_extensions={
            "loss_a": ExtensionBindings(opt_loss=_SimpleTargetLoss(10, 1.0), eval_loss=_SimpleTargetLoss(10, 1.0)),
            "loss_b": ExtensionBindings(opt_loss=_SimpleTargetLoss(12, 1.5), eval_loss=_SimpleTargetLoss(12, 1.5)),
        },
        adapter=_make_mock_adapter(),
    )
    assert rec_named.run_status == RunStatus.COMPLETED
    # Disk manifest MUST NOT contain executable locators!
    man_text = (tmp_path / "py_het_out" / "batch_manifest.json").read_text(encoding="utf-8")
    assert "legit_losses:make_loss" not in man_text
    assert '"loss_impl"' not in man_text

    # Tampering disk batch_manifest.json with loss_impl MUST be rejected as INTEGRITY before import!
    man_doc = json.loads(man_text)
    man_doc["tasks"][0]["loss_impl"] = "evil_probe:make"
    (tmp_path / "py_het_out" / "batch_manifest.json").write_text(json.dumps(man_doc), encoding="utf-8")
    with pytest.raises(HallucinationLabError) as exc_tamper:
        hl.batch(
            Request(operation="batch", inputs={"output_dir": str(tmp_path / "py_het_out"), "resume_mode": "auto"}),
            named_extensions={
                "loss_a": ExtensionBindings(opt_loss=_SimpleTargetLoss(10, 1.0), eval_loss=_SimpleTargetLoss(10, 1.0)),
                "loss_b": ExtensionBindings(opt_loss=_SimpleTargetLoss(12, 1.5), eval_loss=_SimpleTargetLoss(12, 1.5)),
            },
            adapter=_make_mock_adapter(),
        )
    assert exc_tamper.value.diagnostic.code == ErrorCode.INTEGRITY
    assert not sentinel.exists()


# ---------------------------------------------------------------------------
# 7. ResidentRuntime Guards, Curve/Terminal Recycles, Length/Ligand Shapes & Lazy Release
# ---------------------------------------------------------------------------

def test_m5_resident_runtime_guards_curves_shapes_and_oom_recovery() -> None:
    assert hl.ResidentRuntime is ResidentRuntime

    # A. Exact schedule max recycles handles ParamCurve dicts and schedule.terminal_spec!
    eff_curve = {
        "eval": {"recycle_count": 0},
        "schedule": {
            "kind": "phased",
            "phases": [
                {"phase_id": "p0", "steps": 4, "recycle_count": {"kind": "linear", "start": 1, "end": 5}},
            ],
            "terminal_spec": {"recycle_count": 10},
        },
    }
    assert hl_batch.extract_schedule_max_recycles(eff_curve) == 10

    # B. Fallback shape estimation covers length-only chains & ligands when token_buckets omitted
    fake_resolved = SimpleNamespace(
        effective={
            "eval": {"recycle_count": 0},
            "schedule": {"kind": "phased", "phases": [{"steps": 2, "recycle_count": 0}]},
            "problem": {
                "states": [
                    {
                        "chains": [
                            {"kind": "protein", "length": 380},
                            {"kind": "ligand", "ccd_codes": ["ATP"]},
                        ]
                    }
                ]
            },
        }
    )
    est_tok, est_rec = hl_batch.estimate_workload_shape(fake_resolved)  # type: ignore[arg-type]
    assert est_tok >= 396 and est_rec == 0

    # C. ResidentRuntime capacity guards & OOM recovery
    calls: list[tuple[str, Any]] = []

    class _FakeCudaRt:
        def __init__(self) -> None:
            self.has_fwd_engine = True
            self.closed = False

        def release_all_traced_ctx(self) -> None:
            calls.append(("release_all_traced_ctx", None))

        def release_saved(self) -> None:
            calls.append(("release_saved", None))

        def release_scratch(self, **kw: Any) -> None:
            calls.append(("release_scratch", kw))
            if kw.get("release_fwd"):
                self.has_fwd_engine = False

        def close(self) -> None:
            self.closed = True
            calls.append(("close", None))

    class _FakeAdapter:
        def __init__(self) -> None:
            self.cleared = 0
            self.closed = False

        def clear_detached_prefix_cache(self) -> None:
            self.cleared += 1

        def clear_task_caches(self, **kw: Any) -> None:
            calls.append(("clear_task_caches", kw))

        def close(self) -> None:
            self.closed = True

    rt = ResidentRuntime(large_token_threshold=384)
    fake_cuda = _FakeCudaRt()
    fake_adp = _FakeAdapter()
    rt._cuda_runtime = fake_cuda
    rt._adapters[("k1",)] = fake_adp

    rt.prepare_for_task(adapter=fake_adp, max_token_bucket=512, max_recycles=0)
    assert rt.stats()["fwd_engine_releases"] == 1
    assert rt.stats()["scratch_releases"] == 1
    assert fake_cuda.has_fwd_engine is False
    rt.finish_task(adapter=fake_adp, max_token_bucket=512, max_recycles=0, failed=False)

    rt.prepare_for_task(adapter=fake_adp, max_token_bucket=272, max_recycles=10)
    assert rt.stats()["scratch_releases"] == 2
    rt.finish_task(
        adapter=fake_adp,
        max_token_bucket=272,
        max_recycles=10,
        failed=True,
        exc=RuntimeError("CUDA out of memory (SBP_GRAD_ERR_OOM)"),
    )
    assert rt.stats()["oom_recoveries"] == 1
    assert rt.stats()["scratch_releases"] == 3

    rt.close()
    assert fake_cuda.closed is True
    assert fake_adp.closed is True

# ---------------------------------------------------------------------------
# 8. R2 Closure Group 1: Single-Config + Seeds Overrides, CLI Options & Pure Resume Guards
# ---------------------------------------------------------------------------

def test_m5_r2_single_config_seeds_overrides_cli_options_and_pure_resume_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loss_a = _SimpleTargetLoss(target_bin=10, scale=1.0)
    ext_a = ExtensionBindings(opt_loss=loss_a, eval_loss=loss_a)

    # Write a clean single-task TOML config without explicit precision.tier so CLI/Python compute options apply cleanly.
    base_cfg = _make_task_cfg(seed=7, steps=2, lr=0.2)
    base_cfg.pop("precision", None)
    base_cfg["model"].pop("implementation", None)
    base_cfg["model"].pop("compute_backend", None)
    cfg_toml = _write_toml_from_dict(tmp_path / "single_base.toml", base_cfg)

    # A. Python API single_config_seeds: Request.overrides + execution_mode + precision/impl MUST take effect & change identity!
    chk_plain = hl.check(
        Request(
            operation="check",
            inputs={
                "target_operation": "batch",
                "config_path": str(cfg_toml),
                "seeds": [101, 102],
                "output_dir": str(tmp_path / "out_plain"),
            },
        ),
        extensions=ext_a,
    )
    chk_ov = hl.check(
        Request(
            operation="check",
            inputs={
                "target_operation": "batch",
                "config_path": str(cfg_toml),
                "seeds": [101, 102],
                "output_dir": str(tmp_path / "out_plain"),
                "execution_mode": "memory",
                "precision_tier": "native",
                "implementation": "native",
            },
            overrides={
                "optimizer.params.learning_rate": 0.05,
                "run.root_seed": 999,  # Expanded seed must still win per-task root_seed!
                "run.eval_seed": 777,  # Explicit eval_seed override must be preserved!
            },
        ),
        extensions=ext_a,
    )
    p_plain = chk_plain.payload["batch_preview"]
    p_ov = chk_ov.payload["batch_preview"]
    assert p_ov["queue_digest"] != p_plain["queue_digest"]
    assert p_ov["task_identity_digests"]["seed_101"] != p_plain["task_identity_digests"]["seed_101"]
    assert p_ov["task_identity_digests"]["seed_102"] != p_plain["task_identity_digests"]["seed_102"]
    assert p_ov["backend_plan"]["queue_backend_mode"] == "jax_only"
    assert p_plain["backend_plan"]["queue_backend_mode"] == "cuda_only"

    # Execute Python single_config_seeds with overrides and verify resolved_config.json on disk!
    native_mock_adapter = _LoadedParamsOnlyAdapter(precision_policy=PrecisionPolicy.for_tier("native"))
    native_mock_adapter.execution_mode = "memory"  # type: ignore[attr-defined]
    native_mock_adapter.implementation = "native"  # type: ignore[attr-defined]
    native_mock_adapter.compute_backend = "native"  # type: ignore[attr-defined]
    py_out = tmp_path / "py_seeds_ov"
    rec_ov = hl.batch(
        Request(
            operation="batch",
            inputs={
                "config_path": str(cfg_toml),
                "seeds": [101, 102],
                "output_dir": str(py_out),
                "execution_mode": "memory",
                "precision_tier": "native",
                "implementation": "native",
            },
            overrides={
                "optimizer.params.learning_rate": 0.05,
                "run.root_seed": 999,
                "run.eval_seed": 777,
            },
        ),
        extensions=ext_a,
        adapter=native_mock_adapter,
    )
    assert rec_ov.run_status == RunStatus.COMPLETED
    man_ov = json.loads((py_out / "batch_manifest.json").read_text(encoding="utf-8"))
    for s_val, t_entry in zip((101, 102), man_ov["tasks"]):
        assert t_entry["overrides"]["optimizer"]["params"]["learning_rate"] == 0.05
        assert t_entry["overrides"]["model"]["execution_mode"] == "memory"
        assert t_entry["overrides"]["precision"]["tier"] == "native"
        assert t_entry["overrides"]["model"]["implementation"] == "native"
        assert t_entry["overrides"]["run"]["root_seed"] == s_val
        assert t_entry["overrides"]["run"]["eval_seed"] == 777
        rcfg = json.loads((Path(t_entry["task_dir"]) / "run" / "config" / "resolved_config.json").read_text(encoding="utf-8"))
        eff = rcfg["effective"]
        assert eff["optimizer"]["params"]["learning_rate"] == 0.05
        assert eff["model"]["execution_mode"] == "memory"
        assert eff["model"]["implementation"] == "native"
        assert eff["run"]["root_seed"] == s_val
        assert eff["run"]["eval_seed"] == 777

    # B. CLI --config + --seeds + --set (DeferredOverrideLiteral) + --execution-mode + --precision/--implementation
    mod_dir = tmp_path / "cli_ext_mod"
    mod_dir.mkdir()
    (mod_dir / "ov_loss.py").write_text(
        """from __future__ import annotations
import jax.numpy as jnp
from hallucination_lab.contracts import DiffDeclaration, LossMetadata, LossOutput

class _L:
    def __init__(self):
        self.metadata = LossMetadata(
            loss_id="m5.test_target_loss", loss_version="1.0.0",
            params={"target_bin": 10, "scale": 1.0},
            term_descriptions={"bin_loss": "test"},
            comparability_scope="m5.test_target_loss.v1",
            direction="minimize",
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )
    def compute(self, loss_input):
        s0 = next(iter(loss_input.states.values()))
        v = jnp.mean(s0.distogram.logits[..., 10] ** 2).astype(jnp.float32)
        return LossOutput(total_loss=v, terms={"bin_loss": v}, metadata=self.metadata)

def make_loss(**kw):
    return _L()
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(mod_dir))

    cli_out = tmp_path / "cli_seeds_ov"
    out_s, err_s = io.StringIO(), io.StringIO()
    rc = hl_cli.main(
        [
            "batch",
            "--config", str(cfg_toml),
            "--seeds", "201,202",
            "--output", str(cli_out),
            "--set", "optimizer.params.learning_rate=0.07",
            "--execution-mode", "memory",
            "--precision", "native",
            "--implementation", "native",
            "--loss-impl", "ov_loss:make_loss",
        ],
        adapter=native_mock_adapter,
        stdout=out_s,
        stderr=err_s,
    )
    assert rc == 0, err_s.getvalue()
    cli_man = json.loads((cli_out / "batch_manifest.json").read_text(encoding="utf-8"))
    for s_val, t_entry in zip((201, 202), cli_man["tasks"]):
        assert t_entry["overrides"]["optimizer"]["params"]["learning_rate"] == 0.07
        assert t_entry["overrides"]["model"]["execution_mode"] == "memory"
        assert t_entry["overrides"]["precision"]["tier"] == "native"
        assert t_entry["overrides"]["run"]["root_seed"] == s_val
        assert t_entry["overrides"]["run"]["eval_seed"] == s_val

    # C. Pure disk manifest resume MUST reject new compute overrides AND validate request_version!
    for bad_req in (
        Request(
            operation="batch",
            inputs={"output_dir": str(py_out), "resume_mode": "auto"},
            overrides={"optimizer.params.learning_rate": 0.9},
        ),
        Request(
            operation="batch",
            inputs={"output_dir": str(py_out), "resume_mode": "auto", "execution_mode": "speed"},
        ),
        Request(
            operation="batch",
            inputs={"output_dir": str(py_out), "resume_mode": "auto", "precision_tier": "balanced"},
        ),
        Request(
            operation="batch",
            inputs={"output_dir": str(py_out), "resume_mode": "auto", "implementation": "balanced_cuda"},
        ),
        Request(
            operation="batch",
            inputs={"output_dir": str(py_out), "resume_mode": "auto", "cuda_grad_precision": "bf16"},
        ),
    ):
        with pytest.raises(HallucinationLabError) as ei:
            hl.batch(bad_req, extensions=ext_a, adapter=_make_mock_adapter())
        assert ei.value.diagnostic.code == ErrorCode.USAGE
        assert ei.value.diagnostic.phase == "batch.usage"

    # Also rejected in hl.check on pure disk manifest resume
    with pytest.raises(HallucinationLabError) as ei_chk:
        hl.check(
            Request(
                operation="check",
                inputs={"target_operation": "batch", "output_dir": str(py_out), "resume_mode": "auto"},
                overrides={"optimizer.params.learning_rate": 0.9},
            ),
            extensions=ext_a,
        )
    assert ei_chk.value.diagnostic.code == ErrorCode.USAGE

    # Also rejected via CLI --set on pure disk manifest resume
    out_r, err_r = io.StringIO(), io.StringIO()
    rc_bad = hl_cli.main(
        [
            "batch",
            "--output", str(cli_out),
            "--resume-mode", "auto",
            "--set", "optimizer.params.learning_rate=0.9",
            "--loss-impl", "ov_loss:make_loss",
        ],
        adapter=_make_mock_adapter(),
        stdout=out_r,
        stderr=err_r,
    )
    assert rc_bad == ERROR_EXIT_CODES[ErrorCode.USAGE]
    assert json.loads(err_r.getvalue())["error"]["code"] == ErrorCode.USAGE.value

    # Invalid Request.version on pure disk manifest resume MUST fail with CONFIG (config.version)!
    for op_fn, op_req in (
        (
            hl.check,
            Request(
                operation="check",
                version=999,
                inputs={"target_operation": "batch", "output_dir": str(py_out), "resume_mode": "auto"},
            ),
        ),
        (
            hl.batch,
            Request(
                operation="batch",
                version=999,
                inputs={"output_dir": str(py_out), "resume_mode": "auto"},
            ),
        ),
    ):
        with pytest.raises(HallucinationLabError) as ei_ver:
            op_fn(op_req, extensions=ext_a, adapter=_make_mock_adapter())
        assert ei_ver.value.diagnostic.code == ErrorCode.CONFIG
        assert ei_ver.value.diagnostic.phase == "config.version"

    # Clean pure disk manifest resume (run-control flags only) still succeeds!
    rec_clean_resume = hl.batch(
        Request(
            operation="batch",
            inputs={"output_dir": str(py_out), "resume_mode": "auto", "continue_on_error": False},
        ),
        extensions=ext_a,
        adapter=native_mock_adapter,
    )
    assert rec_clean_resume.run_status == RunStatus.COMPLETED
    assert rec_clean_resume.payload["counts"]["skipped_completed_tasks"] == 2


# ---------------------------------------------------------------------------
# 9. R2 Closure Group 2: Manifest Field Digest Recompute & Mid-Batch Config Edit Guard
# ---------------------------------------------------------------------------

def test_m5_r2_manifest_digest_recompute_and_mid_batch_config_edit_guard(tmp_path: Path) -> None:
    loss_a = _SimpleTargetLoss(target_bin=10, scale=1.0)
    ext_a = ExtensionBindings(opt_loss=loss_a, eval_loss=loss_a)

    # A. Tampering task overrides / inline config / extension_refs in batch_manifest.json MUST fail INTEGRITY!
    inline_dir = tmp_path / "inline_tamper"
    inline_spec = {
        "version": SCHEMA_VERSION,
        "batch": {"resume_mode": "auto"},
        "tasks": [
            {"task_id": "t1", "config": _make_task_cfg(seed=1, steps=1), "overrides": {"optimizer.params.learning_rate": 0.2}},
        ],
    }
    rec_in = hl.batch(
        Request(operation="batch", inputs={"output_dir": str(inline_dir)}, config=inline_spec),
        extensions=ext_a,
        adapter=_make_mock_adapter(),
    )
    assert rec_in.run_status == RunStatus.COMPLETED
    man_p = inline_dir / "batch_manifest.json"
    orig_man_text = man_p.read_text(encoding="utf-8")

    # Mutate overrides without touching recorded digest
    m_ov = json.loads(orig_man_text)
    m_ov["tasks"][0]["overrides"]["optimizer"]["params"]["learning_rate"] = 0.99
    man_p.write_text(json.dumps(m_ov, indent=2), encoding="utf-8")
    with pytest.raises(HallucinationLabError) as ei_ov:
        hl.batch(
            Request(operation="batch", inputs={"output_dir": str(inline_dir), "resume_mode": "auto"}),
            extensions=ext_a,
            adapter=_make_mock_adapter(),
        )
    assert ei_ov.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_ov.value.diagnostic.phase == "batch.integrity"

    # Mutate inline config body without touching recorded digest
    m_cfg = json.loads(orig_man_text)
    m_cfg["tasks"][0]["config"]["run"]["root_seed"] = 9999
    man_p.write_text(json.dumps(m_cfg, indent=2), encoding="utf-8")
    with pytest.raises(HallucinationLabError) as ei_cfg:
        hl.check(
            Request(operation="check", inputs={"target_operation": "batch", "output_dir": str(inline_dir), "resume_mode": "auto"}),
            extensions=ext_a,
        )
    assert ei_cfg.value.diagnostic.code == ErrorCode.INTEGRITY

    # Mutate extension_refs without touching recorded digest
    m_ref = json.loads(orig_man_text)
    m_ref["tasks"][0]["extension_refs"]["loss_ref"] = "other_loss"
    man_p.write_text(json.dumps(m_ref, indent=2), encoding="utf-8")
    with pytest.raises(HallucinationLabError) as ei_ref:
        hl.batch(
            Request(operation="batch", inputs={"output_dir": str(inline_dir), "resume_mode": "auto"}),
            extensions=ext_a,
            adapter=_make_mock_adapter(),
        )
    assert ei_ref.value.diagnostic.code == ErrorCode.INTEGRITY

    # B. Mid-batch file edit: after Task A completes, user edits Task B's TOML file BEFORE Task B executes!
    toml_a = _write_toml_from_dict(tmp_path / "mid_a.toml", _make_task_cfg(seed=301, steps=1))
    toml_b = _write_toml_from_dict(tmp_path / "mid_b.toml", _make_task_cfg(seed=302, steps=1))
    mid_dir = tmp_path / "mid_edit_exec"
    mid_spec = {
        "version": SCHEMA_VERSION,
        "batch": {"continue_on_error": True, "resume_mode": "auto"},
        "tasks": [
            {"task_id": "ta", "config_path": str(toml_a)},
            {"task_id": "tb", "config_path": str(toml_b)},
        ],
    }

    def _mutate_b_after_a(ev: str, st: Mapping[str, Any]) -> None:
        if ev == "task_completed" and st["task_id"] == "ta":
            _write_toml_from_dict(toml_b, _make_task_cfg(seed=9999, steps=1))

    with pytest.raises(HallucinationLabError) as ei_mid:
        hl.batch(
            Request(operation="batch", inputs={"output_dir": str(mid_dir)}, config=mid_spec),
            extensions=ext_a,
            adapter=_make_mock_adapter(),
            on_task_event=_mutate_b_after_a,
        )
    assert ei_mid.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_mid.value.diagnostic.phase == "batch.integrity"

    # Task A MUST remain completed & preserved; Task B MUST NOT have been executed under stale identity!
    st_mid = json.loads((mid_dir / "batch_state.json").read_text(encoding="utf-8"))
    by_id_mid = {t["task_id"]: t for t in st_mid["tasks"]}
    assert by_id_mid["ta"]["status"] == "COMPLETED"
    assert Path(by_id_mid["ta"]["active_run_dir"]).is_dir()
    assert by_id_mid["tb"]["status"] == "PENDING"
    assert len(by_id_mid["tb"]["attempts"]) == 0

    # C. Mid-batch file edit BEFORE skipping an already-completed Task B on resume!
    toml_c = _write_toml_from_dict(tmp_path / "skip_a.toml", _make_task_cfg(seed=401, steps=1))
    toml_d = _write_toml_from_dict(tmp_path / "skip_b.toml", _make_task_cfg(seed=402, steps=1))
    skip_dir = tmp_path / "mid_edit_skip"
    skip_spec = {
        "version": SCHEMA_VERSION,
        "batch": {"continue_on_error": True, "resume_mode": "auto"},
        "tasks": [
            {"task_id": "ta", "config_path": str(toml_c)},
            {"task_id": "tb", "config_path": str(toml_d)},
        ],
    }
    rec_skip1 = hl.batch(
        Request(operation="batch", inputs={"output_dir": str(skip_dir)}, config=skip_spec),
        extensions=ext_a,
        adapter=_make_mock_adapter(),
    )
    assert rec_skip1.run_status == RunStatus.COMPLETED

    def _mutate_d_when_a_skipped(ev: str, st: Mapping[str, Any]) -> None:
        if ev == "task_skipped_completed" and st["task_id"] == "ta":
            _write_toml_from_dict(toml_d, _make_task_cfg(seed=8888, steps=1))

    with pytest.raises(HallucinationLabError) as ei_skip:
        hl.batch(
            Request(operation="batch", inputs={"output_dir": str(skip_dir), "resume_mode": "auto"}),
            extensions=ext_a,
            adapter=_make_mock_adapter(),
            on_task_event=_mutate_d_when_a_skipped,
        )
    assert ei_skip.value.diagnostic.code == ErrorCode.INTEGRITY


# ---------------------------------------------------------------------------
# 10. Mixed JAX+CUDA Allocator Startup Policy, CUDA-Only No-Op & Pre-JAX Subprocess Verification
# ---------------------------------------------------------------------------

def test_m5_mixed_backend_allocator_startup_policy_and_cuda_only_noop(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    src_dir = repo_root / "src"

    def _make_backend_cfg(*, seed: int, impl: str, num_msa: int = 16) -> dict[str, Any]:
        cfg = _make_task_cfg(seed=seed, steps=1)
        cfg.pop("precision", None)
        cfg["model"]["num_msa"] = num_msa
        if impl == "native":
            cfg["precision"] = {"tier": "native"}
            cfg["model"]["implementation"] = "native"
            cfg["model"]["compute_backend"] = "native"
        elif impl == "balanced_jax":
            cfg["precision"] = {"tier": "balanced"}
            cfg["model"]["implementation"] = "balanced_jax"
            cfg["model"]["compute_backend"] = "pr2_m2"
        else:
            cfg["precision"] = {"tier": "balanced"}
            cfg["model"]["implementation"] = "balanced_cuda"
            cfg["model"]["compute_backend"] = "pr2_m2"
        return cfg

    nat_toml = _write_toml_from_dict(tmp_path / "nat.toml", _make_backend_cfg(seed=1, impl="native"))
    cuda_toml = _write_toml_from_dict(tmp_path / "cuda.toml", _make_backend_cfg(seed=2, impl="balanced_cuda"))
    cuda2_toml = _write_toml_from_dict(tmp_path / "cuda2.toml", _make_backend_cfg(seed=3, impl="balanced_cuda"))
    fb_toml = _write_toml_from_dict(tmp_path / "cuda_fb.toml", _make_backend_cfg(seed=4, impl="balanced_cuda", num_msa=2048))

    mixed_batch_json = tmp_path / "mixed.json"
    mixed_batch_json.write_text(
        json.dumps({
            "version": 1,
            "tasks": [
                {"task_id": "t_native", "config_path": str(nat_toml)},
                {"task_id": "t_cuda", "config_path": str(cuda_toml)},
            ],
        }),
        encoding="utf-8",
    )
    fallback_mixed_json = tmp_path / "fallback_mixed.json"
    fallback_mixed_json.write_text(
        json.dumps({
            "version": 1,
            "tasks": [
                {"task_id": "t_cuda_msa2048_fb", "config_path": str(fb_toml)},
                {"task_id": "t_cuda_live", "config_path": str(cuda_toml)},
            ],
        }),
        encoding="utf-8",
    )
    cuda_only_json = tmp_path / "cuda_only.json"
    cuda_only_json.write_text(
        json.dumps({
            "version": 1,
            "tasks": [
                {"task_id": f"c_{i}", "config_path": str(cuda_toml if i % 2 == 0 else cuda2_toml), "overrides": {"run.root_seed": 100 + i}}
                for i in range(6)
            ],
        }),
        encoding="utf-8",
    )
    native_only_json = tmp_path / "native_only.json"
    native_only_json.write_text(
        json.dumps({
            "version": 1,
            "tasks": [
                {"task_id": "n_1", "config_path": str(nat_toml), "overrides": {"run.root_seed": 11}},
                {"task_id": "n_2", "config_path": str(nat_toml), "overrides": {"run.root_seed": 12}},
            ],
        }),
        encoding="utf-8",
    )

    def _run_fresh_py(code: str, extra_env: Mapping[str, str] | None = None) -> dict[str, Any]:
        env = dict(os.environ)
        env.pop("XLA_PYTHON_CLIENT_ALLOCATOR", None)
        env["PYTHONPATH"] = f"{src_dir}:{repo_root}" + (f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else "")
        env["JAX_PLATFORMS"] = "cpu"
        env["CUDA_VISIBLE_DEVICES"] = ""
        if extra_env:
            env.update(extra_env)
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        return json.loads(proc.stdout.strip().splitlines()[-1])

    # Shared stub snippet: executes real execute_batch(adapter=None) up through ResidentRuntime creation
    # WITHOUT importing jax before configure_jax_client_allocator runs, recording exact pre-JAX env state.
    probe_runner = """
import json, os, sys
from pathlib import Path
import hallucination_lab as hl
from hallucination_lab import _batch as hl_batch
from hallucination_lab.contracts import Request, RunStatus, SCHEMA_VERSION, thaw_json_value
from hallucination_lab.core import resident_runtime as rr_mod

jax_loaded_before_check = ("jax" in sys.modules) or ("jaxlib" in sys.modules)
mode = sys.argv[1]
batch_cfg = sys.argv[2]
out_dir = sys.argv[3]

if mode == "import_jax_first":
    import jax  # noqa: F401

# 1. Read-only check must NEVER mutate XLA_PYTHON_CLIENT_ALLOCATOR!
env_before_check = os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR")
if mode == "pure_resume":
    chk_rec = hl.check(Request(operation="check", inputs={"target_operation": "batch", "output_dir": out_dir, "resume_mode": "auto"}))
else:
    chk_rec = hl.check(Request(operation="check", inputs={"target_operation": "batch", "batch_config_path": batch_cfg, "output_dir": out_dir, "resume_mode": "auto"}))
env_after_check = os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR")
assert env_before_check == env_after_check, f"hl.check mutated env: {env_before_check!r} -> {env_after_check!r}"

observed_at_acquire = []
orig_acquire = rr_mod.ResidentRuntime.acquire_adapter

def _fake_acquire(self, resolved_config, *, from_saved_snapshot=False):
    observed_at_acquire.append({
        "allocator_env": os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR"),
        "jax_imported": ("jax" in sys.modules) or ("jaxlib" in sys.modules),
    })
    return object()

def _fake_run(req, **kw):
    from types import SimpleNamespace
    run_out = Path(req.inputs["output_dir"])
    run_out.mkdir(parents=True, exist_ok=True)
    # This allocator probe creates no committed result or snapshot.
    return SimpleNamespace(run_id="run_stub", run_status=RunStatus.STOPPED, payload={})

rr_mod.ResidentRuntime.acquire_adapter = _fake_acquire
try:
    if mode == "pure_resume":
        _, summary = hl_batch.execute_batch(
            inputs={"output_dir": out_dir, "resume_mode": "auto"},
            config={},
            overrides={},
            request_version=SCHEMA_VERSION,
            run_task_fn=_fake_run,
            resume_task_fn=_fake_run,
            reconstruct_resolved_config_fn=lambda d: None,
            adapter=None,
        )
    else:
        _, summary = hl_batch.execute_batch(
            inputs={"batch_config_path": batch_cfg, "output_dir": out_dir, "resume_mode": "auto"},
            config={},
            overrides={},
            request_version=SCHEMA_VERSION,
            run_task_fn=_fake_run,
            resume_task_fn=_fake_run,
            reconstruct_resolved_config_fn=lambda d: None,
            adapter=None,
        )
finally:
    rr_mod.ResidentRuntime.acquire_adapter = orig_acquire

print(json.dumps({
    "jax_loaded_before_check": jax_loaded_before_check,
    "env_after_check": env_after_check,
    "env_after_exec": os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR"),
    "chk_backend_plan": thaw_json_value(chk_rec.payload["batch_preview"]["backend_plan"]),
    "chk_jax_allocator": thaw_json_value(chk_rec.payload["batch_preview"]["jax_allocator"]),
    "summary_backend_plan": summary["backend_plan"],
    "summary_jax_allocator": summary["jax_allocator"],
    "observed_at_acquire": observed_at_acquire,
}))
"""
    probe_script = tmp_path / "probe_allocator.py"
    probe_script.write_text(probe_runner, encoding="utf-8")

    def _run_probe(mode: str, cfg_path: Path, out_dir: Path, extra_env: Mapping[str, str] | None = None) -> dict[str, Any]:
        env = dict(os.environ)
        env.pop("XLA_PYTHON_CLIENT_ALLOCATOR", None)
        env["PYTHONPATH"] = f"{src_dir}:{repo_root}" + (f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else "")
        env["JAX_PLATFORMS"] = "cpu"
        env["CUDA_VISIBLE_DEVICES"] = ""
        if extra_env:
            env.update(extra_env)
        proc = subprocess.run(
            [sys.executable, str(probe_script), mode, str(cfg_path), str(out_dir)],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        return json.loads(proc.stdout.strip().splitlines()[-1])

    # 0. Fresh-subprocess CLI check on mixed & pure-CUDA queues uses the exact same planner logic!
    for q_path, exp_mode, exp_status in (
        (mixed_batch_json, "mixed_jax_and_cuda", "will_configure_platform_before_jax_import"),
        (cuda_only_json, "cuda_only", "default_unchanged"),
    ):
        env_cli = dict(os.environ)
        env_cli.pop("XLA_PYTHON_CLIENT_ALLOCATOR", None)
        env_cli["PYTHONPATH"] = f"{src_dir}:{repo_root}" + (f":{env_cli['PYTHONPATH']}" if env_cli.get("PYTHONPATH") else "")
        env_cli["JAX_PLATFORMS"] = "cpu"
        env_cli["CUDA_VISIBLE_DEVICES"] = ""
        proc_cli = subprocess.run(
            [sys.executable, "-m", "hallucination_lab", "check", "--operation", "batch", "--batch-config", str(q_path)],
            capture_output=True,
            text=True,
            env=env_cli,
            check=True,
        )
        cli_rec = json.loads(proc_cli.stdout.strip().splitlines()[-1])
        bp = cli_rec["payload"]["batch_preview"]["backend_plan"]
        ja = cli_rec["payload"]["batch_preview"]["jax_allocator"]
        assert bp["queue_backend_mode"] == exp_mode
        assert ja["status"] == exp_status

    # 1. Mixed Native + CUDA: sets platform BEFORE JAX import, records source & verified=True
    mix_out = tmp_path / "out_mixed"
    res_mix = _run_probe("normal", mixed_batch_json, mix_out)
    assert res_mix["jax_loaded_before_check"] is False
    assert res_mix["env_after_check"] is None
    assert res_mix["chk_jax_allocator"]["status"] == "will_configure_platform_before_jax_import"
    assert res_mix["env_after_exec"] == "platform"
    assert res_mix["summary_backend_plan"]["queue_backend_mode"] == "mixed_jax_and_cuda"
    assert res_mix["summary_jax_allocator"]["effective_allocator"] == "platform"
    assert res_mix["summary_jax_allocator"]["source"] == "batch_mixed_backend_default"
    assert res_mix["summary_jax_allocator"]["applied_by_batch"] is True
    assert res_mix["summary_jax_allocator"]["effective_state_verified"] is True
    assert res_mix["summary_jax_allocator"]["warning"] is None
    assert res_mix["observed_at_acquire"][0]["allocator_env"] == "platform"
    assert res_mix["observed_at_acquire"][0]["jax_imported"] is False

    # 2. Pure disk manifest resume of the SAME mixed queue applies the SAME platform startup policy!
    res_mix_resume = _run_probe("pure_resume", mixed_batch_json, mix_out)
    assert res_mix_resume["env_after_exec"] == "platform"
    assert res_mix_resume["summary_backend_plan"]["queue_backend_mode"] == "mixed_jax_and_cuda"
    assert res_mix_resume["summary_jax_allocator"]["effective_allocator"] == "platform"
    assert res_mix_resume["summary_jax_allocator"]["source"] == "batch_mixed_backend_default"
    assert res_mix_resume["summary_jax_allocator"]["applied_by_batch"] is True
    assert res_mix_resume["summary_jax_allocator"]["effective_state_verified"] is True

    # 3. Known fast-CUDA fallback (num_msa=2048) + live CUDA -> ALSO mixed_jax_and_cuda -> platform!
    res_fb = _run_probe("normal", fallback_mixed_json, tmp_path / "out_fb_mixed")
    assert res_fb["summary_backend_plan"]["queue_backend_mode"] == "mixed_jax_and_cuda"
    assert "t_cuda_msa2048_fb" in res_fb["summary_backend_plan"]["jax_fallback_reasons"]
    assert res_fb["env_after_exec"] == "platform"
    assert res_fb["summary_jax_allocator"]["applied_by_batch"] is True

    # 4. Pure CUDA batch (6 tasks): STRICT NO-OP on allocator env & minimal preprocessing overhead!
    res_cuda = _run_probe("normal", cuda_only_json, tmp_path / "out_cuda_only")
    assert res_cuda["env_after_check"] is None
    assert res_cuda["env_after_exec"] is None
    assert res_cuda["summary_backend_plan"]["queue_backend_mode"] == "cuda_only"
    assert res_cuda["summary_backend_plan"]["mixed_jax_and_cuda"] is False
    assert res_cuda["summary_backend_plan"]["preprocessing_seconds"] < 2.0
    assert res_cuda["summary_jax_allocator"]["effective_allocator"] == "default_bfc"
    assert res_cuda["summary_jax_allocator"]["source"] == "jax_default"
    assert res_cuda["summary_jax_allocator"]["applied_by_batch"] is False
    assert res_cuda["summary_jax_allocator"]["warning"] is None
    assert res_cuda["observed_at_acquire"][0]["allocator_env"] is None

    # 5. Pure Native batch: STRICT NO-OP on allocator env!
    res_nat = _run_probe("normal", native_only_json, tmp_path / "out_nat_only")
    assert res_nat["env_after_exec"] is None
    assert res_nat["summary_backend_plan"]["queue_backend_mode"] == "jax_only"
    assert res_nat["summary_jax_allocator"]["effective_allocator"] == "default_bfc"
    assert res_nat["summary_jax_allocator"]["applied_by_batch"] is False
    assert res_nat["summary_jax_allocator"]["warning"] is None

    # 6. Explicit caller override (bfc) preserved without overwriting, with honest warning!
    res_bfc = _run_probe("normal", mixed_batch_json, tmp_path / "out_mix_bfc", extra_env={"XLA_PYTHON_CLIENT_ALLOCATOR": "bfc"})
    assert res_bfc["env_after_exec"] == "bfc"
    assert res_bfc["summary_jax_allocator"]["effective_allocator"] == "bfc"
    assert res_bfc["summary_jax_allocator"]["source"] == "caller_env"
    assert res_bfc["summary_jax_allocator"]["status"] == "caller_override_preserved"
    assert res_bfc["summary_jax_allocator"]["applied_by_batch"] is False
    assert res_bfc["summary_jax_allocator"]["warning"] is not None
    assert "not guaranteed" in res_bfc["summary_jax_allocator"]["warning"].lower()

    # 7. Explicit caller platform preserved (source=caller_env, applied_by_batch=False, verified=True)
    res_plat = _run_probe("normal", mixed_batch_json, tmp_path / "out_mix_plat", extra_env={"XLA_PYTHON_CLIENT_ALLOCATOR": "platform"})
    assert res_plat["env_after_exec"] == "platform"
    assert res_plat["summary_jax_allocator"]["source"] == "caller_env"
    assert res_plat["summary_jax_allocator"]["applied_by_batch"] is False
    assert res_plat["summary_jax_allocator"]["effective_state_verified"] is True
    assert res_plat["summary_jax_allocator"]["warning"] is None

    # 8. JAX already imported before batch startup: NEVER mutates env, NEVER claims switched, explicit warning!
    res_late = _run_probe("import_jax_first", mixed_batch_json, tmp_path / "out_mix_late")
    assert res_late["env_after_exec"] is None
    assert res_late["summary_jax_allocator"]["jax_already_imported"] is True
    assert res_late["summary_jax_allocator"]["applied_by_batch"] is False
    assert res_late["summary_jax_allocator"]["effective_state_verified"] is False
    assert res_late["summary_jax_allocator"]["status"] == "jax_already_initialized_cannot_switch"
    assert res_late["summary_jax_allocator"]["warning"] is not None
    assert "fresh process" in res_late["summary_jax_allocator"]["warning"].lower()

    # 9. Config validation failure MUST NOT start GPU / import JAX or mutate allocator env!
    bad_cfg = _make_backend_cfg(seed=9, impl="native")
    bad_cfg["model"]["implementation"] = "balanced_cuda"  # Conflicts with precision.tier="native"
    bad_toml = _write_toml_from_dict(tmp_path / "bad_conflict.toml", bad_cfg)
    bad_failfast_json = tmp_path / "bad_failfast.json"
    bad_failfast_json.write_text(
        json.dumps({
            "version": 1,
            "batch": {"continue_on_error": False},
            "tasks": [
                {"task_id": "t_ok_cuda", "config_path": str(cuda_toml)},
                {"task_id": "t_bad_conflict", "config_path": str(bad_toml)},
            ],
        }),
        encoding="utf-8",
    )
    bad_all_continue_json = tmp_path / "bad_all_continue.json"
    bad_all_continue_json.write_text(
        json.dumps({
            "version": 1,
            "batch": {"continue_on_error": True},
            "tasks": [
                {"task_id": "t_bad_1", "config_path": str(bad_toml)},
            ],
        }),
        encoding="utf-8",
    )
    fail_code = f"""
import json, os, sys
from pathlib import Path
import hallucination_lab as hl
from hallucination_lab.contracts import ErrorCode, HallucinationLabError, Request, thaw_json_value

out1 = Path({str(tmp_path / "out_failfast")!r})
err_code = None
try:
    hl.batch(Request(operation="batch", inputs={{"batch_config_path": {str(bad_failfast_json)!r}, "output_dir": str(out1)}}))
except HallucinationLabError as exc:
    err_code = exc.diagnostic.code.value

out2 = Path({str(tmp_path / "out_all_bad")!r})
rec2 = hl.batch(Request(operation="batch", inputs={{"batch_config_path": {str(bad_all_continue_json)!r}, "output_dir": str(out2)}}))

print(json.dumps({{
    "failfast_err_code": err_code,
    "failfast_dir_exists": out1.exists(),
    "all_bad_status": rec2.payload["batch_status"],
    "all_bad_runtime_stats": thaw_json_value(rec2.payload["runtime_stats"]),
    "allocator_env": os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR"),
    "jax_imported": ("jax" in sys.modules) or ("jaxlib" in sys.modules),
}}))
"""
    res_fail = _run_fresh_py(fail_code)
    assert res_fail["failfast_err_code"] == ErrorCode.CONFIG.value
    assert res_fail["failfast_dir_exists"] is False
    assert res_fail["all_bad_status"] == "COMPLETED_WITH_FAILURES"
    assert res_fail["all_bad_runtime_stats"].get("resident_runtime_not_started") is True
    assert res_fail["allocator_env"] is None
    assert res_fail["jax_imported"] is False


def test_expanded_task_id_limit_applies_before_writing_manifest(tmp_path: Path) -> None:
    """An ID accepted on the first run must pass manifest validation on resume."""
    base_id = "a" * 125
    task = {"task_id": base_id, "config": _make_task_cfg(steps=1), "seeds": [9]}
    inputs = {"output_dir": str(tmp_path / "valid")}
    ext = ExtensionBindings(opt_loss=_SimpleTargetLoss(), eval_loss=_SimpleTargetLoss())
    receipt = hl.batch(
        Request(operation="batch", inputs=inputs, config={"tasks": [task]}),
        extensions=ext,
        adapter=_make_mock_adapter(),
    )
    assert receipt.run_status == RunStatus.COMPLETED
    assert receipt.payload["tasks"][0]["task_id"] == base_id + "_s9"
    resumed = hl.check(
        Request(operation="check", inputs={**inputs, "target_operation": "batch", "resume_mode": "auto"}),
        extensions=ext,
    )
    assert list(resumed.payload["batch_preview"]["task_ids"]) == [base_id + "_s9"]

    # Only the second expansion exceeds the limit. Reject the entire queue.
    destination = tmp_path / "invalid"
    config = {"tasks": [{**task, "seeds": [9, 10]}]}
    for operation in ("check", "batch"):
        inputs = {"output_dir": str(destination)}
        if operation == "check":
            inputs["target_operation"] = "batch"
        with pytest.raises(HallucinationLabError) as caught:
            hl.execute(Request(operation=operation, inputs=inputs, config=config), extensions=ext)
        error = caught.value.diagnostic
        assert error.code == ErrorCode.CONFIG
        assert error.field == "tasks[0].task_id"
        assert "128" in error.message and "seed suffix" in error.message
        assert base_id not in error.message
        assert not destination.exists()
