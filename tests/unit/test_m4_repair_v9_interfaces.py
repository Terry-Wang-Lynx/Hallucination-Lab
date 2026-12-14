"""Focused CPU unit tests for M4 v9 interface fixes (config.py & cli.py).

Covers v9 init-validation, override-provenance, and Stage 1 USAGE ordering fixes without modifying any pre-v9
tests or locked M3 core modules:
- Strict M1 §1 DAG and zero eager scientific-library imports on module load.
- Init validation & precision preflight (`config.py`):
  - Reject unknown `VarId` keys in `problem.init_sequences` at `config.merged`
    with safe redaction while preserving legal partial-mapping fallback & `{}`.
  - Pre-check active `init_mode` coefficients (`init_vars`, `init_sequence_logit`,
    `init_std`) against actual `precision.param_dtype` using pure-host IEEE-754
    thresholds, preserving legal 0.0, empty `design_vars`, and zero false
    positives on inactive fields under other `init_mode` values.
  - Public backward-compatible `config.validate_init_vars_mapping(..., param_dtype=...)`.
- Mutually-exclusive override provenance cleanup (`config.py`):
  - Clean mutually-exclusive override clearing (`problem.init_vars` <->
    `problem.init_vars_path`): prune ghost descendants, mark `"override"` ONLY
    when an active sibling/descendant was cleared, preserve `"default"`/`"config"`
    when already `None`, keep sources enum strictly in `{"default","config","override"}`,
    and verify adjacent null/replacement override paths leave zero ghost keys.
- Unified CLI + API Stage 1 USAGE error merging (`cli.py` + `api.collect_request_usage_errors`):
  - Merge CLI flag/syntax/`--set` Stage 1 USAGE errors with shared API Stage 1
    USAGE errors and sort deterministically by canonical field, independent of
    flag order, while preserving safe redacted summaries and exact phases.
"""

from __future__ import annotations

import ast
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping

import pytest

from hallucination_lab import cli as hl_cli
from hallucination_lab import config as hl_config
from hallucination_lab.contracts import (
    ErrorCode,
    ExtensionBindings,
    HallucinationLabError,
)


_SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "hallucination_lab"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _minimal_base_cfg(
    *,
    param_dtype: str = "float32",
    init_mode: str = "random",
    init_std: float = 0.01,
    init_sequence_logit: float = 2.0,
    init_sequences: Mapping[str, str] | None = None,
    init_vars: Mapping[str, Any] | None = None,
    init_vars_path: str | None = None,
    design_vars: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    dv = {"v_core": 4} if design_vars is None else dict(design_vars)
    bindings = (
        [
            {
                "var_id": next(iter(dv)),
                "var_indices": list(range(next(iter(dv.values())))),
                "chain_id": "A",
                "residue_indices": list(range(next(iter(dv.values())))),
            }
        ]
        if dv
        else []
    )
    seq_len = max(4, sum(dv.values())) if dv else 4
    problem: dict[str, Any] = {
        "init_mode": init_mode,
        "init_std": init_std,
        "init_sequence_logit": init_sequence_logit,
        "design_vars": dv,
        "states": [
            {
                "state_id": "s0",
                "chains": [
                    {
                        "kind": "protein",
                        "chain_id": "A",
                        "sequence": "A" * seq_len,
                    }
                ],
                "design_bindings": bindings,
            }
        ],
    }
    if init_sequences is not None:
        problem["init_sequences"] = dict(init_sequences)
    if init_vars is not None:
        problem["init_vars"] = copy.deepcopy(dict(init_vars))
    if init_vars_path is not None:
        problem["init_vars_path"] = init_vars_path
    return {
        "version": 1,
        "run": {"root_seed": 7, "retain_distograms": True},
        "model": {"weights_path": "/nonexistent/weights.bin"},
        "precision": {"param_dtype": param_dtype},
        "loss": {"id": "hallucination_lab.dummy_loss", "version": "1.0.0"},
        "optimizer": {
            "id": "hallucination_lab.sgd",
            "version": "1.0.0",
            "params": {"learning_rate": 0.1},
        },
        "schedule": {
            "kind": "constant",
            "total_steps": 1,
            "mode": "soft",
            "alpha": 1.0,
            "temperature": 1.0,
            "learning_rate": 1.0,
        },
        "problem": problem,
    }


def _zero_init_matrix(length: int = 4, val: float = 0.0) -> list[list[float]]:
    return [[val] * 20 for _ in range(length)]


def _parse_source_path_segments(path: str) -> list[str | int]:
    """Parse dotted/indexed config provenance keys like ``problem.states[0].chains[0].kind``."""
    segs: list[str | int] = []
    for raw_part in path.split("."):
        cur = raw_part
        while "[" in cur:
            head, rest = cur.split("[", 1)
            if head:
                segs.append(head)
            idx_str, cur = rest.split("]", 1)
            segs.append(int(idx_str))
        if cur:
            segs.append(cur)
    return segs


def _assert_sources_consistent_with_effective(resolved: hl_config.ResolvedConfig) -> None:
    """Assert every ``sources`` tag is in M1 enum and every key resolves in ``effective``."""
    allowed_tags = {"default", "config", "override"}
    for key, tag in resolved.sources.items():
        assert tag in allowed_tags, f"Unexpected source tag {tag!r} for key {key!r}"
        node: Any = resolved.effective
        for seg in _parse_source_path_segments(key):
            if isinstance(seg, int):
                assert isinstance(node, (list, tuple)), (
                    f"Ghost indexed provenance key {key!r}: parent is {type(node).__name__}, not list/tuple"
                )
                assert 0 <= seg < len(node), f"Out-of-range provenance key {key!r}"
                node = node[seg]
            else:
                assert isinstance(node, Mapping), (
                    f"Ghost descendant provenance key {key!r}: parent at {seg!r} is {type(node).__name__} ({node!r})"
                )
                assert seg in node, f"Missing effective key for provenance path {key!r} at {seg!r}"
                node = node[seg]


def _run_cli(
    argv: list[str],
    *,
    extensions: Any = None,
) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    rc = hl_cli.main(argv, extensions=extensions, stdout=out, stderr=err)
    return rc, out.getvalue(), err.getvalue()


def _parse_cli_error(
    argv: list[str],
    *,
    extensions: Any = None,
    expected_rc: int = 2,
    expected_code: str = "USAGE",
) -> tuple[dict[str, Any], str]:
    rc, out, err = _run_cli(argv, extensions=extensions)
    assert rc == expected_rc, f"argv={argv!r} rc={rc} expected={expected_rc} out={out!r} err={err!r}"
    assert out == "", f"Error must leave stdout empty; got {out!r}"
    rec = json.loads(err)
    assert rec["request_status"] == "FAILED"
    assert rec["error"]["code"] == expected_code, f"argv={argv!r} got error={rec['error']!r}"
    return rec, err


# ---------------------------------------------------------------------------
# 1. Strict M1 DAG, zero eager heavy imports, CLI spec/help parity
# ---------------------------------------------------------------------------

def test_v9_owner_c_dag_and_zero_eager_scientific_imports() -> None:
    """config.py imports only stdlib+contracts; cli.py only stdlib+contracts+api; zero eager heavy imports."""
    def _top_level_hl_imports(path: Path) -> set[str]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        mods: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("hallucination_lab"):
                        mods.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("hallucination_lab"):
                mods.add(node.module)
                for alias in node.names:
                    if node.module == "hallucination_lab":
                        mods.add(f"hallucination_lab.{alias.name}")
        return mods

    cfg_mods = _top_level_hl_imports(_SRC_ROOT / "config.py")
    assert cfg_mods <= {"hallucination_lab.contracts"}, f"config.py DAG violation: {cfg_mods}"

    cli_mods = _top_level_hl_imports(_SRC_ROOT / "cli.py")
    assert cli_mods <= {"hallucination_lab", "hallucination_lab.contracts", "hallucination_lab.api"}, (
        f"cli.py DAG violation: {cli_mods}"
    )

    # Fresh subprocess import check: zero eager jax / numpy / ml_dtypes / alphafold3 / optax
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = "cpu"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(_SRC_ROOT.parent)
    code = (
        "import json, sys\n"
        "import hallucination_lab.config as cfg\n"
        "import hallucination_lab.cli as cli\n"
        "heavy = {m: (m in sys.modules) for m in ('jax', 'numpy', 'ml_dtypes', 'alphafold3', 'optax')}\n"
        "print(json.dumps({'cfg': cfg.__file__, 'cli': cli.__file__, 'heavy': heavy}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    info = json.loads(proc.stdout.strip())
    assert Path(info["cfg"]).resolve() == (_SRC_ROOT / "config.py").resolve()
    assert Path(info["cli"]).resolve() == (_SRC_ROOT / "cli.py").resolve()
    assert all(not loaded for loaded in info["heavy"].values()), f"Eager heavy import: {info['heavy']}"

    # CLI spec / help parser parity
    _, subs = hl_cli._build_parser(include_meta_flags=False)
    assert set(subs.keys()) == set(hl_cli._SUBCOMMAND_SPECS.keys())
    for op, spec in hl_cli._SUBCOMMAND_SPECS.items():
        parser_flags = {
            opt
            for act in subs[op]._actions
            for opt in act.option_strings
            if opt not in ("-h", "--help")
        }
        assert parser_flags == (spec.single_flags | spec.multi_flags), f"Spec mismatch for {op}"


# ---------------------------------------------------------------------------
# 2. problem.init_sequences unknown VarId vs partial-mapping fallback
# ---------------------------------------------------------------------------

def test_v9_astra5_init_sequences_unknown_var_id_and_partial_fallback() -> None:
    """Reject unknown VarIds in problem.init_sequences without echoing keys; keep partial fallback & {}."""
    secret_vid = "SECRET_UNKNOWN_VAR_V9_8844"

    # Negative: unknown VarId in base config under every init_mode (including sequence/random/explicit)
    for mode in ("sequence", "random", "explicit"):
        extra: dict[str, Any] = {"init_vars": {"v_core": _zero_init_matrix(4)}} if mode == "explicit" else {}
        cfg = _minimal_base_cfg(
            init_mode=mode,
            init_sequences={"v_core": "AAAA", secret_vid: "GGGG"},
            **extra,
        )
        with pytest.raises(HallucinationLabError) as exc_info:
            hl_config.resolve_config(config=cfg, operation="run")
        diag = exc_info.value.diagnostic
        assert diag.code == ErrorCode.CONFIG
        assert diag.phase == "config.merged"
        assert diag.field == "problem.init_sequences"
        assert secret_vid not in diag.message
        assert secret_vid not in (diag.field or "")

    # Negative: unknown VarId with empty design_vars (e.g. score)
    cfg_zero_dv = _minimal_base_cfg(design_vars={}, init_sequences={secret_vid: "AAAA"})
    with pytest.raises(HallucinationLabError) as exc_info:
        hl_config.resolve_config(config=cfg_zero_dv, operation="score")
    assert exc_info.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_info.value.diagnostic.phase == "config.merged"
    assert exc_info.value.diagnostic.field == "problem.init_sequences"
    assert secret_vid not in exc_info.value.diagnostic.message

    # Negative: unknown VarId introduced via override
    cfg_clean = _minimal_base_cfg(init_mode="sequence")
    with pytest.raises(HallucinationLabError) as exc_info:
        hl_config.resolve_config(config=cfg_clean,
            overrides={"problem": {"init_sequences": {secret_vid: "AAAA"}}},
            operation="run",
        )
    assert exc_info.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_info.value.diagnostic.phase == "config.merged"
    assert exc_info.value.diagnostic.field == "problem.init_sequences"
    assert secret_vid not in exc_info.value.diagnostic.message

    # Positive 1: legal partial-mapping fallback (v2 omitted -> falls back to bound chain sequence)
    cfg_partial = _minimal_base_cfg(
        init_mode="sequence",
        design_vars={"v1": 4, "v2": 4},
        init_sequences={"v1": "AAAA"},
    )
    cfg_partial["problem"]["states"][0]["design_bindings"] = [
        {"var_id": "v1", "var_indices": [0, 1, 2, 3], "chain_id": "A", "residue_indices": [0, 1, 2, 3]},
        {"var_id": "v2", "var_indices": [0, 1, 2, 3], "chain_id": "A", "residue_indices": [4, 5, 6, 7]},
    ]
    res_partial = hl_config.resolve_config(config=cfg_partial, operation="run")
    assert dict(res_partial.effective["problem"]["init_sequences"]) == {"v1": "AAAA"}

    # Positive 2: empty {} and None init_sequences
    res_empty = hl_config.resolve_config(config=_minimal_base_cfg(init_mode="sequence", init_sequences={}),
        operation="run",
    )
    assert dict(res_empty.effective["problem"]["init_sequences"]) == {}

    res_none = hl_config.resolve_config(config=_minimal_base_cfg(init_mode="sequence", init_sequences=None),
        operation="run",
    )
    assert res_none.effective["problem"]["init_sequences"] is None


# ---------------------------------------------------------------------------
# 3. Active init_mode coefficient precision preflight & precedence
# ---------------------------------------------------------------------------

def test_v9_astra5_active_init_mode_param_dtype_precision_preflight() -> None:
    """Check active init_mode coefficients against actual param_dtype with zero inactive false positives."""
    # Exact boundary value: finite in float32 (max ~3.4028235e38), overflows bfloat16 (~3.39615136e38)
    bf16_overflow_fp32_ok = 3.40e38
    fp32_overflow_fp64_ok = 1e100
    secret_vid = "SECRET_INIT_VAR_V9_3311"

    # --- A. init_mode = "sequence" -> problem.init_sequence_logit ---
    for op in ("run", "score"):
        for val in (fp32_overflow_fp64_ok, -fp32_overflow_fp64_ok):
            cfg = _minimal_base_cfg(param_dtype="float32", init_mode="sequence", init_sequence_logit=val)
            with pytest.raises(HallucinationLabError) as exc_info:
                hl_config.resolve_config(config=cfg, operation=op)
            d = exc_info.value.diagnostic
            assert d.code == ErrorCode.CONFIG
            assert d.phase == "config.merged"
            assert d.field == "problem.init_sequence_logit"

    # bf16 vs fp32 vs fp64 precision split on 3.40e38
    with pytest.raises(HallucinationLabError) as exc_bf16:
        hl_config.resolve_config(config=_minimal_base_cfg(param_dtype="bfloat16", init_mode="sequence", init_sequence_logit=bf16_overflow_fp32_ok),
            operation="run",
        )
    assert exc_bf16.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_bf16.value.diagnostic.phase == "config.merged"
    assert exc_bf16.value.diagnostic.field == "problem.init_sequence_logit"

    hl_config.resolve_config(config=_minimal_base_cfg(param_dtype="float32", init_mode="sequence", init_sequence_logit=bf16_overflow_fp32_ok),
        operation="run",
    )
    hl_config.resolve_config(config=_minimal_base_cfg(param_dtype="float64", init_mode="sequence", init_sequence_logit=fp32_overflow_fp64_ok),
        operation="run",
    )

    # --- B. init_mode = "random" -> problem.init_std ---
    for op in ("run", "score"):
        cfg = _minimal_base_cfg(param_dtype="float32", init_mode="random", init_std=fp32_overflow_fp64_ok)
        with pytest.raises(HallucinationLabError) as exc_info:
            hl_config.resolve_config(config=cfg, operation=op)
        d = exc_info.value.diagnostic
        assert d.code == ErrorCode.CONFIG
        assert d.phase == "config.merged"
        assert d.field == "problem.init_std"

    with pytest.raises(HallucinationLabError) as exc_std_bf16:
        hl_config.resolve_config(config=_minimal_base_cfg(param_dtype="bfloat16", init_mode="random", init_std=bf16_overflow_fp32_ok),
            operation="run",
        )
    assert exc_std_bf16.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_std_bf16.value.diagnostic.field == "problem.init_std"

    hl_config.resolve_config(config=_minimal_base_cfg(param_dtype="float32", init_mode="random", init_std=bf16_overflow_fp32_ok),
        operation="run",
    )
    hl_config.resolve_config(config=_minimal_base_cfg(param_dtype="float64", init_mode="random", init_std=fp32_overflow_fp64_ok),
        operation="run",
    )

    # --- C. init_mode = "explicit" -> inline problem.init_vars ---
    bad_mat_fp32 = [[fp32_overflow_fp64_ok] + [0.0] * 19] + _zero_init_matrix(3)
    bad_mat_bf16 = [[bf16_overflow_fp32_ok] + [0.0] * 19] + _zero_init_matrix(3)
    with pytest.raises(HallucinationLabError) as exc_iv_fp32:
        hl_config.resolve_config(config=_minimal_base_cfg(
                param_dtype="float32",
                init_mode="explicit",
                design_vars={secret_vid: 4},
                init_vars={secret_vid: bad_mat_fp32},
            ),
            operation="run",
        )
    d_iv = exc_iv_fp32.value.diagnostic
    assert d_iv.code == ErrorCode.CONFIG
    assert d_iv.phase == "config.merged"
    assert d_iv.field == "problem.init_vars"
    assert secret_vid not in d_iv.message

    with pytest.raises(HallucinationLabError) as exc_iv_bf16:
        hl_config.resolve_config(config=_minimal_base_cfg(
                param_dtype="bfloat16",
                init_mode="explicit",
                init_vars={"v_core": bad_mat_bf16},
            ),
            operation="run",
        )
    assert exc_iv_bf16.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_iv_bf16.value.diagnostic.field == "problem.init_vars"

    hl_config.resolve_config(config=_minimal_base_cfg(param_dtype="float32", init_mode="explicit", init_vars={"v_core": bad_mat_bf16}),
        operation="run",
    )
    hl_config.resolve_config(config=_minimal_base_cfg(param_dtype="float64", init_mode="explicit", init_vars={"v_core": bad_mat_fp32}),
        operation="run",
    )

    # --- D. Active precedence / ZERO false positives on inactive fields & legal 0.0 ---
    # 1) explicit (inline or file) ignores huge unused init_std and init_sequence_logit
    hl_config.resolve_config(config=_minimal_base_cfg(
            param_dtype="bfloat16",
            init_mode="explicit",
            init_std=fp32_overflow_fp64_ok,
            init_sequence_logit=fp32_overflow_fp64_ok,
            init_vars={"v_core": _zero_init_matrix(4, 0.25)},
        ),
        operation="run",
    )
    hl_config.resolve_config(config=_minimal_base_cfg(
            param_dtype="bfloat16",
            init_mode="explicit",
            init_std=fp32_overflow_fp64_ok,
            init_sequence_logit=fp32_overflow_fp64_ok,
            init_vars_path="explicit_vars.npz",
        ),
        operation="run",
    )
    # 2) random ignores huge unused init_sequence_logit and inline init_vars
    hl_config.resolve_config(config=_minimal_base_cfg(
            param_dtype="bfloat16",
            init_mode="random",
            init_std=0.05,
            init_sequence_logit=fp32_overflow_fp64_ok,
            init_vars={"v_core": bad_mat_fp32},
        ),
        operation="run",
    )
    # 3) sequence ignores huge unused init_std and inline init_vars
    hl_config.resolve_config(config=_minimal_base_cfg(
            param_dtype="bfloat16",
            init_mode="sequence",
            init_std=fp32_overflow_fp64_ok,
            init_sequence_logit=2.0,
            init_vars={"v_core": bad_mat_fp32},
        ),
        operation="run",
    )
    # 4) legal 0.0 preserved under both random and sequence (and negative finite logit under sequence)
    hl_config.resolve_config(config=_minimal_base_cfg(param_dtype="bfloat16", init_mode="random", init_std=0.0),
        operation="run",
    )
    hl_config.resolve_config(config=_minimal_base_cfg(param_dtype="bfloat16", init_mode="sequence", init_sequence_logit=0.0),
        operation="run",
    )
    hl_config.resolve_config(config=_minimal_base_cfg(param_dtype="bfloat16", init_mode="sequence", init_sequence_logit=-2.5),
        operation="run",
    )
    # 5) empty design_vars={} skips init_vars generation (matches core/inputs.py:1923)
    hl_config.resolve_config(config=_minimal_base_cfg(
            param_dtype="bfloat16",
            init_mode="sequence",
            init_sequence_logit=fp32_overflow_fp64_ok,
            design_vars={},
        ),
        operation="score",
    )
    # 6) precision override changes active param_dtype before merged check
    with pytest.raises(HallucinationLabError) as exc_ov_down:
        hl_config.resolve_config(config=_minimal_base_cfg(param_dtype="float64", init_mode="sequence", init_sequence_logit=fp32_overflow_fp64_ok),
            overrides={"precision": {"param_dtype": "float32"}},
            operation="run",
        )
    assert exc_ov_down.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_ov_down.value.diagnostic.field == "problem.init_sequence_logit"

    hl_config.resolve_config(config=_minimal_base_cfg(param_dtype="float32", init_mode="sequence", init_sequence_logit=fp32_overflow_fp64_ok),
        overrides={"precision": {"param_dtype": "float64"}},
        operation="run",
    )


def test_v9_astra5_public_validate_init_vars_mapping_param_dtype() -> None:
    """Public validate_init_vars_mapping(..., param_dtype=...) enforces exact pure-host thresholds."""
    secret_vid = "SECRET_FILE_VAR_V9_5500"
    mat_1e100 = [[1e100] + [0.0] * 19]
    mat_bf16_over = [[3.40e38] + [0.0] * 19]
    mat_bf16_ok = [[3.38e38] + [0.0] * 19]

    # Backward-compatible default param_dtype=None accepts finite float64
    out_none = hl_config.validate_init_vars_mapping({secret_vid: mat_1e100})
    assert out_none[secret_vid][0][0] == 1e100

    # float64 accepts 1e100
    out_f64 = hl_config.validate_init_vars_mapping({secret_vid: mat_1e100}, param_dtype="float64")
    assert out_f64[secret_vid][0][0] == 1e100

    # float32 rejects 1e100 with redacted var_id, accepts 3.40e38
    with pytest.raises(HallucinationLabError) as exc_f32:
        hl_config.validate_init_vars_mapping(
            {secret_vid: mat_1e100},
            field="problem.init_vars_path",
            phase="config.inputs",
            param_dtype="float32",
        )
    d = exc_f32.value.diagnostic
    assert d.code == ErrorCode.CONFIG
    assert d.phase == "config.inputs"
    assert d.field == "problem.init_vars_path"
    assert secret_vid not in d.message
    hl_config.validate_init_vars_mapping({secret_vid: mat_bf16_over}, param_dtype="float32")

    # bfloat16 rejects 3.40e38, accepts 3.38e38
    with pytest.raises(HallucinationLabError) as exc_bf16:
        hl_config.validate_init_vars_mapping(
            {secret_vid: mat_bf16_over},
            field="problem.init_vars_path",
            phase="config.inputs",
            param_dtype="bfloat16",
        )
    assert exc_bf16.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_bf16.value.diagnostic.field == "problem.init_vars_path"
    assert secret_vid not in exc_bf16.value.diagnostic.message
    hl_config.validate_init_vars_mapping({secret_vid: mat_bf16_ok}, param_dtype="bfloat16")

    # Unsupported param_dtype rejected cleanly
    with pytest.raises(HallucinationLabError) as exc_bad_dt:
        hl_config.validate_init_vars_mapping({"v": mat_bf16_ok}, param_dtype="float16")
    assert exc_bad_dt.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_bad_dt.value.diagnostic.field == "precision.param_dtype"

    # Deterministic lexicographic selection independent of dict insertion order
    d1 = {"z_var": [[0.0] * 19 + [1e100]], "a_var": [[1e100] + [0.0] * 19]}
    d2 = {"a_var": [[1e100] + [0.0] * 19], "z_var": [[0.0] * 19 + [1e100]]}
    with pytest.raises(HallucinationLabError) as e1:
        hl_config.validate_init_vars_mapping(d1, param_dtype="float32")
    with pytest.raises(HallucinationLabError) as e2:
        hl_config.validate_init_vars_mapping(d2, param_dtype="float32")
    assert e1.value.diagnostic.message == e2.value.diagnostic.message
    assert "[0][0]" in e1.value.diagnostic.message


# ---------------------------------------------------------------------------
# 4. Mutually-exclusive override source cleanup & adjacent clears
# ---------------------------------------------------------------------------

def test_v9_astra6_mutually_exclusive_init_vars_source_provenance_and_adjacent_clears(
    tmp_path: Path,
) -> None:
    """Override-cleared mutually exclusive siblings prune ghost descendants and preserve already-None sources."""
    # A. Case 1: base has inline init_vars -> override sets init_vars_path
    cfg_inline = _minimal_base_cfg(
        init_mode="explicit",
        init_vars={"v_core": _zero_init_matrix(4, 0.1)},
    )
    res1 = hl_config.resolve_config(config=cfg_inline,
        overrides={"problem": {"init_vars_path": str(tmp_path / "alt_init.npz")}},
        base_dir=tmp_path,
        operation="run",
    )
    assert res1.effective["problem"]["init_vars"] is None
    assert res1.effective["problem"]["init_vars_path"] == str((tmp_path / "alt_init.npz").resolve())
    assert not any(k.startswith("problem.init_vars.") for k in res1.sources), (
        f"Ghost descendants remained: {[k for k in res1.sources if k.startswith('problem.init_vars.')]}"
    )
    assert res1.sources["problem.init_vars"] == "override"
    assert res1.sources["problem.init_vars_path"] == "override"
    _assert_sources_consistent_with_effective(res1)

    # B. Case 2 (reverse): base has init_vars_path -> override sets inline init_vars
    cfg_path = _minimal_base_cfg(
        init_mode="explicit",
        init_vars_path="base_init.npz",
    )
    res2 = hl_config.resolve_config(config=cfg_path,
        overrides={"problem": {"init_vars": {"v_core": _zero_init_matrix(4, 0.2)}}},
        base_dir=tmp_path,
        operation="run",
    )
    assert res2.effective["problem"]["init_vars_path"] is None
    assert res2.sources["problem.init_vars_path"] == "override"
    assert res2.sources["problem.init_vars.v_core"] == "override"
    _assert_sources_consistent_with_effective(res2)

    # C. Already-None preservation (never fabricate "override" when sibling was already None)
    # C1: base omits init_vars (default None), override sets init_vars_path
    cfg_none_def = _minimal_base_cfg(init_mode="explicit")
    res_c1 = hl_config.resolve_config(config=cfg_none_def,
        overrides={"problem": {"init_vars_path": str(tmp_path / "from_ov.npz")}},
        base_dir=tmp_path,
        operation="run",
    )
    assert res_c1.effective["problem"]["init_vars"] is None
    assert res_c1.sources["problem.init_vars"] == "default"
    assert res_c1.sources["problem.init_vars_path"] == "override"
    _assert_sources_consistent_with_effective(res_c1)

    # C2: base explicitly has init_vars=None (config), override sets init_vars_path
    cfg_none_explicit = _minimal_base_cfg(init_mode="explicit")
    cfg_none_explicit["problem"]["init_vars"] = None
    res_c2 = hl_config.resolve_config(config=cfg_none_explicit,
        overrides={"problem": {"init_vars_path": str(tmp_path / "from_ov.npz")}},
        base_dir=tmp_path,
        operation="run",
    )
    assert res_c2.effective["problem"]["init_vars"] is None
    assert res_c2.sources["problem.init_vars"] == "config"
    assert res_c2.sources["problem.init_vars_path"] == "override"
    _assert_sources_consistent_with_effective(res_c2)

    # C3: base omits init_vars_path (default None), override sets inline init_vars
    res_c3 = hl_config.resolve_config(config=_minimal_base_cfg(init_mode="explicit"),
        overrides={"problem": {"init_vars": {"v_core": _zero_init_matrix(4, 0.3)}}},
        operation="run",
    )
    assert res_c3.effective["problem"]["init_vars_path"] is None
    assert res_c3.sources["problem.init_vars_path"] == "default"
    assert res_c3.sources["problem.init_vars.v_core"] == "override"
    _assert_sources_consistent_with_effective(res_c3)

    # C4: base explicitly has init_vars_path=None (config), override sets inline init_vars
    cfg_path_none = _minimal_base_cfg(init_mode="explicit")
    cfg_path_none["problem"]["init_vars_path"] = None
    res_c4 = hl_config.resolve_config(config=cfg_path_none,
        overrides={"problem": {"init_vars": {"v_core": _zero_init_matrix(4, 0.3)}}},
        operation="run",
    )
    assert res_c4.effective["problem"]["init_vars_path"] is None
    assert res_c4.sources["problem.init_vars_path"] == "config"
    _assert_sources_consistent_with_effective(res_c4)

    # D. Adjacent null / replacement override paths leave zero ghost descendants
    # D1: problem.init_sequences = None clears nested init_sequences.<var>
    cfg_iseq = _minimal_base_cfg(init_mode="sequence", init_sequences={"v_core": "AAAA"})
    res_d1 = hl_config.resolve_config(config=cfg_iseq,
        overrides={"problem": {"init_sequences": None}},
        operation="run",
    )
    assert res_d1.effective["problem"]["init_sequences"] is None
    assert res_d1.sources["problem.init_sequences"] == "override"
    assert not any(k.startswith("problem.init_sequences.") for k in res_d1.sources)
    _assert_sources_consistent_with_effective(res_d1)

    # D2: schedule.adaptive_plateau = None & schedule.terminal_spec = None
    cfg_phased = _minimal_base_cfg()
    cfg_phased["schedule"] = {
        "kind": "phased",
        "phases": [{"phase_id": "p0", "steps": 2, "mode": "soft", "alpha": 1.0, "temperature": 1.0}],
        "adaptive_plateau": {"enabled": True, "patience": 2},
        "terminal_rule": "last_phase_end",
        "terminal_spec": {"phase_id": "term", "mode": "hard", "hard_weight": 1.0, "alpha": 1.0, "temperature": 1.0},
    }
    res_d2 = hl_config.resolve_config(config=cfg_phased,
        overrides={"schedule": {"adaptive_plateau": None, "terminal_spec": None}},
        operation="run",
    )
    assert res_d2.effective["schedule"]["adaptive_plateau"] is None
    assert res_d2.effective["schedule"]["terminal_spec"] is None
    assert res_d2.sources["schedule.adaptive_plateau"] == "override"
    assert res_d2.sources["schedule.terminal_spec"] == "override"
    assert not any(k.startswith("schedule.adaptive_plateau.") for k in res_d2.sources)
    assert not any(k.startswith("schedule.terminal_spec.") for k in res_d2.sources)
    _assert_sources_consistent_with_effective(res_d2)

    # D3: schedule.kind switched phased -> constant prunes all old phased descendants
    res_d3 = hl_config.resolve_config(config=cfg_phased,
        overrides={"schedule": {"kind": "constant", "total_steps": 2, "mode": "soft", "alpha": 1.0, "temperature": 1.0}},
        operation="run",
    )
    assert res_d3.effective["schedule"]["kind"] == "constant"
    assert not any(k.startswith("schedule.phases") or k.startswith("schedule.terminal_spec") for k in res_d3.sources)
    _assert_sources_consistent_with_effective(res_d3)

    # D4: curve -> scalar override on schedule.terminal_spec.temperature leaves zero curve ghost keys
    cfg_curve = copy.deepcopy(cfg_phased)
    cfg_curve["schedule"]["terminal_spec"]["temperature"] = {"curve": "linear", "start": 1.0, "end": 0.1}
    res_d4 = hl_config.resolve_config(config=cfg_curve,
        overrides={"schedule": {"terminal_spec": {"temperature": 0.5}}},
        operation="run",
    )
    assert res_d4.effective["schedule"]["terminal_spec"]["temperature"] == 0.5
    assert res_d4.sources["schedule.terminal_spec.temperature"] == "override"
    assert not any(k.startswith("schedule.terminal_spec.temperature.") for k in res_d4.sources)
    _assert_sources_consistent_with_effective(res_d4)

    # D5: direct problem.init_vars = None override clears nested descendants
    res_d5 = hl_config.resolve_config(config=cfg_inline,
        overrides={"problem": {"init_mode": "random", "init_vars": None}},
        operation="run",
    )
    assert res_d5.effective["problem"]["init_vars"] is None
    assert res_d5.sources["problem.init_vars"] == "override"
    assert not any(k.startswith("problem.init_vars.") for k in res_d5.sources)
    _assert_sources_consistent_with_effective(res_d5)


# ---------------------------------------------------------------------------
# 5. Unified CLI + API Stage 1 USAGE error merging & determinism
# ---------------------------------------------------------------------------

def test_v9_astra7_cli_api_unified_stage1_usage_ordering_and_safety() -> None:
    """Merge CLI + API Stage 1 USAGE errors deterministically regardless of flag order; never echo secrets."""
    secret_path = "/top/secret/v9_token_path/cfg_9944.toml"
    secret_tok = "SECRET_FLAG_VAL_V9_7733"

    # A. Flag-order-independent Stage 1 USAGE ordering across all flag permutations
    r1, _ = _parse_cli_error(["run", "--config=", "--output=", "--set", "bad"])
    r2, _ = _parse_cli_error(["run", "--set", "bad", "--output=", "--config="])
    r3, _ = _parse_cli_error(["run", "--output=", "--set", "bad", "--config="])
    assert r1["error"] == r2["error"] == r3["error"]
    assert r1["error"]["field"] == "inputs.config_path"
    assert r1["error"]["phase"] == "usage"

    # B. Empty --output= vs invalid --set (both orders) -> inputs.output_dir
    ro1, _ = _parse_cli_error(["run", "--config", "ok.toml", "--output=", "--set", "bad"])
    ro2, _ = _parse_cli_error(["run", "--set", "bad", "--output=", "--config", "ok.toml"])
    assert ro1["error"] == ro2["error"]
    assert ro1["error"]["field"] == "inputs.output_dir"
    assert ro1["error"]["phase"] == "usage"

    # C. Empty --config= vs --set duplicate collision (eval.recycle_count < inputs alphabetically,
    #    but Stage 1 sort key for --set is overrides.* > inputs.config_path)
    rc1, _ = _parse_cli_error(
        ["run", "--config=", "--output=", "--set", "eval.recycle_count=1", "--set", "eval.recycle_count=2"]
    )
    rc2, _ = _parse_cli_error(
        ["run", "--set", "eval.recycle_count=1", "--set", "eval.recycle_count=2", "--output=", "--config="]
    )
    assert rc1["error"] == rc2["error"]
    assert rc1["error"]["field"] == "inputs.config_path"

    # D. Invalid --loss-impl syntax vs invalid --set -> inputs.loss_impl
    rl1, _ = _parse_cli_error(
        ["run", "--config", "ok.toml", "--output", "out_dir", "--loss-impl=bad_no_colon", "--set", "bad"]
    )
    rl2, _ = _parse_cli_error(
        ["run", "--set", "bad", "--loss-impl=bad_no_colon", "--output", "out_dir", "--config", "ok.toml"]
    )
    assert rl1["error"] == rl2["error"]
    assert rl1["error"]["field"] == "inputs.loss_impl"

    # E. Conflicting extensions vs --loss-impl combined with --set bad -> inputs.loss_impl
    ext_conflict = ExtensionBindings(opt_loss="pkg.other:fn")
    re1, _ = _parse_cli_error(
        ["run", "--config", "ok.toml", "--output", "out_dir", "--loss-impl=pkg.cli:fn", "--set", "bad"],
        extensions=ext_conflict,
    )
    re2, _ = _parse_cli_error(
        ["run", "--set", "bad", "--loss-impl=pkg.cli:fn", "--output", "out_dir", "--config", "ok.toml"],
        extensions=ext_conflict,
    )
    assert re1["error"] == re2["error"]
    assert re1["error"]["field"] == "inputs.loss_impl"

    # F. Invalid extensions type combined with empty --config= and --set bad -> extensions
    rext, _ = _parse_cli_error(
        ["run", "--config=", "--output=", "--set", "bad"],
        extensions="not_extension_bindings",
    )
    assert rext["error"]["field"] == "extensions"

    # G. score empty --candidate= vs --set bad -> inputs.candidate_path
    rs1, _ = _parse_cli_error(["score", "--config", "ok.toml", "--candidate=", "--set", "bad"])
    rs2, _ = _parse_cli_error(["score", "--set", "bad", "--candidate=", "--config", "ok.toml"])
    assert rs1["error"] == rs2["error"]
    assert rs1["error"]["field"] == "inputs.candidate_path"

    # H. check --operation=bogus vs --set bad -> inputs.target_operation
    rb1, _ = _parse_cli_error(["check", "--operation=bogus", "--set", "bad"])
    rb2, _ = _parse_cli_error(["check", "--set", "bad", "--operation=bogus"])
    assert rb1["error"] == rb2["error"]
    assert rb1["error"]["field"] == "inputs.target_operation"

    # I. check --operation=status --run-dir= vs --set bad -> inputs.run_dir
    rst1, _ = _parse_cli_error(["check", "--operation=status", "--run-dir=", "--set", "bad"])
    rst2, _ = _parse_cli_error(["check", "--set", "bad", "--run-dir=", "--operation=status"])
    assert rst1["error"] == rst2["error"]
    assert rst1["error"]["field"] == "inputs.run_dir"

    # J. check --operation=status with unsupported --config=/secret/... + --set bad -> inputs (redacted)
    runsup1, raw_unsup1 = _parse_cli_error(
        ["check", "--operation=status", f"--config={secret_path}", "--run-dir", "rdir", "--set", "bad"]
    )
    runsup2, raw_unsup2 = _parse_cli_error(
        ["check", "--set", "bad", "--run-dir", "rdir", f"--config={secret_path}", "--operation=status"]
    )
    assert runsup1["error"] == runsup2["error"]
    assert runsup1["error"]["field"] == "inputs"
    assert secret_path not in raw_unsup1 and secret_path not in raw_unsup2

    # K. check --operation=run --output= --set bad (missing --config) -> config < inputs.output_dir < overrides
    rchk1, _ = _parse_cli_error(["check", "--operation=run", "--output=", "--set", "bad"])
    rchk2, _ = _parse_cli_error(["check", "--set", "bad", "--output=", "--operation=run"])
    assert rchk1["error"] == rchk2["error"]
    assert rchk1["error"]["field"] == "config"

    # L. Missing required flag combined with empty sibling flag:
    #    run --config= (missing --output) -> inputs.config_path (empty) < inputs.output_dir (missing)
    rm1, _ = _parse_cli_error(["run", "--config="])
    assert rm1["error"]["field"] == "inputs.config_path"
    assert rm1["error"]["phase"] == "usage"
    #    run --output= (missing --config) -> inputs.config_path (CLI missing required)
    rm2, _ = _parse_cli_error(["run", "--output="])
    assert rm2["error"]["field"] == "inputs.config_path"
    assert rm2["error"]["phase"] == "cli.usage"

    # M. Unknown flag with secret combined with empty --config= and --set bad -> cli < inputs.* < overrides, zero leak
    ru1, raw_u1 = _parse_cli_error(
        ["run", "--config=", "--output=", f"--bogus-flag={secret_tok}", "--set", "bad"]
    )
    ru2, raw_u2 = _parse_cli_error(
        ["run", "--set", "bad", f"--bogus-flag={secret_tok}", "--output=", "--config="]
    )
    assert ru1["error"] == ru2["error"]
    assert ru1["error"]["field"] == "cli"
    assert ru1["error"]["phase"] == "cli.usage"
    assert secret_tok not in raw_u1 and "--bogus-flag" not in raw_u1
    assert secret_tok not in raw_u2 and "--bogus-flag" not in raw_u2

    # N. resume empty --output= vs bad --loss-impl -> inputs.loss_impl < inputs.output_dir < inputs.snapshot_ref
    rres1, _ = _parse_cli_error(["resume", "--output=", "--loss-impl=bad_no_colon"])
    rres2, _ = _parse_cli_error(["resume", "--loss-impl=bad_no_colon", "--output="])
    assert rres1["error"] == rres2["error"]
    assert rres1["error"]["field"] == "inputs.loss_impl"

    # O. Pure --set collision keeps exact usage.overrides phase & safe known field
    rpure, _ = _parse_cli_error(
        ["run", "--config", "ok.toml", "--output", "out_dir", "--set", "eval.recycle_count=1", "--set", "eval.recycle_count=2"]
    )
    assert rpure["error"]["phase"] == "usage.overrides"
    assert rpure["error"]["field"] == "eval.recycle_count"

    # P. Legal CLI requests never carry synthetic sentinel keys and help/version remain exit 0
    req_ok = hl_cli._parse_argv_to_request(
        ["run", "--config", "ok.toml", "--output", "out_dir", "--set", "run.root_seed=11"]
    )
    assert "_cli_set_present" not in req_ok.overrides
    assert req_ok.inputs == {"config_path": "ok.toml", "output_dir": "out_dir"}
    req_no_ov = hl_cli._parse_argv_to_request(["run", "--config", "ok.toml", "--output", "out_dir"])
    assert req_no_ov.overrides == {}
    rc_h, out_h, err_h = _run_cli(["--help"])
    assert rc_h == 0 and out_h == "" and "hallucination-lab" in err_h
    rc_v, out_v, err_v = _run_cli(["--version"])
    assert rc_v == 0 and out_v == "" and "hallucination-lab " in err_v
