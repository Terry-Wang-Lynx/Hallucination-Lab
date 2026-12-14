"""Targeted M4 v10 unit & CLI/config contract tests (CPU-only, pure stdlib).

Covers:
1. Deeply immutable CONFIG_SCHEMA defaults & thawed independent mutable copies (#1),
   including MappingProxyType-safe config/override merging and schema JSON export.
2. Unambiguous canonical ResolvedConfig.sources path formatting across merge, defaults,
   overrides, empty mappings, clearing/pruning, nested phases/states/reference_structures,
   literal dots/brackets/quotes/indices, and _check_immutable_overrides (#2).
3. Shared validate_path_value NUL/invalid-path enforcement across all 8 declared
   is_path=True config fields (base-before-override, non-maskable), M3 RunConfig,
   input path helpers (USAGE vs READ, zero INTERNAL), and preservation of legal OS
   paths & inline data (#3).
4. Unified CLI --set USAGE sort-key alignment in cli._parse_set_overrides.
"""

from __future__ import annotations

import copy
import dataclasses
import io
import json
import os
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Mapping

import pytest

from hallucination_lab import cli as hl_cli
from hallucination_lab import config as hl_config
from hallucination_lab.contracts import (
    ErrorCode,
    HallucinationLabError,
    ParameterSpec,
    freeze_json_value,
    thaw_json_value,
    validate_path_value,
)


# ---------------------------------------------------------------------------
# Helpers & test-only canonical source-path parser for bijective consistency
# ---------------------------------------------------------------------------

_EXAMPLE_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "examples" / "m4_example_config.toml"
)
_BARE_KEY_SCAN_RE = re.compile(r"[A-Za-z0-9_-]+")
_INT_INDEX_SCAN_RE = re.compile(r"(?:0|[1-9][0-9]*)")


def _parse_canonical_source_path(path: str) -> tuple[str | int, ...]:
    """Strictly invert config.py canonical source paths into (str | int, ...) segments."""
    assert isinstance(path, str) and path, f"Empty source path: {path!r}"
    segs: list[str | int] = []
    pos = 0
    n = len(path)
    dec = json.JSONDecoder()
    while pos < n:
        ch = path[pos]
        if ch == "[":
            pos += 1
            assert pos < n, f"Unterminated '[' in {path!r}"
            if path[pos] == '"':
                key, end = dec.raw_decode(path, pos)
                assert isinstance(key, str)
                assert end < n and path[end] == "]", f"Expected ']' after quoted key in {path!r}"
                segs.append(key)
                pos = end + 1
            else:
                m_idx = _INT_INDEX_SCAN_RE.match(path, pos)
                assert m_idx is not None, f"Invalid index in {path!r} at {pos}"
                end = m_idx.end()
                assert end < n and path[end] == "]", f"Expected ']' after index in {path!r}"
                segs.append(int(m_idx.group(0)))
                pos = end + 1
        elif ch == ".":
            assert segs, f"Leading '.' in {path!r}"
            pos += 1
            m_key = _BARE_KEY_SCAN_RE.match(path, pos)
            assert m_key is not None, f"Invalid bare segment after '.' in {path!r} at {pos}"
            segs.append(m_key.group(0))
            pos = m_key.end()
        else:
            assert not segs, f"Missing delimiter before {path[pos:]!r} in {path!r}"
            m_key = _BARE_KEY_SCAN_RE.match(path, pos)
            assert m_key is not None, f"Invalid leading bare segment in {path!r}"
            segs.append(m_key.group(0))
            pos = m_key.end()
    return tuple(segs)


def _assert_sources_bijective_with_effective(resolved: hl_config.ResolvedConfig) -> None:
    """Assert every source tag is valid and every canonical path resolves in effective."""
    allowed_tags = {"default", "config", "override"}
    for key, tag in resolved.sources.items():
        assert tag in allowed_tags, f"Bad source tag {tag!r} for {key!r}"
        segs = _parse_canonical_source_path(key)
        node: Any = resolved.effective
        for seg in segs:
            if isinstance(seg, int):
                assert isinstance(node, (list, tuple)), (
                    f"Ghost index in {key!r}: parent is {type(node).__name__}"
                )
                assert 0 <= seg < len(node), f"Out-of-bounds index in {key!r}"
                node = node[seg]
            else:
                assert isinstance(node, Mapping), (
                    f"Ghost descendant in {key!r}: parent is {type(node).__name__}"
                )
                assert seg in node, f"Missing key {seg!r} for source path {key!r}"
                node = node[seg]


def _load_example_base_cfg() -> dict[str, Any]:
    raw, _ = hl_config.load_toml_config(_EXAMPLE_CONFIG_PATH)
    return copy.deepcopy(raw)


def _minimal_base_cfg(
    *,
    loss_params: dict[str, Any] | None = None,
    include_loss_params: bool = True,
    weights_path: Any = None,
    extra_problem: dict[str, Any] | None = None,
    extra_state: dict[str, Any] | None = None,
    extra_chain: dict[str, Any] | None = None,
    schedule: dict[str, Any] | None = None,
    optimizer: dict[str, Any] | None = None,
    eval_loss: dict[str, Any] | None = None,
) -> dict[str, Any]:
    chain: dict[str, Any] = {
        "kind": "protein",
        "chain_id": "A",
        "length": 4,
    }
    if extra_chain:
        chain.update(extra_chain)
    state: dict[str, Any] = {
        "state_id": "s0",
        "chains": [chain],
        "design_bindings": [
            {
                "var_id": "v_core",
                "var_indices": [0, 1, 2, 3],
                "chain_id": "A",
                "residue_indices": [0, 1, 2, 3],
            }
        ],
    }
    if extra_state:
        state.update(extra_state)
    problem: dict[str, Any] = {
        "design_vars": {"v_core": 4},
        "states": [state],
    }
    if extra_problem:
        problem.update(extra_problem)
    loss: dict[str, Any] = {"id": "demo.loss", "version": "1.0.0"}
    if include_loss_params and loss_params is not None:
        loss["params"] = loss_params
    model: dict[str, Any] = {"backend": "af3"}
    if weights_path is not None:
        model["weights_path"] = weights_path
    cfg: dict[str, Any] = {
        "version": 1,
        "model": model,
        "loss": loss,
        "problem": problem,
        "schedule": schedule
        if schedule is not None
        else {
            "kind": "constant",
            "total_steps": 1,
            "mode": "soft",
            "alpha": 1.0,
            "temperature": 1.0,
        },
    }
    if optimizer is not None:
        cfg["optimizer"] = optimizer
    if eval_loss is not None:
        cfg["eval"] = {"loss": eval_loss}
    return cfg


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    rc = hl_cli.main(argv, stdout=out, stderr=err)
    return rc, out.getvalue(), err.getvalue()


# ---------------------------------------------------------------------------
# 1. #1 Deeply immutable CONFIG_SCHEMA defaults & thawed independent copies
# ---------------------------------------------------------------------------

def test_v10_issue1_schema_defaults_deeply_immutable_and_isolated() -> None:
    """All CONFIG_SCHEMA non-primitive defaults are deeply immutable and cannot poison future calls."""
    # Omitted loss.params cannot be polluted via CONFIG_SCHEMA defaults
    cfg_no_params = _minimal_base_cfg(include_loss_params=False)
    r1 = hl_config.resolve_config(config=cfg_no_params, operation="run")
    assert dict(r1.effective["loss"]["params"]) == {}
    assert r1.sources["loss.params"] == "default"

    lp_default = hl_config.CONFIG_SCHEMA["loss.params"].default
    assert isinstance(lp_default, MappingProxyType)
    with pytest.raises(TypeError):
        lp_default["new"] = 4  # type: ignore[index]

    r2 = hl_config.resolve_config(config=cfg_no_params, operation="run")
    assert dict(r2.effective["loss"]["params"]) == {}
    assert r2.sources["loss.params"] == "default"
    assert r2.config_digest == r1.config_digest

    # Verify every non-primitive default in CONFIG_SCHEMA is deeply immutable (no bare dict/list)
    non_prim_count = 0
    for path, spec in hl_config.CONFIG_SCHEMA.items():
        if not spec.has_default or spec.default is None or isinstance(spec.default, (bool, int, float, str)):
            continue
        non_prim_count += 1
        assert isinstance(spec.default, (MappingProxyType, tuple)), (
            f"CONFIG_SCHEMA[{path!r}].default leaked mutable type {type(spec.default).__name__}"
        )
        if isinstance(spec.default, MappingProxyType):
            with pytest.raises(TypeError):
                spec.default["poison"] = 1  # type: ignore[index]
        else:
            assert not hasattr(spec.default, "append")
            with pytest.raises(TypeError):
                spec.default[0] = "X"  # type: ignore[index]
    assert non_prim_count >= 17

    # _schema_default and _schema_defaults_map always return fresh independent mutable copies
    d1 = hl_config._schema_default("loss.params")
    d2 = hl_config._schema_default("loss.params")
    assert isinstance(d1, dict) and isinstance(d2, dict) and d1 is not d2
    d1["mutated"] = 99
    assert d2 == {} and dict(hl_config.CONFIG_SCHEMA["loss.params"].default) == {}

    a1 = hl_config._schema_default("problem.aa_alphabet")
    a2 = hl_config._schema_default("problem.aa_alphabet")
    assert isinstance(a1, list) and isinstance(a2, list) and a1 is not a2
    a1.append("X")
    assert len(a2) == 20 and len(hl_config.CONFIG_SCHEMA["problem.aa_alphabet"].default) == 20

    m1 = hl_config._schema_defaults_map("problem")
    m2 = hl_config._schema_defaults_map("problem")
    m1["design_vars"]["x"] = 5
    m1["aa_alphabet"].pop()
    assert m2["design_vars"] == {} and len(m2["aa_alphabet"]) == 20

    # Full CONFIG_SCHEMA serialization via thaw_json_value works cleanly with json.dumps (zero MappingProxy crash)
    exported_table = {
        path: {
            f.name: (thaw_json_value(getattr(spec, f.name)) if f.name == "default" else getattr(spec, f.name))
            for f in dataclasses.fields(ParameterSpec)
        }
        for path, spec in hl_config.CONFIG_SCHEMA.items()
    }
    encoded = json.dumps(exported_table, sort_keys=True, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["loss.params"]["default"] == {}
    assert len(decoded["problem.aa_alphabet"]["default"]) == 20

    # Frozen MappingProxyType/tuple inputs to resolve_config and _deep_merge_with_sources never hit deepcopy TypeError
    frozen_cfg = freeze_json_value(_minimal_base_cfg(loss_params={"a": [1, {"b": 2}]}))
    frozen_ov = freeze_json_value({"loss": {"params": {"a": [3, 4]}}})
    r_frozen = hl_config.resolve_config(config=frozen_cfg, overrides=frozen_ov, operation="run")
    assert thaw_json_value(r_frozen.effective["loss"]["params"]) == {"a": [3, 4]}
    assert r_frozen.sources["loss.params.a"] == "override"
    _assert_sources_bijective_with_effective(r_frozen)


# ---------------------------------------------------------------------------
# 2. #2 Unambiguous canonical source paths & unified merge/clear/replace rules
# ---------------------------------------------------------------------------

def test_v10_issue2_collision_free_sources_and_literal_brackets(tmp_path: Path) -> None:
    """Nested dotted/bracketed/quoted JSON keys keep distinct sources without changing effective or digest."""
    # Dotted-key vs nested-mapping collision: {"g.p": 2, "g": {"p": 1}} + override g.p = 4
    cfg_col = _minimal_base_cfg(loss_params={"g.p": 2, "g": {"p": 1}})
    res_nested_ov = hl_config.resolve_config(
        config=cfg_col,
        overrides={"loss": {"params": {"g": {"p": 4}}}},
        operation="run",
    )
    assert thaw_json_value(res_nested_ov.effective["loss"]["params"]) == {"g.p": 2, "g": {"p": 4}}
    assert res_nested_ov.sources['loss.params["g.p"]'] == "config"
    assert res_nested_ov.sources["loss.params.g.p"] == "override"
    _assert_sources_bijective_with_effective(res_nested_ov)

    # Reverse override: override literal "g.p" while nested g.p remains from config
    res_lit_ov = hl_config.resolve_config(
        config=cfg_col,
        overrides={"loss": {"params": {"g.p": 9}}},
        operation="run",
    )
    assert thaw_json_value(res_lit_ov.effective["loss"]["params"]) == {"g.p": 9, "g": {"p": 1}}
    assert res_lit_ov.sources['loss.params["g.p"]'] == "override"
    assert res_lit_ov.sources["loss.params.g.p"] == "config"
    _assert_sources_bijective_with_effective(res_lit_ov)

    # CLI parity for --set loss.params.g.p=4 against a TOML file containing {"g.p": 2, "g": {"p": 1}}
    from hallucination_lab.contracts import ExtensionBindings, LossMetadata

    class _PassthroughLoss:
        def __init__(self, params: Mapping[str, Any]) -> None:
            self.metadata = LossMetadata(
                loss_id="examples.contact_entropy_loss",
                loss_version="1.0.0",
                params=dict(params),
                direction="minimize",
                comparability_scope="examples.contact_entropy_v1",
                term_descriptions={"total": "dummy"},
            )

        def compute(self, loss_input: Any) -> Any:
            raise AssertionError("check must not execute loss")

    dummy_weights = tmp_path / "af3.bin"
    dummy_weights.write_bytes(b"placeholder")
    toml_path = tmp_path / "col_cfg.toml"
    toml_text = _EXAMPLE_CONFIG_PATH.read_text(encoding="utf-8")
    toml_text = toml_text.replace(
        "[loss.params]\ncontact_weight = 1.0\nentropy_weight = 0.05",
        '[loss.params]\n"g.p" = 2\n[loss.params.g]\np = 1',
    )
    toml_path.write_text(toml_text, encoding="utf-8")
    out_buf, err_buf = io.StringIO(), io.StringIO()
    rc = hl_cli.main(
        [
            "check",
            "--operation",
            "score",
            "--config",
            str(toml_path),
            "--var-seq",
            "binder=ACDEFGHIKLMN",
            "--set",
            f"model.weights_path={json.dumps(str(dummy_weights))}",
            "--set",
            "loss.params.g.p=4",
        ],
        extensions=ExtensionBindings(opt_loss=_PassthroughLoss({"g.p": 2, "g": {"p": 4}})),
        stdout=out_buf,
        stderr=err_buf,
    )
    assert rc == 0, f"CLI check failed: rc={rc}, err={err_buf.getvalue()}"
    assert err_buf.getvalue() == ""
    cli_receipt = json.loads(out_buf.getvalue())
    cli_cfg = cli_receipt["payload"]["resolved_config"]
    assert cli_cfg["effective"]["loss"]["params"] == {"g.p": 2, "g": {"p": 4}}
    assert cli_cfg["sources"]['loss.params["g.p"]'] == "config"
    assert cli_cfg["sources"]["loss.params.g.p"] == "override"

    # Literal "[0]", "a[0]", "0", quotes, backslashes, spaces, Unicode vs array index [0]
    tricky_params = {
        "[0]": 1,
        "a[0]": 2,
        "a": [10, 20],
        "0": 3,
        'q"\\x': 4,
        "has space": 5,
        "α": 6,
        "nested": {"[0]": 7, "0": 8},
    }
    res_tricky = hl_config.resolve_config(
        config=_minimal_base_cfg(loss_params=tricky_params),
        overrides={"loss": {"params": {"[0]": 11, "nested": {"[0]": 77}}}},
        operation="run",
    )
    assert res_tricky.sources['loss.params["[0]"]'] == "override"
    assert res_tricky.sources['loss.params["a[0]"]'] == "config"
    assert res_tricky.sources["loss.params.a"] == "config"
    assert res_tricky.sources["loss.params.0"] == "config"
    assert res_tricky.sources['loss.params["q\\"\\\\x"]'] == "config"
    assert res_tricky.sources['loss.params["has space"]'] == "config"
    assert res_tricky.sources['loss.params["\\u03b1"]'] == "config"
    assert res_tricky.sources['loss.params.nested["[0]"]'] == "override"
    assert res_tricky.sources["loss.params.nested.0"] == "config"
    _assert_sources_bijective_with_effective(res_tricky)

    # All other arbitrary-key sections: eval.loss.params, custom optimizer.params, phases[].loss_params, reference_structures
    res_multi = hl_config.resolve_config(
        config=_minimal_base_cfg(
            loss_params={"g.p": 1},
            eval_loss={"id": "demo.eval", "version": "1.0.0", "params": {"g.p": 2, "g": {"p": 1}}},
            optimizer={"id": "custom.opt", "version": "1.0.0", "params": {"g.p": 2, "g": {"p": 1}}},
            schedule={
                "kind": "phased",
                "phases": [
                    {
                        "phase_id": "p0",
                        "steps": 2,
                        "mode": "soft",
                        "alpha": 1.0,
                        "temperature": 1.0,
                        "loss_params": {"g.p": 2, "g": {"p": 1}},
                        "opt_params": {"[0]": 5},
                    }
                ],
                "terminal_spec": {
                    "phase_id": "term",
                    "mode": "hard",
                    "hard_weight": 1.0,
                    "loss_params": {"g.p": 2, "g": {"p": 1}},
                },
            },
            extra_state={
                "reference_structures": {
                    "ref.1": {
                        "coordinates_path": str(tmp_path / "ref1.npz"),
                        "metadata": {"g.p": 2, "g": {"p": 1}},
                    },
                    "[0]": {
                        "coordinates_path": str(tmp_path / "ref0.npz"),
                        "metadata": {"[0]": 9},
                    },
                }
            },
        ),
        overrides={
            "eval": {"loss": {"params": {"g": {"p": 4}}}},
            "optimizer": {"params": {"g": {"p": 4}}},
            "schedule": {"terminal_spec": {"loss_params": {"g": {"p": 4}}}},
        },
        base_dir=tmp_path,
        operation="run",
    )
    assert res_multi.sources['eval.loss.params["g.p"]'] == "config"
    assert res_multi.sources["eval.loss.params.g.p"] == "override"
    assert res_multi.sources['optimizer.params["g.p"]'] == "config"
    assert res_multi.sources["optimizer.params.g.p"] == "override"
    assert res_multi.sources['schedule.phases[0].loss_params["g.p"]'] == "config"
    assert res_multi.sources["schedule.phases[0].loss_params.g.p"] == "config"
    assert res_multi.sources['schedule.phases[0].opt_params["[0]"]'] == "config"
    assert res_multi.sources['schedule.terminal_spec.loss_params["g.p"]'] == "config"
    assert res_multi.sources["schedule.terminal_spec.loss_params.g.p"] == "override"
    assert res_multi.sources['problem.states[0].reference_structures["ref.1"].metadata["g.p"]'] == "config"
    assert res_multi.sources['problem.states[0].reference_structures["ref.1"].metadata.g.p'] == "config"
    assert res_multi.sources['problem.states[0].reference_structures["[0]"].metadata["[0]"]'] == "config"
    # Ordinary paths remain backward compatible
    assert res_multi.sources["problem.states[0].state_id"] == "config"
    assert res_multi.sources["problem.states[0].chains[0].copy_index"] == "default"
    assert res_multi.sources["schedule.phases[0].steps"] == "config"
    _assert_sources_bijective_with_effective(res_multi)


def test_v10_issue2_empty_mappings_pruning_and_immutable_keys(tmp_path: Path) -> None:
    """Empty mappings keep true provenance, defaults leave zero fake parent keys, pruning is exact, immutable checks don't false-match."""
    # Empty mapping provenance: default vs explicit base {} vs override scalar->{} vs override {} on non-empty
    r_def = hl_config.resolve_config(config=_minimal_base_cfg(include_loss_params=False), operation="run")
    assert r_def.sources["loss.params"] == "default"
    assert "optimizer.params" not in r_def.sources  # built-in Adam materialized real leaf params
    assert r_def.sources["optimizer.params.b1"] == "default"
    _assert_sources_bijective_with_effective(r_def)

    r_base_empty = hl_config.resolve_config(config=_minimal_base_cfg(loss_params={}), operation="run")
    assert r_base_empty.sources["loss.params"] == "config"
    _assert_sources_bijective_with_effective(r_base_empty)

    r_sc_to_empty = hl_config.resolve_config(
        config=_minimal_base_cfg(loss_params={"x": 1, "y": {"a": 2}}),
        overrides={"loss": {"params": {"x": {}, "y": {}}}},
        operation="run",
    )
    assert r_sc_to_empty.sources["loss.params.x"] == "override"
    assert r_sc_to_empty.sources["loss.params.y.a"] == "config"
    assert "loss.params.y" not in r_sc_to_empty.sources
    _assert_sources_bijective_with_effective(r_sc_to_empty)

    # Empty adaptive_plateau {} materializes defaults without leaving a stale parent key
    r_ap = hl_config.resolve_config(
        config=_minimal_base_cfg(
            schedule={
                "kind": "constant",
                "total_steps": 1,
                "mode": "soft",
                "alpha": 1.0,
                "temperature": 1.0,
                "adaptive_plateau": {},
            }
        ),
        operation="run",
    )
    assert "schedule.adaptive_plateau" not in r_ap.sources
    assert r_ap.sources["schedule.adaptive_plateau.patience"] == "default"
    _assert_sources_bijective_with_effective(r_ap)

    # Pruning mutually exclusive init_vars with dotted & bracketed var IDs leaves zero ghosts and keeps init_vars_path
    zero_mat = [[0.0] * 20 for _ in range(4)]
    cfg_iv = _minimal_base_cfg(
        extra_problem={
            "design_vars": {"v.1": 4, "[0]": 4, "v_core": 4},
            "init_mode": "explicit",
            "init_vars": {"v.1": zero_mat, "[0]": zero_mat, "v_core": zero_mat},
        }
    )
    r_prune = hl_config.resolve_config(
        config=cfg_iv,
        overrides={"problem": {"init_vars_path": str(tmp_path / "iv.npz")}},
        base_dir=tmp_path,
        operation="run",
    )
    assert r_prune.effective["problem"]["init_vars"] is None
    assert r_prune.sources["problem.init_vars"] == "override"
    assert r_prune.sources["problem.init_vars_path"] == "override"
    assert not any(k.startswith(("problem.init_vars.", "problem.init_vars[")) for k in r_prune.sources)
    _assert_sources_bijective_with_effective(r_prune)

    # Adversarial _prune_source_descendants boundary check (literal dots, brackets, quotes, backslashes)
    adv_sources = {
        'loss.params["a.b"].p': "config",
        'loss.params["a.b"]["c.d"]': "config",
        'loss.params["a.b"][0]': "config",
        'loss.params["a.b\\"].p"]': "config",
        'loss.params["a.b"]': "config",
        'problem["init_vars.x"]': "config",
        "problem.init_vars_path": "override",
    }
    pruned = hl_config._prune_source_descendants(adv_sources, 'loss.params["a.b"]')
    assert set(pruned) == {
        'loss.params["a.b"].p',
        'loss.params["a.b"]["c.d"]',
        'loss.params["a.b"][0]',
    }
    assert 'loss.params["a.b\\"].p"]' in adv_sources
    assert 'loss.params["a.b"]' in adv_sources
    assert 'problem["init_vars.x"]' in adv_sources
    assert "problem.init_vars_path" in adv_sources

    # _check_immutable_overrides must NOT mistake literal "loss.id" / eval["loss.id"] for immutable nested paths
    base_ok = _minimal_base_cfg(loss_params={"a": 1})
    with pytest.raises(HallucinationLabError) as ei_top:
        hl_config.resolve_config(config=base_ok, overrides={"loss.id": "x"}, operation="run")
    assert ei_top.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_top.value.diagnostic.phase == "config.overrides"
    assert ei_top.value.diagnostic.field == "overrides"
    assert "Unknown configuration field" in ei_top.value.diagnostic.message

    with pytest.raises(HallucinationLabError) as ei_eval:
        hl_config.resolve_config(config=base_ok, overrides={"eval": {"loss.id": "x"}}, operation="run")
    assert ei_eval.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_eval.value.diagnostic.phase == "config.overrides"
    assert ei_eval.value.diagnostic.field == "eval"
    assert "Unknown configuration field" in ei_eval.value.diagnostic.message

    # True nested immutable paths remain rejected as immutable
    with pytest.raises(HallucinationLabError) as ei_real:
        hl_config.resolve_config(config=base_ok, overrides={"loss": {"id": "other"}}, operation="run")
    assert ei_real.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_real.value.diagnostic.field == "loss.id"
    assert "cannot be changed via overrides" in ei_real.value.diagnostic.message


# ---------------------------------------------------------------------------
# 3. #3 Declared path NUL/invalid validation, non-maskable base, legal paths/inline
# ---------------------------------------------------------------------------

def test_v10_issue3_cli_and_all_declared_config_paths_reject_nul_without_masking(
    tmp_path: Path,
) -> None:
    """All 8 declared is_path=True fields fail at config.base/config.overrides (never INTERNAL or masked)."""
    # NUL-byte CLI path override: --set 'model.weights_path="bad\u0000path"'
    rc, out, err = _run_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(_EXAMPLE_CONFIG_PATH),
            "--set",
            'model.weights_path="bad\\u0000path"',
        ]
    )
    assert rc == 2, f"Expected CONFIG exit 2, got rc={rc}, err={err}"
    assert out == ""
    rec = json.loads(err)
    assert rec["error"]["code"] == "CONFIG"
    assert rec["error"]["phase"] == "config.overrides"
    assert rec["error"]["field"] == "model.weights_path"
    assert "bad" not in rec["error"]["message"]

    ok_path = str(tmp_path / "valid.dat")
    zero_mat = [[0.0] * 20 for _ in range(4)]

    # All 8 CONFIG_SCHEMA is_path=True fields: base NUL must fail at config.base even with valid overrides!
    cases: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
        (
            "model.weights_path",
            _minimal_base_cfg(weights_path="bad\x00weights.bin"),
            {"model": {"weights_path": ok_path}},
        ),
        (
            "problem.init_vars_path",
            _minimal_base_cfg(extra_problem={"init_mode": "explicit", "init_vars_path": "bad\x00iv.npz"}),
            {"problem": {"init_vars_path": ok_path}},
        ),
        (
            "problem.init_vars_path",
            _minimal_base_cfg(extra_problem={"init_mode": "explicit", "init_vars_path": "bad\x00iv.npz"}),
            {"problem": {"init_vars": {"v_core": zero_mat}}},
        ),
        (
            "problem.states[0].user_ccd_path",
            _minimal_base_cfg(extra_state={"user_ccd_path": "bad\x00ccd.cif"}),
            {"problem": {"states": _minimal_base_cfg()["problem"]["states"]}},
        ),
        (
            "problem.states[0].chains[0].unpaired_msa_path",
            _minimal_base_cfg(extra_chain={"unpaired_msa_path": "bad\x00u.a3m"}),
            {"problem": {"states": _minimal_base_cfg()["problem"]["states"]}},
        ),
        (
            "problem.states[0].chains[0].paired_msa_path",
            _minimal_base_cfg(extra_chain={"paired_msa_path": "bad\x00p.a3m"}),
            {"problem": {"states": _minimal_base_cfg()["problem"]["states"]}},
        ),
        (
            "problem.states[0].chains[0].user_ccd_path",
            _minimal_base_cfg(
                extra_problem={"design_vars": {}},
                extra_state={
                    "chains": [
                        {"kind": "protein", "chain_id": "A", "sequence": "AAAA"},
                        {"kind": "ligand", "chain_id": "L", "ligand_kind": "user_ccd", "ccd_ids": ["LIG1"], "user_ccd_path": "bad\x00lig.cif"},
                    ],
                    "design_bindings": [],
                },
            ),
            {"problem": {"states": _minimal_base_cfg()["problem"]["states"]}},
        ),
        (
            "problem.states[0].chains[0].templates[0].mmcif_path",
            _minimal_base_cfg(
                extra_chain={
                    "templates": [
                        {"mmcif_path": "bad\x00tpl.cif", "query_indices": [0], "template_indices": [0]}
                    ]
                }
            ),
            {"problem": {"states": _minimal_base_cfg()["problem"]["states"]}},
        ),
        (
            "problem.states[0].reference_structures.<name>.coordinates_path",
            _minimal_base_cfg(
                extra_state={
                    "reference_structures": {
                        "ref_a": {"coordinates_path": "bad\x00ref.npz"},
                    }
                }
            ),
            {"problem": {"states": _minimal_base_cfg()["problem"]["states"]}},
        ),
    ]
    # Note: ligand case above has ligand at chain index 1
    cases[6] = ("problem.states[0].chains[1].user_ccd_path", cases[6][1], cases[6][2])

    for expected_field, base_cfg, mask_override in cases:
        with pytest.raises(HallucinationLabError) as ei:
            hl_config.resolve_config(
                config=base_cfg,
                overrides=mask_override,
                base_dir=tmp_path,
                operation="run",
            )
        diag = ei.value.diagnostic
        assert diag.code == ErrorCode.CONFIG, f"{expected_field}: got {diag}"
        assert diag.phase == "config.base", f"{expected_field}: base error masked or wrong phase: {diag}"
        assert diag.field == expected_field, f"expected {expected_field!r}, got {diag.field!r}"
        assert "bad" not in diag.message

    # Verify deterministic sort_key on reference_structures.<name>.coordinates_path vs atom_mask
    cfg_ref_sort = _minimal_base_cfg(
        extra_state={
            "reference_structures": {
                "a_ref": {"coordinates_path": "bad\x00a.npz"},
                "b_ref": {"coordinates": [[0.0, 0.0, 0.0]]},  # missing atom_mask
            }
        }
    )
    with pytest.raises(HallucinationLabError) as ei_rs:
        hl_config.resolve_config(config=cfg_ref_sort, base_dir=tmp_path, operation="run")
    assert ei_rs.value.diagnostic.field == "problem.states[0].reference_structures.<name>.coordinates_path"


def test_v10_issue3_input_paths_m3_run_config_and_legal_paths_preserved(tmp_path: Path) -> None:
    """Entry path helpers report USAGE on invalid paths, READ on I/O errors; legal OS paths & inline data stay allowed."""
    # Entry path helpers: NUL / empty / non-str PathLike -> USAGE (never bare ValueError / INTERNAL)
    class _BytesPath:
        def __fspath__(self) -> bytes:
            return b"/tmp/bytes_path"

    for bad_path in ("bad\x00path", "   ", _BytesPath(), True, "bad\ud800surrogate"):
        for fn in (
            lambda p=bad_path: hl_config.check_path_readable(p, field="inputs.run_dir", expect_dir=True),
            lambda p=bad_path: hl_config.read_bytes_strict(p, field="inputs.config_path"),
            lambda p=bad_path: hl_config.load_toml_config(p),
            lambda p=bad_path: hl_config.resolve_config(config=_minimal_base_cfg(), base_dir=p, operation="run"),
        ):
            with pytest.raises(HallucinationLabError) as ei:
                fn()
            assert ei.value.diagnostic.code == ErrorCode.USAGE, f"bad_path={bad_path!r} got {ei.value.diagnostic}"

    # Real I/O missing/directory errors remain READ
    with pytest.raises(HallucinationLabError) as ei_miss:
        hl_config.check_path_readable(tmp_path / "does_not_exist.toml", field="inputs.config_path")
    assert ei_miss.value.diagnostic.code == ErrorCode.READ
    assert ei_miss.value.diagnostic.related_ids.get("reason") == "missing"

    with pytest.raises(HallucinationLabError) as ei_dir:
        hl_config.read_bytes_strict(tmp_path, field="inputs.config_path")
    assert ei_dir.value.diagnostic.code == ErrorCode.READ
    assert ei_dir.value.diagnostic.related_ids.get("reason") == "not_a_file"

    # M3 RunConfig / resolve_run_config rejects NUL in model_weights_path as CONFIG
    with pytest.raises(HallucinationLabError) as ei_m3:
        hl_config.resolve_run_config({"model_weights_path": "bad\x00weights"})
    assert ei_m3.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_m3.value.diagnostic.field == "model_weights_path"

    # Positive: legal OS paths with spaces, Unicode, brackets, dots, relative segments, PathLike are ACCEPTED
    legal_rel = Path("dir with space") / "模型 [v1]" / "weights.v1.bin"
    raw_ok, reason_ok = validate_path_value(legal_rel)
    assert reason_ok is None and raw_ok == os.fspath(legal_rel)

    res_legal = hl_config.resolve_config(
        config=_minimal_base_cfg(
            weights_path=legal_rel,
            loss_params={"inline_note": "line1\nline2\t[0] unicode=α"},
            extra_chain={
                "unpaired_msa": ">query\nAAAA\n",
                "templates": [{"mmcif": "data_tpl\n#\n", "query_indices": [0], "template_indices": [0]}],
            },
        ),
        base_dir=tmp_path,
        operation="run",
    )
    assert res_legal.effective["model"]["weights_path"] == os.path.abspath(str(tmp_path / legal_rel))
    assert res_legal.effective["loss"]["params"]["inline_note"] == "line1\nline2\t[0] unicode=α"
    assert res_legal.effective["problem"]["states"][0]["chains"][0]["unpaired_msa"] == ">query\nAAAA\n"
    _assert_sources_bijective_with_effective(res_legal)


# ---------------------------------------------------------------------------
# 4. CLI Stage 1/3 NUL parity & zero heavy imports
# ---------------------------------------------------------------------------

def test_v10_cli_nul_base_toml_not_masked_by_override(tmp_path: Path) -> None:
    """CLI check reports base TOML NUL path at config.base even when --set overrides it."""
    bad_toml = tmp_path / "bad_base_nul.toml"
    toml_text = _EXAMPLE_CONFIG_PATH.read_text(encoding="utf-8").replace(
        "[model]\nbackend = \"af3\"",
        '[model]\nbackend = "af3"\nweights_path = "bad\\u0000base.bin"',
    )
    bad_toml.write_text(toml_text, encoding="utf-8")
    good_weights = tmp_path / "good.bin"
    good_weights.write_bytes(b"ok")

    rc, out, err = _run_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(bad_toml),
            "--set",
            f"model.weights_path={json.dumps(str(good_weights))}",
        ]
    )
    assert rc == 2 and out == ""
    rec = json.loads(err)
    assert rec["error"]["code"] == "CONFIG"
    assert rec["error"]["phase"] == "config.base"
    assert rec["error"]["field"] == "model.weights_path"
    assert "bad" not in rec["error"]["message"]
