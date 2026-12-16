"""Config builders, canonical UTF-8 TOML encoder, and parity/immutability helpers for M4 tests.

Pure Python standard library only (zero JAX/AF3 import side effects).
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

M3_INPUT_FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "inputs"


def precision_dict(preset: str = "fp32_verification") -> dict[str, Any]:
    """Return [precision] mapping matching explicit PR1 native PrecisionPolicy presets."""
    if preset == "fp32_verification":
        return {
            "tier": "native",
            "param_dtype": "float32",
            "model_weights_storage_dtype": "float32",
            "model_compute_dtype": "float32",
            "output_dtype": "float32",
            "loss_dtype": "float32",
            "matmul_precision": "highest",
            "flash_attention_implementation": "xla",
            "use_glu_kernel": False,
            "index_dtype": "int32",
            "mask_dtype": "bool",
        }
    if preset == "fp64_unit":
        return {
            "tier": "native",
            "param_dtype": "float64",
            "model_weights_storage_dtype": "float64",
            "model_compute_dtype": "float64",
            "output_dtype": "float64",
            "loss_dtype": "float64",
            "matmul_precision": "highest",
            "flash_attention_implementation": "xla",
            "use_glu_kernel": False,
            "index_dtype": "int32",
            "mask_dtype": "bool",
        }
    if preset == "native_af3":
        return {
            "tier": "native",
            "param_dtype": "float32",
            "model_weights_storage_dtype": "native_mixed_bf16_fp32",
            "model_compute_dtype": "bfloat16",
            "output_dtype": "float32",
            "loss_dtype": "float32",
            "matmul_precision": "default",
            "flash_attention_implementation": "triton",
            "use_glu_kernel": True,
            "index_dtype": "int32",
            "mask_dtype": "bool",
        }
    raise ValueError(f"Unsupported precision preset: {preset!r}")


def make_compact_single_state_config(
    *,
    total_steps: int = 4,
    precision_preset: str = "fp32_verification",
    root_seed: int = 17,
    eval_seed: int | None = 17,
    atomic_feature_mode: str = "dynamic_argmax",
    eval_atomic_feature_mode: str = "dynamic_argmax",
    eval_rng_policy: str = "fixed",
    loss_id: str = "m4_fixture.pure_hard_loss",
    loss_version: str = "1.0.0",
    loss_params: Mapping[str, Any] | None = None,
    loss_direction: str = "minimize",
    loss_scope: str = "m4_fixture.pure_hard_v1",
    eval_loss: Mapping[str, Any] | None = None,
    optimizer_id: str = "hallucination_lab.adam",
    optimizer_version: str = "1.0.0",
    optimizer_params: Mapping[str, Any] | None = None,
    optimizer_state_version: int | None = 1,
    optimizer_restore_compatibility: str | None = None,
    learning_rate: float = 0.8,
    weights_path: str | None = None,
    template_mmcif_path: str | None = None,
    vjp_mode: str = "auto",
    return_aux_embeddings: bool = False,
    retain_distograms: bool = True,
    adaptive_plateau: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a compact 6-residue single-state config (2 fixed + 4 editable) for fast CPU tests."""
    p1_steps = max(1, total_steps // 2)
    p2_steps = total_steps - p1_steps
    phases: list[dict[str, Any]] = [
        {
            "phase_id": "p_logits",
            "steps": p1_steps,
            "mode": "logits",
            "alpha": 2.0,
            "temperature": 1.0,
            "soft_weight": 0.0,
            "hard_weight": 0.0,
            "atomic_feature_mode": atomic_feature_mode,
            "recycle_count": 0,
            "learning_rate": learning_rate,
        }
    ]
    if p2_steps > 0:
        phases.append(
            {
                "phase_id": "p_soft_to_hard",
                "steps": p2_steps,
                "mode": "soft",
                "alpha": 1.5,
                "temperature": {"start": 1.0, "end": 0.25, "curve": "linear"},
                "soft_weight": 1.0,
                "hard_weight": 0.0,
                "atomic_feature_mode": atomic_feature_mode,
                "recycle_count": 0,
                "learning_rate": learning_rate,
            }
        )

    chain_a: dict[str, Any] = {
        "kind": "protein",
        "chain_id": "A",
        "business_entity_id": "prot_a",
        "copy_index": 1,
        "sequence": "ACDEFG",
        "fixed_residues": {"0": "A", "5": "G"},
    }
    if template_mmcif_path is not None:
        chain_a["templates"] = [
            {
                "mmcif_path": template_mmcif_path,
                "query_indices": [0, 1, 2, 3, 4, 5],
                "template_indices": [0, 1, 2, 3, 4, 5],
            }
        ]

    run_section: dict[str, Any] = {
        "root_seed": root_seed,
        "vjp_mode": vjp_mode,
        "return_aux_embeddings": return_aux_embeddings,
        "retain_distograms": retain_distograms,
    }
    if eval_seed is not None:
        run_section["eval_seed"] = eval_seed

    model_section: dict[str, Any] = {
        "backend": "af3",
        "num_msa": 1024,
        "remat_pairformer": True,
        "remat_recycle": True,
    }
    if weights_path is not None:
        model_section["weights_path"] = weights_path

    eval_section: dict[str, Any] = {
        "atomic_feature_mode": eval_atomic_feature_mode,
        "recycle_count": 0,
        "rng_policy": eval_rng_policy,
    }
    if eval_loss is not None:
        eval_section["loss"] = copy.deepcopy(dict(eval_loss))

    schedule_section: dict[str, Any] = {
        "kind": "phased",
        "terminal_rule": "last_phase_end",
        "phases": phases,
    }
    if adaptive_plateau is not None:
        schedule_section["adaptive_plateau"] = copy.deepcopy(dict(adaptive_plateau))

    loss_section: dict[str, Any] = {
        "id": loss_id,
        "version": loss_version,
        "params": dict(loss_params) if loss_params is not None else {"target_contact": 0.35, "seq_weight": 0.25},
        "direction": loss_direction,
        "comparability_scope": loss_scope,
    }

    opt_section: dict[str, Any] = {
        "id": optimizer_id,
        "version": optimizer_version,
        "params": dict(optimizer_params if optimizer_params is not None else {"learning_rate": learning_rate}),
    }
    if optimizer_state_version is not None:
        opt_section["state_version"] = optimizer_state_version
    if optimizer_restore_compatibility is not None:
        opt_section["restore_compatibility"] = optimizer_restore_compatibility

    return {
        "version": 1,
        "run": run_section,
        "model": model_section,
        "precision": precision_dict(precision_preset),
        "eval": eval_section,
        "problem": {
            "init_mode": "sequence",
            "init_sequence_logit": 2.0,
            "init_sequences": {"v_core": "CDEF"},
            "design_vars": {"v_core": 4},
            "states": [
                {
                    "state_id": "state_0",
                    "token_buckets": [16],
                    "feature_seed": 11,
                    "chains": [chain_a],
                    "design_bindings": [
                        {
                            "var_id": "v_core",
                            "var_indices": [0, 1, 2, 3],
                            "chain_id": "A",
                            "residue_indices": [1, 2, 3, 4],
                        }
                    ],
                }
            ],
        },
        "schedule": schedule_section,
        "loss": loss_section,
        "optimizer": opt_section,
    }


def make_compact_multistate_config(
    *,
    total_steps: int = 4,
    precision_preset: str = "fp32_verification",
    root_seed: int = 23,
    eval_seed: int = 23,
    template_mmcif_path: str | None = None,
    user_ccd_path: str | None = None,
    loss_id: str = "m4_fixture.opt_hybrid_loss",
    loss_version: str = "1.0.0",
    loss_params: Mapping[str, Any] | None = None,
    eval_loss: Mapping[str, Any] | None = None,
    optimizer_id: str = "m4_fixture.obs_momentum",
    optimizer_version: str = "1.0.0",
    optimizer_params: Mapping[str, Any] | None = None,
    optimizer_state_version: int = 1,
    optimizer_restore_compatibility: str | None = "m4_fixture.obs_momentum:v1",
    vjp_mode: str = "two_pass",
    eval_rng_policy: str = "fixed",
    weights_path: str | None = None,
) -> dict[str, Any]:
    """Build a compact 2-state (holo protein+ligand+template & apo protein) shared-var config."""
    target_chain: dict[str, Any] = {
        "kind": "protein",
        "chain_id": "target",
        "business_entity_id": "target_ent",
        "copy_index": 1,
        "sequence": "ACDEFG",
        "fixed_residues": {"0": "A", "1": "C", "2": "D", "3": "E", "4": "F", "5": "G"},
    }
    if template_mmcif_path is not None:
        target_chain["templates"] = [
            {
                "mmcif_path": template_mmcif_path,
                "query_indices": [0, 1, 2, 3, 4, 5],
                "template_indices": [0, 1, 2, 3, 4, 5],
            }
        ]

    binder_holo = {
        "kind": "protein",
        "chain_id": "binder",
        "business_entity_id": "binder_ent",
        "copy_index": 1,
        "sequence": "GHIK",
    }
    binder_apo = {
        "kind": "protein",
        "chain_id": "binder",
        "business_entity_id": "binder_ent",
        "copy_index": 1,
        "sequence": "GHIK",
    }
    if user_ccd_path is not None:
        lig_chain: dict[str, Any] = {
            "kind": "ligand",
            "chain_id": "lig",
            "business_entity_id": "lig_ent",
            "copy_index": 1,
            "ligand_kind": "user_ccd",
            "ccd_ids": ["MY-ETOH"],
            "user_ccd_path": user_ccd_path,
        }
    else:
        lig_chain = {
            "kind": "ligand",
            "chain_id": "lig",
            "business_entity_id": "lig_ent",
            "copy_index": 1,
            "ligand_kind": "smiles",
            "smiles": "CCO",
        }

    eval_loss_cfg = dict(
        eval_loss
        or {
            "id": "m4_fixture.pure_hard_loss",
            "version": "1.0.0",
            "params": {"target_contact": 0.35, "seq_weight": 0.25},
            "direction": "minimize",
            "comparability_scope": "m4_fixture.pure_hard_v1",
        }
    )

    opt_cfg: dict[str, Any] = {
        "id": optimizer_id,
        "version": optimizer_version,
        "params": dict(optimizer_params) if optimizer_params is not None else {"lr": 0.45, "momentum": 0.5, "obs_damp": 0.05},
        "state_version": optimizer_state_version,
    }
    if optimizer_restore_compatibility is not None:
        opt_cfg["restore_compatibility"] = optimizer_restore_compatibility

    return {
        "version": 1,
        "run": {
            "root_seed": root_seed,
            "eval_seed": eval_seed,
            "vjp_mode": vjp_mode,
            "return_aux_embeddings": False,
            "retain_distograms": True,
        },
        "model": {
            "backend": "af3",
            "num_msa": 1024,
            "remat_pairformer": True,
            "remat_recycle": True,
            **({"weights_path": weights_path} if weights_path is not None else {}),
        },
        "precision": precision_dict(precision_preset),
        "eval": {
            "atomic_feature_mode": "dynamic_argmax",
            "recycle_count": 0,
            "rng_policy": eval_rng_policy,
            "loss": eval_loss_cfg,
        },
        "problem": {
            "init_mode": "sequence",
            "init_sequence_logit": 1.8,
            "init_sequences": {"v_binder": "GHIK"},
            "design_vars": {"v_binder": 4},
            "states": [
                {
                    "state_id": "holo",
                    "token_buckets": [24],
                    "feature_seed": 31,
                    "chains": [target_chain, binder_holo, lig_chain],
                    "design_bindings": [
                        {
                            "var_id": "v_binder",
                            "var_indices": [0, 1, 2, 3],
                            "chain_id": "binder",
                            "residue_indices": [0, 1, 2, 3],
                        }
                    ],
                },
                {
                    "state_id": "apo",
                    "token_buckets": [16],
                    "feature_seed": 37,
                    "chains": [binder_apo],
                    "design_bindings": [
                        {
                            "var_id": "v_binder",
                            "var_indices": [0, 1, 2, 3],
                            "chain_id": "binder",
                            "residue_indices": [0, 1, 2, 3],
                        }
                    ],
                },
            ],
        },
        "schedule": {
            "kind": "phased",
            "terminal_rule": "last_phase_end",
            "phases": [
                {
                    "phase_id": "ms_stage_1",
                    "steps": max(1, total_steps // 2),
                    "mode": "logits",
                    "alpha": 2.0,
                    "temperature": 1.0,
                    "soft_weight": 0.0,
                    "hard_weight": 0.0,
                    "atomic_feature_mode": "dynamic_argmax",
                    "recycle_count": 0,
                    "learning_rate": 0.45,
                },
                {
                    "phase_id": "ms_stage_2",
                    "steps": max(1, total_steps - max(1, total_steps // 2)),
                    "mode": "soft",
                    "alpha": 1.2,
                    "temperature": 0.6,
                    "soft_weight": 1.0,
                    "hard_weight": 0.0,
                    "atomic_feature_mode": "fixed_x",
                    "recycle_count": 0,
                    "learning_rate": 0.45,
                },
            ],
        },
        "loss": {
            "id": loss_id,
            "version": loss_version,
            "params": dict(loss_params) if loss_params is not None else {"var_l2": 0.05, "rep_weight": 0.1, "cross_state_weight": 0.5},
            "direction": "minimize",
            "comparability_scope": "m4_fixture.opt_hybrid_v1",
        },
        "optimizer": opt_cfg,
    }


def make_zero_var_score_config(
    *,
    precision_preset: str = "fp32_verification",
    loss_id: str = "m4_fixture.pure_hard_loss",
    loss_version: str = "1.0.0",
    loss_params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a zero-design-variable config valid for standalone ``score`` (M1-core-contracts §1)."""
    return {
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
            "num_msa": 1024,
            "remat_pairformer": True,
            "remat_recycle": True,
        },
        "precision": precision_dict(precision_preset),
        "eval": {
            "atomic_feature_mode": "dynamic_argmax",
            "recycle_count": 0,
            "rng_policy": "fixed",
        },
        "problem": {
            "design_vars": {},
            "states": [
                {
                    "state_id": "fixed_state",
                    "token_buckets": [16],
                    "feature_seed": 19,
                    "chains": [
                        {
                            "kind": "protein",
                            "chain_id": "A",
                            "business_entity_id": "fixed_ent",
                            "copy_index": 1,
                            "sequence": "ACDEFG",
                            "fixed_residues": {"0": "A", "1": "C", "2": "D", "3": "E", "4": "F", "5": "G"},
                        }
                    ],
                    "design_bindings": [],
                }
            ],
        },
        "loss": {
            "id": loss_id,
            "version": loss_version,
            "params": dict(loss_params) if loss_params is not None else {"target_contact": 0.35, "seq_weight": 0.25},
            "direction": "minimize",
            "comparability_scope": "m4_fixture.pure_hard_v1",
        },
    }


# ---------------------------------------------------------------------------
# Canonical UTF-8 TOML encoder (zero third-party deps)
# ---------------------------------------------------------------------------


def _toml_key(key: str) -> str:
    if key and all(c.isalnum() or c in ("_", "-") for c in key):
        return key
    return json.dumps(key, ensure_ascii=False)


def _toml_inline_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return repr(val)
    if isinstance(val, str):
        return json.dumps(val, ensure_ascii=False)
    if isinstance(val, (list, tuple)):
        return "[" + ", ".join(_toml_inline_value(x) for x in val) + "]"
    if isinstance(val, Mapping):
        items = [f"{_toml_key(str(k))} = {_toml_inline_value(v)}" for k, v in val.items() if v is not None]
        return "{ " + ", ".join(items) + " }"
    raise TypeError(f"Unsupported TOML value type: {type(val).__name__}")


def _is_table_array(val: Any) -> bool:
    return isinstance(val, list) and len(val) > 0 and all(isinstance(x, Mapping) for x in val)


def _emit_table_body(mapping: Mapping[str, Any], prefix: tuple[str, ...], lines: list[str]) -> None:
    scalars: list[tuple[str, Any]] = []
    subtables: list[tuple[str, Mapping[str, Any]]] = []
    table_arrays: list[tuple[str, list[Mapping[str, Any]]]] = []

    for k, v in mapping.items():
        if v is None:
            continue
        if isinstance(v, Mapping):
            subtables.append((str(k), v))
        elif _is_table_array(v):
            table_arrays.append((str(k), v))
        else:
            scalars.append((str(k), v))

    for k, v in scalars:
        lines.append(f"{_toml_key(k)} = {_toml_inline_value(v)}")

    for k, sub in subtables:
        path = prefix + (k,)
        if lines and lines[-1] != "":
            lines.append("")
        lines.append("[" + ".".join(_toml_key(p) for p in path) + "]")
        _emit_table_body(sub, path, lines)

    for k, items in table_arrays:
        path = prefix + (k,)
        header = ".".join(_toml_key(p) for p in path)
        for item in items:
            if lines and lines[-1] != "":
                lines.append("")
            lines.append(f"[[{header}]]")
            _emit_table_body(item, path, lines)


def dict_to_toml(cfg: Mapping[str, Any]) -> str:
    """Serialize a nested Python config dictionary to canonical UTF-8 TOML."""
    lines: list[str] = []
    _emit_table_body(cfg, (), lines)
    return "\n".join(lines).strip() + "\n"


def write_toml_config(path: Path, cfg: Mapping[str, Any]) -> Path:
    """Write ``cfg`` as UTF-8 TOML to ``path`` and return ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dict_to_toml(cfg), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Immutability & business-field parity helpers
# ---------------------------------------------------------------------------


def snapshot_tree_hashes(root: Path) -> dict[str, str]:
    """Compute relative-path -> SHA-256 map for every file under ``root``."""
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


_EPHEMERAL_KEYS = frozenset(
    {
        "request_id",
        "run_id",
        "run_dir",
        "output_dir",
        "export_manifest_path",
        "elapsed_seconds",
        "created_at_utc",
        "updated_at_utc",
        "manifest_sha256",
        "source_manifest_sha256",
        "export_digest",
        "control_request_id",
        "result_id",
        "final_result_id",
        "best_result_id",
        "state_ref",
        "snapshot_path",
        "snapshot_dir",
        "parent_run_id",
        "parent_run_dir",
        "config_path",
        "base_dir",
    }
)


def normalize_receipt_for_parity(obj: Any, *, key_name: str | None = None) -> Any:
    """Strip ONLY M1 §3 non-business fields (IDs/paths/clocks/resource stats).

    Strictly preserves config values, digests, selections, statuses, scores,
    sequences, validity flags, and diagnostic error code/phase/field/impact.
    """
    if isinstance(obj, Mapping):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            if k in _EPHEMERAL_KEYS:
                continue
            if k == "related_ids" and isinstance(v, Mapping):
                # Strip ephemeral run_id/request_id/control_request_id inside related_ids
                cleaned[k] = {
                    rk: rv
                    for rk, rv in v.items()
                    if rk not in _EPHEMERAL_KEYS
                }
                continue
            cleaned[k] = normalize_receipt_for_parity(v, key_name=k)
        return cleaned
    if isinstance(obj, list):
        return [normalize_receipt_for_parity(item, key_name=key_name) for item in obj]
    return obj


def assert_diagnostic_redacted(
    diagnostic: Mapping[str, Any],
    *,
    forbidden_substrings: Sequence[str] = (),
) -> None:
    """Verify M1 §5 diagnostic safety: no stack traces or leaked raw input/paths/secrets."""
    serialized = json.dumps(diagnostic, ensure_ascii=False)
    assert "Traceback (most recent call last)" not in serialized, f"Stack trace leaked: {serialized}"
    for secret in forbidden_substrings:
        assert secret not in serialized, f"Forbidden secret/raw input leaked in diagnostic: {secret!r}"


def make_valid_snapshot_schedule_and_rng(
    *,
    step_index: int = 0,
    total_steps: int | None = None,
    root_seed: int = 0,
    phase_id: str | None = None,
    aa_bias: Any = None,
    allowed_aa_mask: Any = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build schema-valid v1 ``(schedule_state_host, rng_state)`` via real M3/M4 serializers.

    Uses lazy imports so ``tests.m4_fixtures.configs`` remains pure-stdlib on module import.
    Returned dicts carry canonical ``schedule_digest`` and ``rep_key_digest`` for binding
    onto ``HardDecision`` in unit/integration storage fixtures.
    """
    from hallucination_lab.contracts import (
        PRNG_DERIVATION_TAG,
        SCHEMA_VERSION,
        SeqRepresentationParams,
        compute_step_rep_key_digest,
    )
    from hallucination_lab.core.schedule import (
        make_schedule_state,
        serialize_schedule_state,
    )

    s_idx = int(step_index)
    t_steps = s_idx if total_steps is None else int(total_steps)
    is_term = s_idx == t_steps
    pid = phase_id if phase_id is not None else ("terminal" if is_term else "p0")
    if is_term:
        rep_params = SeqRepresentationParams(
            mode="hard",
            alpha=1.0,
            temperature=1.0,
            soft_weight=0.0,
            hard_weight=1.0,
            aa_bias=aa_bias,
            allowed_aa_mask=allowed_aa_mask,
        )
    else:
        rep_params = SeqRepresentationParams(
            mode="soft",
            alpha=1.0,
            temperature=1.0,
            soft_weight=1.0,
            hard_weight=0.0,
            aa_bias=aa_bias,
            allowed_aa_mask=allowed_aa_mask,
        )
    sched_state = make_schedule_state(
        step_index=s_idx,
        total_steps=t_steps,
        is_terminal=is_term,
        phase_id=pid,
        rep_params=rep_params,
        atomic_feature_mode="dynamic_argmax",
        recycle_count=0,
        recycle_grad_mode="full",
        loss_params={},
        opt_params={},
        internal_state={},
    )
    sched_host = serialize_schedule_state(sched_state)
    r_seed = int(root_seed)
    rng_state = {
        "version": SCHEMA_VERSION,
        "derivation": PRNG_DERIVATION_TAG,
        "root_seed": r_seed,
        "step_index": s_idx,
        "rep_key_digest": compute_step_rep_key_digest(r_seed, s_idx),
    }
    return sched_host, rng_state
