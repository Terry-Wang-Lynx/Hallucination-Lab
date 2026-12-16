"""M4 v7 host metadata validation & deep immutable nested JSON tests."""

from __future__ import annotations

import copy
from enum import Enum
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import MappingProxyType
from typing import Any, Mapping

import pytest

from hallucination_lab.contracts import (
    DesignGrads,
    DesignSpace,
    DesignVars,
    Diagnostic,
    DiffDeclaration,
    DistogramOutput,
    ErrorCode,
    ExtensionBindings,
    ExtensionRef,
    HallucinationLabError,
    LossInput,
    LossMetadata,
    LossOutput,
    OptimizerMetadata,
    OptimizerState,
    PrecisionPolicy,
    Request,
    RequestStatus,
    RunStatus,
    StateForwardOutput,
    StepObs,
)
from hallucination_lab.core.loss import (
    check_loss_comparability,
    validate_loss_metadata,
    validate_loss_protocol,
)


class _SampleStrEnum(str, Enum):
    ALPHA = "alpha"


class _SampleIntEnum(int, Enum):
    ONE = 1


def _assert_deeply_frozen(value: Any) -> None:
    if isinstance(value, Mapping):
        assert isinstance(value, MappingProxyType), f"Expected MappingProxyType, got {type(value).__name__}"
        for val in value.values():
            _assert_deeply_frozen(val)
    elif isinstance(value, (list, tuple)):
        assert isinstance(value, tuple), f"Expected tuple, got {type(value).__name__}"
        for item in value:
            _assert_deeply_frozen(item)


# ---------------------------------------------------------------------------
# Real custom Loss & Optimizer with deeply nested finite JSON params
# ---------------------------------------------------------------------------

NESTED_LOSS_PARAMS: dict[str, Any] = {
    "weights": {"contact": 1.0, "entropy": 0.05, "nested_flags": {"enabled": True, "skip": False}},
    "schedule_hints": [{"phase": "init", "scale": 1.0}, {"phase": "refine", "scale": 0.5}],
    "optional_note": None,
    "empty_map": {},
    "empty_list": [],
}

NESTED_OPTIMIZER_PARAMS: dict[str, Any] = {
    "step_cfg": {"learning_rate": 0.08, "momentum": 0.25, "flags": {"nesterov": False, "clip": True}},
    "groups": [{"name": "binder", "lr_mult": 1.0}, {"name": "aux", "lr_mult": 0.5}],
    "note": None,
    "empty_map": {},
}


class NestedParamsCustomLoss:
    """Real custom LossProtocol using deeply nested finite JSON metadata params."""

    def __init__(self, **params: Any) -> None:
        raw_params = copy.deepcopy(NESTED_LOSS_PARAMS) if not params else copy.deepcopy(params)
        self._contact_weight = float(raw_params["weights"]["contact"])
        self._entropy_weight = float(raw_params["weights"]["entropy"])
        self._use_entropy = bool(raw_params["weights"]["nested_flags"]["enabled"])
        self._scale = float(raw_params["schedule_hints"][0]["scale"])
        self._metadata = LossMetadata(
            loss_id="tests.v7.nested_params_loss",
            loss_version="1.0.0",
            params=raw_params,
            term_descriptions={
                "neg_contact": "Negative mean contact probability over valid pairs.",
                "seq_entropy": "Optional differentiable sequence entropy term.",
            },
            direction="minimize",
            comparability_scope="tests.v7.nested_params_loss.v1",
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )

    @property
    def metadata(self) -> LossMetadata:
        return self._metadata

    def compute(self, loss_input: LossInput) -> LossOutput:
        import jax.numpy as jnp

        state_ids = sorted(loss_input.states.keys())
        first_cp = loss_input.states[state_ids[0]].distogram.contact_probs
        target_dtype = jnp.float64 if first_cp.dtype == jnp.float64 else jnp.float32

        contact_terms = []
        for sid in state_ids:
            view = loss_input.states[sid]
            cp = view.distogram.contact_probs.astype(target_dtype)
            mask = view.distogram.pair_valid_mask.astype(target_dtype)
            denom = jnp.maximum(jnp.sum(mask), jnp.asarray(1.0, dtype=target_dtype))
            contact_terms.append(-jnp.sum(cp * mask) / denom)
        neg_contact = sum(contact_terms) / jnp.asarray(max(1, len(contact_terms)), dtype=target_dtype)

        if self._use_entropy and loss_input.seq_rep is not None:
            ent_vals = []
            for vid in sorted(loss_input.seq_rep.probs.keys()):
                p = jnp.clip(loss_input.seq_rep.probs[vid].astype(target_dtype), 1e-8, 1.0)
                ent_vals.append(-jnp.mean(jnp.sum(p * jnp.log(p), axis=-1)))
            seq_entropy = (
                sum(ent_vals) / jnp.asarray(len(ent_vals), dtype=target_dtype)
                if ent_vals
                else jnp.asarray(0.0, dtype=target_dtype)
            )
        else:
            seq_entropy = jnp.asarray(0.0, dtype=target_dtype)

        total = jnp.asarray(self._scale, dtype=target_dtype) * (
            jnp.asarray(self._contact_weight, dtype=target_dtype) * neg_contact
            + jnp.asarray(self._entropy_weight, dtype=target_dtype) * seq_entropy
        )
        return LossOutput(
            total_loss=total,
            terms={"neg_contact": neg_contact, "seq_entropy": seq_entropy},
            metadata=self._metadata,
        )


def build_nested_params_loss(**params: Any) -> NestedParamsCustomLoss:
    return NestedParamsCustomLoss(**params)


class NestedParamsCustomOptimizer:
    """Real custom OptimizerProtocol using deeply nested finite JSON metadata params."""

    def __init__(self, **params: Any) -> None:
        raw_params = copy.deepcopy(NESTED_OPTIMIZER_PARAMS) if not params else copy.deepcopy(params)
        self._lr = float(raw_params["step_cfg"]["learning_rate"])
        self._momentum = float(raw_params["step_cfg"]["momentum"])
        self._lr_mult = float(raw_params["groups"][0]["lr_mult"])
        self._metadata = OptimizerMetadata(
            optimizer_id="tests.v7.nested_params_opt",
            optimizer_version="1.0.0",
            state_version=1,
            params=raw_params,
            restore_compatibility="tests.v7.nested_params_opt:v1",
        )

    @property
    def metadata(self) -> OptimizerMetadata:
        return self._metadata

    def init(
        self,
        design_vars: DesignVars,
        design_space: DesignSpace,
        precision_policy: PrecisionPolicy,
    ) -> OptimizerState:
        import jax.numpy as jnp

        dtype = jnp.dtype(precision_policy.param_dtype)
        vel = {vid: jnp.zeros((length, 20), dtype=dtype) for vid, length in sorted(design_space.vars.items())}
        return OptimizerState(
            optimizer_id=self._metadata.optimizer_id,
            optimizer_version=self._metadata.optimizer_version,
            state_version=self._metadata.state_version,
            step=0,
            payload=MappingProxyType(
                {
                    "velocity": vel,
                    "space_digest": design_space.space_digest,
                    "alphabet_digest": design_space.alphabet_digest,
                    "precision_policy_digest": precision_policy.policy_digest,
                    "param_dtype": precision_policy.param_dtype,
                }
            ),
        )

    def step(
        self,
        design_vars: DesignVars,
        grads: DesignGrads,
        state: OptimizerState,
        sched_opt_params: Mapping[str, Any],
        rng_key: Any,
        *,
        obs: StepObs | None = None,
    ) -> tuple[dict[str, Any], OptimizerState, dict[str, Any]]:
        import jax.numpy as jnp

        del rng_key, obs
        raw_lr = float(sched_opt_params.get("learning_rate", self._lr))
        eff_lr = raw_lr * self._lr_mult
        new_vars: dict[str, Any] = {}
        new_vel: dict[str, Any] = {}
        for vid in sorted(design_vars.keys()):
            v = design_vars[vid]
            g = grads[vid]
            dtype = v.dtype
            vel_next = (
                jnp.asarray(self._momentum, dtype=dtype) * state.payload["velocity"][vid].astype(dtype) + g
            ).astype(dtype)
            new_vel[vid] = vel_next
            new_vars[vid] = (v - jnp.asarray(eff_lr, dtype=dtype) * vel_next).astype(dtype)
        new_state = OptimizerState(
            optimizer_id=self._metadata.optimizer_id,
            optimizer_version=self._metadata.optimizer_version,
            state_version=self._metadata.state_version,
            step=state.step + 1,
            payload=MappingProxyType(
                {
                    "velocity": new_vel,
                    "space_digest": state.payload["space_digest"],
                    "alphabet_digest": state.payload["alphabet_digest"],
                    "precision_policy_digest": state.payload["precision_policy_digest"],
                    "param_dtype": state.payload["param_dtype"],
                }
            ),
        )
        return new_vars, new_state, {"effective_lr": eff_lr}

    def serialize_state(self, state: OptimizerState) -> Mapping[str, Any]:
        import numpy as np

        vel_host = {
            vid: np.asarray(arr).tolist()
            for vid, arr in sorted(state.payload["velocity"].items())
        }
        payload = {
            "optimizer_id": state.optimizer_id,
            "optimizer_version": state.optimizer_version,
            "state_version": state.state_version,
            "step": int(state.step),
            "space_digest": state.payload["space_digest"],
            "alphabet_digest": state.payload["alphabet_digest"],
            "precision_policy_digest": state.payload["precision_policy_digest"],
            "param_dtype": state.payload["param_dtype"],
            "velocity": vel_host,
        }
        json.dumps(payload, allow_nan=False)
        return payload

    def deserialize_state(
        self,
        host_payload: Mapping[str, Any],
        design_space: DesignSpace,
        precision_policy: PrecisionPolicy,
    ) -> OptimizerState:
        import jax.numpy as jnp

        if (
            host_payload.get("optimizer_id") != self._metadata.optimizer_id
            or host_payload.get("optimizer_version") != self._metadata.optimizer_version
            or isinstance(host_payload.get("state_version"), bool)
            or host_payload.get("state_version") != self._metadata.state_version
            or host_payload.get("space_digest") != design_space.space_digest
            or host_payload.get("alphabet_digest") != design_space.alphabet_digest
            or host_payload.get("precision_policy_digest") != precision_policy.policy_digest
        ):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="optimizer.deserialize",
                    field="optimizer_state",
                    impact="Serialized optimizer state header disagrees with active context.",
                    message="NestedParamsCustomOptimizer header mismatch.",
                )
            )
        dtype = jnp.dtype(precision_policy.param_dtype)
        vel = {
            vid: jnp.asarray(host_payload["velocity"][vid], dtype=dtype)
            for vid in sorted(design_space.vars.keys())
        }
        return OptimizerState(
            optimizer_id=self._metadata.optimizer_id,
            optimizer_version=self._metadata.optimizer_version,
            state_version=self._metadata.state_version,
            step=int(host_payload["step"]),
            payload=MappingProxyType(
                {
                    "velocity": vel,
                    "space_digest": design_space.space_digest,
                    "alphabet_digest": design_space.alphabet_digest,
                    "precision_policy_digest": precision_policy.policy_digest,
                    "param_dtype": precision_policy.param_dtype,
                }
            ),
        )


def build_nested_params_optimizer(**params: Any) -> NestedParamsCustomOptimizer:
    return NestedParamsCustomOptimizer(**params)


class _TinyLoadedParams:
    def __init__(self, precision_policy: PrecisionPolicy) -> None:
        self.model_digest = "v7_meta_test_model_digest_v1"
        self.weights_digest = "v7_meta_test_weights_digest_v1"
        self.precision_policy = precision_policy


class _TinyCpuAdapter:
    """Fast deterministic differentiable CPU adapter for public API metadata round-trip tests."""

    def __init__(self, *, precision_policy: PrecisionPolicy | None = None) -> None:
        self.precision_policy = precision_policy or PrecisionPolicy.native_af3()
        self.loaded_params = _TinyLoadedParams(self.precision_policy)
        self.num_msa = 1024
        self.remat_pairformer = True
        self.remat_recycle = True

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
        import jax
        import jax.numpy as jnp

        del rng_key, return_aux_embeddings
        out_dtype = jnp.dtype(self.precision_policy.output_dtype)
        work_dtype = jnp.float64 if out_dtype == jnp.float64 else jnp.float32
        n_tok = int(feats_s.num_tokens)
        t_seq = feats_s.aatype_feat[:n_tok, :20].astype(work_dtype)
        aa_weights = jnp.linspace(-0.5, 0.5, 20, dtype=work_dtype)
        tok_bias = jnp.sum(t_seq * aa_weights[None, :], axis=-1)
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
            aux_outputs={},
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


def _make_nested_test_config(*, steps: int = 3) -> dict[str, Any]:
    return {
        "version": 1,
        "run": {
            "root_seed": 11,
            "eval_seed": 11,
            "vjp_mode": "auto",
            "retain_distograms": True,
        },
        "model": {
            "backend": "af3",
            "num_msa": 1024,
        },
        "precision": {
            "tier": "native",
        },
        "eval": {
            "atomic_feature_mode": "dynamic_argmax",
            "recycle_count": 0,
            "rng_policy": "fixed",
            "loss": {
                "id": "tests.v7.nested_params_loss",
                "version": "1.0.0",
                "params": copy.deepcopy(NESTED_LOSS_PARAMS),
                "direction": "minimize",
                "comparability_scope": "tests.v7.nested_params_loss.v1",
            },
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
            "learning_rate": 0.08,
        },
        "loss": {
            "id": "tests.v7.nested_params_loss",
            "version": "1.0.0",
            "params": copy.deepcopy(NESTED_LOSS_PARAMS),
            "direction": "minimize",
            "comparability_scope": "tests.v7.nested_params_loss.v1",
        },
        "optimizer": {
            "id": "tests.v7.nested_params_opt",
            "version": "1.0.0",
            "state_version": 1,
            "restore_compatibility": "tests.v7.nested_params_opt:v1",
            "params": copy.deepcopy(NESTED_OPTIMIZER_PARAMS),
        },
    }


# ---------------------------------------------------------------------------
# 1. Deep Nested Finite JSON & Immutability Preservation
# ---------------------------------------------------------------------------


def test_v7_loss_metadata_deep_nested_finite_json_and_immutability() -> None:
    """LossMetadata + core.loss validators accept deep finite JSON and keep deep immutability."""
    src_params: dict[str, Any] = {
        "inner": {"k": 1, "scale": 0.25, "big": 10**320, "flag": True, "off": False, "none": None},
        "items": [{"nested": ["a", 2, 3.5]}, [], {}],
    }
    meta = LossMetadata(
        loss_id="custom.nested_loss",
        loss_version="1.2.3",
        params=src_params,
        term_descriptions={"main": "Primary loss term"},
        direction="minimize",
        comparability_scope="custom.scope.v1",
    )

    _assert_deeply_frozen(meta.params)
    src_params["inner"]["k"] = 999
    src_params["items"].append("mutated")
    assert meta.params["inner"]["k"] == 1
    assert len(meta.params["items"]) == 3
    with pytest.raises(TypeError):
        meta.params["inner"]["k"] = 2  # type: ignore[index]
    with pytest.raises(TypeError):
        meta.params["items"][0]["nested"] = ()  # type: ignore[index]

    validate_loss_metadata(meta)
    _assert_deeply_frozen(meta.params)

    loss_obj = build_nested_params_loss()
    got_meta = validate_loss_protocol(loss_obj)
    assert got_meta is loss_obj.metadata
    _assert_deeply_frozen(got_meta.params)


def test_v7_optimizer_metadata_deep_nested_finite_json_and_immutability() -> None:
    """OptimizerMetadata + core.optimizer.validate_optimizer_protocol accept deep finite JSON & keep immutability."""
    from hallucination_lab.core.optimizer import (
        AdamOptimizer,
        SGDOptimizer,
        validate_optimizer_protocol,
    )

    src_params: dict[str, Any] = {
        "schedule": {"warmup": 5, "decay": 0.9, "big": 10**320, "enabled": True, "note": None},
        "groups": [{"name": "g0", "bounds": [0.0, 1.0]}, {}],
    }
    opt_meta = OptimizerMetadata(
        optimizer_id="custom.nested_opt",
        optimizer_version="2.0.0",
        state_version=2,
        params=src_params,
        restore_compatibility="custom.nested_opt:v2",
    )

    _assert_deeply_frozen(opt_meta.params)
    src_params["schedule"]["warmup"] = 999
    src_params["groups"].append("mutated")
    assert opt_meta.params["schedule"]["warmup"] == 5
    assert len(opt_meta.params["groups"]) == 2
    with pytest.raises(TypeError):
        opt_meta.params["schedule"]["warmup"] = 7  # type: ignore[index]

    opt = build_nested_params_optimizer()
    got_meta = validate_optimizer_protocol(opt)
    assert got_meta is opt.metadata
    _assert_deeply_frozen(got_meta.params)

    validate_optimizer_protocol(SGDOptimizer(learning_rate=0.05))
    validate_optimizer_protocol(AdamOptimizer(learning_rate=0.05))


# ---------------------------------------------------------------------------
# 2. Reject Non-Finite / Non-JSON / Cycles Without Secret Leakage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_params",
    [
        {"SECRET_KEY_V7_F": float("nan")},
        {"SECRET_KEY_V7_F": {"nested": [1.0, float("inf")]}},
        {"SECRET_KEY_V7_F": {"nested": (float("-inf"),)}},
        {"SECRET_KEY_V7_F": {"obj": object()}},
        {"SECRET_KEY_V7_F": {"path": Path("/private/SECRET_PATH_V7_F")}},
        {"SECRET_KEY_V7_F": {"raw": b"MSECRETBYTES"}},
        {"SECRET_KEY_V7_F": {"tags": {"a", "b"}}},
        {"SECRET_KEY_V7_F": {"cplx": 1 + 2j}},
        {"SECRET_KEY_V7_F": {"enum": _SampleStrEnum.ALPHA}},
        {"SECRET_KEY_V7_F": {"enum": _SampleIntEnum.ONE}},
        {123: "SECRET_VALUE_V7_F"},
        {_SampleStrEnum.ALPHA: "SECRET_VALUE_V7_F"},
        ["not", "a", "mapping"],
    ],
)
def test_v7_rejects_invalid_and_nonfinite_nested_params_safely(bad_params: Any) -> None:
    """Both dataclass construction and host validators reject non-finite/non-JSON nested params with no secret echo."""
    from hallucination_lab.core.optimizer import validate_optimizer_protocol

    with pytest.raises((TypeError, ValueError)):
        LossMetadata(
            loss_id="bad.loss",
            loss_version="1.0.0",
            params=bad_params,
            term_descriptions={"main": "Main term"},
            direction="minimize",
            comparability_scope="scope.v1",
        )

    with pytest.raises((TypeError, ValueError)):
        OptimizerMetadata(
            optimizer_id="bad.opt",
            optimizer_version="1.0.0",
            state_version=1,
            params=bad_params,
            restore_compatibility="exact_v1",
        )

    valid_loss_meta = LossMetadata(
        loss_id="bad.loss",
        loss_version="1.0.0",
        params={},
        term_descriptions={"main": "Main term"},
        direction="minimize",
        comparability_scope="scope.v1",
    )
    object.__setattr__(valid_loss_meta, "params", bad_params)
    with pytest.raises(HallucinationLabError) as loss_ei:
        validate_loss_metadata(valid_loss_meta)
    d_loss = loss_ei.value.diagnostic
    assert d_loss.code == ErrorCode.CONTRACT
    assert d_loss.phase == "loss.metadata"
    assert d_loss.field == "params"
    for secret in ("SECRET_KEY_V7_F", "SECRET_PATH_V7_F", "MSECRETBYTES", "SECRET_VALUE_V7_F"):
        assert secret not in (d_loss.field or "")
        assert secret not in d_loss.message
        assert secret not in d_loss.impact

    opt = build_nested_params_optimizer()
    object.__setattr__(opt.metadata, "params", bad_params)
    with pytest.raises(HallucinationLabError) as opt_ei:
        validate_optimizer_protocol(opt)
    d_opt = opt_ei.value.diagnostic
    assert d_opt.code == ErrorCode.CONTRACT
    assert d_opt.phase == "optimizer.protocol"
    assert d_opt.field == "metadata.params"
    for secret in ("SECRET_KEY_V7_F", "SECRET_PATH_V7_F", "MSECRETBYTES", "SECRET_VALUE_V7_F"):
        assert secret not in (d_opt.field or "")
        assert secret not in d_opt.message
        assert secret not in d_opt.impact


def test_v7_rejects_cyclic_params_cleanly() -> None:
    """Cyclic dicts and cyclic lists fail cleanly with ValueError/CONTRACT (never RecursionError)."""
    from hallucination_lab.core.optimizer import validate_optimizer_protocol

    cyclic_dict: dict[str, Any] = {}
    cyclic_dict["self"] = cyclic_dict

    cyclic_list: list[Any] = []
    cyclic_list.append(cyclic_list)
    wrapped_cyclic_list = {"arr": cyclic_list}

    for payload in (cyclic_dict, wrapped_cyclic_list):
        with pytest.raises(ValueError):
            LossMetadata(
                loss_id="cyc.loss",
                loss_version="1.0.0",
                params=payload,
                term_descriptions={"main": "Main term"},
                direction="minimize",
                comparability_scope="scope.v1",
            )

        lm = LossMetadata(
            loss_id="cyc.loss",
            loss_version="1.0.0",
            params={},
            term_descriptions={"main": "Main term"},
            direction="minimize",
            comparability_scope="scope.v1",
        )
        object.__setattr__(lm, "params", payload)
        with pytest.raises(HallucinationLabError) as ei_l:
            validate_loss_metadata(lm)
        assert ei_l.value.diagnostic.code == ErrorCode.CONTRACT
        assert ei_l.value.diagnostic.field == "params"

        opt = build_nested_params_optimizer()
        object.__setattr__(opt.metadata, "params", payload)
        with pytest.raises(HallucinationLabError) as ei_o:
            validate_optimizer_protocol(opt)
        assert ei_o.value.diagnostic.code == ErrorCode.CONTRACT
        assert ei_o.value.diagnostic.field == "metadata.params"


# ---------------------------------------------------------------------------
# 3. Strict Metadata Typing, Bool state_version, Blank restore_compatibility
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_state_version", [True, False, 0, -1, 1.0, "1", None])
def test_v7_optimizer_rejects_invalid_state_version(bad_state_version: Any) -> None:
    from hallucination_lab.core.optimizer import validate_optimizer_protocol

    with pytest.raises((TypeError, ValueError)):
        OptimizerMetadata(
            optimizer_id="custom.opt",
            optimizer_version="1.0.0",
            state_version=bad_state_version,
            params={},
            restore_compatibility="exact_v1",
        )

    opt = build_nested_params_optimizer()
    object.__setattr__(opt.metadata, "state_version", bad_state_version)
    with pytest.raises(HallucinationLabError) as ei:
        validate_optimizer_protocol(opt)
    assert ei.value.diagnostic.code == ErrorCode.CONTRACT
    assert ei.value.diagnostic.phase == "optimizer.protocol"
    assert ei.value.diagnostic.field == "metadata.state_version"


@pytest.mark.parametrize("bad_compat", ["", "   ", "\t\n", None, 123, _SampleStrEnum.ALPHA])
def test_v7_optimizer_rejects_blank_or_invalid_restore_compatibility(bad_compat: Any) -> None:
    from hallucination_lab.core.optimizer import validate_optimizer_protocol

    with pytest.raises((TypeError, ValueError)):
        OptimizerMetadata(
            optimizer_id="custom.opt",
            optimizer_version="1.0.0",
            state_version=1,
            params={},
            restore_compatibility=bad_compat,
        )

    opt = build_nested_params_optimizer()
    object.__setattr__(opt.metadata, "restore_compatibility", bad_compat)
    with pytest.raises(HallucinationLabError) as ei:
        validate_optimizer_protocol(opt)
    assert ei.value.diagnostic.code == ErrorCode.CONTRACT
    assert ei.value.diagnostic.phase == "optimizer.protocol"
    assert ei.value.diagnostic.field == "metadata.restore_compatibility"


def test_v7_loss_metadata_rejects_blank_fields_bad_direction_and_bad_terms_safely() -> None:
    """Bypassed LossMetadata invalid fields fail CONTRACT without echoing raw sentinel tokens."""
    for field_name in ("loss_id", "loss_version", "comparability_scope"):
        for bad_val in ("", "   ", None, 7, _SampleStrEnum.ALPHA):
            lm = LossMetadata(
                loss_id="ok.loss",
                loss_version="1.0.0",
                params={},
                term_descriptions={"main": "desc"},
                direction="minimize",
                comparability_scope="scope.v1",
            )
            object.__setattr__(lm, field_name, bad_val)
            with pytest.raises(HallucinationLabError) as ei:
                validate_loss_metadata(lm)
            assert ei.value.diagnostic.code == ErrorCode.CONTRACT
            assert ei.value.diagnostic.field == field_name

    lm_dir = LossMetadata(
        loss_id="ok.loss",
        loss_version="1.0.0",
        params={},
        term_descriptions={"main": "desc"},
        direction="minimize",
        comparability_scope="scope.v1",
    )
    object.__setattr__(lm_dir, "direction", "SECRET_DIR_TOKEN")
    with pytest.raises(HallucinationLabError) as ei_dir:
        validate_loss_metadata(lm_dir)
    assert ei_dir.value.diagnostic.code == ErrorCode.CONTRACT
    assert ei_dir.value.diagnostic.field == "direction"
    assert "SECRET_DIR_TOKEN" not in ei_dir.value.diagnostic.message

    lm_term = LossMetadata(
        loss_id="ok.loss",
        loss_version="1.0.0",
        params={},
        term_descriptions={"main": "desc"},
        direction="minimize",
        comparability_scope="scope.v1",
    )
    object.__setattr__(lm_term, "term_descriptions", {"SECRET_TERM_KEY": "   "})
    with pytest.raises(HallucinationLabError) as ei_term:
        validate_loss_metadata(lm_term)
    assert ei_term.value.diagnostic.code == ErrorCode.CONTRACT
    assert ei_term.value.diagnostic.field == "term_descriptions"
    assert "SECRET_TERM_KEY" not in (ei_term.value.diagnostic.field or "")
    assert "SECRET_TERM_KEY" not in ei_term.value.diagnostic.message


def test_v7_check_loss_comparability_canonical_typed_equality() -> None:
    """check_loss_comparability separates bool vs int/float at all nesting depths and avoids overflow."""
    def _mk(params: Mapping[str, Any]) -> LossMetadata:
        return LossMetadata(
            loss_id="cmp.loss",
            loss_version="1.0.0",
            params=params,
            term_descriptions={"main": "Main term"},
            direction="minimize",
            comparability_scope="cmp.scope.v1",
        )

    assert check_loss_comparability(_mk({"nested": {"flag": True}}), _mk({"nested": {"flag": 1}})) is False
    assert check_loss_comparability(_mk({"nested": {"flag": False}}), _mk({"nested": {"flag": 0}})) is False
    assert check_loss_comparability(_mk({"nested": {"arr": [True, 0]}}), _mk({"nested": {"arr": [1, False]}})) is False
    assert check_loss_comparability(_mk({"nested": {"flag": True}}), _mk({"nested": {"flag": True}})) is True
    assert check_loss_comparability(_mk({"nested": {"w": 1, "arr": (1, 2)}}), _mk({"nested": {"w": 1.0, "arr": [1, 2]}})) is True
    assert check_loss_comparability(_mk({"nested": {"big": 10**320}}), _mk({"nested": {"big": 1.0}})) is False


def test_v7_serialized_header_rejects_bool_and_float_state_version() -> None:
    """core.optimizer._validate_serialized_header rejects bool/float state_version spoofing."""
    from hallucination_lab.core.alphabet import AA_ALPHABET_AF3, AF3_ALPHABET_DIGEST
    from hallucination_lab.core.optimizer import SGDOptimizer, _validate_serialized_header

    opt = SGDOptimizer(learning_rate=0.05)
    space = DesignSpace(
        vars={"binder": 4},
        aa_alphabet=AA_ALPHABET_AF3,
        alphabet_digest=AF3_ALPHABET_DIGEST,
    )
    policy = PrecisionPolicy.native_af3()

    base_header = {
        "optimizer_id": opt.metadata.optimizer_id,
        "optimizer_version": opt.metadata.optimizer_version,
        "state_version": 1,
        "space_digest": space.space_digest,
        "alphabet_digest": space.alphabet_digest,
        "precision_policy_digest": policy.policy_digest,
        "param_dtype": policy.param_dtype,
        "step": 2,
    }
    assert (
        _validate_serialized_header(
            base_header,
            metadata=opt.metadata,
            design_space=space,
            precision_policy=policy,
        )
        == 2
    )

    for bad_sv in (True, False, 1.0):
        bad_header = dict(base_header, state_version=bad_sv)
        with pytest.raises(HallucinationLabError) as ei:
            _validate_serialized_header(
                bad_header,
                metadata=opt.metadata,
                design_space=space,
                precision_policy=policy,
            )
        assert ei.value.diagnostic.code == ErrorCode.INTEGRITY
        assert ei.value.diagnostic.phase == "optimizer.deserialize"
        assert ei.value.diagnostic.field == "state_version"


# ---------------------------------------------------------------------------
# 4. Lightweight Import Invariant (core.loss must stay JAX/NumPy-free at top level)
# ---------------------------------------------------------------------------


def test_v7_core_loss_fresh_subprocess_zero_heavy_imports() -> None:
    src_root = Path(__file__).resolve().parents[2] / "src"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_root)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = "cpu"
    code = (
        "import sys\n"
        "from hallucination_lab.contracts import LossMetadata\n"
        "from hallucination_lab.core.loss import validate_loss_metadata, check_loss_comparability\n"
        "m = LossMetadata(loss_id='l', loss_version='1', params={'a': {'b': [1, True]}}, "
        "term_descriptions={'t': 'd'}, direction='minimize', comparability_scope='s')\n"
        "validate_loss_metadata(m)\n"
        "assert check_loss_comparability(m, m) is True\n"
        "heavy = [k for k in ('jax', 'jaxlib', 'numpy', 'ml_dtypes', 'alphafold3') if k in sys.modules]\n"
        "assert not heavy, f'Unexpected heavy imports: {heavy}'\n"
        "print('LIGHTWEIGHT_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "LIGHTWEIGHT_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 5. Real Core Execution & Public M4 Run / Checkpoint / Resume / Export Round-Trip
# ---------------------------------------------------------------------------


def test_v7_real_core_optimizer_step_and_serialization_with_nested_params() -> None:
    """Real custom Optimizer with deeply nested params runs init -> checked_optimizer_step -> serialize/deserialize."""
    import jax
    import jax.numpy as jnp

    from hallucination_lab.core.alphabet import AA_ALPHABET_AF3, AF3_ALPHABET_DIGEST
    from hallucination_lab.core.optimizer import checked_optimizer_step, validate_optimizer_protocol

    opt = build_nested_params_optimizer()
    meta = validate_optimizer_protocol(opt)
    _assert_deeply_frozen(meta.params)

    space = DesignSpace(
        vars={"binder": 4},
        aa_alphabet=AA_ALPHABET_AF3,
        alphabet_digest=AF3_ALPHABET_DIGEST,
    )
    policy = PrecisionPolicy.native_af3()
    vars0 = {"binder": jnp.zeros((4, 20), dtype=jnp.float32)}
    grads0 = {"binder": jnp.full((4, 20), 0.5, dtype=jnp.float32)}

    st0 = opt.init(vars0, space, policy)
    vars1, st1, opt_meta = checked_optimizer_step(
        opt,
        vars0,
        grads0,
        st0,
        {"learning_rate": 0.08},
        jax.random.PRNGKey(0),
        design_space=space,
        precision_policy=policy,
    )
    assert st1.step == 1
    assert math.isfinite(float(opt_meta["effective_lr"]))
    assert jnp.all(jnp.isfinite(vars1["binder"]))

    host_payload = opt.serialize_state(st1)
    restored = opt.deserialize_state(host_payload, space, policy)
    assert restored.step == 1
    assert jnp.allclose(restored.payload["velocity"]["binder"], st1.payload["velocity"]["binder"])


def test_v7_public_run_checkpoint_resume_export_with_nested_custom_loss_and_optimizer(
    tmp_path: Path,
) -> None:
    """Real custom Loss & Optimizer with deep nested params succeed end-to-end across check/run/checkpoint/resume/export."""
    from hallucination_lab import api, runtime

    cfg = _make_nested_test_config(steps=3)
    exts = ExtensionBindings(
        opt_loss=ExtensionRef("tests.unit.test_m4_repair_v7_metadata:build_nested_params_loss"),
        eval_loss=ExtensionRef("tests.unit.test_m4_repair_v7_metadata:build_nested_params_loss"),
        optimizer=ExtensionRef("tests.unit.test_m4_repair_v7_metadata:build_nested_params_optimizer"),
    )

    chk = api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=copy.deepcopy(cfg)),
        extensions=exts,
        adapter=_TinyCpuAdapter(),
    )
    assert chk.request_status == RequestStatus.DONE
    assert chk.payload["ok"] is True

    cont_dir = tmp_path / "cont_nested"
    r_cont = api.run(
        Request(operation="run", inputs={"output_dir": str(cont_dir)}, config=copy.deepcopy(cfg)),
        extensions=exts,
        adapter=_TinyCpuAdapter(),
    )
    assert r_cont.run_status == RunStatus.COMPLETED
    assert r_cont.payload["num_commits"] == 4

    parent_dir = tmp_path / "parent_nested"
    orig_on_commit = runtime.RuntimeLoopHooks.on_commit

    def _hooked_on_commit(self: Any, loop_state: Any, *args: Any, **kwargs: Any) -> None:
        orig_on_commit(self, loop_state, *args, **kwargs)
        if self.store.run_dir == parent_dir.resolve() and int(loop_state.commit_seq) == 1:
            c_rcpt = api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(parent_dir)}))
            assert c_rcpt.request_status == RequestStatus.ACCEPTED
            s_rcpt = api.stop(Request(operation="stop", inputs={"run_dir": str(parent_dir)}))
            assert s_rcpt.request_status == RequestStatus.ACCEPTED

    mp = pytest.MonkeyPatch()
    mp.setattr(runtime.RuntimeLoopHooks, "on_commit", _hooked_on_commit)
    try:
        r_parent = api.run(
            Request(operation="run", inputs={"output_dir": str(parent_dir)}, config=copy.deepcopy(cfg)),
            extensions=exts,
            adapter=_TinyCpuAdapter(),
        )
    finally:
        mp.undo()

    assert r_parent.run_status == RunStatus.STOPPED
    assert r_parent.payload["stopped_early"] is True
    assert len(r_parent.payload["snapshots"]) == 1
    snap_id = r_parent.payload["snapshots"][0]["snapshot_id"]

    child_dir = tmp_path / "child_nested"
    r_child = api.resume(
        Request(
            operation="resume",
            inputs={"run_dir": str(parent_dir), "snapshot_id": snap_id, "output_dir": str(child_dir)},
        ),
        extensions=exts,
        adapter=_TinyCpuAdapter(),
    )
    assert r_child.run_status == RunStatus.COMPLETED
    assert r_child.payload["num_commits"] == 4
    assert (
        r_child.payload["final"]["candidate_eval"]["candidate"]["seq_digest"]
        == r_cont.payload["final"]["candidate_eval"]["candidate"]["seq_digest"]
    )
    assert (
        r_child.payload["best"]["candidate_eval"]["candidate"]["seq_digest"]
        == r_cont.payload["best"]["candidate_eval"]["candidate"]["seq_digest"]
    )
    assert r_child.payload["final"]["candidate_eval"]["eval_score"] == pytest.approx(
        r_cont.payload["final"]["candidate_eval"]["eval_score"], abs=1e-6
    )

    exp_dir = tmp_path / "export_nested"
    r_exp = api.export(
        Request(operation="export", inputs={"run_dir": str(child_dir), "output_dir": str(exp_dir)})
    )
    assert r_exp.request_status == RequestStatus.DONE
    resolved_disk = json.loads((child_dir / "config" / "resolved_config.json").read_text(encoding="utf-8"))
    assert resolved_disk["effective"]["loss"]["params"] == NESTED_LOSS_PARAMS
    assert resolved_disk["effective"]["optimizer"]["params"] == NESTED_OPTIMIZER_PARAMS
