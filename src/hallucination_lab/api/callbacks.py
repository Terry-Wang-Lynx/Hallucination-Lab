"""Adapt Python callbacks to the same extension protocols used by saved runs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from hallucination_lab.contracts import (
    EvalDirection,
    ExtensionBindings,
    ExtensionRef,
    LossInput,
    LossMetadata,
    LossOutput,
    LossProtocol,
    OptimizerMetadata,
    OptimizerProtocol,
    OptimizerState,
    StateForwardOutput,
    StateSeqBinding,
    aggregate_diff_declarations,
    canonical_typed_json_equal,
    thaw_json_value,
)
from hallucination_lab.engine.loss import CallbackMetadata, compute_loss, validate_loss_protocol


@dataclass(frozen=True)
class Step:
    """A loss sees state names in both mappings. Evaluation has no index or schedule."""

    input: LossInput
    output: Mapping[str, StateForwardOutput]
    sequence: Mapping[str, StateSeqBinding]
    index: int | None
    params: Mapping[str, Any]


def _name(provider: Any) -> str:
    target = provider if hasattr(provider, "__qualname__") else type(provider)
    return f"{target.__module__}.{target.__qualname__}"


def _loss_config(meta: LossMetadata) -> dict:
    return {
        "id": meta.loss_id,
        "version": meta.loss_version,
        "params": thaw_json_value(meta.params),
        "direction": meta.direction,
        "comparability_scope": meta.comparability_scope,
    }


def _optimizer_config(meta: OptimizerMetadata) -> dict:
    return {
        "id": meta.optimizer_id,
        "version": meta.optimizer_version,
        "params": thaw_json_value(meta.params),
        "state_version": meta.state_version,
        "restore_compatibility": meta.restore_compatibility,
    }


class _CallbackLoss:
    def __init__(self, fn: Callable, dtype: str, direction: EvalDirection):
        self.fn = fn
        self.dtype = dtype
        self.metadata = CallbackMetadata(
            loss_id=_name(fn),
            loss_version="1",
            params={},
            term_descriptions={},
            direction=direction,
            comparability_scope="run",
        )

    def compute(self, loss_input: LossInput) -> LossOutput:
        import jax.numpy as jnp

        step = Step(
            input=loss_input,
            output={key: view.forward_out for key, view in loss_input.states.items()},
            sequence={key: view.seq_binding for key, view in loss_input.states.items()},
            index=loss_input.step_index,
            params=loss_input.sched_params,
        )
        result = self.fn(step)
        if isinstance(result, tuple):
            if len(result) != 2 or not isinstance(result[1], Mapping):
                raise TypeError("Return a scalar or (scalar, {term_name: scalar, ...}) from a loss.")
            result, terms = result
        else:
            terms = {}

        def scalar(value, name):
            array = jnp.asarray(value)
            if array.shape != () or not (
                jnp.issubdtype(array.dtype, jnp.floating) or jnp.issubdtype(array.dtype, jnp.integer)
            ):
                raise ValueError(f"{self.metadata.loss_id} must return a real scalar for {name}.")
            return array.astype(self.dtype)

        total = scalar(result, "total_loss")
        values = {key: scalar(value, f"terms[{key!r}]") for key, value in terms.items()}
        self.metadata = self.metadata.with_terms(values)
        return LossOutput(total_loss=total, terms=values, metadata=self.metadata)


class _SumLoss:
    def __init__(self, base: LossProtocol, extra: LossProtocol, dtype: str):
        a, b = validate_loss_protocol(base), validate_loss_protocol(extra)
        if a.direction != "minimize" or b.direction != "minimize":
            raise ValueError("loss and extra_loss must both minimize their scores.")
        self.base, self.extra, self.dtype = base, extra, dtype
        self.metadata = CallbackMetadata(
            loss_id="hallucination_lab.sum",
            loss_version="1",
            params={"loss": _loss_config(a), "extra_loss": _loss_config(b)},
            term_descriptions={**a.term_descriptions, **b.term_descriptions},
            direction="minimize",
            comparability_scope="run",
            diff_declaration=aggregate_diff_declarations([a.diff_declaration, b.diff_declaration]),
        )

    def compute(self, loss_input: LossInput) -> LossOutput:
        def evaluate(loss):
            inputs = replace(loss_input, loss_cfg=loss.metadata.params)
            return compute_loss(loss, inputs, expected_dtype=self.dtype)

        base = evaluate(self.base)
        extra = evaluate(self.extra)
        added = extra.terms or {"extra_loss": extra.total_loss}
        overlap = base.terms.keys() & added.keys()
        if overlap:
            raise ValueError(f"Rename duplicate terms in extra_loss: {sorted(overlap)}.")
        terms = {**base.terms, **added}
        self.metadata = self.metadata.with_terms(terms)
        return LossOutput(
            total_loss=base.total_loss + extra.total_loss,
            terms=terms,
            metadata=self.metadata,
        )


class _Optimizer:
    """Wrap init(params) and step(params, grads, state) -> (params, state)."""

    def __init__(self, optimizer):
        if not all(callable(getattr(optimizer, attr, None)) for attr in ("init", "step")):
            raise TypeError("optimizer needs init(params) and step(params, grads, state).")
        self.optimizer = optimizer
        self.dump = getattr(optimizer, "serialize_state", None)
        self.load = getattr(optimizer, "deserialize_state", None)
        if (self.dump is not None or self.load is not None) and not (
            callable(self.dump) and callable(self.load)
        ):
            raise TypeError("Implement both serialize_state and deserialize_state or omit both.")
        self.metadata = OptimizerMetadata(
            optimizer_id=_name(optimizer),
            optimizer_version="1",
            state_version=1,
            params={},
            restore_compatibility="in_process",
        )

    def _state(self, step, payload):
        return OptimizerState(
            optimizer_id=self.metadata.optimizer_id,
            optimizer_version=self.metadata.optimizer_version,
            state_version=self.metadata.state_version,
            step=step,
            payload=payload,
        )

    def init(self, design_vars, design_space, precision_policy):
        return self._state(0, self.optimizer.init(design_vars))

    def step(self, design_vars, grads, state, sched_opt_params, rng_key, obs=None):
        result = self.optimizer.step(design_vars, grads, state.payload)
        if not isinstance(result, tuple) or len(result) != 2:
            raise TypeError("optimizer.step must return (new_params, new_state).")
        params, payload = result
        return params, self._state(state.step + 1, payload), {}

    def serialize_state(self, state):
        payload = state.payload if self.dump is None else self.dump(state.payload)
        return {"step": state.step, "payload": payload}

    def deserialize_state(self, host_payload, design_space, precision_policy):
        payload = host_payload["payload"]
        return self._state(host_payload["step"], payload if self.load is None else self.load(payload))


def bind_callbacks(
    config: dict,
    bindings: ExtensionBindings,
    *,
    loss=None,
    extra_loss=None,
    eval_loss=None,
    optimizer=None,
) -> tuple[dict, ExtensionBindings]:
    """Keep explicit import references intact so saved runs can resolve them on resume.

    A live callback or optimizer instance runs in this process only. An omitted
    evaluation loss uses the combined loss unless the task defines its own.
    """
    if loss is None and extra_loss is None and eval_loss is None and optimizer is None:
        return config, bindings
    cfg = dict(config)
    dtype = cfg.get("precision", {}).get("loss_dtype", "float32")
    evaluation = cfg.get("eval", {})
    refs = (ExtensionRef, str)

    def as_loss(provider, direction="minimize"):
        if isinstance(provider, LossProtocol) and not isinstance(provider, type):
            return provider
        if not callable(provider) or isinstance(provider, type):
            raise TypeError("Pass a loss function taking one step or a LossProtocol instance.")
        return _CallbackLoss(provider, dtype, direction)

    opt = bindings.opt_loss if loss is None else loss
    if loss is not None and not isinstance(loss, refs):
        opt = as_loss(loss)
    if extra_loss is not None:
        if isinstance(opt, refs):
            # Resolve a configured factory once, before composing the two losses.
            opt = instantiate(opt, cfg["loss"])
        if isinstance(extra_loss, refs):
            extra_loss = instantiate(extra_loss, {})
        opt = _SumLoss(opt, as_loss(extra_loss), dtype)

    evaluate = bindings.eval_loss if eval_loss is None else eval_loss
    if loss is not None or extra_loss is not None:
        if not isinstance(opt, refs):
            cfg["loss"] = _loss_config(validate_loss_protocol(opt))
        if eval_loss is None and evaluation.get("loss") is None:
            evaluate = None
    if eval_loss is not None and not isinstance(eval_loss, refs):
        direction = (evaluation.get("loss") or {}).get("direction") or "minimize"
        evaluate = as_loss(eval_loss, direction)
        cfg["eval"] = {**evaluation, "loss": _loss_config(validate_loss_protocol(evaluate))}

    if optimizer is None:
        optimizer = bindings.optimizer
    elif not isinstance(optimizer, refs):
        if isinstance(optimizer, type):
            raise TypeError("Pass an optimizer instance or an import reference.")
        if not isinstance(optimizer, OptimizerProtocol):
            optimizer = _Optimizer(optimizer)
        meta = optimizer.metadata
        if not isinstance(meta, OptimizerMetadata):
            raise TypeError("An OptimizerProtocol instance must expose OptimizerMetadata.")
        cfg["optimizer"] = _optimizer_config(meta)

    return cfg, ExtensionBindings(opt_loss=opt, eval_loss=evaluate, optimizer=optimizer)


def instantiate(provider, section):
    """Only explicit Python arguments may refer to importable factories."""
    from importlib import import_module

    if isinstance(provider, str):
        provider = ExtensionRef(provider)
    if provider is None:
        return None
    target = provider
    if isinstance(provider, ExtensionRef):
        target = import_module(provider.module_name)
        for part in provider.spec.split(":")[1].split("."):
            target = getattr(target, part)
        if isinstance(target, type) or not (hasattr(target, "compute") or hasattr(target, "step")):
            target = target(**section.get("params", {}))
    metadata = target.metadata
    declared = _loss_config(metadata) if hasattr(target, "compute") else _optimizer_config(metadata)
    if isinstance(provider, ExtensionRef):
        # Factories may supply defaults, but must honor every explicit option.
        for name, value in section.get("params", {}).items():
            if name not in declared["params"] or not canonical_typed_json_equal(declared["params"][name], value):
                raise ValueError(f"{provider.spec} does not match configured params.{name}.")
    for key in declared.keys() - {"params"}:
        if section.get(key) is not None and declared[key] != section[key]:
            raise ValueError(
                f"{type(target).__name__} declares {key}={declared[key]!r}, expected {section[key]!r}."
            )
    return target


def bind_task(config, options):
    """Choose built-ins or explicit providers once, before entering the loop."""
    from .task_config import application, builtin

    def default(section):
        task = builtin(section)
        return application(task).build_loss(**section.get("params", {})) if task else None

    bindings = ExtensionBindings(
        opt_loss=None if options.get("loss") is not None else default(config.get("loss")),
        eval_loss=None
        if options.get("eval_loss") is not None
        else default(config.get("eval", {}).get("loss")),
    )
    return bind_callbacks(config, bindings, **options)


def components(config, bindings, *, score_only=False):
    evaluation = config["eval"].get("loss")
    evaluate = instantiate(bindings.eval_loss, evaluation or config["loss"])
    if score_only and evaluate is not None:
        return None, evaluate, None
    opt = instantiate(bindings.opt_loss, config["loss"])
    if opt is None or (evaluation and evaluate is None):
        raise ValueError("Supply the configured loss implementation in Python.")
    if score_only:
        return opt, opt, None

    from ..engine.optimizer import AdamOptimizer, SGDOptimizer, validate_optimizer_protocol

    spec = config["optimizer"]
    optimizer = instantiate(bindings.optimizer, spec)
    if optimizer is None:
        factory = {"hallucination_lab.sgd": SGDOptimizer, "hallucination_lab.adam": AdamOptimizer}.get(
            spec["id"]
        )
        if factory is None:
            raise ValueError(f"Supply optimizer={spec['id']!r} as a Python extension.")
        optimizer = instantiate(factory(**spec.get("params", {})), spec)
    validate_optimizer_protocol(optimizer)
    return opt, opt if evaluate is None else evaluate, optimizer
