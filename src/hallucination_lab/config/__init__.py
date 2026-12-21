"""Normalize task settings without loading arrays, model packages or accelerators."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import get_args, get_type_hints

from ..contracts import (
    CUDA_IMPLEMENTATIONS, SCHEMA_VERSION, ErrorCode, PrecisionPolicy, make_error,
    resolve_execution_plan, validate_canonical_json_mapping,
)
from .checks import cast, choice, integer, mapping, number, require, resolve_path, section, text
from .problem import problem
from .schedule import schedule


@dataclass(frozen=True)
class ResolvedConfig:
    effective: dict
    precision_policy: PrecisionPolicy
    fallback_reason: str | None = None


def _model(raw, precision, base, run, num_states):
    model = section(raw, "model", dict(
        backend="af3", weights_path=None, model_name=None, num_msa=1024, msa_sampling="af3",
        remat_pairformer=True, remat_recycle=True, implementation=None, execution_mode="auto",
        cuda_grad_precision=None, compute_backend=None,
    ))
    choice(model["backend"], "model.backend", ("af3",))
    choice(model["msa_sampling"], "model.msa_sampling", ("af3", "fixed"))
    integer(model["num_msa"], "model.num_msa", 1)
    if model["model_name"] is not None:
        text(model["model_name"], "model.model_name")
    resolve_path(model, "weights_path", "model", base)

    defaults = asdict(PrecisionPolicy())
    defaults.pop("version")
    options = section(precision, "precision", defaults)
    for name, annotation in get_type_hints(PrecisionPolicy).items():
        if name in options and (allowed := get_args(annotation)):
            choice(options[name], f"precision.{name}", allowed)
    tier = precision.get("tier")
    if tier is None and model["implementation"] is None and model["cuda_grad_precision"] is None:
        if options["model_compute_dtype"] != "bfloat16" or options["model_weights_storage_dtype"] == "float64":
            tier = "native"
    plan = resolve_execution_plan(
        precision_tier=tier, implementation=model["implementation"], execution_mode=model["execution_mode"],
        explicit_compute_backend=model["compute_backend"], explicit_precision_tier="tier" in precision,
        explicit_implementation="implementation" in raw, cuda_grad_precision=model["cuda_grad_precision"],
        num_states=num_states, vjp_mode=run["vjp_mode"],
    )
    model.update(implementation=plan["implementation"], compute_backend=plan["effective_compute_backend"],
                 cuda_grad_precision=plan["effective_cuda_grad_precision"])
    options["tier"] = plan["precision_tier"]
    return model, options, PrecisionPolicy(**options)


def _loss(raw, field):
    result = section(raw, field, dict(params={}, direction=None, comparability_scope=None), ("id", "version"))
    text(result["id"], f"{field}.id")
    text(result["version"], f"{field}.version")
    if result["direction"] is not None:
        choice(result["direction"], f"{field}.direction", ("minimize", "maximize"))
    if result["comparability_scope"] is not None:
        text(result["comparability_scope"], f"{field}.comparability_scope")
    result["params"] = validate_canonical_json_mapping(result["params"], field=f"{field}.params")
    return result


def _optimizer(raw, dtype):
    opt = section(raw, "optimizer", dict(id="hallucination_lab.adam", version="1.0.0",
                                        state_version=None, restore_compatibility=None, params={}))
    key = text(opt["id"], "optimizer.id")
    text(opt["version"], "optimizer.version")
    if opt["state_version"] is not None:
        integer(opt["state_version"], "optimizer.state_version", 1)
    if opt["restore_compatibility"] is not None:
        text(opt["restore_compatibility"], "optimizer.restore_compatibility")
    opt["params"] = validate_canonical_json_mapping(opt["params"], field="optimizer.params")
    if key not in ("hallucination_lab.adam", "hallucination_lab.sgd"):
        return opt
    require(opt["version"] == "1.0.0" and opt["state_version"] in (None, 1), "optimizer",
            "requires version 1.0.0 and state_version 1 for built-in optimizers.")
    defaults = dict(learning_rate=0.1, weight_decay=0., norm_seq_grad=False,
                    grad_norm_eps=1e-7, norm_seq_grad_scope="per_var")
    if key == "hallucination_lab.adam":
        defaults.update(b1=0.9, b2=0.999, eps=1e-8, decoupled_weight_decay=False)
    else:
        defaults.update(momentum=0., nesterov=False)
    params = opt["params"] = section(opt["params"], "optimizer.params", defaults)
    choice(params["norm_seq_grad_scope"], "optimizer.params.norm_seq_grad_scope", ("per_var", "global"))
    for name, default in defaults.items():
        if type(default) is not float:
            continue
        field = f"optimizer.params.{name}"
        positive = name in ("eps", "grad_norm_eps")
        value = number(params[name], field, positive=positive)
        if name == "learning_rate" or (name == "grad_norm_eps" and not params["norm_seq_grad"]):
            continue
        rounded = cast(value, dtype, field)
        if positive or (name == "momentum" and params["nesterov"]):
            require(rounded > 0, field, f"must remain positive in {dtype}.")
        if name in ("b1", "b2", "momentum"):
            require(rounded < 1, field, f"must remain below one in {dtype}.")
    return opt


def resolve_config(*, config, base_dir=None, operation="run") -> ResolvedConfig:
    """Return an independent configuration with paths relative to the task file resolved."""
    try:
        choice(operation, "operation", ("run",))
        cfg = section(deepcopy(config), "config", dict(run={}, model={}, precision={}, eval={}, optimizer={}),
                      ("version", "problem", "loss", "schedule"))
        require(integer(cfg["version"], "version") == SCHEMA_VERSION, "version", "must equal 1.")
        base = Path.cwd() if base_dir is None else Path(base_dir)
        run = cfg["run"] = section(cfg["run"], "run", dict(
            root_seed=0, eval_seed=None, vjp_mode="auto", return_aux_embeddings=False, retain_distograms=True,
        ))
        integer(run["root_seed"], "run.root_seed", None)
        if run["eval_seed"] is not None:
            integer(run["eval_seed"], "run.eval_seed", None)
        evaluation = cfg["eval"] = section(cfg["eval"], "eval", dict(
            atomic_feature_mode="dynamic_argmax", recycle_count=0, rng_policy="fixed", loss=None,
        ))
        choice(evaluation["atomic_feature_mode"], "eval.atomic_feature_mode", ("dynamic_argmax", "fixed_x"))
        integer(evaluation["recycle_count"], "eval.recycle_count")
        choice(evaluation["rng_policy"], "eval.rng_policy", ("fixed", "per_step"))
        if evaluation["loss"] is not None:
            evaluation["loss"] = _loss(evaluation["loss"], "eval.loss")
        cfg["loss"] = _loss(cfg["loss"], "loss")
        states = mapping(cfg["problem"], "problem").get("states", ())
        cfg["model"], cfg["precision"], policy = _model(cfg["model"], cfg["precision"], base, run, len(states))
        cfg["problem"] = problem(cfg["problem"], base, cfg["model"], policy.param_dtype)
        cfg["optimizer"] = _optimizer(cfg["optimizer"], policy.param_dtype)
        cuda = cfg["model"]["implementation"] in CUDA_IMPLEMENTATIONS
        cfg["schedule"] = schedule(cfg["schedule"], cuda, cfg["optimizer"], policy.param_dtype)
        return ResolvedConfig(cfg, policy)
    except (TypeError, ValueError, OverflowError) as exc:
        raise make_error(ErrorCode.CONFIG, "config", "config", str(exc)) from exc
