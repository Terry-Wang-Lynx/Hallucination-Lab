"""Check schedule options against the engine constructors, without array imports."""

from collections.abc import Mapping
from dataclasses import asdict
from inspect import Parameter, signature

from ..contracts import SeqRepresentationParams, validate_canonical_json_mapping
from ..engine.schedule import (
    AdaptivePlateauSchedule, ParamCurve, PhasedSchedule, SchedulePhaseSpec,
    bindcraft2_3stage_schedule, colabdesign_3stage_schedule, constant_schedule,
    switchcraft_4stage_schedule,
)
from .checks import cast, choice, mapping, number, require, section, sequence


_PRESETS = {
    "colabdesign_3stage": colabdesign_3stage_schedule,
    "bindcraft2_3stage": bindcraft2_3stage_schedule,
    "switchcraft_4stage": switchcraft_4stage_schedule,
    "constant": constant_schedule,
}


def _defaults(factory):
    return {name: p.default for name, p in signature(factory).parameters.items()
            if p.default is not Parameter.empty}


def _options(raw, field, defaults, cuda, required):
    if cuda:
        defaults["recycle_grad_mode"] = "last_only"
    options = section(raw, field, defaults, required)
    for key in ("opt_params", "loss_params"):
        if key in options:
            options[key] = validate_canonical_json_mapping(options[key], field=f"{field}.{key}")
    choice(options["atomic_feature_mode"], f"{field}.atomic_feature_mode", ("dynamic_argmax", "fixed_x"))
    choice(options["recycle_grad_mode"], f"{field}.recycle_grad_mode", ("full", "last_only"))
    return options


def _numbers(options, field, *, curves=False):
    prepared = dict(options)
    for key in ("alpha", "temperature", "end_temperature", "soft_weight", "hard_weight",
                "learning_rate", "step_scale", "recycle_count", "warmup_lr"):
        if key not in options or (key == "learning_rate" and options[key] is None):
            continue
        value = options[key]
        name = f"{field}.{key}"
        if curves and isinstance(value, Mapping):
            curve = prepared[key] = ParamCurve(**value)
            options[key] = asdict(curve)
            values = (curve.start, curve.end)
        else:
            values = (value,)
        for item in values:
            number(item, name, positive=key in ("alpha", "temperature", "end_temperature"))
            if key in ("soft_weight", "hard_weight"):
                require(item <= 1, name, "must be in [0, 1].")
    return prepared


def _phased(raw, cuda):
    options = section(raw, "schedule", dict(phases=[], terminal_rule="last_phase_end", terminal_spec=None))

    def phase(raw_phase, field):
        defaults = _defaults(SchedulePhaseSpec)
        defaults.update(loss_params={}, opt_params={})
        options = _options(raw_phase, field, defaults, cuda, ("phase_id",))
        return options, SchedulePhaseSpec(**_numbers(options, field, curves=True))

    phases = []
    items = sequence(options["phases"], "schedule.phases")
    options["phases"] = []
    for i, item in enumerate(items):
        normalized, spec = phase(item, f"schedule.phases[{i}]")
        options["phases"].append(normalized)
        phases.append(spec)
    terminal = None
    if options["terminal_spec"] is not None:
        options["terminal_spec"], terminal = phase(options["terminal_spec"], "schedule.terminal_spec")
    else:
        options.pop("terminal_spec")
    return options, PhasedSchedule(phases, terminal_rule=options["terminal_rule"], terminal_spec=terminal)


def _preset(raw, kind, cuda):
    factory = _PRESETS[kind]
    defaults = _defaults(factory)
    required = ()
    if kind == "constant":
        defaults.pop("rep_params")
        rep = asdict(SeqRepresentationParams())
        defaults.update(rep, loss_params={}, opt_params={})
        required = ("total_steps",)
    options = _options(raw, "schedule", defaults, cuda, required)
    params = _numbers(options, "schedule")
    if kind == "constant":
        params["rep_params"] = SeqRepresentationParams(**{key: params.pop(key) for key in rep})
    return options, factory(**params)


def _check_ranges(base, optimizer, dtype):
    """A product of varying rates can peak inside a phase."""
    built_in = optimizer["id"] in ("hallucination_lab.adam", "hallucination_lab.sgd")

    def check(step):
        state = base.state_at(step)
        for key in ("temperature", "alpha"):
            value = cast(getattr(state.rep_params, key), dtype, f"schedule.{key}")
            require(value > 0, f"schedule.{key}", f"must remain positive in {dtype}.")
        if built_in and not state.is_terminal:
            lr = state.opt_params.get("learning_rate", optimizer["params"]["learning_rate"])
            scale = state.opt_params.get("lr_scale", 1.)
            rate = number(lr, "schedule.learning_rate") * number(scale, "schedule.lr_scale")
            cast(rate, dtype, "schedule.learning_rate")

    start = 0
    for phase in base.phases:
        end = start + phase.steps
        factors = [phase.learning_rate, phase.step_scale]
        if phase.temp_lr_scaling:
            factors.extend((phase.temperature, phase.soft_weight))
        if built_in and sum(isinstance(x, ParamCurve) for x in factors) > 1:
            for step in range(start, end):
                check(step)
        else:
            check(start)
            if phase.steps > 1:
                check(end - 1)
        start = end
    check(base.total_steps)


def schedule(raw, cuda, optimizer, dtype):
    raw = dict(mapping(raw, "schedule"))
    adaptive = raw.pop("adaptive_plateau", None)
    kind = raw.pop("kind", "phased")
    choice(kind, "schedule.kind", ("phased", *_PRESETS))
    options, base = _phased(raw, cuda) if kind == "phased" else _preset(raw, kind, cuda)
    options["kind"] = kind
    if adaptive is not None:
        defaults = _defaults(AdaptivePlateauSchedule)
        params = section(adaptive, "schedule.adaptive_plateau", dict(enabled=True, **defaults))
        for key in ("decay_factor", "min_delta", "min_lr_multiplier"):
            number(params[key], f"schedule.adaptive_plateau.{key}")
        AdaptivePlateauSchedule(base, **{k: params[k] for k in defaults})
        options["adaptive_plateau"] = params
    _check_ranges(base, optimizer, dtype)
    return options
