"""Map each step from 0 through N to the settings used at that point.

A schedule with N updates still needs settings at N for the final discrete
evaluation. Adaptive schedules advance from t using only the observation
made at t. The named presets construct ordinary replaceable schedules.
"""

from __future__ import annotations

import dataclasses
import math
import sys
from functools import partial
from types import MappingProxyType
from typing import Any, Literal, Mapping, Sequence, get_args

from hallucination_lab.contracts import (
    AtomicFeatureMode,
    BiasPlacement,
    DiscreteProjectionMode,
    ErrorCode,
    RecycleGradMode,
    ScheduleProtocol,
    ScheduleState,
    SeqChannelSource,
    SeqRepMode,
    SeqRepresentationParams,
    SteBackend,
    StepObs,
    VarId,
)
from hallucination_lab.contracts.base import make_error

_advance_error = partial(make_error, ErrorCode.CONTRACT, "schedule.advance")

_schedule_error = partial(make_error, ErrorCode.CONTRACT, "schedule")

CurveKind = Literal["constant", "linear", "quadratic_decay", "cosine", "exponential"]
EndpointConvention = Literal["zero_to_one", "colabdesign_1based", "switchcraft_0based"]
TerminalRule = Literal["last_phase_end", "explicit"]


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _interpolate(start: float, end: float, weight: float) -> float:
    delta = end - start
    if not math.isfinite(delta):  # Large opposite signs, so the weighted sum is safe.
        return (1.0 - weight) * start + weight * end
    return start + delta * weight


@dataclasses.dataclass(frozen=True, kw_only=True)
class ParamCurve:
    """Deterministic scalar schedule curve over a phase."""

    start: float
    end: float | None = None
    curve: CurveKind = "linear"
    endpoint_convention: EndpointConvention = "zero_to_one"

    def __post_init__(self) -> None:
        if not _is_finite_number(self.start):
            raise ValueError(f"ParamCurve.start must be finite, got {self.start!r}.")
        if self.curve not in get_args(CurveKind):
            raise ValueError(f"Unknown curve kind: {self.curve!r}.")
        if self.endpoint_convention not in get_args(EndpointConvention):
            raise ValueError(f"Unknown endpoint_convention: {self.endpoint_convention!r}.")
        if self.end is not None and not _is_finite_number(self.end):
            raise ValueError(f"ParamCurve.end must be finite, got {self.end!r}.")
        eff_end = float(self.start) if self.end is None else float(self.end)
        object.__setattr__(self, "start", float(self.start))
        object.__setattr__(self, "end", eff_end)
        if self.curve == "exponential" and (self.start <= 0.0 or eff_end <= 0.0):
            raise ValueError(
                f"Exponential ParamCurve requires positive start and end, got ({self.start}, {eff_end})."
            )

    def progress_at(self, local_step: int, phase_steps: int) -> float:
        if phase_steps <= 0:
            raise ValueError(f"phase_steps must be > 0, got {phase_steps}.")
        if not (0 <= local_step < phase_steps):
            raise ValueError(f"local_step={local_step} outside [0, {phase_steps}).")
        if self.endpoint_convention == "zero_to_one":
            return 0.0 if phase_steps == 1 else local_step / (phase_steps - 1)
        if self.endpoint_convention == "colabdesign_1based":
            return (local_step + 1) / phase_steps
        if self.endpoint_convention == "switchcraft_0based":
            return local_step / phase_steps
        raise ValueError(f"Unknown endpoint_convention: {self.endpoint_convention!r}.")

    def eval_progress(self, u: float) -> float:
        if not _is_finite_number(u) or not (0.0 <= float(u) <= 1.0):
            raise ValueError(f"progress u must be in [0, 1], got {u!r}.")
        s = self.start
        e = self.start if self.end is None else self.end
        # Use the configured endpoints exactly. Subtracting nearly equal
        # values can otherwise turn a small positive temperature into zero.
        if self.curve == "constant" or s == e or u == 0.0:
            return s
        if u == 1.0:
            return e
        if self.curve == "exponential":
            ratio = e / s
            if ratio < sys.float_info.min or not math.isfinite(ratio):
                value = math.exp((1.0 - u) * math.log(s) + u * math.log(e))
            else:
                value = s * (ratio**u)
            # Rounding the ratio can push the product past a finite endpoint.
            lo, hi = (s, e) if s < e else (e, s)
            return min(hi, max(lo, value))

        # Preserve ordinary rounding. Near an endpoint, compute the smaller
        # weight directly if subtraction would lose half the significand.
        small = math.sqrt(sys.float_info.epsilon)
        if self.curve == "linear":
            if 1.0 - u < small:
                return _interpolate(e, s, 1.0 - u)
            return _interpolate(s, e, u)
        if self.curve == "quadratic_decay":
            weight = (1.0 - u) ** 2
            if 1.0 - weight < small:
                return _interpolate(s, e, u * (2.0 - u))
        elif self.curve == "cosine":
            weight = 0.5 * (1.0 + math.cos(math.pi * u))
            if 1.0 - weight < small:
                # Squaring first can underflow even when the result is representable.
                sine = math.sin(0.5 * math.pi * u)
                return s + (e * sine - s * sine) * sine
            if weight < small:
                weight = math.sin(0.5 * math.pi * (1.0 - u)) ** 2
        else:
            raise ValueError(f"Unknown curve kind: {self.curve!r}.")
        return _interpolate(e, s, weight)

    def evaluate(self, local_step: int, phase_steps: int) -> float:
        return self.eval_progress(self.progress_at(local_step, phase_steps))

    def terminal_value(self) -> float:
        return self.eval_progress(1.0)


def _eval_value(value: Any, local_step: int, phase_steps: int, *, terminal: bool = False) -> Any:
    if isinstance(value, ParamCurve):
        return value.terminal_value() if terminal else value.evaluate(local_step, phase_steps)
    if isinstance(value, Mapping):
        return {k: _eval_value(v, local_step, phase_steps, terminal=terminal) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(_eval_value(v, local_step, phase_steps, terminal=terminal) for v in value)
    if isinstance(value, list):
        return [_eval_value(v, local_step, phase_steps, terminal=terminal) for v in value]
    return value


def _infer_rep_mode(
    configured_mode: SeqRepMode | Literal["auto"],
    soft_weight: float,
    hard_weight: float,
) -> SeqRepMode:
    if configured_mode != "auto":
        return configured_mode
    if hard_weight > 0.0:
        return "hard"
    if soft_weight == 1.0:
        return "soft"
    return "logits"


def _freeze_spec_container(value: Any) -> Any:
    """Recursively freeze mutable stdlib containers while preserving ParamCurve and array-likes."""
    if isinstance(value, Mapping):
        return MappingProxyType({str(k): _freeze_spec_container(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_spec_container(v) for v in value)
    if type(value) is tuple:
        return tuple(_freeze_spec_container(v) for v in value)
    return value


def _validate_step_counts(**counts: int) -> None:
    for name, count in counts.items():
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {count!r}.")


@dataclasses.dataclass(frozen=True, kw_only=True)
class SchedulePhaseSpec:
    """Open specification of a single optimization schedule phase."""

    phase_id: str
    steps: int = 1
    mode: SeqRepMode | Literal["auto"] = "auto"
    alpha: float | ParamCurve = 2.0
    temperature: float | ParamCurve = 1.0
    soft_weight: float | ParamCurve = 1.0
    hard_weight: float | ParamCurve = 0.0
    atomic_feature_mode: AtomicFeatureMode = "dynamic_argmax"
    recycle_count: int | ParamCurve = 0
    recycle_grad_mode: RecycleGradMode = "full"
    bias_placement: BiasPlacement = "pre_temp"
    discrete_projection_mode: DiscreteProjectionMode = "logits_argmax"
    ste_backend: SteBackend = "softmax"
    logits_mask_zero: bool = True
    token_seq_source: SeqChannelSource = "pseudo"
    msa_query_source: SeqChannelSource = "pseudo"
    profile_source: SeqChannelSource = "pseudo"
    msa_query_grad: bool = True
    profile_grad: bool = True
    aa_bias: Any = None
    allowed_aa_mask: Mapping[VarId, Any] | None = None
    learning_rate: float | ParamCurve | None = None
    step_scale: float | ParamCurve = 1.0
    temp_lr_scaling: bool = False
    loss_params: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    opt_params: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.phase_id, str) or not self.phase_id:
            raise ValueError(f"phase_id must be a non-empty str, got {self.phase_id!r}.")
        if not isinstance(self.steps, int) or isinstance(self.steps, bool) or self.steps < 1:
            raise ValueError(f"SchedulePhaseSpec.steps must be an int >= 1, got {self.steps!r}.")
        if not isinstance(self.recycle_count, ParamCurve):
            _validate_step_counts(recycle_count=self.recycle_count)
        for name in ("loss_params", "opt_params"):
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                raise ValueError(f"{name} must be a mapping.")
            object.__setattr__(self, name, _freeze_spec_container(value))
        for name in ("allowed_aa_mask", "aa_bias"):
            value = getattr(self, name)
            if isinstance(value, Mapping):
                object.__setattr__(self, name, MappingProxyType(dict(value)))
        if self.allowed_aa_mask is not None and not isinstance(self.allowed_aa_mask, Mapping):
            raise ValueError("allowed_aa_mask must be a mapping.")
        for name in ("alpha", "temperature", "soft_weight", "hard_weight", "step_scale", "learning_rate"):
            value = getattr(self, name)
            if name == "learning_rate" and value is None:
                continue
            if not isinstance(value, ParamCurve) and not _is_finite_number(value):
                raise ValueError(f"{name} must be a finite number or ParamCurve.")

    def evaluate_state(
        self,
        *,
        step_index: int,
        total_steps: int,
        local_step: int,
        is_terminal: bool,
        internal_state: Mapping[str, Any] | None = None,
    ) -> ScheduleState:
        alpha_v = float(_eval_value(self.alpha, local_step, self.steps, terminal=is_terminal))
        temp_v = float(_eval_value(self.temperature, local_step, self.steps, terminal=is_terminal))
        soft_v = float(_eval_value(self.soft_weight, local_step, self.steps, terminal=is_terminal))
        hard_v = float(_eval_value(self.hard_weight, local_step, self.steps, terminal=is_terminal))
        rec_raw = _eval_value(self.recycle_count, local_step, self.steps, terminal=is_terminal)
        rec_v = round(rec_raw)

        resolved_mode = _infer_rep_mode(self.mode, soft_v, hard_v)
        rep_params = SeqRepresentationParams(
            mode=resolved_mode,
            alpha=alpha_v,
            temperature=temp_v,
            soft_weight=soft_v,
            hard_weight=hard_v,
            bias_placement=self.bias_placement,
            discrete_projection_mode=self.discrete_projection_mode,
            ste_backend=self.ste_backend,
            logits_mask_zero=self.logits_mask_zero,
            token_seq_source=self.token_seq_source,
            msa_query_source=self.msa_query_source,
            profile_source=self.profile_source,
            msa_query_grad=self.msa_query_grad,
            profile_grad=self.profile_grad,
            aa_bias=self.aa_bias,
            allowed_aa_mask=self.allowed_aa_mask,
        )

        loss_p = _eval_value(self.loss_params, local_step, self.steps, terminal=is_terminal)
        opt_p = dict(_eval_value(self.opt_params, local_step, self.steps, terminal=is_terminal))
        step_scale_v = float(_eval_value(self.step_scale, local_step, self.steps, terminal=is_terminal))
        if self.temp_lr_scaling:
            lr_scale_v = step_scale_v * ((1.0 - soft_v) + soft_v * temp_v)
        else:
            lr_scale_v = step_scale_v
        opt_p.setdefault("lr_scale", lr_scale_v)
        if self.learning_rate is not None:
            lr_v = float(_eval_value(self.learning_rate, local_step, self.steps, terminal=is_terminal))
            opt_p.setdefault("learning_rate", lr_v)

        return ScheduleState(
            step_index=step_index,
            total_steps=total_steps,
            is_terminal=is_terminal,
            phase_id=self.phase_id,
            rep_params=rep_params,
            atomic_feature_mode=self.atomic_feature_mode,
            recycle_count=rec_v,
            recycle_grad_mode=self.recycle_grad_mode,
            loss_params=loss_p,
            opt_params=opt_p,
            internal_state=dict(internal_state) if internal_state else {},
        )


class PhasedSchedule(ScheduleProtocol):
    """Multi-phase schedule defined on the closed interval ``[0, N]``."""

    def __init__(
        self,
        phases: Sequence[SchedulePhaseSpec],
        *,
        terminal_rule: TerminalRule = "last_phase_end",
        terminal_spec: SchedulePhaseSpec | None = None,
    ) -> None:
        self._phases = tuple(phases)
        self._terminal_rule = terminal_rule
        self._terminal_spec = terminal_spec
        self._total_steps = sum(p.steps for p in self._phases)

        if terminal_rule not in ("last_phase_end", "explicit"):
            raise ValueError(f"Unknown terminal_rule {terminal_rule!r}.")
        if (not self._phases or terminal_rule == "explicit") and terminal_spec is None:
            raise ValueError("A zero-step schedule or explicit terminal rule needs a terminal_spec.")

    @property
    def total_steps(self) -> int:
        return self._total_steps

    @property
    def phases(self) -> tuple[SchedulePhaseSpec, ...]:
        return self._phases

    @property
    def terminal_rule(self) -> TerminalRule:
        return self._terminal_rule

    @property
    def terminal_spec(self) -> SchedulePhaseSpec | None:
        return self._terminal_spec

    def state_at(self, step_index: int) -> ScheduleState:
        if type(step_index) is not int or not 0 <= step_index <= self.total_steps:
            raise _schedule_error("step_index", f"Expected an integer in [0, {self.total_steps}].")
        if step_index == self.total_steps:
            explicit = self.terminal_rule == "explicit" or not self.phases
            spec = self.terminal_spec if explicit else self.phases[-1]
            return spec.evaluate_state(
                step_index=step_index,
                total_steps=self.total_steps,
                local_step=spec.steps - 1,
                is_terminal=True,
                internal_state={"terminal_rule": "explicit" if explicit else "last_phase_end"},
            )

        local = step_index
        for phase in self.phases:
            if local < phase.steps:
                return phase.evaluate_state(
                    step_index=step_index,
                    total_steps=self.total_steps,
                    local_step=local,
                    is_terminal=False,
                )
            local -= phase.steps
        raise AssertionError("Invalid phase boundaries.")

    def initial_state(self) -> ScheduleState:
        return self.state_at(0)

    def advance(self, prev_state: ScheduleState, obs: StepObs | None = None) -> ScheduleState:
        if prev_state.total_steps != self.total_steps or prev_state.is_terminal:
            raise _advance_error("prev_state", "Expected an active state of this schedule.")
        if obs is not None and obs.step_index != prev_state.step_index:
            raise _advance_error("obs.step_index", "Observation must match the current step.")
        return self.state_at(prev_state.step_index + 1)


class AdaptivePlateauSchedule(ScheduleProtocol):
    """Causal adaptive wrapper decaying ``opt_params[lr_scale]`` on loss plateaus.

    The next schedule state ``S_{t+1}`` depends only on
    ``obs`` from step ``t`` (never circularly on uncreated ``H_{t+1}``), and stores
    all adaptive state inside serializable ``ScheduleState.internal_state``.
    """

    def __init__(
        self,
        base_schedule: ScheduleProtocol,
        *,
        patience: int = 3,
        decay_factor: float = 0.5,
        min_lr_multiplier: float = 0.05,
        min_delta: float = 1e-6,
    ) -> None:
        if not isinstance(patience, int) or isinstance(patience, bool) or patience < 1:
            raise ValueError(f"patience must be a positive integer, got {patience!r}.")
        if not (0.0 < decay_factor <= 1.0):
            raise ValueError(f"decay_factor must be in (0, 1], got {decay_factor}.")
        if not (0.0 < min_lr_multiplier <= 1.0):
            raise ValueError(f"min_lr_multiplier must be in (0, 1], got {min_lr_multiplier}.")
        if min_delta < 0.0 or not math.isfinite(min_delta):
            raise ValueError(f"min_delta must be finite >= 0, got {min_delta}.")
        self._base = base_schedule
        self._patience = patience
        self._decay_factor = float(decay_factor)
        self._min_lr_multiplier = float(min_lr_multiplier)
        self._min_delta = float(min_delta)

    @property
    def total_steps(self) -> int:
        return self._base.total_steps

    def _wrap_state(
        self,
        base_state: ScheduleState,
        adaptive_internal: Mapping[str, Any],
    ) -> ScheduleState:
        lr_mult = float(adaptive_internal["lr_multiplier"])
        opt_p = dict(base_state.opt_params)
        base_lr_scale = float(opt_p.get("lr_scale", 1.0))
        opt_p["lr_scale"] = base_lr_scale * lr_mult
        opt_p["adaptive_lr_multiplier"] = lr_mult
        merged_internal = dict(base_state.internal_state)
        merged_internal["adaptive_plateau"] = dict(adaptive_internal)

        return dataclasses.replace(base_state, opt_params=opt_p, internal_state=merged_internal)

    def initial_state(self) -> ScheduleState:
        base_s0 = self._base.initial_state()
        adaptive = {
            "best_opt_loss": None,
            "plateau_count": 0,
            "lr_multiplier": 1.0,
            "last_obs_step": None,
        }
        return self._wrap_state(base_s0, adaptive)

    def advance(self, prev_state: ScheduleState, obs: StepObs | None = None) -> ScheduleState:
        adaptive = dict(prev_state.internal_state["adaptive_plateau"])
        if obs is not None:
            if not math.isfinite(obs.total_loss):
                raise make_error(
                    ErrorCode.EXECUTION,
                    "schedule.advance",
                    "obs.total_loss",
                    f"obs.total_loss must be finite, got {obs.total_loss!r}.",
                    impact="Non-finite observation cannot drive adaptive schedule.",
                )
            best_prev = adaptive["best_opt_loss"]
            if best_prev is None or obs.total_loss < float(best_prev) - self._min_delta:
                adaptive["best_opt_loss"] = float(obs.total_loss)
                adaptive["plateau_count"] = 0
            else:
                adaptive["plateau_count"] = int(adaptive["plateau_count"]) + 1
                if adaptive["plateau_count"] >= self._patience:
                    new_mult = max(
                        self._min_lr_multiplier,
                        float(adaptive["lr_multiplier"]) * self._decay_factor,
                    )
                    adaptive["lr_multiplier"] = new_mult
                    adaptive["plateau_count"] = 0
            adaptive["last_obs_step"] = obs.step_index

        next_base = self._base.advance(prev_state, obs=obs)
        return self._wrap_state(next_base, adaptive)


def constant_schedule(
    *,
    total_steps: int,
    rep_params: SeqRepresentationParams | None = None,
    atomic_feature_mode: AtomicFeatureMode = "dynamic_argmax",
    recycle_count: int = 0,
    recycle_grad_mode: RecycleGradMode = "full",
    learning_rate: float | None = None,
    loss_params: Mapping[str, Any] | None = None,
    opt_params: Mapping[str, Any] | None = None,
    phase_id: str = "constant",
) -> PhasedSchedule:
    """Create a constant schedule on closed interval ``[0, total_steps]``."""
    _validate_step_counts(total_steps=total_steps)
    rp = rep_params or SeqRepresentationParams()
    spec = SchedulePhaseSpec(
        phase_id=phase_id,
        steps=max(1, total_steps),
        mode=rp.mode,
        alpha=rp.alpha,
        temperature=rp.temperature,
        soft_weight=rp.soft_weight,
        hard_weight=rp.hard_weight,
        atomic_feature_mode=atomic_feature_mode,
        recycle_count=recycle_count,
        recycle_grad_mode=recycle_grad_mode,
        bias_placement=rp.bias_placement,
        discrete_projection_mode=rp.discrete_projection_mode,
        ste_backend=rp.ste_backend,
        logits_mask_zero=rp.logits_mask_zero,
        token_seq_source=rp.token_seq_source,
        msa_query_source=rp.msa_query_source,
        profile_source=rp.profile_source,
        msa_query_grad=rp.msa_query_grad,
        profile_grad=rp.profile_grad,
        aa_bias=rp.aa_bias,
        allowed_aa_mask=rp.allowed_aa_mask,
        learning_rate=learning_rate,
        loss_params=dict(loss_params or {}),
        opt_params=dict(opt_params or {}),
    )
    if total_steps == 0:
        return PhasedSchedule(phases=(), terminal_rule="explicit", terminal_spec=spec)
    return PhasedSchedule(phases=(spec,), terminal_rule="last_phase_end")


def colabdesign_3stage_schedule(
    *,
    soft_iters: int = 300,
    temp_iters: int = 100,
    hard_iters: int = 10,
    alpha: float = 2.0,
    end_temperature: float = 0.01,
    pssm_hard: bool = False,
    atomic_feature_mode: AtomicFeatureMode = "dynamic_argmax",
    recycle_count: int = 0,
    ramp_recycles: bool = False,
    recycle_grad_mode: RecycleGradMode = "full",
    learning_rate: float = 0.1,
    aa_bias: Any = None,
    allowed_aa_mask: Mapping[VarId, Any] | None = None,
) -> PhasedSchedule:
    """Representation/schedule preset aligned with ``ColabDesign@8fd167d``.

    Source verified: ``colabdesign/shared/model.py:194-223``, ``af/model.py:158-167``,
    ``af/inputs.py:109-126``, ``af/design.py:313-392``.
    The reference implementation feeds ``pseudo`` to token/MSA-query and
    ``hard_ste`` (if ``pssm_hard=True``) else ``pseudo`` to profile (NOT untempered
    ``pssm``). Compatibility covers representation/schedule formulas, not full AF2 workflow.
    """
    profile_src: SeqChannelSource = "hard_ste" if pssm_hard else "pseudo"
    _validate_step_counts(
        soft_iters=soft_iters,
        temp_iters=temp_iters,
        hard_iters=hard_iters,
        recycle_count=recycle_count,
    )

    return _staged_schedule(
        names=(
            "colabdesign_stage1_logits_to_soft",
            "colabdesign_stage2_temp_anneal",
            "colabdesign_stage3_hard_ste",
        ),
        counts=(soft_iters, temp_iters, hard_iters),
        alpha=alpha,
        end_temperature=end_temperature,
        atomic_feature_mode=atomic_feature_mode,
        recycle_count=recycle_count,
        recycle_grad_mode=recycle_grad_mode,
        ramp_recycles=ramp_recycles,
        learning_rate=learning_rate,
        aa_bias=aa_bias,
        allowed_aa_mask=allowed_aa_mask,
        profile_source=profile_src,
    )


def bindcraft2_3stage_schedule(
    *,
    logit_iters: int = 75,
    anneal_iters: int = 45,
    hard_iters: int = 15,
    alpha: float = 2.0,
    end_temperature: float = 0.01,
    atomic_feature_mode: AtomicFeatureMode = "dynamic_argmax",
    recycle_count: int = 0,
    recycle_grad_mode: RecycleGradMode = "full",
    learning_rate: float = 0.1,
    aa_bias: Any = None,
    allowed_aa_mask: Mapping[VarId, Any] | None = None,
) -> PhasedSchedule:
    """Representation/schedule preset aligned with ``BindCraft2@b972681``.

    Source verified: ``bindcraft/sequence_optimization.py:38-136``, ``bindcraft/af2.py:98-103,191``.
    Uses ``bias_placement="post_temp"``, ``discrete_projection_mode="probs_argmax"``,
    ``logits_mask_zero=True``, ``profile_source="hard_ste"``, and temperature-coupled LR scaling.
    """
    _validate_step_counts(logit_iters=logit_iters, anneal_iters=anneal_iters, hard_iters=hard_iters)

    return _staged_schedule(
        names=("bindcraft2_stage1_logits", "bindcraft2_stage2_anneal", "bindcraft2_stage3_onehot"),
        counts=(logit_iters, anneal_iters, hard_iters),
        alpha=alpha,
        end_temperature=end_temperature,
        atomic_feature_mode=atomic_feature_mode,
        recycle_count=recycle_count,
        recycle_grad_mode=recycle_grad_mode,
        learning_rate=learning_rate,
        aa_bias=aa_bias,
        allowed_aa_mask=allowed_aa_mask,
        profile_source="hard_ste",
        bias_placement="post_temp",
    )


def switchcraft_4stage_schedule(
    *,
    warmup_iters: int = 30,
    explore_iters: int = 100,
    anneal_iters: int = 100,
    hard_iters: int = 10,
    alpha: float = 2.0,
    end_temperature: float = 0.01,
    atomic_feature_mode: AtomicFeatureMode = "fixed_x",
    recycle_count: int = 0,
    recycle_grad_mode: RecycleGradMode = "full",
    warmup_lr: float = 0.2,
    learning_rate: float = 0.1,
    aa_bias: Any = None,
    allowed_aa_mask: Mapping[VarId, Any] | None = None,
) -> PhasedSchedule:
    """Representation/schedule preset aligned with ``switchcraft@67ffc0d``.

    Source verified: ``designer.py:229-270,326-370``, ``utils/mydesign_utils.py:215-256``.
    Uses ``pre_temp``, ``probs_argmax``, 0-based ``i / iters`` annealing, and explicit
    ``msa_query_grad=False`` / ``profile_grad=False`` (detached MSA/profile channels).
    """
    _validate_step_counts(
        warmup_iters=warmup_iters,
        explore_iters=explore_iters,
        anneal_iters=anneal_iters,
        hard_iters=hard_iters,
    )

    return _staged_schedule(
        names=(
            "switchcraft_stage2_exploration",
            "switchcraft_stage3_anneal",
            "switchcraft_stage4_argmax_ste",
        ),
        counts=(explore_iters, anneal_iters, hard_iters),
        alpha=alpha,
        end_temperature=end_temperature,
        atomic_feature_mode=atomic_feature_mode,
        recycle_count=recycle_count,
        recycle_grad_mode=recycle_grad_mode,
        learning_rate=learning_rate,
        aa_bias=aa_bias,
        allowed_aa_mask=allowed_aa_mask,
        warmup_iters=warmup_iters,
        warmup_lr=warmup_lr,
        endpoint="switchcraft_0based",
        msa_query_grad=False,
        profile_grad=False,
    )


def _staged_schedule(
    names: tuple[str, str, str],
    counts: tuple[int, int, int],
    end_temperature: float,
    recycle_count: int,
    learning_rate: float,
    *,
    endpoint: EndpointConvention = "colabdesign_1based",
    ramp_recycles: bool = False,
    warmup_iters: int = 0,
    warmup_lr: float = 0.2,
    **settings: Any,
) -> PhasedSchedule:
    """Common ramp, anneal and discrete phases with preset-specific endpoint conventions."""
    phase = partial(
        SchedulePhaseSpec,
        discrete_projection_mode="probs_argmax",
        temp_lr_scaling=True,
        recycle_count=recycle_count,
        learning_rate=learning_rate,
        **settings,
    )
    curve = partial(ParamCurve, endpoint_convention=endpoint)
    phases = []
    if warmup_iters:
        phases.append(
            phase(
                phase_id="switchcraft_stage1_warmup",
                steps=warmup_iters,
                mode="soft",
                learning_rate=warmup_lr,
            )
        )
    if counts[0]:
        recycles = curve(start=0, end=recycle_count) if ramp_recycles and recycle_count else recycle_count
        phases.append(
            phase(
                phase_id=names[0],
                steps=counts[0],
                soft_weight=curve(start=0, end=1),
                recycle_count=recycles,
            )
        )
    if counts[1]:
        phases.append(
            phase(
                phase_id=names[1],
                steps=counts[1],
                mode="soft",
                temperature=curve(start=1, end=end_temperature, curve="quadratic_decay"),
            )
        )
    if counts[2]:
        phases.append(
            phase(
                phase_id=names[2],
                steps=counts[2],
                mode="hard",
                temperature=end_temperature,
                hard_weight=1.0,
            )
        )
    if not phases:
        raise ValueError("A staged schedule requires at least one non-empty phase.")
    return PhasedSchedule(phases)
