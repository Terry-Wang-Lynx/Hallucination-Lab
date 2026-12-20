"""Map each step from 0 through N to the settings used at that point.

A schedule with N updates still needs settings at N for the final discrete
evaluation. Adaptive schedules advance from t using only the observation
made at t. The named presets construct ordinary replaceable schedules.
"""

from __future__ import annotations

import dataclasses
import math
from types import MappingProxyType
from typing import Any, Literal, Mapping, Sequence, get_args

from hallucination_lab.contracts import (
    AtomicFeatureMode,
    BiasPlacement,
    Diagnostic,
    DiscreteProjectionMode,
    ErrorCode,
    HallucinationLabError,
    HardDecision,
    RecycleGradMode,
    SCHEMA_VERSION,
    ScheduleProtocol,
    ScheduleState,
    SeqChannelSource,
    SeqRepMode,
    SeqRepresentationParams,
    SteBackend,
    StepObs,
    VarId,
    sha256_canonical_json,
)

CurveKind = Literal["constant", "linear", "quadratic_decay", "cosine", "exponential"]
EndpointConvention = Literal["zero_to_one", "colabdesign_1based", "switchcraft_0based"]
TerminalRule = Literal["last_phase_end", "explicit"]


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _canonicalize_for_digest(value: Any) -> Any:
    """Convert arbitrary JSON-like or array-like values to canonical JSON data without NumPy/JAX."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.EXECUTION,
                    phase="schedule.digest",
                    impact="Non-finite schedule value cannot be digested.",
                    message=f"Non-finite float in schedule state: {value!r}.",
                )
            )
        return value
    if isinstance(value, Mapping):
        return {str(k): _canonicalize_for_digest(value[k]) for k in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_canonicalize_for_digest(v) for v in value]
    if hasattr(value, "tolist"):
        return {
            "__array__": True,
            "shape": list(getattr(value, "shape", ())),
            "dtype": str(getattr(value, "dtype", "")),
            "data": _canonicalize_for_digest(value.tolist()),
        }
    raise HallucinationLabError(
        Diagnostic(
            code=ErrorCode.CONTRACT,
            phase="schedule.digest",
            impact="Schedule state contains non-serializable value.",
            message=f"Unsupported value type in schedule state: {type(value).__name__}.",
        )
    )


def _serialize_rep_scalars(rp: SeqRepresentationParams) -> dict[str, Any]:
    """The snapshot stores arrays separately. Its digest also covers those arrays."""
    return {
        "mode": rp.mode,
        "alpha": float(rp.alpha),
        "temperature": float(rp.temperature),
        "soft_weight": float(rp.soft_weight),
        "hard_weight": float(rp.hard_weight),
        "bias_placement": rp.bias_placement,
        "discrete_projection_mode": rp.discrete_projection_mode,
        "ste_backend": rp.ste_backend,
        "logits_mask_zero": bool(rp.logits_mask_zero),
        "token_seq_source": rp.token_seq_source,
        "msa_query_source": rp.msa_query_source,
        "profile_source": rp.profile_source,
        "msa_query_grad": bool(rp.msa_query_grad),
        "profile_grad": bool(rp.profile_grad),
    }


def compute_schedule_state_digest(
    *,
    step_index: int,
    total_steps: int,
    is_terminal: bool,
    phase_id: str,
    rep_params: SeqRepresentationParams,
    atomic_feature_mode: AtomicFeatureMode,
    recycle_count: int,
    recycle_grad_mode: RecycleGradMode,
    loss_params: Mapping[str, Any],
    opt_params: Mapping[str, Any],
    internal_state: Mapping[str, Any],
    version: int = SCHEMA_VERSION,
) -> str:
    """Compute a deterministic SHA-256 digest of a ``ScheduleState``."""
    payload = {
        "version": version,
        "step_index": step_index,
        "total_steps": total_steps,
        "is_terminal": is_terminal,
        "phase_id": phase_id,
        "rep_params": {
            **_serialize_rep_scalars(rep_params),
            "aa_bias": _canonicalize_for_digest(rep_params.aa_bias),
            "allowed_aa_mask": _canonicalize_for_digest(rep_params.allowed_aa_mask),
        },
        "atomic_feature_mode": atomic_feature_mode,
        "recycle_count": recycle_count,
        "recycle_grad_mode": recycle_grad_mode,
        "loss_params": _canonicalize_for_digest(loss_params),
        "opt_params": _canonicalize_for_digest(opt_params),
        "internal_state": _canonicalize_for_digest(internal_state),
    }
    return sha256_canonical_json(payload)


def make_schedule_state(
    *,
    step_index: int,
    total_steps: int,
    is_terminal: bool,
    phase_id: str,
    rep_params: SeqRepresentationParams,
    atomic_feature_mode: AtomicFeatureMode,
    recycle_count: int,
    recycle_grad_mode: RecycleGradMode = "full",
    loss_params: Mapping[str, Any] = (),  # type: ignore[assignment]
    opt_params: Mapping[str, Any] = (),   # type: ignore[assignment]
    internal_state: Mapping[str, Any] = (),  # type: ignore[assignment]
) -> ScheduleState:
    """Construct a validated ``ScheduleState`` with a populated ``schedule_digest``."""
    lp = dict(loss_params) if loss_params else {}
    op = dict(opt_params) if opt_params else {}
    ist = dict(internal_state) if internal_state else {}
    digest = compute_schedule_state_digest(
        step_index=step_index,
        total_steps=total_steps,
        is_terminal=is_terminal,
        phase_id=phase_id,
        rep_params=rep_params,
        atomic_feature_mode=atomic_feature_mode,
        recycle_count=recycle_count,
        recycle_grad_mode=recycle_grad_mode,
        loss_params=lp,
        opt_params=op,
        internal_state=ist,
    )
    return ScheduleState(
        step_index=step_index,
        total_steps=total_steps,
        is_terminal=is_terminal,
        phase_id=phase_id,
        rep_params=rep_params,
        atomic_feature_mode=atomic_feature_mode,
        recycle_count=recycle_count,
        recycle_grad_mode=recycle_grad_mode,
        loss_params=lp,
        opt_params=op,
        internal_state=ist,
        schedule_digest=digest,
    )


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
        if self.curve == "linear":
            return s + (e - s) * u
        if self.curve == "quadratic_decay":
            return e + (s - e) * ((1.0 - u) ** 2)
        if self.curve == "cosine":
            return e + 0.5 * (s - e) * (1.0 + math.cos(math.pi * u))
        if self.curve == "exponential":
            ratio = e / s
            if ratio == 0.0 or not math.isfinite(ratio):
                return math.exp((1.0 - u) * math.log(s) + u * math.log(e))
            return s * (ratio ** u)
        raise ValueError(f"Unknown curve kind: {self.curve!r}.")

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


def _canonicalize_spec_value(value: Any) -> Any:
    """Canonicalize full schedule specification values (including ParamCurve and array-likes)."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.EXECUTION,
                    phase="schedule.spec_digest",
                    impact="Non-finite schedule specification value cannot be digested.",
                    message=f"Non-finite float in schedule specification: {value!r}.",
                )
            )
        return value
    if isinstance(value, ParamCurve):
        return {
            "__param_curve__": True,
            "start": float(value.start),
            "end": float(value.start if value.end is None else value.end),
            "curve": value.curve,
            "endpoint_convention": value.endpoint_convention,
        }
    if isinstance(value, SchedulePhaseSpec):
        return value.to_spec_payload()
    if isinstance(value, Mapping):
        return {str(k): _canonicalize_spec_value(value[k]) for k in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_canonicalize_spec_value(v) for v in value]
    if hasattr(value, "tolist"):
        return {
            "__array__": True,
            "shape": list(getattr(value, "shape", ())),
            "dtype": str(getattr(value, "dtype", "")),
            "data": _canonicalize_spec_value(value.tolist()),
        }
    raise HallucinationLabError(
        Diagnostic(
            code=ErrorCode.CONTRACT,
            phase="schedule.spec_digest",
            impact="Schedule specification contains non-canonicalizable value.",
            message=f"Unsupported value type in schedule specification: {type(value).__name__}.",
        )
    )


def _canonicalize_float_or_curve(field_name: str, value: float | ParamCurve) -> Any:
    if isinstance(value, ParamCurve):
        return _canonicalize_spec_value(value)
    if not _is_finite_number(value):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONFIG,
                phase="schedule.spec_digest",
                field=field_name,
                impact="Schedule specification scalar must be finite.",
                message=f"SchedulePhaseSpec.{field_name} must be finite float or ParamCurve, got {value!r}.",
            )
        )
    return float(value)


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
        if not isinstance(self.loss_params, Mapping):
            raise ValueError(
                f"SchedulePhaseSpec.loss_params must be a Mapping, got {type(self.loss_params).__name__}."
            )
        if not isinstance(self.opt_params, Mapping):
            raise ValueError(
                f"SchedulePhaseSpec.opt_params must be a Mapping, got {type(self.opt_params).__name__}."
            )
        object.__setattr__(self, "loss_params", _freeze_spec_container(self.loss_params))
        object.__setattr__(self, "opt_params", _freeze_spec_container(self.opt_params))
        if isinstance(self.aa_bias, Mapping):
            object.__setattr__(self, "aa_bias", MappingProxyType(dict(self.aa_bias)))
        if self.allowed_aa_mask is not None:
            if not isinstance(self.allowed_aa_mask, Mapping):
                raise ValueError(
                    "SchedulePhaseSpec.allowed_aa_mask must be Mapping | None, "
                    f"got {type(self.allowed_aa_mask).__name__}."
                )
            object.__setattr__(self, "allowed_aa_mask", MappingProxyType(dict(self.allowed_aa_mask)))

    def to_spec_payload(self) -> dict[str, Any]:
        """Return canonical JSON-serializable payload covering ALL phase configuration fields."""
        return {
            "phase_id": self.phase_id,
            "steps": int(self.steps),
            "mode": self.mode,
            "alpha": _canonicalize_float_or_curve("alpha", self.alpha),
            "temperature": _canonicalize_float_or_curve("temperature", self.temperature),
            "soft_weight": _canonicalize_float_or_curve("soft_weight", self.soft_weight),
            "hard_weight": _canonicalize_float_or_curve("hard_weight", self.hard_weight),
            "atomic_feature_mode": self.atomic_feature_mode,
            "recycle_count": _canonicalize_spec_value(self.recycle_count),
            "recycle_grad_mode": self.recycle_grad_mode,
            "bias_placement": self.bias_placement,
            "discrete_projection_mode": self.discrete_projection_mode,
            "ste_backend": self.ste_backend,
            "logits_mask_zero": bool(self.logits_mask_zero),
            "token_seq_source": self.token_seq_source,
            "msa_query_source": self.msa_query_source,
            "profile_source": self.profile_source,
            "msa_query_grad": bool(self.msa_query_grad),
            "profile_grad": bool(self.profile_grad),
            "aa_bias": _canonicalize_spec_value(self.aa_bias),
            "allowed_aa_mask": _canonicalize_spec_value(self.allowed_aa_mask),
            "learning_rate": (
                None
                if self.learning_rate is None
                else _canonicalize_float_or_curve("learning_rate", self.learning_rate)
            ),
            "step_scale": _canonicalize_float_or_curve("step_scale", self.step_scale),
            "temp_lr_scaling": bool(self.temp_lr_scaling),
            "loss_params": _canonicalize_spec_value(self.loss_params),
            "opt_params": _canonicalize_spec_value(self.opt_params),
        }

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

        return make_schedule_state(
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

        if self._total_steps == 0:
            if terminal_spec is None:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.CONFIG,
                        phase="schedule",
                        field="terminal_spec",
                        impact="Zero-step schedule requires explicit terminal_spec to define S_0.",
                        message="When phases is empty (total_steps == 0), terminal_spec must be provided.",
                    )
                )
        elif terminal_rule == "explicit" and terminal_spec is None:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONFIG,
                    phase="schedule",
                    field="terminal_spec",
                    impact="Explicit terminal_rule requires terminal_spec.",
                    message="terminal_rule=explicit requires non-None terminal_spec.",
                )
            )

        if self._terminal_rule not in ("last_phase_end", "explicit"):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONFIG,
                    phase="schedule",
                    field="terminal_rule",
                    impact="Unsupported PhasedSchedule terminal_rule.",
                    message=f"terminal_rule must be 'last_phase_end' or 'explicit', got {self._terminal_rule!r}.",
                )
            )
        for idx, p in enumerate(self._phases):
            if not isinstance(p, SchedulePhaseSpec):
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.CONTRACT,
                        phase="schedule",
                        field=f"phases[{idx}]",
                        impact="PhasedSchedule phases must be SchedulePhaseSpec records.",
                        message=f"Expected SchedulePhaseSpec at phases[{idx}], got {type(p).__name__}.",
                    )
                )
        if self._terminal_spec is not None and not isinstance(self._terminal_spec, SchedulePhaseSpec):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="schedule",
                    field="terminal_spec",
                    impact="PhasedSchedule.terminal_spec must be SchedulePhaseSpec | None.",
                    message=f"Expected SchedulePhaseSpec, got {type(self._terminal_spec).__name__}.",
                )
            )

        # Precompute phase start boundaries for O(P) lookup.
        self._boundaries: list[tuple[int, int, SchedulePhaseSpec]] = []
        cursor = 0
        for p in self._phases:
            self._boundaries.append((cursor, cursor + p.steps, p))
            cursor += p.steps
        self._spec_digest: str = self.compute_spec_digest()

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

    @property
    def spec_digest(self) -> str:
        """Full-configuration SHA-256 identity (distinct from per-step ScheduleState.schedule_digest)."""
        return self._spec_digest

    def compute_spec_digest(self) -> str:
        """Recompute deterministic SHA-256 spec identity over ALL PhasedSchedule configuration."""
        return sha256_canonical_json({
            "kind": "PhasedSchedule",
            "version": SCHEMA_VERSION,
            "total_steps": self._total_steps,
            "terminal_rule": self._terminal_rule,
            "phases": [p.to_spec_payload() for p in self._phases],
            "terminal_spec": (
                None if self._terminal_spec is None else self._terminal_spec.to_spec_payload()
            ),
        })

    def verify_spec_digest(self) -> str:
        """Verify that ``spec_digest`` matches the live full configuration of this schedule."""
        expected = self.compute_spec_digest()
        if self._spec_digest != expected:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="schedule.spec_digest",
                    field="schedule.spec_digest",
                    impact="PhasedSchedule configuration changed or spec_digest was tampered.",
                    message=(
                        f"PhasedSchedule.spec_digest mismatch: got {self._spec_digest!r}, "
                        f"expected {expected!r}."
                    ),
                )
            )
        return expected

    def state_at(self, step_index: int) -> ScheduleState:
        """Evaluate ``ScheduleState`` at any integer ``k`` in closed interval ``[0, N]``."""
        if not isinstance(step_index, int) or isinstance(step_index, bool):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="schedule",
                    field="step_index",
                    impact="Schedule step_index must be an integer.",
                    message=f"step_index must be int, got {step_index!r}.",
                )
            )
        if not (0 <= step_index <= self._total_steps):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="schedule",
                    field="step_index",
                    impact="Requested step outside closed schedule interval [0, N].",
                    message=f"step_index={step_index} outside closed interval [0, {self._total_steps}].",
                )
            )
        if step_index == self._total_steps:
            if self._terminal_spec is not None and (
                self._terminal_rule == "explicit" or self._total_steps == 0
            ):
                spec = self._terminal_spec
                return spec.evaluate_state(
                    step_index=step_index,
                    total_steps=self._total_steps,
                    local_step=spec.steps - 1,
                    is_terminal=True,
                    internal_state={"terminal_rule": "explicit"},
                )
            last_phase = self._phases[-1]
            return last_phase.evaluate_state(
                step_index=step_index,
                total_steps=self._total_steps,
                local_step=last_phase.steps - 1,
                is_terminal=True,
                internal_state={"terminal_rule": "last_phase_end"},
            )

        for start, end, phase in self._boundaries:
            if start <= step_index < end:
                return phase.evaluate_state(
                    step_index=step_index,
                    total_steps=self._total_steps,
                    local_step=step_index - start,
                    is_terminal=False,
                )
        raise AssertionError("Unreachable phase boundary lookup.")  # pragma: no cover

    def initial_state(self) -> ScheduleState:
        return self.state_at(0)

    def advance(self, prev_state: ScheduleState, obs: StepObs | None = None) -> ScheduleState:
        if prev_state.total_steps != self._total_steps:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="schedule.advance",
                    field="total_steps",
                    impact="ScheduleState does not belong to this schedule.",
                    message=(
                        f"ScheduleState.total_steps={prev_state.total_steps} != "
                        f"schedule.total_steps={self._total_steps}."
                    ),
                )
            )
        if prev_state.is_terminal or prev_state.step_index >= self._total_steps:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="schedule.advance",
                    field="step_index",
                    impact="Cannot advance schedule past terminal state k=N.",
                    message=(
                        f"Cannot advance terminal ScheduleState at step_index={prev_state.step_index} "
                        f"(total_steps={self._total_steps})."
                    ),
                )
            )
        if obs is not None and obs.step_index != prev_state.step_index:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="schedule.advance",
                    field="obs.step_index",
                    impact="Next schedule state S_{t+1} may only depend on observation at step <= t.",
                    message=(
                        f"Causal violation: obs.step_index={obs.step_index} does not match "
                        f"prev_state.step_index={prev_state.step_index}."
                    ),
                )
            )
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
        self._spec_digest: str | None = self.compute_spec_digest()

    @property
    def total_steps(self) -> int:
        return self._base.total_steps

    @property
    def base_schedule(self) -> ScheduleProtocol:
        return self._base

    @property
    def patience(self) -> int:
        return self._patience

    @property
    def decay_factor(self) -> float:
        return self._decay_factor

    @property
    def min_lr_multiplier(self) -> float:
        return self._min_lr_multiplier

    @property
    def min_delta(self) -> float:
        return self._min_delta

    @property
    def spec_digest(self) -> str | None:
        """Full-configuration SHA-256 identity, or ``None`` if wrapped base lacks verifiable identity."""
        return self._spec_digest

    def compute_spec_digest(self) -> str | None:
        """Recompute deterministic spec identity over wrapped base + all adaptive parameters."""
        base_digest = get_schedule_spec_digest(self._base, phase="schedule.spec_digest")
        if base_digest is None:
            return None
        return sha256_canonical_json({
            "kind": "AdaptivePlateauSchedule",
            "version": SCHEMA_VERSION,
            "total_steps": int(self._base.total_steps),
            "base_schedule_spec_digest": base_digest,
            "patience": self._patience,
            "decay_factor": self._decay_factor,
            "min_lr_multiplier": self._min_lr_multiplier,
            "min_delta": self._min_delta,
        })

    def verify_spec_digest(self) -> str | None:
        """Verify that ``spec_digest`` matches the live configuration of this adaptive schedule."""
        expected = self.compute_spec_digest()
        if self._spec_digest != expected:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="schedule.spec_digest",
                    field="schedule.spec_digest",
                    impact="AdaptivePlateauSchedule configuration changed or spec_digest was tampered.",
                    message=(
                        f"AdaptivePlateauSchedule.spec_digest mismatch: got {self._spec_digest!r}, "
                        f"expected {expected!r}."
                    ),
                )
            )
        return expected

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
        return make_schedule_state(
            step_index=base_state.step_index,
            total_steps=base_state.total_steps,
            is_terminal=base_state.is_terminal,
            phase_id=base_state.phase_id,
            rep_params=base_state.rep_params,
            atomic_feature_mode=base_state.atomic_feature_mode,
            recycle_count=base_state.recycle_count,
            recycle_grad_mode=base_state.recycle_grad_mode,
            loss_params=base_state.loss_params,
            opt_params=opt_p,
            internal_state=merged_internal,
        )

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
        if prev_state.is_terminal or prev_state.step_index >= self.total_steps:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="schedule.advance",
                    field="step_index",
                    impact="Cannot advance terminal adaptive schedule.",
                    message=f"Cannot advance past terminal step {prev_state.step_index}.",
                )
            )
        if obs is not None and obs.step_index != prev_state.step_index:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="schedule.advance",
                    field="obs.step_index",
                    impact="Adaptive schedule transition S_{t+1} cannot depend on future steps.",
                    message=(
                        f"Causal violation: obs.step_index={obs.step_index} != "
                        f"prev_state.step_index={prev_state.step_index}."
                    ),
                )
            )

        adaptive = dict(
            prev_state.internal_state.get(
                "adaptive_plateau",
                {
                    "best_opt_loss": None,
                    "plateau_count": 0,
                    "lr_multiplier": 1.0,
                    "last_obs_step": None,
                },
            )
        )
        if obs is not None:
            if not math.isfinite(obs.total_loss):
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.EXECUTION,
                        phase="schedule.advance",
                        field="obs.total_loss",
                        impact="Non-finite observation cannot drive adaptive schedule.",
                        message=f"obs.total_loss must be finite, got {obs.total_loss!r}.",
                    )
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


def serialize_schedule_state(state: ScheduleState) -> dict[str, Any]:
    """Serialize ``ScheduleState`` into a pure JSON-serializable host dictionary."""
    rp = state.rep_params
    return {
        "version": state.version,
        "step_index": state.step_index,
        "total_steps": state.total_steps,
        "is_terminal": state.is_terminal,
        "phase_id": state.phase_id,
        "rep_params": _serialize_rep_scalars(rp),
        "atomic_feature_mode": state.atomic_feature_mode,
        "recycle_count": state.recycle_count,
        "recycle_grad_mode": state.recycle_grad_mode,
        "loss_params": _canonicalize_for_digest(state.loss_params),
        "opt_params": _canonicalize_for_digest(state.opt_params),
        "internal_state": _canonicalize_for_digest(state.internal_state),
        "schedule_digest": state.schedule_digest,
    }


def get_schedule_spec_digest(
    schedule: ScheduleProtocol,
    *,
    phase: str = "schedule",
) -> str | None:
    """Return a schedule's verifiable full-configuration ``spec_digest``, or ``None`` if unavailable.

    Built-in ``PhasedSchedule`` and ``AdaptivePlateauSchedule`` (when wrapping a
    verifiable base schedule) expose deterministic SHA-256 spec identities covering
    ALL configuration fields. Custom ``ScheduleProtocol`` implementations that do
    not expose an explicit verifiable ``spec_digest`` return ``None`` (they may run
    anew, but cannot claim resumability). Never infers identity from ``repr`` or
    ``total_steps`` alone.
    """
    if isinstance(schedule, PhasedSchedule):
        return schedule.verify_spec_digest()
    if isinstance(schedule, AdaptivePlateauSchedule):
        return schedule.verify_spec_digest()

    compute_fn = getattr(schedule, "compute_spec_digest", None)
    raw_attr = getattr(schedule, "spec_digest", None)
    if callable(compute_fn):
        computed = compute_fn()
        if computed is None:
            if raw_attr is not None and raw_attr != "":
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.INTEGRITY,
                        phase=phase,
                        field="schedule.spec_digest",
                        impact="Custom schedule spec_digest disagrees with compute_spec_digest().",
                        message=(
                            f"Custom schedule {type(schedule).__name__} returned None from "
                            f"compute_spec_digest() while spec_digest={raw_attr!r}."
                        ),
                    )
                )
            return None
        if not isinstance(computed, str) or not computed:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase=phase,
                    field="schedule.spec_digest",
                    impact="Custom schedule compute_spec_digest() must return a non-empty str or None.",
                    message=(
                        f"Custom schedule {type(schedule).__name__}.compute_spec_digest() "
                        f"returned invalid value {computed!r}."
                    ),
                )
            )
        if raw_attr is not None and raw_attr != "" and raw_attr != computed:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase=phase,
                    field="schedule.spec_digest",
                    impact="Custom schedule spec_digest disagrees with compute_spec_digest().",
                    message=(
                        f"Custom schedule {type(schedule).__name__} spec_digest={raw_attr!r} != "
                        f"compute_spec_digest()={computed!r}."
                    ),
                )
            )
        return computed

    if raw_attr is not None:
        if not isinstance(raw_attr, str):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase=phase,
                    field="schedule.spec_digest",
                    impact="Schedule spec_digest must be a non-empty str or None.",
                    message=(
                        f"Custom schedule {type(schedule).__name__}.spec_digest must be str | None, "
                        f"got {type(raw_attr).__name__}."
                    ),
                )
            )
        return raw_attr if raw_attr else None

    return None


def verify_schedule_state_digest(
    state: ScheduleState,
    *,
    phase: str = "schedule.state",
) -> str:
    """Recompute and verify ``ScheduleState.schedule_digest`` (rejects empty or tampered digests)."""
    if not isinstance(state, ScheduleState):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="schedule_state",
                impact="Expected ScheduleState instance.",
                message=f"Expected ScheduleState, got {type(state).__name__}.",
            )
        )
    if isinstance(state.version, bool) or state.version != SCHEMA_VERSION:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="schedule_state.version",
                impact="Unsupported ScheduleState schema version.",
                message=f"Expected ScheduleState.version=={SCHEMA_VERSION}, got {state.version!r}.",
            )
        )
    if not isinstance(state.schedule_digest, str) or not state.schedule_digest:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="schedule_state.schedule_digest",
                impact="ScheduleState requires a non-empty verified schedule_digest; empty digest cannot bypass validation.",
                message=f"ScheduleState.schedule_digest is missing or empty ({state.schedule_digest!r}).",
            )
        )
    recomputed = compute_schedule_state_digest(
        step_index=state.step_index,
        total_steps=state.total_steps,
        is_terminal=state.is_terminal,
        phase_id=state.phase_id,
        rep_params=state.rep_params,
        atomic_feature_mode=state.atomic_feature_mode,
        recycle_count=state.recycle_count,
        recycle_grad_mode=state.recycle_grad_mode,
        loss_params=state.loss_params,
        opt_params=state.opt_params,
        internal_state=state.internal_state,
        version=state.version,
    )
    if state.schedule_digest != recomputed:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="schedule_state.schedule_digest",
                impact="Saved ScheduleState payload disagrees with its declared schedule_digest.",
                message=(
                    f"ScheduleState.schedule_digest mismatch: stored={state.schedule_digest!r}, "
                    f"recomputed={recomputed!r}."
                ),
            )
        )
    return recomputed


_ADAPTIVE_PLATEAU_REQUIRED_KEYS: frozenset[str] = frozenset({
    "best_opt_loss",
    "plateau_count",
    "lr_multiplier",
    "last_obs_step",
})


def _validate_adaptive_plateau_internal_state(
    schedule: AdaptivePlateauSchedule,
    schedule_state: ScheduleState,
    *,
    phase: str,
) -> Mapping[str, Any]:
    adaptive = schedule_state.internal_state.get("adaptive_plateau")
    if not isinstance(adaptive, Mapping):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="schedule_state.internal_state.adaptive_plateau",
                impact="AdaptivePlateauSchedule resume requires saved adaptive_plateau internal_state.",
                message="ScheduleState.internal_state is missing mapping 'adaptive_plateau'.",
            )
        )
    if set(adaptive.keys()) != _ADAPTIVE_PLATEAU_REQUIRED_KEYS:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="schedule_state.internal_state.adaptive_plateau",
                impact="Saved adaptive_plateau internal_state has unexpected or missing keys.",
                message=(
                    f"adaptive_plateau keys {sorted(adaptive.keys())} != "
                    f"{sorted(_ADAPTIVE_PLATEAU_REQUIRED_KEYS)}."
                ),
            )
        )
    best_opt_loss = adaptive["best_opt_loss"]
    if best_opt_loss is not None and not _is_finite_number(best_opt_loss):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="schedule_state.internal_state.adaptive_plateau.best_opt_loss",
                impact="Saved adaptive best_opt_loss must be None or a finite real number.",
                message=f"Invalid best_opt_loss: {best_opt_loss!r}.",
            )
        )
    plateau_count = adaptive["plateau_count"]
    if (
        not isinstance(plateau_count, int)
        or isinstance(plateau_count, bool)
        or not (0 <= plateau_count < schedule.patience)
    ):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="schedule_state.internal_state.adaptive_plateau.plateau_count",
                impact="Saved adaptive plateau_count lies outside [0, patience).",
                message=(
                    f"Invalid plateau_count={plateau_count!r} for patience={schedule.patience}."
                ),
            )
        )
    lr_mult = adaptive["lr_multiplier"]
    if (
        not _is_finite_number(lr_mult)
        or float(lr_mult) < schedule.min_lr_multiplier - 1e-12
        or float(lr_mult) > 1.0 + 1e-12
    ):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="schedule_state.internal_state.adaptive_plateau.lr_multiplier",
                impact="Saved adaptive lr_multiplier lies outside [min_lr_multiplier, 1.0].",
                message=(
                    f"Invalid lr_multiplier={lr_mult!r} for "
                    f"min_lr_multiplier={schedule.min_lr_multiplier}."
                ),
            )
        )
    last_obs_step = adaptive["last_obs_step"]
    if last_obs_step is not None:
        if (
            not isinstance(last_obs_step, int)
            or isinstance(last_obs_step, bool)
            or schedule_state.step_index == 0
            or not (0 <= last_obs_step < schedule_state.step_index)
        ):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase=phase,
                    field="schedule_state.internal_state.adaptive_plateau.last_obs_step",
                    impact="Saved adaptive last_obs_step violates causal step bounds [0, step_index).",
                    message=(
                        f"Invalid last_obs_step={last_obs_step!r} at "
                        f"step_index={schedule_state.step_index}."
                    ),
                )
            )
    return adaptive


def validate_resumed_schedule_state(
    schedule: ScheduleProtocol,
    schedule_state: ScheduleState,
    *,
    saved_schedule_spec_digest: str,
    expected_step_index: int | None = None,
    hard_decision: HardDecision | None = None,
    phase: str = "schedule.resume",
) -> tuple[str, str]:
    """Validate stored ``ScheduleState`` and active schedule spec compatibility on resume.

    Strictly read-only: NEVER calls ``advance()``, never re-projects ``HardDecision``,
    and never resets saved adaptive/schedule state.

    Returns:
      ``(verified_schedule_state_digest, verified_schedule_spec_digest)``.
    """
    active_spec_digest = get_schedule_spec_digest(schedule, phase=phase)
    if active_spec_digest is None:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="schedule.spec_digest",
                impact=(
                    "Custom schedule without a verifiable full-configuration spec identity "
                    "may run anew but cannot claim resumability."
                ),
                message=(
                    f"Schedule {type(schedule).__name__} does not expose a verifiable "
                    "spec_digest and therefore does not support resume."
                ),
            )
        )
    if not isinstance(saved_schedule_spec_digest, str) or not saved_schedule_spec_digest:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="loop_state.schedule_spec_digest",
                impact=(
                    "Resumed LoopState lacks a verifiable schedule_spec_digest; "
                    "cannot verify compatibility with active schedule."
                ),
                message=(
                    "LoopState.schedule_spec_digest must be a non-empty verified digest on resume, "
                    f"got {saved_schedule_spec_digest!r}."
                ),
            )
        )
    if saved_schedule_spec_digest != active_spec_digest:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="loop_state.schedule_spec_digest",
                impact="Saved LoopState.schedule_spec_digest disagrees with active schedule specification.",
                message=(
                    f"schedule_spec_digest mismatch on resume: saved={saved_schedule_spec_digest!r}, "
                    f"active={active_spec_digest!r}."
                ),
            )
        )

    verified_state_digest = verify_schedule_state_digest(schedule_state, phase=phase)

    if schedule_state.total_steps != schedule.total_steps:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="schedule_state.total_steps",
                impact="Saved ScheduleState.total_steps disagrees with active schedule.",
                message=(
                    f"ScheduleState.total_steps={schedule_state.total_steps} != "
                    f"schedule.total_steps={schedule.total_steps}."
                ),
            )
        )
    if not (0 <= schedule_state.step_index <= schedule.total_steps):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="schedule_state.step_index",
                impact="Saved ScheduleState.step_index lies outside closed interval [0, total_steps].",
                message=(
                    f"ScheduleState.step_index={schedule_state.step_index} outside "
                    f"[0, {schedule.total_steps}]."
                ),
            )
        )
    expected_terminal = schedule_state.step_index == schedule.total_steps
    if schedule_state.is_terminal != expected_terminal:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="schedule_state.is_terminal",
                impact="Saved ScheduleState.is_terminal disagrees with step_index/total_steps.",
                message=(
                    f"ScheduleState.is_terminal={schedule_state.is_terminal} != "
                    f"{expected_terminal} at step_index={schedule_state.step_index}."
                ),
            )
        )
    if expected_step_index is not None and schedule_state.step_index != expected_step_index:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="schedule_state.step_index",
                impact="Saved ScheduleState.step_index disagrees with LoopState.step_index.",
                message=(
                    f"ScheduleState.step_index={schedule_state.step_index} != "
                    f"expected step_index={expected_step_index}."
                ),
            )
        )

    if hard_decision is not None:
        if not isinstance(hard_decision, HardDecision):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase=phase,
                    field="hard_decision",
                    impact="Expected HardDecision instance for resume schedule check.",
                    message=f"Expected HardDecision, got {type(hard_decision).__name__}.",
                )
            )
        try:
            hard_decision.verify_digest()
        except ValueError as exc:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase=phase,
                    field="hard_decision.decision_digest",
                    impact="HardDecision integrity verification failed on resume.",
                    message=str(exc),
                )
            ) from exc
        if hard_decision.schedule_digest != verified_state_digest:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase=phase,
                    field="hard_decision.schedule_digest",
                    impact="Retained HardDecision.schedule_digest disagrees with verified saved ScheduleState.",
                    message=(
                        f"HardDecision.schedule_digest={hard_decision.schedule_digest!r} != "
                        f"ScheduleState.schedule_digest={verified_state_digest!r}."
                    ),
                )
            )

    # Read-only consistency check against built-in schedule definitions (no advance/reset).
    if isinstance(schedule, PhasedSchedule):
        expected_state = schedule.state_at(schedule_state.step_index)
        if expected_state.schedule_digest != verified_state_digest:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase=phase,
                    field="schedule_state",
                    impact="Saved ScheduleState disagrees with active PhasedSchedule at step_index.",
                    message=(
                        f"Saved ScheduleState digest {verified_state_digest!r} does not match "
                        f"PhasedSchedule.state_at({schedule_state.step_index}) digest "
                        f"{expected_state.schedule_digest!r}."
                    ),
                )
            )
    elif isinstance(schedule, AdaptivePlateauSchedule):
        saved_adaptive = _validate_adaptive_plateau_internal_state(
            schedule, schedule_state, phase=phase
        )
        if isinstance(schedule.base_schedule, PhasedSchedule):
            base_state_k = schedule.base_schedule.state_at(schedule_state.step_index)
            expected_wrapped = schedule._wrap_state(base_state_k, saved_adaptive)
            if expected_wrapped.schedule_digest != verified_state_digest:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.INTEGRITY,
                        phase=phase,
                        field="schedule_state",
                        impact=(
                            "Saved ScheduleState disagrees with active AdaptivePlateauSchedule "
                            "base state and saved adaptive_plateau internal state."
                        ),
                        message=(
                            f"Saved ScheduleState digest {verified_state_digest!r} does not match "
                            f"reconstructed AdaptivePlateauSchedule state digest "
                            f"{expected_wrapped.schedule_digest!r} at step {schedule_state.step_index}."
                        ),
                    )
                )

    return verified_state_digest, active_spec_digest


def deserialize_schedule_state(
    payload: Mapping[str, Any],
    *,
    aa_bias: Any = None,
    allowed_aa_mask: Mapping[VarId, Any] | None = None,
) -> ScheduleState:
    """Restore ``ScheduleState`` from host JSON payload and strictly verify version & ``schedule_digest``."""
    if not isinstance(payload, Mapping):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="schedule.deserialize",
                field="payload",
                impact="Serialized ScheduleState payload must be a Mapping.",
                message=f"Expected Mapping payload, got {type(payload).__name__}.",
            )
        )
    raw_version = payload.get("version")
    if isinstance(raw_version, bool) or raw_version != SCHEMA_VERSION:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="schedule.deserialize",
                field="version",
                impact="Unsupported ScheduleState schema version.",
                message=f"Expected version={SCHEMA_VERSION}, got {raw_version!r}.",
            )
        )
    expected_digest = payload.get("schedule_digest")
    if not isinstance(expected_digest, str) or not expected_digest:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="schedule.deserialize",
                field="schedule_digest",
                impact="Serialized ScheduleState requires a non-empty schedule_digest; missing or empty digest cannot bypass verification.",
                message=(
                    "Serialized ScheduleState payload is missing a non-empty string "
                    f"schedule_digest (got {expected_digest!r})."
                ),
            )
        )
    try:
        rp_raw = payload["rep_params"]
        if not isinstance(rp_raw, Mapping):
            raise TypeError(f"rep_params must be a Mapping, got {type(rp_raw).__name__}.")
        rep_params = SeqRepresentationParams(
            mode=rp_raw["mode"],
            alpha=float(rp_raw["alpha"]),
            temperature=float(rp_raw["temperature"]),
            soft_weight=float(rp_raw["soft_weight"]),
            hard_weight=float(rp_raw["hard_weight"]),
            bias_placement=rp_raw["bias_placement"],
            discrete_projection_mode=rp_raw["discrete_projection_mode"],
            ste_backend=rp_raw["ste_backend"],
            logits_mask_zero=rp_raw["logits_mask_zero"],
            token_seq_source=rp_raw["token_seq_source"],
            msa_query_source=rp_raw["msa_query_source"],
            profile_source=rp_raw["profile_source"],
            msa_query_grad=rp_raw["msa_query_grad"],
            profile_grad=rp_raw["profile_grad"],
            aa_bias=aa_bias,
            allowed_aa_mask=allowed_aa_mask,
        )
        if not isinstance(payload["is_terminal"], bool):
            raise TypeError("is_terminal must be a boolean.")
        _validate_step_counts(recycle_count=payload["recycle_count"])
        rebuilt = make_schedule_state(
            step_index=int(payload["step_index"]),
            total_steps=int(payload["total_steps"]),
            is_terminal=payload["is_terminal"],
            phase_id=str(payload["phase_id"]),
            rep_params=rep_params,
            atomic_feature_mode=payload["atomic_feature_mode"],
            recycle_count=payload["recycle_count"],
            recycle_grad_mode=payload["recycle_grad_mode"],
            loss_params=dict(payload.get("loss_params", {})),
            opt_params=dict(payload.get("opt_params", {})),
            internal_state=dict(payload.get("internal_state", {})),
        )
    except HallucinationLabError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="schedule.deserialize",
                field="payload",
                impact="Serialized ScheduleState payload is malformed or incomplete.",
                message=f"Failed to reconstruct ScheduleState from payload: {exc}",
            )
        ) from exc

    if rebuilt.schedule_digest != expected_digest:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="schedule.deserialize",
                field="schedule_digest",
                impact="Deserialized ScheduleState digest disagrees with snapshot payload.",
                message=(
                    f"schedule_digest mismatch: got {rebuilt.schedule_digest!r}, "
                    f"expected {expected_digest!r}."
                ),
            )
        )
    return rebuilt


# ---------------------------------------------------------------------------
# Reference-compatible schedule presets (explicitly citing frozen commits)
# ---------------------------------------------------------------------------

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
        soft_iters=soft_iters, temp_iters=temp_iters, hard_iters=hard_iters, recycle_count=recycle_count,
    )
    phases: list[SchedulePhaseSpec] = []
    if soft_iters > 0:
        rec_curve: int | ParamCurve = (
            ParamCurve(
                start=0.0,
                end=float(recycle_count),
                curve="linear",
                endpoint_convention="colabdesign_1based",
            )
            if ramp_recycles and recycle_count > 0
            else recycle_count
        )
        phases.append(
            SchedulePhaseSpec(
                phase_id="colabdesign_stage1_logits_to_soft",
                steps=soft_iters,
                mode="auto",
                alpha=alpha,
                temperature=1.0,
                soft_weight=ParamCurve(
                    start=0.0,
                    end=1.0,
                    curve="linear",
                    endpoint_convention="colabdesign_1based",
                ),
                hard_weight=0.0,
                atomic_feature_mode=atomic_feature_mode,
                recycle_count=rec_curve,
                recycle_grad_mode=recycle_grad_mode,
                bias_placement="pre_temp",
                discrete_projection_mode="probs_argmax",
                ste_backend="softmax",
                logits_mask_zero=True,
                token_seq_source="pseudo",
                msa_query_source="pseudo",
                profile_source=profile_src,
                msa_query_grad=True,
                profile_grad=True,
                aa_bias=aa_bias,
                allowed_aa_mask=allowed_aa_mask,
                learning_rate=learning_rate,
                temp_lr_scaling=True,
            )
        )
    if temp_iters > 0:
        phases.append(
            SchedulePhaseSpec(
                phase_id="colabdesign_stage2_temp_anneal",
                steps=temp_iters,
                mode="soft",
                alpha=alpha,
                temperature=ParamCurve(
                    start=1.0,
                    end=end_temperature,
                    curve="quadratic_decay",
                    endpoint_convention="colabdesign_1based",
                ),
                soft_weight=1.0,
                hard_weight=0.0,
                atomic_feature_mode=atomic_feature_mode,
                recycle_count=recycle_count,
                recycle_grad_mode=recycle_grad_mode,
                bias_placement="pre_temp",
                discrete_projection_mode="probs_argmax",
                ste_backend="softmax",
                logits_mask_zero=True,
                token_seq_source="pseudo",
                msa_query_source="pseudo",
                profile_source=profile_src,
                msa_query_grad=True,
                profile_grad=True,
                aa_bias=aa_bias,
                allowed_aa_mask=allowed_aa_mask,
                learning_rate=learning_rate,
                temp_lr_scaling=True,
            )
        )
    if hard_iters > 0:
        phases.append(
            SchedulePhaseSpec(
                phase_id="colabdesign_stage3_hard_ste",
                steps=hard_iters,
                mode="hard",
                alpha=alpha,
                temperature=end_temperature,
                soft_weight=1.0,
                hard_weight=1.0,
                atomic_feature_mode=atomic_feature_mode,
                recycle_count=recycle_count,
                recycle_grad_mode=recycle_grad_mode,
                bias_placement="pre_temp",
                discrete_projection_mode="probs_argmax",
                ste_backend="softmax",
                logits_mask_zero=True,
                token_seq_source="pseudo",
                msa_query_source="pseudo",
                profile_source="hard_ste" if pssm_hard else "pseudo",
                msa_query_grad=True,
                profile_grad=True,
                aa_bias=aa_bias,
                allowed_aa_mask=allowed_aa_mask,
                learning_rate=learning_rate,
                temp_lr_scaling=True,
            )
        )
    if not phases:
        raise ValueError("colabdesign_3stage_schedule requires at least one phase with iters > 0.")
    return PhasedSchedule(phases=phases, terminal_rule="last_phase_end")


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
    phases: list[SchedulePhaseSpec] = []
    if logit_iters > 0:
        phases.append(
            SchedulePhaseSpec(
                phase_id="bindcraft2_stage1_logits",
                steps=logit_iters,
                mode="auto",
                alpha=alpha,
                temperature=1.0,
                soft_weight=ParamCurve(
                    start=0.0,
                    end=1.0,
                    curve="linear",
                    endpoint_convention="colabdesign_1based",
                ),
                hard_weight=0.0,
                atomic_feature_mode=atomic_feature_mode,
                recycle_count=recycle_count,
                recycle_grad_mode=recycle_grad_mode,
                bias_placement="post_temp",
                discrete_projection_mode="probs_argmax",
                ste_backend="softmax",
                logits_mask_zero=True,
                token_seq_source="pseudo",
                msa_query_source="pseudo",
                profile_source="hard_ste",
                msa_query_grad=True,
                profile_grad=True,
                aa_bias=aa_bias,
                allowed_aa_mask=allowed_aa_mask,
                learning_rate=learning_rate,
                temp_lr_scaling=True,
            )
        )
    if anneal_iters > 0:
        phases.append(
            SchedulePhaseSpec(
                phase_id="bindcraft2_stage2_anneal",
                steps=anneal_iters,
                mode="soft",
                alpha=alpha,
                temperature=ParamCurve(
                    start=1.0,
                    end=end_temperature,
                    curve="quadratic_decay",
                    endpoint_convention="colabdesign_1based",
                ),
                soft_weight=1.0,
                hard_weight=0.0,
                atomic_feature_mode=atomic_feature_mode,
                recycle_count=recycle_count,
                recycle_grad_mode=recycle_grad_mode,
                bias_placement="post_temp",
                discrete_projection_mode="probs_argmax",
                ste_backend="softmax",
                logits_mask_zero=True,
                token_seq_source="pseudo",
                msa_query_source="pseudo",
                profile_source="hard_ste",
                msa_query_grad=True,
                profile_grad=True,
                aa_bias=aa_bias,
                allowed_aa_mask=allowed_aa_mask,
                learning_rate=learning_rate,
                temp_lr_scaling=True,
            )
        )
    if hard_iters > 0:
        phases.append(
            SchedulePhaseSpec(
                phase_id="bindcraft2_stage3_onehot",
                steps=hard_iters,
                mode="hard",
                alpha=alpha,
                temperature=end_temperature,
                soft_weight=1.0,
                hard_weight=1.0,
                atomic_feature_mode=atomic_feature_mode,
                recycle_count=recycle_count,
                recycle_grad_mode=recycle_grad_mode,
                bias_placement="post_temp",
                discrete_projection_mode="probs_argmax",
                ste_backend="softmax",
                logits_mask_zero=True,
                token_seq_source="pseudo",
                msa_query_source="pseudo",
                profile_source="hard_ste",
                msa_query_grad=True,
                profile_grad=True,
                aa_bias=aa_bias,
                allowed_aa_mask=allowed_aa_mask,
                learning_rate=learning_rate,
                temp_lr_scaling=True,
            )
        )
    if not phases:
        raise ValueError("bindcraft2_3stage_schedule requires at least one phase with iters > 0.")
    return PhasedSchedule(phases=phases, terminal_rule="last_phase_end")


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
        warmup_iters=warmup_iters, explore_iters=explore_iters,
        anneal_iters=anneal_iters, hard_iters=hard_iters,
    )
    phases: list[SchedulePhaseSpec] = []
    if warmup_iters > 0:
        phases.append(
            SchedulePhaseSpec(
                phase_id="switchcraft_stage1_warmup",
                steps=warmup_iters,
                mode="soft",
                alpha=alpha,
                temperature=1.0,
                soft_weight=1.0,
                hard_weight=0.0,
                atomic_feature_mode=atomic_feature_mode,
                recycle_count=recycle_count,
                recycle_grad_mode=recycle_grad_mode,
                bias_placement="pre_temp",
                discrete_projection_mode="probs_argmax",
                ste_backend="softmax",
                logits_mask_zero=True,
                token_seq_source="pseudo",
                msa_query_source="pseudo",
                profile_source="pseudo",
                msa_query_grad=False,
                profile_grad=False,
                aa_bias=aa_bias,
                allowed_aa_mask=allowed_aa_mask,
                learning_rate=warmup_lr,
                temp_lr_scaling=True,
            )
        )
    if explore_iters > 0:
        phases.append(
            SchedulePhaseSpec(
                phase_id="switchcraft_stage2_exploration",
                steps=explore_iters,
                mode="auto",
                alpha=alpha,
                temperature=1.0,
                soft_weight=ParamCurve(
                    start=0.0,
                    end=1.0,
                    curve="linear",
                    endpoint_convention="switchcraft_0based",
                ),
                hard_weight=0.0,
                atomic_feature_mode=atomic_feature_mode,
                recycle_count=recycle_count,
                recycle_grad_mode=recycle_grad_mode,
                bias_placement="pre_temp",
                discrete_projection_mode="probs_argmax",
                ste_backend="softmax",
                logits_mask_zero=True,
                token_seq_source="pseudo",
                msa_query_source="pseudo",
                profile_source="pseudo",
                msa_query_grad=False,
                profile_grad=False,
                aa_bias=aa_bias,
                allowed_aa_mask=allowed_aa_mask,
                learning_rate=learning_rate,
                temp_lr_scaling=True,
            )
        )
    if anneal_iters > 0:
        phases.append(
            SchedulePhaseSpec(
                phase_id="switchcraft_stage3_anneal",
                steps=anneal_iters,
                mode="soft",
                alpha=alpha,
                temperature=ParamCurve(
                    start=1.0,
                    end=end_temperature,
                    curve="quadratic_decay",
                    endpoint_convention="switchcraft_0based",
                ),
                soft_weight=1.0,
                hard_weight=0.0,
                atomic_feature_mode=atomic_feature_mode,
                recycle_count=recycle_count,
                recycle_grad_mode=recycle_grad_mode,
                bias_placement="pre_temp",
                discrete_projection_mode="probs_argmax",
                ste_backend="softmax",
                logits_mask_zero=True,
                token_seq_source="pseudo",
                msa_query_source="pseudo",
                profile_source="pseudo",
                msa_query_grad=False,
                profile_grad=False,
                aa_bias=aa_bias,
                allowed_aa_mask=allowed_aa_mask,
                learning_rate=learning_rate,
                temp_lr_scaling=True,
            )
        )
    if hard_iters > 0:
        phases.append(
            SchedulePhaseSpec(
                phase_id="switchcraft_stage4_argmax_ste",
                steps=hard_iters,
                mode="hard",
                alpha=alpha,
                temperature=end_temperature,
                soft_weight=1.0,
                hard_weight=1.0,
                atomic_feature_mode=atomic_feature_mode,
                recycle_count=recycle_count,
                recycle_grad_mode=recycle_grad_mode,
                bias_placement="pre_temp",
                discrete_projection_mode="probs_argmax",
                ste_backend="softmax",
                logits_mask_zero=True,
                token_seq_source="pseudo",
                msa_query_source="pseudo",
                profile_source="pseudo",
                msa_query_grad=False,
                profile_grad=False,
                aa_bias=aa_bias,
                allowed_aa_mask=allowed_aa_mask,
                learning_rate=learning_rate,
                temp_lr_scaling=True,
            )
        )
    if not phases:
        raise ValueError("switchcraft_4stage_schedule requires at least one phase with iters > 0.")
    return PhasedSchedule(phases=phases, terminal_rule="last_phase_end")
