"""Python API for VHH CDR Redesign built on the public Hallucination Lab engine."""

from __future__ import annotations

from functools import partial
from typing import Any, Mapping, Sequence

from hallucination_lab.applications._common import (
    AppSpec,
    app_batch,
    app_check,
    app_checkpoint,
    app_export,
    app_resume,
    app_run,
    app_score,
    app_status,
    app_stop,
    build_default_batch_config,
)
from hallucination_lab.applications.vhh.defaults import (
    VHH_DEFAULT_LOSS_REF,
    VHH_LOSS_ID,
    VHH_LOSS_LOCATOR,
    build_vhh_config,
)
from hallucination_lab.contracts import ExtensionBindings, ExtensionRef


def build_vhh_batch_config(
    seeds: Sequence[int],
    *,
    batch_options: Mapping[str, Any] | None = None,
    **config_kwargs: Any,
) -> dict[str, Any]:
    return build_default_batch_config(VHH_APP_SPEC, seeds, batch_options=batch_options, **config_kwargs)


VHH_APP_SPEC = AppSpec(
    app_name="vhh",
    prog="hallucination-lab-vhh",
    description="VHH CDR Redesign application (built-in HEL + D3-L11 default, open engine v1 interface).",
    loss_id=VHH_LOSS_ID,
    loss_locator=VHH_LOSS_LOCATOR,
    default_loss_ref=VHH_DEFAULT_LOSS_REF,
    build_config=build_vhh_config,
    build_batch_config=build_vhh_batch_config,
)


def default_extensions() -> ExtensionBindings:
    return ExtensionBindings(opt_loss=ExtensionRef(VHH_LOSS_LOCATOR))


def default_named_extensions() -> dict[str, ExtensionBindings]:
    ref = ExtensionRef(VHH_LOSS_LOCATOR)
    return {VHH_DEFAULT_LOSS_REF: ExtensionBindings(opt_loss=ref, eval_loss=ref)}


check = partial(app_check, VHH_APP_SPEC)
score = partial(app_score, VHH_APP_SPEC)
run = partial(app_run, VHH_APP_SPEC)
batch = partial(app_batch, VHH_APP_SPEC)
resume = partial(app_resume, VHH_APP_SPEC)
status = app_status
checkpoint = app_checkpoint
stop = app_stop
export = app_export
