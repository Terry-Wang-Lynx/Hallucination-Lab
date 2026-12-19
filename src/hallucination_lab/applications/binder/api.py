"""Python API for Protein Binder Design built on the public Hallucination Lab engine."""

from __future__ import annotations

from functools import partial
from typing import Mapping, Sequence, Any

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
from hallucination_lab.applications.binder.defaults import (
    BINDER_DEFAULT_LOSS_REF,
    BINDER_LOSS_ID,
    BINDER_LOSS_LOCATOR,
    build_binder_config,
)
from hallucination_lab.contracts import ExtensionBindings, ExtensionRef


def build_binder_batch_config(
    seeds: Sequence[int],
    *,
    batch_options: Mapping[str, Any] | None = None,
    **config_kwargs: Any,
) -> dict[str, Any]:
    return build_default_batch_config(BINDER_APP_SPEC, seeds, batch_options=batch_options, **config_kwargs)


BINDER_APP_SPEC = AppSpec(
    app_name="binder",
    prog="hallucination-lab-binder",
    description="Protein Binder Design application (built-in HEL de novo default; supports redesign and multi-chain targets).",
    loss_id=BINDER_LOSS_ID,
    loss_locator=BINDER_LOSS_LOCATOR,
    default_loss_ref=BINDER_DEFAULT_LOSS_REF,
    build_config=build_binder_config,
    build_batch_config=build_binder_batch_config,
)


def default_extensions() -> ExtensionBindings:
    return ExtensionBindings(opt_loss=ExtensionRef(BINDER_LOSS_LOCATOR))


def default_named_extensions() -> dict[str, ExtensionBindings]:
    ref = ExtensionRef(BINDER_LOSS_LOCATOR)
    return {BINDER_DEFAULT_LOSS_REF: ExtensionBindings(opt_loss=ref, eval_loss=ref)}


check = partial(app_check, BINDER_APP_SPEC)
score = partial(app_score, BINDER_APP_SPEC)
run = partial(app_run, BINDER_APP_SPEC)
batch = partial(app_batch, BINDER_APP_SPEC)
resume = partial(app_resume, BINDER_APP_SPEC)
status = app_status
checkpoint = app_checkpoint
stop = app_stop
export = app_export
