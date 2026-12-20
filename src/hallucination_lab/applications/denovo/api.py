"""Python API for De novo Design built on the public Hallucination Lab engine."""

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
from hallucination_lab.applications.denovo.defaults import (
    DENOVO_DEFAULT_LOSS_REF,
    DENOVO_LOSS_ID,
    DENOVO_LOSS_LOCATOR,
    _build_denovo_config_unvalidated,
    build_denovo_config,
)
from hallucination_lab.applications.denovo.loss import validate_merged_denovo_config
from hallucination_lab.contracts import ExtensionBindings, ExtensionRef


def build_denovo_batch_config(
    seeds: Sequence[int],
    *,
    batch_options: Mapping[str, Any] | None = None,
    **config_kwargs: Any,
) -> dict[str, Any]:
    return build_default_batch_config(DENOVO_APP_SPEC, seeds, batch_options=batch_options, **config_kwargs)


DENOVO_APP_SPEC = AppSpec(
    app_name="denovo",
    prog="hallucination-lab-denovo",
    description=(
        "De novo Design application (built-in 100-aa single-chain default; supports de novo "
        "length design, full or partial sequence redesign, fixed residues, MSA/templates, and optional helix bias)."
    ),
    loss_id=DENOVO_LOSS_ID,
    loss_locator=DENOVO_LOSS_LOCATOR,
    default_loss_ref=DENOVO_DEFAULT_LOSS_REF,
    build_config=build_denovo_config,
    build_batch_config=build_denovo_batch_config,
    validate_merged_config=validate_merged_denovo_config,
    build_runtime_config=_build_denovo_config_unvalidated,
)


def default_extensions() -> ExtensionBindings:
    return ExtensionBindings(opt_loss=ExtensionRef(DENOVO_LOSS_LOCATOR))


def default_named_extensions() -> dict[str, ExtensionBindings]:
    ref = ExtensionRef(DENOVO_LOSS_LOCATOR)
    return {DENOVO_DEFAULT_LOSS_REF: ExtensionBindings(opt_loss=ref, eval_loss=ref)}


check = partial(app_check, DENOVO_APP_SPEC)
score = partial(app_score, DENOVO_APP_SPEC)
run = partial(app_run, DENOVO_APP_SPEC)
batch = partial(app_batch, DENOVO_APP_SPEC)
resume = partial(app_resume, DENOVO_APP_SPEC)
status = app_status
checkpoint = app_checkpoint
stop = app_stop
export = app_export
