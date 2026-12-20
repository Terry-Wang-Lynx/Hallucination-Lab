"""Python API for Multi-chain Design built on the public Hallucination Lab engine."""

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
from hallucination_lab.applications.multichain.defaults import (
    MULTICHAIN_DEFAULT_LOSS_REF,
    MULTICHAIN_LOSS_ID,
    MULTICHAIN_LOSS_LOCATOR,
    _build_multichain_config_unvalidated,
    build_multichain_config,
)
from hallucination_lab.applications.multichain.loss import validate_merged_multichain_config
from hallucination_lab.contracts import ExtensionBindings, ExtensionRef


def build_multichain_batch_config(
    seeds: Sequence[int],
    *,
    batch_options: Mapping[str, Any] | None = None,
    **config_kwargs: Any,
) -> dict[str, Any]:
    return build_default_batch_config(MULTICHAIN_APP_SPEC, seeds, batch_options=batch_options, **config_kwargs)


MULTICHAIN_APP_SPEC = AppSpec(
    app_name="multichain",
    prog="hallucination-lab-multichain",
    description=(
        "Multi-chain Design application (built-in de novo A2B2 default; supports homomers, "
        "heteromers, shared copies, fixed chains, and full or partial redesign with explicit interactions)."
    ),
    loss_id=MULTICHAIN_LOSS_ID,
    loss_locator=MULTICHAIN_LOSS_LOCATOR,
    default_loss_ref=MULTICHAIN_DEFAULT_LOSS_REF,
    build_config=build_multichain_config,
    build_batch_config=build_multichain_batch_config,
    validate_merged_config=validate_merged_multichain_config,
    build_runtime_config=_build_multichain_config_unvalidated,
)


def default_extensions() -> ExtensionBindings:
    return ExtensionBindings(opt_loss=ExtensionRef(MULTICHAIN_LOSS_LOCATOR))


def default_named_extensions() -> dict[str, ExtensionBindings]:
    ref = ExtensionRef(MULTICHAIN_LOSS_LOCATOR)
    return {MULTICHAIN_DEFAULT_LOSS_REF: ExtensionBindings(opt_loss=ref, eval_loss=ref)}


check = partial(app_check, MULTICHAIN_APP_SPEC)
score = partial(app_score, MULTICHAIN_APP_SPEC)
run = partial(app_run, MULTICHAIN_APP_SPEC)
batch = partial(app_batch, MULTICHAIN_APP_SPEC)
resume = partial(app_resume, MULTICHAIN_APP_SPEC)
status = app_status
checkpoint = app_checkpoint
stop = app_stop
export = app_export
