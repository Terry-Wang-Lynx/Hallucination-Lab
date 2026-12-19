"""Python API for Pocket Design built on the public Hallucination Lab engine."""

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
from hallucination_lab.applications.pocket.defaults import (
    POCKET_DEFAULT_LOSS_REF,
    POCKET_LOSS_ID,
    POCKET_LOSS_LOCATOR,
    build_pocket_config,
)
from hallucination_lab.contracts import ExtensionBindings, ExtensionRef


def build_pocket_batch_config(
    seeds: Sequence[int],
    *,
    batch_options: Mapping[str, Any] | None = None,
    **config_kwargs: Any,
) -> dict[str, Any]:
    return build_default_batch_config(POCKET_APP_SPEC, seeds, batch_options=batch_options, **config_kwargs)


POCKET_APP_SPEC = AppSpec(
    app_name="pocket",
    prog="hallucination-lab-pocket",
    description="Pocket Design application (built-in NTF2 8UQF + cortisol default; supports new pockets, multi-ligand, and multi-chain pockets).",
    loss_id=POCKET_LOSS_ID,
    loss_locator=POCKET_LOSS_LOCATOR,
    default_loss_ref=POCKET_DEFAULT_LOSS_REF,
    build_config=build_pocket_config,
    build_batch_config=build_pocket_batch_config,
)


def default_extensions() -> ExtensionBindings:
    return ExtensionBindings(opt_loss=ExtensionRef(POCKET_LOSS_LOCATOR))


def default_named_extensions() -> dict[str, ExtensionBindings]:
    ref = ExtensionRef(POCKET_LOSS_LOCATOR)
    return {POCKET_DEFAULT_LOSS_REF: ExtensionBindings(opt_loss=ref, eval_loss=ref)}


check = partial(app_check, POCKET_APP_SPEC)
score = partial(app_score, POCKET_APP_SPEC)
run = partial(app_run, POCKET_APP_SPEC)
batch = partial(app_batch, POCKET_APP_SPEC)
resume = partial(app_resume, POCKET_APP_SPEC)
status = app_status
checkpoint = app_checkpoint
stop = app_stop
export = app_export
