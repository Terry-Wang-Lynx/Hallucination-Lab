"""Python API for Ligand Binder Design built on the public Hallucination Lab engine."""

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
from hallucination_lab.applications.ligand_binder.defaults import (
    LIGAND_BINDER_DEFAULT_LOSS_REF,
    LIGAND_BINDER_LOSS_ID,
    LIGAND_BINDER_LOSS_LOCATOR,
    _build_ligand_binder_config_unvalidated,
    build_ligand_binder_config,
)
from hallucination_lab.applications.ligand_binder.loss import validate_merged_ligand_binder_config
from hallucination_lab.contracts import ExtensionBindings, ExtensionRef


def build_ligand_binder_batch_config(
    seeds: Sequence[int],
    *,
    batch_options: Mapping[str, Any] | None = None,
    **config_kwargs: Any,
) -> dict[str, Any]:
    return build_default_batch_config(
        LIGAND_BINDER_APP_SPEC,
        seeds,
        batch_options=batch_options,
        **config_kwargs,
    )


LIGAND_BINDER_APP_SPEC = AppSpec(
    app_name="ligand_binder",
    prog="hallucination-lab-ligand-binder",
    description=(
        "Ligand Binder Design application (built-in 100-aa protein + caffeine CFF default; supports "
        "single-chain or multi-chain de novo/redesign binders, multiple ligands, dynamic candidate pockets, "
        "optional helix bias, and optional C2/C3/C4 symmetry on protein chains)."
    ),
    loss_id=LIGAND_BINDER_LOSS_ID,
    loss_locator=LIGAND_BINDER_LOSS_LOCATOR,
    default_loss_ref=LIGAND_BINDER_DEFAULT_LOSS_REF,
    build_config=build_ligand_binder_config,
    build_batch_config=build_ligand_binder_batch_config,
    validate_merged_config=validate_merged_ligand_binder_config,
    build_runtime_config=_build_ligand_binder_config_unvalidated,
)


def default_extensions() -> ExtensionBindings:
    return ExtensionBindings(opt_loss=ExtensionRef(LIGAND_BINDER_LOSS_LOCATOR))


def default_named_extensions() -> dict[str, ExtensionBindings]:
    ref = ExtensionRef(LIGAND_BINDER_LOSS_LOCATOR)
    return {LIGAND_BINDER_DEFAULT_LOSS_REF: ExtensionBindings(opt_loss=ref, eval_loss=ref)}


check = partial(app_check, LIGAND_BINDER_APP_SPEC)
score = partial(app_score, LIGAND_BINDER_APP_SPEC)
run = partial(app_run, LIGAND_BINDER_APP_SPEC)
batch = partial(app_batch, LIGAND_BINDER_APP_SPEC)
resume = partial(app_resume, LIGAND_BINDER_APP_SPEC)
status = app_status
checkpoint = app_checkpoint
stop = app_stop
export = app_export
