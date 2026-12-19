"""CLI entrypoint for Protein Binder Design (``hallucination-lab-binder``)."""

from __future__ import annotations

from typing import Any, Sequence

from hallucination_lab.applications._common import run_app_cli
from hallucination_lab.applications.binder.api import BINDER_APP_SPEC


def main(argv: Sequence[str] | None = None, **kwargs: Any) -> int:
    return run_app_cli(BINDER_APP_SPEC, argv, **kwargs)


def cli_entrypoint() -> None:
    raise SystemExit(main())
