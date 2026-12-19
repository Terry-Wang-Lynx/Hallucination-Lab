"""CLI entrypoint for Pocket Design (``hallucination-lab-pocket``)."""

from __future__ import annotations

from typing import Any, Sequence

from hallucination_lab.applications._common import run_app_cli
from hallucination_lab.applications.pocket.api import POCKET_APP_SPEC


def main(argv: Sequence[str] | None = None, **kwargs: Any) -> int:
    return run_app_cli(POCKET_APP_SPEC, argv, **kwargs)


def cli_entrypoint() -> None:
    raise SystemExit(main())
