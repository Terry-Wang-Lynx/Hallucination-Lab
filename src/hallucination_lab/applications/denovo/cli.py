"""CLI entrypoint for De novo Design (``hallucination-lab-denovo``)."""

from __future__ import annotations

from typing import Any, Sequence

from hallucination_lab.applications._common import run_app_cli
from hallucination_lab.applications.denovo.api import DENOVO_APP_SPEC


def main(argv: Sequence[str] | None = None, **kwargs: Any) -> int:
    return run_app_cli(DENOVO_APP_SPEC, argv, **kwargs)


def cli_entrypoint() -> None:
    raise SystemExit(main())
