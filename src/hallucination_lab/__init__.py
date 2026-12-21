"""Public interface for task files, Python callbacks and saved runs."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("hallucination-lab")
except PackageNotFoundError:
    import tomllib
    from pathlib import Path

    __version__ = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())["project"][
        "version"
    ]

from .contracts import ExtensionRef, HallucinationLabError
from .api.task import Task, load
from .results import open_run
from .storage import checkpoint, stop

__all__ = [
    "checkpoint",
    "stop",
    "Task",
    "load",
    "open_run",
    "__version__",
    "ExtensionRef",
    "HallucinationLabError",
]
