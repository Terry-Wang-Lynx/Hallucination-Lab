"""Save one current checkpoint as a typed tree of JSON values and NumPy arrays."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
from io import BytesIO
import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile
from uuid import uuid4


def pack(value, *, step=None) -> bytes:
    import numpy as np

    from . import contracts

    arrays = {}

    def encode(obj):
        if is_dataclass(obj):
            if type(obj) is not getattr(contracts, type(obj).__name__, None):
                raise TypeError("Serialize custom checkpoint state as arrays, scalars, lists or mappings.")
            data = {f.name: encode(getattr(obj, f.name)) for f in fields(obj) if f.init}
            return [type(obj).__name__, data]
        if isinstance(obj, Mapping):
            return ["dict", [[encode(k), encode(v)] for k, v in obj.items()]]
        if isinstance(obj, (tuple, list)):
            return [type(obj).__name__, [encode(x) for x in obj]]
        if hasattr(obj, "dtype"):
            name = f"a{len(arrays)}"
            arr = np.asarray(obj)
            if arr.dtype.hasobject:
                raise TypeError("Checkpoint arrays cannot contain Python objects.")
            if arr.dtype.name == "bfloat16":
                arrays[name] = arr.view(np.uint16)
                return ["bf16", name]
            arrays[name] = arr
            return ["array", name]
        return obj

    tree = json.dumps(encode(value), allow_nan=False, separators=(",", ":"))
    out = BytesIO()
    if step is not None:
        arrays["step"] = step
    np.savez(out, tree=tree, **arrays)
    return out.getvalue()


def unpack(blob: bytes):
    import numpy as np

    from . import contracts

    def decode(node):
        if not isinstance(node, list):
            return node
        kind, data = node
        if kind == "array":
            return arrays[data]
        if kind == "bf16":
            from ml_dtypes import bfloat16

            return arrays[data].view(bfloat16)
        if kind == "dict":
            return {decode(k): decode(v) for k, v in data}
        if kind in ("list", "tuple"):
            items = (decode(x) for x in data)
            return tuple(items) if kind == "tuple" else list(items)
        cls = getattr(contracts, kind, None)
        if not is_dataclass(cls):
            raise ValueError(f"Unknown checkpoint type {kind}")
        return cls(**{k: decode(v) for k, v in data.items()})

    with np.load(BytesIO(blob), allow_pickle=False) as arrays:
        return decode(json.loads(str(arrays["tree"])))


def write(path: Path, content: bytes | str) -> None:
    """Replace a file only after its complete contents have been written."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(content.encode() if isinstance(content, str) else content)
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def link_or_copy(source: Path, path: Path) -> None:
    """Replace path via an atomic hardlink, falling back to an atomic copy."""
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        try:
            tmp.hardlink_to(source)
        except OSError:
            copyfile(source, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, data):
    write(path, json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2) + "\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def owner(directory):
    """A kernel lock is released even if the writer is interrupted."""
    import fcntl

    with (directory / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"A run is active in {directory}") from None
        # Ownership starts before checkpoint recovery. Accept requests only
        # once the new attempt has published a running summary.
        lock.truncate(0)
        try:
            yield lock
        finally:
            lock.truncate(0)


def active(directory):
    import fcntl

    try:
        with (directory / ".lock").open() as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except FileNotFoundError:
        return False
    return False


def _request(path, operation):
    directory = Path(path).expanduser()
    summary = directory / "summary.json"
    ready = active(directory) and (directory / ".lock").stat().st_size
    state = read_json(summary) if ready and summary.is_file() else {}
    if state.get("status") != "RUNNING":
        raise ValueError(f"No active run in {directory}. Use the current task directory.")
    if operation == "checkpoint" and not state["resumable"]:
        raise ValueError("This run uses live callbacks and cannot be resumed.")
    (directory / f".{operation}").touch()


def checkpoint(path):
    """Save a checkpoint after the next completed step."""
    _request(path, "checkpoint")


def stop(path):
    """Ask a running task to stop at a step boundary."""
    _request(path, "stop")
