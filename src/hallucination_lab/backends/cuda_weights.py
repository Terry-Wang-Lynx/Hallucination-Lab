"""Stream AF3 checkpoints to FP32 CUDA shards or check an existing conversion."""

from __future__ import annotations

import argparse
import hashlib
import json
from math import prod
from pathlib import Path
import struct
from typing import Any, Sequence

import numpy as np


def file_digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _convert(source: Path, target: Path | None) -> dict:
    """With no output directory, compute the expected file contents without writing them."""
    tensors = {}
    shards = {}
    identifiers = 0
    offset = 0
    digest = hashlib.sha256()
    shard = None
    limit = 256 * 1024 * 1024

    def _read_exact(stream: Any, size: int) -> bytes:
        if size < 0:
            raise ValueError("Negative AF3 record size")
        value = stream.read(size)
        if len(value) != size:
            raise ValueError("Truncated AF3 parameter record")
        digest.update(value)
        return value

    try:
        with source.open("rb") as stream:
            while header := stream.read(20):
                digest.update(header)
                scope_len, name_len, dtype_len, rank, nbytes = struct.unpack("<5i", header)
                if not 0 <= rank <= 12 or not 0 < nbytes <= limit:
                    raise ValueError("Invalid AF3 parameter shape or byte count")
                scope = _read_exact(stream, scope_len).decode("utf-8")
                name = _read_exact(stream, name_len).decode("utf-8")
                dtype = _read_exact(stream, dtype_len).decode("utf-8")
                dims = list(struct.unpack(f"<{rank}i", _read_exact(stream, 4 * rank)))
                payload = _read_exact(stream, nbytes)
                if scope == "__meta__" and name == "__identifier__" and dtype == "uint8":
                    identifiers += 1
                    continue
                key = f"{scope}/{name}"
                if (
                    key in tensors
                    or any(x < 1 for x in dims)
                    or dtype not in ("float32", "bfloat16")
                    or nbytes != prod(dims) * (4 if dtype == "float32" else 2)
                ):
                    raise ValueError(f"Unexpected AF3 parameter record {key!r}")
                if dtype == "bfloat16":
                    # A BF16 bit pattern occupies the upper half of the FP32 word.
                    words = np.frombuffer(payload, dtype="<u2").astype("<u4")
                    words <<= 16
                    payload = words.tobytes()
                if not np.isfinite(np.frombuffer(payload, dtype="<f4")).all():
                    raise ValueError(f"Nonfinite AF3 parameters in {key!r}")
                if not shards or offset + len(payload) > limit:
                    if shard is not None:
                        shard.close()
                    filename = f"weights-{len(shards) + 1:03d}.bin"
                    shards[filename] = hashlib.sha256()
                    offset = 0
                    if target is not None:
                        shard = (target / filename).open("xb")
                tensors[key] = {"file": filename, "byteOffset": offset, "shape": dims, "dtype": "float32"}
                shards[filename].update(payload)
                if shard is not None:
                    shard.write(payload)
                offset += len(payload)
    finally:
        if shard is not None:
            shard.close()
    if identifiers != 1 or not tensors:
        raise ValueError("Unrecognized native AF3 parameter file")
    manifest = {"model": {"name": "af3"}, "tensors": tensors}
    data = (json.dumps(manifest, separators=(",", ":")) + "\n").encode()
    if target is not None:
        (target / "manifest.json").write_bytes(data)
    return {
        "checkpoint_sha256": digest.hexdigest(),
        "manifest_sha256": hashlib.sha256(data).hexdigest(),
        "shards": {name: h.hexdigest() for name, h in shards.items()},
    }


def _verify(target: Path, expected: dict) -> dict:
    files = {"manifest.json": expected["manifest_sha256"], **expected["shards"]}
    for name, digest in files.items():
        if file_digest(target / name) != digest:
            raise ValueError(f"{name} does not match the AF3 checkpoint")
    return expected


def export_cuda_weight_bundle(source_af3_bin: str | Path, target_dir: str | Path) -> dict:
    source = Path(source_af3_bin).resolve(strict=True)
    target = Path(target_dir)
    target.mkdir(mode=0o700, parents=True, exist_ok=False)
    proof = _verify(target, _convert(source, target))
    (target / "weight_verification.json").write_text(json.dumps(proof, indent=2) + "\n")
    return proof


def verify_cuda_weight_bundle(source_af3_bin: str | Path, target_dir: str | Path) -> dict:
    return _verify(Path(target_dir), _convert(Path(source_af3_bin), None))


def main(argv: Sequence[str] | None = None) -> None:
    commands = {"export-weights": export_cuda_weight_bundle, "verify-weights": verify_cuda_weight_bundle}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=commands)
    parser.add_argument("checkpoint", type=Path, help="Uncompressed af3.bin")
    parser.add_argument("directory", type=Path, help="CUDA weight directory")
    args = parser.parse_args(argv)
    result = commands[args.command](args.checkpoint, args.directory)
    print(f"Verified {len(result['shards'])} shards in {args.directory}")


if __name__ == "__main__":
    main()
