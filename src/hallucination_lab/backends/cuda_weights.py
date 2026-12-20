"""Convert an uncompressed AF3 checkpoint to verified FP32 CUDA shards.

The converter uses only NumPy and the standard library. Verification
rebuilds the bundle beside the target and compares the manifest and
each shard with the existing files before writing a verification record.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from math import prod
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from typing import Any, Sequence

import numpy as np


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def export_cuda_weight_bundle(
    source_af3_bin: str | Path,
    target_dir: str | Path,
    *,
    verify: bool = True,
) -> dict[str, Any]:
    """Convert an official AF3 checkpoint (af3.bin) into a verified FP32 CUDA weight bundle."""
    source = Path(source_af3_bin).resolve(strict=True)
    target = Path(target_dir)

    target.mkdir(mode=0o700, parents=True, exist_ok=False)
    tensors: dict[str, dict[str, Any]] = {}
    identifiers: list[str] = []
    digest = hashlib.sha256()
    shard = None
    shard_id = 0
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
                    identifiers.append(hashlib.sha256(payload).hexdigest())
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
                if shard is None or (shard.tell() and shard.tell() + len(payload) > limit):
                    if shard is not None:
                        shard.close()
                    shard_id += 1
                    shard = (target / f"weights-{shard_id:03d}.bin").open("xb")
                tensors[key] = {
                    "file": Path(shard.name).name,
                    "byteOffset": shard.tell(),
                    "shape": dims,
                    "dtype": "float32",
                }
                shard.write(payload)
    finally:
        if shard is not None:
            shard.close()
    if len(identifiers) != 1 or not tensors:
        raise ValueError("Unrecognized native AF3 parameter file")
    manifest = {"model": {"name": "af3"}, "tensors": tensors}
    manifest_bytes = (json.dumps(manifest, separators=(",", ":")) + "\n").encode("utf-8")
    tmp_manifest = target / "manifest.pending"
    tmp_manifest.write_bytes(manifest_bytes)
    tmp_manifest.replace(target / "manifest.json")
    receipt = {
        "source": str(source),
        "sha256": digest.hexdigest(),
        "tensors": len(tensors),
        "shards": shard_id,
        "weight_identifier_sha256": identifiers[0],
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
    }
    (target / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    if not verify:
        return receipt
    return verify_cuda_weight_bundle(source, target)


def verify_cuda_weight_bundle(
    source_af3_bin: str | Path,
    target_dir: str | Path,
) -> dict[str, Any]:
    """Independently verify an exported CUDA weight bundle against an official AF3 checkpoint."""
    source = Path(source_af3_bin).resolve(strict=True)
    target = Path(target_dir).resolve(strict=True)
    with TemporaryDirectory(prefix="verify-af3-bundle-", dir=target.parent) as scratch:
        rebuilt = Path(scratch) / "bundle"
        receipt = export_cuda_weight_bundle(source, rebuilt, verify=False)
        paths = [rebuilt / f"weights-{i:03d}.bin" for i in range(1, int(receipt["shards"]) + 1)]
        shards = {p.name: _sha256_file(p) for p in paths}
        on_disk = sorted(p.name for p in target.glob("weights-*.bin"))
        if (
            on_disk != sorted(shards)
            or (rebuilt / "manifest.json").read_bytes() != (target / "manifest.json").read_bytes()
            or any(_sha256_file(target / name) != checksum for name, checksum in shards.items())
        ):
            raise ValueError("Existing CUDA weight bundle does not match the official AF3 checkpoint")
    verification = {
        "checkpoint_sha256": receipt["sha256"],
        "manifest_sha256": receipt["manifest_sha256"],
        "shards": shards,
    }
    tmp_ver = target / "weight_verification.pending"
    tmp_ver.write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    tmp_ver.replace(target / "weight_verification.json")
    return verification


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m hallucination_lab.backends.cuda_weights",
        description="Export and verify official AF3 checkpoints (af3.bin) for the native CUDA runtime.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_exp = sub.add_parser("export-weights", help="Export and verify af3.bin -> FP32 CUDA weight bundle.")
    p_exp.add_argument("source_af3_bin", type=Path, help="Path to official uncompressed af3.bin checkpoint.")
    p_exp.add_argument("target_dir", type=Path, help="New directory to write FP32 shards and verification receipts.")
    p_exp.add_argument("--no-verify", action="store_true", help="Skip re-export verification pass.")
    p_ver = sub.add_parser("verify-weights", help="Verify an existing CUDA weight bundle against af3.bin.")
    p_ver.add_argument("source_af3_bin", type=Path, help="Path to official uncompressed af3.bin checkpoint.")
    p_ver.add_argument("target_dir", type=Path, help="Existing CUDA weight bundle directory.")

    ns = parser.parse_args(argv)
    if ns.cmd == "export-weights":
        res = export_cuda_weight_bundle(ns.source_af3_bin, ns.target_dir, verify=not ns.no_verify)
    else:
        res = verify_cuda_weight_bundle(ns.source_af3_bin, ns.target_dir)
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
