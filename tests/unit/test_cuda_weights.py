"""Exercise the standalone export script with a tiny synthetic checkpoint."""

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys


def test_export_then_verify_from_outside_checkout(tmp_path: Path) -> None:
    def record(scope: bytes, name: bytes, dtype: bytes, values: bytes) -> bytes:
        # Each tensor has one dimension of length two.
        header = struct.pack("<5i", len(scope), len(name), len(dtype), 1, len(values))
        return header + scope + name + dtype + struct.pack("<i", 2) + values

    source = tmp_path / "mock.bin"
    source.write_bytes(
        record(b"__meta__", b"__identifier__", b"uint8", b"AB")
        + record(b"x", b"a", b"bfloat16", struct.pack("<2H", 0x3F80, 0xBF00))
        + record(b"x", b"b", b"float32", struct.pack("<2f", 0.125, 9.25))
    )
    script = Path(__file__).resolve().parents[2] / "cuda/export_weights.py"
    command = [sys.executable, "-I", "-B", str(script)]
    target = tmp_path / "bundle"
    proof = target / "weight_verification.json"
    subprocess.run([*command, source, target], cwd=tmp_path, check=True)
    assert not proof.exists()
    shard = target / "weights-001.bin"
    expected = struct.pack("<4f", 1.0, -0.5, 0.125, 9.25)
    assert shard.read_bytes() == expected

    subprocess.run([*command, "--verify", source, target], cwd=tmp_path, check=True)
    result = json.loads(proof.read_text(encoding="utf-8"))
    assert result["checkpoint_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert result["shards"] == {shard.name: hashlib.sha256(expected).hexdigest()}
