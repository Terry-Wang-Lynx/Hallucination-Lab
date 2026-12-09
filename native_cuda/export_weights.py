"""Repack the existing local AF3 parameter records for the native CUDA weight walker."""

import argparse
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from hallucination_lab.provenance import sha256_file

import numpy as np


def export(source, target):
    target.mkdir(mode=0o700, parents=True, exist_ok=False)
    tensors, identifiers = {}, []
    digest = sha256()
    shard = None
    shard_id = 0
    limit = 256 * 1024 * 1024

    def read(stream, size):
        if size < 0:
            raise ValueError('Negative AF3 record size')
        value = stream.read(size)
        if len(value) != size:
            raise ValueError('Truncated AF3 parameter record')
        digest.update(value)
        return value

    try:
        with source.open('rb') as stream:
            while header := stream.read(20):
                digest.update(header)
                scope_len, name_len, dtype_len, rank, nbytes = struct.unpack('<5i', header)
                if not 0 <= rank <= 12 or not 0 < nbytes <= limit:
                    raise ValueError('Invalid AF3 parameter shape or byte count')
                scope = read(stream, scope_len).decode()
                name = read(stream, name_len).decode()
                dtype = read(stream, dtype_len).decode()
                dims = struct.unpack(f'<{rank}i', read(stream, 4 * rank))
                payload = read(stream, nbytes)
                if scope == '__meta__' and name == '__identifier__' and dtype == 'uint8':
                    identifiers.append(sha256(payload).hexdigest())
                    continue
                key = f'{scope}/{name}'
                if (key in tensors or any(x < 1 for x in dims) or dtype not in ('float32', 'bfloat16')
                        or nbytes != prod(dims) * (4 if dtype == 'float32' else 2)):
                    raise ValueError(f'Unexpected AF3 parameter record {key!r}')
                if dtype == 'bfloat16':
                    words = np.frombuffer(payload, dtype='<u2').astype('<u4')
                    words <<= 16
                    payload = words.tobytes()
                if not np.isfinite(np.frombuffer(payload, dtype='<f4')).all():
                    raise ValueError(f'Nonfinite AF3 parameters in {key!r}')
                if shard is None or (shard.tell() and shard.tell() + len(payload) > limit):
                    if shard is not None:
                        shard.close()
                    shard_id += 1
                    shard = (target / f'weights-{shard_id:03d}.bin').open('xb')
                tensors[key] = dict(file=Path(shard.name).name, byteOffset=shard.tell(),
                                    shape=dims, dtype='float32')
                shard.write(payload)
    finally:
        if shard is not None:
            shard.close()
    if len(identifiers) != 1 or not tensors:
        raise ValueError('Unrecognized native AF3 parameter file')
    manifest = dict(model=dict(name='af3'), tensors=tensors)
    temporary = target / 'manifest.pending'
    temporary.write_text(json.dumps(manifest, separators=(',', ':')) + '\n')
    temporary.replace(target / 'manifest.json')
    receipt = dict(source=str(source), sha256=digest.hexdigest(), tensors=len(tensors),
                   shards=shard_id, weight_identifier_sha256=identifiers[0],
                   manifest_sha256=sha256((target / 'manifest.json').read_bytes()).hexdigest())
    (target / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')


def confirm(source, target):
    """Re-export the source and independently compare each existing shard's bytes."""
    with TemporaryDirectory(prefix='verify-af3-bundle-', dir=target.parent) as scratch:
        rebuilt = Path(scratch) / 'bundle'
        export(source, rebuilt)
        receipt = json.loads((rebuilt / 'receipt.json').read_bytes())
        paths = [rebuilt / f'weights-{i:03d}.bin' for i in range(1, receipt['shards'] + 1)]
        shards = {path.name: sha256_file(path) for path in paths}
        on_disk = sorted(p.name for p in target.glob('weights-*.bin'))
        if (on_disk != sorted(shards) or (rebuilt / 'manifest.json').read_bytes() != (target / 'manifest.json').read_bytes()
                or any(sha256_file(target / name) != checksum for name, checksum in shards.items())):
            raise ValueError('Existing native weight bundle does not match the original AF3 checkpoint')
    verification = dict(checkpoint_sha256=receipt['sha256'], manifest_sha256=receipt['manifest_sha256'], shards=shards)
    temporary = target / 'weight_verification.pending'
    temporary.write_text(json.dumps(verification, indent=2) + '\n')
    temporary.replace(target / 'weight_verification.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('target', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    run = confirm if args.verify else export
    run(args.source.resolve(strict=True), args.target)
