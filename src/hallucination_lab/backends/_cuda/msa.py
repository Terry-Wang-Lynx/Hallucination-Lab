"""Compact native AF3 alignments without changing the assembled carrier profiles."""

from collections import deque
from hashlib import sha256

import numpy as np

MAX_MSA_ROWS = 1024


class MsaRows:
    """Reuse a key-dependent subset of active rows throughout an R10 evaluation.

    The original query is always first. The cache depends on the active-row
    mask and the full PRNG key, and only retains row IDs. The actual carrier
    rows, masks and deletion values are gathered from the current hard input.
    """

    def __init__(self, limit):
        self.limit = limit
        self._recent = deque(maxlen=4)
        self._batch = None
        self._active_rows = None

    def select(self, batch, key):
        # AF3 builds a new immutable array mapping for each hard sequence.
        if batch is not self._batch:
            mask = np.asarray(batch["msa_mask"], dtype=bool)
            active = mask.any(axis=1)
            protein = np.asarray(batch["is_protein"], dtype=bool) & np.asarray(batch["seq_mask"], dtype=bool)
            if (not active[0] or not protein.any() or not mask[0, protein].all()
                    or not np.array_equal(np.asarray(batch["msa"][0])[protein],
                                          np.asarray(batch["aatype"])[protein])):
                raise ValueError("Native CUDA requires the assembled protein query in MSA row zero")
            self._batch, self._active_rows = batch, np.flatnonzero(active)
            self._active_mask = active.tobytes()
        active_rows = self._active_rows
        if len(active_rows) <= self.limit:
            return None, active_rows
        # The shared AF3 inputs() validator requires the two-word uint32 form.
        key_bytes = np.asarray(key, dtype="<u4").tobytes()
        fingerprint = (key_bytes, self._active_mask)
        for previous, rows in self._recent:
            if fingerprint == previous:
                return fingerprint, rows
        seed = int.from_bytes(sha256(key_bytes).digest()[:16], "little")
        rng = np.random.default_rng(seed)
        choices = active_rows[1:]
        selected = np.sort(rng.choice(choices, size=self.limit - 1, replace=False))
        rows = np.concatenate((np.zeros(1, dtype=selected.dtype), selected))
        self._recent.append((fingerprint, rows))
        return fingerprint, rows

    def clear(self):
        self._recent.clear()
        self._batch = self._active_rows = None
        self._active_mask = None
