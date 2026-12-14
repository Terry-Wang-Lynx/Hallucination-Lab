"""Lightweight CPU contract-testing fixtures for M4 black-box & integration tests.

IMPORTANT SCOPE NOTICE:
These fixtures exist ONLY to verify M4 public API/CLI contracts, configuration
resolution, job storage, locking, control races, cross-process checkpoint/stop/resume
continuity, custom extension registration/verification, and export semantics on CPU.
They MUST NEVER be mistaken for real AlphaFold 3 model or numerical correctness proof
(which remains covered by M3 mathematical proofs and ``test_m4_real_af3.py``).
"""

from __future__ import annotations

__all__ = [
    "adapter",
    "cli_worker",
    "configs",
    "extensions",
]
