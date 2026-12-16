"""Compatibility re-export of ``examples.custom_extensions`` under its former module name."""

from examples.custom_extensions import (
    ClippedRMSPropOptimizer,
    ContactEntropyLoss,
    build_clipped_rmsprop,
    build_contact_loss,
)

__all__ = [
    "ClippedRMSPropOptimizer",
    "ContactEntropyLoss",
    "build_clipped_rmsprop",
    "build_contact_loss",
]
