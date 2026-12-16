"""Compatibility re-export of ``examples.probe_loss`` under its former module name."""

from examples.probe_loss import (
    DistogramBinProbeLoss,
    DistogramBinSquaredProbeLoss,
    build_distogram_bin_probe,
    build_distogram_bin_sq_probe,
)

__all__ = [
    "DistogramBinProbeLoss",
    "DistogramBinSquaredProbeLoss",
    "build_distogram_bin_probe",
    "build_distogram_bin_sq_probe",
]
