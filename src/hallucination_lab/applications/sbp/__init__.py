"""Task definition for sbp."""

from .defaults import LOSS_ID, build_config
from .loss import SbpDesignLoss as build_loss

__all__ = ["LOSS_ID", "build_config", "build_loss"]
