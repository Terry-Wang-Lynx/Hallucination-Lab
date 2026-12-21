"""Task definition for pocket."""

from .defaults import LOSS_ID, build_config
from .loss import PocketDesignLoss as build_loss

__all__ = ["LOSS_ID", "build_config", "build_loss"]
