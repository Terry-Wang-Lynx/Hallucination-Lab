"""Task definition for vhh."""

from .defaults import LOSS_ID, build_config
from .loss import VhhDesignLoss as build_loss

__all__ = ["LOSS_ID", "build_config", "build_loss"]
