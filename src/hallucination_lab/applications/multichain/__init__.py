"""Task definition for multichain."""

from .defaults import LOSS_ID, build_config
from .loss import MultichainDesignLoss as build_loss, validate_config

__all__ = ["LOSS_ID", "build_config", "build_loss", "validate_config"]
