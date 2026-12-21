"""Task definition for denovo."""

from .defaults import LOSS_ID, build_config
from .loss import DenovoDesignLoss as build_loss, validate_config

__all__ = ["LOSS_ID", "build_config", "build_loss", "validate_config"]
