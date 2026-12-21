"""Task definition for binder."""

from .defaults import LOSS_ID, build_config
from .loss import BinderDesignLoss as build_loss

__all__ = ["LOSS_ID", "build_config", "build_loss"]
