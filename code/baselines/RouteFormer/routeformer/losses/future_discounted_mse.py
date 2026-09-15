"""Compatibility import for the loss implementation moved to ``loss.py``."""

from .loss import FutureDiscountedLoss

__all__ = ["FutureDiscountedLoss"]
