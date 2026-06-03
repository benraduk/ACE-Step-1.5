"""Training Configuration Classes (compatibility facade).

The concrete dataclasses now live in :mod:`acestep.adapters.configs` so that the
slim inference runtime can import adapter configs without pulling in the
``acestep.training`` package. This module re-exports them to preserve the
existing ``from acestep.training.configs import ...`` import paths used across
the training stack.
"""

from acestep.adapters.configs import LoKRConfig, LoRAConfig, TrainingConfig

__all__ = ["LoRAConfig", "LoKRConfig", "TrainingConfig"]
