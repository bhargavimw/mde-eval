"""Base model interface and registry for MDE benchmark wrappers.

All wrappers implement the DepthModel interface:

    class DepthModel:
        name: str
        output_type: Literal["metric_depth", "relative_depth", "relative_disparity"]

        def load(self, device: str, dtype: str) -> None: ...
        def predict(self, images: torch.Tensor) -> torch.Tensor:
            # images: (B,3,H,W) float in [0,1].
            # Returns (B,1,H,W) in native output space.

Preprocessing (normalization, resizing to multiples of 14, etc.) lives inside
the wrapper.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

import torch


class DepthModel(ABC):
    """Abstract base for monocular depth estimation model wrappers."""

    name: str
    output_type: Literal["metric_depth", "relative_depth", "relative_disparity"]

    @abstractmethod
    def load(self, device: str, dtype: str) -> None:
        """Load checkpoint onto ``device`` with ``dtype`` (float16 or float32)."""

    @abstractmethod
    def predict(self, images: torch.Tensor) -> torch.Tensor:
        """Run inference on ``images`` (B,3,H,W) in [0,1].

        Returns (B,1,H,W) in the model's native output space.
        """

    @property
    @abstractmethod
    def num_parameters(self) -> int:
        """Total number of trainable parameters."""


__all__ = ["DepthModel"]
