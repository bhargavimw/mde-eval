"""Image corruptions for robustness evaluation (Extended tier).

Applies corruptions at 3 severities to a fixed subset with a fixed seed:
Gaussian noise, motion/defocus blur, brightness reduction, JPEG compression.
"""

from __future__ import annotations

import torch


def apply_corruption(images: torch.Tensor, name: str, severity: int) -> torch.Tensor:
    """Apply a named corruption to a batch of images in [0, 1]."""
    raise NotImplementedError


__all__ = ["apply_corruption"]
