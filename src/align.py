"""Alignment protocols for relative depth outputs.

Two protocols:
    * scale_shift: per-image least-squares scale and shift fitted in the model's
      native output space (inverse depth/disparity for MiDaS-style models),
      then converted back to depth and clamped to a valid positive range.
    * median: scale-only alignment by matching medians of prediction and GT.
"""

from __future__ import annotations

from typing import Literal

import torch


def scale_shift_align(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Fit per-image scale and shift of pred to target in native output space."""
    raise NotImplementedError


def median_align(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Scale pred so its median matches the median of target."""
    raise NotImplementedError


def align(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    protocol: Literal["scale_shift", "median"] = "scale_shift",
) -> torch.Tensor:
    """Align ``pred`` to ``target`` under the given protocol."""
    raise NotImplementedError


__all__ = ["scale_shift_align", "median_align", "align"]
