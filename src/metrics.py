"""Evaluation metrics for monocular depth estimation.

Metrics are computed per image on pixels where ``valid_mask`` is True, then
averaged over images. All depths are in meters.

Metrics:
    AbsRel, SqRel, RMSE, RMSE(log), SILog,
    delta1/delta2/delta3 (fraction of pixels with
    max(d/d*, d*/d) < 1.25, 1.25^2, 1.25^3).
"""

from __future__ import annotations

from typing import Optional

import torch


def absrel(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Absolute relative error: mean(|pred - target| / target)."""
    raise NotImplementedError


def sqrel(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Squared relative error: mean(((pred - target) / target) ** 2)."""
    raise NotImplementedError


def rmse(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Root mean squared error in meters."""
    raise NotImplementedError


def rmse_log(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Root mean squared error of log depths."""
    raise NotImplementedError


def silog(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Scale-invariant log error."""
    raise NotImplementedError


def delta(pred: torch.Tensor, target: torch.Tensor, threshold: float, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Delta metric: fraction of pixels with max(d/d*, d*/d) < threshold."""
    raise NotImplementedError


__all__ = ["absrel", "sqrel", "rmse", "rmse_log", "silog", "delta"]
