"""Uncertainty analysis (Stretch tier).

Cheap uncertainty signals without retraining:
    * TTA variance: variance across flipped/rescaled/color-jittered predictions,
      aligned to a common scale.
    * Model disagreement: variance across different models' aligned predictions.
    * Multi-sample variance: from Marigold sampling, if included.

Evaluation: Spearman correlation with absolute error, sparsification curves
and AUSE, calibration (reliability-style plots).
"""

from __future__ import annotations

import torch


def tta_variance(model, images: torch.Tensor) -> torch.Tensor:
    """Per-pixel variance of test-time-augmented predictions."""
    raise NotImplementedError


__all__ = ["tta_variance"]
