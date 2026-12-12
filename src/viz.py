"""Visualization: depth colormaps, error maps, qualitative grids, plots."""

from __future__ import annotations

import torch


def colorize_depth(depth: torch.Tensor) -> torch.Tensor:
    """Colorize a single-channel depth map for visualization."""
    raise NotImplementedError


__all__ = ["colorize_depth"]
