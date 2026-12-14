"""Alignment protocols for relative depth outputs (pure NumPy).

Two protocols:
    * scale_shift: per-image least-squares scale and shift fitted in the model's
      native output space (disparity for DA2-style models), then converted back
      to depth and clamped.
    * median_scale: scale-only alignment by matching medians in native space.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def _least_squares_scale_shift(
    pred: np.ndarray, target: np.ndarray, mask: np.ndarray
) -> tuple[float, float]:
    """Closed-form least squares: min sum((s*p + t0 - t)^2) on valid pixels.

    Returns (s, t0).
    """
    p = pred[mask].astype(np.float64)
    t = target[mask].astype(np.float64)
    n = p.size
    if n < 2:
        return 1.0, 0.0

    p_mean = p.mean()
    t_mean = t.mean()
    p_centered = p - p_mean
    t_centered = t - t_mean

    denom = float(np.dot(p_centered, p_centered))
    if denom < 1e-12:
        # Near-constant prediction → degenerate fit
        return float("nan"), float("nan")

    s = float(np.dot(p_centered, t_centered) / denom)
    t0 = float(t_mean - s * p_mean)
    return s, t0


def scale_shift_align(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    depth_min: float,
    depth_max: float,
    eps: float = 1.0e-6,
) -> dict[str, Any]:
    """Align ``pred`` (native disparity space) to ``target`` (depth in meters).

    Fits s, t0 to minimize sum((s*p + t0 - 1/g)^2), then:
        aligned_depth = 1 / max(s*p + t0, eps)
    Clamped to [depth_min, depth_max].

    Returns dict with aligned depth, s, t0, degenerate flag.
    """
    from typing import Any

    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)

    t = 1.0 / np.maximum(target, 1e-8)  # target disparity
    t_mask = mask & (target > 0)

    s, t0 = _least_squares_scale_shift(pred, t, t_mask)

    degenerate = False
    if np.isnan(s) or np.isnan(t0) or abs(s) < 1e-8:
        logger.warning("Degenerate scale+shift fit (s=%s, t0=%s); falling back to median_scale", s, t0)
        s, t0 = _median_scale(pred, t, t_mask)
        degenerate = True

    aligned_disparity = s * pred + t0
    aligned_depth = 1.0 / np.maximum(aligned_disparity, eps)
    aligned_depth = np.clip(aligned_depth, depth_min, depth_max)

    return {
        "aligned_depth": aligned_depth.astype(np.float32),
        "s": float(s),
        "t0": float(t0),
        "degenerate": degenerate,
        "protocol": "scale_shift",
    }


def _median_scale(
    pred: np.ndarray, target: np.ndarray, mask: np.ndarray
) -> tuple[float, float]:
    """Scale-only: s = median(target) / median(pred). Returns (s, 0.0)."""
    p = pred[mask].astype(np.float64)
    t = target[mask].astype(np.float64)
    p_med = np.median(p)
    t_med = np.median(t)
    if p_med < 1e-8:
        return 1.0, 0.0
    return float(t_med / p_med), 0.0


def median_scale_align(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    depth_min: float,
    depth_max: float,
) -> dict[str, Any]:
    """Scale-only alignment in native space, then reciprocal → depth.

    s = median(target_disparity) / median(pred_disparity);
    aligned_depth = 1 / max(s * pred, eps); clamped.
    """
    from typing import Any

    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)

    t = 1.0 / np.maximum(target, 1e-8)
    t_mask = mask & (target > 0)

    s, _ = _median_scale(pred, t, t_mask)

    aligned_disparity = s * pred
    aligned_depth = 1.0 / np.maximum(aligned_disparity, 1.0e-6)
    aligned_depth = np.clip(aligned_depth, depth_min, depth_max)

    return {
        "aligned_depth": aligned_depth.astype(np.float32),
        "s": float(s),
        "t0": 0.0,
        "degenerate": False,
        "protocol": "median_scale",
    }


def metric_no_align(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    depth_min: float,
    depth_max: float,
) -> dict[str, Any]:
    """Metric models (ZoeDepth): no alignment, just clamp to valid range.

    Returns aligned_depth = clip(pred, depth_min, depth_max).
    """
    pred = np.asarray(pred, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)

    aligned_depth = np.clip(pred, depth_min, depth_max).astype(np.float32)

    return {
        "aligned_depth": aligned_depth,
        "s": 1.0,
        "t0": 0.0,
        "degenerate": False,
        "protocol": "metric_no_align",
    }


def align(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    depth_min: float,
    depth_max: float,
    protocol: str = "scale_shift",
    output_type: str = "relative_disparity",
) -> dict[str, Any]:
    """Dispatch to the appropriate alignment protocol.

    For metric_depth models, alignment is skipped regardless of ``protocol``.
    """
    if output_type == "metric_depth":
        return metric_no_align(pred, target, mask, depth_min, depth_max)

    if protocol == "scale_shift":
        return scale_shift_align(pred, target, mask, depth_min, depth_max)
    if protocol == "median_scale":
        return median_scale_align(pred, target, mask, depth_min, depth_max)

    raise ValueError(f"Unknown alignment protocol: {protocol}")


__all__ = ["scale_shift_align", "median_scale_align", "metric_no_align", "align"]
