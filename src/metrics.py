"""Evaluation metrics for monocular depth estimation (pure NumPy).

All metrics computed per image on valid pixels only. Depths in meters.
Aggregate = unweighted mean over images (stated in every report).
"""

from __future__ import annotations

import numpy as np


def _valid_pairs(
    d: np.ndarray, g: np.ndarray, mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return (pred, gt) restricted to valid pixels."""
    d = np.asarray(d, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    if mask is None:
        mask = np.isfinite(g) & (g > 0)
    else:
        mask = np.asarray(mask, dtype=bool) & np.isfinite(g) & (g > 0)
    return d[mask], g[mask]


def absrel(d: np.ndarray, g: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Absolute relative error: mean(|d - g| / g)."""
    dp, gp = _valid_pairs(d, g, mask)
    if dp.size == 0:
        return float("nan")
    return float(np.mean(np.abs(dp - gp) / gp))


def sqrel(d: np.ndarray, g: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Squared relative error: mean(((d - g) / g) ** 2)."""
    dp, gp = _valid_pairs(d, g, mask)
    if dp.size == 0:
        return float("nan")
    return float(np.mean(((dp - gp) / gp) ** 2))


def rmse(d: np.ndarray, g: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Root mean squared error in meters."""
    dp, gp = _valid_pairs(d, g, mask)
    if dp.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((dp - gp) ** 2)))


def rmse_log(d: np.ndarray, g: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Root mean squared error of log depths."""
    dp, gp = _valid_pairs(d, g, mask)
    if dp.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((np.log(dp) - np.log(gp)) ** 2)))


def silog(d: np.ndarray, g: np.ndarray, mask: np.ndarray | None = None, lam: float = 1.0) -> float:
    """Scale-invariant log error: 100 * sqrt(mean(e^2) - lam * mean(e)^2), e = ln d - ln g."""
    dp, gp = _valid_pairs(d, g, mask)
    if dp.size == 0:
        return float("nan")
    e = np.log(dp) - np.log(gp)
    var_term = np.mean(e ** 2) - lam * np.mean(e) ** 2
    return float(100.0 * np.sqrt(max(0.0, var_term)))


def delta(d: np.ndarray, g: np.ndarray, k: int, mask: np.ndarray | None = None) -> float:
    """Delta metric: fraction of pixels with max(d/g, g/d) < 1.25^k."""
    dp, gp = _valid_pairs(d, g, mask)
    if dp.size == 0:
        return float("nan")
    ratio = np.maximum(dp / gp, gp / dp)
    return float(np.mean(ratio < 1.25 ** k))


def delta1(d: np.ndarray, g: np.ndarray, mask: np.ndarray | None = None) -> float:
    return delta(d, g, 1, mask)


def delta2(d: np.ndarray, g: np.ndarray, mask: np.ndarray | None = None) -> float:
    return delta(d, g, 2, mask)


def delta3(d: np.ndarray, g: np.ndarray, mask: np.ndarray | None = None) -> float:
    return delta(d, g, 3, mask)


METRIC_FNS = {
    "absrel": absrel,
    "sqrel": sqrel,
    "rmse": rmse,
    "rmse_log": rmse_log,
    "silog": silog,
    "delta1": delta1,
    "delta2": delta2,
    "delta3": delta3,
}

__all__ = [
    "absrel", "sqrel", "rmse", "rmse_log", "silog",
    "delta1", "delta2", "delta3", "delta", "METRIC_FNS",
]
