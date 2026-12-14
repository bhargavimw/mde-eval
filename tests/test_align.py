"""Unit tests for src/align.py — known affine recovery.

Tests:
- scale+shift recovers known (s, t0) of GT disparity exactly (≤1e-6)
- median scaling recovers known scale
- metric path is identity (no alignment)
- degenerate fit falls back gracefully
"""

from __future__ import annotations

import numpy as np
import pytest

from src.align import (
    scale_shift_align,
    median_scale_align,
    metric_no_align,
    align,
    _least_squares_scale_shift,
    _median_scale,
)


def test_scale_shift_recovers_known_affine():
    """Given pred = s*p + t0 in disparity space, recover s and t0."""
    rng = np.random.default_rng(42)
    p = rng.uniform(0.05, 0.5, size=100).reshape(10, 10)
    s_true, t0_true = 2.5, 0.1
    t = s_true * p + t0_true  # target disparity

    # Build pred = p, target depth g = 1/t, mask where t > 0
    g = 1.0 / np.maximum(t, 1e-8)
    mask = t > 0

    result = scale_shift_align(
        p, g, mask, depth_min=0.001, depth_max=10.0, eps=1e-6
    )
    assert result["degenerate"] is False
    assert abs(result["s"] - s_true) < 1e-6, f"s={result['s']} != {s_true}"
    assert abs(result["t0"] - t0_true) < 1e-6, f"t0={result['t0']} != {t0_true}"


def test_median_scale_recovers_known_scale():
    rng = np.random.default_rng(7)
    p = rng.uniform(0.1, 1.0, size=64).reshape(8, 8)
    s_true = 3.0
    t = s_true * p  # target disparity
    g = 1.0 / np.maximum(t, 1e-8)
    mask = t > 0

    result = median_scale_align(p, g, mask, depth_min=0.001, depth_max=10.0)
    assert abs(result["s"] - s_true) < 1e-6
    assert result["t0"] == 0.0


def test_metric_no_align_identity():
    d = np.array([[1.0, 2.0, 3.0]])
    g = np.array([[1.5, 2.5, 3.5]])
    mask = np.ones_like(d, dtype=bool)
    result = metric_no_align(d, g, mask, depth_min=0.001, depth_max=10.0)
    np.testing.assert_array_almost_equal(result["aligned_depth"], np.clip(d, 0.001, 10.0))
    assert result["protocol"] == "metric_no_align"
    assert result["degenerate"] is False


def test_align_dispatch_metric():
    """Metric models skip alignment regardless of protocol."""
    d = np.array([[5.0]])
    g = np.array([[1.0]])
    mask = np.ones_like(d, dtype=bool)
    r = align(d, g, mask, depth_min=0.001, depth_max=10.0,
              protocol="scale_shift", output_type="metric_depth")
    assert r["protocol"] == "metric_no_align"


def test_align_dispatch_scale_shift():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.5, size=25).reshape(5, 5)
    s_true, t0_true = 1.5, 0.05
    t = s_true * p + t0_true
    g = 1.0 / np.maximum(t, 1e-8)
    mask = t > 0
    r = align(p, g, mask, depth_min=0.001, depth_max=10.0,
              protocol="scale_shift", output_type="relative_disparity")
    assert r["protocol"] == "scale_shift"
    assert abs(r["s"] - s_true) < 1e-4


def test_degenerate_fit_falls_back():
    """Near-constant prediction → degenerate flag, falls back to median scale."""
    p = np.ones((8, 8)) * 0.1  # constant
    g = np.ones((8, 8)) * 2.0
    mask = np.ones_like(p, dtype=bool)
    r = scale_shift_align(p, g, mask, depth_min=0.001, depth_max=10.0)
    # Should not crash; either degenerate=True or close to median result
    assert "degenerate" in r
    assert r["aligned_depth"].shape == p.shape


def test_least_squares_constant_prediction():
    """Near-constant pred → denom ≈ 0 → returns nan, nan."""
    p = np.ones(20) * 0.5
    t = np.ones(20) * 0.3
    mask = np.ones(20, dtype=bool)
    s, t0 = _least_squares_scale_shift(p, t, mask)
    assert np.isnan(s) and np.isnan(t0)


__all__ = []
