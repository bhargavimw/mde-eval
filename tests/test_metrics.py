"""Unit tests for src/metrics.py — hand-computed values on tiny arrays.

Tests:
- perfect prediction → AbsRel = 0, δ1 = 1, RMSE = 0, SILog = 0 (λ=1)
- masks exclude invalid pixels
- zeros / negatives handled via clamp (gt <= 0 excluded)
- constant predictions give sensible SILog
"""

from __future__ import annotations

import numpy as np
import pytest

from src.metrics import absrel, sqrel, rmse, rmse_log, silog, delta1, delta2, delta3


def test_perfect_prediction():
    d = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    g = d.copy()
    mask = np.ones_like(d, dtype=bool)
    assert absrel(d, g, mask) == 0.0
    assert rmse(d, g, mask) == 0.0
    assert rmse_log(d, g, mask) == 0.0
    assert silog(d, g, mask, lam=1.0) == 0.0
    assert delta1(d, g, mask) == 1.0
    assert delta2(d, g, mask) == 1.0
    assert delta3(d, g, mask) == 1.0


def test_mask_excludes_invalid():
    d = np.array([[1.0, 100.0, 3.0]])
    g = np.array([[1.0, 2.0, 3.0]])
    mask = np.array([[True, False, True]])
    # middle pixel excluded → only (1,1) and (3,3) contribute → perfect on those
    assert absrel(d, g, mask) == 0.0
    assert delta1(d, g, mask) == 1.0


def test_gt_zero_excluded():
    d = np.array([[1.0, 2.0]])
    g = np.array([[0.0, 2.0]])
    mask = np.array([[True, True]])
    # gt=0 excluded from valid pairs → only (2,2) contributes
    assert absrel(d, g, mask) == 0.0
    assert delta1(d, g, mask) == 1.0


def test_known_absrel():
    d = np.array([[1.0, 2.0]])
    g = np.array([[2.0, 2.0]])
    mask = np.ones_like(d, dtype=bool)
    # |1-2|/2 + |2-2|/2 = 0.5 + 0 = 0.5 → mean = 0.25
    assert absrel(d, g, mask) == pytest.approx(0.25)


def test_known_delta1():
    d = np.array([[1.0, 2.0]])
    g = np.array([[2.0, 4.0]])
    mask = np.ones_like(d, dtype=bool)
    # max(1/2, 2/1) = 2.0 > 1.25 → fail; max(2/4, 4/2) = 2.0 > 1.25 → fail
    assert delta1(d, g, mask) == 0.0


def test_delta_ordering():
    d = np.array([[1.0, 1.1, 1.3, 2.0]])
    g = np.array([[1.0, 1.0, 1.0, 1.0]])
    mask = np.ones_like(d, dtype=bool)
    d1 = delta1(d, g, mask)
    d2 = delta2(d, g, mask)
    d3 = delta3(d, g, mask)
    assert d1 <= d2 <= d3


def test_empty_mask_returns_nan():
    d = np.array([[1.0, 2.0]])
    g = np.array([[1.0, 2.0]])
    mask = np.zeros_like(d, dtype=bool)
    assert np.isnan(absrel(d, g, mask))
    assert np.isnan(rmse(d, g, mask))


def test_silog_perfectly_scaled():
    """SILog of a perfectly-scaled prediction (d = c*g) = 0 with λ=1."""
    g = np.array([[1.0, 2.0, 3.0]])
    d = 2.0 * g
    mask = np.ones_like(d, dtype=bool)
    assert silog(d, g, mask, lam=1.0) == pytest.approx(0.0, abs=1e-6)


__all__ = []
