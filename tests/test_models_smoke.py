"""Wrapper smoke tests (GPU + network). One image → (1,1,H,W), finite, plausible range.

Marked ``slow`` so they are not run by plain ``pytest -q``.
"""

from __future__ import annotations

import torch
import pytest

from src.models import get


def _one_image() -> torch.Tensor:
    """Single RGB image in [0,1], 480×640."""
    return torch.rand(1, 3, 480, 640)


@pytest.mark.slow
def test_da2_smoke():
    model = get("depth_anything_v2_small")()
    model.load(device="cuda", dtype="float16")
    with torch.no_grad():
        out = model.predict(_one_image().cuda().half())
    assert out.shape == (1, 1, 480, 640), out.shape
    assert torch.isfinite(out).all(), "non-finite DA2 output"
    # Relative disparity should be positive after alignment-compatible transform
    assert out.min().item() > 0, "DA2 disparity not positive"
    del model
    torch.cuda.empty_cache()


@pytest.mark.slow
def test_zoedepth_smoke():
    model = get("zoedepth_nk")()
    model.load(device="cuda", dtype="float16")
    with torch.no_grad():
        out = model.predict(_one_image().cuda().half())
    assert out.shape == (1, 1, 480, 640), out.shape
    assert torch.isfinite(out).all(), "non-finite ZoeDepth output"
    # Metric depth in meters: plausible indoor range (rough heuristic)
    mean_m = out.mean().item()
    assert 0.1 < mean_m < 50.0, f"ZoeDepth mean depth implausible: {mean_m} m"
    del model
    torch.cuda.empty_cache()


__all__ = []
