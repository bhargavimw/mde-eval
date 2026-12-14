"""Unit tests for src/datasets/nyu.py — shapes, dtypes, units, depth range.

These tests create synthetic data in a temp directory to exercise the loader
contract without needing the full 654-image dataset on disk.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.datasets.nyu import NYUDepthV2, build_loader


def _make_pair(tmp_path: Path, split: str, stem: str, depth_mm: int) -> None:
    img_dir = tmp_path / split / "images"
    dep_dir = tmp_path / split / "depth"
    img_dir.mkdir(parents=True, exist_ok=True)
    dep_dir.mkdir(parents=True, exist_ok=True)

    # RGB image 480×640×3
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    Image.fromarray(img).save(img_dir / f"{stem}.jpg")

    # Depth uint16 mm
    dep = np.full((480, 640), depth_mm, dtype=np.uint16)
    Image.fromarray(dep).save(dep_dir / f"{stem}.png")


def test_shapes_and_dtypes(tmp_path):
    _make_pair(tmp_path, "val", "test_001", depth_mm=2000)
    ds = NYUDepthV2(root=tmp_path, split="val", depth_scale=0.001)
    assert len(ds) == 1
    sample = ds[0]
    assert sample.image.shape == (3, 480, 640)
    assert sample.image.dtype == torch.float32
    assert sample.gt_depth.shape == (480, 640)
    assert sample.gt_depth.dtype == torch.float32
    assert sample.valid_mask.shape == (480, 640)
    assert sample.valid_mask.dtype == torch.bool


def test_depth_units_mm_to_meters(tmp_path):
    _make_pair(tmp_path, "val", "test_002", depth_mm=5000)  # 5000 mm = 5 m
    ds = NYUDepthV2(root=tmp_path, split="val", depth_scale=0.001)
    g = ds[0].gt_depth
    assert torch.allclose(g, torch.full((480, 640), 5.0), atol=1e-5)


def test_valid_mask_depth_range(tmp_path):
    # 2000 mm = 2 m (within 0.001-10) → valid
    _make_pair(tmp_path, "val", "test_003", depth_mm=2000)
    ds = NYUDepthV2(root=tmp_path, split="val", depth_scale=0.001,
                    depth_min=0.001, depth_max=10.0)
    assert ds[0].valid_mask.all().item() is True

    # 20000 mm = 20 m (> 10) → invalid
    tmp2 = Path(str(tmp_path) + "_2")
    _make_pair(tmp2, "val", "test_003", depth_mm=20000)
    ds2 = NYUDepthV2(root=tmp2, split="val", depth_scale=0.001,
                     depth_min=0.001, depth_max=10.0)
    assert ds2[0].valid_mask.all().item() is False


def test_meta_fields(tmp_path):
    _make_pair(tmp_path, "val", "test_meta", depth_mm=1500)
    ds = NYUDepthV2(root=tmp_path, split="val", depth_scale=0.001)
    meta = ds[0].meta
    assert meta["id"] == "test_meta"
    assert meta["split"] == "val"
    assert meta["size"] == [480, 640]
    assert meta["depth_scale"] == 0.001


def test_max_images_subset(tmp_path):
    for i in range(5):
        _make_pair(tmp_path, "val", f"subset_{i:03d}", depth_mm=1000 + 100 * i)
    ds = NYUDepthV2(root=tmp_path, split="val", depth_scale=0.001, max_images=3)
    assert len(ds) == 3


def test_build_loader(tmp_path):
    _make_pair(tmp_path, "val", "bl_001", depth_mm=3000)
    ds = build_loader(root=tmp_path, split="val", depth_scale=0.001)
    assert len(ds) == 1
    sample = ds[0]
    assert torch.allclose(sample.gt_depth, torch.full((480, 640), 3.0), atol=1e-5)


def test_count_654_real_dataset():
    """If data/nyu/val exists with the real dataset, count must be 654."""
    from pathlib import Path as _P
    real = _P("data/nyu/val/images")
    if real.exists():
        n = len(list(real.iterdir()))
        assert n == 654, f"Expected 654 val images, found {n}"
    else:
        pytest.skip("data/nyu/ not present — real-dataset count test skipped")


__all__ = []
