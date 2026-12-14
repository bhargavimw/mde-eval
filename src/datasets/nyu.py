"""NYU Depth V2 dataset loader (Branch A: verified image pairs).

Loads RGB + uint16 depth-millimeter PNG pairs from ``data/nyu/val/`` (654 test frames).
Returns ``(image, gt_depth, valid_mask, meta)`` per AGENTS.md §4 / PLAN.md §0c:

- ``image``: float32 tensor (3,H,W) in [0,1]
- ``gt_depth``: float32 tensor (H,W) in meters (uint16 mm × depth_scale)
- ``valid_mask``: bool tensor (H,W), True where GT is finite and within [depth_min, depth_max]
- ``meta``: dict with image id, original size, split, and depth_scale

Depth units come from config (``depth_scale``), never inferred silently.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class NYUSample:
    image: torch.Tensor          # (3, H, W) float32 [0,1]
    gt_depth: torch.Tensor       # (H, W) float32 meters
    valid_mask: torch.Tensor     # (H, W) bool
    meta: dict[str, Any]


class NYUDepthV2:
    """NYU Depth V2 loader for the verified 654-image test split.

    Parameters
    ----------
    root:
        Path to ``data/nyu/`` (contains ``val/images/`` and ``val/depth/``).
    split:
        ``"val"`` (the 654-image test-equivalent) or ``"train"``.
    depth_min, depth_max:
        Valid depth range in meters (config-driven).
    depth_scale:
        Multiplier to convert raw depth values to meters (e.g. 0.001 for uint16 mm).
    max_images:
        If set, use only the first ``max_images`` samples (fallback subset).
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "val",
        depth_min: float = 0.001,
        depth_max: float = 10.0,
        depth_scale: float = 0.001,
        max_images: int | None = None,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.depth_min = depth_min
        self.depth_max = depth_max
        self.depth_scale = depth_scale

        img_dir = self.root / split / "images"
        dep_dir = self.root / split / "depth"

        if not img_dir.is_dir() or not dep_dir.is_dir():
            raise FileNotFoundError(
                f"NYU split dirs not found: {img_dir}, {dep_dir}. "
                f"Run scripts/prepare_nyu.py first."
            )

        # Pair images and depths by stem (same UUID + number, different extension)
        img_files = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() == ".jpg"}
        dep_files = {p.stem: p for p in dep_dir.iterdir() if p.suffix.lower() == ".png"}

        common = sorted(set(img_files) & set(dep_files))
        img_only = set(img_files) - set(dep_files)
        dep_only = set(dep_files) - set(img_files)
        if img_only or dep_only:
            logger.warning(
                "Unpaired files in %s: %d image-only, %d depth-only",
                split, len(img_only), len(dep_only),
            )

        self.samples = [(stem, img_files[stem], dep_files[stem]) for stem in common]

        if max_images is not None:
            self.samples = self.samples[:max_images]

        logger.info(
            "NYUDepthV2(split=%s, root=%s): %d pairs, depth_scale=%.6f, range [%.3f, %.3f] m",
            split, self.root, len(self.samples), depth_scale, depth_min, depth_max,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> NYUSample:
        stem, img_path, dep_path = self.samples[idx]

        # --- RGB: uint8 [0,255] → float32 [0,1] (3,H,W) ---
        image = np.array(Image.open(img_path).convert("RGB")).astype(np.float32) / 255.0
        image = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))

        # --- Depth: uint16 mm → float32 meters (H,W) ---
        depth_raw = np.array(Image.open(dep_path)).astype(np.float32)
        gt_depth = depth_raw * self.depth_scale

        # --- Valid mask: finite and within configured range ---
        valid = np.isfinite(gt_depth) & (gt_depth > self.depth_min) & (gt_depth < self.depth_max)
        valid_mask = torch.from_numpy(valid)

        gt_depth_t = torch.from_numpy(gt_depth)

        meta = {
            "id": stem,
            "split": self.split,
            "size": list(image.shape[1:]),      # [H, W]
            "depth_scale": self.depth_scale,
            "image_path": str(img_path),
            "depth_path": str(dep_path),
        }

        return NYUSample(image=image, gt_depth=gt_depth_t, valid_mask=valid_mask, meta=meta)


def build_loader(
    root: str | Path = "data/nyu",
    split: str = "val",
    depth_min: float = 0.001,
    depth_max: float = 10.0,
    depth_scale: float = 0.001,
    max_images: int | None = None,
) -> NYUDepthV2:
    """Convenience constructor used by the eval loop."""
    return NYUDepthV2(
        root=root,
        split=split,
        depth_min=depth_min,
        depth_max=depth_max,
        depth_scale=depth_scale,
        max_images=max_images,
    )


__all__ = ["NYUDepthV2", "NYUSample", "build_loader"]
