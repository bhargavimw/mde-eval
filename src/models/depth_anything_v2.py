"""Depth Anything V2 Small wrapper (relative disparity, Apache-2.0).

Checkpoint: depth-anything/Depth-Anything-V2-Small-hf (HF DepthAnythingForDepthEstimation).
Input resolution: 518×518 (DINOv2 backbone, multiple of 14).
Output: relative disparity — must be aligned via scale+shift or median scaling.
"""

from __future__ import annotations

import logging

import torch
from transformers import DepthAnythingForDepthEstimation

from .base import DepthModel
from .registry import register

logger = logging.getLogger(__name__)


@register("depth_anything_v2_small")
class DepthAnythingV2Small(DepthModel):
    name = "depth_anything_v2_small"
    output_type: str = "relative_disparity"

    def __init__(self) -> None:
        self._model: DepthAnythingForDepthEstimation | None = None
        self._device: str = "cpu"
        self._dtype: torch.dtype = torch.float32

    def load(self, device: str, dtype: str) -> None:
        self._device = device
        self._dtype = torch.float16 if dtype == "float16" else torch.float32
        logger.info("Loading %s from %s on %s (%s)", self.name, self.checkpoint, device, dtype)
        self._model = DepthAnythingForDepthEstimation.from_pretrained(self.checkpoint)
        self._model.to(device).to(self._dtype).eval()

    @property
    def checkpoint(self) -> str:
        return "depth-anything/Depth-Anything-V2-Small-hf"

    @property
    def num_parameters(self) -> int:
        if self._model is None:
            return 0
        return sum(p.numel() for p in self._model.parameters())

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> torch.Tensor:
        """images: (B,3,H,W) float [0,1]. Returns (B,1,H,W) relative disparity."""
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        orig_h, orig_w = images.shape[-2:]
        images = images.to(dtype=self._dtype)
        images_r = torch.nn.functional.interpolate(
            images, size=(518, 518), mode="bilinear", align_corners=False
        )

        out = self._model(pixel_values=images_r)
        pred = out.predicted_depth  # type: ignore[attr-defined]
        # DA2 returns (B, H, W); add channel dim → (B, 1, H, W)
        if pred.ndim == 3:
            pred = pred.unsqueeze(1)

        pred = torch.nn.functional.interpolate(
            pred, size=(orig_h, orig_w), mode="bilinear", align_corners=False
        )
        return pred
