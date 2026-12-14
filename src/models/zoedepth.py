"""ZoeDepth NK wrapper (metric depth, MIT / in-domain NYU reference).

Checkpoint: Intel/zoedepth-nyu-kitti (HF ZoeDepthForDepthEstimation).
Output: metric depth in meters — evaluated directly, no alignment.
**Fine-tuned on NYU train → in-domain reference, NOT zero-shot.**
"""

from __future__ import annotations

import logging

import torch
from transformers import ZoeDepthForDepthEstimation

from .base import DepthModel
from .registry import register

logger = logging.getLogger(__name__)


@register("zoedepth_nk")
class ZoeDepthNK(DepthModel):
    name = "zoedepth_nk"
    output_type: str = "metric_depth"

    def __init__(self) -> None:
        self._model: ZoeDepthForDepthEstimation | None = None
        self._device: str = "cpu"
        self._dtype: torch.dtype = torch.float32

    def load(self, device: str, dtype: str) -> None:
        self._device = device
        self._dtype = torch.float16 if dtype == "float16" else torch.float32
        logger.info("Loading %s from %s on %s (%s)", self.name, self.checkpoint, device, dtype)
        self._model = ZoeDepthForDepthEstimation.from_pretrained(self.checkpoint)
        self._model.to(device).to(self._dtype).eval()

    @property
    def checkpoint(self) -> str:
        return "Intel/zoedepth-nyu-kitti"

    @property
    def num_parameters(self) -> int:
        if self._model is None:
            return 0
        return sum(p.numel() for p in self._model.parameters())

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> torch.Tensor:
        """images: (B,3,H,W) float [0,1]. Returns (B,1,H,W) metric depth in meters."""
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        orig_h, orig_w = images.shape[-2:]
        images = images.to(dtype=self._dtype)

        out = self._model(pixel_values=images)
        pred = out.predicted_depth  # (B,1,H,W) in meters
        # ZoeDepth returns (B, H, W); add channel dim → (B, 1, H, W)
        if pred.ndim == 3:
            pred = pred.unsqueeze(1)

        if pred.shape[-2:] != (orig_h, orig_w):
            pred = torch.nn.functional.interpolate(
                pred, size=(orig_h, orig_w), mode="bilinear", align_corners=False
            )
        return pred
