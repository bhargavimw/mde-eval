"""Model wrappers.

All wrappers implement the common interface::

    class DepthModel:
        name: str
        output_type: Literal["metric_depth", "relative_depth", "relative_disparity"]

        def load(self, device: str, dtype: str) -> None: ...
        def predict(self, images: torch.Tensor) -> torch.Tensor:
            """images: (B, 3, H, W) float in [0, 1].
            Returns (B, 1, H, W) in the model's native output space."""

Model-specific preprocessing (normalization, resizing to multiples of 14/32,
etc.) lives inside the wrapper.
"""
