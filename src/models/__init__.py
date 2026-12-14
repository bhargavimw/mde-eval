"""Model package: re-exports registry and all wrapper modules.

Importing this module registers all wrappers via their decorators.
"""

from . import depth_anything_v2  # noqa: F401  (registers on import)
from . import zoedepth            # noqa: F401   (registers on import)
from .registry import get, list_models, register
from .base import DepthModel

__all__ = ["DepthModel", "get", "list_models", "register"]
