"""Image loading and the "agnostic" preprocessing shared with AnomalyDINO."""

from __future__ import annotations

import numpy as np
from PIL import Image

from .config import RESOLUTION, SMOOTH_SIGMA


def load_rgb(path: str) -> np.ndarray:
    """Load an image as an HxWx3 float32 RGB array in [0, 255]."""
    img = Image.open(path).convert("RGB")
    return np.asarray(img, dtype=np.float32)


def prepare_image(img: np.ndarray, size: int = RESOLUTION) -> np.ndarray:
    """Resize to (size, size) with BICUBIC, mirroring AnomalyDINO 'agnostic'.

    AnomalyDINO resizes the shorter edge to `size` and then crops to a multiple
    of the ViT patch size. VisA images are square, so a direct square resize is
    equivalent. Returns a float32 RGB array in [0, 255].
    """
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    pil = pil.resize((size, size), Image.BICUBIC)
    return np.asarray(pil, dtype=np.float32)


def gaussian_smooth(map2d: np.ndarray, sigma: float = SMOOTH_SIGMA) -> np.ndarray:
    """Smooth a single-channel float map with a separable Gaussian blur.

    Implemented with numpy only (no scipy/cv2): a truncated Gaussian kernel is
    applied horizontally then vertically using a sliding-window dot product.
    This matches scipy.ndimage.gaussian_filter(sigma) closely while keeping the
    dependency footprint tiny.
    """
    x = np.asarray(map2d, dtype=np.float32)
    radius = int(np.ceil(4.0 * sigma))
    k = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (k / sigma) ** 2)
    kernel /= kernel.sum()

    padded = np.pad(x, radius, mode="edge")
    horizontal = np.tensordot(
        np.lib.stride_tricks.sliding_window_view(padded, (len(kernel),), axis=1),
        kernel,
        axes=([2], [0]),
    )
    vertical = np.tensordot(
        np.lib.stride_tricks.sliding_window_view(horizontal, (len(kernel),), axis=0),
        kernel,
        axes=([2], [0]),
    )
    return vertical.astype(np.float32)


def colormap(v: np.ndarray) -> np.ndarray:
    """Map values in [0, 1] to an RGB 'hot' colormap (HxWx3 uint8)."""
    v = np.clip(np.asarray(v, dtype=np.float32), 0.0, 1.0)
    r = np.clip(v * 2.0, 0.0, 1.0)
    g = np.clip(v * 2.0 - 0.5, 0.0, 1.0)
    b = np.clip(v * 3.0 - 1.5, 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)

