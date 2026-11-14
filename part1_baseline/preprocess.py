"""Image loading and the "agnostic" preprocessing shared with AnomalyDINO."""

from __future__ import annotations

import numpy as np
from PIL import Image

import cv2

from .config import RESOLUTION, SMOOTH_SIGMA


def load_rgb(path: str) -> np.ndarray:
    """Load an image as an HxWx3 float32 RGB array in [0, 255]."""
    img = Image.open(path).convert("RGB")
    return np.asarray(img, dtype=np.float32)


def prepare_image(img: np.ndarray, size: int = RESOLUTION) -> np.ndarray:
    """Resize to the project's shared square geometry with PIL BICUBIC.

    Original VisA images are not necessarily square. Upstream AnomalyDINO
    resizes the shorter edge and crops to patch multiples; our Part 2 adapter
    uses this square geometry for comparison. Returns RGB float32 in [0, 255].
    """
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    pil = pil.resize((size, size), Image.BICUBIC)
    return np.asarray(pil, dtype=np.float32)


def to_gray(img: np.ndarray) -> np.ndarray:
    """Convert an HxWx3 RGB float array in [0, 255] to HxW grayscale float."""
    rgb = np.clip(np.asarray(img, dtype=np.float32), 0, 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)


def ecc_align(ref_gray: np.ndarray, test_gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Translation-align ``test_gray`` to ``ref_gray`` with ECC.

    Returns ``(aligned_gray, warp_matrix)``. On failure the input is returned
    unchanged so the baseline degrades gracefully. Translation-only motion is
    used on purpose: it corrects pose/location offset without warping away a
    local defect.
    """
    ref_u8 = np.clip(ref_gray, 0, 255).astype(np.uint8)
    test_u8 = np.clip(test_gray, 0, 255).astype(np.uint8)
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-4)
    try:
        _, warp = cv2.findTransformECC(
            ref_u8, test_u8, warp, cv2.MOTION_TRANSLATION, criteria, None, 5
        )
        aligned = cv2.warpAffine(
            test_gray, warp, (test_gray.shape[1], test_gray.shape[0]),
            flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
        )
        return aligned.astype(np.float32), warp
    except cv2.error:
        return test_gray.astype(np.float32), np.eye(2, 3, dtype=np.float32)


def gradient_magnitude(gray: np.ndarray) -> np.ndarray:
    """Sobel gradient magnitude of a grayscale float image."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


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

