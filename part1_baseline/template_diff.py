"""Template-difference scoring (assignment Part 1, Section 5.1)."""

from __future__ import annotations

import numpy as np

from .metrics import mean_top1p
from .preprocess import gaussian_smooth, load_rgb, prepare_image


class TemplateDifferenceBaseline:
    """Compare each test image with its closest reference template.

    For a test image we pick the reference whose mean absolute RGB difference
    is smallest, then produce an anomaly map from that difference, smooth it,
    and score the image by the mean of the top 1% of the map.
    """

    def __init__(self, reference_paths: list[str]):
        self.reference_paths = list(reference_paths)
        self.reference_imgs = [prepare_image(load_rgb(p)) for p in self.reference_paths]
        # Small downsampled copies are enough to pick the closest template.
        self.reference_small = [self._downsample(img) for img in self.reference_imgs]
        if not self.reference_imgs:
            raise ValueError("At least one reference image is required.")

    def _closest_index(self, test: np.ndarray) -> int:
        # Mean absolute difference over RGB pixels; ties broken by first.
        test_small = self._downsample(test)
        diffs = [np.abs(test_small - ref).mean() for ref in self.reference_small]
        return int(np.argmin(diffs))

    def score_image(self, image_path: str) -> tuple[float, np.ndarray, np.ndarray]:
        """Return (image_score, smooth_map_448, full_res_map)."""
        original = load_rgb(image_path)
        test = prepare_image(original)

        ref = self.reference_imgs[self._closest_index(test)]
        # Per-pixel mean absolute difference over the three color channels.
        diff = np.abs(test - ref).mean(axis=2).astype(np.float32)
        smooth = gaussian_smooth(diff)

        score = mean_top1p(smooth)
        full_res = self._resize_to(smooth, original.shape[1], original.shape[0])
        return score, smooth, full_res

    @staticmethod
    def _resize_to(map2d: np.ndarray, width: int, height: int) -> np.ndarray:
        from PIL import Image

        pil = Image.fromarray(map2d.astype(np.float32), mode="F")
        pil = pil.resize((width, height), Image.BILINEAR)
        return np.asarray(pil, dtype=np.float32)

    @staticmethod
    def _downsample(img: np.ndarray) -> np.ndarray:
        from PIL import Image

        pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
        pil = pil.resize((64, 64), Image.BILINEAR)
        return np.asarray(pil, dtype=np.float32)

