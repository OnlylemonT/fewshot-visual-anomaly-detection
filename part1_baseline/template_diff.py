"""Template-difference scoring (assignment Part 1, Section 5.1)."""

from __future__ import annotations

import cv2
import numpy as np

from .metrics import aggregate_score
from .preprocess import ecc_align, gaussian_smooth, gradient_magnitude, load_rgb, prepare_image, to_gray


class TemplateDifferenceBaseline:
    """Compare each test image with its closest reference template.

    For a test image we pick the reference whose mean absolute RGB difference
    is smallest, optionally translation-align the test to it, then produce an
    anomaly map from intensity and/or gradient differences, smooth it, and
    collapse it to a single image score.
    """

    def __init__(
        self,
        reference_paths: list[str],
        align: bool = False,
        cue: str = "rgb",
        aggregation: str = "max",
    ):
        self.align = align
        self.cue = cue
        self.aggregation = aggregation
        self.reference_paths = list(reference_paths)
        self.reference_imgs = [prepare_image(load_rgb(p)) for p in self.reference_paths]
        self.reference_grays = [to_gray(img) for img in self.reference_imgs] if align or cue != "rgb" else None
        self.reference_grads = [gradient_magnitude(g) for g in self.reference_grays] if cue in ("gradient", "multi") else None
        # Small downsampled copies are enough to pick the closest template.
        self.reference_small = [self._downsample(img) for img in self.reference_imgs]
        if not self.reference_imgs:
            raise ValueError("At least one reference image is required.")

    def _closest_index(self, test: np.ndarray) -> int:
        # Mean absolute difference over RGB pixels; ties broken by first.
        test_small = self._downsample(test)
        diffs = [np.abs(test_small - ref).mean() for ref in self.reference_small]
        return int(np.argmin(diffs))

    def score_image(self, image_path: str, *, full_resolution: bool = True) -> tuple[float, np.ndarray, np.ndarray | None]:
        """Return score/map; optionally skip the display-only original-size map."""
        original = load_rgb(image_path)
        test = prepare_image(original)

        idx = self._closest_index(test)
        ref_rgb = self.reference_imgs[idx]
        ref_gray = self.reference_grays[idx] if self.reference_grays is not None else None
        ref_grad = self.reference_grads[idx] if self.reference_grads is not None else None

        warp = np.eye(2, 3, dtype=np.float32)
        if self.align:
            test_gray0 = to_gray(test)
            aligned_gray, warp = ecc_align(ref_gray, test_gray0)
            # Apply the same translation to every RGB channel (inverse-map so
            # the test image moves toward the reference, matching ecc_align).
            test = cv2.warpAffine(
                test, warp, (test.shape[1], test.shape[0]),
                flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
            )
            test_gray = aligned_gray
        else:
            test_gray = to_gray(test) if self.cue != "rgb" else None

        # Per-pixel mean absolute difference over the three color channels.
        intensity = np.abs(test - ref_rgb).mean(axis=2).astype(np.float32)

        if self.cue in ("rgb", "gray"):
            diff = intensity if self.cue == "rgb" else np.abs(test_gray - ref_gray)
        elif self.cue == "gradient":
            diff = np.abs(gradient_magnitude(test_gray) - ref_grad).astype(np.float32)
        elif self.cue == "multi":
            grad_diff = np.abs(gradient_magnitude(test_gray) - ref_grad).astype(np.float32)
            # Gradient magnitudes are a few times larger than intensity diffs;
            # rescale them into a comparable range before averaging.
            diff = 0.5 * intensity + 0.5 * (grad_diff / 4.0)
        else:
            raise ValueError(f"Unknown difference cue: {self.cue}")

        if self.align and not np.array_equal(warp, np.eye(2, 3, dtype=np.float32)):
            # The map was computed in aligned coordinates; map it back to the
            # original image coordinates so it stays comparable with the
            # unshifted ground-truth mask during pixel-level evaluation.
            inv_warp = np.eye(2, 3, dtype=np.float32)
            inv_warp[0, 2] = -warp[0, 2]
            inv_warp[1, 2] = -warp[1, 2]
            diff = cv2.warpAffine(
                diff, inv_warp, (diff.shape[1], diff.shape[0]), flags=cv2.INTER_LINEAR
            )

        smooth = gaussian_smooth(diff)

        score = aggregate_score(smooth, self.aggregation)
        full_res = self._resize_to(smooth, original.shape[1], original.shape[0]) if full_resolution else None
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

