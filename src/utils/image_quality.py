"""Lightweight blur and exposure pre-check for images before inference."""

import math
from dataclasses import dataclass, field
from typing import List

import cv2
import numpy as np


@dataclass
class ImageQuality:
    """Quality scores and flags for a single image."""

    blur_score: float
    mean_brightness: float
    is_blurry: bool
    is_too_dark: bool
    is_overexposed: bool
    warnings: List[str] = field(default_factory=list)


def assess_image_quality(
    image_bgr: np.ndarray,
    blur_threshold: float = 100.0,
    dark_threshold: float = 40.0,
    bright_threshold: float = 220.0,
) -> ImageQuality:
    """Score the sharpness and brightness of a BGR image.

    Args:
        image_bgr: Non-empty uint8 array of shape (height, width, 3), as
            returned by cv2.imread.
        blur_threshold: The image is blurry if the variance of its Laplacian
            is below this value.
        dark_threshold: The image is too dark if its mean grayscale value
            (0-255) is below this value.
        bright_threshold: The image is overexposed if its mean grayscale value
            (0-255) is above this value.

    Returns:
        An ImageQuality with both scores, the three flags and one warning
        for each flag that is set.

    Raises:
        ValueError: If image_bgr is not a non-empty uint8 BGR array or any
            threshold is non-finite or out of range.
    """
    if not isinstance(image_bgr, np.ndarray):
        raise ValueError(
            f"image_bgr must be a NumPy array, got {type(image_bgr).__name__}"
        )
    if image_bgr.size == 0:
        raise ValueError("image_bgr is empty")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(
            f"image_bgr must have shape (height, width, 3), got {image_bgr.shape}"
        )
    if image_bgr.dtype != np.uint8:
        raise ValueError(f"image_bgr must have dtype uint8, got {image_bgr.dtype}")

    for name, value in (
        ("blur_threshold", blur_threshold),
        ("dark_threshold", dark_threshold),
        ("bright_threshold", bright_threshold),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a finite number, got {value!r}")
        try:
            is_finite = math.isfinite(value)
        except OverflowError as exc:
            raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
        if not is_finite:
            raise ValueError(f"{name} must be a finite number, got {value!r}")
    if blur_threshold < 0.0:
        raise ValueError(f"blur_threshold must be non-negative, got {blur_threshold!r}")
    if not (0.0 <= dark_threshold <= 255.0):
        raise ValueError(
            f"dark_threshold must be in [0, 255], got {dark_threshold!r}"
        )
    if not (0.0 <= bright_threshold <= 255.0):
        raise ValueError(
            f"bright_threshold must be in [0, 255], got {bright_threshold!r}"
        )

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_brightness = float(gray.mean())

    is_blurry = blur_score < blur_threshold
    is_too_dark = mean_brightness < dark_threshold
    is_overexposed = mean_brightness > bright_threshold

    warnings: List[str] = []
    if is_blurry:
        warnings.append(
            f"Image is blurry (sharpness {blur_score:.1f}, "
            f"minimum {blur_threshold:.1f})."
        )
    if is_too_dark:
        warnings.append(
            f"Image is too dark (brightness {mean_brightness:.1f}, "
            f"minimum {dark_threshold:.1f})."
        )
    if is_overexposed:
        warnings.append(
            f"Image is overexposed (brightness {mean_brightness:.1f}, "
            f"maximum {bright_threshold:.1f})."
        )

    return ImageQuality(
        blur_score=blur_score,
        mean_brightness=mean_brightness,
        is_blurry=is_blurry,
        is_too_dark=is_too_dark,
        is_overexposed=is_overexposed,
        warnings=warnings,
    )
