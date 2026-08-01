"""Stage 1: estimate which pixels belong to cells rather than background.

The micrographs are brightfield images in which cell bodies are brighter than
the surrounding medium, so a global Otsu threshold separates the two
populations well. A short morphological open/close pass then removes isolated
speckles and fills pinholes.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

from cellseg.arrays import BinaryMask, ColorImage, GrayImage, ensure_gray_image
from cellseg.config import ForegroundConfig
from cellseg.dataset import to_grayscale

logger = logging.getLogger(__name__)

_UINT8_MAX = 255


def compute_foreground_mask(
    gray: GrayImage,
    config: ForegroundConfig | None = None,
) -> BinaryMask:
    """Estimate the foreground mask of a grayscale micrograph.

    The pipeline is: Gaussian blur to suppress sensor noise, Otsu thresholding to
    pick a global cut-off, then morphological opening followed by closing.

    Args:
        gray: An ``(H, W)`` uint8 grayscale image.
        config: Blur, morphology and iteration settings. Defaults to
            :class:`~cellseg.config.ForegroundConfig`.

    Returns:
        An ``(H, W)`` uint8 mask containing 1 for foreground and 0 for
        background.

    Raises:
        InvalidArrayError: If ``gray`` is not a 2-D uint8 array.
    """
    config = config or ForegroundConfig()
    ensure_gray_image(gray, "gray")

    blur_size = (config.blur_kernel_size, config.blur_kernel_size)
    blurred = cv2.GaussianBlur(gray, blur_size, 0)

    threshold, binarized = cv2.threshold(
        blurred,
        0,
        _UINT8_MAX,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    logger.debug("Otsu threshold selected: %.1f", threshold)

    mask: BinaryMask = (binarized // _UINT8_MAX).astype(np.uint8)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (config.morph_kernel_size, config.morph_kernel_size),
    )
    # OpenCV's stubs describe every filter as returning an unspecified numeric
    # array, so each result is re-asserted as uint8. np.asarray is a no-op when
    # the dtype already matches, which it always does here.
    if config.open_iterations:
        mask = np.asarray(
            cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=config.open_iterations),
            dtype=np.uint8,
        )
    if config.close_iterations:
        mask = np.asarray(
            cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=config.close_iterations),
            dtype=np.uint8,
        )

    result: BinaryMask = mask
    logger.debug("Foreground covers %.1f%% of the image", 100.0 * float(result.mean()))
    return result


def compute_foreground_mask_from_color(
    image: ColorImage,
    config: ForegroundConfig | None = None,
) -> BinaryMask:
    """Convenience wrapper that grayscales a colour image before masking.

    Args:
        image: An ``(H, W, 3)`` uint8 BGR image.
        config: Foreground settings passed through to
            :func:`compute_foreground_mask`.

    Returns:
        An ``(H, W)`` uint8 foreground mask.

    Raises:
        InvalidArrayError: If ``image`` is not a 3-channel uint8 array.
    """
    return compute_foreground_mask(to_grayscale(image), config)
