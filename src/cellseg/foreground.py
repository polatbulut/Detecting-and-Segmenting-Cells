"""Stage 1: estimate which pixels belong to cells rather than background.

The micrographs show cells outlined by *bright membranes* enclosing darker
interiors, so a global Otsu threshold picks out the membrane ridges and leaves
every cell body hollow. The ground truth, by contrast, annotates whole cell
bodies, which is why the raw threshold recalls only about half of the annotated
foreground.

Two extra passes close that gap. Filling enclosed background pockets turns each
complete membrane outline into a solid body, and a second, much larger closing
bridges the gaps in membranes that the threshold broke, so a repeat fill
solidifies those cells too.

The two settings are independent but not orthogonal: ``closing_kernel_size``
only seals broken outlines, so it recovers whole cell bodies only when
``fill_holes`` is also on. With ``fill_holes`` off it merely thickens the
membrane ridges. Turning both off reproduces the original mask bit for bit.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np
from scipy import ndimage as ndi

from cellseg.arrays import BinaryMask, ColorImage, GrayImage, ensure_gray_image
from cellseg.config import ForegroundConfig
from cellseg.dataset import to_grayscale

logger = logging.getLogger(__name__)

_UINT8_MAX = 255


def _fill_enclosed_holes(mask: BinaryMask) -> BinaryMask:
    """Fill background pockets that are fully enclosed by foreground.

    A pocket counts as enclosed when it cannot be reached from the image border
    by 4-connected background steps, so cells clipped by the image edge stay
    hollow rather than being flooded.

    Args:
        mask: An ``(H, W)`` uint8 mask holding 1 for foreground and 0 for
            background.

    Returns:
        An ``(H, W)`` uint8 mask with every enclosed background pocket set to 1.
    """
    # SciPy returns a boolean array, so the uint8 contract is restored here.
    filled: BinaryMask = np.asarray(ndi.binary_fill_holes(mask), dtype=np.uint8)
    return filled


def compute_foreground_mask(
    gray: GrayImage,
    config: ForegroundConfig | None = None,
) -> BinaryMask:
    """Estimate the foreground mask of a grayscale micrograph.

    The pipeline is: Gaussian blur to suppress sensor noise, Otsu thresholding to
    pick a global cut-off, morphological opening followed by closing, then —
    when enabled — hole filling and a larger closing pass that recovers whole
    cell bodies from their membrane outlines.

    Args:
        gray: An ``(H, W)`` uint8 grayscale image.
        config: Blur, morphology, iteration and body-recovery settings. Defaults
            to :class:`~cellseg.config.ForegroundConfig`. With
            ``fill_holes=False`` and ``closing_kernel_size=0`` the result is the
            original membrane-only mask.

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

    if config.fill_holes:
        mask = _fill_enclosed_holes(mask)
        logger.debug("After hole filling, foreground covers %.1f%%", 100.0 * float(mask.mean()))

    if config.closing_kernel_size:
        # Membranes that the threshold broke leave their cell open to the
        # background, so the first fill cannot reach it. Closing across the gap
        # seals the outline, and the repeat fill then solidifies the cell.
        body_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (config.closing_kernel_size, config.closing_kernel_size),
        )
        mask = np.asarray(
            cv2.morphologyEx(mask, cv2.MORPH_CLOSE, body_kernel),
            dtype=np.uint8,
        )
        # Gated on fill_holes as well: leaving it ungated made fill_holes=False a
        # silent no-op whenever a closing size was set, since this second pass
        # filled the interiors anyway.
        if config.fill_holes:
            mask = _fill_enclosed_holes(mask)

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
