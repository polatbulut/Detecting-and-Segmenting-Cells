"""Stage 2: locate one seed point per cell.

Cell membranes in these micrographs appear as near-white ridges. Removing those
ridges from the foreground splits it into one connected component per cell, so
a Euclidean distance transform peaks at the centre of every cell. The peaks are
found as local maxima of the smoothed transform.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi

from cellseg.arrays import (
    BinaryMask,
    ColorImage,
    DistanceMap,
    Point,
    ensure_binary_mask,
    ensure_color_image,
    ensure_same_shape,
)
from cellseg.config import DetectionConfig

logger = logging.getLogger(__name__)

_UINT8_MAX = 255


@dataclass(frozen=True, slots=True)
class DetectionResult:
    """Cell centres and the intermediate map they were derived from.

    Attributes:
        locations: Detected cell centres as ``(x, y)`` pairs, i.e.
            ``(column, row)``.
        distance_transform: The smoothed distance transform the maxima were
            taken from. Retained for diagnostics and visualisation.
    """

    locations: tuple[Point, ...]
    distance_transform: DistanceMap

    def __len__(self) -> int:
        """Return the number of detected cell centres."""
        return len(self.locations)


def detect_boundaries(image: ColorImage, config: DetectionConfig | None = None) -> BinaryMask:
    """Mark the near-white pixels that form cell boundaries.

    Args:
        image: An ``(H, W, 3)`` uint8 BGR image.
        config: Boundary intensity range. Defaults to
            :class:`~cellseg.config.DetectionConfig`.

    Returns:
        An ``(H, W)`` uint8 mask with 1 on boundary pixels.

    Raises:
        InvalidArrayError: If ``image`` is not a 3-channel uint8 array.
    """
    config = config or DetectionConfig()
    ensure_color_image(image)
    lower = np.full(3, config.boundary_lower, dtype=np.uint8)
    upper = np.full(3, config.boundary_upper, dtype=np.uint8)
    boundaries = cv2.inRange(image, lower, upper)
    result: BinaryMask = (boundaries // _UINT8_MAX).astype(np.uint8)
    return result


def compute_distance_transform(
    image: ColorImage,
    foreground_mask: BinaryMask,
    config: DetectionConfig | None = None,
) -> DistanceMap:
    """Compute the boundary-aware Euclidean distance transform.

    The transform is taken over foreground pixels that are *not* part of a cell
    boundary, so each cell interior forms its own basin.

    Args:
        image: An ``(H, W, 3)`` uint8 BGR image.
        foreground_mask: An ``(H, W)`` uint8 mask of cell pixels.
        config: Boundary detection settings.

    Returns:
        An ``(H, W)`` float32 array giving each pixel's distance to the nearest
        background or boundary pixel.

    Raises:
        InvalidArrayError: If the inputs have the wrong shape or dtype, or if
            their spatial dimensions disagree.
    """
    config = config or DetectionConfig()
    ensure_color_image(image)
    ensure_binary_mask(foreground_mask, "foreground_mask")
    ensure_same_shape(image[:, :, 0], foreground_mask, "image", "foreground_mask")

    boundaries = detect_boundaries(image, config)
    interior = ((1 - boundaries) * foreground_mask).astype(np.uint8)
    distance: DistanceMap = np.asarray(
        cv2.distanceTransform(interior, cv2.DIST_L2, 5),
        dtype=np.float32,
    )
    return distance


def detect_cells(
    image: ColorImage,
    foreground_mask: BinaryMask,
    config: DetectionConfig | None = None,
) -> DetectionResult:
    """Detect cell centres as local maxima of the distance transform.

    A pixel is accepted when it equals the maximum of its neighbourhood, lies in
    the foreground, and its smoothed distance value clears
    ``config.min_distance_value``.

    Args:
        image: An ``(H, W, 3)`` uint8 BGR image.
        foreground_mask: An ``(H, W)`` uint8 mask of cell pixels.
        config: Distance-transform and peak-finding settings.

    Returns:
        A :class:`DetectionResult` holding the ``(x, y)`` centres and the
        smoothed distance transform.

    Raises:
        InvalidArrayError: If the inputs have the wrong shape or dtype, or if
            their spatial dimensions disagree.
    """
    config = config or DetectionConfig()
    distance = compute_distance_transform(image, foreground_mask, config)

    smoothing = (config.smoothing_kernel_size, config.smoothing_kernel_size)
    smoothed: DistanceMap = np.asarray(
        cv2.GaussianBlur(distance, smoothing, 0),
        dtype=np.float32,
    )

    is_local_max = ndi.maximum_filter(smoothed, size=config.neighborhood_size) == smoothed
    is_local_max &= foreground_mask.astype(bool)
    is_local_max &= smoothed >= config.min_distance_value

    rows, columns = np.nonzero(is_local_max)
    locations = tuple(zip(columns.tolist(), rows.tolist(), strict=True))
    logger.debug("Detected %d candidate cell centres", len(locations))
    return DetectionResult(locations=locations, distance_transform=smoothed)
