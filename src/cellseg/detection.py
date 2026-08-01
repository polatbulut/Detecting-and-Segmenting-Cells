"""Stage 2: locate one seed point per cell.

Cell membranes in these micrographs appear as near-white ridges. Removing those
ridges from the foreground splits it into one connected component per cell, so
a Euclidean distance transform peaks at the centre of every cell. The peaks are
found as local maxima of the smoothed transform.

A single cell rarely produces a single local maximum: the smoothed transform is
flat-topped and noisy, so one basin yields a cluster of neighbouring maxima.
Greedy non-maximum suppression keeps the strongest peak of each cluster and
discards the rest, which is what turns a pile of candidates into one seed per
cell — see :func:`_suppress_close_peaks`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray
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


def _suppress_close_peaks(
    smoothed: DistanceMap,
    rows: NDArray[np.intp],
    columns: NDArray[np.intp],
    min_separation: int,
) -> tuple[list[int], list[int]]:
    """Greedily drop candidate peaks that crowd a stronger peak.

    Candidates are visited strongest first and a candidate is rejected when its
    **Euclidean** distance to an already-accepted peak is at most
    ``min_separation``. Chebyshev distance would suppress a square rather than a
    disc and so would thin diagonal neighbours less aggressively than horizontal
    ones.

    Ties in the smoothed distance value are extremely common on the flat top of
    a basin, so they are broken by ``(row, column)``: the incoming candidates
    already ascend in that order, and a *stable* sort on the negated value
    preserves it. Ordering is therefore reproducible run to run rather than
    dependent on the sort implementation.

    Args:
        smoothed: The ``(H, W)`` smoothed distance transform the candidates were
            taken from, used to rank them.
        rows: Row index of each candidate, ascending in ``(row, column)`` order
            as produced by :func:`numpy.nonzero`.
        columns: Column index of each candidate, aligned element-wise with
            ``rows``.
        min_separation: Minimum Euclidean pixel distance between accepted peaks.
            Must be positive; callers skip suppression entirely when it is 0.

    Returns:
        The rows and columns of the accepted peaks as two aligned lists, ordered
        strongest first.
    """
    values = smoothed[rows, columns]
    order = np.argsort(-values, kind="stable")

    height, width = smoothed.shape
    accepted = np.zeros((height, width), dtype=bool)
    kept_rows: list[int] = []
    kept_columns: list[int] = []
    radius_squared = min_separation * min_separation

    for index in order.tolist():
        row = int(rows[index])
        column = int(columns[index])
        # Only the (2 * min_separation + 1)-square around the candidate can hold
        # a peak within the radius, so the conflict test stays local.
        row_start = max(row - min_separation, 0)
        row_stop = min(row + min_separation + 1, height)
        column_start = max(column - min_separation, 0)
        column_stop = min(column + min_separation + 1, width)
        window = accepted[row_start:row_stop, column_start:column_stop]
        if window.any():
            near_rows, near_columns = np.nonzero(window)
            row_offsets = near_rows + (row_start - row)
            column_offsets = near_columns + (column_start - column)
            crowded = (row_offsets**2 + column_offsets**2) <= radius_squared
            if bool(crowded.any()):
                continue
        accepted[row, column] = True
        kept_rows.append(row)
        kept_columns.append(column)

    return kept_rows, kept_columns


def detect_cells(
    image: ColorImage,
    foreground_mask: BinaryMask,
    config: DetectionConfig | None = None,
) -> DetectionResult:
    """Detect cell centres as local maxima of the distance transform.

    A pixel becomes a candidate when it equals the maximum of its neighbourhood,
    lies in the foreground, and its smoothed distance value clears
    ``config.min_distance_value``. Candidates are then thinned by greedy
    non-maximum suppression so no two accepted centres lie within
    ``config.min_separation`` pixels of each other, which collapses the cluster
    of maxima a single cell produces down to one seed. Setting
    ``config.min_separation`` to 0 returns every candidate.

    Args:
        image: An ``(H, W, 3)`` uint8 BGR image.
        foreground_mask: An ``(H, W)`` uint8 mask of cell pixels.
        config: Distance-transform, peak-finding and suppression settings.

    Returns:
        A :class:`DetectionResult` holding the ``(x, y)`` centres and the
        smoothed distance transform. Centres are ordered strongest first when
        suppression runs, and in row-major order otherwise.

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
    if config.min_separation:
        logger.debug("Found %d candidate cell centres before suppression", len(rows))
        kept_rows, kept_columns = _suppress_close_peaks(
            smoothed,
            rows,
            columns,
            config.min_separation,
        )
        locations: tuple[Point, ...] = tuple(zip(kept_columns, kept_rows, strict=True))
    else:
        locations = tuple(zip(columns.tolist(), rows.tolist(), strict=True))

    logger.debug("Detected %d cell centres", len(locations))
    return DetectionResult(locations=locations, distance_transform=smoothed)
