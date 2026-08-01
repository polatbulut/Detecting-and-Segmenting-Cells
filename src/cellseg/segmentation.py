"""Stage 3: turn the detected cell centres into one labelled region per cell.

Two algorithms are available, selected by
:attr:`~cellseg.config.SegmentationConfig.method`:

* :func:`watershed` — the default. A marker-controlled watershed floods the
  *source* micrograph from the seeds, so regions stop at the bright membranes
  that separate touching cells. Flooding the source image rather than the
  inverted distance transform roughly quadruples region-level Dice at an
  overlap of 0.5, because the membranes are a far stronger ridge in the image
  than in the smoothed transform.
* :func:`region_growing` — the original algorithm, kept reachable for
  reproducing previously published numbers. Every seed claims an 8-connected
  region of foreground pixels whose grayscale value stays within
  ``intensity_threshold`` of the seed's own intensity. Seeds are processed in
  order and a pixel belongs to the first region that reaches it.

Both return an ``int32`` label map whose positive labels are contiguous from 1
to the number of regions found, so downstream metrics and colouring can assume
a gap-free numbering.

.. note::
   The original region-growing implementation shared a single ``visited`` array
   across *all* regions and set it before testing whether a pixel actually
   qualified. A pixel that region 1 examined and rejected — for being
   background, or for failing the intensity test — was therefore locked out of
   every later region, even when it sat squarely inside one. Regions grown late
   in the sequence were starved as a result. Here the "already examined"
   bookkeeping is scoped to the region currently growing, while ownership across
   regions is enforced separately by checking the label map.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Sequence

import cv2
import numpy as np

from cellseg.arrays import (
    BinaryMask,
    ColorImage,
    GrayImage,
    LabelMap,
    Point,
    ensure_2d,
    ensure_binary_mask,
    ensure_color_image,
    ensure_gray_image,
    ensure_same_shape,
)
from cellseg.config import SegmentationConfig, SegmentationMethod

logger = logging.getLogger(__name__)

#: Marker value :func:`cv2.watershed` treats as known background. Marker 0 means
#: "unknown, flood me", so the background needs an explicit label of its own or
#: the seeds would spill across the whole image.
_SURE_BACKGROUND = 1

#: Marker value of the first seed. Seed ``i`` (0-based) is marked ``i + 2``,
#: leaving 0 for unknown pixels and 1 for background.
_FIRST_SEED_MARKER = 2


def region_growing(
    gray: GrayImage,
    foreground_mask: BinaryMask,
    seeds: Sequence[Point],
    config: SegmentationConfig | None = None,
) -> LabelMap:
    """Segment cells by growing an intensity-homogeneous region from each seed.

    Seeds that fall on background, or on a pixel already claimed by an earlier
    region, are skipped without consuming a label, so the returned labels are
    contiguous from 1 to the number of regions actually grown.

    Args:
        gray: An ``(H, W)`` uint8 grayscale image.
        foreground_mask: An ``(H, W)`` uint8 mask restricting growth to cells.
        seeds: Cell centres as ``(x, y)`` pairs, i.e. ``(column, row)``.
        config: Intensity tolerance settings. Defaults to
            :class:`~cellseg.config.SegmentationConfig`.

    Returns:
        An ``(H, W)`` int32 label map; 0 is unsegmented, and each positive value
        identifies one grown region.

    Raises:
        InvalidArrayError: If the inputs are not 2-D or their shapes disagree.
        IndexError: If a seed lies outside the image bounds.
    """
    config = config or SegmentationConfig()
    ensure_2d(gray, "gray")
    ensure_binary_mask(foreground_mask, "foreground_mask")
    ensure_same_shape(gray, foreground_mask, "gray", "foreground_mask")

    height, width = foreground_mask.shape
    threshold = config.intensity_threshold

    # Nested Python lists are an order of magnitude faster to index element-wise
    # than NumPy arrays, and this loop performs millions of scalar reads.
    intensities: list[list[int]] = gray.astype(np.int32).tolist()
    is_foreground: list[list[bool]] = (foreground_mask != 0).tolist()
    labels: list[list[int]] = [[0] * width for _ in range(height)]
    # Records the region that most recently examined each pixel, which lets a
    # region skip its own re-visits without blocking any other region.
    examined_by: list[list[int]] = [[0] * width for _ in range(height)]

    region_id = 0
    for seed_x, seed_y in seeds:
        if not (0 <= seed_x < width and 0 <= seed_y < height):
            msg = f"Seed ({seed_x}, {seed_y}) lies outside the {width}x{height} image"
            raise IndexError(msg)
        if not is_foreground[seed_y][seed_x] or labels[seed_y][seed_x]:
            continue

        region_id += 1
        seed_intensity = intensities[seed_y][seed_x]
        labels[seed_y][seed_x] = region_id
        examined_by[seed_y][seed_x] = region_id
        frontier = deque(((seed_x, seed_y),))

        while frontier:
            current_x, current_y = frontier.popleft()
            for neighbor_y in range(max(current_y - 1, 0), min(current_y + 2, height)):
                examined_row = examined_by[neighbor_y]
                label_row = labels[neighbor_y]
                foreground_row = is_foreground[neighbor_y]
                intensity_row = intensities[neighbor_y]
                for neighbor_x in range(max(current_x - 1, 0), min(current_x + 2, width)):
                    if examined_row[neighbor_x] == region_id:
                        continue
                    examined_row[neighbor_x] = region_id
                    if label_row[neighbor_x] or not foreground_row[neighbor_x]:
                        continue
                    if abs(intensity_row[neighbor_x] - seed_intensity) <= threshold:
                        label_row[neighbor_x] = region_id
                        frontier.append((neighbor_x, neighbor_y))

    logger.debug("Grew %d regions from %d seeds", region_id, len(seeds))
    result: LabelMap = np.array(labels, dtype=np.int32)
    return result


def _relabel_contiguous(labels: LabelMap) -> LabelMap:
    """Renumber positive labels to 1..N while preserving their relative order.

    The watershed drops any marker that loses every one of its pixels to a
    neighbour, which leaves holes in the numbering. Closing those holes keeps
    the contract shared with :func:`region_growing`, on which the region-level
    metrics and the colour maps both rely.

    Args:
        labels: An ``(H, W)`` int32 label map with non-negative values.

    Returns:
        A new ``(H, W)`` int32 label map whose positive labels run from 1 to the
        number of distinct regions, in ascending order of the original labels.
    """
    present = np.unique(labels[labels > 0])
    if present.size == 0:
        empty: LabelMap = np.zeros_like(labels, dtype=np.int32)
        return empty
    lookup = np.zeros(int(present[-1]) + 1, dtype=np.int32)
    lookup[present] = np.arange(1, present.size + 1, dtype=np.int32)
    result: LabelMap = lookup[labels]
    return result


def watershed(
    image: ColorImage,
    foreground_mask: BinaryMask,
    seeds: Sequence[Point],
) -> LabelMap:
    """Segment cells with a marker-controlled watershed over the source image.

    Each seed becomes a marker, every background pixel is marked as known
    background, and the remaining pixels are flooded by :func:`cv2.watershed`
    until the catchment basins meet. Because the flooding follows the intensity
    gradient of the micrograph itself, basins meet on the bright membranes and
    touching cells are separated — which region growing cannot do, since it
    stops on intensity similarity alone.

    Seeds are not required to be distinct or to lie on foreground: markers that
    the watershed dissolves, and any region left outside ``foreground_mask``,
    simply do not appear in the output, and the surviving labels are renumbered
    to stay contiguous.

    .. note::
       :func:`cv2.watershed` unconditionally stamps the outermost row and column
       of the marker array as ridge pixels before flooding, which destroys any
       seed sitting on the image border and leaves that border permanently
       unlabelled. On this dataset that silently discarded 9-13% of seeds —
       precisely the edge-clipped cells that are hardest to segment — which
       flattered the reported scores by dropping them from the denominator. The
       image and mask are therefore padded by one pixel before flooding and the
       result is cropped back, so border cells are segmented like any other.

    Args:
        image: An ``(H, W, 3)`` uint8 BGR image — the source micrograph, not the
            distance transform.
        foreground_mask: An ``(H, W)`` uint8 mask restricting cells to the
            foreground. Pixels outside it are seeded as known background and are
            always 0 in the output.
        seeds: Cell centres as ``(x, y)`` pairs, i.e. ``(column, row)``.

    Returns:
        An ``(H, W)`` int32 label map; 0 is unsegmented — background, watershed
        ridge lines and any pixel outside the mask — and each positive value
        identifies one cell, numbered contiguously from 1.

    Raises:
        InvalidArrayError: If ``image`` is not a 3-channel uint8 array, if
            ``foreground_mask`` is not a binary 2-D array, or if their spatial
            shapes disagree.
        IndexError: If a seed lies outside the image bounds.
    """
    ensure_color_image(image)
    ensure_binary_mask(foreground_mask, "foreground_mask")
    ensure_same_shape(image[:, :, 0], foreground_mask, "image", "foreground_mask")

    height, width = foreground_mask.shape
    if not seeds:
        logger.debug("No seeds supplied; returning an empty label map")
        blank: LabelMap = np.zeros((height, width), dtype=np.int32)
        return blank

    # One pixel of padding keeps every real seed off the border row/column that
    # cv2.watershed sacrifices; the pad is cropped away again below.
    padded_image = cv2.copyMakeBorder(np.ascontiguousarray(image), 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    padded_mask = cv2.copyMakeBorder(foreground_mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)

    # Background first, seeds second: a seed placed on background overrides the
    # background marker, and is then discarded by the mask below if it did not
    # claim any foreground.
    markers: LabelMap = np.zeros((height + 2, width + 2), dtype=np.int32)
    markers[padded_mask == 0] = _SURE_BACKGROUND
    for marker, (seed_x, seed_y) in enumerate(seeds, start=_FIRST_SEED_MARKER):
        if not (0 <= seed_x < width and 0 <= seed_y < height):
            msg = f"Seed ({seed_x}, {seed_y}) lies outside the {width}x{height} image"
            raise IndexError(msg)
        markers[seed_y + 1, seed_x + 1] = marker

    # cv2.watershed updates `markers` in place, writing -1 into the ridge pixels
    # where two basins meet. Those, the background marker and anything outside
    # the mask all collapse to 0 below.
    cv2.watershed(padded_image, markers)

    interior = markers[1:-1, 1:-1]
    labels: LabelMap = np.where(interior >= _FIRST_SEED_MARKER, interior - 1, 0).astype(np.int32)
    labels[foreground_mask == 0] = 0

    result = _relabel_contiguous(labels)
    logger.debug(
        "Watershed produced %d regions from %d seeds",
        int(result.max(initial=0)),
        len(seeds),
    )
    return result


def segment(
    image: ColorImage,
    gray: GrayImage,
    foreground_mask: BinaryMask,
    seeds: Sequence[Point],
    config: SegmentationConfig | None = None,
) -> LabelMap:
    """Segment cells with whichever algorithm ``config`` selects.

    Both the colour image and its grayscale conversion are taken because the two
    algorithms need different inputs — the watershed floods the BGR image, while
    region growing compares grayscale intensities — and converting inside this
    function would repeat work the pipeline has already done.

    Args:
        image: An ``(H, W, 3)`` uint8 BGR image.
        gray: The ``(H, W)`` uint8 grayscale version of ``image``.
        foreground_mask: An ``(H, W)`` uint8 mask of cell pixels.
        seeds: Cell centres as ``(x, y)`` pairs, i.e. ``(column, row)``.
        config: Method selection and its parameters. Defaults to
            :class:`~cellseg.config.SegmentationConfig`, i.e. watershed.

    Returns:
        An ``(H, W)`` int32 label map; 0 is unsegmented, and each positive value
        identifies one cell, numbered contiguously from 1.

    Raises:
        InvalidArrayError: If the inputs have the wrong shape or dtype, or if
            their spatial dimensions disagree.
        IndexError: If a seed lies outside the image bounds.
    """
    config = config or SegmentationConfig()
    # Validate BOTH inputs regardless of the branch taken. Leaving it to the
    # chosen algorithm meant the unused argument went unchecked, so a caller
    # could pass nonsense for it and this function's documented contract would
    # quietly not hold.
    ensure_color_image(image)
    ensure_gray_image(gray, "gray")
    ensure_binary_mask(foreground_mask, "foreground_mask")
    ensure_same_shape(image[:, :, 0], gray, "image", "gray")

    if config.method == SegmentationMethod.REGION_GROWING:
        return region_growing(gray, foreground_mask, seeds, config)
    # SegmentationConfig validates the method on construction, so watershed is
    # the only remaining possibility.
    return watershed(image, foreground_mask, seeds)
