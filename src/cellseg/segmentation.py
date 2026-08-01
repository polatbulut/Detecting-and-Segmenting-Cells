"""Stage 3: grow a region outwards from each detected cell centre.

Every seed claims an 8-connected region of foreground pixels whose grayscale
value stays within ``intensity_threshold`` of the seed's own intensity. Seeds
are processed in order and a pixel belongs to the first region that reaches it.

.. note::
   The original implementation shared a single ``visited`` array across *all*
   regions and set it before testing whether a pixel actually qualified. A pixel
   that region 1 examined and rejected — for being background, or for failing
   the intensity test — was therefore locked out of every later region, even
   when it sat squarely inside one. Regions grown late in the sequence were
   starved as a result. Here the "already examined" bookkeeping is scoped to the
   region currently growing, while ownership across regions is enforced
   separately by checking the label map.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Sequence

import numpy as np

from cellseg.arrays import (
    BinaryMask,
    GrayImage,
    LabelMap,
    Point,
    ensure_2d,
    ensure_binary_mask,
    ensure_same_shape,
)
from cellseg.config import SegmentationConfig

logger = logging.getLogger(__name__)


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
