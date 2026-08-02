"""Tests for :mod:`cellseg.segmentation`.

The headline case is the shared-``visited`` regression: the original algorithm
locked a pixel out of every later region as soon as any earlier region had
examined and rejected it. ``_legacy_region_growing`` below reproduces that
behaviour so the regression fixture can be shown to actually discriminate
between the broken and the fixed semantics.

The second half covers the default algorithm, :func:`watershed`, and the
:func:`segment` dispatcher that chooses between the two.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import pytest

from cellseg.arrays import InvalidArrayError
from cellseg.config import (
    SegmentationConfig,
    SegmentationMethod,
    parse_segmentation_method,
)
from cellseg.segmentation import region_growing, segment, watershed

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _gray(rows):
    """Build a uint8 grayscale image from nested Python lists."""
    return np.array(rows, dtype=np.uint8)


def _mask(rows):
    """Build a uint8 binary mask from nested Python lists."""
    return np.array(rows, dtype=np.uint8)


def _full_mask(shape):
    """An all-foreground mask of the given shape."""
    return np.ones(shape, dtype=np.uint8)


def _nested_cells():
    """A 7x7 field of intensity 100 enclosing a 3x3 block of intensity 200.

    Growing a region from the dim field necessarily walks the whole border of
    the bright block, examining and rejecting all eight of its outer pixels.
    Only the block's centre, ``(x=3, y=3)``, is never examined, because its
    neighbours are all bright and therefore never enter the dim region's
    frontier. Seeding the second region on that centre is what turns the old
    shared-``visited`` bug into a one-pixel region.
    """
    gray = np.full((7, 7), 100, dtype=np.uint8)
    gray[2:5, 2:5] = 200
    return gray, _full_mask((7, 7))


def _legacy_region_growing(gray, foreground_mask, seeds, threshold=20):
    """Reimplementation of the pre-fix algorithm, used only to pin the bug.

    One ``visited`` array is shared by every region and a pixel is marked
    visited *before* it is tested, so a rejection by one region is permanent.
    """
    height, width = foreground_mask.shape
    labels = np.zeros((height, width), dtype=np.int32)
    visited = np.zeros((height, width), dtype=bool)
    region_id = 0
    for seed_x, seed_y in seeds:
        if not foreground_mask[seed_y, seed_x] or labels[seed_y, seed_x]:
            continue
        region_id += 1
        seed_intensity = int(gray[seed_y, seed_x])
        labels[seed_y, seed_x] = region_id
        visited[seed_y, seed_x] = True
        frontier = deque([(seed_x, seed_y)])
        while frontier:
            current_x, current_y = frontier.popleft()
            for neighbor_y in range(max(current_y - 1, 0), min(current_y + 2, height)):
                for neighbor_x in range(max(current_x - 1, 0), min(current_x + 2, width)):
                    if visited[neighbor_y, neighbor_x]:
                        continue
                    visited[neighbor_y, neighbor_x] = True
                    if not foreground_mask[neighbor_y, neighbor_x]:
                        continue
                    if abs(int(gray[neighbor_y, neighbor_x]) - seed_intensity) <= threshold:
                        labels[neighbor_y, neighbor_x] = region_id
                        frontier.append((neighbor_x, neighbor_y))
    return labels


# ---------------------------------------------------------------------------
# Regression: rejection by one region must not lock a pixel out of the next
# ---------------------------------------------------------------------------


def test_rejected_pixels_stay_available_to_later_regions():
    """Pins the fix: a later region grows fully even after an earlier one rejected it.

    Region 1 covers the 40 dim pixels and rejects all 8 outer pixels of the
    bright block on the way. Region 2, seeded on the block's centre, must still
    claim all 9 block pixels; under the old shared-``visited`` semantics it was
    starved down to the single seed pixel.
    """
    gray, mask = _nested_cells()

    labels = region_growing(gray, mask, [(0, 0), (3, 3)])

    assert np.count_nonzero(labels == 2) == 9
    expected_block = np.zeros((7, 7), dtype=bool)
    expected_block[2:5, 2:5] = True
    assert np.array_equal(labels == 2, expected_block)
    assert np.count_nonzero(labels == 1) == 40
    assert np.count_nonzero(labels) == 49


def test_legacy_shared_visited_starves_the_second_region():
    """Shows the regression fixture discriminates: the old algorithm yields 1 pixel.

    Without this, ``test_rejected_pixels_stay_available_to_later_regions``
    could silently stop exercising the bug it was written for.
    """
    gray, mask = _nested_cells()

    legacy = _legacy_region_growing(gray, mask, [(0, 0), (3, 3)])

    assert np.count_nonzero(legacy == 1) == 40
    assert np.count_nonzero(legacy == 2) == 1
    assert legacy[3, 3] == 2


def test_later_region_recovers_pixels_rejected_on_an_intensity_boundary():
    """A second dim/bright interface still segments cleanly in seed order.

    Region 1 stops at column 3 and rejects column 4; column 4 must remain
    available and end up owned by region 2.
    """
    gray = np.tile(np.array([100, 100, 100, 100, 200, 200, 200, 200], dtype=np.uint8), (3, 1))
    mask = _full_mask((3, 8))

    labels = region_growing(gray, mask, [(0, 1), (7, 1)])

    assert np.count_nonzero(labels == 1) == 12
    assert np.count_nonzero(labels == 2) == 12
    assert np.array_equal(labels[:, :4], np.ones((3, 4), dtype=np.int32))
    assert np.array_equal(labels[:, 4:], np.full((3, 4), 2, dtype=np.int32))


# ---------------------------------------------------------------------------
# Label allocation
# ---------------------------------------------------------------------------


def test_skipped_seeds_do_not_consume_a_label_id():
    """Background and already-claimed seeds are skipped; labels stay contiguous 1..N."""
    gray = np.full((4, 5), 100, dtype=np.uint8)
    mask = _full_mask((4, 5))
    mask[:, 2] = 0  # a full background column splits the image into two blobs

    seeds = [
        (2, 0),  # background -> skipped
        (0, 0),  # grows the left blob   -> label 1
        (1, 1),  # already inside label 1 -> skipped
        (3, 2),  # grows the right blob  -> label 2
        (4, 3),  # already inside label 2 -> skipped
    ]
    labels = region_growing(gray, mask, seeds)

    assert sorted(np.unique(labels).tolist()) == [0, 1, 2]
    assert np.count_nonzero(labels == 1) == 8
    assert np.count_nonzero(labels == 2) == 8
    assert np.count_nonzero(labels == 0) == 4
    assert np.array_equal(labels[:, 2], np.zeros(4, dtype=np.int32))


def test_all_seeds_skipped_yields_an_empty_label_map():
    """When every seed lands on background no label is ever allocated."""
    gray = np.full((3, 3), 50, dtype=np.uint8)
    mask = np.zeros((3, 3), dtype=np.uint8)

    labels = region_growing(gray, mask, [(0, 0), (1, 1), (2, 2)])

    assert np.count_nonzero(labels) == 0
    assert labels.dtype == np.int32


@pytest.mark.parametrize(
    ("seeds", "expected"),
    [
        ([(0, 0), (4, 0)], [[1, 1, 1, 2, 2]]),
        ([(4, 0), (0, 0)], [[2, 2, 1, 1, 1]]),
    ],
)
def test_first_region_to_reach_a_pixel_owns_it(seeds, expected):
    """Seed order decides the contested pixel: the first region to arrive keeps it.

    With a tolerance of 20 the middle pixel (intensity 30) is within reach of
    both the intensity-10 and the intensity-50 seed, so its label flips with
    the seed order while the region sizes stay 3 and 2.
    """
    gray = _gray([[10, 20, 30, 40, 50]])
    mask = _full_mask((1, 5))

    labels = region_growing(gray, mask, seeds, SegmentationConfig(intensity_threshold=20))

    assert np.array_equal(labels, np.array(expected, dtype=np.int32))


# ---------------------------------------------------------------------------
# Intensity criterion
# ---------------------------------------------------------------------------


def test_zero_threshold_grows_only_exactly_equal_intensities():
    """``intensity_threshold=0`` admits a neighbour only on an exact intensity match."""
    gray = _gray([[5, 5, 6, 5]])
    mask = _full_mask((1, 4))

    config = SegmentationConfig(intensity_threshold=0)
    labels = region_growing(gray, mask, [(0, 0), (3, 0)], config)

    assert np.array_equal(labels, np.array([[1, 1, 0, 2]], dtype=np.int32))


def test_tolerance_is_measured_against_the_seed_not_the_neighbour():
    """The intensity test compares each candidate to the seed, so drift cannot chain.

    Consecutive pixels differ by only 15, which is inside the default tolerance
    of 20, yet growth stops at the pixel that is 30 away from the seed itself.
    """
    gray = _gray([[100, 115, 130, 145]])
    mask = _full_mask((1, 4))

    labels = region_growing(gray, mask, [(0, 0)])

    assert np.array_equal(labels, np.array([[1, 1, 0, 0]], dtype=np.int32))


@pytest.mark.parametrize(
    ("threshold", "expected"),
    [
        (19, [[1, 1, 0, 0]]),
        (20, [[1, 1, 1, 0]]),
        (21, [[1, 1, 1, 0]]),
        (40, [[1, 1, 1, 1]]),
    ],
)
def test_threshold_boundary_is_inclusive(threshold, expected):
    """A difference exactly equal to the threshold is absorbed (``<=``, not ``<``)."""
    gray = _gray([[10, 20, 30, 45]])
    mask = _full_mask((1, 4))

    config = SegmentationConfig(intensity_threshold=threshold)
    labels = region_growing(gray, mask, [(0, 0)], config)

    assert np.array_equal(labels, np.array(expected, dtype=np.int32))


# ---------------------------------------------------------------------------
# Geometry: mask containment and connectivity
# ---------------------------------------------------------------------------


def test_growth_never_escapes_the_foreground_mask():
    """With a uniform image the grown region is exactly the reachable mask, holes included."""
    gray = np.full((5, 5), 77, dtype=np.uint8)
    mask = _mask(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 0, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ]
    )

    labels = region_growing(gray, mask, [(1, 1)])

    assert np.array_equal(labels, mask.astype(np.int32))
    assert np.count_nonzero(labels) == 8
    assert labels[2, 2] == 0


def test_diagonal_neighbours_are_reachable():
    """Growth is 8-connected: a purely diagonal chain is absorbed in full."""
    gray = np.full((3, 3), 42, dtype=np.uint8)
    mask = np.eye(3, dtype=np.uint8)

    labels = region_growing(gray, mask, [(0, 0)])

    assert np.array_equal(labels, np.eye(3, dtype=np.int32))
    assert np.count_nonzero(labels) == 3


def test_disconnected_foreground_is_not_bridged():
    """A region cannot jump a background gap wider than one diagonal step."""
    gray = np.full((3, 5), 60, dtype=np.uint8)
    mask = _mask(
        [
            [1, 0, 0, 0, 1],
            [1, 0, 0, 0, 1],
            [1, 0, 0, 0, 1],
        ]
    )

    labels = region_growing(gray, mask, [(0, 0)])

    assert np.count_nonzero(labels == 1) == 3
    assert np.array_equal(labels[:, 4], np.zeros(3, dtype=np.int32))


# ---------------------------------------------------------------------------
# Contract: empty input, dtype, purity
# ---------------------------------------------------------------------------


def test_empty_seed_list_returns_an_all_zero_int32_map():
    """No seeds means no regions: a zeroed int32 map of the input shape."""
    gray = np.full((4, 6), 200, dtype=np.uint8)
    mask = _full_mask((4, 6))

    labels = region_growing(gray, mask, [])

    assert labels.shape == (4, 6)
    assert labels.dtype == np.int32
    assert not labels.any()


def test_result_dtype_is_int32():
    """The label map is int32 regardless of how many regions were grown."""
    gray, mask = _nested_cells()

    labels = region_growing(gray, mask, [(0, 0), (3, 3)])

    assert labels.dtype == np.int32


def test_inputs_are_not_mutated():
    """Region growing is pure with respect to its image and mask arguments."""
    gray, mask = _nested_cells()
    gray_before = gray.copy()
    mask_before = mask.copy()

    region_growing(gray, mask, [(0, 0), (3, 3)])

    assert np.array_equal(gray, gray_before)
    assert np.array_equal(mask, mask_before)


def test_seeds_may_be_any_sequence():
    """Seeds are consumed as a plain sequence, so a tuple works like a list."""
    gray = np.full((3, 3), 10, dtype=np.uint8)
    mask = _full_mask((3, 3))

    labels = region_growing(gray, mask, ((0, 0),))

    assert np.array_equal(labels, np.ones((3, 3), dtype=np.int32))


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("seed", "message"),
    [
        ((-1, 0), r"Seed \(-1, 0\) lies outside the 4x3 image"),
        ((0, -1), r"Seed \(0, -1\) lies outside the 4x3 image"),
        ((4, 0), r"Seed \(4, 0\) lies outside the 4x3 image"),
        ((0, 3), r"Seed \(0, 3\) lies outside the 4x3 image"),
    ],
)
def test_out_of_bounds_seed_raises_index_error(seed, message):
    """A seed outside the image bounds is rejected rather than silently wrapped."""
    gray = np.full((3, 4), 100, dtype=np.uint8)
    mask = _full_mask((3, 4))

    with pytest.raises(IndexError, match=message):
        region_growing(gray, mask, [seed])


def test_out_of_bounds_seed_is_rejected_even_after_valid_seeds():
    """Bounds checking applies per seed, not only to the first one."""
    gray = np.full((3, 4), 100, dtype=np.uint8)
    mask = _full_mask((3, 4))

    with pytest.raises(IndexError, match=r"Seed \(9, 1\) lies outside"):
        region_growing(gray, mask, [(0, 0), (9, 1)])


def test_mismatched_shapes_raise_invalid_array_error():
    """The image and the mask must describe the same grid."""
    gray = np.full((4, 4), 100, dtype=np.uint8)
    mask = _full_mask((3, 4))

    with pytest.raises(InvalidArrayError, match="gray and foreground_mask must have the same"):
        region_growing(gray, mask, [(0, 0)])


def test_three_dimensional_image_raises_invalid_array_error():
    """A colour image is refused: stage 3 works on a single channel."""
    gray = np.zeros((2, 2, 3), dtype=np.uint8)
    mask = _full_mask((2, 2))

    with pytest.raises(InvalidArrayError, match="gray must be a 2-D array"):
        region_growing(gray, mask, [(0, 0)])


def test_three_dimensional_mask_raises_invalid_array_error():
    """The foreground mask must be 2-D as well."""
    gray = np.full((2, 2), 100, dtype=np.uint8)
    mask = np.ones((2, 2, 3), dtype=np.uint8)

    with pytest.raises(InvalidArrayError, match="foreground_mask must be a 2-D array"):
        region_growing(gray, mask, [(0, 0)])


def test_non_binary_mask_raises_invalid_array_error():
    """A 0/255 mask is rejected: the contract is strictly 0/1."""
    gray = np.full((2, 2), 100, dtype=np.uint8)
    mask = np.full((2, 2), 255, dtype=np.uint8)

    with pytest.raises(InvalidArrayError, match="foreground_mask must contain only 0 and 1"):
        region_growing(gray, mask, [(0, 0)])


# ---------------------------------------------------------------------------
# Watershed fixtures
# ---------------------------------------------------------------------------

#: ``(rows, cols)`` of the two blobs built by :func:`_separated_blobs`.
_BLOB_A = (slice(3, 13), slice(2, 10))
_BLOB_B = (slice(3, 13), slice(14, 22))

#: Centres of those blobs as ``(x, y)`` seeds, and a background point between them.
_SEED_A = (5, 7)
_SEED_B = (17, 7)
_SEED_BETWEEN = (12, 7)


def _as_color(gray):
    """Stack a grayscale image into the 3-channel BGR image the watershed floods."""
    return np.repeat(gray[:, :, np.newaxis], 3, axis=2)


def _separated_blobs():
    """A 16x24 field holding two bright 10x8 blobs with four background columns between.

    Returns the ``(image, gray, mask)`` triple, so the same fixture can be fed
    to :func:`watershed`, :func:`region_growing` and :func:`segment`.
    """
    mask = np.zeros((16, 24), dtype=np.uint8)
    mask[_BLOB_A] = 1
    mask[_BLOB_B] = 1
    gray = np.where(mask == 1, 220, 20).astype(np.uint8)
    return _as_color(gray), gray, mask


def _blob_interior(blob):
    """The blob eroded by one pixel: the pixels a basin must own.

    ``cv2.watershed`` turns the outermost ring of a basin into ridge pixels
    where it abuts the background marker, so the interior is the part of the
    blob the flood is guaranteed to keep.
    """
    rows, cols = blob
    interior = np.zeros((16, 24), dtype=bool)
    interior[rows.start + 1 : rows.stop - 1, cols.start + 1 : cols.stop - 1] = True
    return interior


def _blob_mask(blob):
    """A boolean mask of one whole blob."""
    whole = np.zeros((16, 24), dtype=bool)
    whole[blob] = True
    return whole


def _touching_cells():
    """Two cell bodies inside one connected mask, parted by a bright membrane column.

    This is the configuration the watershed exists for: region growing cannot
    split the pair, because the two interiors are not separated by background.
    """
    gray = np.full((13, 17), 60, dtype=np.uint8)
    gray[:, 8] = 240
    mask = np.zeros((13, 17), dtype=np.uint8)
    mask[2:11, 2:15] = 1
    gray[mask == 0] = 0
    return _as_color(gray), gray, mask


def _uniform_field(shape=(9, 13)):
    """A featureless bright field that is foreground everywhere."""
    gray = np.full(shape, 130, dtype=np.uint8)
    return _as_color(gray), gray, np.ones(shape, dtype=np.uint8)


def _positive_labels(labels):
    """The distinct positive labels present, ascending."""
    return np.unique(labels[labels > 0]).tolist()


# ---------------------------------------------------------------------------
# Watershed: region geometry
# ---------------------------------------------------------------------------


def test_watershed_splits_two_separated_blobs_into_two_regions():
    """One seed per blob yields two regions, each covering its own blob and no other."""
    image, _, mask = _separated_blobs()

    labels = watershed(image, mask, [_SEED_A, _SEED_B])

    assert _positive_labels(labels) == [1, 2]
    for label, blob in ((1, _BLOB_A), (2, _BLOB_B)):
        region = labels == label
        assert region[_blob_interior(blob)].all()
        assert not region[~_blob_mask(blob)].any()
        assert np.count_nonzero(region) >= np.count_nonzero(_blob_mask(blob)) // 2


def test_watershed_labels_nothing_outside_the_foreground_mask():
    """Background stays 0 even when a seed is dropped right onto it."""
    image, _, mask = _separated_blobs()

    labels = watershed(image, mask, [_SEED_A, _SEED_BETWEEN, _SEED_B])

    assert not labels[mask == 0].any()
    assert np.array_equal(labels != 0, (labels != 0) & (mask == 1))


def test_watershed_result_is_int32():
    """The label map keeps the int32 dtype shared with region growing."""
    image, _, mask = _separated_blobs()

    labels = watershed(image, mask, [_SEED_A, _SEED_B])

    assert labels.dtype == np.int32
    assert labels.shape == mask.shape


def test_watershed_does_not_mutate_its_inputs():
    """``cv2.watershed`` writes into a private marker array, never into the arguments."""
    image, _, mask = _separated_blobs()
    image_before = image.copy()
    mask_before = mask.copy()

    watershed(image, mask, [_SEED_A, _SEED_B])

    assert np.array_equal(image, image_before)
    assert np.array_equal(mask, mask_before)


# ---------------------------------------------------------------------------
# Watershed: ridge pixels
# ---------------------------------------------------------------------------


def test_watershed_ridge_pixels_become_zero_and_never_negative():
    """The -1 ``cv2.watershed`` writes where basins meet must not survive into the output.

    The membrane column sits inside the foreground mask, so a leaked -1 would
    show up as a negative label rather than as an unsegmented pixel.
    """
    image, _, mask = _touching_cells()

    labels = watershed(image, mask, [(5, 6), (11, 6)])

    assert labels.min() == 0
    assert not (labels < 0).any()
    membrane = labels[2:11, 8]
    assert np.array_equal(membrane, np.zeros(9, dtype=np.int32))
    assert mask[2:11, 8].all()  # the ridge really is inside the foreground


def test_watershed_separates_cells_that_region_growing_leaves_merged_at_the_membrane():
    """The two touching cells come back as two regions, one on each side of the membrane."""
    image, _, mask = _touching_cells()

    labels = watershed(image, mask, [(5, 6), (11, 6)])

    assert _positive_labels(labels) == [1, 2]
    assert set(np.unique(labels[3:10, 3:8]).tolist()) == {1}
    assert set(np.unique(labels[3:10, 9:14]).tolist()) == {2}


# ---------------------------------------------------------------------------
# Watershed: contiguous relabelling
# ---------------------------------------------------------------------------


def test_watershed_segments_seeds_sitting_on_the_image_border():
    """A seed on the border must still produce a region.

    ``cv2.watershed`` stamps the outermost row and column as ridge pixels before
    flooding, which silently destroyed every border seed and left the border
    permanently unlabelled. On the real images that discarded 9-13% of seeds —
    the edge-clipped cells — and flattered the score by removing them from the
    metric's denominator. ``watershed`` pads by one pixel to avoid it, so all
    three seeds below survive.
    """
    image, _, mask = _uniform_field()
    border_seed = (0, 4)

    labels = watershed(image, mask, [border_seed, (3, 4), (9, 4)])

    assert _positive_labels(labels) == [1, 2, 3]
    assert labels[border_seed[1], border_seed[0]] == 1
    assert labels[4, 3] == 2
    assert labels[4, 9] == 3


def test_watershed_relabels_after_a_seed_lands_on_background():
    """A seed on background produces no region, and the later seeds still number 1..N."""
    image, _, mask = _separated_blobs()

    labels = watershed(image, mask, [_SEED_A, _SEED_BETWEEN, _SEED_B])

    assert _positive_labels(labels) == [1, 2]
    assert labels[_SEED_A[1], _SEED_A[0]] == 1
    assert labels[_SEED_B[1], _SEED_B[0]] == 2  # would be 3 without relabelling
    assert labels[_SEED_BETWEEN[1], _SEED_BETWEEN[0]] == 0


def test_watershed_relabels_after_a_duplicate_seed_swallows_a_marker():
    """Two identical seeds share one marker, and the single region is still label 1."""
    image, _, mask = _separated_blobs()

    labels = watershed(image, mask, [_SEED_A, _SEED_A])

    assert _positive_labels(labels) == [1]
    assert labels[_SEED_A[1], _SEED_A[0]] == 1


def test_watershed_labels_are_contiguous_from_one():
    """Whatever survives, ``max`` equals the region count: no gaps anywhere."""
    image, _, mask = _separated_blobs()

    labels = watershed(image, mask, [_SEED_BETWEEN, _SEED_A, _SEED_BETWEEN, _SEED_B])

    present = _positive_labels(labels)
    assert present == list(range(1, len(present) + 1))
    assert int(labels.max()) == len(present)


# ---------------------------------------------------------------------------
# Watershed: seed order and determinism
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("seeds", "expected_a", "expected_b"),
    [
        ([_SEED_A, _SEED_B], 1, 2),
        ([_SEED_B, _SEED_A], 2, 1),
    ],
)
def test_watershed_label_follows_the_seed_index(seeds, expected_a, expected_b):
    """The label a blob receives tracks the position of its seed in the input sequence."""
    image, _, mask = _separated_blobs()

    labels = watershed(image, mask, seeds)

    assert labels[_SEED_A[1], _SEED_A[0]] == expected_a
    assert labels[_SEED_B[1], _SEED_B[0]] == expected_b


def test_watershed_is_deterministic_across_repeated_calls():
    """The same inputs give a bit-identical label map every time."""
    image, _, mask = _separated_blobs()
    seeds = [_SEED_B, _SEED_BETWEEN, _SEED_A]

    first = watershed(image, mask, seeds)
    second = watershed(image, mask, seeds)
    third = watershed(image, mask, list(seeds))

    assert np.array_equal(first, second)
    assert np.array_equal(first, third)


def test_watershed_empty_seed_list_returns_an_all_zero_int32_map():
    """No seeds means no regions, and the mask is not consulted at all."""
    image, _, mask = _separated_blobs()

    labels = watershed(image, mask, [])

    assert labels.shape == mask.shape
    assert labels.dtype == np.int32
    assert not labels.any()


# ---------------------------------------------------------------------------
# Watershed: rejecting bad input
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "seed",
    [(-1, 0), (0, -1), (13, 0), (0, 9)],
)
def test_watershed_rejects_an_out_of_bounds_seed(seed):
    """A seed outside the image bounds raises instead of wrapping around."""
    image, _, mask = _uniform_field()

    with pytest.raises(IndexError, match=r"lies outside the 13x9 image"):
        watershed(image, mask, [(4, 4), seed])


def test_watershed_rejects_a_mask_of_a_different_shape():
    """The image and the mask must describe the same grid."""
    image, _, _ = _uniform_field()
    mask = np.ones((5, 5), dtype=np.uint8)

    with pytest.raises(InvalidArrayError, match="image and foreground_mask must have the same"):
        watershed(image, mask, [(1, 1)])


def test_watershed_rejects_a_single_channel_image():
    """The watershed floods the colour micrograph, not its grayscale version."""
    _, gray, mask = _uniform_field()

    with pytest.raises(InvalidArrayError, match=r"image must have shape \(height, width, 3\)"):
        watershed(gray, mask, [(1, 1)])


def test_watershed_rejects_a_non_binary_mask():
    """A 0/255 mask is refused: the contract is strictly 0/1."""
    image, _, _ = _uniform_field()
    mask = np.full((9, 13), 255, dtype=np.uint8)

    with pytest.raises(InvalidArrayError, match="foreground_mask must contain only 0 and 1"):
        watershed(image, mask, [(1, 1)])


# ---------------------------------------------------------------------------
# segment(): dispatch
# ---------------------------------------------------------------------------


def test_segment_defaults_to_the_watershed():
    """With no config at all, ``segment`` reproduces ``watershed`` exactly."""
    image, gray, mask = _touching_cells()
    seeds = [(5, 6), (11, 6)]

    assert np.array_equal(segment(image, gray, mask, seeds), watershed(image, mask, seeds))


def test_segment_with_the_watershed_method_matches_watershed():
    """``method=WATERSHED`` forwards the colour image and returns the same map."""
    image, gray, mask = _separated_blobs()
    seeds = [_SEED_A, _SEED_BETWEEN, _SEED_B]
    config = SegmentationConfig(method=SegmentationMethod.WATERSHED)

    assert np.array_equal(segment(image, gray, mask, seeds, config), watershed(image, mask, seeds))


def test_segment_with_the_region_growing_method_matches_region_growing():
    """``method=REGION_GROWING`` forwards the grayscale image and the config."""
    image, gray, mask = _touching_cells()
    seeds = [(5, 6), (11, 6)]
    config = SegmentationConfig(method=SegmentationMethod.REGION_GROWING, intensity_threshold=30)

    result = segment(image, gray, mask, seeds, config)

    assert np.array_equal(result, region_growing(gray, mask, seeds, config))


def test_segment_dispatches_on_a_method_parsed_from_configuration():
    """The string a config file carries reaches the right branch once parsed."""
    image, gray, mask = _touching_cells()
    seeds = [(5, 6), (11, 6)]
    config = SegmentationConfig(method=parse_segmentation_method("region-growing"))

    assert np.array_equal(
        segment(image, gray, mask, seeds, config),
        region_growing(gray, mask, seeds, config),
    )


def test_the_two_methods_disagree_on_touching_cells():
    """Pins that the dispatch is observable: the branches cannot be swapped silently."""
    image, gray, mask = _touching_cells()
    seeds = [(5, 6), (11, 6)]

    grown = segment(
        image, gray, mask, seeds, SegmentationConfig(method=SegmentationMethod.REGION_GROWING)
    )
    flooded = segment(
        image, gray, mask, seeds, SegmentationConfig(method=SegmentationMethod.WATERSHED)
    )

    assert not np.array_equal(grown, flooded)
    # Region growing keeps the whole blob up to the membrane; the watershed
    # gives the membrane and the mask border back to the background.
    assert np.count_nonzero(grown) > np.count_nonzero(flooded)


@pytest.mark.parametrize("method", list(SegmentationMethod))
def test_segment_returns_an_int32_map_for_every_method(method):
    """Both branches honour the shared int32, contiguous-labels contract."""
    image, gray, mask = _separated_blobs()

    labels = segment(image, gray, mask, [_SEED_A, _SEED_B], SegmentationConfig(method=method))

    assert labels.dtype == np.int32
    assert _positive_labels(labels) == [1, 2]


# ---------------------------------------------------------------------------
# segment(): validation propagates from whichever algorithm was chosen
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", list(SegmentationMethod))
def test_segment_propagates_an_out_of_bounds_seed(method):
    """Both algorithms bounds-check their seeds, and ``segment`` does not swallow it."""
    image, gray, mask = _uniform_field()

    with pytest.raises(IndexError, match=r"Seed \(20, 1\) lies outside the 13x9 image"):
        segment(image, gray, mask, [(20, 1)], SegmentationConfig(method=method))


@pytest.mark.parametrize(
    ("method", "message"),
    [
        (SegmentationMethod.WATERSHED, "image and foreground_mask must have the same"),
        (SegmentationMethod.REGION_GROWING, "gray and foreground_mask must have the same"),
    ],
)
def test_segment_propagates_a_shape_mismatch(method, message):
    """A mask of the wrong size is reported against the array the method actually reads."""
    image, gray, _ = _uniform_field()
    mask = np.ones((4, 4), dtype=np.uint8)

    with pytest.raises(InvalidArrayError, match=message):
        segment(image, gray, mask, [(1, 1)], SegmentationConfig(method=method))


@pytest.mark.parametrize("method", list(SegmentationMethod))
def test_segment_propagates_a_non_binary_mask(method):
    """The 0/1 mask contract is enforced whichever algorithm runs."""
    image, gray, _ = _uniform_field()
    mask = np.full((9, 13), 2, dtype=np.uint8)

    with pytest.raises(InvalidArrayError, match="foreground_mask must contain only 0 and 1"):
        segment(image, gray, mask, [(1, 1)], SegmentationConfig(method=method))
