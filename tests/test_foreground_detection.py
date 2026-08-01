"""Unit tests for the foreground and detection stages.

Every fixture here is a hand-built synthetic image small enough that the
expected output can be worked out on paper, so the assertions are exact counts
and coordinates rather than tolerances. Nothing in this module touches ``data/``.
"""

from __future__ import annotations

import numpy as np
import pytest

from cellseg.arrays import InvalidArrayError
from cellseg.config import DetectionConfig, ForegroundConfig
from cellseg.dataset import to_grayscale
from cellseg.detection import (
    DetectionResult,
    compute_distance_transform,
    detect_boundaries,
    detect_cells,
)
from cellseg.foreground import compute_foreground_mask, compute_foreground_mask_from_color

# The blob occupies rows/columns 12..27 inclusive: a 16x16 = 256 pixel square.
BLOB_SLICE = (slice(12, 28), slice(12, 28))
BLOB_AREA = 16 * 16
# Opening with the 3x3 ellipse (a plus-shaped element) shaves the four corners
# off a solid square: erosion drops them and the following dilation, which only
# grows in the four cardinal directions, cannot put them back.
BLOB_AREA_AFTER_OPENING = BLOB_AREA - 4

# Geometry of the two-cell image used by the detection tests.
CELL_HEIGHT, CELL_WIDTH = 41, 63
CELL_ROWS = slice(10, 31)
CELL_COLUMNS = slice(10, 53)
BOUNDARY_COLUMN = 31
BACKGROUND_LEVEL = 20
CELL_LEVEL = 150
LEFT_CENTRE = (20, 20)
RIGHT_CENTRE = (42, 20)


def _bright_blob() -> np.ndarray:
    """Return a 40x40 black field carrying one white 16x16 square."""
    image = np.zeros((40, 40), dtype=np.uint8)
    image[BLOB_SLICE] = 255
    return image


def _blob_with_speckle() -> np.ndarray:
    """Return a 30x30 black field with a 12x12 block plus one lone bright pixel."""
    image = np.zeros((30, 30), dtype=np.uint8)
    image[8:20, 8:20] = 255
    image[25, 25] = 255
    return image


def _square_mask_image() -> tuple[np.ndarray, np.ndarray]:
    """Return a boundary-free 31x41 image and a 21x21 square foreground mask."""
    image = np.full((31, 41, 3), 100, dtype=np.uint8)
    mask = np.zeros((31, 41), dtype=np.uint8)
    mask[5:26, 10:31] = 1
    return image, mask


def _two_cell_image() -> tuple[np.ndarray, np.ndarray]:
    """Return a 41x63 image with two 21x21 cells split by a white boundary column.

    The foreground block spans rows 10..30 and columns 10..52. Column 31 is
    painted white, so removing it leaves a 21x21 square on either side whose
    centres are (x=20, y=20) and (x=42, y=20).
    """
    image = np.full((CELL_HEIGHT, CELL_WIDTH, 3), BACKGROUND_LEVEL, dtype=np.uint8)
    mask = np.zeros((CELL_HEIGHT, CELL_WIDTH), dtype=np.uint8)
    image[CELL_ROWS, CELL_COLUMNS] = CELL_LEVEL
    mask[CELL_ROWS, CELL_COLUMNS] = 1
    image[CELL_ROWS, BOUNDARY_COLUMN] = 255
    return image, mask


# ---------------------------------------------------------------------------
# foreground.compute_foreground_mask
# ---------------------------------------------------------------------------


def test_foreground_mask_is_uint8_and_strictly_binary():
    """The mask is uint8 and holds only the labels 0 and 1, never 0/255."""
    mask = compute_foreground_mask(_bright_blob())

    assert mask.dtype == np.uint8
    assert mask.shape == (40, 40)
    assert np.array_equal(np.unique(mask), np.array([0, 1], dtype=np.uint8))


def test_foreground_mask_without_morphology_recovers_the_square_exactly():
    """Blur plus Otsu alone reproduce the 16x16 blob pixel for pixel."""
    config = ForegroundConfig(open_iterations=0, close_iterations=0)

    mask = compute_foreground_mask(_bright_blob(), config)

    expected = np.zeros((40, 40), dtype=np.uint8)
    expected[BLOB_SLICE] = 1
    assert np.array_equal(mask, expected)
    assert int(mask.sum()) == BLOB_AREA


def test_foreground_mask_marks_the_blob_and_leaves_the_field_dark():
    """With default morphology the blob is kept minus its four opened corners."""
    mask = compute_foreground_mask(_bright_blob())

    assert int(mask.sum()) == BLOB_AREA_AFTER_OPENING
    # Everything outside the blob's bounding box stays background.
    outside = mask.copy()
    outside[BLOB_SLICE] = 0
    assert int(outside.sum()) == 0
    # The blob interior is solid foreground.
    assert mask[13:27, 13:27].min() == 1
    # Only the four corners of the square were dropped.
    corners = [(12, 12), (12, 27), (27, 12), (27, 27)]
    assert [int(mask[row, column]) for row, column in corners] == [0, 0, 0, 0]


def test_morphological_opening_removes_an_isolated_speckle():
    """One opening iteration deletes a lone bright pixel and only the block's corners."""
    image = _blob_with_speckle()
    without_opening = ForegroundConfig(
        blur_kernel_size=1,
        open_iterations=0,
        close_iterations=0,
    )
    with_opening = ForegroundConfig(
        blur_kernel_size=1,
        open_iterations=1,
        close_iterations=0,
    )

    unopened = compute_foreground_mask(image, without_opening)
    opened = compute_foreground_mask(image, with_opening)

    # 12x12 block plus the speckle survives when opening is switched off.
    assert int(unopened.sum()) == 12 * 12 + 1
    assert unopened[25, 25] == 1
    # Opening removes the speckle and the block's four corners, nothing else.
    assert opened[25, 25] == 0
    assert int(opened.sum()) == 12 * 12 - 4
    differences = {tuple(pair) for pair in np.argwhere(unopened != opened).tolist()}
    assert differences == {(8, 8), (8, 19), (19, 8), (19, 19), (25, 25)}


@pytest.mark.parametrize(
    "shape",
    [(8,), (8, 8, 3), (2, 8, 8, 3)],
    ids=["1-d", "3-d", "4-d"],
)
def test_foreground_mask_rejects_non_2d_input(shape):
    """Anything that is not an (H, W) array is refused before OpenCV sees it."""
    image = np.zeros(shape, dtype=np.uint8)

    with pytest.raises(InvalidArrayError, match="gray must be a 2-D array"):
        compute_foreground_mask(image)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.uint16, np.int32])
def test_foreground_mask_rejects_non_uint8_input(dtype):
    """Otsu thresholding is 8-bit only, so a wrong dtype fails with our own error.

    Without the dtype check this surfaces as an opaque cv2.error from inside
    OpenCV rather than an InvalidArrayError naming the offending parameter.
    """
    image = np.zeros((8, 8), dtype=dtype)

    with pytest.raises(InvalidArrayError, match="gray must have dtype uint8"):
        compute_foreground_mask(image)


# ---------------------------------------------------------------------------
# foreground.compute_foreground_mask_from_color
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "config",
    [
        None,
        ForegroundConfig(blur_kernel_size=1, open_iterations=0, close_iterations=0),
        ForegroundConfig(morph_kernel_size=5, open_iterations=2, close_iterations=2),
    ],
    ids=["default", "no-morphology", "heavy-morphology"],
)
def test_color_wrapper_agrees_with_the_grayscale_path(config):
    """The colour wrapper is exactly grayscale conversion followed by masking."""
    rng = np.random.default_rng(20240501)
    image = rng.integers(0, 256, size=(24, 30, 3), dtype=np.uint8)
    image[6:18, 8:22] = (200, 210, 220)

    from_color = compute_foreground_mask_from_color(image, config)
    from_gray = compute_foreground_mask(to_grayscale(image), config)

    assert np.array_equal(from_color, from_gray)
    # Guard against the comparison being trivially satisfied by an empty mask.
    assert 0 < int(from_color.sum()) < from_color.size


def test_color_wrapper_finds_a_bright_blob_on_a_dark_field():
    """A BGR blob yields the same 252-pixel mask as its grayscale twin."""
    image = np.full((40, 40, 3), (10, 20, 30), dtype=np.uint8)
    image[BLOB_SLICE] = (200, 210, 220)

    mask = compute_foreground_mask_from_color(image)

    assert mask.shape == (40, 40)
    assert int(mask.sum()) == BLOB_AREA_AFTER_OPENING
    assert mask[13:27, 13:27].min() == 1


# ---------------------------------------------------------------------------
# detection.detect_boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("level", "expected"),
    [(0, 0), (128, 0), (200, 0), (239, 0), (240, 1), (250, 1), (255, 1)],
    ids=["black", "mid-grey", "light-grey", "just-below", "lower-bound", "near-white", "white"],
)
def test_detect_boundaries_marks_near_white_pixels_only(level, expected):
    """Default config marks intensities 240..255 and leaves mid-grey alone."""
    image = np.full((3, 4, 3), level, dtype=np.uint8)

    mask = detect_boundaries(image)

    assert mask.dtype == np.uint8
    assert np.array_equal(mask, np.full((3, 4), expected, dtype=np.uint8))


@pytest.mark.parametrize(
    ("level", "expected"),
    [(99, 0), (100, 1), (128, 1), (150, 1), (151, 0), (255, 0)],
    ids=["below", "at-lower", "inside", "at-upper", "above", "white"],
)
def test_detect_boundaries_respects_the_configured_range(level, expected):
    """boundary_lower/boundary_upper are honoured and both bounds are inclusive."""
    config = DetectionConfig(boundary_lower=100, boundary_upper=150)
    image = np.full((2, 3, 3), level, dtype=np.uint8)

    mask = detect_boundaries(image, config)

    assert np.array_equal(mask, np.full((2, 3), expected, dtype=np.uint8))


def test_detect_boundaries_requires_every_channel_in_range():
    """A pixel with one dark channel is not a boundary even if the others are white."""
    image = np.zeros((1, 3, 3), dtype=np.uint8)
    image[0, 0] = (255, 255, 255)
    image[0, 1] = (255, 128, 255)
    image[0, 2] = (240, 240, 240)

    mask = detect_boundaries(image)

    assert mask.tolist() == [[1, 0, 1]]


def test_detect_boundaries_rejects_single_channel_input():
    """A 2-D grayscale array is not an acceptable colour image."""
    with pytest.raises(InvalidArrayError, match="image must have shape"):
        detect_boundaries(np.zeros((5, 7), dtype=np.uint8))


# ---------------------------------------------------------------------------
# detection.compute_distance_transform
# ---------------------------------------------------------------------------


def test_distance_transform_peaks_at_the_centre_of_a_solid_square():
    """A 21x21 square gives a single peak of exactly 11.0 at its centre pixel."""
    image, mask = _square_mask_image()

    distance = compute_distance_transform(image, mask)

    assert distance.dtype == np.float32
    assert distance.shape == (31, 41)
    assert distance[15, 20] == 11.0
    assert distance.max() == 11.0
    assert int((distance == 11.0).sum()) == 1
    # One step in from each edge of the square is a distance of exactly 1.
    assert distance[5, 20] == 1.0
    assert distance[6, 20] == 2.0
    assert distance[15, 10] == 1.0
    assert distance[15, 11] == 2.0
    # Background is zero everywhere.
    assert float(distance[mask == 0].max()) == 0.0


def test_distance_transform_excludes_boundary_pixels():
    """A white ridge is carved out of the foreground, splitting one basin into two."""
    image, mask = _square_mask_image()
    image[:, 20] = 255

    distance = compute_distance_transform(image, mask)

    # The ridge itself is excluded from the transform.
    assert float(distance[:, 20].max()) == 0.0
    # Each half is 21 rows by 10 columns, so the ridge line peaks at 5.0.
    assert distance.max() == 5.0
    peak_rows, peak_columns = np.nonzero(distance == 5.0)
    assert sorted(set(peak_columns.tolist())) == [14, 15, 25, 26]
    assert sorted(set(peak_rows.tolist())) == list(range(9, 22))
    assert peak_rows.size == 13 * 4


@pytest.mark.parametrize(
    ("image", "mask", "message"),
    [
        (
            np.zeros((5, 7), dtype=np.uint8),
            np.ones((5, 7), dtype=np.uint8),
            "image must have shape",
        ),
        (
            np.zeros((5, 7, 3), dtype=np.float32),
            np.ones((5, 7), dtype=np.uint8),
            "image must have dtype uint8",
        ),
        (
            np.full((5, 7, 3), 128, dtype=np.uint8),
            np.ones((5, 7, 1), dtype=np.uint8),
            "foreground_mask must be a 2-D array",
        ),
        (
            np.full((5, 7, 3), 128, dtype=np.uint8),
            np.full((5, 7), 2, dtype=np.uint8),
            "foreground_mask must contain only 0 and 1",
        ),
        (
            np.full((5, 7, 3), 128, dtype=np.uint8),
            np.ones((5, 8), dtype=np.uint8),
            "must have the same shape",
        ),
    ],
    ids=["gray-image", "float-image", "mask-3-d", "mask-values", "shape-mismatch"],
)
def test_distance_transform_rejects_invalid_arrays(image, mask, message):
    """Shape, dtype and value preconditions all raise InvalidArrayError."""
    with pytest.raises(InvalidArrayError, match=message):
        compute_distance_transform(image, mask)


# ---------------------------------------------------------------------------
# detection.detect_cells
# ---------------------------------------------------------------------------


def test_detect_cells_places_one_seed_in_each_square():
    """Two boundary-separated squares yield exactly one seed at each centre."""
    image, mask = _two_cell_image()

    result = detect_cells(image, mask)

    assert isinstance(result, DetectionResult)
    assert result.locations == (LEFT_CENTRE, RIGHT_CENTRE)
    assert len(result) == 2
    assert len(result) == len(result.locations)
    assert result.distance_transform.shape == (CELL_HEIGHT, CELL_WIDTH)
    assert result.distance_transform.dtype == np.float32
    peak = result.distance_transform.max()
    assert [float(result.distance_transform[y, x]) for x, y in result.locations] == [peak, peak]


def test_detect_cells_never_seeds_background_or_boundary():
    """Every seed sits on a foreground cell pixel, not on the field or the ridge."""
    image, mask = _two_cell_image()

    result = detect_cells(image, mask)

    for x, y in result.locations:
        assert mask[y, x] == 1
        assert image[y, x].tolist() == [CELL_LEVEL, CELL_LEVEL, CELL_LEVEL]
        assert x != BOUNDARY_COLUMN
    left_seeds = [(x, y) for x, y in result.locations if x < BOUNDARY_COLUMN]
    right_seeds = [(x, y) for x, y in result.locations if x > BOUNDARY_COLUMN]
    assert len(left_seeds) == 1
    assert len(right_seeds) == 1


def test_detect_cells_returns_locations_as_column_row():
    """Locations are (x, y); the image is non-square so a transposed result fails."""
    image, mask = _two_cell_image()
    height, width = mask.shape
    assert height == 41
    assert width == 63

    result = detect_cells(image, mask)

    xs = [x for x, _ in result.locations]
    ys = [y for _, y in result.locations]
    assert xs == [20, 42]
    assert ys == [20, 20]
    # x=42 is a legal column but not a legal row, so swapping the pair is fatal.
    assert max(xs) >= height
    assert all(0 <= x < width for x in xs)
    assert all(0 <= y < height for y in ys)
    with pytest.raises(IndexError):
        _ = mask[RIGHT_CENTRE[0], RIGHT_CENTRE[1]]
