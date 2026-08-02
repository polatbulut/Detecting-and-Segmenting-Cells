"""Unit tests for the foreground and detection stages.

Every fixture here is a hand-built synthetic image small enough that the
expected output can be worked out on paper, so the assertions are exact counts
and coordinates rather than tolerances. Nothing in this module touches ``data/``.

Stage 1 no longer stops at the Otsu threshold: it fills enclosed background
pockets and closes across broken membranes so whole cell bodies survive. Tests
that pin *threshold* behaviour therefore say so, by passing
``fill_holes=False, closing_kernel_size=0`` rather than leaning on the defaults,
and the ring fixtures below switch the two recovery passes on one at a time.

Stage 2 likewise thins its candidate peaks by greedy non-maximum suppression;
the island fixtures give it peaks at known positions with known strengths so the
suppression radius can be tested against an exact expected seed list.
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


def _noisy_two_block_image() -> np.ndarray:
    """Return a dark 48x60 BGR field with two bright blocks and per-channel noise.

    The channels differ, so a wrapper that skipped the BGR-to-gray conversion, or
    used different weights, would disagree with the grayscale path.
    """
    rng = np.random.default_rng(20240501)
    image = np.full((48, 60, 3), 30, dtype=np.uint8)
    image[10:26, 8:28] = (200, 210, 220)
    image[30:40, 36:52] = (190, 200, 215)
    jitter = rng.integers(-8, 9, size=image.shape)
    return np.clip(image.astype(np.int16) + jitter, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Ring fixtures: a bright annulus is the smallest thing that behaves like a real
# cell, whose membrane the threshold sees and whose body it does not.
# ---------------------------------------------------------------------------

RING_SIZE = 25
RING_CENTRE = 12
RING_INNER_RADIUS = 6.0
RING_OUTER_RADIUS = 9.0
# Three columns knocked out of the wall above the centre, which opens the
# interior to the background through a corridor three pixels wide.
RING_GAP_COLUMNS = slice(RING_CENTRE, RING_CENTRE + 3)
RING_GAP_WIDTH = 3

# The default closing kernel is 35 pixels wide, so the fixture that exercises the
# shipped defaults has to be comfortably larger than that.
BIG_RING_SIZE = 80
BIG_RING_CENTRE = 40
BIG_RING_INNER_RADIUS = 24.0
BIG_RING_OUTER_RADIUS = 30.0


def _annulus(size: int, centre: int, inner: float, outer: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the wall of an annulus and the solid disc it encloses, as 0/1 masks."""
    rows = np.arange(size).reshape(-1, 1)
    columns = np.arange(size).reshape(1, -1)
    radius = np.hypot(rows - centre, columns - centre)
    wall = ((radius >= inner) & (radius <= outer)).astype(np.uint8)
    disc = (radius <= outer).astype(np.uint8)
    return wall, disc


def _ring_masks() -> tuple[np.ndarray, np.ndarray]:
    """Return the small ring's wall and filled disc."""
    return _annulus(RING_SIZE, RING_CENTRE, RING_INNER_RADIUS, RING_OUTER_RADIUS)


def _ring_image(*, gapped: bool = False) -> np.ndarray:
    """Return the ring as a grayscale image, optionally with a broken wall."""
    wall, _ = _ring_masks()
    image = (wall * 255).astype(np.uint8)
    if gapped:
        image[: RING_CENTRE + 1, RING_GAP_COLUMNS] = 0
    return image


def _ring_config(*, fill_holes: bool, closing_kernel_size: int) -> ForegroundConfig:
    """Return a blur-free, morphology-free config with the named recovery passes.

    Blur and the small opening/closing are switched off so the mask is exactly
    the thresholded ring plus whatever the recovery passes add.
    """
    return ForegroundConfig(
        blur_kernel_size=1,
        open_iterations=0,
        close_iterations=0,
        fill_holes=fill_holes,
        closing_kernel_size=closing_kernel_size,
    )


# ---------------------------------------------------------------------------
# Island fixtures for peak suppression: each square island of side ``s`` is one
# basin of the distance transform, peaking at (s + 1) // 2 on its centre pixel,
# so peak positions and strengths are chosen rather than discovered.
# ---------------------------------------------------------------------------

ISLAND_LEVEL = 100

# One 7x7 island (peak 4.0) and one 5x5 island (peak 3.0), PAIR_SEPARATION
# columns apart on the same row.
PAIR_SHAPE = (24, 36)
PAIR_SEPARATION = 12
PAIR_ISLANDS = ((11, 10, 7), (11, 10 + PAIR_SEPARATION, 5))
STRONGER_PEAK = (10, 11)
WEAKER_PEAK = (10 + PAIR_SEPARATION, 11)

# Three islands: the brightest peak, an axis-aligned neighbour NEIGHBOUR_STEP
# pixels to its right, and a diagonal neighbour the same number of pixels right
# *and* down. The two neighbours are the same Chebyshev distance from the
# brightest peak but the diagonal one is sqrt(2) times further in Euclidean
# distance, which is what tells the two metrics apart.
TRIPLE_SHAPE = (34, 34)
NEIGHBOUR_STEP = 10
TRIPLE_ISLANDS = (
    (11, 11, 7),
    (11, 11 + NEIGHBOUR_STEP, 5),
    (11 + NEIGHBOUR_STEP, 11 + NEIGHBOUR_STEP, 3),
)
BRIGHTEST_PEAK = (11, 11)
AXIS_NEIGHBOUR = (11 + NEIGHBOUR_STEP, 11)
DIAGONAL_NEIGHBOUR = (11 + NEIGHBOUR_STEP, 11 + NEIGHBOUR_STEP)

# Three islands whose strength order is the exact reverse of their row-major
# order, so the two orderings cannot be confused for one another.
ORDER_SHAPE = (30, 30)
ORDER_ISLANDS = ((8, 8, 3), (8, 20, 5), (20, 20, 7))
ORDER_ROW_MAJOR = ((8, 8), (20, 8), (20, 20))
ORDER_BY_STRENGTH = ((20, 20), (20, 8), (8, 8))

# Four identical islands: every peak ties, so the ordering is decided entirely
# by the tie-break.
TIE_SHAPE = (30, 30)
TIE_ISLANDS = tuple((row, column, 5) for row in (8, 20) for column in (8, 20))
TIE_ROW_MAJOR = ((8, 8), (20, 8), (8, 20), (20, 20))


def _island_scene(shape, islands) -> tuple[np.ndarray, np.ndarray]:
    """Return a boundary-free grey image and a mask holding the given islands.

    Args:
        shape: ``(height, width)`` of the scene.
        islands: ``(row, column, side)`` triples; ``side`` must be odd so the
            island has a single centre pixel.
    """
    image = np.full((*shape, 3), ISLAND_LEVEL, dtype=np.uint8)
    mask = np.zeros(shape, dtype=np.uint8)
    for row, column, side in islands:
        half = side // 2
        mask[row - half : row + half + 1, column - half : column + half + 1] = 1
    return image, mask


def _peak_config(min_separation: int) -> DetectionConfig:
    """Return a config that reports raw peaks, thinned only by ``min_separation``.

    Smoothing and the minimum distance value are disabled so the peaks are
    exactly the island centres and their values are exactly the island radii.
    """
    return DetectionConfig(
        smoothing_kernel_size=1,
        neighborhood_size=3,
        min_distance_value=0.0,
        min_separation=min_separation,
    )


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
    """Blur plus Otsu alone reproduce the 16x16 blob pixel for pixel.

    Every pass after the threshold is switched off, including the body-recovery
    ones, so this pins the thresholding step on its own.
    """
    config = ForegroundConfig(
        open_iterations=0,
        close_iterations=0,
        fill_holes=False,
        closing_kernel_size=0,
    )

    mask = compute_foreground_mask(_bright_blob(), config)

    expected = np.zeros((40, 40), dtype=np.uint8)
    expected[BLOB_SLICE] = 1
    assert np.array_equal(mask, expected)
    assert int(mask.sum()) == BLOB_AREA


def test_foreground_mask_marks_the_blob_and_leaves_the_field_dark():
    """With the small morphology only, the blob is kept minus its four opened corners."""
    config = ForegroundConfig(fill_holes=False, closing_kernel_size=0)

    mask = compute_foreground_mask(_bright_blob(), config)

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
    """One opening iteration deletes a lone bright pixel and only the block's corners.

    Body recovery is off in both configs, so the only difference between the two
    masks is the opening pass under test.
    """
    image = _blob_with_speckle()
    without_opening = ForegroundConfig(
        blur_kernel_size=1,
        open_iterations=0,
        close_iterations=0,
        fill_holes=False,
        closing_kernel_size=0,
    )
    with_opening = ForegroundConfig(
        blur_kernel_size=1,
        open_iterations=1,
        close_iterations=0,
        fill_holes=False,
        closing_kernel_size=0,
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
# foreground body recovery: fill_holes
# ---------------------------------------------------------------------------


def test_fill_holes_turns_a_hollow_membrane_ring_into_a_solid_body():
    """A bright ring thresholds to its wall alone; filling recovers the whole body.

    This is the insight behind the stage-1 rewrite. The ground truth annotates
    cell *bodies* while Otsu can only see the membranes that outline them, so
    without this pass recall is capped at the membrane area no matter how the
    threshold is tuned.
    """
    wall, disc = _ring_masks()
    image = _ring_image()

    hollow = compute_foreground_mask(image, _ring_config(fill_holes=False, closing_kernel_size=0))
    solid = compute_foreground_mask(image, _ring_config(fill_holes=True, closing_kernel_size=0))

    # The fixture is a real ring: a wall strictly inside the disc it encloses.
    assert 0 < int(wall.sum()) < int(disc.sum())
    # Without filling the mask is the membrane and nothing else.
    assert np.array_equal(hollow, wall)
    assert hollow[RING_CENTRE, RING_CENTRE] == 0
    # With it the mask is the whole disc: it gains the interior and not one
    # pixel beyond the outer edge of the wall.
    assert np.array_equal(solid, disc)
    assert solid[RING_CENTRE, RING_CENTRE] == 1
    assert int(solid.sum()) - int(hollow.sum()) == int(disc.sum()) - int(wall.sum())


def test_fill_holes_leaves_a_ring_broken_by_the_image_border_hollow():
    """A pocket reachable from the border is background, not an unfilled cell.

    Cells clipped by the edge of the frame must not be flooded outwards, which
    is why the fill is defined by border reachability rather than by connected
    components of the background.
    """
    wall, _ = _ring_masks()
    clipped_wall = wall.copy()
    clipped_wall[: RING_CENTRE - 4] = 0
    image = (clipped_wall * 255).astype(np.uint8)

    mask = compute_foreground_mask(image, _ring_config(fill_holes=True, closing_kernel_size=0))

    assert np.array_equal(mask, clipped_wall)
    assert mask[RING_CENTRE, RING_CENTRE] == 0


def test_shipped_defaults_recover_a_body_the_membrane_only_config_leaves_hollow():
    """The defaults solidify a ring that the original settings report as an outline."""
    wall, disc = _annulus(
        BIG_RING_SIZE,
        BIG_RING_CENTRE,
        BIG_RING_INNER_RADIUS,
        BIG_RING_OUTER_RADIUS,
    )
    image = (wall * 255).astype(np.uint8)
    interior = (disc - wall).astype(bool)

    recovered = compute_foreground_mask(image)
    membrane_only = compute_foreground_mask(
        image,
        ForegroundConfig(fill_holes=False, closing_kernel_size=0),
    )

    assert int(recovered[interior].min()) == 1
    assert int(membrane_only[interior].max()) == 0
    assert int(recovered.sum()) > int(membrane_only.sum())
    # The recovered body is still a body: the far corners stay background.
    corners = [(0, 0), (0, BIG_RING_SIZE - 1), (BIG_RING_SIZE - 1, 0)]
    assert [int(recovered[row, column]) for row, column in corners] == [0, 0, 0]


# ---------------------------------------------------------------------------
# foreground body recovery: closing_kernel_size
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("closing_kernel_size", "expected"),
    [(0, 0), (RING_GAP_WIDTH, 0), (5, 1), (7, 1)],
    ids=["disabled", "narrower-than-the-gap", "wide-enough", "wider"],
)
def test_closing_bridges_a_broken_membrane_so_the_fill_can_reach_the_body(
    closing_kernel_size,
    expected,
):
    """Filling alone cannot solidify a cell whose wall is broken; closing seals it first.

    The interior of a gapped ring is reachable from the border, so the fill
    leaves it alone. A closing kernel wider than the gap bridges the wall, and
    the repeat fill then solidifies the cell.
    """
    wall, disc = _ring_masks()
    interior = (disc - wall).astype(bool)
    image = _ring_image(gapped=True)
    config = _ring_config(fill_holes=True, closing_kernel_size=closing_kernel_size)

    mask = compute_foreground_mask(image, config)

    assert int(mask[interior].min()) == expected
    assert int(mask[interior].max()) == expected


def test_closing_kernel_size_zero_leaves_the_gapped_ring_exactly_as_thresholded():
    """Disabling the pass is a no-op, not merely a smaller kernel."""
    image = _ring_image(gapped=True)
    thresholded = compute_foreground_mask(
        image,
        _ring_config(fill_holes=False, closing_kernel_size=0),
    )

    filled = compute_foreground_mask(image, _ring_config(fill_holes=True, closing_kernel_size=0))
    bridged = compute_foreground_mask(image, _ring_config(fill_holes=True, closing_kernel_size=7))

    # The gapped wall has nothing enclosed to fill, so both disabled passes are
    # no-ops and only the bridging kernel changes the mask.
    assert np.array_equal(filled, thresholded)
    assert not np.array_equal(bridged, thresholded)
    assert int(bridged.sum()) > int(thresholded.sum())


@pytest.mark.parametrize("closing_kernel_size", [2, 4, 34, 36])
def test_even_closing_kernel_size_is_rejected(closing_kernel_size):
    """OpenCV structuring elements need a centre pixel, so even sizes fail early."""
    with pytest.raises(ValueError, match="closing_kernel_size must be a positive odd integer"):
        ForegroundConfig(closing_kernel_size=closing_kernel_size)


# ---------------------------------------------------------------------------
# foreground.compute_foreground_mask_from_color
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "config",
    [
        None,
        ForegroundConfig(blur_kernel_size=1, open_iterations=0, close_iterations=0),
        ForegroundConfig(morph_kernel_size=5, open_iterations=2, close_iterations=2),
        ForegroundConfig(
            blur_kernel_size=1,
            open_iterations=0,
            close_iterations=0,
            fill_holes=False,
            closing_kernel_size=0,
        ),
    ],
    ids=["default", "no-morphology", "heavy-morphology", "membrane-only"],
)
def test_color_wrapper_agrees_with_the_grayscale_path(config):
    """The colour wrapper is exactly grayscale conversion followed by masking."""
    image = _noisy_two_block_image()

    from_color = compute_foreground_mask_from_color(image, config)
    from_gray = compute_foreground_mask(to_grayscale(image), config)

    assert np.array_equal(from_color, from_gray)
    # Guard against the comparison being trivially satisfied by an empty or a
    # saturated mask.
    assert 0 < int(from_color.sum()) < from_color.size


def test_color_wrapper_finds_a_bright_blob_on_a_dark_field():
    """A BGR blob yields the same 252-pixel mask as its grayscale twin."""
    config = ForegroundConfig(fill_holes=False, closing_kernel_size=0)
    image = np.full((40, 40, 3), (10, 20, 30), dtype=np.uint8)
    image[BLOB_SLICE] = (200, 210, 220)

    mask = compute_foreground_mask_from_color(image, config)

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


# ---------------------------------------------------------------------------
# detection.detect_cells: min-separation suppression
# ---------------------------------------------------------------------------


def test_island_peaks_have_the_strengths_the_suppression_tests_assume():
    """The 7x7 island outranks the 5x5 one, and the peaks are PAIR_SEPARATION apart."""
    image, mask = _island_scene(PAIR_SHAPE, PAIR_ISLANDS)

    distance = detect_cells(image, mask, _peak_config(0)).distance_transform

    stronger = float(distance[STRONGER_PEAK[1], STRONGER_PEAK[0]])
    weaker = float(distance[WEAKER_PEAK[1], WEAKER_PEAK[0]])
    assert (stronger, weaker) == (4.0, 3.0)
    assert WEAKER_PEAK[0] - STRONGER_PEAK[0] == PAIR_SEPARATION
    assert WEAKER_PEAK[1] == STRONGER_PEAK[1]


@pytest.mark.parametrize(
    ("min_separation", "expected"),
    [
        (0, (STRONGER_PEAK, WEAKER_PEAK)),
        (1, (STRONGER_PEAK, WEAKER_PEAK)),
        (PAIR_SEPARATION - 1, (STRONGER_PEAK, WEAKER_PEAK)),
        (PAIR_SEPARATION, (STRONGER_PEAK,)),
        (PAIR_SEPARATION + 1, (STRONGER_PEAK,)),
        (3 * PAIR_SEPARATION, (STRONGER_PEAK,)),
    ],
    ids=["disabled", "tiny", "just-below", "at-the-radius", "just-above", "far-above"],
)
def test_min_separation_keeps_both_peaks_only_while_it_is_below_their_distance(
    min_separation,
    expected,
):
    """Two peaks N apart both survive below N; above it only the stronger one does.

    The radius is inclusive, so a separation equal to N already suppresses the
    weaker peak.
    """
    image, mask = _island_scene(PAIR_SHAPE, PAIR_ISLANDS)

    result = detect_cells(image, mask, _peak_config(min_separation))

    assert result.locations == expected


@pytest.mark.parametrize(
    ("min_separation", "expected"),
    [
        (NEIGHBOUR_STEP - 1, (BRIGHTEST_PEAK, AXIS_NEIGHBOUR, DIAGONAL_NEIGHBOUR)),
        (NEIGHBOUR_STEP, (BRIGHTEST_PEAK, DIAGONAL_NEIGHBOUR)),
        (NEIGHBOUR_STEP + 4, (BRIGHTEST_PEAK, DIAGONAL_NEIGHBOUR)),
        (NEIGHBOUR_STEP + 5, (BRIGHTEST_PEAK,)),
    ],
    ids=["below-both", "between", "just-below-the-diagonal", "above-both"],
)
def test_min_separation_measures_euclidean_distance_not_chebyshev(min_separation, expected):
    """A diagonal neighbour is sqrt(2) times further away than an axis-aligned one.

    Both neighbours sit NEIGHBOUR_STEP rows or columns from the brightest peak,
    so under Chebyshev distance they would be suppressed together. Euclidean
    distance puts the diagonal one at ~14.14 pixels, so it survives radii that
    remove the axis-aligned one and dies only once the radius passes 14.
    """
    image, mask = _island_scene(TRIPLE_SHAPE, TRIPLE_ISLANDS)

    result = detect_cells(image, mask, _peak_config(min_separation))

    assert result.locations == expected


def test_min_separation_of_ten_keeps_the_diagonal_neighbour_and_drops_the_axis_one():
    """Spelled out: same Chebyshev distance, different fate."""
    image, mask = _island_scene(TRIPLE_SHAPE, TRIPLE_ISLANDS)

    result = detect_cells(image, mask, _peak_config(NEIGHBOUR_STEP))

    assert AXIS_NEIGHBOUR not in result.locations
    assert DIAGONAL_NEIGHBOUR in result.locations
    # Both candidates are exactly NEIGHBOUR_STEP away in the Chebyshev metric.
    for neighbour in (AXIS_NEIGHBOUR, DIAGONAL_NEIGHBOUR):
        offsets = (abs(neighbour[0] - BRIGHTEST_PEAK[0]), abs(neighbour[1] - BRIGHTEST_PEAK[1]))
        assert max(offsets) == NEIGHBOUR_STEP


def test_min_separation_zero_returns_every_candidate_unsuppressed():
    """Suppression off returns the raw local maxima, in row-major order."""
    image, mask = _island_scene(ORDER_SHAPE, ORDER_ISLANDS)

    unsuppressed = detect_cells(image, mask, _peak_config(0))
    harmless = detect_cells(image, mask, _peak_config(1))

    assert unsuppressed.locations == ORDER_ROW_MAJOR
    # A radius too small to suppress anything keeps the same candidates, so the
    # zero case really is the full set and not an accident of ordering.
    assert set(harmless.locations) == set(ORDER_ROW_MAJOR)
    # Suppression reports strongest first; without it the order is row-major,
    # and this fixture makes those two orders exact opposites.
    assert harmless.locations == ORDER_BY_STRENGTH
    assert ORDER_BY_STRENGTH != ORDER_ROW_MAJOR


def test_detect_cells_is_deterministic_across_repeated_calls():
    """Identical input gives an identical ordered seed list every time.

    Every peak in this fixture ties, which is the case a non-stable sort would
    reorder run to run.
    """
    image, mask = _island_scene(TIE_SHAPE, TIE_ISLANDS)

    runs = [detect_cells(image, mask, _peak_config(3)).locations for _ in range(5)]

    assert all(run == runs[0] for run in runs)
    assert runs[0] == TIE_ROW_MAJOR
    # The peaks really are tied, so the order above comes from the tie-break.
    distance = detect_cells(image, mask, _peak_config(3)).distance_transform
    values = {float(distance[y, x]) for x, y in runs[0]}
    assert values == {3.0}


def test_default_config_suppresses_peaks_closer_than_fifteen_pixels():
    """The shipped radius thins a square of four tied peaks down to two."""
    assert DetectionConfig().min_separation == 15
    image, mask = _island_scene(TIE_SHAPE, TIE_ISLANDS)
    config = DetectionConfig(
        smoothing_kernel_size=1,
        neighborhood_size=3,
        min_distance_value=0.0,
    )

    result = detect_cells(image, mask, config)

    # The four peaks sit on a 12-pixel square. Both neighbours of the
    # first-ranked peak are inside the default radius and go; the opposite
    # corner is 12 * sqrt(2) ~ 17.0 pixels away and survives.
    assert result.locations == (TIE_ROW_MAJOR[0], TIE_ROW_MAJOR[-1])
    assert len(detect_cells(image, mask, _peak_config(0))) == len(TIE_ISLANDS)
