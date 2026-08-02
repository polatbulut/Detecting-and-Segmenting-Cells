"""Tests for :mod:`cellseg.dataset`.

Everything here runs against small synthetic files written into ``tmp_path``;
nothing touches the real ``data/`` directory, so the suite stays fast and does
not silently depend on the shipped micrographs.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import cv2
import numpy as np
import pytest

from cellseg.arrays import InvalidArrayError
from cellseg.dataset import (
    DatasetError,
    Sample,
    discover_samples,
    load_binary_mask,
    load_image,
    load_label_map,
    to_grayscale,
    to_rgb,
)
from cellseg.export import ExportFormat, save_label_map

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

MASK_ROWS = [[0, 1], [1, 0]]
CELLS_ROWS = [[0, 1], [2, 0]]


def write_grid(path: Path, rows: list[list[int]]) -> None:
    """Write ``rows`` as a whitespace-delimited integer text file."""
    path.write_text("\n".join(" ".join(str(value) for value in row) for row in rows) + "\n")


def write_image(path: Path, image: NDArray[np.uint8]) -> None:
    """Encode ``image`` to ``path``, failing loudly if OpenCV refuses."""
    assert cv2.imwrite(str(path), image), f"OpenCV could not write {path}"


def make_sample(
    directory: Path,
    name: str,
    suffix: str = ".png",
    *,
    with_mask: bool = True,
    with_cells: bool = True,
) -> None:
    """Create one image plus (optionally) its two ground-truth files."""
    write_image(directory / f"{name}{suffix}", np.full((2, 2, 3), 7, dtype=np.uint8))
    if with_mask:
        write_grid(directory / f"{name}_gold_mask.txt", MASK_ROWS)
    if with_cells:
        write_grid(directory / f"{name}_gold_cells.txt", CELLS_ROWS)


# --------------------------------------------------------------------------- #
# discover_samples
# --------------------------------------------------------------------------- #


def test_discover_samples_orders_numbers_naturally(tmp_path: Path) -> None:
    """Pins natural ordering: im2 must precede im10, unlike plain string sort."""
    for name in ("im10", "im2", "im1"):
        make_sample(tmp_path, name)

    samples = discover_samples(tmp_path)

    assert [sample.name for sample in samples] == ["im1", "im2", "im10"]


def test_discover_samples_returns_populated_sample_records(tmp_path: Path) -> None:
    """Pins that each Sample carries the exact image and annotation paths."""
    make_sample(tmp_path, "im1")

    (sample,) = discover_samples(tmp_path)

    assert sample == Sample(
        name="im1",
        image_path=tmp_path / "im1.png",
        gold_mask_path=tmp_path / "im1_gold_mask.txt",
        gold_cells_path=tmp_path / "im1_gold_cells.txt",
    )
    assert sample.image_path.is_file()


def test_sample_is_immutable(tmp_path: Path) -> None:
    """Pins that Sample is a frozen dataclass, so discovery results cannot drift."""
    make_sample(tmp_path, "im1")
    (sample,) = discover_samples(tmp_path)

    with pytest.raises(dataclasses.FrozenInstanceError):
        sample.name = "other"  # type: ignore[misc]


def test_discover_samples_missing_directory_raises(tmp_path: Path) -> None:
    """Pins the loud failure when the data directory does not exist at all."""
    missing = tmp_path / "nope"

    with pytest.raises(DatasetError, match="does not exist"):
        discover_samples(missing)


def test_discover_samples_rejects_a_file_as_data_dir(tmp_path: Path) -> None:
    """Pins that a plain file is not accepted where a directory is required."""
    not_a_dir = tmp_path / "im1.png"
    write_image(not_a_dir, np.zeros((2, 2, 3), dtype=np.uint8))

    with pytest.raises(DatasetError, match="does not exist"):
        discover_samples(not_a_dir)


def test_discover_samples_empty_directory_raises(tmp_path: Path) -> None:
    """Pins that an empty directory is an error rather than an empty result."""
    with pytest.raises(DatasetError, match="No annotated images found"):
        discover_samples(tmp_path)


def test_discover_samples_ignores_non_image_files(tmp_path: Path) -> None:
    """Pins that stray non-image files are skipped, not mistaken for samples."""
    write_grid(tmp_path / "im1_gold_mask.txt", MASK_ROWS)
    write_grid(tmp_path / "im1_gold_cells.txt", CELLS_ROWS)
    (tmp_path / "README.md").write_text("notes\n")
    (tmp_path / "subdir").mkdir()

    with pytest.raises(DatasetError, match="No annotated images found"):
        discover_samples(tmp_path)


@pytest.mark.parametrize(
    "suffix",
    [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".JPG", ".PNG", ".TIFF"],
)
def test_discover_samples_accepts_every_image_suffix(tmp_path: Path, suffix: str) -> None:
    """Pins the recognised extensions, including upper-case spellings."""
    make_sample(tmp_path, "im1", suffix)

    (sample,) = discover_samples(tmp_path)

    assert sample.name == "im1"
    assert sample.image_path == tmp_path / f"im1{suffix}"


@pytest.mark.parametrize(
    ("omitted", "expected_missing"),
    [
        ("mask", "im1_gold_mask.txt"),
        ("cells", "im1_gold_cells.txt"),
    ],
)
def test_discover_samples_missing_one_gold_file_raises(
    tmp_path: Path,
    omitted: str,
    expected_missing: str,
) -> None:
    """Pins that a half-annotated image fails loudly and names the missing file."""
    make_sample(
        tmp_path,
        "im1",
        with_mask=omitted != "mask",
        with_cells=omitted != "cells",
    )

    with pytest.raises(DatasetError, match="missing ground truth file") as excinfo:
        discover_samples(tmp_path)

    message = str(excinfo.value)
    assert "im1.png" in message
    assert expected_missing in message


def test_discover_samples_missing_both_gold_files_lists_both(tmp_path: Path) -> None:
    """Pins that both missing annotation files are named in one error message."""
    make_sample(tmp_path, "im1", with_mask=False, with_cells=False)

    with pytest.raises(DatasetError, match="missing ground truth file") as excinfo:
        discover_samples(tmp_path)

    assert "im1_gold_mask.txt, im1_gold_cells.txt" in str(excinfo.value)


def test_discover_samples_names_filter_selects_requested_subset(tmp_path: Path) -> None:
    """Pins that names= keeps exactly the requested samples, in the requested order."""
    for name in ("im1", "im2", "im10"):
        make_sample(tmp_path, name)

    samples = discover_samples(tmp_path, names=("im10", "im1"))

    assert [sample.name for sample in samples] == ["im10", "im1"]
    assert samples[0].image_path == tmp_path / "im10.png"


def test_discover_samples_empty_names_tuple_selects_nothing(tmp_path: Path) -> None:
    """Pins that an empty names= tuple is honoured rather than treated as None."""
    make_sample(tmp_path, "im1")

    assert discover_samples(tmp_path, names=()) == []


def test_discover_samples_unknown_name_raises(tmp_path: Path) -> None:
    """Pins that requesting an absent sample fails and lists what is available."""
    for name in ("im1", "im2"):
        make_sample(tmp_path, name)

    with pytest.raises(DatasetError, match="Unknown sample") as excinfo:
        discover_samples(tmp_path, names=("im1", "im9"))

    message = str(excinfo.value)
    assert "im9" in message
    assert "Available: im1, im2" in message


def test_dataset_error_is_a_runtime_error() -> None:
    """Pins DatasetError's base class, which callers catch broadly."""
    assert issubclass(DatasetError, RuntimeError)


# --------------------------------------------------------------------------- #
# load_label_map
# --------------------------------------------------------------------------- #


def test_load_label_map_round_trips_labels_above_255(tmp_path: Path) -> None:
    """Regression: labels >255 must survive exactly (the old uint8 read wrapped them)."""
    path = tmp_path / "cells.txt"
    write_grid(path, [[0, 300, 509], [1024, 65535, 2]])

    labels = load_label_map(path)

    expected = np.array([[0, 300, 509], [1024, 65535, 2]], dtype=np.int32)
    assert np.array_equal(labels, expected)
    # The uint8 bug would have produced 300 % 256 == 44 and 509 % 256 == 253.
    assert labels[0, 1] == 300
    assert labels[0, 2] == 509
    assert int(labels.max()) == 65535


def test_load_label_map_uses_int32(tmp_path: Path) -> None:
    """Pins the int32 dtype contract that keeps large cell IDs representable."""
    path = tmp_path / "cells.txt"
    write_grid(path, [[0, 1], [2, 3]])

    labels = load_label_map(path)

    assert labels.dtype == np.int32
    assert labels.shape == (2, 2)


def test_load_label_map_promotes_a_single_row_to_2d(tmp_path: Path) -> None:
    """Pins that a one-row annotation file still loads with shape (1, N)."""
    path = tmp_path / "cells.txt"
    write_grid(path, [[4, 5, 6]])

    labels = load_label_map(path)

    assert labels.shape == (1, 3)
    assert labels.tolist() == [[4, 5, 6]]


def test_load_label_map_missing_file_raises(tmp_path: Path) -> None:
    """Pins the DatasetError for an annotation file that is not on disk."""
    with pytest.raises(DatasetError, match="does not exist"):
        load_label_map(tmp_path / "absent.txt")


def test_load_label_map_negative_labels_raise(tmp_path: Path) -> None:
    """Pins rejection of negative labels, which have no meaning as cell IDs."""
    path = tmp_path / "cells.txt"
    write_grid(path, [[0, 1], [-1, 2]])

    with pytest.raises(DatasetError, match="contains negative labels"):
        load_label_map(path)


@pytest.mark.parametrize(
    "content",
    [
        "a b\nc d\n",
        "0 1\n2 nan\n",
        "1.5 2\n3 4\n",
        "1 2 3\n4 5\n",
    ],
    ids=["letters", "nan", "floats", "ragged"],
)
def test_load_label_map_unparsable_content_raises(tmp_path: Path, content: str) -> None:
    """Pins that non-integer or ragged annotation text becomes a DatasetError."""
    path = tmp_path / "cells.txt"
    path.write_text(content)

    with pytest.raises(DatasetError, match="Could not parse integer label map"):
        load_label_map(path)


# --------------------------------------------------------------------------- #
# load_binary_mask
# --------------------------------------------------------------------------- #


def test_load_binary_mask_normalises_255_to_1(tmp_path: Path) -> None:
    """Pins that a 0/255 mask on disk loads as strictly 0/1 uint8."""
    path = tmp_path / "mask.txt"
    write_grid(path, [[0, 255, 0], [255, 255, 0]])

    mask = load_binary_mask(path)

    assert np.array_equal(mask, np.array([[0, 1, 0], [1, 1, 0]], dtype=np.uint8))
    assert mask.dtype == np.uint8
    assert sorted(np.unique(mask).tolist()) == [0, 1]
    assert int(mask.sum()) == 3


def test_load_binary_mask_keeps_a_01_mask_unchanged(tmp_path: Path) -> None:
    """Pins that a mask already stored as 0/1 round-trips unmodified."""
    path = tmp_path / "mask.txt"
    write_grid(path, MASK_ROWS)

    mask = load_binary_mask(path)

    assert mask.tolist() == MASK_ROWS
    assert mask.dtype == np.uint8


def test_load_binary_mask_treats_any_nonzero_as_foreground(tmp_path: Path) -> None:
    """Pins that a label map doubles as a mask: every positive ID becomes 1."""
    path = tmp_path / "mask.txt"
    write_grid(path, [[0, 7], [300, 1]])

    mask = load_binary_mask(path)

    assert mask.tolist() == [[0, 1], [1, 1]]


def test_load_binary_mask_missing_file_raises(tmp_path: Path) -> None:
    """Pins that a missing mask file surfaces as DatasetError, not FileNotFoundError."""
    with pytest.raises(DatasetError, match="does not exist"):
        load_binary_mask(tmp_path / "absent.txt")


# --------------------------------------------------------------------------- #
# load_image
# --------------------------------------------------------------------------- #


def test_load_image_round_trips_bgr_pixels(tmp_path: Path) -> None:
    """Pins lossless PNG loading, uint8 dtype, and BGR channel order preservation."""
    path = tmp_path / "im1.png"
    image = np.array(
        [[[10, 20, 30], [40, 50, 60]], [[70, 80, 90], [100, 110, 120]]],
        dtype=np.uint8,
    )
    write_image(path, image)

    loaded = load_image(path)

    assert loaded.shape == (2, 2, 3)
    assert loaded.dtype == np.uint8
    assert np.array_equal(loaded, image)
    assert loaded.flags["C_CONTIGUOUS"]


def test_load_image_missing_file_raises(tmp_path: Path) -> None:
    """Pins the DatasetError for an image path that does not exist."""
    with pytest.raises(DatasetError, match="does not exist"):
        load_image(tmp_path / "absent.png")


@pytest.mark.parametrize("name", ["corrupt.png", "corrupt.jpg", "corrupt.tif"])
def test_load_image_corrupt_file_raises(tmp_path: Path, name: str) -> None:
    """Pins that an undecodable file becomes DatasetError instead of a None array."""
    path = tmp_path / name
    path.write_bytes(b"this is definitely not an encoded image")

    with pytest.raises(DatasetError, match="may be corrupt"):
        load_image(path)


# --------------------------------------------------------------------------- #
# to_grayscale / to_rgb
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("bgr_pixel", "expected_gray"),
    [
        ((255, 0, 0), 29),  # pure blue  -> 0.114 * 255
        ((0, 255, 0), 150),  # pure green -> 0.587 * 255
        ((0, 0, 255), 76),  # pure red   -> 0.299 * 255
        ((10, 20, 30), 22),  # 0.114*10 + 0.587*20 + 0.299*30 = 21.85
        ((0, 0, 0), 0),
        ((255, 255, 255), 255),
    ],
)
def test_to_grayscale_uses_bt601_luminance(
    bgr_pixel: tuple[int, int, int],
    expected_gray: int,
) -> None:
    """Pins exact BGR luminance values, which would shift if channels were swapped."""
    image = np.array([[bgr_pixel]], dtype=np.uint8)

    gray = to_grayscale(image)

    assert gray.shape == (1, 1)
    assert gray.dtype == np.uint8
    assert int(gray[0, 0]) == expected_gray


def test_to_grayscale_drops_the_channel_axis() -> None:
    """Pins that grayscale conversion returns an (H, W) array for an (H, W, 3) input."""
    image = np.zeros((4, 7, 3), dtype=np.uint8)

    gray = to_grayscale(image)

    assert gray.shape == (4, 7)
    assert gray.ndim == 2


def test_to_rgb_reverses_the_channel_order() -> None:
    """Pins that to_rgb flips BGR to RGB rather than returning the input untouched."""
    image = np.array([[[1, 2, 3], [4, 5, 6]]], dtype=np.uint8)

    rgb = to_rgb(image)

    assert rgb.shape == (1, 2, 3)
    assert rgb.dtype == np.uint8
    assert rgb.tolist() == [[[3, 2, 1], [6, 5, 4]]]


def test_to_rgb_does_not_mutate_its_input() -> None:
    """Pins that conversion is pure, so callers can keep using the BGR image."""
    image = np.array([[[1, 2, 3]]], dtype=np.uint8)

    to_rgb(image)

    assert image.tolist() == [[[1, 2, 3]]]


def test_to_rgb_is_its_own_inverse() -> None:
    """Pins that applying the BGR<->RGB swap twice restores the original pixels."""
    image = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)

    assert np.array_equal(to_rgb(to_rgb(image)), image)


@pytest.mark.parametrize(
    "bad_image",
    [
        np.zeros((4, 4), dtype=np.uint8),
        np.zeros((4, 4, 4), dtype=np.uint8),
        np.zeros((4, 4, 1), dtype=np.uint8),
        np.zeros((4, 4, 3), dtype=np.float32),
    ],
    ids=["2d", "four-channel", "one-channel", "float32"],
)
@pytest.mark.parametrize("convert", [to_grayscale, to_rgb], ids=["to_grayscale", "to_rgb"])
def test_colour_conversions_reject_invalid_arrays(
    convert: object,
    bad_image: NDArray[np.generic],
) -> None:
    """Pins that both converters validate shape and dtype before calling OpenCV."""
    with pytest.raises(InvalidArrayError, match="must have"):
        convert(bad_image)  # type: ignore[operator]


# ---------------------------------------------------------------------------
# Round-tripping the package's own CSV export
# ---------------------------------------------------------------------------


def test_load_label_map_reads_back_a_comma_separated_export(tmp_path):
    """cellseg must be able to re-read a label map it exported itself.

    save_label_map writes comma-separated CSV while the bundled ground truth is
    whitespace-delimited. Before delimiter sniffing, loading an export raised
    DatasetError, so the package could not consume its own output.
    """
    labels = np.array([[0, 1, 300], [2, 0, 65535]], dtype=np.int32)
    path = save_label_map(labels, tmp_path / "exported.csv", ExportFormat.CSV)

    assert "," in path.read_text(encoding="utf-8")
    assert np.array_equal(load_label_map(path), labels)


def test_load_label_map_still_reads_whitespace_delimited_ground_truth(tmp_path):
    """Sniffing must not regress the whitespace-delimited annotation format."""
    labels = np.array([[0, 7], [300, 0]], dtype=np.int32)
    path = tmp_path / "gold.txt"
    np.savetxt(path, labels, fmt="%d")

    assert "," not in path.read_text(encoding="utf-8")
    assert np.array_equal(load_label_map(path), labels)
