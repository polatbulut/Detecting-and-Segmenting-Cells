"""Tests for :mod:`cellseg.export`.

Exports exist so a label map can be re-loaded and compared against another run,
which makes fidelity the entire point of the module. The central fixture here is
a label map holding 1, 300 and 65535: this project's ground truth was originally
read as uint8, which silently wrapped every label above 255 and corrupted the
metrics built on it. A writer that narrows to 8 bits would be that same bug
returning, so the PNG tests inspect the file's own IHDR bit depth rather than
trusting whatever a reader hands back.
"""

from __future__ import annotations

import struct
from typing import cast

import cv2
import numpy as np
import pytest

from cellseg.arrays import InvalidArrayError, LabelMap
from cellseg.export import ExportFormat, save_label_map, save_label_maps, save_mask

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

#: Deliberately non-contiguous ids: a gap between 2 and 300, one value above the
#: 8-bit boundary, and one sitting exactly on the 16-bit ceiling the PNG writer
#: promises to preserve.
_WIDE_ROWS = ((0, 1, 300), (65535, 2, 0))

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

#: PNG colour type 0 is single-channel greyscale.
_PNG_GRAYSCALE = 0

_UINT16_MAX = 65535
_INT32_MAX = 2147483647


def _wide_labels():
    """A tiny label map whose ids span the 8-bit and 16-bit boundaries."""
    return np.array(_WIDE_ROWS, dtype=np.int32)


def _read_npy(path):
    return np.load(path)


def _read_unchanged(path):
    """Read a PNG exactly as stored: 16-bit stays 16-bit, greyscale stays 2-D."""
    return cv2.imread(str(path), cv2.IMREAD_UNCHANGED)


def _read_csv(path):
    return np.loadtxt(path, dtype=np.int32, delimiter=",", ndmin=2)


_READERS = {
    ExportFormat.NPY: _read_npy,
    ExportFormat.PNG: _read_unchanged,
    ExportFormat.CSV: _read_csv,
}

#: The dtype each reader must yield. NPY preserves the int32 label map contract
#: itself; PNG has to come back 16 bits wide, never uint8; CSV is text, so int32
#: is simply what the reader was asked for and the load-bearing check is that
#: every digit survived the round trip.
_READ_DTYPES = {
    ExportFormat.NPY: np.int32,
    ExportFormat.PNG: np.uint16,
    ExportFormat.CSV: np.int32,
}


def _png_header(path):
    """Return ``(width, height, bit_depth, colour_type)`` from a PNG's IHDR."""
    raw = path.read_bytes()
    assert raw[:8] == _PNG_SIGNATURE, "not a PNG file"
    assert raw[12:16] == b"IHDR", "IHDR is not the first chunk"
    width, height, bit_depth, colour_type = struct.unpack(">IIBB", raw[16:26])
    return width, height, bit_depth, colour_type


# ---------------------------------------------------------------------------
# ExportFormat
# ---------------------------------------------------------------------------


def test_export_format_members_are_npy_png_csv():
    assert [member.value for member in ExportFormat] == ["npy", "png", "csv"]


@pytest.mark.parametrize("value", ["npy", "png", "csv"])
def test_export_format_is_a_str_enum(value):
    member = ExportFormat(value)
    assert isinstance(member, str)
    assert member == value
    assert f"{member}" == value


# ---------------------------------------------------------------------------
# save_label_map round trips
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", list(ExportFormat))
def test_save_label_map_round_trips_exactly(tmp_path, fmt):
    labels = _wide_labels()
    path = save_label_map(labels, tmp_path / f"im1.{fmt.value}", fmt)

    restored = _READERS[fmt](path)
    assert restored.shape == labels.shape
    assert restored.dtype == _READ_DTYPES[fmt]
    assert np.array_equal(restored, labels)


@pytest.mark.parametrize("fmt", list(ExportFormat))
def test_save_label_map_returns_the_path_it_wrote(tmp_path, fmt):
    destination = tmp_path / f"im1.{fmt.value}"
    written = save_label_map(_wide_labels(), destination, fmt)

    assert written == destination
    assert written.is_file()
    assert sorted(p.name for p in tmp_path.iterdir()) == [destination.name]


@pytest.mark.parametrize("fmt", list(ExportFormat))
def test_save_label_map_creates_missing_parent_directories(tmp_path, fmt):
    destination = tmp_path / "runs" / "2024" / f"im1.{fmt.value}"
    assert not destination.parent.exists()

    written = save_label_map(_wide_labels(), destination, fmt)

    assert written == destination
    assert np.array_equal(_READERS[fmt](written), _wide_labels())


@pytest.mark.parametrize("fmt", list(ExportFormat))
def test_labels_above_255_survive_the_round_trip(tmp_path, fmt):
    """The uint8-narrowing bug class: 300 must not come back as 44."""
    labels = _wide_labels()
    restored = _READERS[fmt](save_label_map(labels, tmp_path / f"im1.{fmt.value}", fmt))

    assert sorted(np.unique(restored).tolist()) == [0, 1, 2, 300, _UINT16_MAX]
    assert int(restored.max()) == _UINT16_MAX
    # A silent 8-bit cast would fold 300 onto 44 and 65535 onto 255.
    assert not np.array_equal(restored, labels.astype(np.uint8))


def test_npy_export_preserves_the_int32_label_map_dtype(tmp_path):
    written = save_label_map(_wide_labels(), tmp_path / "im1.npy", ExportFormat.NPY)
    assert np.load(written).dtype == np.int32


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int64])
def test_npy_export_normalises_any_integer_input_to_int32(tmp_path, dtype):
    labels = np.array([[0, 1], [2, 7]], dtype=dtype)
    restored = np.load(save_label_map(labels, tmp_path / "im1.npy", ExportFormat.NPY))

    assert restored.dtype == np.int32
    assert np.array_equal(restored, labels)


def test_png_export_is_a_16_bit_single_channel_file(tmp_path):
    written = save_label_map(_wide_labels(), tmp_path / "im1.png", ExportFormat.PNG)
    width, height, bit_depth, colour_type = _png_header(written)

    assert (width, height) == (3, 2)
    assert bit_depth == 16, "an 8-bit label PNG would wrap every id above 255"
    assert colour_type == _PNG_GRAYSCALE


def test_csv_export_writes_the_labels_as_readable_digits(tmp_path):
    written = save_label_map(_wide_labels(), tmp_path / "im1.csv", ExportFormat.CSV)

    lines = written.read_text().strip().splitlines()
    assert lines == ["0,1,300", "65535,2,0"]


def test_csv_export_round_trips_without_a_dtype_hint(tmp_path):
    written = save_label_map(_wide_labels(), tmp_path / "im1.csv", ExportFormat.CSV)
    restored = np.loadtxt(written, delimiter=",", ndmin=2)

    assert np.array_equal(restored, _wide_labels())


def test_save_label_map_writes_exactly_the_given_path(tmp_path):
    """``numpy.save`` appends ``.npy`` to extensionless paths; this must not."""
    destination = tmp_path / "im1.labels"
    written = save_label_map(_wide_labels(), destination, ExportFormat.NPY)

    assert written == destination
    assert not (tmp_path / "im1.labels.npy").exists()
    assert np.array_equal(np.load(written), _wide_labels())


def test_save_label_map_accepts_a_plain_format_string(tmp_path):
    written = save_label_map(_wide_labels(), tmp_path / "im1.npy", cast("ExportFormat", "npy"))
    assert np.array_equal(np.load(written), _wide_labels())


def test_empty_label_map_round_trips(tmp_path):
    labels = np.zeros((0, 0), dtype=np.int32)
    restored = np.load(save_label_map(labels, tmp_path / "im1.npy", ExportFormat.NPY))

    assert restored.shape == (0, 0)


# ---------------------------------------------------------------------------
# save_label_map refusals
# ---------------------------------------------------------------------------


def test_png_rejects_a_label_above_65535_naming_the_offending_value(tmp_path):
    labels = np.array([[0, 1], [2, 70000]], dtype=np.int32)
    destination = tmp_path / "im1.png"

    with pytest.raises(ValueError, match=r"70000") as excinfo:
        save_label_map(labels, destination, ExportFormat.PNG)

    message = str(excinfo.value)
    assert "65535" in message
    assert not destination.exists(), "a refused export must not leave a file behind"


def test_png_accepts_a_label_of_exactly_65535(tmp_path):
    labels = np.array([[0, _UINT16_MAX]], dtype=np.int32)
    written = save_label_map(labels, tmp_path / "im1.png", ExportFormat.PNG)

    assert np.array_equal(_read_unchanged(written), labels)


@pytest.mark.parametrize("fmt", [ExportFormat.NPY, ExportFormat.CSV])
def test_labels_above_65535_are_fine_in_the_lossless_formats(tmp_path, fmt):
    labels = np.array([[0, 70000], [1, 123456]], dtype=np.int32)
    written = save_label_map(labels, tmp_path / f"im1.{fmt.value}", fmt)

    assert np.array_equal(_READERS[fmt](written), labels)


def test_label_above_the_int32_range_is_rejected(tmp_path):
    labels = cast("LabelMap", np.array([[0, _INT32_MAX + 1]], dtype=np.int64))
    destination = tmp_path / "im1.npy"

    with pytest.raises(ValueError, match=r"2147483648") as excinfo:
        save_label_map(labels, destination, ExportFormat.NPY)

    assert "int32" in str(excinfo.value)
    assert not destination.exists()


@pytest.mark.parametrize("fmt", list(ExportFormat))
def test_non_2d_labels_are_rejected(tmp_path, fmt):
    labels = np.zeros((2, 2, 2), dtype=np.int32)

    with pytest.raises(InvalidArrayError, match=r"2-D"):
        save_label_map(labels, tmp_path / "im1.out", fmt)


@pytest.mark.parametrize("fmt", list(ExportFormat))
def test_non_integer_labels_are_rejected(tmp_path, fmt):
    labels = cast("LabelMap", np.zeros((2, 2), dtype=np.float32))

    with pytest.raises(InvalidArrayError, match=r"integer dtype"):
        save_label_map(labels, tmp_path / "im1.out", fmt)


@pytest.mark.parametrize("fmt", list(ExportFormat))
def test_negative_labels_are_rejected(tmp_path, fmt):
    labels = np.array([[0, -1]], dtype=np.int32)

    with pytest.raises(InvalidArrayError, match=r"negative labels"):
        save_label_map(labels, tmp_path / "im1.out", fmt)


@pytest.mark.parametrize("bad", ["tiff", "NPY ", "jpeg", ""])
def test_unknown_format_string_is_rejected(tmp_path, bad):
    destination = tmp_path / "im1.out"

    with pytest.raises(ValueError, match=r"Unknown export format"):
        save_label_map(_wide_labels(), destination, cast("ExportFormat", bad))

    assert not destination.exists()


# ---------------------------------------------------------------------------
# save_mask
# ---------------------------------------------------------------------------


def _binary_mask():
    return np.array([[0, 1, 1], [1, 0, 0]], dtype=np.uint8)


@pytest.mark.parametrize("dtype", [np.uint8, np.int32, bool])
def test_save_mask_round_trips_as_the_original_0_1_mask(tmp_path, dtype):
    mask = _binary_mask().astype(dtype)
    written = save_mask(mask, tmp_path / "im1_mask.png")

    stored = _read_unchanged(written)
    assert stored.dtype == np.uint8
    assert stored.ndim == 2
    assert sorted(np.unique(stored).tolist()) == [0, 255]
    assert np.array_equal((stored != 0).astype(np.uint8), _binary_mask())


def test_save_mask_writes_an_8_bit_greyscale_png(tmp_path):
    written = save_mask(_binary_mask(), tmp_path / "im1_mask.png")
    width, height, bit_depth, colour_type = _png_header(written)

    assert (width, height) == (3, 2)
    assert bit_depth == 8
    assert colour_type == _PNG_GRAYSCALE


def test_save_mask_returns_the_path_and_creates_parents(tmp_path):
    destination = tmp_path / "runs" / "masks" / "im1.png"
    assert not destination.parent.exists()

    written = save_mask(_binary_mask(), destination)

    assert written == destination
    assert written.is_file()


def test_save_mask_rejects_a_non_binary_mask(tmp_path):
    destination = tmp_path / "im1.png"

    with pytest.raises(InvalidArrayError, match=r"only 0 and 1"):
        save_mask(np.array([[0, 2]], dtype=np.uint8), destination)

    assert not destination.exists()


def test_save_mask_rejects_a_non_2d_mask(tmp_path):
    with pytest.raises(InvalidArrayError, match=r"2-D"):
        save_mask(np.zeros((2, 2, 3), dtype=np.uint8), tmp_path / "im1.png")


# ---------------------------------------------------------------------------
# save_label_maps
# ---------------------------------------------------------------------------


def test_save_label_maps_writes_one_file_per_format(tmp_path):
    labels = _wide_labels()
    output_dir = tmp_path / "exports"
    formats = [ExportFormat.CSV, ExportFormat.NPY, ExportFormat.PNG]

    written = save_label_maps(labels, output_dir, "im1", formats)

    assert written == [output_dir / "im1.csv", output_dir / "im1.npy", output_dir / "im1.png"]
    assert sorted(p.name for p in output_dir.iterdir()) == ["im1.csv", "im1.npy", "im1.png"]
    for fmt, path in zip(formats, written, strict=True):
        assert np.array_equal(_READERS[fmt](path), labels)


def test_save_label_maps_creates_the_output_directory(tmp_path):
    output_dir = tmp_path / "a" / "b"
    assert not output_dir.exists()

    written = save_label_maps(_wide_labels(), output_dir, "im1", [ExportFormat.NPY])

    assert written == [output_dir / "im1.npy"]


def test_save_label_maps_writes_a_repeated_format_once(tmp_path):
    output_dir = tmp_path / "exports"
    written = save_label_maps(
        _wide_labels(),
        output_dir,
        "im1",
        [ExportFormat.NPY, ExportFormat.CSV, ExportFormat.NPY],
    )

    assert written == [output_dir / "im1.npy", output_dir / "im1.csv"]
    assert len(list(output_dir.iterdir())) == 2


def test_save_label_maps_with_no_formats_writes_nothing(tmp_path):
    output_dir = tmp_path / "exports"

    with pytest.raises(ValueError, match=r"at least one export format"):
        save_label_maps(_wide_labels(), output_dir, "im1", [])

    assert not output_dir.exists()


@pytest.mark.parametrize("name", ["sub/im1", "../im1", "", "a/b/c"])
def test_save_label_maps_rejects_a_name_that_is_not_a_bare_stem(tmp_path, name):
    with pytest.raises(ValueError, match=r"bare file stem|at least one"):
        save_label_maps(_wide_labels(), tmp_path / "exports", name, [ExportFormat.NPY])

    assert not (tmp_path / "exports").exists()


def test_save_label_maps_propagates_a_format_specific_refusal(tmp_path):
    labels = np.array([[0, 70000]], dtype=np.int32)
    output_dir = tmp_path / "exports"

    with pytest.raises(ValueError, match=r"70000"):
        save_label_maps(labels, output_dir, "im1", [ExportFormat.PNG, ExportFormat.NPY])

    assert not (output_dir / "im1.png").exists()


@pytest.mark.parametrize("fmt", list(ExportFormat))
def test_save_label_maps_accepts_plain_format_strings(tmp_path, fmt):
    output_dir = tmp_path / "exports"
    written = save_label_maps(
        _wide_labels(),
        output_dir,
        "im1",
        [cast("ExportFormat", fmt.value)],
    )

    assert written == [output_dir / f"im1.{fmt.value}"]
    assert np.array_equal(_READERS[fmt](written[0]), _wide_labels())
