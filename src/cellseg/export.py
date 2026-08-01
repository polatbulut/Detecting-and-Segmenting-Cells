"""Write pipeline results as machine-readable data rather than as figures.

The rendering in :mod:`cellseg.visualization` produces pictures for humans; a
label map that only exists as a PNG of a colormap cannot be re-loaded, compared
against another run, or fed to a downstream tool. This module writes the arrays
themselves, in three formats that trade portability against fidelity:

* :attr:`ExportFormat.NPY` is exact and cheap — the int32 label map round-trips
  bit for bit through :func:`numpy.load`.
* :attr:`ExportFormat.PNG` is a 16-bit single-channel image, readable by any
  imaging tool, but it only holds labels up to 65535.
* :attr:`ExportFormat.CSV` is plain text, readable by anything at all, at the
  cost of roughly an order of magnitude more bytes.

Every writer refuses to truncate. Label maps here reach 509 regions per image,
comfortably inside the 16-bit range, but a denser image could exceed it, so the
PNG writer raises instead of wrapping. That failure mode is not hypothetical:
this project's ground truth was originally read as uint8, which silently wrapped
every label above 255 and corrupted the metrics that depended on it.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from enum import StrEnum
from pathlib import Path

import cv2
import numpy as np

from cellseg.arrays import (
    BinaryMask,
    InvalidArrayError,
    LabelMap,
    ensure_2d,
    ensure_binary_mask,
)

logger = logging.getLogger(__name__)

#: Largest value representable by an 8-bit sample, used as the "on" value of an
#: exported binary mask.
_UINT8_MAX = 255

#: Largest label a 16-bit single-channel PNG can store without wrapping.
_UINT16_MAX = 65535

#: Largest label the int32 label map contract can store.
_INT32_MAX = int(np.iinfo(np.int32).max)


class ExportFormat(StrEnum):
    """On-disk representation of an exported label map."""

    #: NumPy's own binary format. Exact, compact, and the only format that
    #: preserves the int32 dtype itself.
    NPY = "npy"

    #: 16-bit single-channel PNG. Portable, but limited to labels <= 65535.
    PNG = "png"

    #: Comma-separated integers, one row of the image per line.
    CSV = "csv"


def _as_format(fmt: ExportFormat | str) -> ExportFormat:
    """Coerce a value into an :class:`ExportFormat`.

    Args:
        fmt: A member, or the equivalent plain string.

    Returns:
        The matching format.

    Raises:
        ValueError: If ``fmt`` does not name a known format.
    """
    try:
        return ExportFormat(fmt)
    except ValueError as error:
        valid = ", ".join(member.value for member in ExportFormat)
        msg = f"Unknown export format {fmt!r}. Valid: {valid}"
        raise ValueError(msg) from error


def _validated_labels(labels: LabelMap, name: str = "labels") -> LabelMap:
    """Check a label map and return it as a contiguous int32 array.

    Args:
        labels: An ``(H, W)`` integer label map; 0 is background.
        name: Parameter name, used to build a readable error message.

    Returns:
        The same values as an ``(H, W)`` int32 array.

    Raises:
        InvalidArrayError: If ``labels`` is not a 2-D integer array, or holds a
            negative label.
        ValueError: If a label exceeds the int32 range the label map contract
            promises, which a cast would silently wrap.
    """
    ensure_2d(labels, name)
    if labels.dtype.kind not in "iu":
        msg = f"{name} must have an integer dtype, got {labels.dtype}"
        raise InvalidArrayError(msg)
    if labels.size:
        minimum = int(labels.min())
        if minimum < 0:
            msg = f"{name} must not contain negative labels, found {minimum}"
            raise InvalidArrayError(msg)
        maximum = int(labels.max())
        if maximum > _INT32_MAX:
            msg = (
                f"{name} has {maximum} as its largest label, which does not fit in the "
                f"int32 label map format (maximum {_INT32_MAX})"
            )
            raise ValueError(msg)
    result: LabelMap = np.ascontiguousarray(labels, dtype=np.int32)
    return result


def _write_npy(labels: LabelMap, path: Path) -> None:
    """Write a label map as a ``.npy`` file.

    The array is written through an open file handle rather than by handing the
    path to :func:`numpy.save`, because that function appends a ``.npy``
    extension when one is missing and would then write somewhere other than the
    path this module reports back.

    Args:
        labels: An ``(H, W)`` int32 label map.
        path: Destination file path, whose parent already exists.
    """
    with path.open("wb") as handle:
        np.save(handle, labels)


def _require_png_suffix(path: Path) -> None:
    """Reject a destination whose extension would change how OpenCV encodes it.

    :func:`cv2.imwrite` selects its codec from the path extension, not from the
    array. A ``.jpg`` destination therefore silently narrows 16-bit labels to
    8 bits — exactly the truncation this module promises never to perform — and
    an extensionless path raises a bare ``cv2.error`` that callers cannot
    reasonably catch. Both are refused up front instead.

    Args:
        path: Destination file path.

    Raises:
        ValueError: If ``path`` does not end in ``.png``.
    """
    if path.suffix.lower() != ".png":
        msg = (
            f"PNG export needs a '.png' destination, got {path.name!r}. OpenCV picks its "
            f"codec from the extension, so another suffix would silently re-encode "
            f"(and a lossy format would corrupt the labels)"
        )
        raise ValueError(msg)


def _write_png(labels: LabelMap, path: Path) -> None:
    """Write a label map as a 16-bit single-channel PNG.

    Args:
        labels: An ``(H, W)`` int32 label map.
        path: Destination file path ending in ``.png``, whose parent exists.

    Raises:
        ValueError: If the largest label does not fit in 16 bits, or the path is
            not a ``.png``. Wrapping would silently merge distinct cells, so the
            export fails instead.
        OSError: If OpenCV cannot encode or write the file.
    """
    _require_png_suffix(path)
    if labels.size == 0:
        msg = f"Cannot write an empty label map (shape {labels.shape}) as a PNG"
        raise ValueError(msg)
    maximum = int(labels.max())
    if maximum > _UINT16_MAX:
        msg = (
            f"Label map has {maximum} as its largest label, which does not fit in a "
            f"16-bit PNG (maximum {_UINT16_MAX}); export as "
            f"{ExportFormat.NPY.value} or {ExportFormat.CSV.value} instead"
        )
        raise ValueError(msg)
    encoded = np.asarray(labels, dtype=np.uint16)
    if not cv2.imwrite(str(path), encoded):
        msg = f"Could not write a 16-bit PNG label map to {path}"
        raise OSError(msg)


def _write_csv(labels: LabelMap, path: Path) -> None:
    """Write a label map as comma-separated integers, one image row per line.

    Args:
        labels: An ``(H, W)`` int32 label map.
        path: Destination file path, whose parent already exists.
    """
    np.savetxt(path, labels, fmt="%d", delimiter=",")


_WRITERS: dict[ExportFormat, Callable[[LabelMap, Path], None]] = {
    ExportFormat.NPY: _write_npy,
    ExportFormat.PNG: _write_png,
    ExportFormat.CSV: _write_csv,
}


def save_label_map(labels: LabelMap, path: Path, fmt: ExportFormat) -> Path:
    """Write a label map to disk in the requested format.

    Parent directories are created as needed. Nothing is written when the array
    fails validation or will not fit the format, so a rejected export never
    leaves a truncated file behind.

    Args:
        labels: An ``(H, W)`` integer label map; 0 is background and each
            positive value identifies one segmented cell.
        path: Destination file path, written exactly here. ``fmt`` selects the
            encoding, but :attr:`ExportFormat.PNG` additionally requires a
            ``.png`` suffix, because OpenCV picks its codec from the extension.
        fmt: Encoding to use.

    Returns:
        The path written, i.e. ``path``.

    Raises:
        InvalidArrayError: If ``labels`` is not a 2-D integer array, or holds a
            negative label.
        ValueError: If ``fmt`` is not a known format, the label map does not fit
            the chosen format, or a PNG destination is not a ``.png``.
        OSError: If the file cannot be written.
    """
    checked = _validated_labels(labels)
    export_format = _as_format(fmt)
    path.parent.mkdir(parents=True, exist_ok=True)
    _WRITERS[export_format](checked, path)
    logger.debug("Wrote %s label map %s", export_format.value, path)
    return path


def save_mask(mask: BinaryMask, path: Path) -> Path:
    """Write a binary mask as an 8-bit PNG using 0 and 255.

    Foreground is stored as 255 rather than 1 so the file is legible in any
    image viewer; readers should treat any non-zero value as foreground, which
    is what :func:`cellseg.dataset.load_binary_mask` already does.

    Args:
        mask: An ``(H, W)`` mask holding only the values 0 and 1.
        path: Destination file path, which must end in ``.png``. Parent
            directories are created as needed.

    Returns:
        The path written, i.e. ``path``.

    Raises:
        InvalidArrayError: If ``mask`` is not 2-D or holds values outside
            ``{0, 1}``.
        ValueError: If ``path`` does not end in ``.png``, or the mask is empty.
        OSError: If the file cannot be written.
    """
    ensure_binary_mask(mask, "mask")
    _require_png_suffix(path)
    if mask.size == 0:
        msg = f"Cannot write an empty mask (shape {mask.shape}) as a PNG"
        raise ValueError(msg)
    encoded = (np.asarray(mask) != 0).astype(np.uint8) * _UINT8_MAX
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), encoded):
        msg = f"Could not write an 8-bit PNG mask to {path}"
        raise OSError(msg)
    logger.debug("Wrote mask %s", path)
    return path


def save_label_maps(
    labels: LabelMap,
    output_dir: Path,
    name: str,
    formats: Sequence[ExportFormat],
) -> list[Path]:
    """Write one label map into a directory in several formats at once.

    Each file is named ``<name>.<format>``, so a sample's exports sit beside its
    figures under a predictable stem. A format requested more than once is
    written once.

    Args:
        labels: An ``(H, W)`` integer label map; 0 is background.
        output_dir: Directory to write into. Created if it does not exist.
        name: File stem, normally the sample name such as ``"im1"``. It must be
            a bare name, not a path.
        formats: Encodings to write, in the order they should be written.

    Returns:
        The paths written, in the order the formats were requested.

    Raises:
        InvalidArrayError: If ``labels`` is not a 2-D integer array, or holds a
            negative label.
        ValueError: If ``formats`` is empty, ``name`` is not a bare file stem, a
            format is unknown, or the label map does not fit a requested format.
        OSError: If a file cannot be written.
    """
    if not formats:
        msg = "formats must name at least one export format"
        raise ValueError(msg)
    if not name or name != Path(name).name:
        msg = f"name must be a bare file stem without directory separators, got {name!r}"
        raise ValueError(msg)

    checked = _validated_labels(labels)
    # dict.fromkeys de-duplicates while preserving the requested order; writing
    # the same path twice would only cost time.
    unique_formats = list(dict.fromkeys(_as_format(fmt) for fmt in formats))
    written = [
        save_label_map(checked, output_dir / f"{name}.{fmt.value}", fmt) for fmt in unique_formats
    ]
    logger.info("Exported %d label map file(s) for %s", len(written), name)
    return written
