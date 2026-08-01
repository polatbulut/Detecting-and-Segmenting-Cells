"""Dataset discovery and disk I/O.

Loading is deliberately kept out of the algorithm modules: every processing
function takes arrays, not paths, which makes the algorithms testable with
synthetic inputs and keeps file-format concerns in one place.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from cellseg.arrays import (
    BinaryMask,
    ColorImage,
    GrayImage,
    LabelMap,
    ensure_color_image,
)

GOLD_MASK_SUFFIX = "_gold_mask.txt"
GOLD_CELLS_SUFFIX = "_gold_cells.txt"
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".tif", ".tiff")

_TRAILING_NUMBER = re.compile(r"(\d+)")


class DatasetError(RuntimeError):
    """Raised when the dataset on disk is missing or malformed."""


@dataclass(frozen=True, slots=True)
class Sample:
    """One image together with its two ground-truth annotation files.

    Attributes:
        name: Stem of the image file, e.g. ``"im1"``. Used to name outputs.
        image_path: Path to the RGB micrograph.
        gold_mask_path: Path to the whitespace-delimited foreground mask, whose
            values are 0 (background) and 1 (foreground).
        gold_cells_path: Path to the whitespace-delimited label map, where 0 is
            background and each positive integer identifies one annotated cell.
    """

    name: str
    image_path: Path
    gold_mask_path: Path
    gold_cells_path: Path


def _natural_sort_key(sample_name: str) -> tuple[object, ...]:
    """Build a sort key that orders embedded numbers numerically.

    Without this, ``im10`` sorts before ``im2``.

    Args:
        sample_name: Sample stem to derive a key from.

    Returns:
        A tuple mixing lowercase text chunks and integers, safe to compare
        against other keys produced by this function.
    """
    return tuple(
        int(chunk) if chunk.isdigit() else chunk.lower()
        for chunk in _TRAILING_NUMBER.split(sample_name)
    )


def discover_samples(data_dir: Path, names: tuple[str, ...] | None = None) -> list[Sample]:
    """Find every annotated image in ``data_dir``.

    An image qualifies only if both of its ground-truth files are present, so a
    partially annotated directory fails loudly instead of silently skipping
    evaluation.

    Args:
        data_dir: Directory holding the images and their ``*_gold_*.txt`` files.
        names: Optional subset of sample stems to keep, in which case every
            requested name must exist. Duplicates are not collapsed.

    Returns:
        Every discovered sample, sorted naturally by name so ``im2`` precedes
        ``im10``. When ``names`` is given, the samples are returned in the order
        requested rather than in natural order.

    Raises:
        DatasetError: If ``data_dir`` is not a directory, if it holds no
            complete samples, if an image is missing an annotation file, or if a
            requested name is absent.
    """
    if not data_dir.is_dir():
        msg = f"Data directory {data_dir} does not exist"
        raise DatasetError(msg)

    samples: list[Sample] = []
    for image_path in sorted(data_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        name = image_path.stem
        gold_mask_path = data_dir / f"{name}{GOLD_MASK_SUFFIX}"
        gold_cells_path = data_dir / f"{name}{GOLD_CELLS_SUFFIX}"
        missing = [p for p in (gold_mask_path, gold_cells_path) if not p.is_file()]
        if missing:
            listed = ", ".join(str(p.name) for p in missing)
            msg = f"Image {image_path.name} is missing ground truth file(s): {listed}"
            raise DatasetError(msg)
        samples.append(Sample(name, image_path, gold_mask_path, gold_cells_path))

    if not samples:
        msg = f"No annotated images found in {data_dir}"
        raise DatasetError(msg)

    samples.sort(key=lambda sample: _natural_sort_key(sample.name))

    if names is None:
        return samples

    by_name = {sample.name: sample for sample in samples}
    unknown = sorted(set(names) - by_name.keys())
    if unknown:
        available = ", ".join(sorted(by_name))
        msg = f"Unknown sample(s): {', '.join(unknown)}. Available: {available}"
        raise DatasetError(msg)
    return [by_name[name] for name in names]


def load_image(path: Path) -> ColorImage:
    """Read a colour micrograph from disk.

    Args:
        path: Path to the image file.

    Returns:
        The image as an ``(H, W, 3)`` uint8 array in BGR channel order.

    Raises:
        DatasetError: If the file is missing or cannot be decoded.
    """
    if not path.is_file():
        msg = f"Image file {path} does not exist"
        raise DatasetError(msg)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        msg = f"Could not decode image at {path}; the file may be corrupt"
        raise DatasetError(msg)
    result: ColorImage = np.ascontiguousarray(image, dtype=np.uint8)
    return result


def load_label_map(path: Path) -> LabelMap:
    """Read a whitespace-delimited integer label map.

    The label map is read as ``int32``. Reading it as ``uint8`` silently wraps
    (or, on modern NumPy, raises) for the many images whose cell count exceeds
    255, which would corrupt every downstream metric.

    Args:
        path: Path to the annotation text file.

    Returns:
        An ``(H, W)`` int32 array; 0 is background, positive values are cell IDs.

    Raises:
        DatasetError: If the file is missing, unparsable, or contains negative
            labels.
    """
    if not path.is_file():
        msg = f"Annotation file {path} does not exist"
        raise DatasetError(msg)
    try:
        raw = np.loadtxt(path, dtype=np.int32)
    except ValueError as error:
        msg = f"Could not parse integer label map at {path}: {error}"
        raise DatasetError(msg) from error
    # loadtxt yields at most 2 dimensions, so atleast_2d is enough to normalise
    # a single-row or single-value file; no further shape check is reachable.
    labels: LabelMap = np.atleast_2d(raw)
    if labels.size and labels.min() < 0:
        msg = f"Label map at {path} contains negative labels"
        raise DatasetError(msg)
    return labels


def load_binary_mask(path: Path) -> BinaryMask:
    """Read a whitespace-delimited binary foreground mask.

    Any non-zero value is treated as foreground, so masks stored as 0/255 load
    just as correctly as masks stored as 0/1.

    Args:
        path: Path to the annotation text file.

    Returns:
        An ``(H, W)`` uint8 array containing only 0 and 1.

    Raises:
        DatasetError: If the file is missing, unparsable, or not two-dimensional.
    """
    labels = load_label_map(path)
    mask: BinaryMask = (labels != 0).astype(np.uint8)
    return mask


def to_grayscale(image: ColorImage) -> GrayImage:
    """Convert a BGR image to single-channel grayscale.

    Args:
        image: An ``(H, W, 3)`` uint8 BGR image.

    Returns:
        An ``(H, W)`` uint8 grayscale image.

    Raises:
        InvalidArrayError: If ``image`` is not a 3-channel uint8 array.
    """
    ensure_color_image(image)
    gray: GrayImage = np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
    return gray


def to_rgb(image: ColorImage) -> ColorImage:
    """Convert a BGR image to RGB for display with matplotlib.

    Args:
        image: An ``(H, W, 3)`` uint8 BGR image.

    Returns:
        An ``(H, W, 3)`` uint8 RGB image.

    Raises:
        InvalidArrayError: If ``image`` is not a 3-channel uint8 array.
    """
    ensure_color_image(image)
    rgb: ColorImage = np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), dtype=np.uint8)
    return rgb
