"""Shared array type aliases and lightweight validation helpers.

The pipeline passes NumPy arrays between stages with strong conventions about
dtype, shape and value range. Encoding those conventions as named aliases keeps
signatures readable and lets ``mypy`` catch the most common mix-ups (for
example, passing a colour image where a label map is expected).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

#: Single-channel 8-bit image with shape ``(height, width)``.
GrayImage = NDArray[np.uint8]

#: Three-channel 8-bit image with shape ``(height, width, 3)`` in **BGR** order,
#: matching what :func:`cv2.imread` returns.
ColorImage = NDArray[np.uint8]

#: Binary mask with shape ``(height, width)`` whose values are exactly 0 or 1.
BinaryMask = NDArray[np.uint8]

#: Integer label map with shape ``(height, width)``. Zero denotes background;
#: every other value identifies one connected object.
LabelMap = NDArray[np.int32]

#: Floating-point distance transform with shape ``(height, width)``.
DistanceMap = NDArray[np.float32]

#: A single image coordinate in ``(x, y)`` order, i.e. ``(column, row)``.
Point = tuple[int, int]

#: Number of dimensions in a single-channel image or label map.
IMAGE_NDIM = 2

#: Number of colour channels in a BGR image.
COLOR_CHANNELS = 3


class InvalidArrayError(ValueError):
    """Raised when an array does not satisfy a documented precondition."""


def ensure_2d(array: NDArray[np.generic], name: str) -> None:
    """Validate that ``array`` is two-dimensional.

    Args:
        array: Array to check.
        name: Parameter name, used to build a readable error message.

    Raises:
        InvalidArrayError: If ``array`` is not two-dimensional.
    """
    if array.ndim != IMAGE_NDIM:
        msg = f"{name} must be a 2-D array, got shape {array.shape}"
        raise InvalidArrayError(msg)


def ensure_gray_image(image: NDArray[np.generic], name: str = "gray") -> None:
    """Validate that ``image`` is a single-channel 8-bit image.

    OpenCV's Otsu thresholding accepts only 8-bit input, and fails with an
    opaque ``cv2.error`` otherwise, so the dtype is checked up front.

    Args:
        image: Array to check.
        name: Parameter name, used to build a readable error message.

    Raises:
        InvalidArrayError: If ``image`` is not ``(H, W)`` with dtype uint8.
    """
    ensure_2d(image, name)
    if image.dtype != np.uint8:
        msg = f"{name} must have dtype uint8, got {image.dtype}"
        raise InvalidArrayError(msg)


def ensure_color_image(image: NDArray[np.generic], name: str = "image") -> None:
    """Validate that ``image`` is a three-channel 8-bit colour image.

    Args:
        image: Array to check.
        name: Parameter name, used to build a readable error message.

    Raises:
        InvalidArrayError: If ``image`` is not ``(H, W, 3)`` with dtype uint8.
    """
    if image.ndim != IMAGE_NDIM + 1 or image.shape[2] != COLOR_CHANNELS:
        msg = f"{name} must have shape (height, width, 3), got {image.shape}"
        raise InvalidArrayError(msg)
    if image.dtype != np.uint8:
        msg = f"{name} must have dtype uint8, got {image.dtype}"
        raise InvalidArrayError(msg)


def ensure_binary_mask(mask: NDArray[np.generic], name: str = "mask") -> None:
    """Validate that ``mask`` is 2-D and contains only the values 0 and 1.

    Only values are checked, not dtype: a boolean mask, or a float mask holding
    exactly 0.0 and 1.0, is accepted. Every consumer either compares against
    zero or casts, so the looser contract is deliberate.

    Args:
        mask: Array to check.
        name: Parameter name, used to build a readable error message.

    Raises:
        InvalidArrayError: If ``mask`` is not 2-D or holds values outside {0, 1}.
    """
    ensure_2d(mask, name)
    if mask.size and not np.isin(mask, (0, 1)).all():
        unique = np.unique(mask)[:5]
        msg = f"{name} must contain only 0 and 1, found values such as {unique.tolist()}"
        raise InvalidArrayError(msg)


def ensure_same_shape(
    first: NDArray[np.generic],
    second: NDArray[np.generic],
    first_name: str,
    second_name: str,
) -> None:
    """Validate that two arrays have identical shapes.

    Args:
        first: First array.
        second: Second array.
        first_name: Parameter name of ``first``, used in the error message.
        second_name: Parameter name of ``second``, used in the error message.

    Raises:
        InvalidArrayError: If the shapes differ.
    """
    if first.shape != second.shape:
        msg = (
            f"{first_name} and {second_name} must have the same shape, "
            f"got {first.shape} and {second.shape}"
        )
        raise InvalidArrayError(msg)


def ensure_odd_positive(value: int, name: str) -> None:
    """Validate that ``value`` is a positive odd integer.

    OpenCV kernel sizes must be odd so the kernel has a well-defined centre.

    Args:
        value: Value to check.
        name: Parameter name, used to build a readable error message.

    Raises:
        ValueError: If ``value`` is not a positive odd integer.
    """
    if value <= 0 or value % 2 == 0:
        msg = f"{name} must be a positive odd integer, got {value}"
        raise ValueError(msg)
