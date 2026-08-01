"""Tests for the validated configuration objects and the array helpers.

Covers :mod:`cellseg.config` (defaults, immutability, every validation branch
that raises) and :mod:`cellseg.arrays` (both the accepting and the rejecting
path of each helper).
"""

from __future__ import annotations

import re
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from cellseg.arrays import (
    InvalidArrayError,
    ensure_2d,
    ensure_binary_mask,
    ensure_color_image,
    ensure_odd_positive,
    ensure_same_shape,
)
from cellseg.config import (
    DetectionConfig,
    ForegroundConfig,
    PipelineConfig,
    SegmentationConfig,
)

CONFIG_CLASSES = (ForegroundConfig, DetectionConfig, SegmentationConfig, PipelineConfig)


# ---------------------------------------------------------------------------
# ForegroundConfig
# ---------------------------------------------------------------------------


def test_foreground_defaults_match_docstring():
    """Default ForegroundConfig is 5/3/1/1 as documented."""
    config = ForegroundConfig()
    assert config.blur_kernel_size == 5
    assert config.morph_kernel_size == 3
    assert config.open_iterations == 1
    assert config.close_iterations == 1


@pytest.mark.parametrize("field", ["blur_kernel_size", "morph_kernel_size"])
@pytest.mark.parametrize("value", [0, -1, -3, 2, 4, 100])
def test_foreground_rejects_non_odd_positive_kernels(field, value):
    """Even, zero and negative kernel sizes are rejected, naming the field."""
    with pytest.raises(ValueError, match=f"^{field} must be a positive odd integer, got {value}$"):
        ForegroundConfig(**{field: value})


@pytest.mark.parametrize("field", ["open_iterations", "close_iterations"])
@pytest.mark.parametrize("value", [-1, -7])
def test_foreground_rejects_negative_iterations(field, value):
    """Negative morphology iteration counts are rejected, naming the field."""
    with pytest.raises(ValueError, match=f"^{field} must be non-negative, got {value}$"):
        ForegroundConfig(**{field: value})


def test_foreground_accepts_zero_iterations_and_unit_kernels():
    """Zero iterations and 1-pixel kernels sit exactly on the accepted boundary."""
    config = ForegroundConfig(
        blur_kernel_size=1,
        morph_kernel_size=1,
        open_iterations=0,
        close_iterations=0,
    )
    assert config == ForegroundConfig(1, 1, 0, 0)


# ---------------------------------------------------------------------------
# DetectionConfig
# ---------------------------------------------------------------------------


def test_detection_defaults_match_docstring():
    """Default DetectionConfig is the 240-255 boundary band with 5/3/5.0 tuning."""
    config = DetectionConfig()
    assert config.boundary_lower == 240
    assert config.boundary_upper == 255
    assert config.smoothing_kernel_size == 5
    assert config.neighborhood_size == 3
    assert config.min_distance_value == 5.0


@pytest.mark.parametrize(
    ("kwargs", "field", "value"),
    [
        ({"boundary_lower": -1}, "boundary_lower", -1),
        ({"boundary_lower": 256}, "boundary_lower", 256),
        ({"boundary_lower": 1000}, "boundary_lower", 1000),
        ({"boundary_upper": -1}, "boundary_upper", -1),
        ({"boundary_upper": 256}, "boundary_upper", 256),
    ],
)
def test_detection_rejects_boundary_outside_uint8_range(kwargs, field, value):
    """Boundary bounds must lie in [0, 255]; the message names field and value."""
    pattern = f"^{field} must be within {re.escape('[0, 255]')}, got {value}$"
    with pytest.raises(ValueError, match=pattern):
        DetectionConfig(**kwargs)


def test_detection_rejects_inverted_boundary_range():
    """A lower bound above the upper bound is rejected with both values quoted."""
    pattern = re.escape("boundary_lower (250) must not exceed boundary_upper (240)")
    with pytest.raises(ValueError, match=f"^{pattern}$"):
        DetectionConfig(boundary_lower=250, boundary_upper=240)


@pytest.mark.parametrize(("lower", "upper"), [(0, 0), (255, 255), (0, 255), (17, 17)])
def test_detection_accepts_boundary_range_extremes(lower, upper):
    """0, 255 and lower == upper are all inside the accepted range."""
    config = DetectionConfig(boundary_lower=lower, boundary_upper=upper)
    assert (config.boundary_lower, config.boundary_upper) == (lower, upper)


@pytest.mark.parametrize("field", ["smoothing_kernel_size", "neighborhood_size"])
@pytest.mark.parametrize("value", [0, -1, 2, 8])
def test_detection_rejects_non_odd_positive_kernels(field, value):
    """Even, zero and negative kernel sizes are rejected, naming the field."""
    with pytest.raises(ValueError, match=f"^{field} must be a positive odd integer, got {value}$"):
        DetectionConfig(**{field: value})


@pytest.mark.parametrize("value", [-0.5, -1, -1e-9])
def test_detection_rejects_negative_min_distance_value(value):
    """A negative peak cut-off is rejected and echoed back in the message."""
    pattern = f"^min_distance_value must be non-negative, got {re.escape(str(value))}$"
    with pytest.raises(ValueError, match=pattern):
        DetectionConfig(min_distance_value=value)


def test_detection_accepts_zero_min_distance_value():
    """Zero is the smallest accepted peak cut-off (the check is < 0, not <= 0)."""
    assert DetectionConfig(min_distance_value=0.0).min_distance_value == 0.0


def test_detection_validates_range_before_ordering():
    """An out-of-range lower bound reports the range error, not the ordering one."""
    pattern = f"^boundary_lower must be within {re.escape('[0, 255]')}, got 300$"
    with pytest.raises(ValueError, match=pattern):
        DetectionConfig(boundary_lower=300, boundary_upper=200)


# ---------------------------------------------------------------------------
# SegmentationConfig
# ---------------------------------------------------------------------------


def test_segmentation_defaults_match_docstring():
    """Default SegmentationConfig is threshold 20 with the 0.5/0.75/0.9 cut-offs."""
    config = SegmentationConfig()
    assert config.intensity_threshold == 20
    assert config.overlap_thresholds == (0.5, 0.75, 0.9)


@pytest.mark.parametrize("value", [-1, -20])
def test_segmentation_rejects_negative_intensity_threshold(value):
    """A negative absolute-difference threshold is meaningless and is rejected."""
    pattern = f"^intensity_threshold must be non-negative, got {value}$"
    with pytest.raises(ValueError, match=pattern):
        SegmentationConfig(intensity_threshold=value)


def test_segmentation_accepts_zero_intensity_threshold():
    """Zero tolerance is accepted: the check is < 0, not <= 0."""
    assert SegmentationConfig(intensity_threshold=0).intensity_threshold == 0


def test_segmentation_rejects_empty_overlap_thresholds():
    """An empty cut-off tuple would produce an empty report and is rejected."""
    with pytest.raises(ValueError, match=r"^overlap_thresholds must not be empty$"):
        SegmentationConfig(overlap_thresholds=())


@pytest.mark.parametrize("value", [0.0, -0.25, 1.5, 2.0])
def test_segmentation_rejects_overlap_thresholds_outside_unit_interval(value):
    """Cut-offs must lie in (0, 1]; 0 and anything above 1 are rejected."""
    pattern = f"^overlap thresholds must lie in {re.escape('(0, 1]')}, got {re.escape(str(value))}$"
    with pytest.raises(ValueError, match=pattern):
        SegmentationConfig(overlap_thresholds=(value,))


def test_segmentation_reports_first_offending_overlap_threshold():
    """Validation walks the tuple in order and reports the first bad value."""
    pattern = f"^overlap thresholds must lie in {re.escape('(0, 1]')}, got 1.5$"
    with pytest.raises(ValueError, match=pattern):
        SegmentationConfig(overlap_thresholds=(0.5, 1.5, 3.0))


@pytest.mark.parametrize("thresholds", [(1.0,), (0.001,), (0.25, 1.0)])
def test_segmentation_accepts_thresholds_on_the_unit_boundary(thresholds):
    """1.0 is inclusive and small positive cut-offs are fine."""
    assert SegmentationConfig(overlap_thresholds=thresholds).overlap_thresholds == thresholds


# ---------------------------------------------------------------------------
# PipelineConfig
# ---------------------------------------------------------------------------


def test_pipeline_defaults_are_the_stage_defaults():
    """PipelineConfig composes the default configuration of all three stages."""
    config = PipelineConfig()
    assert config.foreground == ForegroundConfig()
    assert config.detection == DetectionConfig()
    assert config.segmentation == SegmentationConfig()


def test_pipeline_defaults_are_fresh_objects_per_instance():
    """Each PipelineConfig builds its own stage configs (default_factory, not a shared default)."""
    first = PipelineConfig()
    second = PipelineConfig()
    assert first.foreground is not second.foreground
    assert first.detection is not second.detection
    assert first.segmentation is not second.segmentation


def test_pipeline_keeps_supplied_stage_configs():
    """Explicit stage configs are stored unchanged and by identity."""
    foreground = ForegroundConfig(blur_kernel_size=7)
    detection = DetectionConfig(neighborhood_size=9)
    segmentation = SegmentationConfig(intensity_threshold=3)
    config = PipelineConfig(
        foreground=foreground,
        detection=detection,
        segmentation=segmentation,
    )
    assert config.foreground is foreground
    assert config.detection is detection
    assert config.segmentation is segmentation
    assert config == PipelineConfig(foreground, detection, segmentation)


# ---------------------------------------------------------------------------
# Immutability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("factory", "field"),
    [
        (ForegroundConfig, "blur_kernel_size"),
        (ForegroundConfig, "close_iterations"),
        (DetectionConfig, "boundary_lower"),
        (DetectionConfig, "min_distance_value"),
        (SegmentationConfig, "intensity_threshold"),
        (SegmentationConfig, "overlap_thresholds"),
        (PipelineConfig, "foreground"),
    ],
)
def test_configs_are_frozen(factory, field):
    """Assigning to any field of a constructed config raises FrozenInstanceError."""
    config = factory()
    with pytest.raises(FrozenInstanceError, match=f"^cannot assign to field '{field}'$"):
        setattr(config, field, getattr(config, field))


@pytest.mark.parametrize("factory", CONFIG_CLASSES)
def test_configs_are_slotted(factory):
    """Configs use __slots__, so they carry no per-instance __dict__."""
    assert factory.__slots__ == tuple(factory.__dataclass_fields__)
    assert not hasattr(factory(), "__dict__")


# ---------------------------------------------------------------------------
# arrays.ensure_2d
# ---------------------------------------------------------------------------


def test_invalid_array_error_is_a_value_error():
    """InvalidArrayError stays catchable as ValueError for callers that only expect that."""
    assert issubclass(InvalidArrayError, ValueError)


@pytest.mark.parametrize("shape", [(1, 1), (3, 4), (0, 0)])
def test_ensure_2d_accepts_two_dimensional_arrays(shape):
    """Any 2-D array passes, including a degenerate empty one."""
    ensure_2d(np.zeros(shape, dtype=np.uint8), "grid")  # must not raise


@pytest.mark.parametrize("shape", [(3,), (2, 2, 3), (), (1, 1, 1, 1)])
def test_ensure_2d_rejects_other_dimensionalities(shape):
    """Non-2-D input raises InvalidArrayError quoting the name and actual shape."""
    array = np.zeros(shape, dtype=np.uint8)
    pattern = f"^grid must be a 2-D array, got shape {re.escape(str(shape))}$"
    with pytest.raises(InvalidArrayError, match=pattern):
        ensure_2d(array, "grid")


# ---------------------------------------------------------------------------
# arrays.ensure_color_image
# ---------------------------------------------------------------------------


def test_ensure_color_image_accepts_bgr_uint8():
    """A (H, W, 3) uint8 array is the accepted colour-image form."""
    ensure_color_image(np.zeros((4, 5, 3), dtype=np.uint8))  # must not raise


@pytest.mark.parametrize("shape", [(4, 5), (4, 5, 1), (4, 5, 4), (3,)])
def test_ensure_color_image_rejects_wrong_shape(shape):
    """Anything that is not three-channel is rejected before the dtype check."""
    array = np.zeros(shape, dtype=np.uint8)
    pattern = (
        f"^image must have shape {re.escape('(height, width, 3)')}, got {re.escape(str(shape))}$"
    )
    with pytest.raises(InvalidArrayError, match=pattern):
        ensure_color_image(array)


@pytest.mark.parametrize("dtype", [np.float32, np.int32, np.uint16])
def test_ensure_color_image_rejects_wrong_dtype(dtype):
    """A correctly shaped but non-uint8 image is rejected, naming the actual dtype."""
    array = np.zeros((2, 2, 3), dtype=dtype)
    pattern = f"^image must have dtype uint8, got {np.dtype(dtype).name}$"
    with pytest.raises(InvalidArrayError, match=pattern):
        ensure_color_image(array)


def test_ensure_color_image_uses_the_supplied_name():
    """The caller-supplied name replaces the default 'image' in the message."""
    with pytest.raises(InvalidArrayError, match=r"^overlay must have shape"):
        ensure_color_image(np.zeros((2, 2), dtype=np.uint8), "overlay")


# ---------------------------------------------------------------------------
# arrays.ensure_binary_mask
# ---------------------------------------------------------------------------


def test_ensure_binary_mask_accepts_zeros_and_ones():
    """A 2-D array whose only values are 0 and 1 passes."""
    mask = np.array([[0, 1, 1], [1, 0, 0]], dtype=np.uint8)
    ensure_binary_mask(mask)  # must not raise


def test_ensure_binary_mask_accepts_empty_mask():
    """An empty 2-D mask short-circuits the value check instead of failing."""
    ensure_binary_mask(np.zeros((0, 0), dtype=np.uint8))  # must not raise


def test_ensure_binary_mask_accepts_boolean_mask():
    """Booleans compare equal to 0/1, so a bool mask is accepted (no dtype check)."""
    ensure_binary_mask(np.array([[True, False], [False, True]]))  # must not raise


def test_ensure_binary_mask_rejects_non_2d_input():
    """The 2-D check runs first, so a 3-D mask reports the dimensionality error."""
    array = np.zeros((2, 2, 3), dtype=np.uint8)
    pattern = f"^mask must be a 2-D array, got shape {re.escape('(2, 2, 3)')}$"
    with pytest.raises(InvalidArrayError, match=pattern):
        ensure_binary_mask(array)


def test_ensure_binary_mask_rejects_non_binary_values():
    """A mask holding 255 (a raw OpenCV mask) is rejected with the offending values listed."""
    mask = np.array([[0, 255], [255, 0]], dtype=np.uint8)
    pattern = f"^mask must contain only 0 and 1, found values such as {re.escape('[0, 255]')}$"
    with pytest.raises(InvalidArrayError, match=pattern):
        ensure_binary_mask(mask)


def test_ensure_binary_mask_lists_at_most_five_unique_values():
    """The message truncates to the five smallest unique values."""
    mask = np.arange(10, dtype=np.uint8).reshape(2, 5)
    listed = re.escape("[0, 1, 2, 3, 4]")
    pattern = f"^labels must contain only 0 and 1, found values such as {listed}$"
    with pytest.raises(InvalidArrayError, match=pattern):
        ensure_binary_mask(mask, "labels")


# ---------------------------------------------------------------------------
# arrays.ensure_same_shape
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(2, 3), (7,), (2, 2, 3)])
def test_ensure_same_shape_accepts_identical_shapes(shape):
    """Identical shapes pass regardless of dimensionality or dtype."""
    first = np.zeros(shape, dtype=np.uint8)
    second = np.ones(shape, dtype=np.float32)
    ensure_same_shape(first, second, "truth", "predicted")  # must not raise


@pytest.mark.parametrize(
    ("first_shape", "second_shape"),
    [((2, 3), (3, 2)), ((2, 3), (2, 3, 1)), ((4, 4), (4, 5))],
)
def test_ensure_same_shape_rejects_mismatched_shapes(first_shape, second_shape):
    """Mismatched shapes raise, quoting both names and both shapes in order."""
    first = np.zeros(first_shape, dtype=np.uint8)
    second = np.zeros(second_shape, dtype=np.uint8)
    pattern = (
        "^truth and predicted must have the same shape, "
        f"got {re.escape(str(first_shape))} and {re.escape(str(second_shape))}$"
    )
    with pytest.raises(InvalidArrayError, match=pattern):
        ensure_same_shape(first, second, "truth", "predicted")


# ---------------------------------------------------------------------------
# arrays.ensure_odd_positive
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [1, 3, 5, 7, 99])
def test_ensure_odd_positive_accepts_positive_odd_integers(value):
    """Positive odd values are exactly the accepted set."""
    ensure_odd_positive(value, "kernel")  # must not raise


@pytest.mark.parametrize("value", [0, 2, 4, 256, -1, -2, -3])
def test_ensure_odd_positive_rejects_even_zero_and_negative(value):
    """Even, zero and negative values all raise ValueError naming the parameter."""
    pattern = f"^kernel must be a positive odd integer, got {value}$"
    with pytest.raises(ValueError, match=pattern):
        ensure_odd_positive(value, "kernel")


def test_ensure_odd_positive_raises_plain_value_error():
    """The kernel check raises ValueError itself, not the array-specific subclass."""
    with pytest.raises(ValueError, match="positive odd integer") as excinfo:
        ensure_odd_positive(2, "kernel")
    assert not isinstance(excinfo.value, InvalidArrayError)
