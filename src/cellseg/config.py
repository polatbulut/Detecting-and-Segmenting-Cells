"""Immutable, validated configuration for each stage of the pipeline.

Every tunable constant that used to be a magic number or a default argument
lives here. The dataclasses are frozen so a configuration cannot drift once a
run has started, and each one validates its own invariants on construction so
bad values fail immediately rather than deep inside OpenCV.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from cellseg.arrays import ensure_odd_positive

_MAX_UINT8 = 255


@dataclass(frozen=True, slots=True)
class ForegroundConfig:
    """Parameters for Otsu-based foreground mask estimation.

    Attributes:
        blur_kernel_size: Side length of the Gaussian blur kernel applied before
            thresholding. Must be a positive odd integer.
        morph_kernel_size: Side length of the elliptical structuring element used
            for the opening and closing passes. Must be a positive odd integer.
        open_iterations: Number of morphological opening iterations, which remove
            small bright speckles.
        close_iterations: Number of morphological closing iterations, which fill
            small holes inside the foreground.
    """

    blur_kernel_size: int = 5
    morph_kernel_size: int = 3
    open_iterations: int = 1
    close_iterations: int = 1

    def __post_init__(self) -> None:
        """Validate kernel sizes and iteration counts.

        Raises:
            ValueError: If a kernel size is not a positive odd integer, or an
                iteration count is negative.
        """
        ensure_odd_positive(self.blur_kernel_size, "blur_kernel_size")
        ensure_odd_positive(self.morph_kernel_size, "morph_kernel_size")
        if self.open_iterations < 0:
            msg = f"open_iterations must be non-negative, got {self.open_iterations}"
            raise ValueError(msg)
        if self.close_iterations < 0:
            msg = f"close_iterations must be non-negative, got {self.close_iterations}"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class DetectionConfig:
    """Parameters for distance-transform based cell centre detection.

    Cell boundaries in the CAMA-1 images appear as near-white ridges. Excluding
    them from the distance transform makes each cell interior a separate basin,
    so the transform peaks at cell centres.

    Attributes:
        boundary_lower: Inclusive lower bound of the BGR range treated as a cell
            boundary.
        boundary_upper: Inclusive upper bound of the BGR range treated as a cell
            boundary.
        smoothing_kernel_size: Side length of the Gaussian kernel applied to the
            distance transform. Must be a positive odd integer.
        neighborhood_size: Side length of the maximum-filter window used to find
            local maxima. Must be a positive odd integer.
        min_distance_value: Minimum smoothed distance value for a local maximum
            to be accepted as a cell centre. Suppresses peaks in thin slivers.
    """

    boundary_lower: int = 240
    boundary_upper: int = _MAX_UINT8
    smoothing_kernel_size: int = 5
    neighborhood_size: int = 3
    min_distance_value: float = 5.0

    def __post_init__(self) -> None:
        """Validate the boundary intensity range and kernel sizes.

        Raises:
            ValueError: If the boundary range is outside 0-255 or inverted, if a
                kernel size is not a positive odd integer, or if
                ``min_distance_value`` is negative.
        """
        for name, value in (
            ("boundary_lower", self.boundary_lower),
            ("boundary_upper", self.boundary_upper),
        ):
            if not 0 <= value <= _MAX_UINT8:
                msg = f"{name} must be within [0, {_MAX_UINT8}], got {value}"
                raise ValueError(msg)
        if self.boundary_lower > self.boundary_upper:
            msg = (
                f"boundary_lower ({self.boundary_lower}) must not exceed "
                f"boundary_upper ({self.boundary_upper})"
            )
            raise ValueError(msg)
        ensure_odd_positive(self.smoothing_kernel_size, "smoothing_kernel_size")
        ensure_odd_positive(self.neighborhood_size, "neighborhood_size")
        if self.min_distance_value < 0:
            msg = f"min_distance_value must be non-negative, got {self.min_distance_value}"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class SegmentationConfig:
    """Parameters for seeded region-growing segmentation.

    Attributes:
        intensity_threshold: Maximum absolute grayscale difference between a
            candidate pixel and its region's seed for the pixel to be absorbed.
        overlap_thresholds: Dice/IoU cut-offs at which segmentation quality is
            reported.
    """

    intensity_threshold: int = 20
    overlap_thresholds: tuple[float, ...] = (0.5, 0.75, 0.9)

    def __post_init__(self) -> None:
        """Validate the intensity threshold and overlap cut-offs.

        Raises:
            ValueError: If ``intensity_threshold`` is negative, or if
                ``overlap_thresholds`` is empty or holds values outside (0, 1].
        """
        if self.intensity_threshold < 0:
            msg = f"intensity_threshold must be non-negative, got {self.intensity_threshold}"
            raise ValueError(msg)
        if not self.overlap_thresholds:
            msg = "overlap_thresholds must not be empty"
            raise ValueError(msg)
        for threshold in self.overlap_thresholds:
            if not 0 < threshold <= 1:
                msg = f"overlap thresholds must lie in (0, 1], got {threshold}"
                raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Full configuration for one end-to-end pipeline run.

    Attributes:
        foreground: Stage 1 (foreground mask) parameters.
        detection: Stage 2 (cell centre detection) parameters.
        segmentation: Stage 3 (region growing) parameters.
    """

    foreground: ForegroundConfig = field(default_factory=ForegroundConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
