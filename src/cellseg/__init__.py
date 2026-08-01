"""Detect and segment cells in brightfield micrographs of the CAMA-1 cell line.

The pipeline runs in three stages, each available as a standalone function:

1. :func:`~cellseg.foreground.compute_foreground_mask` separates cells from
   background with Otsu thresholding and a morphological clean-up pass.
2. :func:`~cellseg.detection.detect_cells` places one seed per cell at the peaks
   of a boundary-aware distance transform.
3. :func:`~cellseg.segmentation.region_growing` grows an intensity-homogeneous
   region outwards from each seed.

Example:
    >>> from pathlib import Path
    >>> from cellseg import discover_samples, process_sample
    >>> sample = discover_samples(Path("data"))[0]  # doctest: +SKIP
    >>> result = process_sample(sample)  # doctest: +SKIP
    >>> result.foreground_metrics.f1  # doctest: +SKIP
    0.683...
"""

from __future__ import annotations

__version__ = "1.0.0"

from cellseg.arrays import InvalidArrayError
from cellseg.config import (
    DetectionConfig,
    ForegroundConfig,
    PipelineConfig,
    SegmentationConfig,
)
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
from cellseg.detection import DetectionResult, compute_distance_transform, detect_cells
from cellseg.foreground import compute_foreground_mask, compute_foreground_mask_from_color
from cellseg.metrics import (
    OverlapMetrics,
    PrecisionRecallF1,
    detection_metrics,
    overlap_metrics,
    pixel_metrics,
)
from cellseg.pipeline import SampleResult, process_sample, run_pipeline
from cellseg.segmentation import region_growing

__all__ = [
    "DatasetError",
    "DetectionConfig",
    "DetectionResult",
    "ForegroundConfig",
    "InvalidArrayError",
    "OverlapMetrics",
    "PipelineConfig",
    "PrecisionRecallF1",
    "Sample",
    "SampleResult",
    "SegmentationConfig",
    "__version__",
    "compute_distance_transform",
    "compute_foreground_mask",
    "compute_foreground_mask_from_color",
    "detect_cells",
    "detection_metrics",
    "discover_samples",
    "load_binary_mask",
    "load_image",
    "load_label_map",
    "overlap_metrics",
    "pixel_metrics",
    "process_sample",
    "region_growing",
    "run_pipeline",
    "to_grayscale",
    "to_rgb",
]
