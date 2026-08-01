"""Detect and segment cells in brightfield micrographs of the CAMA-1 cell line.

The pipeline runs in three stages, each available as a standalone function:

1. :func:`~cellseg.foreground.compute_foreground_mask` separates cells from
   background with Otsu thresholding, then fills the hollow cell interiors that
   a membrane-only threshold leaves behind.
2. :func:`~cellseg.detection.detect_cells` places one seed per cell at the peaks
   of a boundary-aware distance transform, thinned by non-maximum suppression.
3. :func:`~cellseg.segmentation.segment` turns those seeds into labelled regions,
   by marker-controlled watershed or the original region growing.

The defaults describe the improved pipeline;
:meth:`~cellseg.config.PipelineConfig.legacy` reproduces the original algorithm.

Example:
    >>> from pathlib import Path
    >>> from cellseg import discover_samples, process_sample
    >>> sample = discover_samples(Path("data"))[0]  # doctest: +SKIP
    >>> result = process_sample(sample)  # doctest: +SKIP
    >>> result.foreground_metrics.f1  # doctest: +SKIP
    0.939...
"""

from __future__ import annotations

__version__ = "2.0.0"

from cellseg.arrays import InvalidArrayError
from cellseg.config import (
    ConfigError,
    DetectionConfig,
    ForegroundConfig,
    PipelineConfig,
    SegmentationConfig,
    SegmentationMethod,
)
from cellseg.dataset import (
    DatasetError,
    Sample,
    discover_images,
    discover_samples,
    load_binary_mask,
    load_image,
    load_label_map,
    to_grayscale,
    to_rgb,
)
from cellseg.detection import DetectionResult, compute_distance_transform, detect_cells
from cellseg.export import ExportFormat, save_label_map, save_label_maps, save_mask
from cellseg.foreground import compute_foreground_mask, compute_foreground_mask_from_color
from cellseg.metrics import (
    Aggregate,
    OverlapMetrics,
    PrecisionRecallF1,
    aggregate_scores,
    detection_metrics,
    detection_metrics_annotated,
    overlap_metrics,
    pixel_metrics,
)
from cellseg.pipeline import (
    DatasetSummary,
    SampleResult,
    process_sample,
    run_pipeline,
    summarise,
)
from cellseg.segmentation import region_growing, segment, watershed
from cellseg.sweep import SweepPoint, SweepResult, apply_overrides, run_sweep

__all__ = [
    "Aggregate",
    "ConfigError",
    "DatasetError",
    "DatasetSummary",
    "DetectionConfig",
    "DetectionResult",
    "ExportFormat",
    "ForegroundConfig",
    "InvalidArrayError",
    "OverlapMetrics",
    "PipelineConfig",
    "PrecisionRecallF1",
    "Sample",
    "SampleResult",
    "SegmentationConfig",
    "SegmentationMethod",
    "SweepPoint",
    "SweepResult",
    "__version__",
    "aggregate_scores",
    "apply_overrides",
    "compute_distance_transform",
    "compute_foreground_mask",
    "compute_foreground_mask_from_color",
    "detect_cells",
    "detection_metrics",
    "detection_metrics_annotated",
    "discover_images",
    "discover_samples",
    "load_binary_mask",
    "load_image",
    "load_label_map",
    "overlap_metrics",
    "pixel_metrics",
    "process_sample",
    "region_growing",
    "run_pipeline",
    "run_sweep",
    "save_label_map",
    "save_label_maps",
    "save_mask",
    "segment",
    "summarise",
    "to_grayscale",
    "to_rgb",
    "watershed",
]
