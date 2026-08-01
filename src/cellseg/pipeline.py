"""End-to-end orchestration of the three pipeline stages.

This module owns the "what runs in which order" logic and nothing else: the
individual stages remain independently importable and testable, and the CLI is
a thin argument-parsing layer on top of :func:`run_pipeline`.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cellseg.arrays import BinaryMask, ColorImage, LabelMap, Point
from cellseg.config import PipelineConfig
from cellseg.dataset import (
    Sample,
    load_binary_mask,
    load_image,
    load_label_map,
    to_grayscale,
    to_rgb,
)
from cellseg.detection import detect_cells
from cellseg.foreground import compute_foreground_mask
from cellseg.metrics import (
    OverlapMetrics,
    PrecisionRecallF1,
    detection_metrics,
    overlap_metrics,
    pixel_metrics,
)
from cellseg.segmentation import region_growing
from cellseg.visualization import (
    render_detections,
    render_foreground_mask,
    render_segmentation,
    render_summary_grid,
    save_figure,
)

logger = logging.getLogger(__name__)

FOREGROUND_SUBDIR = "foreground"
DETECTION_SUBDIR = "detections"
SEGMENTATION_SUBDIR = "segmentation"
SUMMARY_FILENAME = "results.png"
METRICS_FILENAME = "metrics.json"


@dataclass(frozen=True, slots=True)
class SampleResult:
    """Everything produced for a single image.

    Attributes:
        sample: The dataset entry this result came from.
        image_rgb: The source image in RGB order, kept for visualisation.
        foreground_mask: Stage 1 output.
        locations: Stage 2 output, as ``(x, y)`` cell centres.
        segmentation: Stage 3 output label map.
        foreground_metrics: Pixel-level score for stage 1.
        detection_metrics: Cell-level score for stage 2.
        overlap_metrics: Region-level score for stage 3.
        duration_seconds: Wall-clock time spent processing this sample.
    """

    sample: Sample
    image_rgb: ColorImage
    foreground_mask: BinaryMask
    locations: tuple[Point, ...]
    segmentation: LabelMap
    foreground_metrics: PrecisionRecallF1
    detection_metrics: PrecisionRecallF1
    overlap_metrics: OverlapMetrics
    duration_seconds: float

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary of this sample's scores."""
        return {
            "name": self.sample.name,
            "image": str(self.sample.image_path),
            "detected_cells": len(self.locations),
            "segmented_regions": self.overlap_metrics.predicted_region_count,
            "annotated_cells": self.overlap_metrics.reference_region_count,
            "duration_seconds": round(self.duration_seconds, 3),
            "foreground": self.foreground_metrics.as_dict(),
            "detection": self.detection_metrics.as_dict(),
            "segmentation": self.overlap_metrics.as_dict(),
        }


def process_sample(sample: Sample, config: PipelineConfig | None = None) -> SampleResult:
    """Run all three stages on one image and score each of them.

    Args:
        sample: Image and ground-truth paths to process.
        config: Stage settings. Defaults to :class:`~cellseg.config.PipelineConfig`.

    Returns:
        The stage outputs together with their metrics.

    Raises:
        DatasetError: If the image or an annotation file cannot be read.
        InvalidArrayError: If an annotation's shape disagrees with the image.
    """
    config = config or PipelineConfig()
    started = time.perf_counter()
    logger.info("Processing %s", sample.name)

    image = load_image(sample.image_path)
    gray = to_grayscale(image)

    foreground_mask = compute_foreground_mask(gray, config.foreground)
    reference_mask = load_binary_mask(sample.gold_mask_path)
    foreground_score = pixel_metrics(foreground_mask, reference_mask)
    logger.info("  foreground  %s", foreground_score)

    detection = detect_cells(image, foreground_mask, config.detection)
    reference_cells = load_label_map(sample.gold_cells_path)
    detection_score = detection_metrics(detection.locations, reference_cells)
    logger.info("  detection   %s (%d centres)", detection_score, len(detection))

    segmentation = region_growing(
        gray,
        foreground_mask,
        detection.locations,
        config.segmentation,
    )
    overlap_score = overlap_metrics(
        segmentation,
        reference_cells,
        config.segmentation.overlap_thresholds,
    )
    logger.info("  segmentation %s", overlap_score)

    return SampleResult(
        sample=sample,
        image_rgb=to_rgb(image),
        foreground_mask=foreground_mask,
        locations=detection.locations,
        segmentation=segmentation,
        foreground_metrics=foreground_score,
        detection_metrics=detection_score,
        overlap_metrics=overlap_score,
        duration_seconds=time.perf_counter() - started,
    )


def write_sample_figures(result: SampleResult, output_dir: Path, dpi: int = 150) -> None:
    """Write the three per-stage figures for one sample.

    Args:
        result: Processed sample to visualise.
        output_dir: Root output directory; stage subdirectories are created
            underneath it.
        dpi: Output resolution in dots per inch.
    """
    name = result.sample.name

    figure = render_foreground_mask(result.foreground_mask, f"{name} — foreground mask")
    save_figure(figure, output_dir / FOREGROUND_SUBDIR / f"{name}.png", dpi)

    figure = render_detections(result.image_rgb, result.locations, f"{name} — cell centres")
    save_figure(figure, output_dir / DETECTION_SUBDIR / f"{name}.png", dpi)

    figure = render_segmentation(result.segmentation, f"{name} — segmentation")
    save_figure(figure, output_dir / SEGMENTATION_SUBDIR / f"{name}.png", dpi)


def write_summary_figure(
    results: Sequence[SampleResult],
    output_dir: Path,
    dpi: int = 100,
) -> Path:
    """Write the combined grid figure covering every sample.

    Args:
        results: Processed samples, one per row.
        output_dir: Directory to write ``results.png`` into.
        dpi: Output resolution in dots per inch.

    Returns:
        The path that was written.

    Raises:
        ValueError: If ``results`` is empty.
    """
    figure = render_summary_grid(
        names=[result.sample.name for result in results],
        masks=[result.foreground_mask for result in results],
        images_rgb=[result.image_rgb for result in results],
        locations=[result.locations for result in results],
        segmentations=[result.segmentation for result in results],
    )
    path = output_dir / SUMMARY_FILENAME
    save_figure(figure, path, dpi)
    return path


def write_metrics_report(results: Sequence[SampleResult], output_dir: Path) -> Path:
    """Write every sample's metrics to a machine-readable JSON report.

    Args:
        results: Processed samples to report on.
        output_dir: Directory to write ``metrics.json`` into.

    Returns:
        The path that was written.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / METRICS_FILENAME
    payload = {"samples": [result.as_dict() for result in results]}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    logger.debug("Wrote metrics report %s", path)
    return path


def run_pipeline(
    samples: Iterable[Sample],
    output_dir: Path,
    config: PipelineConfig | None = None,
    *,
    write_figures: bool = True,
) -> list[SampleResult]:
    """Process every sample, then write figures and the metrics report.

    Args:
        samples: Dataset entries to process.
        output_dir: Directory that receives figures and ``metrics.json``.
        config: Stage settings. Defaults to :class:`~cellseg.config.PipelineConfig`.
        write_figures: Set to ``False`` to compute metrics only, which is much
            faster when the images are not needed.

    Returns:
        One result per sample, in input order.

    Raises:
        ValueError: If ``samples`` is empty.
    """
    config = config or PipelineConfig()
    results: list[SampleResult] = []

    for sample in samples:
        result = process_sample(sample, config)
        results.append(result)
        if write_figures:
            write_sample_figures(result, output_dir)

    if not results:
        msg = "No samples were provided to the pipeline"
        raise ValueError(msg)

    if write_figures:
        summary_path = write_summary_figure(results, output_dir)
        logger.info("Wrote summary figure %s", summary_path)
    write_metrics_report(results, output_dir)
    return results


def format_metrics_table(results: Sequence[SampleResult]) -> str:
    """Render a fixed-width summary table of every sample's scores.

    Args:
        results: Processed samples to tabulate.

    Returns:
        A multi-line string suitable for printing to a terminal.
    """
    if not results:
        return "No samples processed."

    lines: list[str] = []
    name_width = max(len("sample"), *(len(result.sample.name) for result in results))

    lines.append("Foreground (pixel level)")
    lines.append(f"  {'sample':<{name_width}}  precision     recall    f-score")
    for result in results:
        score = result.foreground_metrics
        lines.append(
            f"  {result.sample.name:<{name_width}}  "
            f"{score.precision:>9.3f}  {score.recall:>9.3f}  {score.f1:>9.3f}"
        )

    lines.append("")
    lines.append("Detection (cell level)")
    lines.append(f"  {'sample':<{name_width}}  precision     recall    f-score")
    for result in results:
        score = result.detection_metrics
        lines.append(
            f"  {result.sample.name:<{name_width}}  "
            f"{score.precision:>9.3f}  {score.recall:>9.3f}  {score.f1:>9.3f}"
        )

    lines.append("")
    lines.append("Segmentation (region level)")
    thresholds = results[0].overlap_metrics.thresholds
    header = "  ".join(f"{f'dice@{t}':>10}  {f'iou@{t}':>9}" for t in thresholds)
    lines.append(f"  {'sample':<{name_width}}  {header}")
    for result in results:
        overlap = result.overlap_metrics
        cells = "  ".join(
            f"{dice:>10.3f}  {iou:>9.3f}"
            for dice, iou in zip(overlap.dice, overlap.iou, strict=True)
        )
        lines.append(f"  {result.sample.name:<{name_width}}  {cells}")

    return "\n".join(lines)
