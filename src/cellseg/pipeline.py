"""End-to-end orchestration of the three pipeline stages.

This module owns the "what runs in which order" logic and nothing else: the
individual stages remain independently importable and testable, and the CLI is
a thin argument-parsing layer on top of :func:`run_pipeline`.

Samples without ground truth are processed exactly the same way, minus scoring,
so the same code path serves both evaluation and prediction on new images.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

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
from cellseg.export import ExportFormat, save_label_maps, save_mask
from cellseg.foreground import compute_foreground_mask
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
from cellseg.segmentation import segment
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
LABELS_SUBDIR = "labels"
SUMMARY_FILENAME = "results.png"
METRICS_FILENAME = "metrics.json"


@dataclass(frozen=True, slots=True)
class SampleResult:
    """Everything produced for a single image.

    The four metric fields are ``None`` when the sample carries no ground truth,
    which is the normal case for prediction runs.

    Attributes:
        sample: The dataset entry this result came from.
        image_rgb: The source image in RGB order, kept for visualisation.
        foreground_mask: Stage 1 output.
        locations: Stage 2 output, as ``(x, y)`` cell centres.
        segmentation: Stage 3 output label map.
        region_count: Number of distinct regions in ``segmentation``.
        foreground_metrics: Pixel-level score for stage 1, if scored.
        detection_metrics: Cell-level score for stage 2, if scored.
        annotated_detection_metrics: Stage 2 score ignoring detections that land
            on annotated foreground belonging to no labelled cell, if scored.
        overlap_metrics: Region-level score for stage 3, if scored.
        duration_seconds: Wall-clock time spent processing this sample.
    """

    sample: Sample
    image_rgb: ColorImage
    foreground_mask: BinaryMask
    locations: tuple[Point, ...]
    segmentation: LabelMap
    region_count: int
    foreground_metrics: PrecisionRecallF1 | None
    detection_metrics: PrecisionRecallF1 | None
    annotated_detection_metrics: PrecisionRecallF1 | None
    overlap_metrics: OverlapMetrics | None
    duration_seconds: float

    @property
    def scored(self) -> bool:
        """Whether metrics were computed for this sample."""
        return self.foreground_metrics is not None

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary of this sample's results."""
        payload: dict[str, Any] = {
            "name": self.sample.name,
            "image": str(self.sample.image_path),
            "detected_cells": len(self.locations),
            "segmented_regions": self.region_count,
            "duration_seconds": round(self.duration_seconds, 3),
            "scored": self.scored,
        }
        if self.foreground_metrics is not None:
            payload["foreground"] = self.foreground_metrics.as_dict()
        if self.detection_metrics is not None:
            payload["detection"] = self.detection_metrics.as_dict()
        if self.annotated_detection_metrics is not None:
            payload["detection_annotated_only"] = self.annotated_detection_metrics.as_dict()
        if self.overlap_metrics is not None:
            payload["segmentation"] = self.overlap_metrics.as_dict()
            payload["annotated_cells"] = self.overlap_metrics.reference_region_count
        return payload


@dataclass(frozen=True, slots=True)
class DatasetSummary:
    """Mean and spread of each headline metric across every scored sample.

    Attributes:
        scored_samples: How many samples contributed to the aggregates.
        foreground_f1: Aggregate stage-1 F-score.
        detection_f1: Aggregate stage-2 F-score.
        dice: Aggregate Dice share, one entry per overlap threshold.
        iou: Aggregate IoU share, one entry per overlap threshold.
        thresholds: The overlap thresholds ``dice`` and ``iou`` correspond to.
    """

    scored_samples: int
    foreground_f1: Aggregate
    detection_f1: Aggregate
    dice: tuple[Aggregate, ...]
    iou: tuple[Aggregate, ...]
    thresholds: tuple[float, ...]

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view of the aggregates."""
        payload: dict[str, Any] = {
            "scored_samples": self.scored_samples,
            "foreground_f1": self.foreground_f1.as_dict(),
            "detection_f1": self.detection_f1.as_dict(),
        }
        for threshold, dice, iou in zip(self.thresholds, self.dice, self.iou, strict=True):
            payload[f"dice@{threshold}"] = dice.as_dict()
            payload[f"iou@{threshold}"] = iou.as_dict()
        return payload


def summarise(results: Sequence[SampleResult]) -> DatasetSummary | None:
    """Aggregate the headline metrics across every scored sample.

    Args:
        results: Processed samples, scored or not.

    Returns:
        The aggregates, or ``None`` when no sample carried ground truth.
    """
    scored = [r for r in results if r.overlap_metrics is not None]
    if not scored:
        return None
    thresholds = scored[0].overlap_metrics.thresholds  # type: ignore[union-attr]
    dice = tuple(
        aggregate_scores([r.overlap_metrics.dice[i] for r in scored])  # type: ignore[union-attr]
        for i in range(len(thresholds))
    )
    iou = tuple(
        aggregate_scores([r.overlap_metrics.iou[i] for r in scored])  # type: ignore[union-attr]
        for i in range(len(thresholds))
    )
    return DatasetSummary(
        scored_samples=len(scored),
        foreground_f1=aggregate_scores([r.foreground_metrics.f1 for r in scored]),  # type: ignore[union-attr]
        detection_f1=aggregate_scores([r.detection_metrics.f1 for r in scored]),  # type: ignore[union-attr]
        dice=dice,
        iou=iou,
        thresholds=thresholds,
    )


def process_sample(sample: Sample, config: PipelineConfig | None = None) -> SampleResult:
    """Run all three stages on one image, scoring them when ground truth exists.

    Args:
        sample: Image and optional ground-truth paths to process.
        config: Stage settings. Defaults to :class:`~cellseg.config.PipelineConfig`.

    Returns:
        The stage outputs, with metrics when the sample is annotated.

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
    detection = detect_cells(image, foreground_mask, config.detection)
    segmentation = segment(
        image,
        gray,
        foreground_mask,
        detection.locations,
        config.segmentation,
    )
    region_count = int(np.count_nonzero(np.unique(segmentation)))

    foreground_score: PrecisionRecallF1 | None = None
    detection_score: PrecisionRecallF1 | None = None
    annotated_score: PrecisionRecallF1 | None = None
    overlap_score: OverlapMetrics | None = None

    if sample.has_ground_truth:
        assert sample.gold_mask_path is not None  # noqa: S101 - narrowed by has_ground_truth
        assert sample.gold_cells_path is not None  # noqa: S101
        reference_mask = load_binary_mask(sample.gold_mask_path)
        reference_cells = load_label_map(sample.gold_cells_path)

        foreground_score = pixel_metrics(foreground_mask, reference_mask)
        detection_score = detection_metrics(detection.locations, reference_cells)
        annotated_score = detection_metrics_annotated(
            detection.locations, reference_cells, reference_mask
        )
        overlap_score = overlap_metrics(
            segmentation,
            reference_cells,
            config.segmentation.overlap_thresholds,
        )
        logger.info("  foreground   %s", foreground_score)
        logger.info("  detection    %s (%d centres)", detection_score, len(detection))
        logger.info("  segmentation %s", overlap_score)
    else:
        logger.info(
            "  %d centres, %d regions (no ground truth, not scored)",
            len(detection),
            region_count,
        )

    return SampleResult(
        sample=sample,
        image_rgb=to_rgb(image),
        foreground_mask=foreground_mask,
        locations=detection.locations,
        segmentation=segmentation,
        region_count=region_count,
        foreground_metrics=foreground_score,
        detection_metrics=detection_score,
        annotated_detection_metrics=annotated_score,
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


def write_sample_data(
    result: SampleResult,
    output_dir: Path,
    formats: Sequence[ExportFormat],
) -> list[Path]:
    """Write one sample's mask and label map as machine-readable data.

    Args:
        result: Processed sample to export.
        output_dir: Root output directory.
        formats: Label-map formats to write. Empty means write nothing.

    Returns:
        Every path written, in the order written.
    """
    if not formats:
        return []
    written = save_label_maps(
        result.segmentation,
        output_dir / LABELS_SUBDIR,
        result.sample.name,
        formats,
    )
    written.append(
        save_mask(
            result.foreground_mask,
            output_dir / LABELS_SUBDIR / f"{result.sample.name}_mask.png",
        )
    )
    return written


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


def write_metrics_report(
    results: Sequence[SampleResult],
    output_dir: Path,
    config: PipelineConfig | None = None,
) -> Path:
    """Write every sample's results, plus dataset aggregates, as JSON.

    Args:
        results: Processed samples to report on.
        output_dir: Directory to write ``metrics.json`` into.
        config: Configuration the run used, recorded for reproducibility.

    Returns:
        The path that was written.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / METRICS_FILENAME
    payload: dict[str, Any] = {"samples": [result.as_dict() for result in results]}
    summary = summarise(results)
    if summary is not None:
        payload["summary"] = summary.as_dict()
    if config is not None:
        payload["config"] = {
            "foreground": {
                "fill_holes": config.foreground.fill_holes,
                "closing_kernel_size": config.foreground.closing_kernel_size,
                "blur_kernel_size": config.foreground.blur_kernel_size,
                "morph_kernel_size": config.foreground.morph_kernel_size,
            },
            "detection": {
                "min_separation": config.detection.min_separation,
                "min_distance_value": config.detection.min_distance_value,
                "neighborhood_size": config.detection.neighborhood_size,
                "boundary_lower": config.detection.boundary_lower,
            },
            "segmentation": {
                "method": str(config.segmentation.method),
                "intensity_threshold": config.segmentation.intensity_threshold,
            },
        }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    logger.debug("Wrote metrics report %s", path)
    return path


def _resolve_workers(workers: int) -> int:
    """Clamp a requested worker count to something runnable.

    Args:
        workers: Requested workers; ``0`` means "one per CPU".

    Returns:
        At least 1, never more than the CPU count.

    Raises:
        ValueError: If ``workers`` is negative.
    """
    if workers < 0:
        msg = f"workers must be non-negative, got {workers}"
        raise ValueError(msg)
    available = os.cpu_count() or 1
    return min(available, workers) if workers else available


def run_pipeline(
    samples: Iterable[Sample],
    output_dir: Path,
    config: PipelineConfig | None = None,
    *,
    write_figures: bool = True,
    export_formats: Sequence[ExportFormat] = (),
    workers: int = 1,
) -> list[SampleResult]:
    """Process every sample, then write figures, data exports and the report.

    Args:
        samples: Dataset entries to process.
        output_dir: Directory that receives figures, exports and ``metrics.json``.
        config: Stage settings. Defaults to :class:`~cellseg.config.PipelineConfig`.
        write_figures: Set to ``False`` to skip rendering, which is much faster
            when only the numbers are wanted.
        export_formats: Label-map formats to write alongside the figures.
        workers: Number of worker processes. ``1`` runs in-process, ``0`` uses
            one worker per CPU.

    Returns:
        One result per sample, in input order.

    Raises:
        ValueError: If ``samples`` is empty or ``workers`` is negative.
    """
    config = config or PipelineConfig()
    pending = list(samples)
    if not pending:
        msg = "No samples were provided to the pipeline"
        raise ValueError(msg)

    worker_count = _resolve_workers(workers)
    if worker_count > 1 and len(pending) > 1:
        logger.info("Processing %d samples across %d workers", len(pending), worker_count)
        with ProcessPoolExecutor(max_workers=worker_count) as pool:
            results = list(pool.map(process_sample, pending, [config] * len(pending)))
    else:
        results = [process_sample(sample, config) for sample in pending]

    for result in results:
        if write_figures:
            write_sample_figures(result, output_dir)
        write_sample_data(result, output_dir, export_formats)

    if write_figures:
        summary_path = write_summary_figure(results, output_dir)
        logger.info("Wrote summary figure %s", summary_path)
    write_metrics_report(results, output_dir, config)
    return results


def format_metrics_table(results: Sequence[SampleResult]) -> str:
    """Render a fixed-width summary of every sample's results.

    Unscored samples are reported with their detection and region counts only,
    since there is no ground truth to compare against.

    Args:
        results: Processed samples to tabulate.

    Returns:
        A multi-line string suitable for printing to a terminal.
    """
    if not results:
        return "No samples processed."

    name_width = max(len("sample"), *(len(result.sample.name) for result in results))
    scored = [r for r in results if r.scored]
    lines: list[str] = []

    if not scored:
        lines.append("Prediction (no ground truth)")
        lines.append(f"  {'sample':<{name_width}}     centres     regions")
        lines.extend(
            f"  {result.sample.name:<{name_width}}  "
            f"{len(result.locations):>10}  {result.region_count:>10}"
            for result in results
        )
        return "\n".join(lines)

    def _prf_block(title: str, pick: str) -> None:
        lines.append(title)
        lines.append(f"  {'sample':<{name_width}}  precision     recall    f-score")
        for result in scored:
            score = getattr(result, pick)
            lines.append(
                f"  {result.sample.name:<{name_width}}  "
                f"{score.precision:>9.3f}  {score.recall:>9.3f}  {score.f1:>9.3f}"
            )
        lines.append("")

    _prf_block("Foreground (pixel level)", "foreground_metrics")
    _prf_block("Detection (cell level)", "detection_metrics")
    _prf_block(
        "Detection (ignoring annotated-but-unlabelled foreground)",
        "annotated_detection_metrics",
    )

    lines.append("Segmentation (region level)")
    thresholds = scored[0].overlap_metrics.thresholds  # type: ignore[union-attr]
    header = "  ".join(f"{f'dice@{t}':>10}  {f'iou@{t}':>9}" for t in thresholds)
    lines.append(f"  {'sample':<{name_width}}  {header}")
    for result in scored:
        overlap = result.overlap_metrics
        assert overlap is not None  # noqa: S101 - guaranteed by `scored`
        cells = "  ".join(
            f"{dice:>10.3f}  {iou:>9.3f}"
            for dice, iou in zip(overlap.dice, overlap.iou, strict=True)
        )
        lines.append(f"  {result.sample.name:<{name_width}}  {cells}")

    summary = summarise(results)
    if summary is not None and summary.scored_samples > 1:
        lines.append("")
        lines.append(f"Dataset mean ± std over {summary.scored_samples} samples")
        lines.append(
            f"  foreground F   {summary.foreground_f1.mean:.3f} ± {summary.foreground_f1.std:.3f}"
        )
        lines.append(
            f"  detection F    {summary.detection_f1.mean:.3f} ± {summary.detection_f1.std:.3f}"
        )
        for threshold, dice, iou in zip(summary.thresholds, summary.dice, summary.iou, strict=True):
            lines.append(
                f"  dice@{threshold:<5}     {dice.mean:.3f} ± {dice.std:.3f}"
                f"      iou@{threshold:<5} {iou.mean:.3f} ± {iou.std:.3f}"
            )

    unscored = [r for r in results if not r.scored]
    if unscored:
        lines.append("")
        lines.append(f"Not scored (no ground truth): {', '.join(r.sample.name for r in unscored)}")

    return "\n".join(lines)
