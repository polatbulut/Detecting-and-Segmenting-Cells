"""Evaluation metrics for all three pipeline stages.

The three stages are scored at different granularities — pixels, cell centres
and whole regions — but they share the same precision/recall/F-score vocabulary,
so the shared machinery lives here rather than being duplicated per stage.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cellseg.arrays import (
    BinaryMask,
    LabelMap,
    Point,
    ensure_2d,
    ensure_same_shape,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PrecisionRecallF1:
    """A precision/recall/F-score triple.

    Attributes:
        precision: Share of predictions that are correct, or 0.0 when nothing
            was predicted.
        recall: Share of ground-truth items that were found, or 0.0 when there
            is no ground truth.
        f1: Harmonic mean of precision and recall, or 0.0 when both are 0.
    """

    precision: float
    recall: float
    f1: float

    def as_dict(self) -> dict[str, float]:
        """Return the metrics as a JSON-serialisable mapping."""
        return {"precision": self.precision, "recall": self.recall, "f1": self.f1}

    def __str__(self) -> str:
        """Return a compact single-line rendering for log output."""
        return f"precision={self.precision:.3f} recall={self.recall:.3f} f1={self.f1:.3f}"


@dataclass(frozen=True, slots=True)
class OverlapMetrics:
    """Region-level segmentation quality at several overlap cut-offs.

    For every predicted region the best-matching ground-truth region is found,
    and the metric reports what share of predicted regions clear each cut-off.

    Attributes:
        thresholds: The Dice/IoU cut-offs that were evaluated.
        dice: Share of predicted regions whose best Dice score reaches the
            corresponding entry in ``thresholds``.
        iou: Share of predicted regions whose best IoU reaches the corresponding
            entry in ``thresholds``.
        predicted_region_count: Number of non-zero labels in the prediction.
        reference_region_count: Number of non-zero labels in the ground truth.
    """

    thresholds: tuple[float, ...]
    dice: tuple[float, ...]
    iou: tuple[float, ...]
    predicted_region_count: int
    reference_region_count: int

    def as_dict(self) -> dict[str, float]:
        """Return the per-threshold scores, keyed as ``dice@0.5``, ``iou@0.5`` and so on."""
        scores: dict[str, float] = {}
        for threshold, dice, iou in zip(self.thresholds, self.dice, self.iou, strict=True):
            scores[f"dice@{threshold}"] = dice
            scores[f"iou@{threshold}"] = iou
        return scores

    def __str__(self) -> str:
        """Return a compact single-line rendering for log output."""
        return " ".join(f"{key}={value:.3f}" for key, value in self.as_dict().items())


@dataclass(frozen=True, slots=True)
class Aggregate:
    """Summary of one metric across several samples.

    Attributes:
        mean: Arithmetic mean of the values.
        std: Population standard deviation (``ddof=0``), so a single value
            summarises as 0.0 rather than being undefined. The samples in hand
            *are* the whole set being described, not a draw from a larger
            population, so no sample correction is applied.
        count: Number of values that were aggregated.
    """

    mean: float
    std: float
    count: int

    def as_dict(self) -> dict[str, float]:
        """Return the summary as a JSON-serialisable mapping."""
        return {"mean": self.mean, "std": self.std, "count": self.count}

    def __str__(self) -> str:
        """Return a compact single-line rendering for log output."""
        return f"{self.mean:.3f} +/- {self.std:.3f} (n={self.count})"


def _precision_recall_f1(
    true_positives: int,
    false_positives: int,
    false_negatives: int,
) -> PrecisionRecallF1:
    """Build a :class:`PrecisionRecallF1` from raw counts, guarding zero denominators.

    Args:
        true_positives: Number of correct predictions.
        false_positives: Number of predictions with no matching ground truth.
        false_negatives: Number of ground-truth items that were missed.

    Returns:
        The corresponding precision, recall and F-score, using 0.0 wherever the
        denominator would be zero.
    """
    predicted = true_positives + false_positives
    actual = true_positives + false_negatives
    precision = true_positives / predicted if predicted else 0.0
    recall = true_positives / actual if actual else 0.0
    denominator = precision + recall
    f1 = 2 * precision * recall / denominator if denominator else 0.0
    return PrecisionRecallF1(precision=precision, recall=recall, f1=f1)


def pixel_metrics(predicted: BinaryMask, reference: BinaryMask) -> PrecisionRecallF1:
    """Score a foreground mask against ground truth, pixel by pixel.

    Args:
        predicted: An ``(H, W)`` estimated foreground mask; non-zero is
            foreground.
        reference: An ``(H, W)`` ground-truth foreground mask; non-zero is
            foreground.

    Returns:
        Pixel-level precision, recall and F-score.

    Raises:
        InvalidArrayError: If either mask is not 2-D or the shapes disagree.
    """
    ensure_2d(predicted, "predicted")
    ensure_2d(reference, "reference")
    ensure_same_shape(predicted, reference, "predicted", "reference")

    predicted_bool = predicted.astype(bool)
    reference_bool = reference.astype(bool)
    true_positives = int(np.count_nonzero(predicted_bool & reference_bool))
    false_positives = int(np.count_nonzero(predicted_bool & ~reference_bool))
    false_negatives = int(np.count_nonzero(~predicted_bool & reference_bool))
    return _precision_recall_f1(true_positives, false_positives, false_negatives)


def detection_metrics(
    locations: Sequence[Point],
    reference_labels: LabelMap,
) -> PrecisionRecallF1:
    """Score detected cell centres against an annotated label map.

    A ground-truth cell counts as a true positive only when *exactly one*
    detection lands inside it, so a cell that attracts several detections is
    scored as missed. Any detection landing on background is a false positive.

    Note:
        Surplus detections inside an already-hit cell are counted as neither a
        true nor a false positive. Over-detection therefore shows up in recall
        — via the cell it disqualifies — but never inflates the false-positive
        count. This is the original project's definition, kept unchanged so the
        scores stay comparable.

    Args:
        locations: Detected centres as ``(x, y)`` pairs.
        reference_labels: An ``(H, W)`` int label map; 0 is background.

    Returns:
        Detection precision, recall and F-score.

    Raises:
        InvalidArrayError: If ``reference_labels`` is not 2-D.
        IndexError: If a detection lies outside the annotated image.
    """
    ensure_2d(reference_labels, "reference_labels")
    height, width = reference_labels.shape

    reference_ids = np.unique(reference_labels)
    reference_ids = reference_ids[reference_ids != 0]

    hits_per_cell: dict[int, int] = dict.fromkeys(reference_ids.tolist(), 0)
    false_positives = 0
    for x, y in locations:
        if not (0 <= x < width and 0 <= y < height):
            msg = f"Detection ({x}, {y}) lies outside the {width}x{height} annotation"
            raise IndexError(msg)
        label = int(reference_labels[y, x])
        if label == 0:
            false_positives += 1
        else:
            hits_per_cell[label] += 1

    true_positives = sum(1 for hits in hits_per_cell.values() if hits == 1)
    false_negatives = len(reference_ids) - true_positives
    return _precision_recall_f1(true_positives, false_positives, false_negatives)


def detection_metrics_annotated(
    locations: Sequence[Point],
    reference_labels: LabelMap,
    reference_mask: BinaryMask,
) -> PrecisionRecallF1:
    """Score detected cell centres, ignoring hits on unlabelled annotated foreground.

    The ground truth ships two annotations per image, and they do not agree: the
    gold foreground mask marks 55k-98k more pixels as cell than the gold label
    map assigns to any numbered cell. A detection landing there is on genuine
    annotated foreground but inside no scoreable cell, so :func:`detection_metrics`
    charges it as a false positive even though the annotator considered it a
    cell pixel.

    This variant *ignores* such detections — they count as neither a true nor a
    false positive, and they cannot make a cell over-detected because they are
    not inside one. Every other rule is identical to :func:`detection_metrics`:
    a ground-truth cell is found only when exactly one detection lands in it,
    and a detection on true background is still a false positive.

    Note:
        This is a supplementary diagnostic, useful for telling "detected
        something the annotator called background" apart from "detected
        something the annotator called cell but never numbered".
        :func:`detection_metrics` remains the primary, assignment-specified
        metric, and is the one to quote when comparing against published
        numbers.

    Args:
        locations: Detected centres as ``(x, y)`` pairs.
        reference_labels: An ``(H, W)`` int label map; 0 is background.
        reference_mask: An ``(H, W)`` ground-truth foreground mask covering the
            same image; non-zero is annotated foreground.

    Returns:
        Detection precision, recall and F-score, with detections on unlabelled
        annotated foreground excluded from the counts.

    Raises:
        InvalidArrayError: If either array is not 2-D or the shapes disagree.
        IndexError: If a detection lies outside the annotated image.
    """
    ensure_2d(reference_labels, "reference_labels")
    ensure_2d(reference_mask, "reference_mask")
    ensure_same_shape(reference_labels, reference_mask, "reference_labels", "reference_mask")
    height, width = reference_labels.shape

    reference_ids = np.unique(reference_labels)
    reference_ids = reference_ids[reference_ids != 0]

    hits_per_cell: dict[int, int] = dict.fromkeys(reference_ids.tolist(), 0)
    false_positives = 0
    ignored = 0
    for x, y in locations:
        if not (0 <= x < width and 0 <= y < height):
            msg = f"Detection ({x}, {y}) lies outside the {width}x{height} annotation"
            raise IndexError(msg)
        label = int(reference_labels[y, x])
        if label != 0:
            hits_per_cell[label] += 1
        elif reference_mask[y, x] != 0:
            ignored += 1
        else:
            false_positives += 1

    true_positives = sum(1 for hits in hits_per_cell.values() if hits == 1)
    false_negatives = len(reference_ids) - true_positives
    logger.debug(
        "Ignored %d of %d detections on unlabelled annotated foreground",
        ignored,
        len(locations),
    )
    return _precision_recall_f1(true_positives, false_positives, false_negatives)


def _best_overlap_scores(
    predicted: LabelMap,
    reference: LabelMap,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
    """Compute each predicted region's best Dice and IoU against any reference region.

    Only label pairs that actually share pixels are materialised, so the cost
    scales with the number of overlapping pairs rather than with
    ``n_predicted * n_reference``.

    Args:
        predicted: An ``(H, W)`` predicted label map; 0 is background.
        reference: An ``(H, W)`` ground-truth label map; 0 is background.

    Returns:
        A tuple of ``(best_dice, best_iou, reference_region_count)``, where the
        two arrays hold one score per predicted region, in ascending label order.
    """
    predicted_flat = predicted.ravel()
    reference_flat = reference.ravel()

    predicted_ids = np.unique(predicted_flat)
    predicted_ids = predicted_ids[predicted_ids != 0]
    reference_ids = np.unique(reference_flat)
    reference_ids = reference_ids[reference_ids != 0]

    predicted_count = predicted_ids.size
    reference_count = reference_ids.size
    if predicted_count == 0 or reference_count == 0:
        return np.zeros(predicted_count), np.zeros(predicted_count), int(reference_count)

    predicted_areas = np.bincount(
        np.searchsorted(predicted_ids, predicted_flat[predicted_flat != 0]),
        minlength=predicted_count,
    )
    reference_areas = np.bincount(
        np.searchsorted(reference_ids, reference_flat[reference_flat != 0]),
        minlength=reference_count,
    )

    overlapping = (predicted_flat != 0) & (reference_flat != 0)
    predicted_index = np.searchsorted(predicted_ids, predicted_flat[overlapping])
    reference_index = np.searchsorted(reference_ids, reference_flat[overlapping])

    pair_codes = predicted_index.astype(np.int64) * reference_count + reference_index
    unique_pairs, intersections = np.unique(pair_codes, return_counts=True)
    pair_predicted = (unique_pairs // reference_count).astype(np.intp)
    pair_reference = (unique_pairs % reference_count).astype(np.intp)

    area_sums = predicted_areas[pair_predicted] + reference_areas[pair_reference]
    dice_values = 2.0 * intersections / area_sums
    iou_values = intersections / (area_sums - intersections)

    best_dice = np.zeros(predicted_count, dtype=np.float64)
    best_iou = np.zeros(predicted_count, dtype=np.float64)
    np.maximum.at(best_dice, pair_predicted, dice_values)
    np.maximum.at(best_iou, pair_predicted, iou_values)
    return best_dice, best_iou, int(reference_count)


def overlap_metrics(
    predicted: LabelMap,
    reference: LabelMap,
    thresholds: Sequence[float] = (0.5, 0.75, 0.9),
) -> OverlapMetrics:
    """Score a segmentation against ground truth at several overlap cut-offs.

    Args:
        predicted: An ``(H, W)`` predicted label map; 0 is background.
        reference: An ``(H, W)`` ground-truth label map; 0 is background.
        thresholds: Dice/IoU cut-offs to report.

    Returns:
        The share of predicted regions clearing each cut-off, under both Dice
        and IoU.

    Raises:
        InvalidArrayError: If either map is not 2-D or the shapes disagree.
        ValueError: If ``thresholds`` is empty.
    """
    ensure_2d(predicted, "predicted")
    ensure_2d(reference, "reference")
    ensure_same_shape(predicted, reference, "predicted", "reference")
    if not len(thresholds):
        msg = "thresholds must not be empty"
        raise ValueError(msg)

    best_dice, best_iou, reference_count = _best_overlap_scores(predicted, reference)
    predicted_count = best_dice.size

    if predicted_count == 0:
        zeros = tuple(0.0 for _ in thresholds)
        return OverlapMetrics(
            thresholds=tuple(thresholds),
            dice=zeros,
            iou=zeros,
            predicted_region_count=0,
            reference_region_count=reference_count,
        )

    dice_scores = tuple(
        float(np.count_nonzero(best_dice >= threshold) / predicted_count)
        for threshold in thresholds
    )
    iou_scores = tuple(
        float(np.count_nonzero(best_iou >= threshold) / predicted_count) for threshold in thresholds
    )
    return OverlapMetrics(
        thresholds=tuple(thresholds),
        dice=dice_scores,
        iou=iou_scores,
        predicted_region_count=predicted_count,
        reference_region_count=reference_count,
    )


def aggregate_scores(values: Sequence[float]) -> Aggregate:
    """Summarise one metric measured across several samples.

    Args:
        values: One score per sample, in any order.

    Returns:
        The mean, population standard deviation and number of values.

    Raises:
        ValueError: If ``values`` is empty, since there is nothing to average.
    """
    if not len(values):
        msg = "aggregate_scores requires at least one value, got an empty sequence"
        raise ValueError(msg)
    scores = np.asarray(values, dtype=np.float64)
    return Aggregate(mean=float(scores.mean()), std=float(scores.std()), count=int(scores.size))
