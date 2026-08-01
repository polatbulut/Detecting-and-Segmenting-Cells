"""Tests for :mod:`cellseg.metrics`.

The module scores three different pipeline stages, so the tests are grouped the
same way: pixel-level masks, detected centres and region label maps. The last
group also cross-checks the vectorised sparse-intersection implementation
against a deliberately naive double loop written at the bottom of this file.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from cellseg.arrays import InvalidArrayError
from cellseg.metrics import (
    Aggregate,
    OverlapMetrics,
    PrecisionRecallF1,
    _best_overlap_scores,
    aggregate_scores,
    detection_metrics,
    detection_metrics_annotated,
    overlap_metrics,
    pixel_metrics,
)

DEFAULT_THRESHOLDS = (0.5, 0.75, 0.9)


# ---------------------------------------------------------------------------
# pixel_metrics
# ---------------------------------------------------------------------------


def test_pixel_metrics_perfect_match():
    """Identical masks score 1.0 on precision, recall and F1."""
    mask = np.zeros((5, 5), dtype=np.uint8)
    mask[1:4, 1:4] = 1

    result = pixel_metrics(mask, mask.copy())

    assert result == PrecisionRecallF1(precision=1.0, recall=1.0, f1=1.0)


def test_pixel_metrics_complete_miss():
    """Disjoint foregrounds give zero true positives and therefore all-zero scores."""
    predicted = np.zeros((4, 4), dtype=np.uint8)
    reference = np.zeros((4, 4), dtype=np.uint8)
    predicted[0, :] = 1
    reference[3, :] = 1

    result = pixel_metrics(predicted, reference)

    assert result.precision == 0.0
    assert result.recall == 0.0
    assert result.f1 == 0.0


def test_pixel_metrics_empty_prediction():
    """An all-background prediction yields 0.0 rather than a ZeroDivisionError."""
    predicted = np.zeros((4, 4), dtype=np.uint8)
    reference = np.zeros((4, 4), dtype=np.uint8)
    reference[1:3, 1:3] = 1

    result = pixel_metrics(predicted, reference)

    assert result == PrecisionRecallF1(precision=0.0, recall=0.0, f1=0.0)


def test_pixel_metrics_empty_reference():
    """With no ground-truth foreground, recall's zero denominator collapses to 0.0."""
    predicted = np.zeros((4, 4), dtype=np.uint8)
    predicted[1:3, 1:3] = 1
    reference = np.zeros((4, 4), dtype=np.uint8)

    result = pixel_metrics(predicted, reference)

    assert result == PrecisionRecallF1(precision=0.0, recall=0.0, f1=0.0)


def test_pixel_metrics_both_empty():
    """Two empty masks score 0.0 everywhere instead of a degenerate 1.0."""
    empty = np.zeros((3, 3), dtype=np.uint8)

    result = pixel_metrics(empty, empty.copy())

    assert result == PrecisionRecallF1(precision=0.0, recall=0.0, f1=0.0)


def test_pixel_metrics_hand_computed_values():
    """TP=3, FP=3, FN=1 must give exactly precision 0.5, recall 0.75, F1 0.6."""
    predicted = np.zeros((4, 4), dtype=np.uint8)
    reference = np.zeros((4, 4), dtype=np.uint8)
    predicted[0, 0:3] = 1
    predicted[1, 0:3] = 1
    reference[0, 0:3] = 1
    reference[3, 3] = 1

    result = pixel_metrics(predicted, reference)

    assert result.precision == 0.5
    assert result.recall == 0.75
    assert result.f1 == pytest.approx(0.6)


def test_pixel_metrics_treats_any_non_zero_as_foreground():
    """Masks stored with 255 as foreground score the same as 0/1 masks."""
    predicted = np.zeros((3, 3), dtype=np.uint8)
    reference = np.zeros((3, 3), dtype=np.uint8)
    predicted[0, :] = 255
    reference[0, :] = 1

    result = pixel_metrics(predicted, reference)

    assert result == PrecisionRecallF1(precision=1.0, recall=1.0, f1=1.0)


def test_pixel_metrics_rejects_shape_mismatch():
    """Differently shaped masks raise InvalidArrayError before any counting."""
    predicted = np.zeros((4, 4), dtype=np.uint8)
    reference = np.zeros((4, 5), dtype=np.uint8)

    with pytest.raises(InvalidArrayError, match="must have the same shape"):
        pixel_metrics(predicted, reference)


@pytest.mark.parametrize(
    ("shape", "name"),
    [((4,), "predicted"), ((2, 2, 3), "predicted")],
)
def test_pixel_metrics_rejects_non_2d_prediction(shape, name):
    """A 1-D or 3-D prediction is rejected with the offending parameter named."""
    predicted = np.zeros(shape, dtype=np.uint8)
    reference = np.zeros((4, 4), dtype=np.uint8)

    with pytest.raises(InvalidArrayError, match=f"{name} must be a 2-D array"):
        pixel_metrics(predicted, reference)


def test_pixel_metrics_rejects_non_2d_reference():
    """A non-2-D reference is rejected even when the prediction is well formed."""
    predicted = np.zeros((4, 4), dtype=np.uint8)
    reference = np.zeros((4, 4, 3), dtype=np.uint8)

    with pytest.raises(InvalidArrayError, match="reference must be a 2-D array"):
        pixel_metrics(predicted, reference)


# ---------------------------------------------------------------------------
# detection_metrics
# ---------------------------------------------------------------------------


def _two_cell_label_map():
    """Build a 10x10 map with cell 1 at rows/cols 1..3 and cell 2 at rows/cols 6..8."""
    labels = np.zeros((10, 10), dtype=np.int32)
    labels[1:4, 1:4] = 1
    labels[6:9, 6:9] = 2
    return labels


def test_detection_metrics_one_hit_per_cell_is_a_true_positive():
    """Exactly one detection inside each cell scores a perfect 1.0/1.0/1.0."""
    labels = _two_cell_label_map()

    result = detection_metrics([(2, 2), (7, 7)], labels)

    assert result == PrecisionRecallF1(precision=1.0, recall=1.0, f1=1.0)


def test_detection_metrics_two_hits_in_one_cell_is_not_a_true_positive():
    """A doubly-hit cell loses its TP, and the surplus hit is *not* a false positive."""
    labels = _two_cell_label_map()

    result = detection_metrics([(1, 1), (3, 3), (7, 7)], labels)

    # Cell 1 has two hits (never a TP), cell 2 has one hit (a TP). Precision stays
    # at 1.0 because the surplus hit inside cell 1 is never counted as an FP.
    assert result.precision == 1.0
    assert result.recall == 0.5
    assert result.f1 == pytest.approx(2 / 3)


def test_detection_metrics_three_hits_in_one_cell_is_not_a_true_positive():
    """The rule is ``hits == 1`` exactly, so three hits fail just like two."""
    labels = _two_cell_label_map()

    result = detection_metrics([(1, 1), (2, 2), (3, 3)], labels)

    # No cell has exactly one hit, no detection is on background: every count is 0.
    assert result == PrecisionRecallF1(precision=0.0, recall=0.0, f1=0.0)


def test_detection_metrics_over_segmenting_every_cell_scores_zero():
    """Doubling up on both cells drives recall to 0 while precision has no denominator."""
    labels = _two_cell_label_map()

    result = detection_metrics([(1, 1), (3, 3), (6, 6), (8, 8)], labels)

    assert result == PrecisionRecallF1(precision=0.0, recall=0.0, f1=0.0)


def test_detection_metrics_background_detection_is_a_false_positive():
    """A detection on label 0 costs precision but leaves recall untouched."""
    labels = _two_cell_label_map()

    result = detection_metrics([(2, 2), (7, 7), (0, 0)], labels)

    assert result.precision == pytest.approx(2 / 3)
    assert result.recall == 1.0
    assert result.f1 == pytest.approx(0.8)


def test_detection_metrics_missed_cell_is_a_false_negative():
    """Finding one of two cells halves recall while precision stays perfect."""
    labels = _two_cell_label_map()

    result = detection_metrics([(2, 2)], labels)

    assert result.precision == 1.0
    assert result.recall == 0.5
    assert result.f1 == pytest.approx(2 / 3)


def test_detection_metrics_empty_detections():
    """No detections at all means every cell is a false negative and all scores are 0."""
    labels = _two_cell_label_map()

    result = detection_metrics([], labels)

    assert result == PrecisionRecallF1(precision=0.0, recall=0.0, f1=0.0)


def test_detection_metrics_empty_detections_and_empty_reference():
    """Nothing predicted against nothing annotated stays at 0.0, not 1.0."""
    labels = np.zeros((6, 6), dtype=np.int32)

    result = detection_metrics([], labels)

    assert result == PrecisionRecallF1(precision=0.0, recall=0.0, f1=0.0)


def test_detection_metrics_all_background_reference():
    """Every detection is a false positive when the annotation has no cells."""
    labels = np.zeros((6, 6), dtype=np.int32)

    result = detection_metrics([(1, 1), (4, 2)], labels)

    assert result == PrecisionRecallF1(precision=0.0, recall=0.0, f1=0.0)


def test_detection_metrics_uses_xy_order_not_row_column():
    """``(x, y)`` is indexed as ``labels[y, x]``; a transposed point misses the cell."""
    labels = np.zeros((10, 10), dtype=np.int32)
    labels[1:3, 6:8] = 1  # rows 1-2, cols 6-7

    inside = detection_metrics([(6, 1)], labels)
    transposed = detection_metrics([(1, 6)], labels)

    assert inside.recall == 1.0
    assert transposed.recall == 0.0
    assert transposed.precision == 0.0


@pytest.mark.parametrize("point", [(-1, 0), (0, -1), (10, 0), (0, 10), (10, 10)])
def test_detection_metrics_out_of_bounds_raises_index_error(point):
    """Detections outside the annotated image raise IndexError instead of wrapping."""
    labels = _two_cell_label_map()

    with pytest.raises(IndexError, match="lies outside the 10x10 annotation"):
        detection_metrics([point], labels)


def test_detection_metrics_rejects_non_2d_reference():
    """A non-2-D label map is rejected up front."""
    labels = np.zeros((4, 4, 3), dtype=np.int32)

    with pytest.raises(InvalidArrayError, match="reference_labels must be a 2-D array"):
        detection_metrics([(0, 0)], labels)


def test_detection_metrics_handles_non_contiguous_label_ids():
    """Cells labelled 5 and 900 are scored the same as cells labelled 1 and 2."""
    labels = np.zeros((10, 10), dtype=np.int32)
    labels[1:4, 1:4] = 5
    labels[6:9, 6:9] = 900

    result = detection_metrics([(2, 2), (7, 7)], labels)

    assert result == PrecisionRecallF1(precision=1.0, recall=1.0, f1=1.0)


# ---------------------------------------------------------------------------
# detection_metrics_annotated
# ---------------------------------------------------------------------------


def _two_cell_annotation():
    """Return the two-cell label map plus a mask that also marks an unlabelled patch.

    The mask covers both numbered cells *and* rows 1..3 x cols 6..8 — pixels the
    annotator called foreground but never assigned to any cell.
    """
    labels = _two_cell_label_map()
    mask = (labels != 0).astype(np.uint8)
    mask[1:4, 6:9] = 1
    return labels, mask


def test_detection_metrics_annotated_hand_computed_beats_plain_precision():
    """Ignoring the unlabelled-foreground hit lifts precision 0.5 -> 2/3 at equal recall.

    Four detections: one in each cell, one on the unlabelled annotated patch and
    one on true background. The plain metric charges two false positives
    (TP=2, FP=2), the annotated metric only one (TP=2, FP=1, 1 ignored).
    """
    labels, mask = _two_cell_annotation()
    locations = [(2, 2), (7, 7), (7, 2), (0, 0)]

    plain = detection_metrics(locations, labels)
    annotated = detection_metrics_annotated(locations, labels, mask)

    assert plain.precision == 0.5  # 2 / (2 + 2)
    assert plain.recall == 1.0
    assert plain.f1 == pytest.approx(2 / 3)

    assert annotated.precision == pytest.approx(2 / 3)  # 2 / (2 + 1)
    assert annotated.recall == 1.0
    assert annotated.f1 == pytest.approx(0.8)

    assert annotated.precision > plain.precision
    assert annotated.recall == plain.recall


def test_detection_metrics_annotated_background_detection_is_still_a_false_positive():
    """A hit where the mask is 0 costs precision exactly as it does in the plain metric."""
    labels, mask = _two_cell_annotation()
    locations = [(2, 2), (7, 7), (0, 0)]

    annotated = detection_metrics_annotated(locations, labels, mask)

    assert annotated.precision == pytest.approx(2 / 3)
    assert annotated.recall == 1.0
    assert annotated.f1 == pytest.approx(0.8)
    assert annotated == detection_metrics(locations, labels)


def test_detection_metrics_annotated_ignores_hit_on_unlabelled_foreground():
    """A lone extra hit on annotated-but-unnumbered foreground leaves the scores perfect."""
    labels, mask = _two_cell_annotation()

    annotated = detection_metrics_annotated([(2, 2), (7, 7), (8, 3)], labels, mask)

    assert annotated == PrecisionRecallF1(precision=1.0, recall=1.0, f1=1.0)


def test_detection_metrics_annotated_ignored_hits_do_not_over_detect_a_cell():
    """Ignored detections sit in no cell, so they cannot disqualify one for over-detection."""
    labels, mask = _two_cell_annotation()

    annotated = detection_metrics_annotated([(2, 2), (6, 1), (7, 2), (8, 3)], labels, mask)

    # Cell 1 keeps its single hit; the three patch hits vanish. Cell 2 is missed.
    assert annotated.precision == 1.0
    assert annotated.recall == 0.5
    assert annotated.f1 == pytest.approx(2 / 3)


def test_detection_metrics_annotated_two_hits_in_one_cell_is_still_not_a_true_positive():
    """The exactly-one-hit rule is untouched: labelled pixels never get ignored."""
    labels, mask = _two_cell_annotation()

    annotated = detection_metrics_annotated([(1, 1), (3, 3), (7, 7)], labels, mask)

    assert annotated.precision == 1.0
    assert annotated.recall == 0.5
    assert annotated.f1 == pytest.approx(2 / 3)


def test_detection_metrics_annotated_all_detections_ignored_scores_zero():
    """With every detection ignored there is no denominator left, so all scores are 0.0."""
    labels, mask = _two_cell_annotation()

    annotated = detection_metrics_annotated([(7, 2), (8, 3)], labels, mask)

    assert annotated == PrecisionRecallF1(precision=0.0, recall=0.0, f1=0.0)


def test_detection_metrics_annotated_empty_detections():
    """No detections means every cell is missed, exactly as for the plain metric."""
    labels, mask = _two_cell_annotation()

    assert detection_metrics_annotated([], labels, mask) == PrecisionRecallF1(0.0, 0.0, 0.0)


def test_detection_metrics_annotated_all_foreground_mask_ignores_every_miss():
    """An all-ones mask leaves no true background, so nothing can be a false positive."""
    labels = _two_cell_label_map()
    mask = np.ones((10, 10), dtype=np.uint8)

    annotated = detection_metrics_annotated([(2, 2), (7, 7), (0, 0), (9, 9)], labels, mask)

    assert annotated == PrecisionRecallF1(precision=1.0, recall=1.0, f1=1.0)


def test_detection_metrics_annotated_treats_any_non_zero_mask_value_as_foreground():
    """A mask stored with 255 as foreground behaves the same as a 0/1 mask."""
    labels, mask = _two_cell_annotation()
    scaled = (mask * 255).astype(np.uint8)

    locations = [(2, 2), (7, 7), (7, 2)]

    assert detection_metrics_annotated(locations, labels, scaled) == detection_metrics_annotated(
        locations, labels, mask
    )


def test_detection_metrics_annotated_uses_xy_order_not_row_column():
    """``(x, y)`` indexes both arrays as ``[y, x]``; a transposed point misses the patch."""
    labels = np.zeros((10, 10), dtype=np.int32)
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[1:3, 6:8] = 1  # rows 1-2, cols 6-7 of annotated but unlabelled foreground

    ignored = detection_metrics_annotated([(6, 1)], labels, mask)
    transposed = detection_metrics_annotated([(1, 6)], labels, mask)

    assert ignored == PrecisionRecallF1(precision=0.0, recall=0.0, f1=0.0)
    assert transposed == PrecisionRecallF1(precision=0.0, recall=0.0, f1=0.0)
    # Both score 0.0, but only the transposed point was counted as a false positive,
    # which the all-foreground contrast below makes observable.
    labels[0, 0] = 1
    assert detection_metrics_annotated([(0, 0), (6, 1)], labels, mask).precision == 1.0
    assert detection_metrics_annotated([(0, 0), (1, 6)], labels, mask).precision == 0.5


def test_detection_metrics_annotated_rejects_shape_mismatch():
    """A mask that does not cover the same image as the labels is a caller error."""
    labels = np.zeros((4, 4), dtype=np.int32)
    mask = np.zeros((4, 5), dtype=np.uint8)

    with pytest.raises(InvalidArrayError, match="must have the same shape"):
        detection_metrics_annotated([(0, 0)], labels, mask)


@pytest.mark.parametrize("point", [(-1, 0), (0, -1), (10, 0), (0, 10), (10, 10)])
def test_detection_metrics_annotated_out_of_bounds_raises_index_error(point):
    """Detections outside the annotated image raise IndexError instead of wrapping."""
    labels, mask = _two_cell_annotation()

    with pytest.raises(IndexError, match="lies outside the 10x10 annotation"):
        detection_metrics_annotated([point], labels, mask)


@pytest.mark.parametrize("shape", [(4,), (2, 2, 3)])
def test_detection_metrics_annotated_rejects_non_2d_labels(shape):
    """A non-2-D label map is rejected before any counting happens."""
    labels = np.zeros(shape, dtype=np.int32)
    mask = np.zeros((4, 4), dtype=np.uint8)

    with pytest.raises(InvalidArrayError, match="reference_labels must be a 2-D array"):
        detection_metrics_annotated([(0, 0)], labels, mask)


@pytest.mark.parametrize("shape", [(4,), (2, 2, 3)])
def test_detection_metrics_annotated_rejects_non_2d_mask(shape):
    """A non-2-D mask is rejected even when the label map is well formed."""
    labels = np.zeros((4, 4), dtype=np.int32)
    mask = np.zeros(shape, dtype=np.uint8)

    with pytest.raises(InvalidArrayError, match="reference_mask must be a 2-D array"):
        detection_metrics_annotated([(0, 0)], labels, mask)


def _random_cell_map(rng, shape, cell_count):
    """Paint one small random rectangle per label, later labels overwriting earlier ones."""
    height, width = shape
    labels = np.zeros(shape, dtype=np.int32)
    for label_id in range(1, cell_count + 1):
        row = int(rng.integers(0, height))
        column = int(rng.integers(0, width))
        row_stop = row + int(rng.integers(1, 4))
        column_stop = column + int(rng.integers(1, 4))
        labels[row:row_stop, column:column_stop] = label_id
    return labels


def _random_points(rng, shape, count):
    """Draw ``count`` uniformly random in-bounds ``(x, y)`` detections."""
    height, width = shape
    columns = rng.integers(0, width, size=count)
    rows = rng.integers(0, height, size=count)
    return [(int(x), int(y)) for x, y in zip(columns, rows, strict=True)]


def _agreeing_detection_case(seed):
    """Build a ``(labels, mask, locations)`` case where ``mask`` is exactly ``labels != 0``."""
    rng = np.random.default_rng(9000 + seed)
    shape = (int(rng.integers(4, 12)), int(rng.integers(4, 12)))
    labels = _random_cell_map(rng, shape, int(rng.integers(1, 5)))
    mask = (labels != 0).astype(np.uint8)
    locations = _random_points(rng, shape, int(rng.integers(0, 9)))
    return labels, mask, locations


_AGREEMENT_SEEDS = range(15)


@pytest.mark.parametrize("seed", _AGREEMENT_SEEDS)
def test_detection_metrics_annotated_matches_plain_when_mask_equals_labels(seed):
    """With no unlabelled annotated foreground there is nothing to ignore, so both agree."""
    labels, mask, locations = _agreeing_detection_case(seed)

    assert np.array_equal(mask != 0, labels != 0)  # the precondition under test

    annotated = detection_metrics_annotated(locations, labels, mask)
    plain = detection_metrics(locations, labels)

    assert annotated == plain


def test_random_agreement_cases_are_not_degenerate():
    """Guard the agreement above against passing only because every score was 0.0."""
    results = [
        detection_metrics(locations, labels)
        for labels, _, locations in map(_agreeing_detection_case, _AGREEMENT_SEEDS)
    ]

    assert any(result.f1 > 0.0 for result in results)
    assert any(result.precision == 1.0 for result in results)
    assert any(0.0 < result.precision < 1.0 for result in results)


# ---------------------------------------------------------------------------
# overlap_metrics
# ---------------------------------------------------------------------------


def test_overlap_metrics_perfect_overlap():
    """Identical label maps clear every threshold under both Dice and IoU."""
    labels = np.zeros((6, 6), dtype=np.int32)
    labels[0:3, 0:3] = 1
    labels[3:6, 3:6] = 2

    result = overlap_metrics(labels, labels.copy())

    assert result.thresholds == DEFAULT_THRESHOLDS
    assert result.dice == (1.0, 1.0, 1.0)
    assert result.iou == (1.0, 1.0, 1.0)
    assert result.predicted_region_count == 2
    assert result.reference_region_count == 2


def test_overlap_metrics_half_overlap_hand_computed():
    """Two 4-px regions sharing 2 px give Dice 0.5 and IoU 1/3 exactly."""
    predicted = np.zeros((1, 8), dtype=np.int32)
    reference = np.zeros((1, 8), dtype=np.int32)
    predicted[0, 0:4] = 1
    reference[0, 2:6] = 1

    result = overlap_metrics(predicted, reference)
    best_dice, best_iou, reference_count = _best_overlap_scores(predicted, reference)

    assert best_dice.tolist() == [pytest.approx(0.5)]
    assert best_iou.tolist() == [pytest.approx(1 / 3)]
    assert reference_count == 1
    # Dice 0.5 clears only the 0.5 cut-off; IoU 1/3 clears none.
    assert result.dice == (1.0, 0.0, 0.0)
    assert result.iou == (0.0, 0.0, 0.0)


def test_overlap_metrics_zero_overlap():
    """Regions that share no pixels score 0 at every threshold but still count."""
    predicted = np.zeros((1, 8), dtype=np.int32)
    reference = np.zeros((1, 8), dtype=np.int32)
    predicted[0, 0:2] = 1
    reference[0, 5:7] = 1

    result = overlap_metrics(predicted, reference)

    assert result.dice == (0.0, 0.0, 0.0)
    assert result.iou == (0.0, 0.0, 0.0)
    assert result.predicted_region_count == 1
    assert result.reference_region_count == 1


def test_overlap_metrics_empty_prediction():
    """With no predicted regions the scores are 0 and the reference is still counted."""
    predicted = np.zeros((4, 4), dtype=np.int32)
    reference = np.zeros((4, 4), dtype=np.int32)
    reference[0:2, 0:2] = 1
    reference[2:4, 2:4] = 2

    result = overlap_metrics(predicted, reference)

    assert result.dice == (0.0, 0.0, 0.0)
    assert result.iou == (0.0, 0.0, 0.0)
    assert result.predicted_region_count == 0
    assert result.reference_region_count == 2


def test_overlap_metrics_empty_reference():
    """Predicted regions with nothing to match against all score 0."""
    predicted = np.zeros((4, 4), dtype=np.int32)
    predicted[0:2, 0:2] = 1
    predicted[2:4, 2:4] = 2
    reference = np.zeros((4, 4), dtype=np.int32)

    result = overlap_metrics(predicted, reference)

    assert result.dice == (0.0, 0.0, 0.0)
    assert result.iou == (0.0, 0.0, 0.0)
    assert result.predicted_region_count == 2
    assert result.reference_region_count == 0


def test_overlap_metrics_both_empty():
    """Two blank maps report zero regions on both sides and zero scores."""
    blank = np.zeros((4, 4), dtype=np.int32)

    result = overlap_metrics(blank, blank.copy())

    assert result.dice == (0.0, 0.0, 0.0)
    assert result.iou == (0.0, 0.0, 0.0)
    assert result.predicted_region_count == 0
    assert result.reference_region_count == 0


def test_overlap_metrics_non_contiguous_label_ids():
    """Labels 5/900 and 3/77 are scored by identity, not by position in 1..n."""
    predicted = np.zeros((4, 6), dtype=np.int32)
    reference = np.zeros((4, 6), dtype=np.int32)
    predicted[0:2, 0:3] = 5  # 6 px
    predicted[2:4, 3:6] = 900  # 6 px
    reference[0:2, 0:3] = 77  # 6 px, identical to predicted 5
    reference[2:4, 4:6] = 3  # 4 px, 4 px of it inside predicted 900

    best_dice, best_iou, reference_count = _best_overlap_scores(predicted, reference)

    # Scores come back in ascending predicted-label order: [5, 900].
    assert best_dice.tolist() == [pytest.approx(1.0), pytest.approx(0.8)]
    assert best_iou.tolist() == [pytest.approx(1.0), pytest.approx(2 / 3)]
    assert reference_count == 2

    result = overlap_metrics(predicted, reference)

    assert result.dice == (1.0, 1.0, 0.5)
    assert result.iou == (1.0, 0.5, 0.5)
    assert result.predicted_region_count == 2
    assert result.reference_region_count == 2


def test_overlap_metrics_picks_the_best_reference_match():
    """When a predicted region straddles two cells, only the better match is kept."""
    predicted = np.zeros((1, 6), dtype=np.int32)
    reference = np.zeros((1, 6), dtype=np.int32)
    predicted[0, 0:6] = 1  # 6 px
    reference[0, 0:2] = 1  # 2 px -> dice 0.5,  iou 1/3
    reference[0, 2:6] = 2  # 4 px -> dice 0.8,  iou 2/3

    best_dice, best_iou, reference_count = _best_overlap_scores(predicted, reference)

    assert best_dice.tolist() == [pytest.approx(0.8)]
    assert best_iou.tolist() == [pytest.approx(2 / 3)]
    assert reference_count == 2


def test_overlap_metrics_does_not_enforce_one_to_one_matching():
    """Two predicted halves of one reference cell are each scored independently."""
    predicted = np.zeros((1, 8), dtype=np.int32)
    reference = np.zeros((1, 8), dtype=np.int32)
    predicted[0, 0:4] = 1
    predicted[0, 4:8] = 2
    reference[0, 0:8] = 1

    best_dice, best_iou, _ = _best_overlap_scores(predicted, reference)
    result = overlap_metrics(predicted, reference)

    # Each half: dice = 2*4/(4+8) = 2/3, iou = 4/(12-4) = 0.5.
    assert best_dice.tolist() == [pytest.approx(2 / 3), pytest.approx(2 / 3)]
    assert best_iou.tolist() == [pytest.approx(0.5), pytest.approx(0.5)]
    assert result.dice == (1.0, 0.0, 0.0)
    assert result.iou == (1.0, 0.0, 0.0)
    assert result.predicted_region_count == 2
    assert result.reference_region_count == 1


def test_overlap_metrics_threshold_is_inclusive():
    """A best score landing exactly on the cut-off counts as clearing it."""
    predicted = np.zeros((1, 8), dtype=np.int32)
    reference = np.zeros((1, 8), dtype=np.int32)
    predicted[0, 0:4] = 1
    reference[0, 2:6] = 1  # dice exactly 0.5

    result = overlap_metrics(predicted, reference, thresholds=(0.5,))

    assert result.dice == (1.0,)


def test_overlap_metrics_custom_thresholds_are_echoed():
    """The reported thresholds are exactly the ones that were requested."""
    labels = np.zeros((4, 4), dtype=np.int32)
    labels[0:2, 0:2] = 1

    result = overlap_metrics(labels, labels.copy(), thresholds=[0.1, 0.99])

    assert result.thresholds == (0.1, 0.99)
    assert result.dice == (1.0, 1.0)
    assert result.iou == (1.0, 1.0)


def test_overlap_metrics_rejects_empty_thresholds():
    """An empty threshold sequence is a caller error, not a silently empty report."""
    labels = np.zeros((4, 4), dtype=np.int32)

    with pytest.raises(ValueError, match="thresholds must not be empty"):
        overlap_metrics(labels, labels.copy(), thresholds=())


def test_overlap_metrics_rejects_shape_mismatch():
    """Differently shaped label maps raise InvalidArrayError."""
    predicted = np.zeros((4, 4), dtype=np.int32)
    reference = np.zeros((5, 4), dtype=np.int32)

    with pytest.raises(InvalidArrayError, match="must have the same shape"):
        overlap_metrics(predicted, reference)


@pytest.mark.parametrize("shape", [(4,), (2, 2, 2)])
def test_overlap_metrics_rejects_non_2d_prediction(shape):
    """Non-2-D label maps are rejected before any counting happens."""
    predicted = np.zeros(shape, dtype=np.int32)
    reference = np.zeros((4, 4), dtype=np.int32)

    with pytest.raises(InvalidArrayError, match="predicted must be a 2-D array"):
        overlap_metrics(predicted, reference)


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


def test_precision_recall_f1_as_dict():
    """The triple serialises under the fixed keys precision/recall/f1."""
    result = PrecisionRecallF1(precision=0.25, recall=0.5, f1=1.0 / 3.0)

    assert result.as_dict() == {"precision": 0.25, "recall": 0.5, "f1": 1.0 / 3.0}


def test_precision_recall_f1_str():
    """The log rendering shows three decimals for each component."""
    result = PrecisionRecallF1(precision=0.5, recall=0.25, f1=1.0 / 3.0)

    assert str(result) == "precision=0.500 recall=0.250 f1=0.333"


def test_overlap_metrics_as_dict_keys():
    """as_dict pairs each threshold with a ``dice@<t>`` and an ``iou@<t>`` entry."""
    metrics = OverlapMetrics(
        thresholds=(0.5, 0.75, 0.9),
        dice=(1.0, 0.5, 0.25),
        iou=(0.75, 0.25, 0.0),
        predicted_region_count=4,
        reference_region_count=3,
    )

    assert metrics.as_dict() == {
        "dice@0.5": 1.0,
        "iou@0.5": 0.75,
        "dice@0.75": 0.5,
        "iou@0.75": 0.25,
        "dice@0.9": 0.25,
        "iou@0.9": 0.0,
    }


def test_overlap_metrics_as_dict_keys_from_pipeline_call():
    """The keys produced by a real overlap_metrics call use the same naming."""
    labels = np.zeros((4, 4), dtype=np.int32)
    labels[0:2, 0:2] = 1

    scores = overlap_metrics(labels, labels.copy()).as_dict()

    assert list(scores) == [
        "dice@0.5",
        "iou@0.5",
        "dice@0.75",
        "iou@0.75",
        "dice@0.9",
        "iou@0.9",
    ]
    assert all(value == 1.0 for value in scores.values())


def test_overlap_metrics_str():
    """The log rendering joins every as_dict entry with three decimals."""
    metrics = OverlapMetrics(
        thresholds=(0.5,),
        dice=(0.25,),
        iou=(0.125,),
        predicted_region_count=1,
        reference_region_count=1,
    )

    assert str(metrics) == "dice@0.5=0.250 iou@0.5=0.125"


# ---------------------------------------------------------------------------
# Aggregate / aggregate_scores
# ---------------------------------------------------------------------------


def test_aggregate_scores_hand_computed():
    """[0.0, 1.0] has mean 0.5 and population std 0.5, both exactly representable."""
    result = aggregate_scores([0.0, 1.0])

    assert result == Aggregate(mean=0.5, std=0.5, count=2)


@pytest.mark.parametrize(
    ("values", "mean", "std"),
    [
        ([0.0, 1.0], 0.5, 0.5),
        ([2.0, 2.0, 2.0], 2.0, 0.0),
        ([1.0, 2.0, 3.0, 4.0], 2.5, math.sqrt(1.25)),
        ([-1.0, 1.0], 0.0, 1.0),
        ([0.25, 0.75, 0.5], 0.5, math.sqrt(1 / 24)),
    ],
)
def test_aggregate_scores_mean_and_population_std(values, mean, std):
    """The mean and the ddof=0 standard deviation match hand-computed values."""
    result = aggregate_scores(values)

    assert result.mean == pytest.approx(mean)
    assert result.std == pytest.approx(std)
    assert result.count == len(values)


def test_aggregate_scores_uses_population_std_not_sample_std():
    """The divisor is n, not n-1: [0.0, 1.0] gives 0.5 rather than sqrt(0.5)."""
    result = aggregate_scores([0.0, 1.0])

    assert result.std == 0.5
    assert result.std != pytest.approx(math.sqrt(0.5))


def test_aggregate_scores_single_value_has_zero_std():
    """One value is its own mean and spreads exactly 0.0, never NaN."""
    result = aggregate_scores([0.42])

    assert result.mean == 0.42
    assert result.std == 0.0
    assert result.count == 1


@pytest.mark.parametrize("count", [1, 2, 5, 17])
def test_aggregate_scores_count_matches_input_length(count):
    """``count`` reports how many values were aggregated, not how many were distinct."""
    result = aggregate_scores([0.5] * count)

    assert result.count == count
    assert result.std == 0.0


def test_aggregate_scores_is_order_independent():
    """Shuffling the values leaves the summary unchanged."""
    values = [0.1, 0.9, 0.4, 0.4, 0.7]

    assert aggregate_scores(values) == aggregate_scores(list(reversed(values)))


@pytest.mark.parametrize(
    "values",
    [[0.0, 1.0], (0.0, 1.0), np.array([0.0, 1.0])],
    ids=["list", "tuple", "ndarray"],
)
def test_aggregate_scores_accepts_any_sequence(values):
    """Lists, tuples and NumPy arrays all summarise identically."""
    result = aggregate_scores(values)

    assert result == Aggregate(mean=0.5, std=0.5, count=2)


@pytest.mark.parametrize(
    "empty",
    [[], (), np.array([], dtype=np.float64)],
    ids=["list", "tuple", "ndarray"],
)
def test_aggregate_scores_rejects_empty_sequence(empty):
    """There is nothing to average, so an empty input is a caller error, not NaN."""
    with pytest.raises(ValueError, match="requires at least one value"):
        aggregate_scores(empty)


def test_aggregate_as_dict_keys():
    """The summary serialises under the fixed keys mean/std/count, in that order."""
    result = aggregate_scores([0.0, 1.0])

    assert result.as_dict() == {"mean": 0.5, "std": 0.5, "count": 2}
    assert list(result.as_dict()) == ["mean", "std", "count"]


def test_aggregate_str():
    """The log rendering shows three decimals plus the sample count."""
    result = Aggregate(mean=0.25, std=1.0 / 3.0, count=3)

    assert str(result) == "0.250 +/- 0.333 (n=3)"


def test_aggregate_scores_returns_plain_floats():
    """The fields are Python scalars, so the summary is JSON-serialisable as-is."""
    result = aggregate_scores([0.0, 1.0, 2.0])

    assert type(result.mean) is float
    assert type(result.std) is float
    assert type(result.count) is int


# ---------------------------------------------------------------------------
# Vectorised implementation vs. a naive double loop
# ---------------------------------------------------------------------------


def _naive_best_overlap_scores(predicted, reference):
    """Recompute best Dice/IoU per predicted region with an explicit O(P*R) loop.

    This is the slow, obviously-correct reference the vectorised sparse
    implementation in ``metrics._best_overlap_scores`` must agree with.
    """
    predicted_ids = [int(value) for value in np.unique(predicted) if value != 0]
    reference_ids = [int(value) for value in np.unique(reference) if value != 0]

    best_dice = []
    best_iou = []
    for predicted_id in predicted_ids:
        predicted_mask = predicted == predicted_id
        predicted_area = int(np.count_nonzero(predicted_mask))
        dice = 0.0
        iou = 0.0
        for reference_id in reference_ids:
            reference_mask = reference == reference_id
            intersection = int(np.count_nonzero(predicted_mask & reference_mask))
            if intersection == 0:
                continue
            reference_area = int(np.count_nonzero(reference_mask))
            area_sum = predicted_area + reference_area
            dice = max(dice, 2.0 * intersection / area_sum)
            iou = max(iou, intersection / (area_sum - intersection))
        best_dice.append(dice)
        best_iou.append(iou)

    return (
        np.array(best_dice, dtype=np.float64),
        np.array(best_iou, dtype=np.float64),
        len(reference_ids),
    )


def _fractions_clearing(scores, thresholds):
    """Share of regions whose best score reaches each threshold."""
    count = scores.size
    return tuple(float(np.count_nonzero(scores >= value) / count) for value in thresholds)


def _naive_overlap_metrics(predicted, reference, thresholds):
    """Aggregate the naive per-region scores into the same tuple shape as the module."""
    best_dice, best_iou, reference_count = _naive_best_overlap_scores(predicted, reference)
    predicted_count = best_dice.size
    if predicted_count == 0:
        zeros = tuple(0.0 for _ in thresholds)
        return zeros, zeros, 0, reference_count
    dice = _fractions_clearing(best_dice, thresholds)
    iou = _fractions_clearing(best_iou, thresholds)
    return dice, iou, predicted_count, reference_count


_LABEL_ID_POOLS = (
    (1, 2, 3),
    (5, 900),
    (2, 7, 13, 42),
    (1,),
    (4, 8, 15, 16, 23, 42),
)


def _random_noise_map(rng, shape, label_ids, background_probability):
    """Draw an i.i.d. per-pixel label map, weighted towards background."""
    values = np.array([0, *label_ids], dtype=np.int32)
    weights = np.full(values.size, (1.0 - background_probability) / len(label_ids))
    weights[0] = background_probability
    return rng.choice(values, size=shape, p=weights).astype(np.int32)


def _random_blob_map(rng, shape, label_ids):
    """Paint overlapping axis-aligned rectangles, later labels overwriting earlier ones."""
    height, width = shape
    labels = np.zeros(shape, dtype=np.int32)
    for label_id in label_ids:
        row_start = int(rng.integers(0, height))
        row_stop = int(rng.integers(row_start + 1, height + 1))
        column_start = int(rng.integers(0, width))
        column_stop = int(rng.integers(column_start + 1, width + 1))
        labels[row_start:row_stop, column_start:column_stop] = label_id
    return labels


def _perturbed_label_map(rng, labels, drop_fraction, label_offset):
    """Copy ``labels`` under new label ids and erode each region by random pixels.

    A region of area ``A`` keeps ``A * (1 - drop_fraction)`` pixels, so Dice lands
    around ``2(1-f)/(2-f)`` and IoU around ``1-f`` — high scores that straddle the
    0.75 and 0.9 cut-offs and therefore exercise the thresholding path properly.
    """
    perturbed = labels + np.where(labels != 0, label_offset, 0)
    perturbed[rng.random(labels.shape) < drop_fraction] = 0
    return perturbed.astype(np.int32)


def _assert_matches_naive(predicted, reference):
    """Assert the vectorised scores and the naive scores agree bit for bit."""
    best_dice, best_iou, reference_count = _best_overlap_scores(predicted, reference)
    naive_dice, naive_iou, naive_reference_count = _naive_best_overlap_scores(predicted, reference)

    assert reference_count == naive_reference_count
    assert best_dice.shape == naive_dice.shape
    np.testing.assert_allclose(best_dice, naive_dice, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(best_iou, naive_iou, rtol=0.0, atol=0.0)

    result = overlap_metrics(predicted, reference, thresholds=DEFAULT_THRESHOLDS)
    expected = _naive_overlap_metrics(predicted, reference, DEFAULT_THRESHOLDS)

    assert result.dice == expected[0]
    assert result.iou == expected[1]
    assert result.predicted_region_count == expected[2]
    assert result.reference_region_count == expected[3]


@pytest.mark.parametrize("seed", range(12))
def test_vectorised_overlap_matches_naive_on_noise_maps(seed):
    """The sparse-intersection scores equal an explicit double loop on random noise."""
    rng = np.random.default_rng(seed)
    shape = (int(rng.integers(4, 15)), int(rng.integers(4, 15)))
    predicted_ids = _LABEL_ID_POOLS[seed % len(_LABEL_ID_POOLS)]
    reference_ids = _LABEL_ID_POOLS[(seed + 1) % len(_LABEL_ID_POOLS)]
    background = float(rng.uniform(0.2, 0.8))

    predicted = _random_noise_map(rng, shape, predicted_ids, background)
    reference = _random_noise_map(rng, shape, reference_ids, background)

    _assert_matches_naive(predicted, reference)


@pytest.mark.parametrize("seed", range(12))
def test_vectorised_overlap_matches_naive_on_blob_maps(seed):
    """The same agreement holds for contiguous, cell-like rectangular regions."""
    rng = np.random.default_rng(1000 + seed)
    shape = (int(rng.integers(5, 20)), int(rng.integers(5, 20)))
    predicted_ids = _LABEL_ID_POOLS[seed % len(_LABEL_ID_POOLS)]
    reference_ids = _LABEL_ID_POOLS[(seed + 2) % len(_LABEL_ID_POOLS)]

    predicted = _random_blob_map(rng, shape, predicted_ids)
    reference = _random_blob_map(rng, shape, reference_ids)

    _assert_matches_naive(predicted, reference)


@pytest.mark.parametrize("seed", range(10))
def test_vectorised_overlap_matches_naive_on_high_overlap_maps(seed):
    """Agreement holds where scores straddle the cut-offs, exercising the thresholding.

    The noise/blob cases above mostly produce Dice well below 0.5, so every
    threshold fraction collapses to 0.0 and the aggregation step is barely
    tested. Here the reference is an eroded, re-labelled copy of the prediction,
    so the per-threshold fractions take genuinely different values.
    """
    rng = np.random.default_rng(3000 + seed)
    shape = (int(rng.integers(10, 24)), int(rng.integers(10, 24)))
    predicted = _random_blob_map(rng, shape, _LABEL_ID_POOLS[seed % len(_LABEL_ID_POOLS)])
    reference = _perturbed_label_map(
        rng, predicted, float(rng.uniform(0.0, 0.25)), 100 * (seed + 1)
    )

    _assert_matches_naive(predicted, reference)

    # Guard against the comparison passing only because everything scored zero.
    result = overlap_metrics(predicted, reference, thresholds=DEFAULT_THRESHOLDS)
    assert result.predicted_region_count > 0
    assert result.dice[0] == 1.0
    assert result.iou[0] == 1.0


@pytest.mark.parametrize("seed", range(6))
def test_vectorised_overlap_matches_naive_with_one_side_blank(seed):
    """The degenerate empty-prediction and empty-reference branches also agree."""
    rng = np.random.default_rng(2000 + seed)
    shape = (8, 9)
    populated = _random_blob_map(rng, shape, _LABEL_ID_POOLS[seed % len(_LABEL_ID_POOLS)])
    blank = np.zeros(shape, dtype=np.int32)

    _assert_matches_naive(blank, populated)
    _assert_matches_naive(populated, blank)
    _assert_matches_naive(blank, blank.copy())
