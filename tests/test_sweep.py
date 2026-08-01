"""Tests for :mod:`cellseg.sweep` and the CLI's ``--grid`` parser.

Every sweep here runs against a tiny synthetic dataset built in a pytest temp
directory: 40x60 images holding a few uniformly bright squares on a dark background, plus
matching ``_gold_mask.txt`` / ``_gold_cells.txt`` annotations. The absolute
scores are not the point — a sweep only has to evaluate the grid it was given,
rank the points by the objective it was asked for, and refuse malformed input —
so the assertions are about *ordering and bookkeeping*, not about any particular
pipeline number. The one exception is
:func:`test_run_sweep_objective_decides_which_point_wins`, which needs the grid
to genuinely disagree between objectives, and is built so that it does.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from cellseg.cli import _parse_grid
from cellseg.config import ConfigError, PipelineConfig, SegmentationMethod
from cellseg.dataset import Sample, discover_samples
from cellseg.sweep import (
    OBJECTIVES,
    apply_overrides,
    evaluate_config,
    format_sweep_table,
    run_sweep,
)

IMAGE_HEIGHT = 40
IMAGE_WIDTH = 60
BACKGROUND_LEVEL = 30
CELL_LEVEL = 220

#: name -> (half side length, cell centres as (x, y))
LAYOUTS: dict[str, tuple[int, tuple[tuple[int, int], ...]]] = {
    "cell1": (6, ((9, 19), (29, 19), (49, 19))),
    "cell2": (7, ((9, 19), (49, 19))),
}

#: Three axes, so the Cartesian product is more than a pair of lists.
PRODUCT_GRID: dict[str, tuple[Any, ...]] = {
    "segmentation.method": tuple(SegmentationMethod),
    "detection.min_separation": (0, 5, 15),
    "foreground.closing_kernel_size": (0, 3),
}

#: A grid whose points are ranked differently by different objectives:
#: ``min_separation`` drives stage-2 scores while ``method`` drives stage-3 ones.
OBJECTIVE_GRID: dict[str, tuple[Any, ...]] = {
    "segmentation.method": tuple(SegmentationMethod),
    "detection.min_separation": (0, 15),
}


def _label_map(name: str) -> np.ndarray:
    """Build the ground-truth label map for one synthetic sample."""
    half, centres = LAYOUTS[name]
    labels = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.int32)
    for label, (centre_x, centre_y) in enumerate(centres, start=1):
        labels[centre_y - half : centre_y + half + 1, centre_x - half : centre_x + half + 1] = label
    return labels


def _write_sample(directory: Path, name: str) -> None:
    """Write one image plus its two annotation files into ``directory``."""
    labels = _label_map(name)
    image = np.full((IMAGE_HEIGHT, IMAGE_WIDTH, 3), BACKGROUND_LEVEL, dtype=np.uint8)
    image[labels != 0] = CELL_LEVEL

    cv2.imwrite(str(directory / f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 100])
    np.savetxt(directory / f"{name}_gold_mask.txt", (labels != 0).astype(np.int32), fmt="%d")
    np.savetxt(directory / f"{name}_gold_cells.txt", labels, fmt="%d")


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory) -> Path:
    """A directory holding the two synthetic annotated samples."""
    directory = tmp_path_factory.mktemp("sweep-dataset")
    for name in LAYOUTS:
        _write_sample(directory, name)
    return directory


@pytest.fixture(scope="module")
def samples(dataset_dir: Path) -> list[Sample]:
    """The discovered annotated samples, in natural name order."""
    return discover_samples(dataset_dir)


@pytest.fixture(scope="module")
def sweeps_by_objective(samples: list[Sample]) -> dict[str, Any]:
    """:data:`OBJECTIVE_GRID` swept once per objective, computed once."""
    return {
        objective: run_sweep(samples, OBJECTIVE_GRID, objective=objective)
        for objective in OBJECTIVES
    }


# ---------------------------------------------------------------------------
# apply_overrides
# ---------------------------------------------------------------------------


def test_apply_overrides_routes_each_dotted_key_to_its_own_section():
    """A dotted key lands on the named stage and leaves the other stages alone."""
    base = PipelineConfig()
    updated = apply_overrides(
        base,
        {
            "foreground.blur_kernel_size": 7,
            "detection.min_separation": 3,
            "segmentation.intensity_threshold": 4,
        },
    )

    assert updated.foreground.blur_kernel_size == 7
    assert updated.detection.min_separation == 3
    assert updated.segmentation.intensity_threshold == 4
    # Fields nobody mentioned keep the value they had on the base config.
    assert updated.foreground.closing_kernel_size == base.foreground.closing_kernel_size
    assert updated.detection.min_distance_value == base.detection.min_distance_value
    assert updated.segmentation.method == base.segmentation.method


def test_apply_overrides_carries_unmentioned_sections_over_from_the_base():
    """Overriding one stage does not silently reset the others to their defaults."""
    updated = apply_overrides(PipelineConfig.legacy(), {"detection.min_separation": 9})

    assert updated.detection.min_separation == 9
    assert updated.segmentation.method is SegmentationMethod.REGION_GROWING
    assert updated.foreground.fill_holes is False
    assert updated.foreground.closing_kernel_size == 0


def test_apply_overrides_returns_a_new_config_and_leaves_the_input_untouched():
    """The base configuration is not mutated, and the result is a distinct object."""
    base = PipelineConfig()
    updated = apply_overrides(base, {"detection.min_separation": 21})

    assert updated is not base
    assert updated.detection.min_separation == 21
    # PipelineConfig is frozen, so this cannot fail — assert it regardless, since
    # a sweep that mutated its base would silently corrupt every later point.
    assert base == PipelineConfig()
    assert base.detection.min_separation == PipelineConfig().detection.min_separation


def test_apply_overrides_with_no_overrides_reproduces_the_base():
    """An empty override mapping is a no-op copy rather than an error."""
    base = PipelineConfig.legacy()
    assert apply_overrides(base, {}) == base


@pytest.mark.parametrize(
    ("overrides", "expected_message"),
    [
        pytest.param(
            {"blur_kernel_size": 7},
            "must be written as 'section.field'",
            id="no-dot",
        ),
        pytest.param(
            {"foreground.": 7},
            "must be written as 'section.field'",
            id="trailing-dot",
        ),
        pytest.param(
            {"nonsense.blur_kernel_size": 7},
            "Unknown section 'nonsense'",
            id="unknown-section",
        ),
        pytest.param(
            {"foreground.no_such_field": 7},
            "Unknown field 'no_such_field' for section 'foreground'",
            id="unknown-field",
        ),
    ],
)
def test_apply_overrides_rejects_malformed_keys(overrides: dict[str, Any], expected_message: str):
    """A key that is not a known ``section.field`` is a ConfigError, not a crash."""
    with pytest.raises(ConfigError, match=expected_message):
        apply_overrides(PipelineConfig(), overrides)


@pytest.mark.parametrize(
    ("overrides", "expected_message"),
    [
        pytest.param(
            {"foreground.blur_kernel_size": 4},
            "blur_kernel_size must be a positive odd integer",
            id="even-kernel",
        ),
        pytest.param(
            {"detection.min_separation": -1},
            "min_separation must be non-negative",
            id="negative-separation",
        ),
        pytest.param(
            {"segmentation.intensity_threshold": -5},
            "intensity_threshold must be non-negative",
            id="negative-threshold",
        ),
        pytest.param(
            {"segmentation.method": "sorcery"},
            "Unknown segmentation method 'sorcery'",
            id="unknown-method",
        ),
    ],
)
def test_apply_overrides_rejects_values_the_stage_refuses(
    overrides: dict[str, Any],
    expected_message: str,
):
    """A value rejected by a stage surfaces as ConfigError, not as a bare ValueError."""
    with pytest.raises(ConfigError, match=expected_message):
        apply_overrides(PipelineConfig(), overrides)


@pytest.mark.parametrize("method", [m.value for m in SegmentationMethod])
def test_apply_overrides_accepts_a_plain_string_segmentation_method(method: str):
    """``segmentation.method`` takes the bare name a config file or --grid supplies."""
    updated = apply_overrides(PipelineConfig(), {"segmentation.method": method})

    assert updated.segmentation.method is SegmentationMethod(method)
    assert isinstance(updated.segmentation.method, SegmentationMethod)


# ---------------------------------------------------------------------------
# evaluate_config
# ---------------------------------------------------------------------------


def test_evaluate_config_returns_four_finite_scores_in_the_unit_interval(samples: list[Sample]):
    """Scoring yields (foreground_f1, detection_f1, dice, iou) as usable floats."""
    scores = evaluate_config(samples, PipelineConfig())

    assert len(scores) == 4
    for score in scores:
        assert isinstance(score, float)
        assert math.isfinite(score)
        assert 0.0 <= score <= 1.0


def test_evaluate_config_scores_are_reproducible(samples: list[Sample]):
    """The same configuration scores identically twice; the sweep ranking depends on it."""
    config = apply_overrides(PipelineConfig(), {"detection.min_separation": 11})
    assert evaluate_config(samples, config) == evaluate_config(samples, config)


def test_evaluate_config_rejects_a_dataset_with_no_ground_truth(dataset_dir: Path):
    """An unannotated dataset cannot be scored, so it is a hard error."""
    unannotated = [Sample("plain", dataset_dir / "cell1.jpg")]
    assert not unannotated[0].has_ground_truth

    with pytest.raises(ValueError, match="at least one annotated sample"):
        evaluate_config(unannotated, PipelineConfig())


# ---------------------------------------------------------------------------
# run_sweep
# ---------------------------------------------------------------------------


def test_run_sweep_evaluates_the_full_cartesian_product(samples: list[Sample]):
    """Every combination of every axis is evaluated exactly once."""
    result = run_sweep(samples, PRODUCT_GRID, objective="dice")

    expected_size = math.prod(len(values) for values in PRODUCT_GRID.values())
    assert expected_size == 12
    assert len(result.points) == expected_size

    keys = list(PRODUCT_GRID)
    expected_overrides = {
        tuple(zip(keys, combination, strict=True))
        for combination in itertools.product(*(PRODUCT_GRID[key] for key in keys))
    }
    assert {point.overrides for point in result.points} == expected_overrides


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_run_sweep_sorts_points_best_first_by_the_chosen_objective(
    sweeps_by_objective: dict[str, Any],
    objective: str,
):
    """``score`` mirrors the requested metric, points descend by it, and best is first."""
    result = sweeps_by_objective[objective]

    assert result.objective == objective
    for point in result.points:
        assert point.score == getattr(point, objective)

    scores = [point.score for point in result.points]
    assert scores == sorted(scores, reverse=True)
    assert result.best is result.points[0]
    assert result.best.score == max(getattr(point, objective) for point in result.points)


def test_run_sweep_objective_decides_which_point_wins(sweeps_by_objective: dict[str, Any]):
    """Two objectives over the same grid crown different winners.

    ``detection.min_separation`` only moves the stage-2 score while
    ``segmentation.method`` only moves the stage-3 one, so maximising
    ``detection_f1`` and maximising ``dice`` cannot both pick the same point.
    """
    by_detection = sweeps_by_objective["detection_f1"].best
    by_dice = sweeps_by_objective["dice"].best

    assert by_detection.overrides != by_dice.overrides
    # Each winner really is the arg-max of its own metric, not merely a different point.
    # Only the dice comparison is strict: several points can tie on detection_f1,
    # in which case the earlier one in grid order wins, and that is still a
    # different point from the dice winner.
    assert by_dice.dice > by_detection.dice
    assert by_detection.detection_f1 >= by_dice.detection_f1
    assert dict(by_dice.overrides)["segmentation.method"] is SegmentationMethod.REGION_GROWING


def test_run_sweep_uses_the_supplied_base_config(samples: list[Sample]):
    """Fields absent from the grid come from ``base_config``, not from the defaults."""
    grid: dict[str, tuple[Any, ...]] = {"detection.min_separation": (0, 15)}
    base = PipelineConfig.legacy()
    result = run_sweep(samples, grid, base_config=base, objective="dice")

    assert len(result.points) == 2
    for point in result.points:
        expected = evaluate_config(samples, apply_overrides(base, dict(point.overrides)))
        assert (point.foreground_f1, point.detection_f1, point.dice, point.iou) == expected

    # Stage 1 is untouched by the grid, so its score reflects the base alone: the
    # legacy base has hole filling off and therefore cannot score like the default.
    default = run_sweep(samples, grid, objective="dice")
    assert result.best.foreground_f1 != default.best.foreground_f1


@pytest.mark.parametrize(
    ("grid", "objective", "expected_message"),
    [
        pytest.param({}, "dice", "at least one parameter to vary", id="empty-grid"),
        pytest.param(
            {"detection.min_separation": ()},
            "dice",
            "'detection.min_separation' has no values to try",
            id="parameter-without-values",
        ),
        pytest.param(
            {"detection.min_separation": (5,)},
            "sharpness",
            "Unknown objective 'sharpness'",
            id="unknown-objective",
        ),
    ],
)
def test_run_sweep_rejects_unusable_input(
    samples: list[Sample],
    grid: dict[str, tuple[Any, ...]],
    objective: str,
    expected_message: str,
):
    """An empty grid, a valueless parameter and an unknown objective all fail loudly."""
    with pytest.raises(ValueError, match=expected_message):
        run_sweep(samples, grid, objective=objective)


def test_run_sweep_propagates_a_bad_grid_key(samples: list[Sample]):
    """A grid naming a field that does not exist is a ConfigError from apply_overrides."""
    with pytest.raises(ConfigError, match="Unknown field 'nope' for section 'detection'"):
        run_sweep(samples, {"detection.nope": (1, 2)}, objective="dice")


# ---------------------------------------------------------------------------
# Serialisation and reporting
# ---------------------------------------------------------------------------


def test_sweep_result_as_dict_round_trips_through_json_with_an_enum_value(
    sweeps_by_objective: dict[str, Any],
):
    """Enum grid values serialise as their plain string form, so json.dumps works."""
    result = sweeps_by_objective["dice"]
    payload = result.as_dict()

    # The grid really did put an enum into the overrides, which is what _jsonable is for.
    assert any(
        isinstance(value, SegmentationMethod)
        for point in result.points
        for _, value in point.overrides
    )

    restored = json.loads(json.dumps(payload))
    assert restored == payload
    assert set(restored) == {"objective", "best", "points"}
    assert restored["objective"] == "dice"
    assert restored["best"] == restored["points"][0]
    assert len(restored["points"]) == len(result.points)

    method = restored["best"]["overrides"]["segmentation.method"]
    assert type(method) is str
    assert method in {m.value for m in SegmentationMethod}


def test_sweep_point_as_dict_reports_every_metric(sweeps_by_objective: dict[str, Any]):
    """A point's dict carries all four metrics plus the objective's score."""
    point = sweeps_by_objective["iou"].best
    payload = point.as_dict()

    assert set(payload) == {"overrides", "foreground_f1", "detection_f1", "dice", "iou", "score"}
    assert payload["score"] == point.iou
    assert set(payload["overrides"]) == set(OBJECTIVE_GRID)


def test_format_sweep_table_lists_every_point_and_names_the_winner(
    sweeps_by_objective: dict[str, Any],
):
    """The table has one row per point, in ranked order, and calls out the best."""
    result = sweeps_by_objective["dice"]
    table = format_sweep_table(result)
    lines = table.splitlines()

    assert lines[0] == f"Sweep over {len(result.points)} configuration(s), maximising dice"
    assert lines[1].split() == ["parameters", "fg", "F", "det", "F", "dice", "iou"]

    rows = lines[2 : 2 + len(result.points)]
    assert len(rows) == len(result.points)
    for row, point in zip(rows, result.points, strict=True):
        assert row.strip().startswith(point.label)

    assert f"Best: {result.best.label}  (dice={result.best.score:.4f})" in table
    # Losing points appear only in their own row; the winner also appears in the footer.
    for point in result.points[1:]:
        assert table.count(point.label) == 1


# ---------------------------------------------------------------------------
# cli._parse_grid
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        pytest.param("detection.min_separation=1,2,3", [1, 2, 3], id="ints"),
        pytest.param("detection.min_distance_value=1.5,2.5", [1.5, 2.5], id="floats"),
        pytest.param("detection.min_distance_value=-2.5", [-2.5], id="negative-float"),
        pytest.param("segmentation.method=watershed", ["watershed"], id="bare-string"),
        pytest.param(
            "segmentation.method=watershed,region-growing",
            ["watershed", "region-growing"],
            id="hyphenated-strings",
        ),
        pytest.param("detection.min_separation= 5 , 7 ", [5, 7], id="surrounding-whitespace"),
    ],
)
def test_parse_grid_coerces_each_value(entry: str, expected: list[Any]):
    """Values become ints, then floats, then stay strings, keyed by the dotted name."""
    grid = _parse_grid([entry])

    key = entry.split("=", 1)[0]
    assert list(grid) == [key]
    assert grid[key] == expected
    assert [type(value) for value in grid[key]] == [type(value) for value in expected]


def test_parse_grid_reads_true_and_false_as_booleans():
    """``true``/``false`` become real bools, not the strings or the ints 1 and 0."""
    grid = _parse_grid(["foreground.fill_holes=true,False"])

    values = grid["foreground.fill_holes"]
    assert values[0] is True
    assert values[1] is False


def test_parse_grid_combines_repeated_entries_into_one_grid():
    """Each --grid flag contributes one axis, and the axes survive into run_sweep."""
    grid = _parse_grid(
        ["detection.min_separation=0,15", "segmentation.method=watershed,region-growing"]
    )

    assert grid == {
        "detection.min_separation": [0, 15],
        "segmentation.method": ["watershed", "region-growing"],
    }


def test_parse_grid_output_is_accepted_by_run_sweep(samples: list[Sample]):
    """The CLI parser and the sweep agree on the grid shape."""
    result = run_sweep(samples, _parse_grid(["detection.min_separation=0,15"]), objective="dice")

    assert len(result.points) == 2
    assert {dict(point.overrides)["detection.min_separation"] for point in result.points} == {0, 15}


@pytest.mark.parametrize(
    ("entry", "expected_message"),
    [
        pytest.param("detection.min_separation", "must look like section", id="missing-equals"),
        pytest.param("detection.min_separation=", "must look like section", id="empty-value"),
        pytest.param("detection.min_separation=   ", "must look like section", id="blank-value"),
        pytest.param("detection.min_separation=,,", "lists no values", id="only-separators"),
    ],
)
def test_parse_grid_rejects_malformed_entries(entry: str, expected_message: str):
    """An entry without ``=`` or without any value is a ConfigError."""
    with pytest.raises(ConfigError, match=expected_message):
        _parse_grid([entry])
