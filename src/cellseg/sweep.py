"""Grid search over pipeline parameters.

Every constant in :mod:`cellseg.config` was originally chosen by hand. This
module makes that choice reproducible: give it a grid of candidate values and it
reports which combination scores best on the annotated data, so a tuning claim
can be re-derived instead of taken on trust.

.. warning::
   With only a handful of annotated images there is no held-out set, so a swept
   value is fitted to the data it is scored on. Prefer a value sitting on a broad
   plateau of the reported table over the exact arg-max.
"""

from __future__ import annotations

import itertools
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from typing import Any

from cellseg.config import (
    ConfigError,
    DetectionConfig,
    ForegroundConfig,
    PipelineConfig,
    SegmentationConfig,
    parse_segmentation_method,
)
from cellseg.dataset import Sample
from cellseg.metrics import aggregate_scores
from cellseg.pipeline import process_sample

logger = logging.getLogger(__name__)

SECTIONS: dict[str, Any] = {
    "foreground": ForegroundConfig,
    "detection": DetectionConfig,
    "segmentation": SegmentationConfig,
}

#: Objectives a sweep can maximise.
OBJECTIVES = ("foreground_f1", "detection_f1", "dice", "iou")


@dataclass(frozen=True, slots=True)
class SweepPoint:
    """One evaluated grid point.

    Attributes:
        overrides: The dotted parameter values that produced this point.
        foreground_f1: Mean stage-1 F-score across the scored samples.
        detection_f1: Mean stage-2 F-score across the scored samples.
        dice: Mean Dice share at the primary (first) overlap threshold.
        iou: Mean IoU share at the primary (first) overlap threshold.
        score: The value of the selected objective, which the sweep maximises.
    """

    overrides: tuple[tuple[str, Any], ...]
    foreground_f1: float
    detection_f1: float
    dice: float
    iou: float
    score: float

    @property
    def label(self) -> str:
        """Return a compact ``key=value`` rendering of this point's overrides."""
        return " ".join(f"{key}={value}" for key, value in self.overrides)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view of this point."""
        return {
            "overrides": {key: _jsonable(value) for key, value in self.overrides},
            "foreground_f1": self.foreground_f1,
            "detection_f1": self.detection_f1,
            "dice": self.dice,
            "iou": self.iou,
            "score": self.score,
        }


@dataclass(frozen=True, slots=True)
class SweepResult:
    """Every evaluated grid point plus the winner.

    Attributes:
        objective: Which metric was maximised.
        points: Every evaluated point, best first.
        best: The highest-scoring point.
    """

    objective: str
    points: tuple[SweepPoint, ...]
    best: SweepPoint

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view of the whole sweep."""
        return {
            "objective": self.objective,
            "best": self.best.as_dict(),
            "points": [point.as_dict() for point in self.points],
        }


def _jsonable(value: object) -> bool | int | float | str:
    """Convert a parameter value into something ``json.dumps`` accepts.

    Args:
        value: Raw parameter value.

    Returns:
        The value unchanged when it is already a JSON scalar, otherwise its
        ``str()``. :class:`~cellseg.config.SegmentationMethod` passes through
        untouched because a ``StrEnum`` member *is* a ``str``; ``json.dumps``
        still writes it as its plain value.
    """
    return value if isinstance(value, (bool, int, float, str)) else str(value)


def apply_overrides(config: PipelineConfig, overrides: Mapping[str, Any]) -> PipelineConfig:
    """Return a copy of ``config`` with dotted parameters replaced.

    Args:
        config: Starting configuration.
        overrides: Mapping of ``"section.field"`` to a value, e.g.
            ``{"detection.min_separation": 11}``.

    Returns:
        The updated configuration.

    Raises:
        ConfigError: If a key is not ``section.field``, names an unknown section
            or field, or the value is rejected by the stage's validation.
    """
    grouped: dict[str, dict[str, Any]] = {name: {} for name in SECTIONS}
    for dotted, raw_value in overrides.items():
        section, _, fieldname = dotted.partition(".")
        if not fieldname:
            msg = f"Override {dotted!r} must be written as 'section.field'"
            raise ConfigError(msg)
        if section not in SECTIONS:
            msg = (
                f"Unknown section {section!r} in override {dotted!r}. Valid: {', '.join(SECTIONS)}"
            )
            raise ConfigError(msg)
        allowed = {f.name for f in fields(SECTIONS[section])}
        if fieldname not in allowed:
            msg = (
                f"Unknown field {fieldname!r} for section {section!r}. "
                f"Valid: {', '.join(sorted(allowed))}"
            )
            raise ConfigError(msg)
        value = (
            parse_segmentation_method(raw_value)
            if section == "segmentation" and fieldname == "method"
            else raw_value
        )
        grouped[section][fieldname] = value

    try:
        return PipelineConfig(
            foreground=replace(config.foreground, **grouped["foreground"]),
            detection=replace(config.detection, **grouped["detection"]),
            segmentation=replace(config.segmentation, **grouped["segmentation"]),
        )
    except (TypeError, ValueError) as error:
        msg = f"Invalid override value: {error}"
        raise ConfigError(msg) from error


def evaluate_config(samples: Sequence[Sample], config: PipelineConfig) -> tuple[float, ...]:
    """Score one configuration across every annotated sample.

    Args:
        samples: Samples to score; unannotated ones are ignored.
        config: Configuration to evaluate.

    Returns:
        ``(foreground_f1, detection_f1, dice, iou)``, each averaged over the
        scored samples, using the first overlap threshold for dice and iou.

    Raises:
        ValueError: If no sample carries ground truth.
    """
    results = [process_sample(sample, config) for sample in samples if sample.has_ground_truth]
    if not results:
        msg = "A sweep needs at least one annotated sample to score against"
        raise ValueError(msg)
    foreground = aggregate_scores([r.foreground_metrics.f1 for r in results])  # type: ignore[union-attr]
    detection = aggregate_scores([r.detection_metrics.f1 for r in results])  # type: ignore[union-attr]
    dice = aggregate_scores([r.overlap_metrics.dice[0] for r in results])  # type: ignore[union-attr]
    iou = aggregate_scores([r.overlap_metrics.iou[0] for r in results])  # type: ignore[union-attr]
    return foreground.mean, detection.mean, dice.mean, iou.mean


def run_sweep(
    samples: Sequence[Sample],
    grid: Mapping[str, Sequence[Any]],
    base_config: PipelineConfig | None = None,
    objective: str = "dice",
) -> SweepResult:
    """Evaluate every combination in ``grid`` and report the best.

    Args:
        samples: Annotated samples to score against.
        grid: Mapping of ``"section.field"`` to the values to try. The full
            Cartesian product is evaluated.
        base_config: Configuration to start from. Defaults to the standard
            :class:`~cellseg.config.PipelineConfig`.
        objective: Which metric to maximise; one of :data:`OBJECTIVES`.

    Returns:
        Every point evaluated, sorted best first.

    Raises:
        ValueError: If ``grid`` is empty, a parameter has no values, ``objective``
            is unknown, or no sample carries ground truth.
        ConfigError: If a grid key or value is invalid.
    """
    if objective not in OBJECTIVES:
        msg = f"Unknown objective {objective!r}. Valid: {', '.join(OBJECTIVES)}"
        raise ValueError(msg)
    if not grid:
        msg = "A sweep needs at least one parameter to vary"
        raise ValueError(msg)
    for key, values in grid.items():
        if not values:
            msg = f"Sweep parameter {key!r} has no values to try"
            raise ValueError(msg)

    base = base_config or PipelineConfig()
    keys = list(grid)
    combinations = list(itertools.product(*(list(grid[key]) for key in keys)))
    logger.info("Evaluating %d configuration(s) on %d sample(s)", len(combinations), len(samples))

    objective_index = {"foreground_f1": 0, "detection_f1": 1, "dice": 2, "iou": 3}[objective]
    points: list[SweepPoint] = []
    for index, combination in enumerate(combinations, start=1):
        overrides = dict(zip(keys, combination, strict=True))
        config = apply_overrides(base, overrides)
        scores = evaluate_config(samples, config)
        point = SweepPoint(
            overrides=tuple(overrides.items()),
            foreground_f1=scores[0],
            detection_f1=scores[1],
            dice=scores[2],
            iou=scores[3],
            score=scores[objective_index],
        )
        points.append(point)
        logger.info("  [%d/%d] %s -> %.4f", index, len(combinations), point.label, point.score)

    points.sort(key=lambda p: -p.score)
    return SweepResult(objective=objective, points=tuple(points), best=points[0])


def format_sweep_table(result: SweepResult) -> str:
    """Render a sweep as a fixed-width table, best first.

    Args:
        result: The sweep to render.

    Returns:
        A multi-line string suitable for printing to a terminal.
    """
    label_width = max(len("parameters"), *(len(p.label) for p in result.points))
    lines = [
        f"Sweep over {len(result.points)} configuration(s), maximising {result.objective}",
        f"  {'parameters':<{label_width}}   fg F   det F    dice     iou",
    ]
    lines.extend(
        f"  {point.label:<{label_width}}  {point.foreground_f1:.3f}  {point.detection_f1:.3f}  "
        f"{point.dice:.3f}  {point.iou:.3f}"
        for point in result.points
    )
    lines.append("")
    lines.append(f"Best: {result.best.label}  ({result.objective}={result.best.score:.4f})")
    lines.append(
        "Note: with few annotated images this is fitted to the data it is scored on; "
        "prefer a value on a plateau over the exact arg-max."
    )
    return "\n".join(lines)
