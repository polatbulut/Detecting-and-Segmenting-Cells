"""Immutable, validated configuration for each stage of the pipeline.

Every tunable constant that used to be a magic number or a default argument
lives here. The dataclasses are frozen so a configuration cannot drift once a
run has started, and each one validates its own invariants on construction so
bad values fail immediately rather than deep inside OpenCV.

The defaults describe the *improved* pipeline. :meth:`PipelineConfig.legacy`
reproduces the original algorithm exactly, so previously published numbers stay
reachable — see the results tables in the README.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from enum import StrEnum
from pathlib import Path
from typing import Any, Self

from cellseg.arrays import ensure_odd_positive

_MAX_UINT8 = 255


class SegmentationMethod(StrEnum):
    """Algorithm used to turn seed points into labelled regions."""

    #: Marker-controlled watershed over the source image. Splits touching cells
    #: along their membranes and is the default.
    WATERSHED = "watershed"

    #: The original breadth-first intensity-similarity flood from each seed.
    REGION_GROWING = "region-growing"


class ConfigError(ValueError):
    """Raised when a configuration file is malformed or names unknown settings."""


@dataclass(frozen=True, slots=True)
class ForegroundConfig:
    """Parameters for Otsu-based foreground mask estimation.

    The cells are outlined by bright membranes with darker interiors, so a raw
    Otsu threshold selects the membrane ridges and leaves cell bodies hollow.
    Filling those holes and closing across the remaining gaps recovers whole
    cell bodies, which is what the ground-truth mask annotates.

    Attributes:
        blur_kernel_size: Side length of the Gaussian blur kernel applied before
            thresholding. Must be a positive odd integer.
        morph_kernel_size: Side length of the elliptical structuring element used
            for the opening and closing passes. Must be a positive odd integer.
        open_iterations: Number of morphological opening iterations, which remove
            small bright speckles.
        close_iterations: Number of morphological closing iterations, which fill
            small holes inside the foreground.
        fill_holes: Whether to fill enclosed background pockets, converting
            membrane outlines into solid cell bodies. Set ``False`` for the
            original behaviour.
        closing_kernel_size: Side length of a second, larger closing pass applied
            after hole filling, which bridges the gaps in membranes the threshold
            broke. It seals outlines but does not itself fill them, so it only
            recovers whole cell bodies when ``fill_holes`` is also set; on its
            own it merely thickens the membrane ridges. ``0`` disables it. Must
            be odd when non-zero.
    """

    blur_kernel_size: int = 5
    morph_kernel_size: int = 3
    open_iterations: int = 1
    close_iterations: int = 1
    fill_holes: bool = True
    closing_kernel_size: int = 35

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
        # 0 disables the pass; every other value, negative included, is rejected
        # by ensure_odd_positive, so no separate negative branch is reachable.
        if self.closing_kernel_size:
            ensure_odd_positive(self.closing_kernel_size, "closing_kernel_size")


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
        min_separation: Minimum pixel distance between accepted cell centres.
            Peaks are taken strongest-first and weaker peaks within this radius
            are suppressed, which stops one cell from producing many seeds.
            ``0`` disables suppression, giving the original behaviour.
    """

    boundary_lower: int = 240
    boundary_upper: int = _MAX_UINT8
    smoothing_kernel_size: int = 5
    neighborhood_size: int = 3
    min_distance_value: float = 5.0
    min_separation: int = 15

    def __post_init__(self) -> None:
        """Validate the boundary intensity range, kernel sizes and separation.

        Raises:
            ValueError: If the boundary range is outside 0-255 or inverted, if a
                kernel size is not a positive odd integer, or if
                ``min_distance_value`` or ``min_separation`` is negative.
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
        if self.min_separation < 0:
            msg = f"min_separation must be non-negative, got {self.min_separation}"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class SegmentationConfig:
    """Parameters for turning seeds into labelled cell regions.

    Attributes:
        method: Which segmentation algorithm to run.
        intensity_threshold: Maximum absolute grayscale difference between a
            candidate pixel and its region's seed for the pixel to be absorbed.
            Used only by :attr:`SegmentationMethod.REGION_GROWING`.
        overlap_thresholds: Dice/IoU cut-offs at which segmentation quality is
            reported.
    """

    method: SegmentationMethod = SegmentationMethod.WATERSHED
    intensity_threshold: int = 20
    overlap_thresholds: tuple[float, ...] = (0.5, 0.75, 0.9)

    def __post_init__(self) -> None:
        """Validate the method, intensity threshold and overlap cut-offs.

        Raises:
            ValueError: If ``method`` is not a known method, ``intensity_threshold``
                is negative, or ``overlap_thresholds`` is empty or holds values
                outside (0, 1].
        """
        # Membership rather than isinstance: SegmentationMethod is a StrEnum, so
        # the equivalent plain string is accepted and behaves identically.
        if self.method not in tuple(SegmentationMethod):
            valid = ", ".join(m.value for m in SegmentationMethod)
            msg = f"method must be one of: {valid}; got {self.method!r}"
            raise ValueError(msg)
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


#: Configuration file section names and the dataclass each one populates.
_SECTION_TYPES: dict[str, Any] = {
    "foreground": ForegroundConfig,
    "detection": DetectionConfig,
    "segmentation": SegmentationConfig,
}


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Full configuration for one end-to-end pipeline run.

    Attributes:
        foreground: Stage 1 (foreground mask) parameters.
        detection: Stage 2 (cell centre detection) parameters.
        segmentation: Stage 3 (segmentation) parameters.
    """

    foreground: ForegroundConfig = field(default_factory=ForegroundConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)

    @classmethod
    def legacy(cls) -> Self:
        """Return the configuration reproducing the original published results.

        Hole filling and the large closing pass are off, peak suppression is
        disabled, and segmentation falls back to region growing.

        Returns:
            A configuration matching the pre-improvement algorithm.
        """
        return cls(
            foreground=ForegroundConfig(fill_holes=False, closing_kernel_size=0),
            detection=DetectionConfig(min_separation=0),
            segmentation=SegmentationConfig(method=SegmentationMethod.REGION_GROWING),
        )

    def apply_mapping(self, data: Mapping[str, Any]) -> Self:
        """Overlay the settings present in ``data`` onto this configuration.

        Only keys actually present are replaced, so a file specifying a single
        value leaves every other setting — including a ``legacy()`` baseline —
        untouched.

        Args:
            data: Mapping with optional ``foreground``, ``detection`` and
                ``segmentation`` sub-mappings, each holding field names of the
                corresponding dataclass.

        Returns:
            A new configuration with the overlay applied.

        Raises:
            ConfigError: If a section or key is unknown, a section is not a
                table, or a value is rejected by the corresponding dataclass.
        """
        unknown_sections = sorted(set(data) - _SECTION_TYPES.keys())
        if unknown_sections:
            valid = ", ".join(_SECTION_TYPES)
            msg = f"Unknown config section(s): {', '.join(unknown_sections)}. Valid: {valid}"
            raise ConfigError(msg)

        current: dict[str, Any] = {
            "foreground": self.foreground,
            "detection": self.detection,
            "segmentation": self.segmentation,
        }
        for name, config_type in _SECTION_TYPES.items():
            values = data.get(name)
            if values is None:
                continue
            if not isinstance(values, Mapping):
                msg = f"Config section [{name}] must be a table, got {type(values).__name__}"
                raise ConfigError(msg)
            allowed = {f.name for f in fields(config_type)}
            unknown = sorted(set(values) - allowed)
            if unknown:
                msg = (
                    f"Unknown key(s) in [{name}]: {', '.join(unknown)}. "
                    f"Valid: {', '.join(sorted(allowed))}"
                )
                raise ConfigError(msg)
            prepared = dict(values)
            if name == "segmentation":
                if "method" in prepared:
                    prepared["method"] = parse_segmentation_method(prepared["method"])
                if "overlap_thresholds" in prepared:
                    prepared["overlap_thresholds"] = tuple(prepared["overlap_thresholds"])
            try:
                current[name] = replace(current[name], **prepared)
            except (TypeError, ValueError) as error:
                msg = f"Invalid value in [{name}]: {error}"
                raise ConfigError(msg) from error
        return replace(self, **current)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> Self:
        """Build a configuration from a nested mapping, over the standard defaults.

        Args:
            data: Mapping as accepted by :meth:`apply_mapping`.

        Returns:
            The configuration described by ``data``.

        Raises:
            ConfigError: If a section or key is unknown, or a value is rejected
                by the corresponding dataclass.
        """
        return cls().apply_mapping(data)

    @staticmethod
    def read_toml(path: Path) -> dict[str, Any]:
        """Read and parse a TOML configuration file without applying it.

        Args:
            path: Path to the TOML file.

        Returns:
            The parsed mapping.

        Raises:
            ConfigError: If the file is missing or is not valid TOML.
        """
        if not path.is_file():
            msg = f"Config file {path} does not exist"
            raise ConfigError(msg)
        try:
            return tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as error:
            msg = f"Could not parse TOML config at {path}: {error}"
            raise ConfigError(msg) from error

    def apply_toml(self, path: Path) -> Self:
        """Overlay a TOML file's settings onto this configuration.

        Args:
            path: Path to the TOML file.

        Returns:
            A new configuration with the file's settings applied.

        Raises:
            ConfigError: If the file is missing, is not valid TOML, or names an
                unknown section, key or value.
        """
        return self.apply_mapping(self.read_toml(path))

    @classmethod
    def from_toml(cls, path: Path) -> Self:
        """Load a configuration from a TOML file, over the standard defaults.

        Args:
            path: Path to the TOML file.

        Returns:
            The configuration described by the file.

        Raises:
            ConfigError: If the file is missing, is not valid TOML, or names an
                unknown section, key or value.
        """
        return cls().apply_toml(path)

    def evolve(
        self,
        *,
        foreground: ForegroundConfig | None = None,
        detection: DetectionConfig | None = None,
        segmentation: SegmentationConfig | None = None,
    ) -> Self:
        """Return a copy with whole stage sections replaced.

        Args:
            foreground: Replacement stage 1 settings, or ``None`` to keep.
            detection: Replacement stage 2 settings, or ``None`` to keep.
            segmentation: Replacement stage 3 settings, or ``None`` to keep.

        Returns:
            The updated configuration.
        """
        overrides: dict[str, Any] = {}
        if foreground is not None:
            overrides["foreground"] = foreground
        if detection is not None:
            overrides["detection"] = detection
        if segmentation is not None:
            overrides["segmentation"] = segmentation
        return replace(self, **overrides)


def parse_segmentation_method(value: object) -> SegmentationMethod:
    """Coerce a configuration value into a :class:`SegmentationMethod`.

    Args:
        value: Raw value, normally a string from a config file.

    Returns:
        The matching method.

    Raises:
        ConfigError: If ``value`` does not name a known method.
    """
    if isinstance(value, SegmentationMethod):
        return value
    valid = ", ".join(m.value for m in SegmentationMethod)
    if not isinstance(value, str):
        msg = f"Segmentation method must be a string, got {type(value).__name__}. Valid: {valid}"
        raise ConfigError(msg)
    try:
        return SegmentationMethod(value)
    except ValueError as error:
        msg = f"Unknown segmentation method {value!r}. Valid: {valid}"
        raise ConfigError(msg) from error
