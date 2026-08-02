"""Tests for the validated configuration objects and the array helpers.

Covers :mod:`cellseg.config` (defaults, immutability, every validation branch
that raises, the legacy preset, TOML/mapping loading, method parsing and
``evolve``) and :mod:`cellseg.arrays` (both the accepting and the rejecting path
of each helper).
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import FrozenInstanceError
from typing import Any

import numpy as np
import pytest

from cellseg.arrays import (
    InvalidArrayError,
    ensure_2d,
    ensure_binary_mask,
    ensure_color_image,
    ensure_odd_positive,
    ensure_same_shape,
)
from cellseg.config import (
    ConfigError,
    DetectionConfig,
    ForegroundConfig,
    PipelineConfig,
    SegmentationConfig,
    SegmentationMethod,
    parse_segmentation_method,
)

CONFIG_CLASSES = (ForegroundConfig, DetectionConfig, SegmentationConfig, PipelineConfig)


def write_toml(tmp_path, text, name="config.toml"):
    """Write ``text`` to a TOML file under ``tmp_path`` and return its path."""
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# ForegroundConfig
# ---------------------------------------------------------------------------


def test_foreground_defaults_match_docstring():
    """Default ForegroundConfig is 5/3/1/1 with hole filling and a 35-pixel closing."""
    config = ForegroundConfig()
    assert config.blur_kernel_size == 5
    assert config.morph_kernel_size == 3
    assert config.open_iterations == 1
    assert config.close_iterations == 1
    assert config.fill_holes is True
    assert config.closing_kernel_size == 35


@pytest.mark.parametrize("field", ["blur_kernel_size", "morph_kernel_size"])
@pytest.mark.parametrize("value", [0, -1, -3, 2, 4, 100])
def test_foreground_rejects_non_odd_positive_kernels(field, value):
    """Even, zero and negative kernel sizes are rejected, naming the field."""
    with pytest.raises(ValueError, match=f"^{field} must be a positive odd integer, got {value}$"):
        ForegroundConfig(**{field: value})


@pytest.mark.parametrize("field", ["open_iterations", "close_iterations"])
@pytest.mark.parametrize("value", [-1, -7])
def test_foreground_rejects_negative_iterations(field, value):
    """Negative morphology iteration counts are rejected, naming the field."""
    with pytest.raises(ValueError, match=f"^{field} must be non-negative, got {value}$"):
        ForegroundConfig(**{field: value})


def test_foreground_accepts_zero_iterations_and_unit_kernels():
    """Zero iterations and 1-pixel kernels sit exactly on the accepted boundary."""
    config = ForegroundConfig(
        blur_kernel_size=1,
        morph_kernel_size=1,
        open_iterations=0,
        close_iterations=0,
    )
    assert config == ForegroundConfig(1, 1, 0, 0)


@pytest.mark.parametrize("value", [2, 34, 36, 100])
def test_foreground_rejects_even_closing_kernel_size(value):
    """A non-zero second closing kernel must be odd so it has a centre pixel."""
    pattern = f"^closing_kernel_size must be a positive odd integer, got {value}$"
    with pytest.raises(ValueError, match=pattern):
        ForegroundConfig(closing_kernel_size=value)


@pytest.mark.parametrize("value", [-1, -2, -35])
def test_foreground_rejects_negative_closing_kernel_size(value):
    """Negative sizes are rejected; only 0 (disabled) and positive odd sizes pass."""
    with pytest.raises(ValueError, match=f"closing_kernel_size .*got {value}$"):
        ForegroundConfig(closing_kernel_size=value)


def test_foreground_accepts_zero_closing_kernel_size():
    """Zero is the documented way to disable the extra closing pass."""
    assert ForegroundConfig(closing_kernel_size=0).closing_kernel_size == 0


@pytest.mark.parametrize("value", [1, 3, 35, 99])
def test_foreground_accepts_positive_odd_closing_kernel_size(value):
    """Any positive odd size is a valid second closing kernel."""
    assert ForegroundConfig(closing_kernel_size=value).closing_kernel_size == value


@pytest.mark.parametrize("fill_holes", [True, False])
def test_foreground_fill_holes_is_stored_verbatim(fill_holes):
    """fill_holes is a plain flag with no coercion or validation."""
    assert ForegroundConfig(fill_holes=fill_holes).fill_holes is fill_holes


# ---------------------------------------------------------------------------
# DetectionConfig
# ---------------------------------------------------------------------------


def test_detection_defaults_match_docstring():
    """Default DetectionConfig is the 240-255 band with 5/3/5.0 tuning and 15-pixel NMS."""
    config = DetectionConfig()
    assert config.boundary_lower == 240
    assert config.boundary_upper == 255
    assert config.smoothing_kernel_size == 5
    assert config.neighborhood_size == 3
    assert config.min_distance_value == 5.0
    assert config.min_separation == 15


@pytest.mark.parametrize(
    ("kwargs", "field", "value"),
    [
        ({"boundary_lower": -1}, "boundary_lower", -1),
        ({"boundary_lower": 256}, "boundary_lower", 256),
        ({"boundary_lower": 1000}, "boundary_lower", 1000),
        ({"boundary_upper": -1}, "boundary_upper", -1),
        ({"boundary_upper": 256}, "boundary_upper", 256),
    ],
)
def test_detection_rejects_boundary_outside_uint8_range(kwargs, field, value):
    """Boundary bounds must lie in [0, 255]; the message names field and value."""
    pattern = f"^{field} must be within {re.escape('[0, 255]')}, got {value}$"
    with pytest.raises(ValueError, match=pattern):
        DetectionConfig(**kwargs)


def test_detection_rejects_inverted_boundary_range():
    """A lower bound above the upper bound is rejected with both values quoted."""
    pattern = re.escape("boundary_lower (250) must not exceed boundary_upper (240)")
    with pytest.raises(ValueError, match=f"^{pattern}$"):
        DetectionConfig(boundary_lower=250, boundary_upper=240)


@pytest.mark.parametrize(("lower", "upper"), [(0, 0), (255, 255), (0, 255), (17, 17)])
def test_detection_accepts_boundary_range_extremes(lower, upper):
    """0, 255 and lower == upper are all inside the accepted range."""
    config = DetectionConfig(boundary_lower=lower, boundary_upper=upper)
    assert (config.boundary_lower, config.boundary_upper) == (lower, upper)


@pytest.mark.parametrize("field", ["smoothing_kernel_size", "neighborhood_size"])
@pytest.mark.parametrize("value", [0, -1, 2, 8])
def test_detection_rejects_non_odd_positive_kernels(field, value):
    """Even, zero and negative kernel sizes are rejected, naming the field."""
    with pytest.raises(ValueError, match=f"^{field} must be a positive odd integer, got {value}$"):
        DetectionConfig(**{field: value})


@pytest.mark.parametrize("value", [-0.5, -1, -1e-9])
def test_detection_rejects_negative_min_distance_value(value):
    """A negative peak cut-off is rejected and echoed back in the message."""
    pattern = f"^min_distance_value must be non-negative, got {re.escape(str(value))}$"
    with pytest.raises(ValueError, match=pattern):
        DetectionConfig(min_distance_value=value)


def test_detection_accepts_zero_min_distance_value():
    """Zero is the smallest accepted peak cut-off (the check is < 0, not <= 0)."""
    assert DetectionConfig(min_distance_value=0.0).min_distance_value == 0.0


@pytest.mark.parametrize("value", [-1, -15])
def test_detection_rejects_negative_min_separation(value):
    """A negative suppression radius is meaningless and is rejected."""
    pattern = f"^min_separation must be non-negative, got {value}$"
    with pytest.raises(ValueError, match=pattern):
        DetectionConfig(min_separation=value)


@pytest.mark.parametrize("value", [0, 1, 15, 200])
def test_detection_accepts_non_negative_min_separation(value):
    """Zero disables suppression and is accepted: the check is < 0, not <= 0."""
    assert DetectionConfig(min_separation=value).min_separation == value


def test_detection_validates_range_before_ordering():
    """An out-of-range lower bound reports the range error, not the ordering one."""
    pattern = f"^boundary_lower must be within {re.escape('[0, 255]')}, got 300$"
    with pytest.raises(ValueError, match=pattern):
        DetectionConfig(boundary_lower=300, boundary_upper=200)


# ---------------------------------------------------------------------------
# SegmentationConfig
# ---------------------------------------------------------------------------


def test_segmentation_defaults_match_docstring():
    """Default SegmentationConfig is watershed, threshold 20, 0.5/0.75/0.9 cut-offs."""
    config = SegmentationConfig()
    assert config.method is SegmentationMethod.WATERSHED
    assert config.intensity_threshold == 20
    assert config.overlap_thresholds == (0.5, 0.75, 0.9)


@pytest.mark.parametrize(
    ("method", "raw"),
    [
        (SegmentationMethod.WATERSHED, "watershed"),
        (SegmentationMethod.REGION_GROWING, "region-growing"),
    ],
)
def test_segmentation_method_is_a_str_enum(method, raw):
    """SegmentationMethod members are strings, so they compare equal to their values."""
    assert issubclass(SegmentationMethod, str)
    assert method.value == raw
    assert method == raw
    assert isinstance(method, str)


def test_segmentation_method_lists_watershed_first():
    """Membership order is watershed (the default) then the legacy region growing."""
    assert tuple(SegmentationMethod) == (
        SegmentationMethod.WATERSHED,
        SegmentationMethod.REGION_GROWING,
    )


@pytest.mark.parametrize("method", list(SegmentationMethod))
def test_segmentation_accepts_the_plain_string_form_of_each_method(method):
    """A raw string from a config file is accepted and behaves as the enum member."""
    raw: Any = str(method.value)
    from_string = SegmentationConfig(method=raw)
    assert from_string.method == method
    assert from_string == SegmentationConfig(method=method)


@pytest.mark.parametrize("value", ["", "Watershed", "region_growing", "flood"])
def test_segmentation_rejects_unknown_method(value):
    """An unrecognised method is rejected, listing the valid values."""
    message = f"method must be one of: watershed, region-growing; got {value!r}"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        SegmentationConfig(method=value)


@pytest.mark.parametrize("value", [-1, -20])
def test_segmentation_rejects_negative_intensity_threshold(value):
    """A negative absolute-difference threshold is meaningless and is rejected."""
    pattern = f"^intensity_threshold must be non-negative, got {value}$"
    with pytest.raises(ValueError, match=pattern):
        SegmentationConfig(intensity_threshold=value)


def test_segmentation_accepts_zero_intensity_threshold():
    """Zero tolerance is accepted: the check is < 0, not <= 0."""
    assert SegmentationConfig(intensity_threshold=0).intensity_threshold == 0


def test_segmentation_rejects_empty_overlap_thresholds():
    """An empty cut-off tuple would produce an empty report and is rejected."""
    with pytest.raises(ValueError, match=r"^overlap_thresholds must not be empty$"):
        SegmentationConfig(overlap_thresholds=())


@pytest.mark.parametrize("value", [0.0, -0.25, 1.5, 2.0])
def test_segmentation_rejects_overlap_thresholds_outside_unit_interval(value):
    """Cut-offs must lie in (0, 1]; 0 and anything above 1 are rejected."""
    pattern = f"^overlap thresholds must lie in {re.escape('(0, 1]')}, got {re.escape(str(value))}$"
    with pytest.raises(ValueError, match=pattern):
        SegmentationConfig(overlap_thresholds=(value,))


def test_segmentation_reports_first_offending_overlap_threshold():
    """Validation walks the tuple in order and reports the first bad value."""
    pattern = f"^overlap thresholds must lie in {re.escape('(0, 1]')}, got 1.5$"
    with pytest.raises(ValueError, match=pattern):
        SegmentationConfig(overlap_thresholds=(0.5, 1.5, 3.0))


@pytest.mark.parametrize("thresholds", [(1.0,), (0.001,), (0.25, 1.0)])
def test_segmentation_accepts_thresholds_on_the_unit_boundary(thresholds):
    """1.0 is inclusive and small positive cut-offs are fine."""
    assert SegmentationConfig(overlap_thresholds=thresholds).overlap_thresholds == thresholds


# ---------------------------------------------------------------------------
# PipelineConfig
# ---------------------------------------------------------------------------


def test_pipeline_defaults_are_the_stage_defaults():
    """PipelineConfig composes the default configuration of all three stages."""
    config = PipelineConfig()
    assert config.foreground == ForegroundConfig()
    assert config.detection == DetectionConfig()
    assert config.segmentation == SegmentationConfig()


def test_pipeline_defaults_are_fresh_objects_per_instance():
    """Each PipelineConfig builds its own stage configs (default_factory, not a shared default)."""
    first = PipelineConfig()
    second = PipelineConfig()
    assert first.foreground is not second.foreground
    assert first.detection is not second.detection
    assert first.segmentation is not second.segmentation


def test_pipeline_keeps_supplied_stage_configs():
    """Explicit stage configs are stored unchanged and by identity."""
    foreground = ForegroundConfig(blur_kernel_size=7)
    detection = DetectionConfig(neighborhood_size=9)
    segmentation = SegmentationConfig(intensity_threshold=3)
    config = PipelineConfig(
        foreground=foreground,
        detection=detection,
        segmentation=segmentation,
    )
    assert config.foreground is foreground
    assert config.detection is detection
    assert config.segmentation is segmentation
    assert config == PipelineConfig(foreground, detection, segmentation)


# ---------------------------------------------------------------------------
# PipelineConfig.legacy
# ---------------------------------------------------------------------------


def test_legacy_disables_every_improvement():
    """legacy() turns off hole filling, the extra closing, NMS and watershed."""
    config = PipelineConfig.legacy()
    assert config.foreground.fill_holes is False
    assert config.foreground.closing_kernel_size == 0
    assert config.detection.min_separation == 0
    assert config.segmentation.method is SegmentationMethod.REGION_GROWING


def test_legacy_keeps_the_shared_defaults():
    """Only the four improvement switches differ; the rest of the tuning is untouched."""
    legacy = PipelineConfig.legacy()
    default = PipelineConfig()
    assert legacy.foreground.blur_kernel_size == default.foreground.blur_kernel_size
    assert legacy.foreground.morph_kernel_size == default.foreground.morph_kernel_size
    assert legacy.detection.boundary_lower == default.detection.boundary_lower
    assert legacy.detection.min_distance_value == default.detection.min_distance_value
    assert legacy.segmentation.intensity_threshold == default.segmentation.intensity_threshold
    assert legacy.segmentation.overlap_thresholds == default.segmentation.overlap_thresholds


def test_legacy_differs_from_the_default_configuration():
    """The improved defaults are a genuinely different configuration from the legacy one."""
    assert PipelineConfig.legacy() != PipelineConfig()


def test_legacy_returns_an_equal_but_fresh_config_each_call():
    """legacy() is a factory, not a shared singleton."""
    first = PipelineConfig.legacy()
    second = PipelineConfig.legacy()
    assert first == second
    assert first is not second


# ---------------------------------------------------------------------------
# PipelineConfig.from_mapping
# ---------------------------------------------------------------------------


def test_from_mapping_empty_gives_the_defaults():
    """An empty mapping omits every section, so every stage keeps its defaults."""
    assert PipelineConfig.from_mapping({}) == PipelineConfig()


def test_from_mapping_applies_only_the_keys_given():
    """Keys present override; sibling keys in the same section keep their defaults."""
    config = PipelineConfig.from_mapping({"foreground": {"blur_kernel_size": 7}})
    assert config.foreground.blur_kernel_size == 7
    assert config.foreground.closing_kernel_size == 35
    assert config.detection == DetectionConfig()
    assert config.segmentation == SegmentationConfig()


def test_from_mapping_can_reconstruct_the_legacy_configuration():
    """The improvement switches are all reachable from a plain mapping."""
    config = PipelineConfig.from_mapping(
        {
            "foreground": {"fill_holes": False, "closing_kernel_size": 0},
            "detection": {"min_separation": 0},
            "segmentation": {"method": "region-growing"},
        }
    )
    assert config == PipelineConfig.legacy()


def test_from_mapping_rejects_unknown_section():
    """A misspelled section name is reported with the valid section names."""
    pattern = "^Unknown config section\\(s\\): fourground\\. Valid: "
    with pytest.raises(ConfigError, match=pattern):
        PipelineConfig.from_mapping({"fourground": {"blur_kernel_size": 3}})


def test_from_mapping_lists_every_unknown_section_sorted():
    """All unknown sections are reported at once, in sorted order."""
    with pytest.raises(ConfigError, match=r"^Unknown config section\(s\): aaa, zzz\."):
        PipelineConfig.from_mapping({"zzz": {}, "aaa": {}})


def test_from_mapping_rejects_unknown_key_within_a_section():
    """A key that is not a field of the stage dataclass is rejected, listing valid keys."""
    with pytest.raises(ConfigError, match=r"^Unknown key\(s\) in \[detection\]: min_seperation\."):
        PipelineConfig.from_mapping({"detection": {"min_seperation": 15}})


def test_from_mapping_unknown_key_message_lists_the_valid_keys():
    """The message names the fields the section actually accepts."""
    with pytest.raises(ConfigError, match=r"Valid: .*closing_kernel_size.*fill_holes"):
        PipelineConfig.from_mapping({"foreground": {"nope": 1}})


@pytest.mark.parametrize(
    ("value", "type_name"),
    [(5, "int"), ("watershed", "str"), ([1, 2], "list"), (True, "bool")],
)
def test_from_mapping_rejects_non_table_section(value, type_name):
    """A section must be a mapping, not a scalar or a list."""
    pattern = f"^Config section \\[segmentation\\] must be a table, got {type_name}$"
    with pytest.raises(ConfigError, match=pattern):
        PipelineConfig.from_mapping({"segmentation": value})


def test_from_mapping_treats_a_none_section_as_absent():
    """An explicitly null section is skipped rather than rejected."""
    assert PipelineConfig.from_mapping({"foreground": None}) == PipelineConfig()


def test_from_mapping_surfaces_a_rejected_value_as_config_error():
    """A dataclass ValueError is re-raised as ConfigError naming the section."""
    pattern = (
        r"^Invalid value in \[foreground\]: "
        r"blur_kernel_size must be a positive odd integer, got 4$"
    )
    with pytest.raises(ConfigError, match=pattern):
        PipelineConfig.from_mapping({"foreground": {"blur_kernel_size": 4}})


def test_from_mapping_surfaces_a_rejected_value_chained_to_its_cause():
    """The original ValueError is kept as __cause__ for debugging."""
    with pytest.raises(ConfigError) as excinfo:
        PipelineConfig.from_mapping({"detection": {"min_separation": -1}})
    assert isinstance(excinfo.value.__cause__, ValueError)
    assert "min_separation must be non-negative" in str(excinfo.value)


def test_from_mapping_rejects_unknown_method_as_config_error():
    """An unknown method string is a ConfigError, not a bare ValueError."""
    pattern = r"^Unknown segmentation method 'flood'\. Valid: watershed, region-growing$"
    with pytest.raises(ConfigError, match=pattern):
        PipelineConfig.from_mapping({"segmentation": {"method": "flood"}})


def test_config_error_is_a_value_error():
    """ConfigError stays catchable as ValueError for callers that only expect that."""
    assert issubclass(ConfigError, ValueError)


# ---------------------------------------------------------------------------
# PipelineConfig.from_toml
# ---------------------------------------------------------------------------


def test_from_toml_round_trips_a_full_configuration(tmp_path):
    """Every section and the improvement switches survive a TOML round trip."""
    path = write_toml(
        tmp_path,
        """
        [foreground]
        blur_kernel_size = 7
        fill_holes = false
        closing_kernel_size = 21

        [detection]
        boundary_lower = 200
        min_separation = 9

        [segmentation]
        method = "region-growing"
        intensity_threshold = 12
        overlap_thresholds = [0.5, 0.8]
        """,
    )
    config = PipelineConfig.from_toml(path)
    assert config == PipelineConfig(
        foreground=ForegroundConfig(blur_kernel_size=7, fill_holes=False, closing_kernel_size=21),
        detection=DetectionConfig(boundary_lower=200, min_separation=9),
        segmentation=SegmentationConfig(
            method=SegmentationMethod.REGION_GROWING,
            intensity_threshold=12,
            overlap_thresholds=(0.5, 0.8),
        ),
    )


def test_from_toml_converts_an_array_to_a_tuple(tmp_path):
    """TOML arrays parse as lists; overlap_thresholds is stored as an immutable tuple."""
    path = write_toml(tmp_path, "[segmentation]\noverlap_thresholds = [0.25, 0.5, 1.0]\n")
    thresholds = PipelineConfig.from_toml(path).segmentation.overlap_thresholds
    assert thresholds == (0.25, 0.5, 1.0)
    assert isinstance(thresholds, tuple)


def test_from_toml_empty_file_gives_the_defaults(tmp_path):
    """A file with no sections is equivalent to an empty mapping."""
    assert PipelineConfig.from_toml(write_toml(tmp_path, "")) == PipelineConfig()


def test_from_toml_rejects_a_missing_file(tmp_path):
    """A path that does not exist is reported before any parsing is attempted."""
    missing = tmp_path / "absent.toml"
    with pytest.raises(
        ConfigError, match=f"^Config file {re.escape(str(missing))} does not exist$"
    ):
        PipelineConfig.from_toml(missing)


def test_from_toml_rejects_a_directory(tmp_path):
    """is_file() also rejects a directory, which cannot be read as TOML."""
    with pytest.raises(ConfigError, match=r"does not exist$"):
        PipelineConfig.from_toml(tmp_path)


def test_from_toml_rejects_malformed_toml(tmp_path):
    """A syntax error is reported as ConfigError quoting the offending path."""
    path = write_toml(tmp_path, "[foreground\nblur_kernel_size = = 5\n")
    with pytest.raises(
        ConfigError, match=f"^Could not parse TOML config at {re.escape(str(path))}"
    ):
        PipelineConfig.from_toml(path)


def test_from_toml_malformed_is_chained_to_the_decode_error(tmp_path):
    """The tomllib failure is preserved as __cause__."""
    path = write_toml(tmp_path, "not = = toml")
    with pytest.raises(ConfigError) as excinfo:
        PipelineConfig.from_toml(path)
    assert isinstance(excinfo.value.__cause__, tomllib.TOMLDecodeError)


def test_from_toml_rejects_unknown_section(tmp_path):
    """Section validation applies to files exactly as it does to mappings."""
    path = write_toml(tmp_path, "[postprocessing]\nenabled = true\n")
    with pytest.raises(ConfigError, match=r"^Unknown config section\(s\): postprocessing\."):
        PipelineConfig.from_toml(path)


def test_from_toml_rejects_unknown_key(tmp_path):
    """Key validation applies to files exactly as it does to mappings."""
    path = write_toml(tmp_path, "[foreground]\nfill_holes_please = true\n")
    with pytest.raises(
        ConfigError, match=r"^Unknown key\(s\) in \[foreground\]: fill_holes_please"
    ):
        PipelineConfig.from_toml(path)


def test_from_toml_rejects_a_non_table_section(tmp_path):
    """A top-level scalar named like a section is not a table and is rejected."""
    path = write_toml(tmp_path, "detection = 5\n")
    with pytest.raises(
        ConfigError, match=r"^Config section \[detection\] must be a table, got int"
    ):
        PipelineConfig.from_toml(path)


def test_from_toml_surfaces_an_invalid_value(tmp_path):
    """A value the dataclass rejects becomes a ConfigError naming the section."""
    path = write_toml(tmp_path, "[detection]\nboundary_lower = 300\n")
    with pytest.raises(ConfigError, match=r"^Invalid value in \[detection\]: boundary_lower"):
        PipelineConfig.from_toml(path)


def test_from_toml_surfaces_an_invalid_method(tmp_path):
    """An unknown method in a file is a ConfigError, not a crash."""
    path = write_toml(tmp_path, '[segmentation]\nmethod = "grabcut"\n')
    with pytest.raises(ConfigError, match=r"^Unknown segmentation method 'grabcut'\."):
        PipelineConfig.from_toml(path)


# ---------------------------------------------------------------------------
# parse_segmentation_method
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", list(SegmentationMethod))
def test_parse_segmentation_method_passes_enum_members_through(method):
    """An already-parsed member is returned unchanged."""
    assert parse_segmentation_method(method) is method


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("watershed", SegmentationMethod.WATERSHED),
        ("region-growing", SegmentationMethod.REGION_GROWING),
    ],
)
def test_parse_segmentation_method_accepts_the_string_value(value, expected):
    """The exact string value of each member parses to that member."""
    assert parse_segmentation_method(value) is expected


@pytest.mark.parametrize("value", ["", "WATERSHED", "region_growing", "flood"])
def test_parse_segmentation_method_rejects_unknown_strings(value):
    """Unknown names, wrong case and the underscore spelling are all rejected."""
    message = f"Unknown segmentation method {value!r}. Valid: watershed, region-growing"
    with pytest.raises(ConfigError, match=f"^{re.escape(message)}$"):
        parse_segmentation_method(value)


@pytest.mark.parametrize(
    ("value", "type_name"),
    [(5, "int"), (None, "NoneType"), (0.5, "float"), (["watershed"], "list")],
)
def test_parse_segmentation_method_rejects_non_strings(value, type_name):
    """A non-string value reports its type rather than falling through to the enum lookup."""
    message = (
        f"Segmentation method must be a string, got {type_name}. Valid: watershed, region-growing"
    )
    with pytest.raises(ConfigError, match=f"^{re.escape(message)}$"):
        parse_segmentation_method(value)


# ---------------------------------------------------------------------------
# PipelineConfig.evolve
# ---------------------------------------------------------------------------


def test_evolve_without_arguments_returns_an_equal_copy():
    """Passing nothing keeps every section, sharing the same stage objects."""
    config = PipelineConfig()
    evolved = config.evolve()
    assert evolved == config
    assert evolved is not config
    assert evolved.foreground is config.foreground


@pytest.mark.parametrize(
    ("section", "replacement"),
    [
        ("foreground", ForegroundConfig(blur_kernel_size=9)),
        ("detection", DetectionConfig(min_separation=3)),
        ("segmentation", SegmentationConfig(method=SegmentationMethod.REGION_GROWING)),
    ],
)
def test_evolve_replaces_only_the_section_given(section, replacement):
    """The named section is swapped by identity; the other two are left untouched."""
    config = PipelineConfig()
    evolved = config.evolve(**{section: replacement})
    assert getattr(evolved, section) is replacement
    for other in ("foreground", "detection", "segmentation"):
        if other != section:
            assert getattr(evolved, other) is getattr(config, other)


def test_evolve_leaves_the_original_untouched():
    """evolve() is non-mutating: the receiver still holds its original sections."""
    config = PipelineConfig()
    config.evolve(detection=DetectionConfig(min_separation=0))
    assert config.detection.min_separation == 15


def test_evolve_can_replace_all_three_sections_at_once():
    """Passing every section rebuilds the whole configuration."""
    legacy = PipelineConfig.legacy()
    evolved = PipelineConfig().evolve(
        foreground=legacy.foreground,
        detection=legacy.detection,
        segmentation=legacy.segmentation,
    )
    assert evolved == legacy


def test_evolve_is_keyword_only():
    """Sections must be named, so a positional call is a TypeError."""
    with pytest.raises(TypeError, match="positional"):
        PipelineConfig().evolve(ForegroundConfig())  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Immutability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("factory", "field"),
    [
        (ForegroundConfig, "blur_kernel_size"),
        (ForegroundConfig, "close_iterations"),
        (ForegroundConfig, "fill_holes"),
        (ForegroundConfig, "closing_kernel_size"),
        (DetectionConfig, "boundary_lower"),
        (DetectionConfig, "min_distance_value"),
        (DetectionConfig, "min_separation"),
        (SegmentationConfig, "method"),
        (SegmentationConfig, "intensity_threshold"),
        (SegmentationConfig, "overlap_thresholds"),
        (PipelineConfig, "foreground"),
        (PipelineConfig, "segmentation"),
    ],
)
def test_configs_are_frozen(factory, field):
    """Assigning to any field of a constructed config raises FrozenInstanceError."""
    config = factory()
    with pytest.raises(FrozenInstanceError, match=f"^cannot assign to field '{field}'$"):
        setattr(config, field, getattr(config, field))


@pytest.mark.parametrize("factory", CONFIG_CLASSES)
def test_configs_are_slotted(factory):
    """Configs use __slots__, so they carry no per-instance __dict__."""
    assert factory.__slots__ == tuple(factory.__dataclass_fields__)
    assert not hasattr(factory(), "__dict__")


# ---------------------------------------------------------------------------
# arrays.ensure_2d
# ---------------------------------------------------------------------------


def test_invalid_array_error_is_a_value_error():
    """InvalidArrayError stays catchable as ValueError for callers that only expect that."""
    assert issubclass(InvalidArrayError, ValueError)


@pytest.mark.parametrize("shape", [(1, 1), (3, 4), (0, 0)])
def test_ensure_2d_accepts_two_dimensional_arrays(shape):
    """Any 2-D array passes, including a degenerate empty one."""
    ensure_2d(np.zeros(shape, dtype=np.uint8), "grid")  # must not raise


@pytest.mark.parametrize("shape", [(3,), (2, 2, 3), (), (1, 1, 1, 1)])
def test_ensure_2d_rejects_other_dimensionalities(shape):
    """Non-2-D input raises InvalidArrayError quoting the name and actual shape."""
    array = np.zeros(shape, dtype=np.uint8)
    pattern = f"^grid must be a 2-D array, got shape {re.escape(str(shape))}$"
    with pytest.raises(InvalidArrayError, match=pattern):
        ensure_2d(array, "grid")


# ---------------------------------------------------------------------------
# arrays.ensure_color_image
# ---------------------------------------------------------------------------


def test_ensure_color_image_accepts_bgr_uint8():
    """A (H, W, 3) uint8 array is the accepted colour-image form."""
    ensure_color_image(np.zeros((4, 5, 3), dtype=np.uint8))  # must not raise


@pytest.mark.parametrize("shape", [(4, 5), (4, 5, 1), (4, 5, 4), (3,)])
def test_ensure_color_image_rejects_wrong_shape(shape):
    """Anything that is not three-channel is rejected before the dtype check."""
    array = np.zeros(shape, dtype=np.uint8)
    pattern = (
        f"^image must have shape {re.escape('(height, width, 3)')}, got {re.escape(str(shape))}$"
    )
    with pytest.raises(InvalidArrayError, match=pattern):
        ensure_color_image(array)


@pytest.mark.parametrize("dtype", [np.float32, np.int32, np.uint16])
def test_ensure_color_image_rejects_wrong_dtype(dtype):
    """A correctly shaped but non-uint8 image is rejected, naming the actual dtype."""
    array = np.zeros((2, 2, 3), dtype=dtype)
    pattern = f"^image must have dtype uint8, got {np.dtype(dtype).name}$"
    with pytest.raises(InvalidArrayError, match=pattern):
        ensure_color_image(array)


def test_ensure_color_image_uses_the_supplied_name():
    """The caller-supplied name replaces the default 'image' in the message."""
    with pytest.raises(InvalidArrayError, match=r"^overlay must have shape"):
        ensure_color_image(np.zeros((2, 2), dtype=np.uint8), "overlay")


# ---------------------------------------------------------------------------
# arrays.ensure_binary_mask
# ---------------------------------------------------------------------------


def test_ensure_binary_mask_accepts_zeros_and_ones():
    """A 2-D array whose only values are 0 and 1 passes."""
    mask = np.array([[0, 1, 1], [1, 0, 0]], dtype=np.uint8)
    ensure_binary_mask(mask)  # must not raise


def test_ensure_binary_mask_accepts_empty_mask():
    """An empty 2-D mask short-circuits the value check instead of failing."""
    ensure_binary_mask(np.zeros((0, 0), dtype=np.uint8))  # must not raise


def test_ensure_binary_mask_accepts_boolean_mask():
    """Booleans compare equal to 0/1, so a bool mask is accepted (no dtype check)."""
    ensure_binary_mask(np.array([[True, False], [False, True]]))  # must not raise


def test_ensure_binary_mask_rejects_non_2d_input():
    """The 2-D check runs first, so a 3-D mask reports the dimensionality error."""
    array = np.zeros((2, 2, 3), dtype=np.uint8)
    pattern = f"^mask must be a 2-D array, got shape {re.escape('(2, 2, 3)')}$"
    with pytest.raises(InvalidArrayError, match=pattern):
        ensure_binary_mask(array)


def test_ensure_binary_mask_rejects_non_binary_values():
    """A mask holding 255 (a raw OpenCV mask) is rejected with the offending values listed."""
    mask = np.array([[0, 255], [255, 0]], dtype=np.uint8)
    pattern = f"^mask must contain only 0 and 1, found values such as {re.escape('[0, 255]')}$"
    with pytest.raises(InvalidArrayError, match=pattern):
        ensure_binary_mask(mask)


def test_ensure_binary_mask_lists_at_most_five_unique_values():
    """The message truncates to the five smallest unique values."""
    mask = np.arange(10, dtype=np.uint8).reshape(2, 5)
    listed = re.escape("[0, 1, 2, 3, 4]")
    pattern = f"^labels must contain only 0 and 1, found values such as {listed}$"
    with pytest.raises(InvalidArrayError, match=pattern):
        ensure_binary_mask(mask, "labels")


# ---------------------------------------------------------------------------
# arrays.ensure_same_shape
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(2, 3), (7,), (2, 2, 3)])
def test_ensure_same_shape_accepts_identical_shapes(shape):
    """Identical shapes pass regardless of dimensionality or dtype."""
    first = np.zeros(shape, dtype=np.uint8)
    second = np.ones(shape, dtype=np.float32)
    ensure_same_shape(first, second, "truth", "predicted")  # must not raise


@pytest.mark.parametrize(
    ("first_shape", "second_shape"),
    [((2, 3), (3, 2)), ((2, 3), (2, 3, 1)), ((4, 4), (4, 5))],
)
def test_ensure_same_shape_rejects_mismatched_shapes(first_shape, second_shape):
    """Mismatched shapes raise, quoting both names and both shapes in order."""
    first = np.zeros(first_shape, dtype=np.uint8)
    second = np.zeros(second_shape, dtype=np.uint8)
    pattern = (
        "^truth and predicted must have the same shape, "
        f"got {re.escape(str(first_shape))} and {re.escape(str(second_shape))}$"
    )
    with pytest.raises(InvalidArrayError, match=pattern):
        ensure_same_shape(first, second, "truth", "predicted")


# ---------------------------------------------------------------------------
# arrays.ensure_odd_positive
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [1, 3, 5, 7, 99])
def test_ensure_odd_positive_accepts_positive_odd_integers(value):
    """Positive odd values are exactly the accepted set."""
    ensure_odd_positive(value, "kernel")  # must not raise


@pytest.mark.parametrize("value", [0, 2, 4, 256, -1, -2, -3])
def test_ensure_odd_positive_rejects_even_zero_and_negative(value):
    """Even, zero and negative values all raise ValueError naming the parameter."""
    pattern = f"^kernel must be a positive odd integer, got {value}$"
    with pytest.raises(ValueError, match=pattern):
        ensure_odd_positive(value, "kernel")


def test_ensure_odd_positive_raises_plain_value_error():
    """The kernel check raises ValueError itself, not the array-specific subclass."""
    with pytest.raises(ValueError, match="positive odd integer") as excinfo:
        ensure_odd_positive(2, "kernel")
    assert not isinstance(excinfo.value, InvalidArrayError)
