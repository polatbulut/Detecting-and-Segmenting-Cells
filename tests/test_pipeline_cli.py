"""End-to-end tests for :mod:`cellseg.pipeline` and :mod:`cellseg.cli`.

Every test runs against a tiny synthetic dataset built in ``tmp_path``: 100x220
lossless PNGs holding a few uniformly bright squares on a uniformly dark
background. That makes each stage's output exactly predictable:

* Otsu splits background (30) from cells (220) exactly on the drawn squares.
* The 3x3 elliptical opening in stage 1 is a plus-shaped kernel, so it shaves
  precisely the four corner pixels off each square, and the 3x3 closing does not
  put them back. A square of side ``s`` therefore yields ``s * s - 4``
  foreground pixels, and nothing else.
* The two body-recovery passes are deliberately no-ops here: solid squares have
  no enclosed pockets for the hole fill, and the squares are convex, at least 60
  pixels apart and at least 20 pixels from the frame, so the 35-pixel closing
  element can neither bridge two cells nor reach the border. Stage 1's output is
  therefore the same under the improved defaults and under
  :meth:`~cellseg.config.PipelineConfig.legacy`.
* The distance transform of a square of odd side has a unique maximum at its
  centre, and the centres are far further apart than the 15-pixel non-maximum
  suppression radius, so stage 2 finds exactly one centre per square, at the
  drawn centre.
* Stage 3's watershed floods a uniform square from its centre against the
  background markers sitting just outside it. The two fronts meet halfway, so
  each region is the diamond ``|dx| + |dy| <= half - 1`` around the seed. Legacy
  region growing instead claims the whole masked square, because every cell is a
  single grey level.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from cellseg import __version__
from cellseg.cli import _insert_default_command, build_parser, config_from_args, main
from cellseg.config import (
    DetectionConfig,
    ForegroundConfig,
    PipelineConfig,
    SegmentationConfig,
    SegmentationMethod,
)
from cellseg.dataset import Sample, discover_images, discover_samples
from cellseg.export import ExportFormat
from cellseg.metrics import Aggregate
from cellseg.pipeline import (
    format_metrics_table,
    process_sample,
    run_pipeline,
    summarise,
)

IMAGE_HEIGHT = 100
IMAGE_WIDTH = 220
BACKGROUND_LEVEL = 30
CELL_LEVEL = 220

#: name -> (half side length, cell centres as (x, y))
LAYOUTS: dict[str, tuple[int, tuple[tuple[int, int], ...]]] = {
    "cell1": (6, ((30, 50), (110, 50), (190, 50))),
    "cell2": (7, ((30, 50), (190, 50))),
}

#: Placeholder replaced with a path that does not exist, for the CLI failure cases.
MISSING_DIR = "<missing-dir>"

#: A configuration file that disagrees with the built-in defaults in every
#: section, so "the file won" and "the default won" can never be confused.
CONFIG_TOML = """\
[foreground]
blur_kernel_size = 9
morph_kernel_size = 7
fill_holes = false
closing_kernel_size = 0

[detection]
min_separation = 21
neighborhood_size = 5

[segmentation]
method = "region-growing"
intensity_threshold = 33
"""

FILE_CONFIG = PipelineConfig(
    foreground=ForegroundConfig(
        blur_kernel_size=9,
        morph_kernel_size=7,
        fill_holes=False,
        closing_kernel_size=0,
    ),
    detection=DetectionConfig(min_separation=21, neighborhood_size=5),
    segmentation=SegmentationConfig(
        method=SegmentationMethod.REGION_GROWING,
        intensity_threshold=33,
    ),
)


def _label_map(name: str) -> np.ndarray:
    """Build the ground-truth label map for one synthetic sample."""
    half, centres = LAYOUTS[name]
    labels = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.int32)
    for label, (centre_x, centre_y) in enumerate(centres, start=1):
        labels[centre_y - half : centre_y + half + 1, centre_x - half : centre_x + half + 1] = label
    return labels


def _masked_squares(name: str) -> np.ndarray:
    """Build the label map of the squares minus their four corner pixels."""
    half, centres = LAYOUTS[name]
    labels = _label_map(name).copy()
    for centre_x, centre_y in centres:
        for corner_y in (centre_y - half, centre_y + half):
            for corner_x in (centre_x - half, centre_x + half):
                labels[corner_y, corner_x] = 0
    return labels


def _expected_foreground_mask(name: str) -> np.ndarray:
    """Build the mask stage 1 must produce: the squares minus their corners."""
    return (_masked_squares(name) != 0).astype(np.uint8)


def _expected_watershed(name: str) -> np.ndarray:
    """Build the label map stage 3 must produce under the default watershed."""
    half, centres = LAYOUTS[name]
    rows, columns = np.ogrid[:IMAGE_HEIGHT, :IMAGE_WIDTH]
    labels = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.int32)
    for label, (centre_x, centre_y) in enumerate(centres, start=1):
        labels[np.abs(columns - centre_x) + np.abs(rows - centre_y) <= half - 1] = label
    return labels


def _watershed_region_area(half: int) -> int:
    """Return the pixel count of one diamond region, i.e. an L1 ball of radius ``half - 1``."""
    radius = half - 1
    return 2 * radius * (radius + 1) + 1


def _write_sample(directory: Path, name: str, *, annotated: bool = True) -> Sample:
    """Write one image, optionally with its two annotation files, into ``directory``."""
    labels = _label_map(name)
    image = np.full((IMAGE_HEIGHT, IMAGE_WIDTH, 3), BACKGROUND_LEVEL, dtype=np.uint8)
    image[labels != 0] = CELL_LEVEL

    # PNG rather than JPEG: the watershed follows the image gradient, so lossy
    # ringing around the squares would make otherwise identical cells segment
    # differently.
    image_path = directory / f"{name}.png"
    cv2.imwrite(str(image_path), image)
    if not annotated:
        return Sample(name, image_path)

    mask_path = directory / f"{name}_gold_mask.txt"
    cells_path = directory / f"{name}_gold_cells.txt"
    np.savetxt(mask_path, (labels != 0).astype(np.int32), fmt="%d")
    np.savetxt(cells_path, labels, fmt="%d")
    return Sample(name, image_path, mask_path, cells_path)


def _config_for(argv: list[str]) -> PipelineConfig:
    """Parse ``argv`` the way :func:`cellseg.cli.main` does and build its configuration."""
    return config_from_args(build_parser().parse_args(_insert_default_command(list(argv))))


@pytest.fixture(autouse=True)
def _isolate_root_logging():
    """Stop the CLI's logging setup leaking a stale captured stderr between tests."""
    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    saved_level = root.level
    yield
    root.handlers[:] = saved_handlers
    root.setLevel(saved_level)


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory) -> Path:
    """A dataset directory holding the two synthetic samples."""
    directory = tmp_path_factory.mktemp("dataset")
    for name in LAYOUTS:
        _write_sample(directory, name)
    return directory


@pytest.fixture(scope="module")
def samples(dataset_dir: Path) -> list[Sample]:
    """The discovered samples, in pipeline order."""
    return discover_samples(dataset_dir)


@pytest.fixture(scope="module")
def results(samples: list[Sample], tmp_path_factory):
    """The pipeline results for the whole synthetic dataset, computed once."""
    return run_pipeline(samples, tmp_path_factory.mktemp("shared-output"), write_figures=False)


@pytest.fixture(scope="module")
def results_by_name(results) -> dict:
    """The shared results keyed by sample name."""
    return {result.sample.name: result for result in results}


@pytest.fixture
def unannotated_dir(tmp_path) -> Path:
    """A directory holding one image and no ground truth at all."""
    directory = tmp_path / "unannotated"
    directory.mkdir()
    _write_sample(directory, "cell1", annotated=False)
    return directory


def test_discovery_feeds_the_pipeline_in_natural_name_order(results):
    """run_pipeline returns one result per sample, in discovery order."""
    assert [result.sample.name for result in results] == ["cell1", "cell2"]


def test_as_dict_is_json_serialisable_and_has_the_documented_keys(samples):
    """SampleResult.as_dict() round-trips through JSON with exactly the documented keys."""
    result = process_sample(samples[0])
    payload = result.as_dict()

    assert set(payload) == {
        "name",
        "image",
        "detected_cells",
        "segmented_regions",
        "annotated_cells",
        "duration_seconds",
        "scored",
        "foreground",
        "detection",
        "detection_annotated_only",
        "segmentation",
    }
    assert payload["name"] == "cell1"
    assert payload["image"] == str(samples[0].image_path)
    assert payload["scored"] is True
    assert payload["detected_cells"] == 3
    assert payload["segmented_regions"] == result.region_count == 3
    assert payload["annotated_cells"] == 3
    assert set(payload["foreground"]) == {"precision", "recall", "f1"}
    assert set(payload["detection"]) == {"precision", "recall", "f1"}
    assert set(payload["detection_annotated_only"]) == {"precision", "recall", "f1"}
    assert set(payload["segmentation"]) == {
        "dice@0.5",
        "iou@0.5",
        "dice@0.75",
        "iou@0.75",
        "dice@0.9",
        "iou@0.9",
    }
    assert json.loads(json.dumps(payload)) == payload


@pytest.mark.parametrize(
    ("name", "region_area", "annotated_area"),
    [("cell1", 165, 169), ("cell2", 221, 225)],
)
def test_process_sample_scores_every_stage_exactly(
    results_by_name,
    name: str,
    region_area: int,
    annotated_area: int,
):
    """Each stage's output and score on the synthetic sample is exactly as derived."""
    result = results_by_name[name]
    half, centres = LAYOUTS[name]

    # Stage 1: the squares with their four corner pixels shaved off.
    assert np.array_equal(result.foreground_mask, _expected_foreground_mask(name))
    # Stage 2: one centre per square, at the drawn centre.
    assert result.locations == centres
    # Stage 3: one diamond per seed, meeting the background front halfway.
    assert np.array_equal(result.segmentation, _expected_watershed(name))
    assert result.region_count == len(centres)
    assert result.scored is True

    assert result.foreground_metrics.precision == 1.0
    assert result.foreground_metrics.recall == pytest.approx(region_area / annotated_area)
    assert result.foreground_metrics.f1 == pytest.approx(
        2 * region_area / (region_area + annotated_area)
    )
    perfect = {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    assert result.detection_metrics.as_dict() == perfect
    # The gold mask marks exactly the labelled cells here, so there is no
    # annotated-but-unlabelled foreground to ignore and both variants agree.
    assert result.annotated_detection_metrics.as_dict() == perfect

    # Each diamond covers rather less than half its square, which places its best
    # Dice inside [0.5, 0.75) and its best IoU below 0.5.
    watershed_area = _watershed_region_area(half)
    assert int(np.count_nonzero(result.segmentation == 1)) == watershed_area
    assert 0.5 <= 2 * watershed_area / (watershed_area + annotated_area) < 0.75
    assert watershed_area / annotated_area < 0.5

    assert result.overlap_metrics.thresholds == (0.5, 0.75, 0.9)
    assert result.overlap_metrics.dice == (1.0, 0.0, 0.0)
    assert result.overlap_metrics.iou == (0.0, 0.0, 0.0)
    assert result.overlap_metrics.predicted_region_count == len(centres)
    assert result.overlap_metrics.reference_region_count == len(centres)
    assert result.duration_seconds > 0.0


def test_legacy_config_segments_with_region_growing_instead(samples):
    """PipelineConfig.legacy() keeps stages 1 and 2 but grows whole squares in stage 3."""
    result = process_sample(samples[0], PipelineConfig.legacy())

    assert np.array_equal(result.foreground_mask, _expected_foreground_mask("cell1"))
    assert result.locations == LAYOUTS["cell1"][1]
    # Region growing floods the whole masked square, which the watershed does not.
    assert np.array_equal(result.segmentation, _masked_squares("cell1"))
    assert not np.array_equal(result.segmentation, _expected_watershed("cell1"))
    # 165 of 169 pixels recalled per cell clears every default cut-off.
    overlap = result.overlap_metrics
    assert overlap is not None
    assert overlap.dice == (1.0, 1.0, 1.0)
    assert overlap.iou == (1.0, 1.0, 1.0)


def test_run_pipeline_without_figures_writes_only_the_metrics_report(samples, tmp_path):
    """write_figures=False writes metrics.json and no image whatsoever."""
    output_dir = tmp_path / "output"
    results = run_pipeline(samples, output_dir, write_figures=False)

    written = sorted(path.relative_to(output_dir).as_posix() for path in output_dir.rglob("*"))
    assert written == ["metrics.json"]

    summary = summarise(results)
    assert summary is not None

    report = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert set(report) == {"samples", "summary", "config"}
    assert report["samples"] == [result.as_dict() for result in results]
    assert report["summary"] == summary.as_dict()
    assert [entry["name"] for entry in report["samples"]] == ["cell1", "cell2"]
    assert [entry["detected_cells"] for entry in report["samples"]] == [3, 2]
    assert [entry["segmented_regions"] for entry in report["samples"]] == [3, 2]
    assert [entry["annotated_cells"] for entry in report["samples"]] == [3, 2]
    # The run's settings are recorded so a report can be reproduced from itself.
    assert report["config"]["segmentation"]["method"] == "watershed"
    assert report["config"]["foreground"]["fill_holes"] is True
    assert report["config"]["foreground"]["closing_kernel_size"] == 35
    assert report["config"]["detection"]["min_separation"] == 15


def test_run_pipeline_with_figures_writes_a_png_per_stage_and_a_summary(samples, tmp_path):
    """write_figures=True writes the three stage subdirectories plus results.png."""
    output_dir = tmp_path / "output"
    run_pipeline(samples, output_dir, write_figures=True)

    written = sorted(
        path.relative_to(output_dir).as_posix() for path in output_dir.rglob("*") if path.is_file()
    )
    assert written == [
        "detections/cell1.png",
        "detections/cell2.png",
        "foreground/cell1.png",
        "foreground/cell2.png",
        "metrics.json",
        "results.png",
        "segmentation/cell1.png",
        "segmentation/cell2.png",
    ]
    assert (output_dir / "results.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_run_pipeline_rejects_an_empty_sample_list(tmp_path):
    """An empty dataset is a hard error rather than an empty report."""
    output_dir = tmp_path / "output"
    with pytest.raises(ValueError, match="No samples were provided to the pipeline"):
        run_pipeline([], output_dir)
    assert not output_dir.exists()


def test_run_pipeline_across_workers_matches_the_serial_run(samples, tmp_path):
    """workers=2 changes only how the work is scheduled, never what it produces."""
    serial = run_pipeline(samples, tmp_path / "serial", write_figures=False, workers=1)
    parallel = run_pipeline(samples, tmp_path / "parallel", write_figures=False, workers=2)

    assert [result.sample for result in parallel] == [result.sample for result in serial]
    for one, many in zip(serial, parallel, strict=True):
        assert many.locations == one.locations
        assert many.region_count == one.region_count
        assert np.array_equal(many.foreground_mask, one.foreground_mask)
        assert np.array_equal(many.segmentation, one.segmentation)
        assert many.foreground_metrics == one.foreground_metrics
        assert many.detection_metrics == one.detection_metrics
        assert many.annotated_detection_metrics == one.annotated_detection_metrics
        assert many.overlap_metrics == one.overlap_metrics

    # Everything the report records, bar the wall-clock timing, is identical too.
    def _without_timing(result) -> dict:
        return {key: value for key, value in result.as_dict().items() if key != "duration_seconds"}

    assert [_without_timing(r) for r in parallel] == [_without_timing(r) for r in serial]


def test_export_formats_write_reloadable_label_maps_under_labels(samples, tmp_path):
    """export_formats= writes one file per format per sample, plus the mask, under labels/."""
    output_dir = tmp_path / "output"
    results = run_pipeline(
        samples,
        output_dir,
        write_figures=False,
        export_formats=(ExportFormat.NPY, ExportFormat.CSV),
    )

    written = sorted(
        path.relative_to(output_dir).as_posix() for path in output_dir.rglob("*") if path.is_file()
    )
    assert written == [
        "labels/cell1.csv",
        "labels/cell1.npy",
        "labels/cell1_mask.png",
        "labels/cell2.csv",
        "labels/cell2.npy",
        "labels/cell2_mask.png",
        "metrics.json",
    ]

    labels_dir = output_dir / "labels"
    assert np.array_equal(np.load(labels_dir / "cell1.npy"), results[0].segmentation)
    from_csv = np.loadtxt(labels_dir / "cell1.csv", dtype=np.int32, delimiter=",")
    assert np.array_equal(from_csv, results[0].segmentation)
    mask = cv2.imread(str(labels_dir / "cell1_mask.png"), cv2.IMREAD_GRAYSCALE)
    assert np.array_equal(mask != 0, results[0].foreground_mask != 0)


def test_summarise_reports_the_mean_and_spread_across_scored_samples(results):
    """summarise() averages the headline metrics and reports their population spread."""
    summary = summarise(results)

    assert summary is not None
    assert summary.scored_samples == 2
    assert summary.thresholds == (0.5, 0.75, 0.9)

    foreground_f1 = [result.foreground_metrics.f1 for result in results]
    assert summary.foreground_f1.count == 2
    assert summary.foreground_f1.mean == pytest.approx(sum(foreground_f1) / 2)
    # Population standard deviation of two values is half their absolute gap.
    assert summary.foreground_f1.std == pytest.approx(abs(foreground_f1[0] - foreground_f1[1]) / 2)
    assert summary.detection_f1 == Aggregate(mean=1.0, std=0.0, count=2)

    assert tuple(aggregate.mean for aggregate in summary.dice) == (1.0, 0.0, 0.0)
    assert tuple(aggregate.mean for aggregate in summary.iou) == (0.0, 0.0, 0.0)
    assert all(aggregate.std == 0.0 for aggregate in summary.dice + summary.iou)
    assert summary.as_dict()["dice@0.5"] == {"mean": 1.0, "std": 0.0, "count": 2}


def test_summarise_returns_none_when_nothing_carries_ground_truth(tmp_path):
    """With no scored sample there is nothing to average, so summarise() declines."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for name in LAYOUTS:
        _write_sample(data_dir, name, annotated=False)
    unscored = [process_sample(sample) for sample in discover_images(data_dir)]

    assert [result.scored for result in unscored] == [False, False]
    assert summarise(unscored) is None
    assert summarise([]) is None


def test_process_sample_leaves_every_metric_none_without_ground_truth(unannotated_dir: Path):
    """An unannotated sample runs all three stages and scores none of them."""
    sample = discover_images(unannotated_dir)[0]
    assert sample.has_ground_truth is False
    assert sample.gold_mask_path is None
    assert sample.gold_cells_path is None

    result = process_sample(sample)

    assert result.scored is False
    assert result.foreground_metrics is None
    assert result.detection_metrics is None
    assert result.annotated_detection_metrics is None
    assert result.overlap_metrics is None
    # The stage outputs themselves are unaffected by the missing annotations.
    assert np.array_equal(result.foreground_mask, _expected_foreground_mask("cell1"))
    assert result.locations == LAYOUTS["cell1"][1]
    assert np.array_equal(result.segmentation, _expected_watershed("cell1"))
    assert result.region_count == 3
    assert set(result.as_dict()) == {
        "name",
        "image",
        "detected_cells",
        "segmented_regions",
        "duration_seconds",
        "scored",
    }


def test_format_metrics_table_reports_every_sample_and_score(results):
    """The table names every sample once per stage and prints the exact scores."""
    table = format_metrics_table(results)
    lines = table.splitlines()
    rows = [line.split() for line in lines]

    assert "Foreground (pixel level)" in lines
    assert "Detection (cell level)" in lines
    assert "Detection (ignoring annotated-but-unlabelled foreground)" in lines
    assert "Segmentation (region level)" in lines
    # Every sample is named once per stage; detection is reported twice.
    for name in LAYOUTS:
        assert sum(row[:1] == [name] for row in rows) == 4

    segmentation_header = rows[lines.index("Segmentation (region level)") + 1]
    assert segmentation_header == [
        "sample",
        "dice@0.5",
        "iou@0.5",
        "dice@0.75",
        "iou@0.75",
        "dice@0.9",
        "iou@0.9",
    ]

    # 165/169 and 221/225 foreground pixels recalled, and perfect detection.
    assert ["cell1", "1.000", "0.976", "0.988"] in rows
    assert ["cell2", "1.000", "0.982", "0.991"] in rows
    assert rows.count(["cell1", "1.000", "1.000", "1.000"]) == 2
    assert rows.count(["cell2", "1.000", "1.000", "1.000"]) == 2
    # Every diamond clears Dice 0.5 and none clears IoU 0.5.
    assert rows.count(["cell1", "1.000", "0.000", "0.000", "0.000", "0.000", "0.000"]) == 1
    assert rows.count(["cell2", "1.000", "0.000", "0.000", "0.000", "0.000", "0.000"]) == 1

    assert "Dataset mean ± std over 2 samples" in lines
    assert "  detection F    1.000 ± 0.000" in lines


def test_format_metrics_table_switches_to_a_prediction_block_without_ground_truth(
    unannotated_dir: Path,
):
    """With nothing scored the table reports counts instead of an all-zero score table."""
    result = process_sample(discover_images(unannotated_dir)[0])

    table = format_metrics_table([result])
    lines = table.splitlines()

    assert lines[0] == "Prediction (no ground truth)"
    assert lines[1].split() == ["sample", "centres", "regions"]
    assert lines[2].split() == ["cell1", "3", "3"]
    assert "Foreground (pixel level)" not in lines
    assert "Segmentation (region level)" not in lines


def test_format_metrics_table_names_the_unscored_samples_of_a_mixed_dataset(tmp_path):
    """A mixed dataset scores the annotated sample and lists the other by name."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_sample(data_dir, "cell1")
    _write_sample(data_dir, "cell2", annotated=False)
    scored, unscored = (process_sample(sample) for sample in discover_images(data_dir))

    assert scored.scored is True
    assert unscored.scored is False

    lines = format_metrics_table([scored, unscored]).splitlines()
    rows = [line.split() for line in lines]

    assert "Foreground (pixel level)" in lines
    assert ["cell1", "1.000", "0.976", "0.988"] in rows
    # cell2 is named only in the trailing note, never as a scored row.
    assert not any(row[:1] == ["cell2"] for row in rows)
    assert "Not scored (no ground truth): cell2" in lines
    # A single scored sample is not worth a mean-and-spread block.
    assert not any(line.startswith("Dataset mean") for line in lines)


def test_format_metrics_table_handles_an_empty_sequence():
    """An empty result list produces a message rather than an empty or broken table."""
    assert format_metrics_table([]) == "No samples processed."


def test_main_returns_zero_and_prints_the_table(dataset_dir: Path, tmp_path, capsys):
    """A valid dataset exits 0, writes metrics.json and prints the summary table."""
    output_dir = tmp_path / "output"
    exit_code = main(
        [
            "--data-dir",
            str(dataset_dir),
            "--output-dir",
            str(output_dir),
            "--no-figures",
            "--log-level",
            "ERROR",
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "cellseg: error:" not in captured.err
    assert "Foreground (pixel level)" in captured.out
    for name in LAYOUTS:
        assert name in captured.out
    assert sorted(p.name for p in output_dir.iterdir()) == ["metrics.json"]


def test_main_passes_repeated_overlap_thresholds_through_to_the_report(
    dataset_dir: Path,
    tmp_path,
    capsys,
):
    """--overlap-threshold replaces the default cut-offs everywhere downstream.

    Every region clears 0.25 but none clears 1.0: the watershed splits each
    square with its surrounding background, so the best Dice is
    2*61/(61+169) < 1.
    """
    output_dir = tmp_path / "output"
    exit_code = main(
        [
            "--data-dir",
            str(dataset_dir),
            "--output-dir",
            str(output_dir),
            "--no-figures",
            "--log-level",
            "ERROR",
            "--overlap-threshold",
            "0.25",
            "--overlap-threshold",
            "1.0",
        ]
    )
    capsys.readouterr()

    assert exit_code == 0
    report = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert report["samples"][0]["segmentation"] == {
        "dice@0.25": 1.0,
        "iou@0.25": 1.0,
        "dice@1.0": 0.0,
        "iou@1.0": 0.0,
    }


def test_main_export_flag_writes_the_requested_label_maps(dataset_dir: Path, tmp_path, capsys):
    """--export reaches run_pipeline's export_formats and writes under labels/."""
    output_dir = tmp_path / "output"
    exit_code = main(
        [
            "--data-dir",
            str(dataset_dir),
            "--output-dir",
            str(output_dir),
            "--no-figures",
            "--log-level",
            "ERROR",
            "--export",
            "npy",
        ]
    )
    capsys.readouterr()

    assert exit_code == 0
    written = sorted(
        path.relative_to(output_dir).as_posix() for path in output_dir.rglob("*") if path.is_file()
    )
    assert written == [
        "labels/cell1.npy",
        "labels/cell1_mask.png",
        "labels/cell2.npy",
        "labels/cell2_mask.png",
        "metrics.json",
    ]
    assert np.array_equal(
        np.load(output_dir / "labels" / "cell1.npy"),
        _expected_watershed("cell1"),
    )


def test_main_legacy_flag_reproduces_the_original_segmentation(dataset_dir: Path, tmp_path, capsys):
    """--legacy switches the run back to region growing, which scores perfectly here."""
    output_dir = tmp_path / "output"
    exit_code = main(
        [
            "--data-dir",
            str(dataset_dir),
            "--output-dir",
            str(output_dir),
            "--no-figures",
            "--log-level",
            "ERROR",
            "--legacy",
        ]
    )
    capsys.readouterr()

    assert exit_code == 0
    report = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert report["config"]["segmentation"]["method"] == "region-growing"
    assert report["config"]["foreground"]["fill_holes"] is False
    assert report["config"]["foreground"]["closing_kernel_size"] == 0
    assert report["config"]["detection"]["min_separation"] == 0
    assert report["samples"][0]["segmentation"] == {
        "dice@0.5": 1.0,
        "iou@0.5": 1.0,
        "dice@0.75": 1.0,
        "iou@0.75": 1.0,
        "dice@0.9": 1.0,
        "iou@0.9": 1.0,
    }


@pytest.mark.parametrize(
    ("extra_args", "expected_message"),
    [
        (("--data-dir", MISSING_DIR), "does not exist"),
        (("--sample", "nope"), "Unknown sample(s): nope. Available: cell1, cell2"),
        (("--blur-kernel-size", "4"), "blur_kernel_size must be a positive odd integer, got 4"),
        (("--intensity-threshold", "-1"), "intensity_threshold must be non-negative, got -1"),
        (("--config", MISSING_DIR), "does not exist"),
    ],
)
def test_main_reports_bad_input_on_stderr_without_a_traceback(
    dataset_dir: Path,
    tmp_path,
    capsys,
    extra_args: tuple[str, ...],
    expected_message: str,
):
    """Bad datasets and bad settings exit 1 with a one-line 'cellseg: error:' message."""
    missing = str(tmp_path / "missing")
    argv = [
        "--data-dir",
        str(dataset_dir),
        "--output-dir",
        str(tmp_path / "output"),
        "--no-figures",
        "--log-level",
        "ERROR",
        *(missing if arg == MISSING_DIR else arg for arg in extra_args),
    ]

    exit_code = main(argv)

    assert exit_code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    errors = [line for line in captured.err.splitlines() if line.startswith("cellseg: error:")]
    assert len(errors) == 1
    assert expected_message in errors[0]
    assert "Traceback" not in captured.err


# ---------------------------------------------------------------------------
# Backwards compatibility: subcommands were added to an already-released CLI.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--sample", "im1"],
        ["--sample", "im2", "--sample", "im1"],
        ["--data-dir", "data", "--output-dir", "output", "--no-figures"],
        ["--overlap-threshold", "0.5", "--legacy"],
    ],
)
def test_argv_without_a_subcommand_still_routes_to_evaluate(argv: list[str]):
    """Every pre-subcommand invocation keeps working by defaulting to evaluate."""
    prepared = _insert_default_command(list(argv))

    assert prepared == ["evaluate", *argv]
    assert build_parser().parse_args(prepared).command == "evaluate"


@pytest.mark.parametrize(
    ("argv", "command"),
    [
        (["evaluate"], "evaluate"),
        (["evaluate", "--sample", "im1"], "evaluate"),
        (["predict"], "predict"),
        (["predict", "--data-dir", "images", "--no-figures"], "predict"),
        (["sweep", "--grid", "detection.min_separation=9,15"], "sweep"),
        (["sweep", "--grid", "detection.min_separation=9", "--objective", "iou"], "sweep"),
    ],
)
def test_an_explicit_subcommand_is_routed_untouched(argv: list[str], command: str):
    """A named subcommand is left exactly where the user put it."""
    prepared = _insert_default_command(list(argv))

    assert prepared == argv
    assert build_parser().parse_args(prepared).command == command


@pytest.mark.parametrize("flag", ["-h", "--help", "--version"])
def test_informational_flags_are_never_given_a_subcommand(flag: str):
    """--help and --version must reach the top-level parser, not a subparser."""
    assert _insert_default_command([flag]) == [flag]


def test_bare_argv_runs_evaluate_against_the_default_directories(tmp_path, monkeypatch, capsys):
    """`cellseg` with no arguments at all still evaluates data/ into output/."""
    workdir = tmp_path / "workdir"
    data_dir = workdir / "data"
    data_dir.mkdir(parents=True)
    _write_sample(data_dir, "cell1")
    monkeypatch.chdir(workdir)

    exit_code = main([])

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Foreground (pixel level)" in captured.out
    assert "cellseg: error:" not in captured.err

    output_dir = workdir / "output"
    written = sorted(
        path.relative_to(output_dir).as_posix() for path in output_dir.rglob("*") if path.is_file()
    )
    assert written == [
        "detections/cell1.png",
        "foreground/cell1.png",
        "metrics.json",
        "results.png",
        "segmentation/cell1.png",
    ]
    report = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert report["samples"][0]["scored"] is True


def test_old_style_sample_selection_still_works_without_a_subcommand(
    dataset_dir: Path,
    tmp_path,
    capsys,
):
    """`cellseg --sample cell2` keeps selecting one sample, as it did before subcommands."""
    output_dir = tmp_path / "output"
    exit_code = main(
        [
            "--sample",
            "cell2",
            "--data-dir",
            str(dataset_dir),
            "--output-dir",
            str(output_dir),
            "--no-figures",
            "--log-level",
            "ERROR",
        ]
    )
    capsys.readouterr()

    assert exit_code == 0
    report = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert [entry["name"] for entry in report["samples"]] == ["cell2"]


def test_build_parser_version_action_prints_the_package_version(capsys):
    """--version exits 0 after printing the installed version."""
    with pytest.raises(SystemExit) as excinfo:
        build_parser().parse_args(["--version"])

    assert excinfo.value.code == 0
    assert capsys.readouterr().out == f"cellseg {__version__}\n"


def test_main_still_answers_version_and_help_without_a_subcommand(capsys):
    """The informational flags survive the switch to subcommands, and list them."""
    with pytest.raises(SystemExit) as version_exit:
        main(["--version"])
    assert version_exit.value.code == 0
    assert capsys.readouterr().out == f"cellseg {__version__}\n"

    with pytest.raises(SystemExit) as help_exit:
        main(["--help"])
    assert help_exit.value.code == 0
    help_text = capsys.readouterr().out
    for command in ("evaluate", "predict", "sweep"):
        assert command in help_text


def test_build_parser_accumulates_repeated_sample_and_threshold_options():
    """--sample and --overlap-threshold append rather than overwrite."""
    parser = build_parser()

    defaults = parser.parse_args(["evaluate"])
    assert defaults.samples is None
    assert defaults.overlap_thresholds is None

    args = parser.parse_args(
        [
            "evaluate",
            "--sample",
            "im2",
            "--sample",
            "im1",
            "--overlap-threshold",
            "0.5",
            "--overlap-threshold",
            "0.8",
        ]
    )
    assert args.command == "evaluate"
    assert args.samples == ["im2", "im1"]
    assert args.overlap_thresholds == [0.5, 0.8]


# ---------------------------------------------------------------------------
# predict, and evaluate's insistence on ground truth
# ---------------------------------------------------------------------------


def test_predict_runs_and_reports_without_any_ground_truth(unannotated_dir: Path, tmp_path, capsys):
    """`cellseg predict` exits 0 on an unannotated directory and reports counts only."""
    output_dir = tmp_path / "output"
    exit_code = main(
        [
            "predict",
            "--data-dir",
            str(unannotated_dir),
            "--output-dir",
            str(output_dir),
            "--no-figures",
            "--log-level",
            "ERROR",
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "cellseg: error:" not in captured.err
    assert "Prediction (no ground truth)" in captured.out
    assert "Foreground (pixel level)" not in captured.out

    report = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    # No sample is scored, so there is nothing to aggregate.
    assert set(report) == {"samples", "config"}
    entry = report["samples"][0]
    assert entry["scored"] is False
    assert entry["detected_cells"] == 3
    assert entry["segmented_regions"] == 3
    assert "foreground" not in entry
    assert "segmentation" not in entry
    assert "annotated_cells" not in entry


def test_predict_scores_only_the_annotated_sample_of_a_mixed_directory(tmp_path, capsys):
    """A directory with one annotated and one bare image scores exactly one of them."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_sample(data_dir, "cell1")
    _write_sample(data_dir, "cell2", annotated=False)
    output_dir = tmp_path / "output"

    exit_code = main(
        [
            "predict",
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(output_dir),
            "--no-figures",
            "--log-level",
            "ERROR",
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "cellseg: error:" not in captured.err
    assert "Foreground (pixel level)" in captured.out
    assert "Not scored (no ground truth): cell2" in captured.out

    report = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert [entry["name"] for entry in report["samples"]] == ["cell1", "cell2"]
    assert [entry["scored"] for entry in report["samples"]] == [True, False]
    assert "foreground" in report["samples"][0]
    assert "foreground" not in report["samples"][1]
    assert report["summary"]["scored_samples"] == 1


def test_evaluate_fails_cleanly_on_a_directory_without_ground_truth(
    unannotated_dir: Path,
    tmp_path,
    capsys,
):
    """evaluate discovers annotated samples only, so a bare directory is a clean failure."""
    output_dir = tmp_path / "output"
    exit_code = main(
        [
            "evaluate",
            "--data-dir",
            str(unannotated_dir),
            "--output-dir",
            str(output_dir),
            "--no-figures",
            "--log-level",
            "ERROR",
        ]
    )

    assert exit_code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    errors = [line for line in captured.err.splitlines() if line.startswith("cellseg: error:")]
    assert len(errors) == 1
    assert "cell1.png is missing ground truth file(s)" in errors[0]
    assert "Traceback" not in captured.err
    assert not output_dir.exists()


# ---------------------------------------------------------------------------
# Configuration precedence: defaults < --legacy < --config file < explicit flag
# ---------------------------------------------------------------------------


def test_no_flags_at_all_yields_the_built_in_defaults():
    """An unconfigured run is exactly PipelineConfig()."""
    assert _config_for([]) == PipelineConfig()


def test_legacy_flag_yields_exactly_the_legacy_configuration():
    """--legacy reproduces PipelineConfig.legacy() field for field."""
    legacy = _config_for(["--legacy"])

    assert legacy == PipelineConfig.legacy()
    # Guards the test itself: legacy must actually differ from the defaults.
    assert legacy != PipelineConfig()


def test_config_file_supplies_every_value_it_names(tmp_path):
    """--config FILE alone sets every value the file names, and only those."""
    config_path = tmp_path / "cellseg.toml"
    config_path.write_text(CONFIG_TOML, encoding="utf-8")

    config = _config_for(["--config", str(config_path)])

    assert config == FILE_CONFIG
    assert PipelineConfig() != FILE_CONFIG
    # Settings the file says nothing about keep the built-in default.
    assert config.foreground.open_iterations == ForegroundConfig().open_iterations
    assert config.detection.boundary_lower == DetectionConfig().boundary_lower
    assert config.segmentation.overlap_thresholds == SegmentationConfig().overlap_thresholds


def test_a_config_file_layers_on_top_of_legacy_rather_than_resetting_it(tmp_path):
    """Precedence is defaults < --legacy < --config, so a partial file keeps the rest legacy."""
    config_path = tmp_path / "partial.toml"
    config_path.write_text("[detection]\nmin_separation = 4\n", encoding="utf-8")

    config = _config_for(["--legacy", "--config", str(config_path)])

    legacy = PipelineConfig.legacy()
    assert config == legacy.evolve(detection=replace(legacy.detection, min_separation=4))
    assert config.foreground.fill_holes is False
    assert config.foreground.closing_kernel_size == 0
    assert config.segmentation.method is SegmentationMethod.REGION_GROWING


def test_explicit_flags_beat_the_config_file_and_leave_the_rest_alone(tmp_path):
    """A flag overrides the file; a flag that was not given never clobbers it."""
    config_path = tmp_path / "cellseg.toml"
    config_path.write_text(CONFIG_TOML, encoding="utf-8")

    config = _config_for(
        [
            "--config",
            str(config_path),
            "--blur-kernel-size",
            "11",
            "--min-separation",
            "3",
            "--method",
            "watershed",
        ]
    )

    assert config == PipelineConfig(
        foreground=replace(FILE_CONFIG.foreground, blur_kernel_size=11),
        detection=replace(FILE_CONFIG.detection, min_separation=3),
        segmentation=replace(FILE_CONFIG.segmentation, method=SegmentationMethod.WATERSHED),
    )
    # Spelled out, because this is the whole point of the test: the values the
    # file set and the command line did not mention are still the file's, not
    # the built-in defaults (5, 3, True, 35, 3 and 20 respectively).
    assert config.foreground.morph_kernel_size == 7
    assert config.foreground.fill_holes is False
    assert config.foreground.closing_kernel_size == 0
    assert config.detection.neighborhood_size == 5
    assert config.segmentation.intensity_threshold == 33


def test_flags_override_the_defaults_when_no_config_file_is_given():
    """Without a file the same flags apply on top of the built-in defaults."""
    config = _config_for(["--min-separation", "3", "--no-fill-holes", "--intensity-threshold", "7"])

    assert config == PipelineConfig(
        foreground=replace(ForegroundConfig(), fill_holes=False),
        detection=replace(DetectionConfig(), min_separation=3),
        segmentation=replace(SegmentationConfig(), intensity_threshold=7),
    )
    # The closing pass is untouched: --no-fill-holes is not a shorthand for --legacy.
    assert config.foreground.closing_kernel_size == ForegroundConfig().closing_kernel_size
    assert config.segmentation.method is SegmentationMethod.WATERSHED


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--overlap-threshold", "0.4"], (0.4,)),
        (["--overlap-threshold", "0.4", "--overlap-threshold", "0.6"], (0.4, 0.6)),
        ([], SegmentationConfig().overlap_thresholds),
    ],
)
def test_overlap_thresholds_are_taken_from_the_command_line_when_given(
    argv: list[str],
    expected: tuple[float, ...],
):
    """Repeated --overlap-threshold replaces the defaults; omitting it keeps them."""
    assert _config_for(argv).segmentation.overlap_thresholds == expected


def test_default_command_insertion_only_inspects_the_first_token():
    """A sample named after a subcommand must not suppress the default command.

    Scanning the whole argv for a command name misread an option's *value*:
    ``--sample predict`` names a sample, so no subcommand was inserted and
    argparse then rejected the whole invocation.
    """
    assert _insert_default_command([]) == ["evaluate"]
    assert _insert_default_command(["--sample", "im1"]) == ["evaluate", "--sample", "im1"]
    assert _insert_default_command(["predict"]) == ["predict"]
    assert _insert_default_command(["sweep", "--grid", "a.b=1"]) == ["sweep", "--grid", "a.b=1"]
    # The value happens to spell a command name.
    assert _insert_default_command(["--sample", "predict"]) == [
        "evaluate",
        "--sample",
        "predict",
    ]
    assert _insert_default_command(["--sample", "sweep", "--no-figures"]) == [
        "evaluate",
        "--sample",
        "sweep",
        "--no-figures",
    ]


@pytest.mark.parametrize("flag", ["-h", "--help", "--version"])
def test_default_command_insertion_leaves_informational_flags_alone(flag):
    """--help and --version belong to the top-level parser, not to a subcommand."""
    assert _insert_default_command([flag]) == [flag]


def test_cli_accepts_a_sample_named_after_a_subcommand(tmp_path, capsys):
    """End to end: a file called predict.png is processed, not mistaken for a command."""
    directory = tmp_path / "data"
    directory.mkdir()
    _write_sample(directory, "cell1")
    (directory / "cell1.png").rename(directory / "predict.png")
    (directory / "cell1_gold_mask.txt").rename(directory / "predict_gold_mask.txt")
    (directory / "cell1_gold_cells.txt").rename(directory / "predict_gold_cells.txt")

    exit_code = main(
        ["--data-dir", str(directory), "--output-dir", str(tmp_path / "out"), "--no-figures"]
    )

    assert exit_code == 0
    assert "predict" in capsys.readouterr().out
