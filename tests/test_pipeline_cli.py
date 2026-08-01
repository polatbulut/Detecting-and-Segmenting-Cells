"""End-to-end tests for :mod:`cellseg.pipeline` and :mod:`cellseg.cli`.

Every test runs against a tiny synthetic dataset built in ``tmp_path``: 40x60
images holding a few uniformly bright squares on a uniformly dark background.
That makes each stage's output exactly predictable:

* Otsu splits background (30) from cells (220) exactly on the drawn squares.
* The 3x3 elliptical opening in stage 1 is a plus-shaped kernel, so it shaves
  precisely the four corner pixels off each square. A square of side ``s``
  therefore yields ``s * s - 4`` foreground pixels, and nothing else.
* The distance transform of a square of odd side has a unique maximum at its
  centre, so stage 2 finds exactly one centre per square, at the drawn centre.
* Every cell is a single grey level, so stage 3 grows each region over the whole
  masked square.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import numpy as np
import pytest

from cellseg import __version__
from cellseg.cli import build_parser, main
from cellseg.dataset import Sample, discover_samples
from cellseg.pipeline import format_metrics_table, process_sample, run_pipeline

IMAGE_HEIGHT = 40
IMAGE_WIDTH = 60
BACKGROUND_LEVEL = 30
CELL_LEVEL = 220

#: name -> (half side length, cell centres as (x, y))
LAYOUTS: dict[str, tuple[int, tuple[tuple[int, int], ...]]] = {
    "cell1": (6, ((9, 19), (29, 19), (49, 19))),
    "cell2": (7, ((9, 19), (49, 19))),
}

#: Placeholder replaced with a path that does not exist, for the CLI failure cases.
MISSING_DIR = "<missing-dir>"


def _label_map(name: str) -> np.ndarray:
    """Build the ground-truth label map for one synthetic sample."""
    half, centres = LAYOUTS[name]
    labels = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.int32)
    for label, (centre_x, centre_y) in enumerate(centres, start=1):
        labels[centre_y - half : centre_y + half + 1, centre_x - half : centre_x + half + 1] = label
    return labels


def _expected_segmentation(name: str) -> np.ndarray:
    """Build the label map stage 3 must produce: the squares minus their corners."""
    half, centres = LAYOUTS[name]
    labels = _label_map(name).copy()
    for centre_x, centre_y in centres:
        for corner_y in (centre_y - half, centre_y + half):
            for corner_x in (centre_x - half, centre_x + half):
                labels[corner_y, corner_x] = 0
    return labels


def _expected_foreground_mask(name: str) -> np.ndarray:
    """Build the mask stage 1 must produce: the squares minus their corners."""
    return (_expected_segmentation(name) != 0).astype(np.uint8)


def _write_sample(directory: Path, name: str) -> Sample:
    """Write one image plus its two annotation files into ``directory``."""
    labels = _label_map(name)
    image = np.full((IMAGE_HEIGHT, IMAGE_WIDTH, 3), BACKGROUND_LEVEL, dtype=np.uint8)
    image[labels != 0] = CELL_LEVEL

    image_path = directory / f"{name}.jpg"
    mask_path = directory / f"{name}_gold_mask.txt"
    cells_path = directory / f"{name}_gold_cells.txt"
    cv2.imwrite(str(image_path), image, [cv2.IMWRITE_JPEG_QUALITY, 100])
    np.savetxt(mask_path, (labels != 0).astype(np.int32), fmt="%d")
    np.savetxt(cells_path, labels, fmt="%d")
    return Sample(name, image_path, mask_path, cells_path)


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
        "foreground",
        "detection",
        "segmentation",
    }
    assert payload["name"] == "cell1"
    assert payload["image"] == str(samples[0].image_path)
    assert set(payload["foreground"]) == {"precision", "recall", "f1"}
    assert set(payload["detection"]) == {"precision", "recall", "f1"}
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
    _, centres = LAYOUTS[name]

    # Stage 1: the squares with their four corner pixels shaved off.
    assert np.array_equal(result.foreground_mask, _expected_foreground_mask(name))
    # Stage 2: one centre per square, at the drawn centre.
    assert result.locations == centres
    # Stage 3: one region per seed, covering the whole masked square.
    assert np.array_equal(result.segmentation, _expected_segmentation(name))

    assert result.foreground_metrics.precision == 1.0
    assert result.foreground_metrics.recall == pytest.approx(region_area / annotated_area)
    assert result.foreground_metrics.f1 == pytest.approx(
        2 * region_area / (region_area + annotated_area)
    )
    assert result.detection_metrics.as_dict() == {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    assert result.overlap_metrics.thresholds == (0.5, 0.75, 0.9)
    assert result.overlap_metrics.dice == (1.0, 1.0, 1.0)
    assert result.overlap_metrics.iou == (1.0, 1.0, 1.0)
    assert result.overlap_metrics.predicted_region_count == len(centres)
    assert result.overlap_metrics.reference_region_count == len(centres)
    assert result.duration_seconds > 0.0


def test_run_pipeline_without_figures_writes_only_the_metrics_report(samples, tmp_path):
    """write_figures=False writes metrics.json and no image whatsoever."""
    output_dir = tmp_path / "output"
    results = run_pipeline(samples, output_dir, write_figures=False)

    written = sorted(path.relative_to(output_dir).as_posix() for path in output_dir.rglob("*"))
    assert written == ["metrics.json"]

    report = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert report == {"samples": [result.as_dict() for result in results]}
    assert [entry["name"] for entry in report["samples"]] == ["cell1", "cell2"]
    assert [entry["detected_cells"] for entry in report["samples"]] == [3, 2]
    assert [entry["segmented_regions"] for entry in report["samples"]] == [3, 2]
    assert [entry["annotated_cells"] for entry in report["samples"]] == [3, 2]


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


def test_format_metrics_table_reports_every_sample_and_score(results):
    """The table names every sample once per stage and prints the exact scores."""
    table = format_metrics_table(results)
    lines = table.splitlines()
    rows = [line.split() for line in lines]

    assert "Foreground (pixel level)" in lines
    assert "Detection (cell level)" in lines
    assert "Segmentation (region level)" in lines
    # Every sample is named once per stage.
    for name in LAYOUTS:
        assert sum(row[:1] == [name] for row in rows) == 3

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

    # 165/169 and 221/225 foreground pixels recalled, and perfect scores elsewhere.
    assert ["cell1", "1.000", "0.976", "0.988"] in rows
    assert ["cell2", "1.000", "0.982", "0.991"] in rows
    assert rows.count(["cell1", "1.000", "1.000", "1.000"]) == 1
    assert rows.count(["cell1", *["1.000"] * 6]) == 1
    assert rows.count(["cell2", *["1.000"] * 6]) == 1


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

    Every region clears 0.25 but none clears 1.0: the opening shaves each
    square's corners, so the best Dice is 2*165/(165+169) < 1.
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


@pytest.mark.parametrize(
    ("extra_args", "expected_message"),
    [
        (("--data-dir", MISSING_DIR), "does not exist"),
        (("--sample", "nope"), "Unknown sample(s): nope. Available: cell1, cell2"),
        (("--blur-kernel-size", "4"), "blur_kernel_size must be a positive odd integer, got 4"),
        (("--intensity-threshold", "-1"), "intensity_threshold must be non-negative, got -1"),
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


def test_build_parser_version_action_prints_the_package_version(capsys):
    """--version exits 0 after printing the installed version."""
    with pytest.raises(SystemExit) as excinfo:
        build_parser().parse_args(["--version"])

    assert excinfo.value.code == 0
    assert capsys.readouterr().out == f"cellseg {__version__}\n"


def test_build_parser_accumulates_repeated_sample_and_threshold_options():
    """--sample and --overlap-threshold append rather than overwrite."""
    parser = build_parser()

    defaults = parser.parse_args([])
    assert defaults.samples is None
    assert defaults.overlap_thresholds is None

    args = parser.parse_args(
        [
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
    assert args.samples == ["im2", "im1"]
    assert args.overlap_thresholds == [0.5, 0.8]
