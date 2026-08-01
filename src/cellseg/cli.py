"""Command-line interface for the cell detection and segmentation pipeline."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from cellseg import __version__
from cellseg.arrays import InvalidArrayError
from cellseg.config import DetectionConfig, ForegroundConfig, PipelineConfig, SegmentationConfig
from cellseg.dataset import DatasetError, discover_samples
from cellseg.pipeline import format_metrics_table, run_pipeline

logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR = Path("data")
DEFAULT_OUTPUT_DIR = Path("output")

# Slotted dataclasses do not expose their defaults as class attributes, so the
# help text and argparse defaults are read from a throwaway default instance.
DEFAULTS = PipelineConfig()

EXIT_SUCCESS = 0
EXIT_FAILURE = 1


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser.

    Returns:
        A parser covering dataset selection, algorithm tuning and output control.
    """
    parser = argparse.ArgumentParser(
        prog="cellseg",
        description=(
            "Detect and segment cells in brightfield micrographs of the CAMA-1 "
            "cell line, and score every stage against ground truth."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    data_group = parser.add_argument_group("dataset")
    data_group.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory holding the images and their ground-truth text files.",
    )
    data_group.add_argument(
        "--sample",
        dest="samples",
        action="append",
        metavar="NAME",
        help="Process only this sample (e.g. 'im1'). Repeat for several.",
    )

    output_group = parser.add_argument_group("output")
    output_group.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory that receives the figures and metrics.json.",
    )
    output_group.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip figure rendering and write only metrics.json.",
    )
    output_group.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Verbosity of progress output.",
    )

    foreground_group = parser.add_argument_group("stage 1: foreground mask")
    foreground_group.add_argument(
        "--blur-kernel-size",
        type=int,
        default=DEFAULTS.foreground.blur_kernel_size,
        help="Gaussian blur kernel size before Otsu thresholding (odd).",
    )
    foreground_group.add_argument(
        "--morph-kernel-size",
        type=int,
        default=DEFAULTS.foreground.morph_kernel_size,
        help="Structuring element size for the open/close passes (odd).",
    )

    detection_group = parser.add_argument_group("stage 2: cell detection")
    detection_group.add_argument(
        "--boundary-lower",
        type=int,
        default=DEFAULTS.detection.boundary_lower,
        help="Lowest channel value still treated as a cell boundary.",
    )
    detection_group.add_argument(
        "--min-distance",
        type=float,
        default=DEFAULTS.detection.min_distance_value,
        help="Minimum smoothed distance value for a peak to count as a cell.",
    )
    detection_group.add_argument(
        "--neighborhood-size",
        type=int,
        default=DEFAULTS.detection.neighborhood_size,
        help="Window size used to find local maxima (odd).",
    )

    segmentation_group = parser.add_argument_group("stage 3: region growing")
    segmentation_group.add_argument(
        "--intensity-threshold",
        type=int,
        default=DEFAULTS.segmentation.intensity_threshold,
        help="Maximum grayscale difference from the seed for a pixel to join a region.",
    )
    segmentation_group.add_argument(
        "--overlap-threshold",
        dest="overlap_thresholds",
        action="append",
        type=float,
        metavar="VALUE",
        help="Dice/IoU cut-off to report. Repeat for several.",
    )
    return parser


def configure_logging(level: str) -> None:
    """Set up console logging for the CLI.

    Args:
        level: Logging level name, e.g. ``"INFO"``.
    """
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(message)s",
        stream=sys.stderr,
    )


def config_from_args(args: argparse.Namespace) -> PipelineConfig:
    """Translate parsed arguments into a validated pipeline configuration.

    Args:
        args: Namespace produced by :func:`build_parser`.

    Returns:
        The configuration for this run.

    Raises:
        ValueError: If any argument violates a stage's invariants.
    """
    return PipelineConfig(
        foreground=ForegroundConfig(
            blur_kernel_size=args.blur_kernel_size,
            morph_kernel_size=args.morph_kernel_size,
        ),
        detection=DetectionConfig(
            boundary_lower=args.boundary_lower,
            min_distance_value=args.min_distance,
            neighborhood_size=args.neighborhood_size,
        ),
        segmentation=SegmentationConfig(
            intensity_threshold=args.intensity_threshold,
            overlap_thresholds=tuple(
                args.overlap_thresholds or DEFAULTS.segmentation.overlap_thresholds
            ),
        ),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the pipeline from the command line.

    Args:
        argv: Argument list to parse. Defaults to :data:`sys.argv` when omitted.

    Returns:
        ``0`` on success, ``1`` when the dataset or configuration is rejected.
    """
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)

    try:
        config = config_from_args(args)
        requested = tuple(args.samples) if args.samples else None
        samples = discover_samples(args.data_dir, requested)
        results = run_pipeline(
            samples,
            output_dir=args.output_dir,
            config=config,
            write_figures=not args.no_figures,
        )
    except (DatasetError, InvalidArrayError, ValueError) as error:
        # A stack trace would be noise here: these are all user-input problems
        # with self-explanatory messages.
        print(f"cellseg: error: {error}", file=sys.stderr)
        return EXIT_FAILURE

    print()
    print(format_metrics_table(results))
    return EXIT_SUCCESS


if __name__ == "__main__":  # pragma: no cover - exercised via __main__.py
    raise SystemExit(main())
