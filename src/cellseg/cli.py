"""Command-line interface for the cell detection and segmentation pipeline.

Three subcommands share one configuration front end:

``evaluate``
    Run every stage over annotated images and score each one. This is the
    default when no subcommand is given.
``predict``
    Run the same stages over images that may have no ground truth, writing
    masks and label maps instead of scores.
``sweep``
    Grid-search pipeline parameters and report which combination scores best.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from cellseg import __version__
from cellseg.arrays import InvalidArrayError
from cellseg.config import ConfigError, PipelineConfig, SegmentationMethod
from cellseg.dataset import DatasetError, discover_images, discover_samples
from cellseg.export import ExportFormat
from cellseg.pipeline import format_metrics_table, run_pipeline
from cellseg.sweep import format_sweep_table, run_sweep

logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR = Path("data")
DEFAULT_OUTPUT_DIR = Path("output")
COMMANDS = ("evaluate", "predict", "sweep")
DEFAULT_COMMAND = "evaluate"

EXIT_SUCCESS = 0
EXIT_FAILURE = 1


def _common_options(parser: argparse.ArgumentParser, *, scoring: bool) -> None:
    """Attach the options shared by every subcommand.

    Algorithm options default to ``None`` so the parser can tell "not given"
    from "given the default value"; only options actually supplied on the
    command line override the base configuration.

    Args:
        parser: Subcommand parser to extend.
        scoring: Whether this subcommand evaluates against ground truth, which
            controls whether ``--legacy`` and overlap thresholds are offered.
    """
    data_group = parser.add_argument_group("dataset")
    data_group.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory holding the images (default: %(default)s).",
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
        help="Directory receiving figures, exports and metrics.json (default: %(default)s).",
    )
    output_group.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip figure rendering.",
    )
    output_group.add_argument(
        "--export",
        dest="export_formats",
        action="append",
        choices=[f.value for f in ExportFormat],
        help="Also write label maps in this format. Repeat for several.",
    )
    output_group.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Worker processes; 0 uses one per CPU (default: %(default)s).",
    )
    output_group.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Verbosity of progress output (default: %(default)s).",
    )

    config_group = parser.add_argument_group("configuration")
    config_group.add_argument(
        "--config",
        type=Path,
        metavar="FILE",
        help="Load settings from a TOML file. Command-line flags still win.",
    )
    config_group.add_argument(
        "--legacy",
        action="store_true",
        help="Use the original algorithm, reproducing the pre-improvement results.",
    )

    stage1 = parser.add_argument_group("stage 1: foreground mask")
    stage1.add_argument("--blur-kernel-size", type=int, help="Gaussian blur size (odd).")
    stage1.add_argument("--morph-kernel-size", type=int, help="Open/close element size (odd).")
    stage1.add_argument(
        "--no-fill-holes",
        dest="fill_holes",
        action="store_const",
        const=False,
        help="Do not fill cell interiors; keeps only the membrane ridges.",
    )
    stage1.add_argument(
        "--closing-kernel-size",
        type=int,
        help="Size of the large closing pass that bridges membrane gaps; 0 disables.",
    )

    stage2 = parser.add_argument_group("stage 2: cell detection")
    stage2.add_argument("--boundary-lower", type=int, help="Lowest value counted as a boundary.")
    stage2.add_argument("--min-distance", type=float, help="Minimum distance value for a peak.")
    stage2.add_argument("--neighborhood-size", type=int, help="Local-maximum window size (odd).")
    stage2.add_argument(
        "--min-separation",
        type=int,
        help="Minimum pixel gap between accepted cell centres; 0 keeps every peak.",
    )

    stage3 = parser.add_argument_group("stage 3: segmentation")
    stage3.add_argument(
        "--method",
        choices=[m.value for m in SegmentationMethod],
        help="Segmentation algorithm.",
    )
    stage3.add_argument(
        "--intensity-threshold",
        type=int,
        help="Region-growing intensity tolerance (region-growing only).",
    )
    if scoring:
        stage3.add_argument(
            "--overlap-threshold",
            dest="overlap_thresholds",
            action="append",
            type=float,
            metavar="VALUE",
            help="Dice/IoU cut-off to report. Repeat for several.",
        )


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser.

    Returns:
        A parser exposing the ``evaluate``, ``predict`` and ``sweep`` commands.
    """
    parser = argparse.ArgumentParser(
        prog="cellseg",
        description=(
            "Detect and segment cells in brightfield micrographs of the CAMA-1 "
            "cell line, and score every stage against ground truth."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    evaluate = subparsers.add_parser(
        "evaluate",
        help="Run and score against ground truth (default).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _common_options(evaluate, scoring=True)

    predict = subparsers.add_parser(
        "predict",
        help="Run on images that need not be annotated, writing masks and labels.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _common_options(predict, scoring=True)

    sweep = subparsers.add_parser(
        "sweep",
        help="Grid-search parameters and report the best combination.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _common_options(sweep, scoring=True)
    sweep_group = sweep.add_argument_group("sweep")
    sweep_group.add_argument(
        "--grid",
        dest="grid",
        action="append",
        required=True,
        metavar="SECTION.FIELD=V1,V2",
        help="Parameter values to try, e.g. detection.min_separation=9,11,13. Repeat.",
    )
    sweep_group.add_argument(
        "--objective",
        default="dice",
        choices=["foreground_f1", "detection_f1", "dice", "iou"],
        help="Metric to maximise.",
    )
    return parser


def configure_logging(level: str) -> None:
    """Set up console logging for the CLI.

    Args:
        level: Logging level name, e.g. ``"INFO"``.
    """
    logging.basicConfig(level=getattr(logging, level), format="%(message)s", stream=sys.stderr)


def config_from_args(args: argparse.Namespace) -> PipelineConfig:
    """Build the pipeline configuration from parsed arguments.

    Precedence, lowest to highest: built-in defaults, ``--legacy``, ``--config``
    file, then any explicitly supplied command-line flag.

    Args:
        args: Namespace produced by :func:`build_parser`.

    Returns:
        The configuration for this run.

    Raises:
        ConfigError: If the config file is unreadable or holds invalid settings.
        ValueError: If a flag value violates a stage's invariants.
    """
    base = PipelineConfig.legacy() if args.legacy else PipelineConfig()
    if args.config is not None:
        # Overlay only the keys the file actually sets, so a file naming one
        # value does not silently reset the rest of a --legacy baseline.
        base = base.apply_toml(args.config)

    foreground_updates = _present(
        {
            "blur_kernel_size": args.blur_kernel_size,
            "morph_kernel_size": args.morph_kernel_size,
            "fill_holes": args.fill_holes,
            "closing_kernel_size": args.closing_kernel_size,
        }
    )
    detection_updates = _present(
        {
            "boundary_lower": args.boundary_lower,
            "min_distance_value": args.min_distance,
            "neighborhood_size": args.neighborhood_size,
            "min_separation": args.min_separation,
        }
    )
    segmentation_updates = _present(
        {
            "method": SegmentationMethod(args.method) if args.method else None,
            "intensity_threshold": args.intensity_threshold,
            "overlap_thresholds": (
                tuple(args.overlap_thresholds)
                if getattr(args, "overlap_thresholds", None)
                else None
            ),
        }
    )
    return PipelineConfig(
        foreground=replace(base.foreground, **foreground_updates),
        detection=replace(base.detection, **detection_updates),
        segmentation=replace(base.segmentation, **segmentation_updates),
    )


def _present(values: Mapping[str, Any]) -> dict[str, Any]:
    """Drop keys whose value is ``None``, i.e. flags the user did not supply.

    Args:
        values: Candidate overrides, keyed by dataclass field name.

    Returns:
        Only the entries that were actually given.
    """
    return {key: value for key, value in values.items() if value is not None}


def _parse_grid(entries: Sequence[str]) -> dict[str, list[Any]]:
    """Parse ``--grid section.field=v1,v2`` arguments into a sweep grid.

    Values are coerced to int, then float, then left as strings, so numeric
    parameters do not need quoting and ``--method`` still accepts names.

    Args:
        entries: Raw ``--grid`` strings.

    Returns:
        Mapping of dotted parameter name to the list of values to try.

    Raises:
        ConfigError: If an entry is missing ``=`` or lists no values.
    """
    grid: dict[str, list[Any]] = {}
    for entry in entries:
        key, separator, raw = entry.partition("=")
        if not separator or not raw.strip():
            msg = f"--grid entry {entry!r} must look like section.field=value1,value2"
            raise ConfigError(msg)
        values: list[Any] = []
        for chunk in raw.split(","):
            text = chunk.strip()
            if not text:
                continue
            values.append(_coerce(text))
        if not values:
            msg = f"--grid entry {entry!r} lists no values"
            raise ConfigError(msg)
        grid[key.strip()] = values
    return grid


def _coerce(text: str) -> bool | int | float | str:
    """Convert a grid value string to int or float where possible.

    Args:
        text: Raw token.

    Returns:
        A bool, an int, a float, or the original string.
    """
    lowered = text.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    for converter in (int, float):
        try:
            return converter(text)
        except ValueError:
            continue
    return text


def _run_pipeline_command(args: argparse.Namespace, *, require_ground_truth: bool) -> int:
    """Execute the ``evaluate`` or ``predict`` command.

    Args:
        args: Parsed arguments.
        require_ground_truth: Whether every image must carry annotations.

    Returns:
        A process exit code.
    """
    config = config_from_args(args)
    requested = tuple(args.samples) if args.samples else None
    discover = discover_samples if require_ground_truth else discover_images
    samples = discover(args.data_dir, requested)
    formats = tuple(ExportFormat(value) for value in (args.export_formats or ()))
    results = run_pipeline(
        samples,
        output_dir=args.output_dir,
        config=config,
        write_figures=not args.no_figures,
        export_formats=formats,
        workers=args.workers,
    )
    print()
    print(format_metrics_table(results))
    return EXIT_SUCCESS


def _run_sweep_command(args: argparse.Namespace) -> int:
    """Execute the ``sweep`` command.

    Args:
        args: Parsed arguments.

    Returns:
        A process exit code.
    """
    config = config_from_args(args)
    grid = _parse_grid(args.grid)
    requested = tuple(args.samples) if args.samples else None
    samples = discover_samples(args.data_dir, requested)
    result = run_sweep(samples, grid, base_config=config, objective=args.objective)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = args.output_dir / "sweep.json"
    report.write_text(json.dumps(result.as_dict(), indent=2) + "\n", encoding="utf-8")

    print()
    print(format_sweep_table(result))
    print(f"\nWrote {report}")
    return EXIT_SUCCESS


def _insert_default_command(argv: list[str]) -> list[str]:
    """Prepend the default subcommand when the user gave none.

    Keeps bare ``cellseg`` and ``cellseg --sample im1`` working as they did
    before subcommands existed.

    Only the *first* token is considered. Every option belongs to a subparser, so
    a real subcommand can only appear first; scanning the whole list instead
    would misread an option's value — ``--sample predict`` names a sample, not a
    command — and then fail to insert the default.

    Args:
        argv: Raw argument list.

    Returns:
        The argument list with a subcommand guaranteed, unless the invocation is
        purely informational (``--help``, ``--version``).
    """
    if argv and (argv[0] in COMMANDS or argv[0] in {"-h", "--help", "--version"}):
        return argv
    return [DEFAULT_COMMAND, *argv]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the pipeline from the command line.

    Args:
        argv: Argument list to parse. Defaults to :data:`sys.argv` when omitted.

    Returns:
        ``0`` on success, ``1`` when the dataset or configuration is rejected.
    """
    raw = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(_insert_default_command(raw))
    configure_logging(args.log_level)

    try:
        if args.command == "sweep":
            return _run_sweep_command(args)
        return _run_pipeline_command(args, require_ground_truth=args.command == "evaluate")
    except (DatasetError, ConfigError, InvalidArrayError, ValueError) as error:
        # A stack trace would be noise here: these are all user-input problems
        # with self-explanatory messages.
        print(f"cellseg: error: {error}", file=sys.stderr)
        return EXIT_FAILURE


if __name__ == "__main__":  # pragma: no cover - exercised via __main__.py
    raise SystemExit(main())
