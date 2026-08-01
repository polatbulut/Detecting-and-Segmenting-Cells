"""Figure rendering for pipeline outputs.

Figures are built with the object-oriented :class:`~matplotlib.figure.Figure`
API rather than the ``pyplot`` state machine. That keeps rendering free of
global state, avoids the figure leak that ``pyplot`` causes in long batch runs,
and works under any backend without requiring a display.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import Colormap
from matplotlib.figure import Figure

from cellseg.arrays import BinaryMask, ColorImage, LabelMap, Point

logger = logging.getLogger(__name__)

DETECTION_MARKER_COLOR = "red"
DETECTION_MARKER_SIZE = 8


def _segmentation_colormap() -> Colormap:
    """Build the label colormap, rendering unsegmented pixels as black.

    Background is masked rather than drawn as label 0 so it cannot be confused
    with a real region, and "bad" is set to black so the masked area stays dark
    regardless of the figure's face colour.

    Returns:
        A colormap suitable for displaying label maps.
    """
    # with_extremes returns a copy; Colormap.set_bad is deprecated as of
    # Matplotlib 3.11.
    colormap: Colormap = colormaps["nipy_spectral"].with_extremes(bad="black")
    return colormap


def _new_figure(width: float, height: float) -> Figure:
    """Create a figure with an Agg canvas attached.

    Args:
        width: Figure width in inches.
        height: Figure height in inches.

    Returns:
        A figure ready to be drawn on and saved.
    """
    figure = Figure(figsize=(width, height))
    FigureCanvasAgg(figure)
    return figure


def _as_display_labels(labels: LabelMap) -> np.ma.MaskedArray:
    """Mask background so unsegmented pixels render as the colormap's "bad" colour.

    Args:
        labels: An ``(H, W)`` label map; 0 is background.

    Returns:
        A masked array in which background pixels are masked out.
    """
    return np.ma.masked_where(labels == 0, labels)


def render_foreground_mask(mask: BinaryMask, title: str) -> Figure:
    """Render an estimated foreground mask.

    Args:
        mask: An ``(H, W)`` binary mask.
        title: Figure title.

    Returns:
        The rendered figure.
    """
    figure = _new_figure(6.0, 5.0)
    axes = figure.add_subplot(111)
    axes.imshow(mask, cmap="gray", interpolation="nearest")
    axes.set_title(title)
    axes.axis("off")
    figure.tight_layout()
    return figure


def render_detections(image_rgb: ColorImage, locations: Sequence[Point], title: str) -> Figure:
    """Render detected cell centres over the source image.

    Args:
        image_rgb: An ``(H, W, 3)`` uint8 RGB image.
        locations: Detected centres as ``(x, y)`` pairs.
        title: Figure title.

    Returns:
        The rendered figure.
    """
    figure = _new_figure(6.0, 5.0)
    axes = figure.add_subplot(111)
    axes.imshow(image_rgb)
    if locations:
        # A single scatter call is far cheaper than one plot call per point.
        xs = [x for x, _ in locations]
        ys = [y for _, y in locations]
        axes.scatter(xs, ys, s=DETECTION_MARKER_SIZE, c=DETECTION_MARKER_COLOR, marker="o")
    axes.set_title(title)
    axes.axis("off")
    figure.tight_layout()
    return figure


def render_segmentation(labels: LabelMap, title: str, *, colorbar: bool = True) -> Figure:
    """Render a segmentation label map.

    Args:
        labels: An ``(H, W)`` label map; 0 is background.
        title: Figure title.
        colorbar: Whether to attach a colour scale.

    Returns:
        The rendered figure.
    """
    figure = _new_figure(6.5, 5.0)
    axes = figure.add_subplot(111)
    image = axes.imshow(
        _as_display_labels(labels),
        cmap=_segmentation_colormap(),
        interpolation="nearest",
    )
    axes.set_title(title)
    axes.axis("off")
    if colorbar:
        figure.colorbar(image, ax=axes, fraction=0.046, pad=0.04)
    figure.tight_layout()
    return figure


def render_summary_grid(
    names: Sequence[str],
    masks: Sequence[BinaryMask],
    images_rgb: Sequence[ColorImage],
    locations: Sequence[Sequence[Point]],
    segmentations: Sequence[LabelMap],
) -> Figure:
    """Render one row per sample with the three pipeline stages side by side.

    Args:
        names: Sample names, one per row.
        masks: Foreground masks, one per sample.
        images_rgb: RGB source images, one per sample.
        locations: Detected centres, one sequence per sample.
        segmentations: Label maps, one per sample.

    Returns:
        The rendered figure.

    Raises:
        ValueError: If the inputs do not all have the same length, or are empty.
    """
    lengths = {len(names), len(masks), len(images_rgb), len(locations), len(segmentations)}
    if len(lengths) != 1:
        msg = f"All summary inputs must have equal length, got lengths {sorted(lengths)}"
        raise ValueError(msg)
    row_count = lengths.pop()
    if row_count == 0:
        msg = "Cannot render a summary grid with no samples"
        raise ValueError(msg)

    figure = _new_figure(11.0, 3.6 * row_count)
    axes_grid = figure.subplots(row_count, 3, squeeze=False)

    for row in range(row_count):
        mask_axes, detection_axes, segmentation_axes = axes_grid[row]

        mask_axes.imshow(masks[row], cmap="gray", interpolation="nearest")
        mask_axes.set_title(f"{names[row]} — foreground mask")

        detection_axes.imshow(images_rgb[row])
        if locations[row]:
            xs = [x for x, _ in locations[row]]
            ys = [y for _, y in locations[row]]
            detection_axes.scatter(
                xs, ys, s=DETECTION_MARKER_SIZE, c=DETECTION_MARKER_COLOR, marker="o"
            )
        detection_axes.set_title(f"{names[row]} — cell centres")

        segmentation_axes.imshow(
            _as_display_labels(segmentations[row]),
            cmap=_segmentation_colormap(),
            interpolation="nearest",
        )
        segmentation_axes.set_title(f"{names[row]} — segmentation")

        for axes in axes_grid[row]:
            axes.axis("off")

    figure.tight_layout()
    return figure


def save_figure(figure: Figure, path: Path, dpi: int = 150) -> None:
    """Write a figure to disk, creating parent directories as needed.

    Args:
        figure: Figure to save.
        path: Destination file path; the extension selects the format.
        dpi: Output resolution in dots per inch.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    logger.debug("Wrote figure %s", path)
