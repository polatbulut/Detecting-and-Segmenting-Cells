# Detecting and Segmenting Cells

Classical (non-learned) image processing pipeline that finds and segments individual cells in
brightfield micrographs of the **CAMA-1** breast cancer cell line, and scores every stage against
hand-annotated ground truth.

![Pipeline results](output/results.png)

## Approach

The pipeline runs in three stages. Each is an independent, importable function, and each is scored
separately so a regression can be attributed to the stage that caused it.

| Stage | Module | Method | Scored by |
| ----- | ------ | ------ | --------- |
| 1. Foreground mask | [`foreground.py`](src/cellseg/foreground.py) | Gaussian blur → Otsu threshold → morphological open/close | Pixel-level precision / recall / F-score |
| 2. Cell detection | [`detection.py`](src/cellseg/detection.py) | Boundary-aware Euclidean distance transform → local maxima | Cell-level precision / recall / F-score |
| 3. Segmentation | [`segmentation.py`](src/cellseg/segmentation.py) | Seeded 8-connected region growing on grayscale intensity | Share of regions clearing a Dice / IoU cut-off |

Cell membranes appear as near-white ridges. Stage 2 removes those ridges from the foreground
before the distance transform, so each cell interior becomes its own basin and the transform peaks
at cell centres. Those peaks then seed stage 3.

## Quick start

```bash
make install
```

```bash
make run
```

Results are written to `output/`: per-stage figures, the combined `results.png`, and a
machine-readable `metrics.json`.

## Usage

The pipeline is exposed as a `cellseg` console script.

```bash
cellseg --help
```

Process a single image with a tighter region-growing tolerance:

```bash
cellseg --sample im1 --intensity-threshold 12
```

Score the dataset without spending time on figures:

```bash
cellseg --no-figures --log-level DEBUG
```

Every algorithm constant is exposed as a flag (`--blur-kernel-size`, `--boundary-lower`,
`--min-distance`, `--neighborhood-size`, `--intensity-threshold`, `--overlap-threshold`) and
validated before the run starts.

### As a library

```python
from pathlib import Path

from cellseg import SegmentationConfig, discover_samples, process_sample, PipelineConfig

config = PipelineConfig(segmentation=SegmentationConfig(intensity_threshold=12))
for sample in discover_samples(Path("data")):
    result = process_sample(sample, config)
    print(sample.name, result.foreground_metrics, result.detection_metrics)
```

## Results

Measured on the three bundled images with default settings.

**Stage 1 — foreground mask (pixel level)**

| Image | Precision | Recall | F-score |
| ----- | --------: | -----: | ------: |
| im1 | 0.902 | 0.550 | 0.683 |
| im2 | 0.947 | 0.536 | 0.685 |
| im3 | 0.978 | 0.545 | 0.700 |

**Stage 2 — cell detection (cell level)**

| Image | Precision | Recall | F-score |
| ----- | --------: | -----: | ------: |
| im1 | 0.235 | 0.285 | 0.258 |
| im2 | 0.169 | 0.199 | 0.183 |
| im3 | 0.341 | 0.269 | 0.301 |

**Stage 3 — segmentation (region level)**

| Image | Dice@0.5 | IoU@0.5 | Dice@0.75 | IoU@0.75 |
| ----- | -------: | ------: | --------: | -------: |
| im1 | 0.064 | 0.011 | 0.000 | 0.000 |
| im2 | 0.055 | 0.008 | 0.000 | 0.000 |
| im3 | 0.030 | 0.004 | 0.000 | 0.000 |

A detected cell counts as a true positive only when **exactly one** seed lands inside it, so the
low stage-2 precision reflects heavy over-detection: the local-maximum search accepts every pixel
on a flat plateau of the distance transform, producing several seeds per cell. Stage 3 inherits
those extra seeds, which caps how well its regions can align with individual annotated cells. See
[Known limitations](#known-limitations).

## Project layout

```
src/cellseg/
├── arrays.py         # NDArray type aliases and shape/dtype validation
├── config.py         # frozen, self-validating configuration dataclasses
├── dataset.py        # sample discovery and all disk I/O
├── foreground.py     # stage 1
├── detection.py      # stage 2
├── segmentation.py   # stage 3
├── metrics.py        # evaluation for all three stages
├── pipeline.py       # orchestration and reporting
├── visualization.py  # figure rendering (no pyplot global state)
└── cli.py            # argparse front end
tests/                # pytest suite
data/                 # images + ground truth
output/               # generated figures and metrics.json
```

Algorithms take arrays, never paths: file handling lives in `dataset.py` alone, which is what makes
every stage testable against small synthetic inputs.

## Development

```bash
make check
```

runs the full gate — `ruff` lint and format check, `mypy --strict`, and the `pytest` suite
(343 tests, 99 % statement coverage, under a second). The same three jobs run in
[CI](.github/workflows/ci.yml) across Python 3.11–3.13, plus an end-to-end pipeline run whose
output is uploaded as a build artifact.

Individual targets: `make lint`, `make format`, `make typecheck`, `make test`, `make coverage`.

The tests use small synthetic images with hand-computed expected values rather than the bundled
micrographs, so they stay fast and pin exact numbers. Two are worth calling out: the region-level
metric is cross-checked bit-for-bit against a deliberately naive double loop over randomly
generated label maps, and `tests/test_segmentation.py` carries a regression test that fails under
the old region-growing semantics described below.

To enable the pre-commit hooks:

```bash
pre-commit install
```

## Bugs fixed during the refactor

Two defects in the original implementation changed results, so they are recorded here rather than
folded silently into the rewrite.

### 1. Ground-truth label maps were read as `uint8`

`np.loadtxt(path, dtype=np.uint8)` was used to load the annotated cell maps, but the images contain
242, 311 and 509 annotated cells. Every label above 255 wrapped around, so distinct cells collided
under a single ID and stages 2 and 3 were scored against corrupted ground truth. On current NumPy
this no longer wraps silently — it raises, and the pipeline could not process `im2` or `im3` at all:

```
ValueError: could not convert string '280' to uint8 at row 224, column 842
```

Label maps now load as `int32` ([`dataset.load_label_map`](src/cellseg/dataset.py)).

### 2. Region growing locked pixels out of every later region

`region_growing` shared one `visited` array across all regions and marked a pixel visited *before*
testing whether it qualified. A pixel that region 1 examined and rejected — for being background,
or for failing the intensity test — was permanently invisible to every later region, even when it
sat squarely inside one. Regions grown late in the sequence were starved, frequently down to a
single pixel.

The "already examined" bookkeeping is now scoped to the region currently growing, while ownership
across regions is enforced separately by checking the label map, preserving the original
first-region-wins rule ([`segmentation.region_growing`](src/cellseg/segmentation.py)).

Measured on `im1`, holding stages 1 and 2 fixed:

| | Before | After |
| --- | ---: | ---: |
| Regions grown | 194 | 94 |
| Single-pixel regions | 69 | 3 |
| Median region size | 16 px | 168 px |
| Foreground covered | 12.1 % | 15.2 % |

### Effect on reported scores

Stages 1 and 2 are **bit-identical** to the original. Stage 3 improves on every image:

| Image | Dice@0.5 before | Dice@0.5 after | IoU@0.5 before | IoU@0.5 after |
| ----- | --------------: | -------------: | -------------: | ------------: |
| im1 | 0.057 | **0.064** | 0.010 | **0.011** |
| im2 | 0.034 | **0.055** | 0.000 | **0.008** |
| im3 | 0.003 | **0.030** | 0.000 | **0.004** |

"Before" is the original algorithm with only the `int32` loader fix applied, since the unmodified
code cannot process `im2` or `im3`.

## Known limitations

These are properties of the original algorithm, left intact so the results stay comparable:

- **Plateau over-detection.** Local maxima are found with `maximum_filter(dt) == dt`, which accepts
  every pixel of a flat plateau. A cell whose distance transform has a broad peak yields many
  seeds, which caps stage-2 precision and fragments stage-3 regions. Non-maximum suppression, or
  labelling connected plateaus and keeping one representative each, would address it.
- **Fixed intensity tolerance.** Region growing compares each pixel against its *seed*, with a
  single global tolerance. Cells with internal intensity gradients larger than the tolerance are
  under-segmented; an adaptive or watershed-based criterion would suit them better.
- **Global Otsu threshold.** Stage 1 recall sits near 0.55 across all three images because a single
  global threshold cannot follow uneven illumination. Local or adaptive thresholding would raise it.

## Other changes from the original

- Four flat scripts (`main.py`, `part1.py`, `part2.py`, `part3.py`) became an installable `src/`
  package with a console script; hardcoded `data/im1.jpg`-style paths became dataset discovery.
- Figures are rendered through the object-oriented `Figure` API rather than `pyplot`, which removes
  global state and the figure leak in long runs. The blocking `plt.show()` call is gone: this is a
  batch tool, and under a non-interactive backend that call only emitted a warning anyway.
- Region-level metrics replaced an O(*regions* × *annotations*) double loop over full-image boolean
  masks with a single sparse intersection count. This was by far the pipeline's bottleneck: on
  `im1` it drops from **7.92 s to 0.01 s**, and a full three-image run went from **≈50 s to ≈2 s**.
  (Region growing itself was never the problem — it accounts for roughly 0.1 s per image, and the
  rewrite makes it about twice as fast.)
- `output/part1`, `part2`, `part3` became `output/foreground`, `detections`, `segmentation`, and
  the run now also writes `metrics.json`.
- Exact dependency pins that no longer resolve (`numpy==2.2.4`, `scipy==1.15.2` have no wheels for
  recent interpreters and fell back to a source build requiring a Fortran compiler) were replaced
  with lower bounds. OpenCV is now `opencv-python-headless`, since no cv2 GUI function is used.

## Dataset

Three brightfield micrographs of CAMA-1 cells with two annotation files each:

- `imN_gold_mask.txt` — binary foreground mask.
- `imN_gold_cells.txt` — integer label map, one distinct ID per annotated cell.

Both are whitespace-delimited integer grids matching the image dimensions.

## License

[MIT](LICENSE).
