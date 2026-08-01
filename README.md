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
| 1. Foreground mask | [`foreground.py`](src/cellseg/foreground.py) | Otsu threshold → morphology → **fill cell interiors** → gap-bridging close | Pixel-level precision / recall / F-score |
| 2. Cell detection | [`detection.py`](src/cellseg/detection.py) | Boundary-aware distance transform → local maxima → **min-separation suppression** | Cell-level precision / recall / F-score |
| 3. Segmentation | [`segmentation.py`](src/cellseg/segmentation.py) | **Marker-controlled watershed** seeded by the detections | Share of regions clearing a Dice / IoU cut-off |

Cell membranes appear as near-white ridges. Stage 2 removes those ridges from the foreground
before the distance transform, so each cell interior becomes its own basin and the transform peaks
at cell centres. Those peaks then seed stage 3.

Everything in **bold** replaces the original approach. `--legacy` restores it exactly — see
[Improvements](#improvements).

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

Three subcommands share one configuration front end. `evaluate` is the default, so bare `cellseg`
behaves as it always has.

```bash
cellseg --help
```

**Evaluate** against ground truth:

```bash
cellseg evaluate --sample im1
```

**Predict** on new, unannotated images, writing masks and label maps as data:

```bash
cellseg predict --data-dir my_images --export npy --export png
```

**Sweep** parameters and report which scores best:

```bash
cellseg sweep --grid detection.min_separation=11,13,15,17 --objective dice
```

Reproduce the original pre-improvement results:

```bash
cellseg --legacy
```

Other options: `--config FILE` (TOML), `--workers N` (0 = one per CPU), `--no-figures`,
`--export {npy,png,csv}`, and a flag for every algorithm constant. Command-line flags override the
config file, which overrides `--legacy`, which overrides the defaults.

### Configuration file

```toml
[foreground]
closing_kernel_size = 31

[detection]
min_separation = 13

[segmentation]
method = "watershed"
overlap_thresholds = [0.5, 0.7]
```

### As a library

```python
from pathlib import Path

from cellseg import PipelineConfig, SegmentationConfig, discover_images, process_sample

config = PipelineConfig(segmentation=SegmentationConfig(method="region-growing"))
for sample in discover_images(Path("data")):
    result = process_sample(sample, config)
    print(sample.name, result.region_count, result.foreground_metrics)
```

`discover_images` does not require annotations; `discover_samples` insists on them.

## Results

Measured on the three bundled images with default settings.

**Stage 1 — foreground mask (pixel level)**

| Image | Precision | Recall | F-score |
| ----- | --------: | -----: | ------: |
| im1 | 0.906 | 0.975 | 0.939 |
| im2 | 0.945 | 0.975 | 0.960 |
| im3 | 0.976 | 0.979 | 0.978 |
| **mean** | | | **0.959 ± 0.016** |

**Stage 2 — cell detection (cell level)**

| Image | Precision | Recall | F-score | F-score¹ |
| ----- | --------: | -----: | ------: | -------: |
| im1 | 0.685 | 0.360 | 0.472 | 0.518 |
| im2 | 0.682 | 0.289 | 0.406 | 0.447 |
| im3 | 0.757 | 0.399 | 0.523 | 0.569 |
| **mean** | | | **0.467 ± 0.048** | |

¹ Ignoring detections that land on annotated foreground belonging to no labelled cell — see
[The two ground-truth files disagree](#the-two-ground-truth-files-disagree).

**Stage 3 — segmentation (region level)**

| Image | Dice@0.5 | IoU@0.5 | Dice@0.75 | IoU@0.75 |
| ----- | -------: | ------: | --------: | -------: |
| im1 | 0.414 | 0.283 | 0.200 | 0.083 |
| im2 | 0.446 | 0.257 | 0.176 | 0.081 |
| im3 | 0.497 | 0.340 | 0.245 | 0.124 |
| **mean** | **0.452 ± 0.034** | **0.293 ± 0.035** | **0.207 ± 0.029** | **0.096 ± 0.020** |

## Improvements

The original pipeline scored poorly. Investigating *why* turned up one cause per stage, each
verified by measurement before it was adopted. Run `cellseg --legacy` to reproduce the old numbers.

| Stage | Metric | Original | Now |
| ----- | ------ | -------: | --: |
| 1. Foreground | mean F | 0.689 | **0.959** |
| 2. Detection | mean F | 0.247 | **0.467** |
| 3. Segmentation | mean Dice@0.5 | 0.050 | **0.452** |
| 3. Segmentation | mean IoU@0.5 | 0.008 | **0.293** |
| 3. Segmentation | mean Dice@0.75 | 0.000 | **0.207** |

### Stage 1: Otsu was finding membranes, not cells

The cells are outlined by bright membranes around darker interiors, so a global Otsu threshold
selects the membrane ridges and leaves every cell body hollow — while the ground-truth mask
annotates *whole cell bodies*. Recall was pinned near 0.55 because more than half of each
annotated cell was never in the mask at all.

Filling the enclosed interiors, then closing across broken membrane walls and filling again, takes
stage 1 from **F 0.689 to 0.959**. Recall goes 0.55 → 0.98 at essentially unchanged precision.

`closing_kernel_size` is 35, chosen from a plateau rather than an arg-max. A 4×5 sweep over
`closing_kernel_size` × `min_separation` scores foreground F between 0.956 and 0.959 across *every*
combination, and Dice@0.5 between 0.434 and 0.472 — so no setting in that range is load bearing:

```bash
cellseg sweep --grid foreground.closing_kernel_size=25,31,35,41 --grid detection.min_separation=11,13,15,17,19
```

The shipped defaults are not the grid maximum (`31, 19` scores 0.472 against their 0.452). On three
images that gap is well inside the fitting noise, and picking the arg-max is precisely the
overfitting the sweep's own output warns about.

Adaptive thresholding was tried first and **rejected** — no block-size/offset combination beat
global Otsu, because the problem was never the threshold.

### Stage 2: no minimum spacing between seeds

Every local maximum of the distance transform became a seed, so a single cell produced a cluster
of them: 457 seeds for 242 annotated cells on `im1`. Greedy non-maximum suppression — strongest
peak first, discard anything within `min_separation` pixels (Euclidean) — collapses each cluster
to one seed and takes stage 2 from **F 0.247 to 0.467**, with seeds dropping 457 → 145.

Collapsing connected *plateaus* was tried first and **rejected**: it moved 457 seeds to 442 and
F by 0.01. The clusters were spatially spread, not flat-topped.

### Stage 3: watershed instead of region growing

Region growing floods from each seed while the grayscale value stays within a fixed tolerance of
the seed's own, which cannot follow a cell's internal gradient and cannot split touching cells.
Marker-controlled watershed over the source image splits cells along the membranes that separate
them, taking mean **Dice@0.5 from 0.050 to 0.452** and making Dice@0.75 non-zero for the first
time.

Two variants were tried and **rejected** by measurement: watershed over the inverted distance
transform (Dice@0.5 0.11) and `scipy.ndimage.watershed_ift` (0.02). Only the source-image variant
works. Region growing remains available via `--method region-growing`.

Most of the stage-3 gain comes from stages 1 and 2 feeding it better inputs: region growing alone
on the improved mask and seeds already reaches Dice@0.5 0.36, and watershed adds the rest.

`cv2.watershed` stamps the outermost row and column as ridge pixels before flooding, which
destroyed every seed on the image border — 9–13% of them, and specifically the edge-clipped cells
that are hardest to segment. Dropping them also removed them from the metric's denominator, which
flattered the score. The image is now padded by one pixel before flooding and cropped back
afterwards, so all 145 seeds on `im1` produce regions instead of 129. This **lowered** the reported
Dice@0.5 from 0.473 to 0.452; the lower number is the honest one.

### The two ground-truth files disagree

`imN_gold_mask.txt` is **not** the same as `imN_gold_cells.txt != 0`. The mask marks 55k–98k more
foreground pixels than any labelled cell covers. Detections landing there are charged as false
positives by the assignment's metric even though they sit on genuine annotated foreground — and
that accounts for most of them: 33 of 40 on `im1`, 40 of 42 on `im2`, 64 of 65 on `im3`.

`detection_metrics` is left exactly as specified so the numbers stay comparable.
`detection_metrics_annotated` reports the same measurement with those detections ignored, and is
shown as a second row in the results. Under it, precision is 0.93–1.00 rather than 0.69–0.76,
while recall is provably identical.

## Project layout

```
src/cellseg/
├── arrays.py         # NDArray type aliases and shape/dtype validation
├── config.py         # frozen, self-validating config; TOML loading; legacy preset
├── dataset.py        # sample discovery (with and without ground truth) and disk I/O
├── foreground.py     # stage 1
├── detection.py      # stage 2
├── segmentation.py   # stage 3: watershed and region growing
├── metrics.py        # evaluation for all three stages, plus aggregation
├── export.py         # label maps and masks as .npy / .png / .csv
├── sweep.py          # parameter grid search
├── pipeline.py       # orchestration, parallelism and reporting
├── visualization.py  # figure rendering (no pyplot global state)
└── cli.py            # argparse front end with subcommands
tests/                # pytest suite
data/                 # images + ground truth
output/               # generated figures, exports and metrics.json
```

Algorithms take arrays, never paths: file handling lives in `dataset.py` alone, which is what makes
every stage testable against small synthetic inputs.

## Development

```bash
make check
```

runs the full gate — `ruff` lint and format check, `mypy --strict`, and the `pytest` suite
(694 tests, 97% statement coverage, under two seconds). The same three jobs run in
[CI](.github/workflows/ci.yml) across Python 3.11–3.13, plus an end-to-end pipeline run whose
output is uploaded as a build artifact.

Individual targets: `make lint`, `make format`, `make typecheck`, `make test`, `make coverage`.

The tests use small synthetic images with hand-computed expected values rather than the bundled
micrographs, so they stay fast and pin exact numbers. Notable cases:

- the region-level metric is cross-checked bit-for-bit against a naive double loop over randomised
  label maps, including label ids far above the region count;
- `--legacy` is pinned to the original published numbers, so the reproducibility claim is tested
  rather than asserted;
- each fixed defect has a dedicated regression test — the region-growing `visited` bug, the
  `uint8` label overflow, and the watershed border-seed loss;
- peak suppression is tested for *Euclidean* rather than Chebyshev geometry, using a diagonal
  neighbour that the two metrics classify differently.

To enable the pre-commit hooks:

```bash
pre-commit install
```

## Known limitations

- **Parameters are fitted to the data they are scored on.** Three annotated images is not enough
  for a held-out split, so every tuned constant is chosen on a plateau rather than at its arg-max.
  `cellseg sweep` prints the same warning. Treat the absolute numbers as descriptive of this
  dataset, not as generalisation estimates.
- **Detection recall is ~0.36.** A cell counts as found only when *exactly one* seed lands in it,
  so both misses and residual double-detections are penalised. This is the dominant remaining
  error; the seeds themselves are now accurate (precision 0.93–1.00 against labelled cells).
- **Dice@0.9 is still near zero.** Watershed boundaries follow image gradients, which do not
  coincide with the annotators' cell outlines closely enough for a 90% overlap criterion.
- **Region growing keeps its fixed intensity tolerance.** It compares each pixel against its seed
  with one global threshold, so cells with internal gradients are under-segmented. It is retained
  for comparison, not recommended.

## Bugs fixed earlier in the project

Two defects in the original implementation changed results and are recorded here rather than
folded silently into the rewrite.

**Ground-truth label maps were read as `uint8`** while the images contain 242, 311 and 509
annotated cells. Every label above 255 wrapped, so distinct cells collided under one ID. On
current NumPy this raises rather than wrapping silently, and the original code could not process
`im2` or `im3` at all. Label maps now load as `int32`.

**Region growing locked pixels out of every later region.** It shared one `visited` array across
all regions and marked a pixel visited *before* testing whether it qualified, so a pixel examined
and rejected by region 1 was invisible to every later region. The bookkeeping is now scoped to the
region currently growing, while cross-region ownership is enforced by the label map — preserving
the original first-region-wins rule. On `im1` this took single-pixel regions from 69 to 3 and
median region size from 16px to 168px.

## Dataset

Three brightfield micrographs of CAMA-1 cells with two annotation files each:

- `imN_gold_mask.txt` — binary foreground mask.
- `imN_gold_cells.txt` — integer label map, one distinct ID per annotated cell.

Both are whitespace-delimited integer grids matching the image dimensions.

## License

[MIT](LICENSE).
