# GeoComplete V2 — research prototype

The original CPU benchmark and its published results remain unchanged. V2 is a separate, unvalidated experimental pipeline; no claim of improvement or novelty is made.

## Setup

From the repository root:

```bash
python -m venv .venv-v2
source .venv-v2/bin/activate
pip install -r requirements-v2.txt
python -m unittest discover -s tests -v
python -m geocomplete.run --epochs 2 --patterns random holes --keeps 0.4 --repeats 1 --output runs/smoke
```

The default dataset is the pinned Autzen excerpt. Its spatial strips are disjoint but are NOT independent geographic sites. The V2 tiled IDW baseline is not numerically interchangeable with the original full-strip baseline.

## Independent geographic evaluation

Download appropriately licensed, projected airborne LAS/LAZ surveys and record source URL, date, CRS, units, acquisition and checksum in a separate provenance table. Use highest returns to create 2 m DSMs; this is 2.5D surface completion, not full 3D point-cloud completion. Convert each cropped survey:

```bash
python -m geocomplete.prepare data/site.laz data/site.npy --xy-to-m 1 --z-to-m 1
```

The example assumes metre units and a projected horizontal CRS; check metadata before conversion. Do not mix adjacent tiles from the same region across splits.

Create a JSON manifest (illustrative names, not downloaded datasets):

```json
[
  {"site":"city_a","region":"region_a","split":"train","path":"city_a.npy","cell_m":2},
  {"site":"city_b","region":"region_b","split":"val","path":"city_b.npy","cell_m":2},
  {"site":"city_c","region":"region_c","split":"test","path":"city_c.npy","cell_m":2}
]
```

```bash
python -m geocomplete.run --manifest data/sites.json --epochs 30 --output runs/multisite
```

## Experimental design

- Four synthetic missingness mechanisms: independent random cells, contiguous holes, stripes and spatially correlated clusters. These are proxies, not physically simulated sensor occlusions.
- Matched observations for nearest-neighbour, IDW, local linear RBF, GeoUNet, optional ordinary kriging and original NumPy patch CNN.
- Hybrid residual U-Net with a sparse partial-convolution stream and a dense IDW/distance stream, exact preservation of measured cells and masked gradient loss. Dense-only encoder is an ablation.
- Optional heteroscedastic Gaussian uncertainty head; raw and validation-calibrated coverage and NLL. Spatial dependence and geographic shifts preclude a distribution-free coverage guarantee.
- Per-tile MAE, RMSE, slope error and uncertainty diagnostics; repeated masks within one tile are not independent sites.
- Fixed validation masks, checkpoint selection by validation MAE, held-out test masks. No test-based hyperparameter selection.

## Ablations

Repeat with identical seeds and manifests using --geometry 0, --direct, or --no-uncertainty, and distinct output folders. Repeat training seeds and report site-level results; avoid treating individual cells as independent samples. The direct variant retains the same input features and is an ablation of the residual connection, not a pure mask-only U-Net.

## Remaining research tasks

Acquire and verify multiple independent real surveys, fit/evaluate the models, inspect the automated test results, and compare against published methods before claiming novelty. No empirical V2 performance is reported until experiments execute.

## Expanded workflow

Use synthetic terrains only for software checks. They do not establish effectiveness on real LiDAR.

```bash
python -m geocomplete.synthetic --size 32 --output data/synthetic
python -m geocomplete.run --manifest data/synthetic/manifest.json --epochs 1 --tile 32 --width 8 --patterns random holes --keeps 0.4 --repeats 1 --kriging --patch-baseline --output runs/smoke
python -m geocomplete.analyze runs/smoke/report.json --output runs/smoke/analysis
python -m geocomplete.view runs/smoke/example_holes_0.npz --output runs/smoke/diagnostics.png --html runs/smoke/3d.html
```

GitHub Actions runs unit tests and the synthetic pipeline. The workflow artifact is explicitly labeled as smoke-test output, not scientific evidence.

### Real data acquisition

Supply a catalog with a verified HTTPS URL, SHA-256, license and projected CRS for each survey, as well as site, region, split, filename, xy_to_m, z_to_m, and optional bounds_m. Verify vertical datum/units independently; the loader checks projected horizontal CRS and units, not the vertical datum. Avoid overlapping geographic regions and keep independent test regions entirely untouched until evaluation.

```bash
python -m geocomplete.acquire data/catalog.json --output data/sites
python -m geocomplete.run --manifest data/sites/manifest.json --kriging --patch-baseline --epochs 30 --output runs/multisite
python -m geocomplete.analyze runs/multisite/report.json --output runs/multisite/analysis
```

The generic acquisition path records source and raster checksums from a user-supplied catalog. The separate Open LiDAR Data collector below discovers public COPC tiles and records object ETags plus raster checksums; ETags are not cryptographic source checksums.

### Controlled experiments

```bash
python -m geocomplete.ablate --manifest data/sites/manifest.json --epochs 30 --seeds 17 31 43 --output runs/ablations
```

Each variant has its own output directory and evaluation mask sequence independent of training seed. Treat the repeated runs as repeated training, not new independent geographic sites. The region-level bootstrap is exploratory and withheld below three regions. The default experiment selects a checkpoint on all configured validation mask patterns and observation fractions. For a stronger study, reserve independent validation regions for calibration, preregister hyperparameters, and include more geographic replicates.

### Inference on an incomplete surface

```bash
python -m geocomplete.infer data/sparse.npy runs/multisite --output runs/completed.npz
```

Inference expects a 2 m raster with NaN for missing observations. Overlapping tiles are blended; measured cells are copied exactly and unsupported tiles remain NaN. Raw uncertainty is not calibrated for this inference regime.

## Multi-region public LiDAR benchmark

The optional multi-region workflow discovers COPC files in the public Flai Open LiDAR Data S3 bucket and reads bounded crops through HTTP range queries. The curated catalogue uses independent survey regions across Belgium, Denmark, the Netherlands, France, Luxembourg, Spain and the United Kingdom. It records source object URL, ETag, last-modified time, provider attribution, licence reference, EPSG code, crop bounds and raster checksum. An S3 ETag is a source-version hint, not a cryptographic checksum; the generated raster SHA-256 is recorded separately.

The collection script requests a 400 m square at 1 m COPC resolution and creates a 2 m highest-return DSM. Some source COPC files omit embedded CRS metadata; in those cases the collector assigns the EPSG code published in the curated dataset catalogue, records that the CRS was not embedded, and rejects any conflicting embedded CRS. All heights are treated as metres based on the source product conventions; verify the vertical datum and units before interpreting absolute elevations. This is a DSM completion benchmark, not a ground-only DTM benchmark or full 3D point-cloud completion task.

```bash
python -m geocomplete.collect_open_lidar --output data/open-lidar --crop-m 400 --resolution-m 1
python -m geocomplete.run --manifest data/open-lidar/manifest.json --epochs 30 --tile 128 --width 16 --patterns random holes --keeps 0.1 0.4 0.7 --repeats 3 --patch-baseline --kriging --output runs/open-lidar-benchmark
python -m geocomplete.analyze runs/open-lidar-benchmark/report.json --output runs/open-lidar-benchmark/analysis
python -m geocomplete.ablate --manifest data/open-lidar/manifest.json --seeds 17 31 43 --variants hybrid dense no_geometry direct no_uncertainty --epochs 12 --tile 128 --width 16 --patterns random holes --keeps 0.1 0.4 --repeats 2 --output runs/open-lidar-ablations
```

The automated workflow preserves the manifest and experiment reports as an artifact. Its multi-seed ablations are exploratory: 12 epochs and a small set of crops are not sufficient for a publication claim. The test regions are not used for checkpoint selection. Region-level bootstrap intervals remain descriptive when only a few independent test regions are available. Confirm licence terms and required attribution for each source before redistributing source-derived rasters.

Dataset discovery and licensing references: [Open LiDAR Data catalogue](https://github.com/flai-ai/open-lidar-data), [AWS open bucket](https://registry.opendata.aws/open-lidar-data/). COPC remote reading uses the [laspy COPC reader](https://laspy.readthedocs.io/en/latest/api/laspy.copc.html).
