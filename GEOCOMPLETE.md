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
- Matched observations for nearest-neighbour, IDW, local linear RBF and GeoUNet.
- Residual U-Net with observation mask and distance-to-observation features, exact preservation of measurements and masked gradient loss.
- Optional heteroscedastic Gaussian uncertainty head; report empirical 90% interval coverage and NLL. These intervals are not calibrated by construction.
- Per-tile MAE, RMSE, slope error and uncertainty diagnostics; repeated masks within one tile are not independent sites.
- Fixed validation masks, checkpoint selection by validation MAE, held-out test masks. No test-based hyperparameter selection.

## Ablations

Repeat with identical seeds and manifests using --geometry 0, --direct, or --no-uncertainty, and distinct output folders. Repeat training seeds and report site-level results; avoid treating individual cells as independent samples. The direct variant retains the same input features and is an ablation of the residual connection, not a pure mask-only U-Net.

## Remaining research tasks

Acquire multiple real geographic sites; add the original CNN and kriging under the matched protocol; add partial convolutions, uncertainty calibration on validation sites, site-level bootstrap, figures and interactive 3D surface view. Compare against published methods before claiming novelty. No empirical V2 performance is reported until experiments execute.
