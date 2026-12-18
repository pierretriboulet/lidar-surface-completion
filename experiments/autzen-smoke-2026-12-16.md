# Autzen real-data smoke test — 2026-12-16

Status: engineering smoke test only. This is not a publishable benchmark and does not establish geographic generalization.

## Run configuration

- Source: pinned PDAL Autzen LAS fixture (SHA-256 pinned in `terrain.py`).
- Raster: highest-return 2 m DSM.
- Split: west/centre/east strips from one survey, then non-overlapping 64-cell tiles. These are spatially separated strips, not independent survey regions.
- Training: 2 epochs, width 8, hybrid U-Net, seed 17.
- Validation masks: random and holes, 10% and 40% observations.
- Test: 2 held-out tiles, same mask families and observation fractions.
- CI: 26 unit tests passed; end-to-end train/evaluate and 3D export passed.

## Preliminary test results

The table below reports the more topographically variable held-out tile (`autzen-test:0:0`). MAE is in metres.

| Mask | Observed | Nearest | IDW | RBF | Hybrid U-Net |
|---|---:|---:|---:|---:|---:|
| Random | 10% | 1.493 | 1.592 | 1.555 | 1.587 |
| Random | 40% | 1.264 | 1.166 | 1.017 | 1.160 |
| Holes | 10% | 3.078 | 3.340 | 3.745 | 3.352 |
| Holes | 40% | 2.692 | 2.234 | 2.076 | 2.237 |

The second test tile is nearly flat and produces errors around 0.04–0.07 m for all methods. It should not be allowed to dominate a pooled score; results must be shown per region/tile as well as aggregated.

The hybrid model is currently close to IDW, not a clear improvement. RBF is better on two of the four conditions. At this stage the model should be treated as an experimental architecture, not a superior reconstruction method.

## Uncertainty diagnostics

- Best validation MAE after 2 epochs: 1.825 m.
- Raw predicted standard deviation: approximately 9.9 m on the variable tile.
- Validation calibration fit: scale 0.361, empirical multiplier 1.598, 5,598 residuals.
- Calibrated test coverage varies materially by missingness pattern (roughly 77%–97% in the variable tile); it is not reliably calibrated under spatial holes.

The initial uncertainty head is substantially over-dispersed. Calibration on validation masks does not transfer uniformly to spatially structured missingness. More training and a more explicit calibration study are required.

## Next experiments

1. Run longer training and multi-seed experiments; report learning curves and validation-selected checkpoints.
2. Collect independent public surveys with documented CRS, vertical units/datum, licences and attribution.
3. Compare against IDW, RBF and kriging on identical masks, stratified by independent region.
4. Tune uncertainty on validation regions only; report coverage, interval width and NLL separately for random and structured gaps.
5. Keep the held-out test regions untouched until the protocol is frozen.

No novelty or performance claim is made from this smoke test.
