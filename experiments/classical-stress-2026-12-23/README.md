# Synthetic interpolation stress test — 2026-12-23

## Research question

Can a classical surface estimator exploit local geometric structure before we
spend GPU time learning a residual? This experiment separates two effects:
(1) proximity to observations and (2) whether the underlying terrain is smooth.
A locally fitted plane is exact on affine surfaces with full-rank support, but
large gaps require extrapolation and can make this inductive bias dangerous.

At a query cell q, fit an intercept a and slopes b by minimizing the weighted
sum of squared residuals against the 24 nearest observed heights:

```
minimize over a,b: sum_i ||z_i - a - b^T(x_i-q)||^2 / ||x_i-q||^2
prediction at q: a
```

A rank-deficient fit falls back to the corresponding inverse-distance weighted
mean. No slope is estimated from hidden targets; all methods use matched masks.

## Reproduction

```bash
python -m evaluation.classical_stress --size 32 --terrains 4 --repeats 3 --seed 17 --output runs/classical-stress
```

Four independent *synthetic realizations* of each of hills, urban and forest
surfaces, 32 x 32 cells, 2 m grid spacing. Three mask patterns, three observed
fractions (10/40/70%), three masks per configuration: 324 masked surfaces,
1,620 method-mask evaluations, and 6,370 method-mask-distance rows including
whole-mask rows. The [summary CSV](summary.csv) contains all aggregated groups;
[metadata](metadata.json) records the exact parameters and library versions.
Raw per-mask CSV can be regenerated with the command above. Pool errors within
terrain, then give terrains equal weight; a missing band is not imputed.

## Results at 40% observations

Equal-terrain MAE in metres (lower is better). These are **synthetic diagnostic
results, not measured LiDAR performance**. Models were not trained or tuned.

| Surface | Mask | Nearest | IDW | RBF | Kriging | Local affine |
|---|---|---:|---:|---:|---:|---:|
| Hills | Random | 1.214 | 0.634 | 0.169 | 0.250 | 0.503 |
| Hills | Holes | 7.804 | 8.090 | 6.627 | 7.741 | 9.948 |
| Hills | Stripes | 2.081 | 2.071 | 0.886 | 1.261 | 1.115 |
| Urban | Random | 1.630 | 1.822 | 1.614 | 1.644 | 2.035 |
| Urban | Holes | 6.418 | 6.554 | 6.411 | 6.575 | 14.163 |
| Urban | Stripes | 2.879 | 3.179 | 2.776 | 2.835 | 3.332 |
| Forest | Random | 1.786 | 1.606 | 1.419 | 1.457 | 1.781 |
| Forest | Holes | 4.323 | 4.112 | 3.904 | 4.051 | 8.455 |
| Forest | Stripes | 2.926 | 2.729 | 2.524 | 2.504 | 2.904 |

For hills with contiguous holes, the distance-stratified comparison is more
informative than the overall mean:

| Nearest visible cell (cell units) | Local affine MAE (m) | RBF MAE (m) |
|---|---:|---:|
| [1,2) | 0.471 | 0.712 |
| [2,4) | 1.644 | 2.361 |
| [4,8) | 5.387 | 5.814 |
| 8+ | 17.146 | 10.060 |

Distances in cells must be multiplied by 2 for metres. In each band, only
terrains with data in that band contribute. The counts are in the CSV. These
numbers are descriptive; four simulated surfaces per class are not four
independent geographic sites.

## Interpretation and next hypothesis

- Local affine is not a generally stronger baseline: it performs especially
  badly inside large urban holes, where a single plane can extrapolate past
  roofs and discontinuities.
- On smooth hills it helps near the edge of a hole but reverses at large
  distances. This motivates predicting a *distance-conditioned* correction or
  gating a geometric fit by local support, rather than expecting uniform gains.
- RBF is a strong control in this simulation. Compare learned corrections to
  plain RBF on the identical validation pixels, stratified by distance and
  terrain. Do not select architecture using the eventual test regions.
- The synthetic generator has simplified geometry, artificial missingness and
  no sensor-specific errors; these results do not establish a model's transfer
  to real airborne or mobile LiDAR. Neither GPU training nor real-data V3
  evaluation was run for this experiment.
