# GeoComplete V2 — first multi-region results

**Date:** 16 December 2026  
**Run:** GitHub Actions run 49755147578, commit dab4841c340dfa21f18dac71e1e877304b63b13c  
**Artifact:** geocomplete-multi-region-research-results.zip  
**Status:** exploratory engineering benchmark; no novelty or superiority claim.

## Protocol

- Nine 400 m x 400 m, 2 m DSM crops from the public Open LiDAR Data catalogue.
- Train: three Belgian sites (Liège, Brabant, Namur); validation: Netherlands and Denmark; test: UK, France, Luxembourg and Spain.
- Each crop is tiled into four non-overlapping tiles. Test metrics are aggregated by independent source region; four regions are the statistical unit.
- 30 epochs, 128-pixel tiles, width 16, seed 17; random and circular-hole masks; observed fractions 10%, 40%, 70%; three repeated masks.
- Matched nearest, IDW, local linear RBF, hybrid GeoUNet, ordinary kriging and patch-CNN baselines.

## Main result

Equal-region MAE in metres (mean across the four held-out regions):

| Mask | Keep | GeoUNet | IDW | Kriging | RBF |
|---|---:|---:|---:|---:|---:|
| Random | 0.1 | 1.1566 | 1.1542 | 1.0868 | **1.0632** |
| Random | 0.4 | 0.7975 | 0.7952 | 0.7267 | **0.7130** |
| Random | 0.7 | 0.6891 | 0.6868 | 0.6306 | **0.6215** |
| Holes | 0.1 | 6.8402 | 6.8387 | 6.8031 | **6.3021** |
| Holes | 0.4 | 3.2623 | 3.2614 | 3.0716 | **2.8030** |
| Holes | 0.7 | 2.1965 | 2.1948 | 2.0101 | **1.8688** |

The paired statistic is IDW MAE minus GeoUNet MAE. It is negative in all six conditions (-0.9 to -2.4 mm), indicating a small disadvantage for GeoUNet. The four-region bootstrap intervals are exploratory and should not be interpreted as strong inferential evidence.

RBF is the strongest equal-region baseline in all six conditions. Kriging is generally next. GeoUNet predictions remain very close to IDW and do not provide a useful correction.

## Site heterogeneity

The French test crop has much larger error than the other three regions, especially for spatial holes (about 19.9 m MAE at 10% observations). Luxembourg is also substantially harder than the UK and Spain. The test data therefore expose a serious distribution shift. The four 400 m crops do not establish performance across all terrain types or countries.

## Initial ablations

Four configurations (hybrid, dense, gradient-loss disabled, uncertainty disabled) were run for 12 epochs with three seeds. Their GeoUNet mean MAEs were all approximately 2.798–2.801 m; IDW was 2.7981 m and RBF 2.5239 m on the same matched test protocol. There is no meaningful evidence that the tested architectural components improve reconstruction. The old label `no_geometry` was misleading: it removed the gradient-consistency loss only, not the distance-to-observation input feature.

## Uncertainty

Raw predicted sigma averaged approximately 9.1 m. After validation-only scale/quantile calibration, held-out coverage for nominal 90% intervals was approximately 50–61% on spatial holes and 67–75% on random masks. The current uncertainty head is not calibrated for cross-region use and must not be used operationally.

## Limitations

1. Only three training sites, two validation sites and four test sites; one crop per site.
2. The training set is geographically concentrated in Belgium.
3. Vertical datum and product-specific acquisition differences need further independent verification.
4. RBF/kriging parameters are fixed rather than tuned on validation sites.
5. The 12-epoch ablations are exploratory and do not isolate every geometric input.
6. Repeated masks and tiles within a site are not independent geographic replicates.

## Next controlled run

The next CI run lowers the learning rate to 3e-4, uses four newly sampled masks per training tile per epoch, applies random rotations/reflections, exports diagnostics for each held-out region, and distinguishes removal of the distance feature from removal of the gradient-consistency loss. It will test whether the initial result was an optimization/data-volume failure. The test regions remain untouched for model selection.
