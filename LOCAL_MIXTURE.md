# Do local weights improve LiDAR completion inside gaps?

[Run the multi-region validation in Colab](https://colab.research.google.com/github/pierretriboulet/lidar-surface-completion/blob/research/geocomplete-colab-v3/notebooks/Local_Mixture.ipynb) · [Training code](local_mixture.py)

## Autzen pilot

Validation MAE in metres, averaged over three initializations. Lower is better.

| Mask | IDW | RBF | Residual U-Net | Global blend | Local blend |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 0.748 | **0.676** | 0.945 | 0.677 | 0.679 |
| Holes | 1.743 | 1.730 | 1.921 | 1.713 | **1.654** |
| Stripes | 1.298 | 1.245 | 1.483 | **1.241** | 1.247 |

For holes, local weighting reduced MAE relative to a learned global blend by
7.11, 8.15 and 2.54 cm for seeds [17](results/autzen-mixture-17.json),
[31](results/autzen-mixture-31.json) and [43](results/autzen-mixture-43.json).
Each seed uses the same three masks per pattern at 40% observed.
These are repeated measurements on the centre validation strip of one survey.
The eastern test strip was excluded. The earlier CPU benchmark used a different
split for scoring. The U-Net alone trails RBF here. A two-expert ablation would
be required to attribute any blend improvement to the U-Net.

## Protocol

Train an IDW-residual HybridUNet for eight passes over a fixed mask bank on the
first two thirds of the western training strip. Freeze it. On the remaining
third, learn two softmax combinations of IDW, RBF and U-Net predictions for
20 passes under hidden-cell absolute loss. Both start at equal weights.
One fits three constant logits. The other predicts logits per cell with a
3×3 convolution, SiLU and a 1×1 convolution using centred IDW height,
visibility, nearest-observation distance and two differences from IDW.
Weights describe the blend and are not calibrated confidence estimates.

Reproduce on CPU with the V3 environment (pilot used PyTorch 2.16.0+cpu):

```bash
python -m unittest discover -s tests -p test_local_mixture.py -v
for seed in 17 31 43; do
  python local_mixture.py --seed "$seed" --output "runs/autzen-$seed.json"
done
```

## Multi-region follow-up

The notebook pins the experiment code. It uses 96-cell tiles and assigns the
last third of sorted training regions (rounded down, minimum one) to blend
fitting. Remaining training regions fit the expert. Validation regions only
supply scores. Pool absolute errors by hidden-cell count within each region,
then average regions equally. Compare global minus local MAE on holes first,
check against plain RBF and inspect random and stripe regressions.
P95 values in raw reports are per tile and mask. The loader checks all raster
files, including test files, but no test predictions are generated.

Drive stores one JSON per completed seed and summary.csv under
`MyDrive/GeoComplete/runs/local-mixture/`. An interrupted seed restarts.
