# LiDAR surface completion

How accurately can a convolutional network reconstruct a LiDAR surface when 60% of the measured cells are hidden? This CPU experiment uses 110,000 real laser returns from the Autzen Stadium area in Eugene, Oregon. It compares an eight-neighbour inverse-distance interpolator (IDW) with a small network that learns a correction to that interpolator.

![Measured elevations, sparse input, interpolation and CNN reconstruction for the eastern test strip](results/reconstruction.png)

## Results

| Method | Mean absolute error | Root mean squared error |
| --- | ---: | ---: |
| Inverse-distance interpolation | 0.976 m | 1.875 m |
| Interpolation + residual CNN | **0.912 m** | **1.822 m** |

The CNN reduced mean absolute error by **6.6%**. It improved on IDW under each of three random masks on the same held-out strip. Each mask hides 977 of the 1,629 measured test cells. The three masks share locations, so they represent repeated measurements on a single site.

A split-conformal interval, calibrated for 90% coverage on a separate geographic strip, achieved **92.9% empirical coverage** on the test predictions. Its constant width is 6.792 m. This turns the point predictor into a simple uncertainty-aware model and makes unusually uncertain reconstructions visible to a downstream user. [Full per-mask results](results/metrics.json)

![Nominal coverage, observed coverage and interval width](results/calibration.png)

| Nominal coverage | Observed coverage | Mean width |
| ---: | ---: | ---: |
| 50% | 53.5% | 0.475 m |
| 80% | 81.1% | 3.162 m |
| 90% | 92.9% | 6.792 m |
| 95% | 96.7% | 9.993 m |

The calibration curve exposes the accuracy–uncertainty trade-off: higher requested coverage requires wider intervals.

The 90% interval can also adapt its width to the input. Its local scale is the standard deviation of the 5 × 5 relief patch, floored at 0.25 m. Calibration is then applied to the absolute error divided by that scale.

| 90% interval | Observed coverage | Mean width |
| --- | ---: | ---: |
| Constant radius | 92.9% | 6.792 m |
| Local-roughness adaptive | 91.4% | **3.528 m** |

The adaptive interval reduces mean width by **48.1%** on the held-out strip while retaining aggregate coverage above 90%. Coverage on the three masks is 92.7%, 88.7% and 92.8%. Split conformal coverage is marginal over examples; it does not promise 90% coverage separately for every mask or terrain subset.

## Does the CNN still help when gaps cluster?

**The advantage disappears on average when missing cells form bands or blocks.**
With the same 652 visible measurements per mask, the mean distance from a hidden cell to its nearest observation rises from 2.36 m under random sampling to 7.14 m for bands.

![Example observation masks and pooled mean absolute error for IDW and the residual CNN](results/robustness.png)

| Sampling pattern | IDW MAE | CNN MAE | MAE reduction | Masks where CNN wins |
| --- | ---: | ---: | ---: | ---: |
| Random cells | 0.952 m | **0.886 m** | +6.91% | 20/20 |
| 8 m horizontal bands | **1.940 m** | 1.963 m | −1.19% | 3/20 |
| 12 × 12 m blocks | **1.807 m** | 1.816 m | −0.50% | 7/20 |

Run `python robustness.py` after installing the dependencies. The script trains once with random masks, freezes the validation-selected model (epoch 23), then evaluates 20 seeds per pattern on the same eastern strip. The first three random masks reproduce the original benchmark. For structured masks, the script shifts the grouping grid, shuffles groups and samples the final group partially to match the observation budget. Adjacent groups can merge into larger gaps.

Each comparison scores both methods on the same 977 hidden cells per mask. Positive reduction means lower CNN error. The patterns can hide different terrain, so the comparison cannot isolate distance as the cause. These simulated gaps on one real survey do not establish performance on new sites or actual sensor occlusions.

[Per-mask MAE, RMSE, 95th percentile absolute error and nearest-observation distance](results/robustness.json) · [Evaluation code](robustness.py)

### Does the CNN also reduce large errors?

On all 20 random masks the CNN lowers MAE, but it lowers the 95th percentile of absolute error on only 17. The largest disagreement occurs on block mask `200027`. MAE drops by 0.98 cm while the 95th percentile rises by 35 cm. This percentile describes the magnitude of errors near the upper end of the distribution, not the maximum error.

[Compare all three metrics and inspect six masks with lower MAE and higher P95](results/mask_report.md). Run `python mask_report.py` to reproduce the report offline from the committed measurements with just the Python standard library. To refresh it after running `robustness.py`, use `python mask_report.py > results/mask_report.md`.

## GeoComplete: ongoing research

The CPU results above remain the original single-site benchmark. The research branch extends the question to realistic missingness patterns, geographically separated datasets, and residual U-Nets trained over classical interpolators.

- [GeoComplete V3 — research protocol and limitations](https://github.com/pierretriboulet/lidar-surface-completion/blob/research/geocomplete-colab-v3/V3.md)
- [Synthetic interpolation stress test, 23 December 2026](https://github.com/pierretriboulet/lidar-surface-completion/blob/research/geocomplete-colab-v3/experiments/classical-stress-2026-12-23/README.md): five interpolators, 324 masked synthetic surfaces, distance-stratified error. This is diagnostic evidence on simulated surfaces, not new real-LiDAR performance.
- [Open the audited V3 Colab notebook](https://colab.research.google.com/github/pierretriboulet/lidar-surface-completion/blob/research/geocomplete-colab-v3/notebooks/GeoComplete_V3_Colab.ipynb) to run the validation-first GPU campaign. Final test evaluation is disabled by default.

## Reproduce the experiment

From the repository root, using Python 3.12 and a CPU, run the following commands.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiment.py
python -m unittest discover -s tests -v
```

The first run downloads a 3.7 MB LAS file and verifies its SHA-256. Later runs use the cached file in `data/`. For a fully offline run, place the [pinned LAS file](https://github.com/PDAL/PDAL/raw/refs/tags/2.8.4/test/data/las/autzen_trim.las) at `data/autzen_trim.las` before training. The default experiment uses seed 17 and writes the figure and metrics to `results/`. A short run can use `python experiment.py --epochs 2 --output /tmp/lidar-demo`.

## Experiment design

1. **Make the target.** Rasterize the highest LiDAR return in each 2 m × 2 m cell. This yields a digital surface model that includes structures and vegetation. Cells without an original measurement have no reference height and are excluded from scoring.
2. **Hold out regions.** Split the raster west to east by width. The western 60% is used for training, followed by 10% for checkpoint selection, 10% for conformal calibration and the eastern 20% for testing. All masks, neighbourhoods and interpolations are constructed inside their own strip.
3. **Learn the correction.** Randomly retain 40% of measured cells. IDW estimates the hidden heights using the eight nearest visible cells with weights proportional to inverse squared distance. The CNN sees a 5 × 5 patch with two channels: interpolated heights relative to the centre and a binary observation mask. Two 3 × 3 convolutions with ReLU and a linear head predict a correction in metres. Starting with a zero head reproduces IDW exactly.
4. **Calibrate uncertainty.** Compute absolute residuals on the calibration strip and take finite-sample corrected quantiles. Adding and subtracting each radius from every CNN prediction creates symmetric split-conformal intervals without retraining the network. A normalized variant divides calibration errors by an input-only local-roughness scale to obtain narrower intervals on smoother areas.
5. **Evaluate.** Train with Huber loss and Adam, drawing a new mask each epoch. Choose the checkpoint with the lowest validation mean absolute error, then evaluate point errors, interval coverage and interval width on three fixed test masks. The reference checkpoint was epoch 19 of 24. Both point methods have access to the same observations.

The spatial convolutions and residual connection apply ideas from deep learning for image analysis to a 3D sensing problem. The calibration step connects the experiment to statistical learning and uncertainty quantification. Randomly hidden cells are a controlled way to score reconstruction. The nominal conformal guarantee relies on exchangeable calibration and test errors; the spatial split is deliberately stricter and the reported 92.9% is an empirical result for this held-out strip. Occlusions in a real scan can leave larger, clustered gaps, and generalisation to a new flight or city would require another survey.

## Data and related work

Watershed Sciences provided the Autzen survey for the libLAS project in 2010. The experiment downloads the `autzen_trim.las` excerpt distributed with PDAL 2.8.4, and converts its coordinates from feet to metres. [Dataset provenance](https://github.com/PDAL/data/tree/main/autzen) · [Test fixture](https://github.com/PDAL/PDAL/blob/2.8.4/test/data/las/autzen_trim.las)

For comparison with the mobile LiDAR work at Mines Paris, the Paris-rue-Madame paper describes a street-level survey with point-wise semantic and object annotations. Its acquisition geometry and labels make it a separate benchmark. [Serna et al., ICPRAM 2014](https://hal.science/hal-00963812/)
