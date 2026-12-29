# Paired mask results

Each win means the CNN has lower error than IDW on the same mask. Ties count as zero wins. P95 is the 95th percentile of absolute error.

| Pattern | Masks | MAE wins | RMSE wins | P95 wins | Median MAE gain (cm) | Median P95 gain (cm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| random | 20 | 20 | 19 | 17 | +6.66 | +20.34 |
| bands | 20 | 3 | 10 | 4 | -1.78 | -11.31 |
| blocks | 20 | 7 | 9 | 12 | -0.37 | +4.59 |

Gains are IDW minus CNN, calculated per mask before taking the median. The pooled P95 in robustness.json uses all cell errors together. Masks overlap on one site, so wins describe sensitivity to mask choice.

## Lower MAE but higher P95 (6 masks)

| Pattern | Seed | MAE decrease (cm) | P95 increase (cm) |
| --- | ---: | ---: | ---: |
| random | 200020 | 6.37 | 1.64 |
| random | 200022 | 4.80 | 1.05 |
| random | 200032 | 6.11 | 1.56 |
| bands | 200020 | 1.43 | 0.77 |
| bands | 200032 | 1.30 | 7.62 |
| blocks | 200027 | 0.98 | 35.00 |
