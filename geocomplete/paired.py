"""Paired RBF comparisons on every evaluated tile and mask."""
from collections import defaultdict

import numpy as np
from scipy.ndimage import distance_transform_edt


def paired_bands(truth, observed, rbf, prediction):
    """Accumulate absolute errors on identical pixels, in raster cells."""
    observed = np.asarray(observed, dtype=bool)
    hidden = np.isfinite(truth) & ~observed
    if not observed.any() or not hidden.any():
        raise ValueError("Need observations and hidden reference pixels")
    distances = distance_transform_edt(~observed)[hidden]
    baseline = np.abs(rbf[hidden] - truth[hidden])
    learned = np.abs(prediction[hidden] - truth[hidden])
    if not (np.isfinite(baseline).all() and np.isfinite(learned).all()):
        raise ValueError("Non-finite prediction on scored pixels")
    edges = (1, 2, 4, 8, 16, 32, np.inf)
    rows = []
    for lo, hi in zip(edges, edges[1:]):
        mask = (distances >= lo) & (distances < hi)
        if mask.any():
            rows.append(dict(min_cells=lo, max_cells=None if np.isinf(hi) else hi,
                             pixels=int(mask.sum()),
                             rbf_sum=float(baseline[mask].sum(dtype=float)),
                             network_sum=float(learned[mask].sum(dtype=float))))
    return rows


def regional_scores(report):
    """Pool pixel exposures within each region and configuration."""
    totals = defaultdict(lambda: np.zeros(3))
    for row in report["paired_bands"]:
        site = row["tile"].rsplit(":", 2)[0]
        region = report["site_regions"].get(site, site)
        key = (region, row["pattern"], row["keep"], row["min_cells"], row["max_cells"])
        totals[key] += (row["pixels"], row["rbf_sum"], row["network_sum"])
    for (region, pattern, keep, lo, hi), (n, base, net) in sorted(totals.items()):
        yield dict(region=region, pattern=pattern, keep=keep, min_cells=lo,
                   max_cells=hi, pixels=int(n), rbf_mae_m=base/n,
                   network_mae_m=net/n, gain_m=(base-net)/n)
