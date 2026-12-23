"""Controlled CPU stress test of spatial interpolators (synthetic only).

The local affine estimator uses only visible samples. No model is trained and
no parameter is tuned on the generated terrains. The goal is to expose the
interaction between missingness geometry and surface geometry.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt
from threadpoolctl import threadpool_limits

from geocomplete.data import classical, mask_surface
from geocomplete.baselines import kriging
from geocomplete.synthetic import terrain


def local_affine(sparse, neighbors=24, chunk=256):
    """Fit a distance-weighted plane at each unknown pixel; return its intercept.

    If the local geometry is rank deficient, use IDW instead of extrapolating
    an unidentified plane. Weights decay as 1 / squared distance. Observed
    pixels are copied exactly, including their original floating-point values.
    """
    sparse = np.asarray(sparse, dtype=float)
    if sparse.ndim != 2 or np.isinf(sparse).any() or neighbors < 3 or chunk < 1:
        raise ValueError("Expected a 2D finite/NaN raster and valid settings")
    known = np.argwhere(np.isfinite(sparse))
    query = np.argwhere(np.isnan(sparse))
    if not len(known):
        raise ValueError("At least one visible sample is required")
    out = sparse.copy()
    tree = cKDTree(known)
    k = min(neighbors, len(known))
    values = sparse[tuple(known.T)]
    for start in range(0, len(query), chunk):
        q = query[start:start + chunk]
        d, idx = tree.query(q, k=list(range(1, k + 1)))
        w = 1 / d**2
        for i, pixel in enumerate(q):
            dyx = known[idx[i]] - pixel
            model = np.column_stack((np.ones(k), dyx))
            # Centering the heights further improves vertical-shift invariance.
            v = values[idx[i]]
            center = np.average(v, weights=w[i])
            root = np.sqrt(w[i])
            coef, _, rank, _ = np.linalg.lstsq(model * root[:, None],
                                               (v - center) * root, rcond=None)
            out[tuple(pixel)] = center + coef[0] if rank == 3 else center
    return out


def per_mask(truth, observed):
    """Score the same artificially hidden, originally measured pixels."""
    hidden = np.isfinite(truth) & ~observed
    if not hidden.any() or not observed.any():
        raise ValueError("Need visible and hidden reference samples")
    sparse = np.where(observed, truth, np.nan)
    # The classical methods receive a finite placeholder on *all* unknown cells;
    # the reference validity pattern is used only after prediction for scoring.
    support = np.where(observed, truth, 0.)
    predictions = {name: classical(support, observed, name)
                   for name in ("nearest", "idw", "rbf")}
    predictions["kriging"] = kriging(support, observed)
    predictions["local_affine"] = local_affine(sparse)
    distance = distance_transform_edt(~observed)
    rows = []
    for method, prediction in predictions.items():
        np.testing.assert_array_equal(prediction[observed], truth[observed])
        for lo, hi in [(0, np.inf), (1, 2), (2, 4), (4, 8), (8, np.inf)]:
            mask = hidden & (distance >= lo) & (distance < hi)
            if not mask.any():
                continue
            error = prediction[mask] - truth[mask]
            if not np.isfinite(error).all():
                raise ValueError(f"Invalid prediction from {method}")
            rows.append(dict(method=method, distance_min_cells=lo,
                             distance_max_cells=None if np.isinf(hi) else hi,
                             n=int(mask.sum()), mae_m=float(np.abs(error).mean()),
                             rmse_m=float(np.sqrt(np.square(error).mean()))))
    return rows


def benchmark(size=32, repeats=3, terrains=4, seed=17):
    if size < 16 or min(repeats, terrains) < 1:
        raise ValueError("Need size >= 16 and positive counts")
    rows = []
    for kind_index, kind in enumerate(("hills", "urban", "forest")):
        for site in range(terrains):
            z = terrain(seed + 1000 * kind_index + site, size, kind)
            for pattern_index, pattern in enumerate(("random", "holes", "stripes")):
                for keep_index, keep in enumerate((.1, .4, .7)):
                    for repeat in range(repeats):
                        mask_seed = int(np.random.SeedSequence(
                            [seed, kind_index, site, pattern_index, keep_index, repeat]
                        ).generate_state(1)[0])
                        observed = mask_surface(z, keep, pattern, mask_seed)
                        for row in per_mask(z, observed):
                            rows.append(dict(kind=kind, site=site, pattern=pattern,
                                             keep=keep, repeat=repeat, mask_seed=mask_seed, **row))
    return rows


def summarize(rows):
    """Pool pixels within a synthetic terrain; weight terrains equally."""
    from collections import defaultdict
    site_totals = defaultdict(lambda: np.zeros(3))
    for r in rows:
        key = (r['kind'], r['pattern'], r['keep'], r['distance_min_cells'],
               r['distance_max_cells'], r['method'], r['site'])
        site_totals[key] += (r['n'], r['n'] * r['mae_m'], r['n'] * r['rmse_m']**2)
    groups = defaultdict(list)
    for key, (n, ae, se) in site_totals.items():
        groups[key[:-1]].append((ae/n, np.sqrt(se/n)))
    output = []
    for key, values in sorted(groups.items()):
        kind, pattern, keep, lo, hi, method = key
        output.append(dict(kind=kind, pattern=pattern, keep=keep,
                           distance_min_cells=lo, distance_max_cells=hi, method=method,
                           terrains=len(values), mean_terrain_mae_m=float(np.mean(values, axis=0)[0]),
                           mean_terrain_rmse_m=float(np.mean(values, axis=0)[1])))
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--size', type=int, default=32)
    p.add_argument('--terrains', type=int, default=4, help='Independent realizations per kind')
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--output', type=Path, default=Path('runs/classical-stress'))
    args = p.parse_args()
    with threadpool_limits(limits=1):
        rows = benchmark(args.size, args.repeats, args.terrains, args.seed)
    summary = summarize(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, records in [('per_mask.csv', rows), ('summary.csv', summary)]:
        with (args.output / filename).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader(); writer.writerows(records)
    metadata = dict(data_kind='synthetic', size=args.size, terrains_per_kind=args.terrains,
                    repeats=args.repeats, seed=args.seed, cell_m=2,
                    numpy=np.__version__, scipy=__import__('scipy').__version__,
                    methods=['nearest', 'idw', 'rbf', 'kriging', 'local_affine'])
    (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f"Scored {len(rows)} method/mask/band rows (synthetic only).")


if __name__ == '__main__':
    main()
