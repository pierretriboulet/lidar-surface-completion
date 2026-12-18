"""Spatial error diagnostics for saved GeoComplete prediction archives.

The unit of analysis for contiguous occlusions is a connected missing component,
not an individual pixel. Distance bands are descriptive pixel-level summaries.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, label

_RESERVED = {"truth", "observed", "sigma", "supported"}
_DEFAULT_BINS = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, float("inf"))


def _metric_row(errors):
    errors = np.asarray(errors, dtype=float)
    if errors.size == 0:
        return None
    absolute = np.abs(errors)
    return {
        "n": int(errors.size),
        "mae_m": float(absolute.mean()),
        "rmse_m": float(np.sqrt(np.mean(errors ** 2))),
        "bias_m": float(errors.mean()),
        "p95_ae_m": float(np.quantile(absolute, 0.95)),
    }


def analyze_arrays(archive, bins=_DEFAULT_BINS):
    """Return component-level and distance-stratified errors for each prediction."""
    truth = np.asarray(archive["truth"], dtype=float)
    observed = np.asarray(archive["observed"], dtype=bool).copy()
    if truth.ndim != 2 or observed.shape != truth.shape:
        raise ValueError("truth and observed must be matching 2-D rasters")
    valid = np.isfinite(truth)
    observed &= valid
    hidden = valid & ~observed
    if not observed.any():
        raise ValueError("at least one observed cell is required")
    if not hidden.any():
        raise ValueError("at least one hidden reference cell is required")

    edges = np.asarray(bins, dtype=float)
    if edges.ndim != 1 or len(edges) < 2 or edges[0] < 0 or not np.all(np.diff(edges) > 0):
        raise ValueError("distance bins must be strictly increasing and non-negative")
    distance = distance_transform_edt(~observed)
    components, count = label(hidden, structure=np.ones((3, 3), dtype=int))

    keys = archive.files if hasattr(archive, "files") else archive.keys()
    predictions = {}
    for key in keys:
        if key in _RESERVED:
            continue
        prediction = np.asarray(archive[key], dtype=float)
        if prediction.shape != truth.shape:
            raise ValueError(f"prediction {key!r} has shape {prediction.shape}, expected {truth.shape}")
        if not np.isfinite(prediction[hidden]).all():
            raise ValueError(f"prediction {key!r} contains non-finite values on hidden reference cells")
        predictions[key] = prediction
    if not predictions:
        raise ValueError("archive contains no prediction arrays")

    component_rows = []
    for component_id in range(1, count + 1):
        region = (components == component_id) & hidden
        for method, prediction in predictions.items():
            row = _metric_row(prediction[region] - truth[region])
            row.update({
                "component": int(component_id),
                "method": method,
                "mean_distance_cells": float(distance[region].mean()),
                "max_distance_cells": float(distance[region].max()),
            })
            component_rows.append(row)

    distance_rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        band = hidden & (distance >= lo) & (distance < hi)
        for method, prediction in predictions.items():
            row = _metric_row(prediction[band] - truth[band])
            if row is not None:
                row.update({"distance_min_cells": float(lo),
                            "distance_max_cells": None if np.isinf(hi) else float(hi),
                            "method": method})
                distance_rows.append(row)

    summary = {
        "raster_shape": list(truth.shape),
        "valid_cells": int(valid.sum()),
        "observed_cells": int(observed.sum()),
        "hidden_cells": int(hidden.sum()),
        "connected_gap_components": int(count),
        "component_connectivity": "8-neighbour",
        "distance_unit": "raster cells",
        "distance_bins": [float(x) if np.isfinite(x) else None for x in edges],
        "methods": sorted(predictions),
        "interpretation": (
            "Components are contiguous gaps. Distance-band rows pool pixels and are "
            "descriptive, not independent statistical replicates. Compare sites, not pixels."
        ),
    }
    return summary, component_rows, distance_rows


def analyze_file(path, output):
    path, output = Path(path), Path(output)
    with np.load(path, allow_pickle=False) as archive:
        summary, components, distances = analyze_arrays(archive)
    output.mkdir(parents=True, exist_ok=True)
    (output / "gap-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name, rows in (("gap-components.csv", components), ("distance-bands.csv", distances)):
        with (output / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="NPZ exported by geocomplete.run")
    parser.add_argument("--output", type=Path, default=Path("runs/gap-analysis"))
    args = parser.parse_args()
    analyze_file(args.archive, args.output)


if __name__ == "__main__":
    main()
