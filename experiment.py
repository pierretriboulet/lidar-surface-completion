"""Train and evaluate a residual CNN on a spatially held-out LiDAR strip."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from model import ResidualCNN
from terrain import CELL_M, make_examples, observation_mask, rasterize, read_autzen, spatial_split


ROOT = Path(__file__).resolve().parent


def train(training, validation, epochs, seed):
    rng = np.random.default_rng(seed)
    model = ResidualCNN(seed)
    valid = make_examples(validation, observation_mask(validation, seed + 100_000))
    best_mae = float(np.mean(np.abs(valid.target - valid.baseline)))
    best_epoch = 0
    best_weights = [w.copy() for w in model.weights]
    for epoch in range(1, epochs + 1):
        examples = make_examples(training, observation_mask(training, rng))
        target = (examples.target - examples.baseline).astype(np.float32)
        order = rng.permutation(len(target))
        for start in range(0, len(order), 128):
            batch = order[start:start + 128]
            model.train_batch(examples.patches[batch], target[batch])
        errors = valid.baseline + model.predict(valid.patches) - valid.target
        mae = float(np.mean(np.abs(errors)))
        if mae < best_mae:
            best_epoch, best_mae = epoch, mae
            best_weights = [w.copy() for w in model.weights]
    model.weights = best_weights
    return model, best_epoch, best_mae


def scores(errors):
    return {"mae_m": float(np.mean(np.abs(errors))),
            "rmse_m": float(np.sqrt(np.mean(np.square(errors))))}


def conformal_radius(errors, confidence=0.9):
    """Finite-sample split-conformal radius for symmetric intervals."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be strictly between zero and one")
    residuals = np.abs(np.asarray(errors))
    if not residuals.size or not np.all(np.isfinite(residuals)):
        raise ValueError("calibration errors must be finite and non-empty")
    rank = min(residuals.size, math.ceil((residuals.size + 1) * confidence))
    return float(np.partition(residuals, rank - 1)[rank - 1])


def interval_scores(errors, radius):
    absolute_errors = np.abs(errors)
    return {
        "coverage": float(np.mean(absolute_errors <= radius)),
        "mean_width_m": 2.0 * radius,
    }


def calibration_curve(
    calibration_errors,
    test_errors,
    confidences=(0.5, 0.8, 0.9, 0.95),
):
    """Evaluate conformal coverage and width at several confidence levels."""
    points = []
    for confidence in confidences:
        radius = conformal_radius(calibration_errors, confidence)
        points.append({
            "target_coverage": confidence,
            "radius_m": radius,
            **interval_scores(test_errors, radius),
        })
    return points


def plot_example(surface, examples, estimate, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.ticker import MaxNLocator

    idw = examples.sparse.copy()
    idw[examples.coords] = examples.baseline
    cnn = examples.sparse.copy()
    cnn[examples.coords] = estimate
    fig, axes = plt.subplots(1, 4, figsize=(9.0, 4.7), layout="constrained")
    norm = Normalize(*np.nanpercentile(surface, [1, 99]))
    cmap = plt.get_cmap("viridis").with_extremes(bad="#eeeeee")
    extent = (0, surface.shape[1] * CELL_M, 0, surface.shape[0] * CELL_M)
    panels = [
        ("Measured surface", surface), ("40% visible", examples.sparse),
        ("Interpolation", idw), ("Residual CNN", cnn),
    ]
    for i, (ax, (label, raster)) in enumerate(zip(axes, panels)):
        im = ax.imshow(raster, origin="lower", extent=extent, interpolation="nearest",
                       cmap=cmap, norm=norm)
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("East (m)")
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.tick_params(labelleft=i == 0)
    axes[0].set_ylabel("North (m)")
    fig.colorbar(im, ax=axes, shrink=0.76, label="Surface elevation (m)")
    fig.savefig(path, dpi=145)
    plt.close(fig)


def plot_calibration(curve, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nominal = [point["target_coverage"] for point in curve]
    observed = [point["coverage"] for point in curve]
    widths = [point["mean_width_m"] for point in curve]

    fig, coverage_axis = plt.subplots(figsize=(6.3, 4.2), layout="constrained")
    coverage_axis.plot([0, 1], [0, 1], "--", color="0.55", label="Ideal")
    coverage_axis.plot(
        nominal, observed, "o-", color="#4c78a8", label="Observed coverage"
    )
    coverage_axis.set(
        xlabel="Nominal coverage",
        ylabel="Observed coverage",
        xlim=(0.45, 1.0),
        ylim=(0.45, 1.0),
    )
    coverage_axis.grid(alpha=0.25)
    coverage_axis.legend(loc="upper left")

    width_axis = coverage_axis.twinx()
    width_axis.plot(nominal, widths, "s:", color="#e45756", label="Interval width")
    width_axis.set_ylabel("Mean interval width (m)", color="#e45756")
    width_axis.tick_params(axis="y", labelcolor="#e45756")
    fig.savefig(path, dpi=145)
    plt.close(fig)


def run(data, output, epochs, seed):
    xyz = read_autzen(data)
    surface = rasterize(xyz)
    training, validation, calibration, test = spatial_split(surface)
    model, best_epoch, best_mae = train(training, validation, epochs, seed)
    output.mkdir(parents=True, exist_ok=True)
    calibration_examples = make_examples(
        calibration, observation_mask(calibration, seed + 150_000)
    )
    calibration_estimate = (
        calibration_examples.baseline + model.predict(calibration_examples.patches)
    )
    confidence = 0.9
    calibration_errors = calibration_estimate - calibration_examples.target
    radius = conformal_radius(calibration_errors, confidence)
    masks = []
    idw_errors, cnn_errors = [], []
    for i in range(3):
        mask_seed = seed + 200_000 + i
        examples = make_examples(test, observation_mask(test, mask_seed))
        estimate = examples.baseline + model.predict(examples.patches)
        idw_errors.append(examples.baseline - examples.target)
        cnn_errors.append(estimate - examples.target)
        masks.append({"seed": mask_seed, "hidden_cells": len(estimate),
                      "idw": scores(idw_errors[-1]), "cnn": scores(cnn_errors[-1]),
                      "cnn_interval": interval_scores(cnn_errors[-1], radius)})
        if i == 0:
            plot_example(test, examples, estimate, output / "reconstruction.png")
    combined_cnn_errors = np.concatenate(cnn_errors)
    curve = calibration_curve(calibration_errors, combined_cnn_errors)
    plot_calibration(curve, output / "calibration.png")
    metrics = {
        "seed": seed, "epochs": epochs, "selected_epoch": best_epoch,
        "validation_cnn_mae_m": best_mae, "points": len(xyz), "cell_m": CELL_M,
        "visible_fraction": 0.4,
        "measured_cells": {name: int(np.isfinite(strip).sum()) for name, strip in
                           zip(("train", "validation", "calibration", "test"),
                               (training, validation, calibration, test))},
        "conformal_interval": {
            "target_coverage": confidence,
            "calibration_hidden_cells": len(calibration_estimate),
            "radius_m": radius,
            "mean_width_m": 2.0 * radius,
        },
        "calibration_curve": curve,
        "test_masks": masks, "test": {"idw": scores(np.concatenate(idw_errors)),
                                      "cnn": scores(np.concatenate(cnn_errors)),
                                      "cnn_interval": interval_scores(
                                          combined_cnn_errors, radius
                                      )},
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/autzen_trim.las")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    with threadpool_limits(limits=1, user_api="blas"):
        metrics = run(args.data, args.output, args.epochs, args.seed)
    print(f"Validation selected epoch {metrics['selected_epoch']} of {args.epochs}.")
    for method, result in metrics["test"].items():
        if "mae_m" in result:
            print(f"{method.upper():>3}   MAE {result['mae_m']:.3f} m   RMSE {result['rmse_m']:.3f} m")
    interval = metrics["test"]["cnn_interval"]
    print(
        f"90% interval   coverage {interval['coverage']:.1%}   "
        f"mean width {interval['mean_width_m']:.3f} m"
    )


if __name__ == "__main__":
    main()
