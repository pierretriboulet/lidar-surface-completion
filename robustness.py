"""Evaluate one frozen Autzen CNN under three equal-budget sampling patterns."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from experiment import ROOT, scores, train
from terrain import CELL_M, make_examples, observation_mask, rasterize, read_autzen, spatial_split

PATTERNS = ("random", "bands", "blocks")


def mask(surface, seed, pattern):
    """Shuffle groups of measured cells, sampling only the last group partially."""
    random_mask = observation_mask(surface, seed)
    if pattern == "random":
        return random_mask
    if pattern not in PATTERNS:
        raise ValueError(f"Unknown sampling pattern: {pattern}")
    rng = np.random.default_rng(seed)
    cells = np.argwhere(np.isfinite(surface))
    size = np.array([4, 1] if pattern == "bands" else [6, 6])
    groups = (cells + rng.integers(size)) // size
    if pattern == "bands":
        groups = groups[:, :1]
    labels, index = np.unique(groups, axis=0, return_inverse=True)
    priority = rng.permutation(len(labels))[index]
    order = np.lexsort((rng.random(len(cells)), priority))
    selected = cells[order[:random_mask.sum()]]
    observed = np.zeros(surface.shape, dtype=bool)
    observed[tuple(selected.T)] = True
    return observed


def summarize(idw, cnn, distances):
    def metrics(errors):
        return {**scores(errors), "p95_abs_m": float(np.percentile(np.abs(errors), 95))}

    return {
        "hidden_cells": len(idw),
        "mean_nearest_m": float(np.mean(distances)),
        "idw": metrics(idw),
        "cnn": metrics(cnn),
        "mae_reduction_pct": float(100 * (1 - np.abs(cnn).mean() / np.abs(idw).mean()))
        if np.any(idw) else None,
    }


def evaluate(model, test, pattern, seeds):
    rows, records = [], []
    for seed in seeds:
        observed = mask(test, seed, pattern)
        ex = make_examples(test, observed)
        distances = cKDTree(np.argwhere(observed)).query(np.column_stack(ex.coords))[0] * CELL_M
        idw = ex.baseline - ex.target
        cnn = idw + model.predict(ex.patches)
        rows.append({"seed": seed, **summarize(idw, cnn, distances)})
        records.append((idw, cnn, distances))
    pooled = summarize(*(np.concatenate(column) for column in zip(*records)))
    wins = sum(r["cnn"]["mae_m"] < r["idw"]["mae_m"] for r in rows)
    return {"pooled": pooled, "cnn_mae_wins": wins, "masks": rows}


def plot(test, results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    fig, axes = plt.subplots(1, 4, figsize=(10, 4), width_ratios=[1, 1, 1, 3.5],
                             layout="constrained")
    colors = ["#eef2f4", "#aec6d6", "#103956"]
    for ax, pattern in zip(axes, PATTERNS):
        observed = mask(test, results["seeds"][0], pattern)
        grid = np.where(observed, 2, np.isfinite(test).astype(int))
        ax.imshow(grid, origin="lower", cmap=ListedColormap(colors), interpolation="nearest")
        ax.set_title(pattern.title())
        ax.axis("off")
    ax = axes[-1]
    y = np.arange(len(PATTERNS))
    for method, offset, color in [("idw", -.18, colors[2]), ("cnn", .18, "#008573")]:
        values = [results[p]["pooled"][method]["mae_m"] for p in PATTERNS]
        bars = ax.barh(y + offset, values, height=.32, color=color, label=method.upper())
        ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.set_yticks(y, [p.title() for p in PATTERNS])
    ax.invert_yaxis()
    ax.margins(x=.23)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel("Mean absolute error (m)")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncols=2, frameon=False)
    fig.supxlabel("Dark blue = observed     /     Light blue = hidden     /     Grey = no return",
                  fontsize=10)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/autzen_trim.las")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    training, validation, test = spatial_split(rasterize(read_autzen(args.data)))
    seeds = list(range(200017, 200037))
    with threadpool_limits(limits=1, user_api="blas"):
        model, epoch, _ = train(training, validation, epochs=24, seed=17)
        results = {"training_seed": 17, "selected_epoch": epoch, "seeds": seeds}
        for pattern in PATTERNS:
            results[pattern] = evaluate(model, test, pattern, seeds)
            print(pattern, results[pattern]["cnn_mae_wins"], results[pattern]["pooled"])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "robustness.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot(test, results, args.output / "robustness.png")


if __name__ == "__main__":
    main()
