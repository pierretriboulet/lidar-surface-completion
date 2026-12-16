"""Train and evaluate a PyTorch residual CNN on a spatially held-out LiDAR strip."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from model import ResidualCNN
from terrain import CELL_M, make_examples, observation_mask, rasterize, read_autzen, spatial_split


ROOT = Path(__file__).resolve().parent


def resolve_device(requested="auto"):
    """Select CUDA, Apple MPS, or CPU without requiring a shared server."""
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no CUDA device is available.")
    if device.type == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise RuntimeError("MPS was requested but is not available on this machine.")
    return device


def examples_to_tensors(examples):
    """Convert channels-last NumPy patches to PyTorch NCHW tensors."""
    patches = np.moveaxis(examples.patches, -1, 1).copy()
    residuals = (examples.target - examples.baseline).astype(np.float32)
    return torch.from_numpy(patches), torch.from_numpy(residuals)


def predict(model, patches, device, batch_size=1024):
    """Predict altitude corrections in batches and return a NumPy array."""
    x = torch.from_numpy(np.moveaxis(patches, -1, 1).copy())
    predictions = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = x[start:start + batch_size].to(device)
            predictions.append(model(batch).cpu().numpy())
    return np.concatenate(predictions)


def train(training, validation, epochs, seed, device, batch_size=128, learning_rate=1e-3):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = ResidualCNN().to(device)
    valid = make_examples(validation, observation_mask(validation, seed + 100_000))
    baseline_mae = float(np.mean(np.abs(valid.target - valid.baseline)))
    best_mae = baseline_mae
    best_epoch = 0
    best_state = {key: value.detach().cpu().clone()
                  for key, value in model.state_dict().items()}

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    for epoch in range(1, epochs + 1):
        examples = make_examples(training, observation_mask(training, rng))
        train_x, train_y = examples_to_tensors(examples)
        generator = torch.Generator()
        generator.manual_seed(seed + epoch)
        loader = DataLoader(
            TensorDataset(train_x, train_y),
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
            num_workers=0,
        )

        model.train()
        for patches, residuals in loader:
            patches = patches.to(device)
            residuals = residuals.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(patches)
            loss = F.smooth_l1_loss(prediction, residuals)
            loss.backward()
            optimizer.step()

        validation_residual = predict(model, valid.patches, device)
        validation_mae = float(np.mean(np.abs(
            valid.baseline + validation_residual - valid.target
        )))
        if validation_mae < best_mae:
            best_epoch = epoch
            best_mae = validation_mae
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.to(device)
    return model, best_epoch, best_mae


def scores(errors):
    return {
        "mae_m": float(np.mean(np.abs(errors))),
        "rmse_m": float(np.sqrt(np.mean(np.square(errors)))),
    }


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
        ("Interpolation", idw), ("PyTorch CNN", cnn),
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


def run(data, output, epochs, seed, device="auto", batch_size=128, learning_rate=1e-3):
    device = resolve_device(device)
    xyz = read_autzen(data)
    surface = rasterize(xyz)
    training, validation, test = spatial_split(surface)
    model, best_epoch, best_mae = train(
        training, validation, epochs, seed, device, batch_size, learning_rate
    )
    output.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "architecture": "ResidualCNN(width=32, hidden=16, patch_size=5)",
        "selected_epoch": best_epoch,
        "seed": seed,
    }
    torch.save(checkpoint, output / "model.pt")

    masks = []
    idw_errors, cnn_errors = [], []
    for i in range(3):
        mask_seed = seed + 200_000 + i
        examples = make_examples(test, observation_mask(test, mask_seed))
        correction = predict(model, examples.patches, device)
        estimate = examples.baseline + correction
        idw_errors.append(examples.baseline - examples.target)
        cnn_errors.append(estimate - examples.target)
        masks.append({
            "seed": mask_seed,
            "hidden_cells": len(estimate),
            "idw": scores(idw_errors[-1]),
            "cnn": scores(cnn_errors[-1]),
        })
        if i == 0:
            plot_example(test, examples, estimate, output / "reconstruction.png")

    metrics = {
        "framework": f"PyTorch {torch.__version__}",
        "device": str(device),
        "architecture": "2x Conv2d(3x3) + MLP residual head",
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "selected_epoch": best_epoch,
        "validation_cnn_mae_m": best_mae,
        "points": len(xyz),
        "cell_m": CELL_M,
        "visible_fraction": 0.4,
        "measured_cells": {
            name: int(np.isfinite(strip).sum())
            for name, strip in zip(
                ("train", "validation", "test"), (training, validation, test)
            )
        },
        "test_masks": masks,
        "test": {
            "idw": scores(np.concatenate(idw_errors)),
            "cnn": scores(np.concatenate(cnn_errors)),
        },
    }
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/autzen_trim.las")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")

    device = resolve_device(args.device)
    print(f"Training on {device} with PyTorch {torch.__version__}.")
    metrics = run(
        args.data, args.output, args.epochs, args.seed, device,
        args.batch_size, args.learning_rate
    )
    print(f"Validation selected epoch {metrics['selected_epoch']} of {args.epochs}.")
    for method, result in metrics["test"].items():
        print(f"{method.upper():>3}   MAE {result['mae_m']:.3f} m   RMSE {result['rmse_m']:.3f} m")


if __name__ == "__main__":
    main()
