"""Fit a residual expert and then learn global and local convex blends."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from geocomplete.data import classical, features, load_sites, mask_surface, tile_sites
from geocomplete.masked_model import HybridUNet
from terrain import read_autzen, rasterize, spatial_split

PATTERNS = ("random", "holes", "stripes")
METHODS = ("idw", "rbf", "unet", "global", "local")


def splits(manifest):
    if manifest is None:
        west, middle, _ = spatial_split(rasterize(read_autzen(Path("data/autzen_trim.las"))))
        cut = west.shape[1] * 2 // 3
        return ([("west", west[:, :cut])], [("gate", west[:, cut:])],
                [("centre", middle)], {"centre": "centre"})
    sites = load_sites(manifest)
    regions = {r["site"]: r.get("region", r["site"])
               for r in json.loads(manifest.read_text())}
    groups = sorted({regions[s] for s, _ in sites["train"]})
    if len(groups) < 2:
        raise ValueError("Need distinct training regions for the expert and gate")
    held = set(groups[-max(1, len(groups)//3):])
    expert = [(s, z) for s, z in sites["train"] if regions[s] not in held]
    gate = [(s, z) for s, z in sites["train"] if regions[s] in held]
    return expert, gate, sites["val"], regions


def example(z, pattern, seed, device):
    observed = mask_surface(z, .4, pattern, seed)
    x, y, valid, center, _ = features(z, observed, "idw")
    rbf = classical(np.where(observed, z, 0.), observed, "rbf")
    def tensor(a):
        return torch.as_tensor(a, device=device)[None]
    return tensor(x), tensor(y), tensor(valid & ~observed), tensor(
        ((rbf-center)/10).astype(np.float32))


def cases(sites, offset, repeats, device):
    for i, (name, z) in enumerate(tile_sites(sites, 96)):
        for j, pattern in enumerate(PATTERNS):
            for r in range(repeats):
                seed = offset + 100*i + 10*j + r
                yield name, pattern, seed, example(z, pattern, seed, device)


@torch.no_grad()
def inputs(model, case):
    x, y, hidden, rbf = case
    p = torch.cat([x[:, :1], rbf[:, None], model(x)[0]], dim=1)
    # Disagreement, distance, visibility and elevation relative to observed median.
    u = torch.cat([x, p[:, 1:] - p[:, :1]], dim=1)
    return u, p, y, hidden


def blend(p, logits):
    return (p * logits.softmax(1)).sum(1)


def fit(train, calibration, seed, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = HybridUNet(width=16, residual=True, uncertainty=False).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    bank = [case for *_, case in cases(train, 100000, 2, device)]
    for _ in range(8):
        for i in rng.permutation(len(bank)):
            x, y, hidden, _ = bank[i]
            loss = (model(x)[0][:, 0] - y)[hidden].abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval().requires_grad_(False)
    print("Frozen expert. Fitting mixtures.", flush=True)
    bank = [inputs(model, case) for *_, case in cases(calibration, 200000, 3, device)]
    gate = nn.Sequential(nn.Conv2d(5, 16, 3, padding=1), nn.SiLU(),
                         nn.Conv2d(16, 3, 1)).to(device)
    nn.init.zeros_(gate[-1].weight)
    nn.init.zeros_(gate[-1].bias)
    fixed = nn.Parameter(torch.zeros(1, 3, 1, 1, device=device))
    opt = torch.optim.Adam([{"params": gate.parameters(), "lr": .005},
                            {"params": [fixed], "lr": .05}])
    for _ in range(20):
        for i in rng.permutation(len(bank)):
            u, p, y, h = bank[i]
            loss = sum((blend(p, logits) - y)[h].abs().mean()
                       for logits in (fixed, gate(u)))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model, gate.eval(), fixed.detach()


@torch.no_grad()
def evaluate(models, validation, regions, device):
    model, gate, fixed = models
    rows = []
    for tile, pattern, seed, case in cases(validation, 300000, 3, device):
        u, p, y, h = inputs(model, case)
        logits = gate(u)
        preds = [*p.unbind(1), blend(p, fixed), blend(p, logits)]
        errors = ((torch.stack(preds) - y)[:, h].abs()*10).cpu().numpy()
        rows.append(dict(tile=tile, region=regions[tile.rsplit(":", 2)[0]],
                         pattern=pattern, mask_seed=seed, n=errors.shape[1],
                         mean_weights=logits.softmax(1)[0, :, h[0]].mean(1).tolist(),
                         mae_m=dict(zip(METHODS, errors.mean(1).tolist())),
                         p95_m=dict(zip(METHODS, np.quantile(errors, .95, axis=1).tolist()))))
    return rows


def summary(rows):
    result = {}
    for pattern in PATTERNS:
        means = []
        for region in sorted({r["region"] for r in rows}):
            group = [r for r in rows if r["region"] == region and r["pattern"] == pattern]
            means.append(np.average([[r["mae_m"][m] for m in METHODS] for r in group],
                                    axis=0, weights=[r["n"] for r in group]))
        result[pattern] = dict(zip(METHODS, np.mean(means, axis=0).tolist()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    train, calibration, val, regions = splits(args.manifest)
    groups = {k: [name for name, _ in sites] for k, sites in
              zip(("expert", "gate", "validation"), (train, calibration, val))}
    print(groups, flush=True)
    models = fit(train, calibration, args.seed, args.device)
    rows = evaluate(models, val, regions, args.device)
    report = dict(seed=args.seed, torch_version=str(torch.__version__), sites=groups,
                  global_weights=models[2].softmax(1).flatten().tolist(),
                  validation_mae_m=summary(rows), rows=rows)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    tmp.replace(args.output)
    print(json.dumps(report["validation_mae_m"], indent=2))


if __name__ == "__main__":
    main()
