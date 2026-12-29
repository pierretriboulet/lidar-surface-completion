"""Compare paired errors from robustness.py without retraining or dependencies."""

import argparse
import json
from pathlib import Path
from statistics import median
from math import isfinite

DEFAULT = Path(__file__).resolve().parent / "results" / "robustness.json"
METRICS = ("mae_m", "rmse_m", "p95_abs_m")


def compare(data):
    """Return one row per mask. Positive differences favour the CNN."""
    seeds = data["seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct mask seeds")
    budget = None
    for pattern in ("random", "bands", "blocks"):
        masks = data[pattern]["masks"]
        if sorted(m["seed"] for m in masks) != sorted(seeds):
            raise ValueError(f"{pattern}: missing or duplicate mask")
        rows = []
        for mask in masks:
            count = mask["hidden_cells"]
            if budget is None:
                budget = count
            if type(count) is not int or count <= 0 or count != budget:
                raise ValueError(f"{pattern}: inconsistent hidden cell count")
            row = {"seed": mask["seed"]}
            for key in METRICS:
                a, b = mask["idw"][key], mask["cnn"][key]
                if not all(isfinite(x) and x >= 0 for x in (a, b)):
                    raise ValueError(f"{pattern}: invalid {key}")
                row[key] = a - b
            rows.append(row)
        yield pattern, rows


def report(data):
    lines = [
        "# Paired mask results",
        "",
        "Each win means the CNN has lower error than IDW on the same mask. "
        "Ties count as zero wins. P95 is the 95th percentile of absolute error.",
        "",
        "| Pattern | Masks | MAE wins | RMSE wins | P95 wins | Median MAE gain (cm) | Median P95 gain (cm) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    cases = []
    for pattern, rows in compare(data):
        wins = [sum(r[key] > 0 for r in rows) for key in METRICS]
        mae, p95 = (100 * median(r[k] for r in rows) for k in ("mae_m", "p95_abs_m"))
        lines.append(f"| {pattern} | {len(rows)} | {wins[0]} | {wins[1]} | {wins[2]} "
                     f"| {mae:+.2f} | {p95:+.2f} |")
        for r in rows:
            if r["mae_m"] > 0 and r["p95_abs_m"] < 0:
                cases.append(f'| {pattern} | {r["seed"]} | {100*r["mae_m"]:.2f} '
                             f'| {-100*r["p95_abs_m"]:.2f} |')
    lines.extend([
        "",
        "Gains are IDW minus CNN, calculated per mask before taking the median. "
        "The pooled P95 in robustness.json uses all cell errors together. "
        "Masks overlap on one site, so wins describe sensitivity to mask choice.",
        "",
        f"## Lower MAE but higher P95 ({len(cases)} masks)",
        "",
    ])
    if cases:
        lines.extend(["| Pattern | Seed | MAE decrease (cm) | P95 increase (cm) |",
                      "| --- | ---: | ---: | ---: |", *cases])
    else:
        lines.append("No such masks.")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=DEFAULT)
    args = parser.parse_args()
    print(report(json.loads(args.input.read_text(encoding="utf-8"))), end="")
