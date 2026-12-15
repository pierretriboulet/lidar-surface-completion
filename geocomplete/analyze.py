"""Aggregate matched results without pseudoreplication of individual cells."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

def load_report(path):
    report=json.loads(Path(path).read_text())
    config=report["config"]
    mapping=report.get('site_regions',{})
    if not mapping and config.get("manifest"):
        manifest=json.loads(Path(config["manifest"]).read_text())
        mapping={x["site"]:x.get("region",x["site"]) for x in manifest}
    return report,mapping

def region_for(tile,mapping):
    site=tile.rsplit(":",2)[0]
    return mapping.get(site,site)

def aggregate(rows,mapping):
    groups=defaultdict(list)
    for row in rows:
        key=(region_for(row["tile"],mapping),row["method"],row["pattern"],row["keep"])
        groups[key].append(row)
    result=[]
    for (region,method,pattern,keep),rs in sorted(groups.items()):
        n=sum(r["n"] for r in rs)
        result.append(dict(region=region,method=method,pattern=pattern,keep=keep,n=n,
                           mae_m=sum(r["mae_m"]*r["n"] for r in rs)/n,
                           rmse_m=np.sqrt(sum(r["rmse_m"]**2*r["n"] for r in rs)/n)))
    return result

def paired_bootstrap(regions,baseline="idw",candidate="geounet",reps=5000,seed=17):
    """Equal-region weighting. Resample independent geographic regions only."""
    matched=defaultdict(dict)
    for r in regions:
        matched[(r["pattern"],r["keep"],r["region"])][r["method"]]=r["mae_m"]
    grouped=defaultdict(list)
    for (pattern,keep,region),methods in matched.items():
        if baseline in methods and candidate in methods:
            grouped[(pattern,keep)].append(methods[baseline]-methods[candidate])
    rng=np.random.default_rng(seed)
    result=[]
    for (pattern,keep),delta in sorted(grouped.items()):
        d=np.asarray(delta)
        ci=None
        if len(d)>=3:
            means=rng.choice(d,size=(reps,len(d)),replace=True).mean(axis=1)
            ci=[float(v) for v in np.quantile(means,[.025,.975])]
        result.append(dict(pattern=pattern,keep=keep,regions=len(d),mean_improvement_m=float(d.mean()),
                           bootstrap_95=ci,baseline=baseline,candidate=candidate))
    return result

def plot_regions(rows,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods=sorted({r["method"] for r in rows})
    patterns=sorted({r["pattern"] for r in rows})
    fig,axes=plt.subplots(1,len(patterns),figsize=(4*len(patterns),4),squeeze=False,layout="constrained")
    for ax,pattern in zip(axes[0],patterns):
        for method in methods:
            rs=[r for r in rows if r["pattern"]==pattern and r["method"]==method]
            keeps=sorted({r["keep"] for r in rs})
            means=[np.mean([r["mae_m"] for r in rs if r["keep"]==k]) for k in keeps]
            ax.plot(keeps,means,marker="o",label=method)
        ax.set(title=pattern,xlabel="Observed fraction",ylabel="Equal-region MAE (m)")
        ax.grid(alpha=.2)
    axes[0,-1].legend(fontsize=8)
    fig.savefig(out,dpi=160)
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--output",type=Path,default=Path("runs/analysis"))
    args=p.parse_args()
    report,mapping=load_report(args.report)
    rows=aggregate(report["results"],mapping)
    stats=paired_bootstrap(rows)
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/"regions.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (args.output/"paired.json").write_text(json.dumps(stats,indent=2))
    plot_regions(rows,args.output/"robustness.png")
    print("Independent region count:",len({r["region"] for r in rows}))
    print("Bootstrap suppressed when fewer than three regions; small-n intervals remain exploratory.")

if __name__=="__main__":
    main()
