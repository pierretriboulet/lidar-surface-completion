"""Run a predeclared multi-seed ablation matrix with matched evaluation masks."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

VARIANTS={
    "hybrid":[],
    "dense":["--architecture","dense"],
    "no_gradient":["--geometry","0"],
    "no_distance":["--no-distance"],
    "no_uncertainty":["--no-uncertainty"],
}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",required=True)
    p.add_argument("--output",type=Path,default=Path("runs/ablations"))
    p.add_argument("--seeds",type=int,nargs="+",default=[17,31,43])
    p.add_argument("--variants",nargs="+",choices=list(VARIANTS),default=list(VARIANTS))
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--tile",type=int,default=128)
    p.add_argument("--width",type=int,default=16)
    p.add_argument("--patterns",nargs="+",default=["random","holes"])
    p.add_argument("--keeps",type=float,nargs="+",default=[0.1,0.4])
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--device",default="cpu")
    p.add_argument("--learning-rate",type=float,default=1e-3)
    p.add_argument("--masks-per-tile",type=int,default=1)
    p.add_argument("--augment",action="store_true")
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    plan=[]
    for seed in args.seeds:
        for variant in args.variants:
            dest=args.output/f"{variant}-{seed}"
            cmd=[sys.executable,"-m","geocomplete.run","--manifest",args.manifest,
                 "--output",str(dest),"--seed",str(seed),"--epochs",str(args.epochs),
                 "--tile",str(args.tile),"--width",str(args.width),"--repeats",str(args.repeats),
                 "--learning-rate",str(args.learning_rate),"--masks-per-tile",str(args.masks_per_tile),
                 "--patterns",*args.patterns,"--keeps",*map(str,args.keeps),"--kriging",
                 "--device",args.device]+VARIANTS[variant]
            if args.augment:
                cmd.append("--augment")
            plan.append(dict(seed=seed,variant=variant,output=str(dest),command=cmd))
    plan_path=args.output/"plan.json"
    if args.resume and plan_path.exists() and json.loads(plan_path.read_text())!=plan:
        p.error("resume plan differs from saved plan")
    plan_path.write_text(json.dumps(plan,indent=2))
    for job in plan:
        if args.resume and (Path(job["output"])/"report.json").exists():
            continue
        print("Running",job["variant"],job["seed"],flush=True)
        subprocess.run(job["command"],check=True)

if __name__=="__main__":
    main()
