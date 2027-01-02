"""Independent synthetic terrains for software verification, NOT research evidence."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter

def terrain(seed,size,kind):
    rng=np.random.default_rng(seed)
    y,x=np.mgrid[:size,:size]/size
    z=10+12*x-5*y+2*np.sin(9*x+3*y)+rng.normal(0,.1,(size,size))
    if kind=="urban":
        for _ in range(10):
            a,b=rng.integers(0,size-8,2)
            h,w=rng.integers(4,12,2)
            z[a:a+h,b:b+w]+=rng.uniform(3,14)
    elif kind=="hills":
        for _ in range(5):
            a,b=rng.uniform(0,1,2)
            z+=rng.uniform(5,25)*np.exp(-((x-a)**2+(y-b)**2)/rng.uniform(.01,.08))
    elif kind=="forest":
        z+=7*np.maximum(gaussian_filter(rng.normal(size=z.shape),1)*3,0)
    else:
        raise ValueError(kind)
    z[rng.random(z.shape)<.03]=np.nan
    return z.astype(np.float32)

def generate(root,size=64,seed=17):
    if size<16:
        raise ValueError("minimum 16")
    root.mkdir(parents=True,exist_ok=True)
    records=[]
    for i,split in enumerate(("train","val","test")):
        for j,kind in enumerate(("urban","hills","forest")):
            name=f"synthetic-{split}-{kind}"
            path=name+".npy"
            np.save(root/path,terrain(seed+100*i+j,size,kind))
            records.append(dict(site=name,region=name,split=split,path=path,cell_m=2,synthetic=True))
    manifest=root/"manifest.json"
    manifest.write_text(json.dumps(records,indent=2))
    return manifest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("data/synthetic"))
    p.add_argument("--size",type=int,default=64)
    p.add_argument("--seed",type=int,default=17)
    args=p.parse_args()
    print(generate(args.output,args.size,args.seed))

if __name__=="__main__":
    main()
