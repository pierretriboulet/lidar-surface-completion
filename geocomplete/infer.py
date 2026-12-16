"""Complete a sparse DSM using overlapping tiles and confidence diagnostics."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .data import features
from .model import GeoUNet
from .masked_model import HybridUNet

def starts(n,tile,stride):
    if n<=tile:
        return [0]
    return sorted(set(list(range(0,n-tile+1,stride))+[n-tile]))

def taper(h,w):
    # Nonzero Hann weights keep outer image boundaries covered.
    y=np.maximum(np.hanning(h),.05)
    x=np.maximum(np.hanning(w),.05)
    return y[:,None]*x[None,:]

@torch.no_grad()
def complete(model,sparse,tile=64,overlap=16,device="cpu",uncertainty=True,base_method="idw",use_distance=True):
    """Blend local tile means; combine second moments, not raw variances.

    Cells in tiles with no observations remain unsupported unless another
    overlapping tile supplies a prediction. Never invent heights there.
    """
    if sparse.ndim!=2 or min(sparse.shape)<4 or tile<4 or not 0<=overlap<tile:
        raise ValueError("invalid input shape or tile geometry")
    shape=sparse.shape
    observed=np.isfinite(sparse)
    sums=np.zeros(shape,dtype=np.float64)
    moments=np.zeros_like(sums)
    weights=np.zeros_like(sums)
    model.eval()
    for y in starts(shape[0],tile,tile-overlap):
        for x in starts(shape[1],tile,tile-overlap):
            sl=np.s_[y:y+tile,x:x+tile]
            z=sparse[sl]
            o=np.isfinite(z)
            if not o.any():
                continue
            inp,_,_,center,_=features(z,o,base_method)
            if not use_distance:
                inp[2]=0.0
            t=torch.as_tensor(inp,device=device)[None]
            mu,log_sigma=model(t)
            p=mu[0,0].cpu().numpy()*10+center
            s=log_sigma[0,0].exp().cpu().numpy()*10
            a=taper(*z.shape)
            sums[sl]+=a*p
            if uncertainty:
                moments[sl]+=a*(s.astype(float)**2+p.astype(float)**2)
            weights[sl]+=a
    supported=weights>0
    mean=np.full(shape,np.nan,dtype=float)
    sigma=np.full_like(mean,np.nan)
    mean[supported]=sums[supported]/weights[supported]
    if uncertainty:
        sigma[supported]=np.sqrt(np.maximum(0,moments[supported]/weights[supported]-mean[supported]**2))
    mean[observed]=sparse[observed]
    sigma[observed]=0 if uncertainty else np.nan
    return mean,sigma,supported

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sparse",type=Path,help="2 m DSM NPY, NaN where unobserved")
    p.add_argument("run",type=Path,help="directory with report.json and best.pt")
    p.add_argument("--output",type=Path,default=Path("runs/inference.npz"))
    p.add_argument("--tile",type=int)
    p.add_argument("--overlap",type=int,default=16)
    p.add_argument("--device",default="cpu")
    args=p.parse_args()
    report=json.loads((args.run/"report.json").read_text())
    c=report["config"]
    arch=HybridUNet if c.get("architecture","dense")=="hybrid" else GeoUNet
    uncertainty=not c["no_uncertainty"]
    model=arch(width=c["width"],residual=not c["direct"],uncertainty=uncertainty).to(args.device)
    model.load_state_dict(torch.load(args.run/"best.pt",map_location=args.device,weights_only=True))
    sparse=np.load(args.sparse,allow_pickle=False)
    mean,sigma,supported=complete(model,sparse,args.tile or c["tile"],args.overlap,args.device,uncertainty,
                                 c.get("base_method","idw"),not c.get("no_distance",False))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output,observed=np.isfinite(sparse),sparse=sparse,prediction=mean,
                        sigma=sigma,supported=supported)
    # Calibration learned on disjoint validation masks may not transfer to
    # overlapping inference tiles; export raw sigma rather than calibrated claims.
    print("Supported fraction:",supported.mean())

if __name__=="__main__":
    main()
