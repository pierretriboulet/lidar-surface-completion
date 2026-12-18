"""Train on disjoint tiles and evaluate matched masks on held-out sites."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .data import load_sites, tile_sites, mask_surface, features, classical, PATTERNS
from .model import GeoUNet, objective
from .masked_model import HybridUNet
from .baselines import PatchBaseline, kriging
from .calibration import fit_scale, empirical_multiplier, diagnostics
from threadpoolctl import threadpool_limits
from .training_state import atomic_save, run_signature, capture_state, restore_state, atomic_json

def sample(z, keep, pattern, seed, device, use_distance=True, base_method='idw'):
    observed = mask_surface(z,keep,pattern,seed)
    x,y,v,center,base = features(z,observed,base_method)
    if not use_distance:
        x[2] = 0.0
    def tensor(a):
        return torch.as_tensor(a,device=device)[None,None]
    return torch.as_tensor(x,device=device)[None],tensor(y),tensor(v),tensor(observed),center,base,observed

@torch.no_grad()
def predict(model,z,keep,pattern,seed,device,use_distance=True,base_method='idw'):
    x,y,v,o,center,base,observed=sample(z,keep,pattern,seed,device,use_distance,base_method)
    mu,s=model(x)
    p=mu[0,0].cpu().numpy()*10+center
    p[observed]=z[observed]
    return p, s[0,0].exp().cpu().numpy()*10,observed

def augment(x,y,v,o,rng):
    """Apply a shared random dihedral transform to a training tile."""
    k=int(rng.integers(4))
    if k:
        x,y,v,o=[torch.rot90(t,k,(-2,-1)) for t in (x,y,v,o)]
    if rng.random()<0.5:
        x,y,v,o=[torch.flip(t,(-1,)) for t in (x,y,v,o)]
    if rng.random()<0.5:
        x,y,v,o=[torch.flip(t,(-2,)) for t in (x,y,v,o)]
    return x,y,v,o

def metrics(z,p,observed,sigma=None):
    hidden=np.isfinite(z)&~observed
    e=(p-z)[hidden].astype(float)
    absolute=np.abs(e)
    rmse=float(np.sqrt(np.mean(e**2)))
    result=dict(n=len(e),mae_m=float(absolute.mean()),rmse_m=rmse,
                bias_m=float(e.mean()),median_ae_m=float(np.median(absolute)),
                p95_ae_m=float(np.quantile(absolute,0.95)),
                nrmse=float(rmse/max(float(np.std(z[hidden])),1e-6)))
    gradients=[]
    for axis in (0,1):
        a,b=[slice(None)]*2,[slice(None)]*2
        a[axis],b[axis]=slice(1,None),slice(None,-1)
        a,b=tuple(a),tuple(b)
        pairs=np.isfinite(z[a])&np.isfinite(z[b])&(hidden[a]|hidden[b])
        if pairs.any():
            gradients.extend(np.abs((p[a]-p[b])-(z[a]-z[b]))[pairs]/2)
    result["slope_mae"]=float(np.mean(gradients)) if gradients else None
    result["gradient_mae_m_per_m"]=result["slope_mae"]
    if sigma is not None:
        s=np.maximum(sigma[hidden],1e-6)
        result["coverage_90"]=float(np.mean(np.abs(e)<=1.644854*s))
        result["mean_sigma_m"]=float(np.mean(s))
        result["gaussian_nll"]=float(np.mean(np.log(s)+0.5*(e/s)**2+0.5*np.log(2*np.pi)))
    return result

def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng=np.random.default_rng(args.seed)
    device=torch.device(args.device)
    sites=load_sites(args.manifest,Path(args.autzen))
    splits={k:tile_sites(v,args.tile) for k,v in sites.items()}
    network=HybridUNet if args.architecture=='hybrid' else GeoUNet
    model=network(width=args.width,residual=not args.direct,uncertainty=not args.no_uncertainty).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.learning_rate)
    patch=PatchBaseline(args.seed) if args.patch_baseline else None
    patch_rng=np.random.default_rng(args.seed+1)
    patch_best=float('inf')
    patch_weights=None
    best=float("inf")
    history=[]
    args.output.mkdir(parents=True,exist_ok=True)
    signature=run_signature(args)
    start=0
    report_path=args.output/("report.json" if args.evaluation_split=="test" else "validation_report.json")
    state_path=args.output/"last.pt"
    writer=None
    if args.resume or args.evaluate_only:
        if state_path.exists():
            state=torch.load(state_path,map_location="cpu",weights_only=True)
            if state["signature"]!=signature:
                raise ValueError("Checkpoint does not match manifest/configuration/source data")
            start,best,history,patch_best,patch_weights=restore_state(
                state,model,optimizer,rng,patch,patch_rng,device)
            atomic_save(state["best_model"],args.output/"best.pt")
        elif args.evaluate_only:
            raise FileNotFoundError(state_path)
    elif state_path.exists():
        raise FileExistsError("Output already contains a checkpoint; use --resume or a new directory")
    if args.resume and start==args.epochs and not args.train_only and report_path.exists():
        previous=json.loads(report_path.read_text())
        if previous.get("signature")!=signature:
            raise ValueError("Existing report does not match checkpoint")
        print("Already completed:",report_path)
        return
    if args.evaluate_only and start != args.epochs:
        raise ValueError("Finish the declared training schedule before evaluating")
    if args.tensorboard and not args.evaluate_only:
        from torch.utils.tensorboard import SummaryWriter
        writer=SummaryWriter(str(args.output/"tensorboard"),purge_step=start+1 if start else None)
    for epoch in range(start,args.epochs):
        model.train()
        losses=[]
        for i in rng.permutation(len(splits["train"])):
            _,z=splits["train"][i]
            for _ in range(args.masks_per_tile):
                keep=float(rng.choice(args.keeps))
                pattern=str(rng.choice(args.patterns))
                x,y,v,o,_,_,observed=sample(z,keep,pattern,int(rng.integers(2**31)),device,
                                             not args.no_distance,args.base_method)
                if patch is not None:
                    patch.update(z,observed,patch_rng)
                if args.augment:
                    x,y,v,o=augment(x,y,v,o,rng)
                optimizer.zero_grad()
                mu,s=model(x)
                loss=objective(mu,s,y,v,o,args.geometry,not args.no_uncertainty)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5)
                optimizer.step()
                losses.append(loss.item())
        model.eval()
        errors=[]
        patch_errors=[]
        for i,(_,z) in enumerate(splits["val"]):
            for j,pattern in enumerate(args.patterns):
                for k,keep in enumerate(args.keeps):
                    p,_,o=predict(model,z,keep,pattern,100000+i*10000+j*100+k,device,not args.no_distance,args.base_method)
                    m=metrics(z,p,o)
                    errors.append((m["mae_m"],m["n"]))
                    if patch is not None:
                        pm=metrics(z,patch.predict(z,o),o)
                        patch_errors.append((pm["mae_m"],pm["n"]))
        val=sum(a*n for a,n in errors)/sum(n for _,n in errors)
        history.append(dict(epoch=epoch+1,loss=float(np.mean(losses)),validation_mae=val))
        if patch_errors:
            pv=sum(a*n for a,n in patch_errors)/sum(n for _,n in patch_errors)
            history[-1]['patch_validation_mae']=pv
            if pv<patch_best:
                patch_best=pv
                patch_weights=patch.snapshot()
        if val<best:
            best=val
            atomic_save(model.state_dict(),args.output/"best.pt")
        best_model=torch.load(args.output/"best.pt",map_location="cpu",weights_only=True)
        atomic_save(capture_state(signature,epoch+1,model,optimizer,rng,history,
                                  best,best_model,patch,patch_rng,patch_best,patch_weights),
                    state_path)
        if writer:
            writer.add_scalar("train/loss",history[-1]["loss"],epoch+1)
            writer.add_scalar("val/mae_m",val,epoch+1)
            writer.flush()
        print(history[-1],flush=True)
    if writer:
        writer.close()
    if args.train_only:
        atomic_json(dict(signature=signature,history=history,best_validation_mae=best),
                    args.output/"training.json")
        return
    model.load_state_dict(torch.load(args.output/"best.pt",map_location=device,weights_only=True))
    model.eval()
    if patch is not None:
        patch.restore(patch_weights)
        np.savez(args.output/"patch_best.npz",*patch_weights)
    # Fit calibration only on a second deterministic set of validation masks.
    calibration=None
    if not args.no_uncertainty:
        ev,sv=[],[]
        for i,(_,z) in enumerate(splits["val"]):
            for j,pattern in enumerate(args.patterns):
                for k,keep in enumerate(args.keeps):
                    p,s,o=predict(model,z,keep,pattern,400000+i*10000+j*100+k,device,not args.no_distance,args.base_method)
                    h=np.isfinite(z)&~o
                    ev.extend((p-z)[h]); sv.extend(s[h])
        scale=fit_scale(ev,sv)
        multiplier=empirical_multiplier(ev,np.asarray(sv)*scale)
        calibration=dict(scale=scale,multiplier=multiplier,n=len(ev))
    methods=["nearest","idw","rbf","geounet"]
    if args.kriging:
        methods.append("kriging")
    if patch is not None:
        methods.append("patch_cnn")
    from .paired import paired_bands
    bands=[]
    rows=[]
    for i,(name,z) in enumerate(splits[args.evaluation_split]):
        for j,pattern in enumerate(args.patterns):
            for k,keep in enumerate(args.keeps):
                for repeat in range(args.repeats):
                    seed=(200000 if args.evaluation_split=="test" else 600000)+i*10000+j*1000+k*100+repeat
                    p,s,o=predict(model,z,keep,pattern,seed,device,not args.no_distance,args.base_method)
                    for method in methods:
                        if method=="geounet":
                            estimate=p
                        elif method=="kriging":
                            estimate=kriging(z,o)
                        elif method=="patch_cnn":
                            estimate=patch.predict(z,o)
                        else:
                            estimate=classical(z,o,method)
                        if method=="rbf":
                            for band in paired_bands(z,o,estimate,p):
                                bands.append(dict(tile=name,pattern=pattern,keep=keep,repeat=repeat,**band))
                        m=metrics(z,estimate,o,s if method=="geounet" and not args.no_uncertainty else None)
                        if method=="geounet" and calibration is not None:
                            h=np.isfinite(z)&~o
                            d=diagnostics((p-z)[h],s[h]*calibration["scale"],calibration["multiplier"])
                            m.update({"calibrated_"+k:v for k,v in d.items()})
                        rows.append(dict(tile=name,pattern=pattern,keep=keep,repeat=repeat,method=method,**m))
                    if repeat==0 and name.endswith(":0:0"):
                        site=name.split(":")[0]
                        payload=dict(truth=z,observed=o,prediction=p,
                                     sigma=s if not args.no_uncertainty else np.full_like(s,np.nan),
                                     idw=classical(z,o,"idw"),rbf=classical(z,o,"rbf"))
                        if args.kriging:
                            payload["kriging"]=kriging(z,o)
                        np.savez_compressed(args.output/f"{'example' if args.evaluation_split=='test' else 'validation_example'}_{site}_{pattern}_{k}.npz",**payload)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    manifest=json.loads(Path(args.manifest).read_text()) if args.manifest else []
    report=dict(evaluation_split=args.evaluation_split,signature=signature,config=config,data_provenance=manifest,site_regions={r["site"]:r.get("region",r["site"]) for r in manifest},
                data_kind="synthetic" if manifest and all(r.get("synthetic") for r in manifest) else ("manifest" if manifest else "autzen-single-site"),
                split_tiles={k:[name for name,_ in v] for k,v in splits.items()},
                history=history,best_validation_mae=best,calibration=calibration,results=rows,paired_bands=bands)
    report_path=args.output/("report.json" if args.evaluation_split=="test" else "validation_report.json")
    atomic_json(report,report_path)
    print("Wrote",report_path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest")
    p.add_argument("--base-method",choices=["idw","rbf"],default="idw")
    p.add_argument("--resume",action="store_true",help="Continue at the next completed epoch")
    p.add_argument("--tensorboard",action="store_true")
    p.add_argument("--train-only",action="store_true")
    p.add_argument("--evaluate-only",action="store_true")
    p.add_argument("--evaluation-split",choices=["val","test"],default="test")
    p.add_argument("--autzen",default="data/autzen_trim.las")
    p.add_argument("--output",type=Path,default=Path("runs/geocomplete"))
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--tile",type=int,default=64)
    p.add_argument("--width",type=int,default=16)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--learning-rate",type=float,default=1e-3)
    p.add_argument("--masks-per-tile",type=int,default=1)
    p.add_argument("--augment",action="store_true")
    p.add_argument("--no-distance",action="store_true")
    p.add_argument("--device",default="cpu")
    p.add_argument("--seed",type=int,default=17)
    p.add_argument("--keeps",type=float,nargs="+",default=[0.1,0.4,0.7])
    p.add_argument("--patterns",nargs="+",choices=PATTERNS,default=list(PATTERNS))
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--geometry",type=float,default=0.2)
    p.add_argument("--architecture",choices=["dense","hybrid"],default="hybrid")
    p.add_argument("--patch-baseline",action="store_true")
    p.add_argument("--kriging",action="store_true")
    p.add_argument("--direct",action="store_true")
    p.add_argument("--no-uncertainty",action="store_true")
    args=p.parse_args()
    if args.train_only and args.evaluate_only:
        p.error("--train-only and --evaluate-only are mutually exclusive")
    if args.epochs<1 or not 1<=args.repeats<=100 or args.threads<1 or args.geometry<0 or args.tile<8 or args.width<4 or args.width%4 or args.learning_rate<=0 or args.masks_per_tile<1 or not all(0<k<1 for k in args.keeps):
        p.error("invalid run dimensions or keep fractions")
    with threadpool_limits(limits=args.threads):
        run(args)

if __name__=="__main__":
    main()
