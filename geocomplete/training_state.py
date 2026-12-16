"""Atomic epoch checkpoints and configuration/data identity for safe restart."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def run_signature(args):
    ignored={"output","resume","tensorboard","train_only","evaluate_only","evaluation_split"}
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k not in ignored}
    data={}
    if args.manifest:
        manifest=Path(args.manifest)
        data["manifest"]=digest(manifest)
        for row in json.loads(manifest.read_text()):
            data[row["site"]]=digest(manifest.parent/row["path"])
    else:
        data["autzen"]=digest(args.autzen)
    sources={str(p.name):digest(p) for p in Path(__file__).parent.glob("*.py")}
    for p in (Path(__file__).parent.parent/"terrain.py",Path(__file__).parent.parent/"model.py"):
        sources[p.name+"-root"]=digest(p)
    payload=dict(config=config,data=data,sources=sources,torch=str(torch.__version__))
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()

def atomic_save(value,path):
    path=Path(path)
    tmp=path.with_name(path.name+".tmp")
    torch.save(value,tmp)
    tmp.replace(path)

def atomic_json(value,path):
    path=Path(path)
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(value,indent=2))
    tmp.replace(path)

def capture_state(signature,epoch,model,optimizer,rng,history,best,best_model,patch,patch_rng,patch_best,patch_weights):
    state=dict(signature=signature,epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),
               rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
               cuda_rng=torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else [],
               history=history,best=best,best_model=best_model,patch_best=patch_best)
    if patch is not None:
        m=patch.model
        state["patch"]=dict(weights=[torch.from_numpy(w.copy()) for w in m.weights],
                            first=[torch.from_numpy(w.copy()) for w in m.first_moment],
                            second=[torch.from_numpy(w.copy()) for w in m.second_moment],
                            step=m.step,rng=patch_rng.bit_generator.state,
                            best=[torch.from_numpy(w.copy()) for w in patch_weights])
    return state

def restore_state(state,model,optimizer,rng,patch,patch_rng,device):
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    rng.bit_generator.state=state["rng"]
    torch.set_rng_state(state["torch_rng"])
    if torch.device(device).type=="cuda" and state["cuda_rng"]:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    patch_weights=None
    if patch is not None:
        p=state["patch"]
        patch.model.weights=[w.numpy().copy() for w in p["weights"]]
        patch.model.first_moment=[w.numpy().copy() for w in p["first"]]
        patch.model.second_moment=[w.numpy().copy() for w in p["second"]]
        patch.model.step=p["step"]
        patch_rng.bit_generator.state=p["rng"]
        patch_weights=[w.numpy().copy() for w in p["best"]]
    return state["epoch"],state["best"],state["history"],state["patch_best"],patch_weights
