"""Matched spatial estimators and the original patch CNN under the V2 protocol."""
import numpy as np
from scipy.spatial import cKDTree
from numpy.lib.stride_tricks import sliding_window_view
from model import ResidualCNN
from .data import classical, features

def kriging(z, observed, neighbors=24, length=5., nugget=0.05, chunk=256):
    """Local ordinary kriging with fixed exponential covariance, in cell units.

    The covariance hyperparameters must be chosen without test data. This is
    a stationary illustrative baseline, not a fitted geostatistical model.
    """
    if neighbors < 1 or length <= 0 or nugget <= 0:
        raise ValueError("invalid covariance parameters")
    known=np.argwhere(observed)
    query=np.argwhere(np.isfinite(z)&~observed)
    values=z[observed].astype(float)
    out=np.where(observed,z,np.nan).astype(float)
    k=min(len(known),neighbors)
    if not k:
        raise ValueError("no observations")
    tree=cKDTree(known)
    for start in range(0,len(query),chunk):
        q=query[start:start+chunk]
        _,idx=tree.query(q,k=list(range(1,k+1)))
        xy=known[idx]
        distances=np.linalg.norm(xy[:,:,None,:]-xy[:,None,:,:],axis=-1)
        cov=np.exp(-distances/length)
        cov+=nugget*np.eye(k)[None]
        rhs=np.exp(-np.linalg.norm(xy-q[:,None,:],axis=-1)/length)
        # Ordinary kriging imposes sum(weights)=1.
        system=np.ones((len(q),k+1,k+1))
        system[:,:k,:k]=cov
        system[:,k,k]=0.
        b=np.concatenate((rhs,np.ones((len(q),1))),axis=1)
        weights=np.linalg.solve(system,b[...,None])[:,:k,0]
        out[tuple(q.T)]=(weights*values[idx]).sum(axis=1)
    return out

def patch_examples(z, observed):
    _,_,_,_,base=features(z,observed)
    hidden=np.isfinite(z)&~observed
    levels=sliding_window_view(np.pad(base,2,mode="edge"),(5,5))[hidden]
    masks=sliding_window_view(np.pad(observed,2),(5,5))[hidden]
    patches=np.stack(((levels-base[hidden,None,None])/5,masks),axis=-1).astype(np.float32)
    return patches,(z[hidden]-base[hidden]).astype(np.float32),base,hidden

class PatchBaseline:
    """Original NumPy CNN trained on the same tile and mask sequence as V2."""
    def __init__(self,seed):
        self.model=ResidualCNN(seed)

    def update(self,z,observed,rng):
        x,y,_,_=patch_examples(z,observed)
        for start in range(0,len(x),128):
            # One permutation per tile, applied by the caller-independent RNG.
            if start==0:
                order=rng.permutation(len(x))
            ix=order[start:start+128]
            self.model.train_batch(x[ix],y[ix])

    def predict(self,z,observed):
        x,_,base,hidden=patch_examples(z,observed)
        result=base.copy()
        result[hidden]+=self.model.predict(x)
        result[observed]=z[observed]
        return result

    def snapshot(self):
        return [w.copy() for w in self.model.weights]

    def restore(self,weights):
        self.model.weights=[w.copy() for w in weights]
