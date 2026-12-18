"""A compact multi-scale residual model with optional uncertainty and geometry loss."""
import torch
from torch import nn
from torch.nn import functional as F

def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin,cout,3,padding=1),nn.GroupNorm(4,cout),nn.SiLU(),
                         nn.Conv2d(cout,cout,3,padding=1),nn.GroupNorm(4,cout),nn.SiLU())

class GeoUNet(nn.Module):
    def __init__(self,width=24,residual=True,uncertainty=True):
        super().__init__()
        self.residual,self.uncertainty=residual,uncertainty
        self.e1=block(3,width)
        self.e2=block(width,width*2)
        self.bridge=block(width*2,width*4)
        self.d2=block(width*6,width*2)
        self.d1=block(width*3,width)
        self.head=nn.Conv2d(width,2 if uncertainty else 1,1)
        if residual:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
    def forward(self,x):
        a=self.e1(x)
        b=self.e2(F.avg_pool2d(a,2))
        c=self.bridge(F.avg_pool2d(b,2))
        d=self.d2(torch.cat((F.interpolate(c,size=b.shape[-2:],mode="bilinear",align_corners=False),b),1))
        e=self.d1(torch.cat((F.interpolate(d,size=a.shape[-2:],mode="bilinear",align_corners=False),a),1))
        out=self.head(e)
        mu=out[:,0:1]+x[:,0:1] if self.residual else out[:,0:1]
        mu=torch.where(x[:,1:2].bool(),x[:,0:1],mu)
        log_sigma=out[:,1:2].clamp(-5,3) if self.uncertainty else torch.zeros_like(mu)
        return mu,log_sigma

def objective(mu,log_sigma,target,valid,observed,geometry=0.2,uncertainty=True):
    hidden=valid & ~observed
    if not hidden.any():
        raise ValueError("no hidden targets")
    error=(mu-target)[hidden]
    loss=F.smooth_l1_loss(error,torch.zeros_like(error),beta=0.1)
    if uncertainty:
        s=log_sigma[hidden]
        loss=loss+0.1*(0.5*error.square()*torch.exp(-2*s)+s).mean()
    if geometry:
        terms=[]
        for axis in (-1,-2):
            a=[slice(None)]*4; b=a.copy()
            a[axis]=slice(1,None); b[axis]=slice(None,-1)
            a,b=tuple(a),tuple(b)
            pairs=valid[a]&valid[b]&(hidden[a]|hidden[b])
            if pairs.any():
                delta=(mu[a]-mu[b])-(target[a]-target[b])
                terms.append(delta[pairs].abs().mean())
        if terms:
            loss=loss+geometry*torch.stack(terms).mean()
    return loss
