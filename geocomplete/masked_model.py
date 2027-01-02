"""Hybrid sparse/dense encoder: sparse features never read interpolated cells."""
import torch
from torch import nn
from torch.nn import functional as F
from .model import GeoUNet, block

class PartialConv(nn.Module):
    """Shared spatial validity mask; renormalize by number of visible pixels."""
    def __init__(self,cin,cout,kernel=3):
        super().__init__()
        self.conv=nn.Conv2d(cin,cout,kernel,padding=kernel//2)
        self.register_buffer("kernel",torch.ones(1,1,kernel,kernel))
        self.padding=kernel//2
        self.area=kernel*kernel

    def forward(self,x,mask):
        mask=mask.to(x.dtype)
        count=F.conv2d(mask,self.kernel,padding=self.padding)
        valid=count>0
        raw=self.conv(x*mask)
        bias=self.conv.bias[None,:,None,None]
        y=(raw-bias)*(self.area/count.clamp_min(1))+bias
        return torch.where(valid,y,torch.zeros_like(y)),valid

class HybridUNet(GeoUNet):
    """Fuse true sparse elevations with dense IDW and distance features.

    The sparse stream starts from measured normalized elevations only.
    Mask expansion happens internally; the output still preserves the
    original observations, not the expanded mask.
    """
    def __init__(self,width=24,residual=True,uncertainty=True):
        super().__init__(width,residual,uncertainty)
        self.p1=PartialConv(1,width)
        self.p2=PartialConv(width,width)
        self.fuse=block(width*2,width)

    def forward(self,x):
        mask=x[:,1:2].bool()
        a=self.e1(x)
        s,m=self.p1(x[:,:1],mask)
        s,m=self.p2(F.silu(s),m)
        a=self.fuse(torch.cat((a,F.silu(s)),1))
        b=self.e2(F.avg_pool2d(a,2))
        c=self.bridge(F.avg_pool2d(b,2))
        d=self.d2(torch.cat((F.interpolate(c,size=b.shape[-2:],mode="bilinear",align_corners=False),b),1))
        e=self.d1(torch.cat((F.interpolate(d,size=a.shape[-2:],mode="bilinear",align_corners=False),a),1))
        out=self.head(e)
        mu=out[:,:1]+x[:,:1] if self.residual else out[:,:1]
        mu=torch.where(mask,x[:,:1],mu)
        log_sigma=out[:,1:2].clamp(-5,3) if self.uncertainty else torch.zeros_like(mu)
        return mu,log_sigma
