"""Export paper-style diagnostic plots and an optional interactive 3D HTML view."""
import argparse
from pathlib import Path
import numpy as np

def plot(path,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with np.load(path,allow_pickle=False) as data:
        z,p,o,s,b=[data[k] for k in ("truth","prediction","observed","sigma","idw")]
    lo,hi=np.nanpercentile(z,[1,99])
    error=np.where(np.isfinite(z)&~o,p-z,np.nan)
    baseline_error=np.where(np.isfinite(z)&~o,b-z,np.nan)
    limit=max(.01,float(np.nanpercentile(np.abs(np.stack((error,baseline_error))),98)))
    panels=[("Reference DSM",z,"terrain",lo,hi),("Observed",np.where(o,z,np.nan),"terrain",lo,hi),
            ("IDW",b,"terrain",lo,hi),("Model",p,"terrain",lo,hi),
            ("IDW error (m)",baseline_error,"coolwarm",-limit,limit),
            ("Model error (m)",error,"coolwarm",-limit,limit),
            ("Raw uncertainty (m)",np.where(~o,s,np.nan),"magma",0,None)]
    fig,axes=plt.subplots(2,4,figsize=(14,7),layout="constrained")
    for ax,(name,a,c,vmin,vmax) in zip(axes.flat,panels):
        if not np.isfinite(a).any():
            ax.text(.5,.5,"Not available",ha="center",va="center",transform=ax.transAxes)
        else:
            im=ax.imshow(a,origin="lower",cmap=c,vmin=vmin,vmax=vmax)
            fig.colorbar(im,ax=ax,shrink=.75)
        ax.set_title(name)
        ax.set_xticks([]); ax.set_yticks([])
    axes.flat[-1].axis("off")
    fig.savefig(output,dpi=180)
    plt.close(fig)

def html(path,output):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    with np.load(path,allow_pickle=False) as d:
        z,p,o,b=[d[k] for k in ("truth","prediction","observed","idw")]
    a=np.where(o,z,np.nan)
    lo,hi=np.nanpercentile(z,[1,99])
    fig=make_subplots(rows=2,cols=2,specs=[[{"type":"surface"}]*2]*2,
                      subplot_titles=["Reference","Observed","IDW","Prediction"])
    for i,arr in enumerate((z,a,b,p)):
        stride=max(1,int(np.ceil(max(arr.shape)/256)))
        yy,xx=np.indices(arr.shape)
        sl=np.s_[::stride,::stride]
        fig.add_trace(go.Surface(x=2*xx[sl],y=2*yy[sl],z=arr[sl],cmin=lo,cmax=hi,
                                 colorscale="Earth",showscale=i==3),row=i//2+1,col=i%2+1)
    fig.update_layout(title="GeoComplete: 2.5D DSM comparison",height=850)
    fig.write_html(output,include_plotlyjs=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("example",type=Path)
    p.add_argument("--output",type=Path,default=Path("runs/diagnostics.png"))
    p.add_argument("--html",type=Path)
    args=p.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    plot(args.example,args.output)
    if args.html:
        args.html.parent.mkdir(parents=True,exist_ok=True)
        html(args.example,args.html)

if __name__=="__main__":
    main()
