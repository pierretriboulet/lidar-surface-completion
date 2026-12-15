"""Convert a local LAS/LAZ survey into a metric DSM. Units must be explicit."""
import argparse
from pathlib import Path
import numpy as np
from terrain import rasterize

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--xy-to-m",type=float,required=True)
    p.add_argument("--z-to-m",type=float,required=True)
    p.add_argument("--max-cells",type=int,default=10000000)
    args=p.parse_args()
    if min(args.xy_to_m,args.z_to_m)<=0:
        p.error("unit factors must be positive")
    import laspy
    cloud=laspy.read(args.source)
    xyz=np.column_stack((cloud.x,cloud.y,cloud.z))
    xyz*=np.array([args.xy_to_m,args.xy_to_m,args.z_to_m])
    if not len(xyz) or not np.isfinite(xyz).all():
        p.error("empty or nonfinite point cloud")
    shape=np.floor(np.ptp(xyz[:,:2],axis=0)/2)+1
    if np.prod(shape)>args.max_cells:
        p.error("raster too large; crop the projected survey first")
    z=rasterize(xyz,2)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    np.save(args.output,z.astype(np.float32))
    print(z.shape,np.isfinite(z).sum(),"measured cells")

if __name__=="__main__":
    main()
