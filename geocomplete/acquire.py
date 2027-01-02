"""Download pinned projected LiDAR surveys and build a geographic manifest.

Catalog URLs and SHA-256 values must be supplied by the researcher. No
unverified downloads or implicit CRS/unit conversions are allowed.
"""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from terrain import rasterize

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def download(url,destination,sha,max_bytes):
    if not url.startswith("https://") or len(sha)!=64 or any(c not in "0123456789abcdef" for c in sha.lower()):
        raise ValueError("expected HTTPS and a pinned SHA-256")
    if destination.exists():
        if digest(destination)!=sha.lower():
            raise ValueError(f"cached file checksum mismatch: {destination}")
        return
    temp=destination.with_suffix(destination.suffix+".part")
    try:
        count=0
        with urlopen(url,timeout=60) as response,temp.open("wb") as stream:
            if not response.geturl().startswith("https://"):
                raise ValueError("non-HTTPS redirect")
            for chunk in iter(lambda:response.read(1024*1024),b""):
                count+=len(chunk)
                if count>max_bytes:
                    raise ValueError("download byte limit exceeded")
                stream.write(chunk)
        if digest(temp)!=sha.lower():
            raise ValueError("download checksum mismatch")
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)

def validate_catalog(records):
    if not isinstance(records,list) or not records:
        raise ValueError("catalog must be a nonempty list")
    groups,sites={},set()
    for rec in records:
        for key in ("site","region","split","url","sha256","license","crs","xy_to_m","z_to_m","filename"):
            if key not in rec:
                raise ValueError(f"missing {key}")
        site,region,split=rec["site"],rec["region"],rec["split"]
        if not site or not region or site in sites or split not in ("train","val","test"):
            raise ValueError("duplicate site or invalid split")
        if any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in site):
            raise ValueError("site names must be safe identifiers")
        if region in groups and groups[region]!=split:
            raise ValueError("region crosses train/val/test boundary")
        if Path(rec["filename"]).name!=rec["filename"] or not rec["filename"].lower().endswith((".las",".laz")):
            raise ValueError("expected safe LAS/LAZ filename")
        if not rec["license"] or not rec["crs"] or not np.isfinite([rec["xy_to_m"],rec["z_to_m"]]).all() or min(rec["xy_to_m"],rec["z_to_m"])<=0:
            raise ValueError("missing provenance or invalid units")
        sites.add(site); groups[region]=split
    if set(groups.values())!={"train","val","test"}:
        raise ValueError("three geographic splits required")

def prepare(rec,root,max_bytes,max_cells):
    import laspy
    src=root/(rec["site"]+"-"+rec["filename"])
    download(rec["url"],src,rec["sha256"],max_bytes)
    with laspy.open(src) as f:
        # Rasterize bounded surveys, reject potentially excessive allocations.
        if f.header.point_count>max_bytes//12:
            raise ValueError("point count exceeds configured memory guard")
        if f.header.parse_crs() is None:
            raise ValueError("LAS has no CRS metadata; prepare manually after verification")
        actual=f.header.parse_crs()
        from pyproj import CRS
        expected=CRS.from_user_input(rec["crs"])
        if not actual.equals(expected) or not actual.is_projected:
            raise ValueError("catalog CRS mismatch or non-projected input")
        for axis in actual.axis_info[:2]:
            if not np.isclose(axis.unit_conversion_factor,rec["xy_to_m"]):
                raise ValueError("horizontal unit factor does not match CRS")
        cloud=f.read()
    xyz=np.column_stack((cloud.x,cloud.y,cloud.z)).astype(float)
    xyz*=np.array([rec["xy_to_m"],rec["xy_to_m"],rec["z_to_m"]])
    if not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("empty or nonfinite point cloud")
    # Optional crop in projected metre coordinates.
    if "bounds_m" in rec:
        x0,y0,x1,y1=rec["bounds_m"]
        xyz=xyz[(xyz[:,0]>=x0)&(xyz[:,0]<x1)&(xyz[:,1]>=y0)&(xyz[:,1]<y1)]
    if not len(xyz) or np.prod(np.floor(np.ptp(xyz[:,:2],axis=0)/2)+1)>max_cells:
        raise ValueError("empty crop or raster exceeds cell budget")
    z=rasterize(xyz,2).astype(np.float32)
    output=root/(rec["site"]+".npy")
    np.save(output,z)
    return {"site":rec["site"],"region":rec["region"],"split":rec["split"],"path":output.name,
            "cell_m":2,"points":len(xyz),"measured_cells":int(np.isfinite(z).sum()),
            "raster_sha256":digest(output),"source":rec}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalog",type=Path)
    p.add_argument("--output",type=Path,default=Path("data/sites"))
    p.add_argument("--max-bytes",type=int,default=500_000_000)
    p.add_argument("--max-cells",type=int,default=10_000_000)
    args=p.parse_args()
    records=json.loads(args.catalog.read_text())
    validate_catalog(records)
    args.output.mkdir(parents=True,exist_ok=True)
    manifest=[prepare(rec,args.output,args.max_bytes,args.max_cells) for rec in records]
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print("Prepared",len(manifest),"sites")

if __name__=="__main__":
    main()
