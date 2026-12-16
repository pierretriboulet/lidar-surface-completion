"""Site-level splits, deterministic tiling, and controlled observation masks."""
import json
import hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.interpolate import RBFInterpolator
from terrain import read_autzen, rasterize, spatial_split, interpolate

PATTERNS = ("random", "holes", "stripes", "clustered")

def mask_surface(z, keep, pattern, seed):
    if not 0 < keep < 1:
        raise ValueError("keep must lie between 0 and 1")
    rng = np.random.default_rng(seed)
    valid = np.flatnonzero(np.isfinite(z))
    if len(valid) < 2:
        raise ValueError("need at least two measured cells")
    h, w = z.shape
    if pattern == "random":
        score = rng.random(z.shape)
    elif pattern == "clustered":
        score = gaussian_filter(rng.normal(size=z.shape), max(1, min(h,w)/12))
    elif pattern == "stripes":
        y, x = np.indices(z.shape)
        angle = rng.uniform(0, np.pi)
        period = rng.uniform(5, 15)
        score = np.sin((x*np.cos(angle)+y*np.sin(angle))*2*np.pi/period+rng.uniform(0,6.28))
    elif pattern == "holes":
        y, x = np.indices(z.shape)
        score = np.full(z.shape, np.inf)
        for _ in range(max(1, int(h*w/1024))):
            cy, cx = rng.uniform(0,h), rng.uniform(0,w)
            score = np.minimum(score, ((y-cy)/max(h,1))**2+((x-cx)/max(w,1))**2)
    else:
        raise ValueError(f"unknown pattern: {pattern}")
    n = min(len(valid)-1, max(1, round(keep*len(valid))))
    order = np.argsort(score.ravel()[valid], kind="stable")
    observed = np.zeros(z.size, dtype=bool)
    observed[valid[order[-n:]]] = True
    return observed.reshape(z.shape)

def tile_sites(sites, size=128, min_cells=32):
    """Disjoint tiles: no spatial overlap across evaluation examples."""
    result = []
    for name, z in sites:
        for y in range(0,z.shape[0],size):
            for x in range(0,z.shape[1],size):
                tile = z[y:y+size,x:x+size]
                if min(tile.shape) >= 8 and np.isfinite(tile).sum() >= min_cells:
                    result.append((f"{name}:{y}:{x}",tile.astype(np.float32)))
    if not result:
        raise ValueError("no sufficiently measured tiles in split")
    return result

def load_sites(manifest=None, autzen=Path("data/autzen_trim.las")):
    if manifest is None:
        z = rasterize(read_autzen(autzen))
        return {s:[(f"autzen-{s}",a)] for s,a in zip(("train","val","test"), spatial_split(z))}
    path = Path(manifest)
    records = json.loads(path.read_text())
    out = {s:[] for s in ("train","val","test")}
    groups, paths, names = {}, set(), set()
    for rec in records:
        split, site = rec["split"], rec["site"]
        file = (path.parent/rec["path"]).resolve()
        group = rec.get("region",site)
        if split not in out or (group in groups and groups[group]!=split) or file in paths or site in names:
            raise ValueError(f"invalid split or repeated region/file: {rec}")
        groups[group] = split
        paths.add(file)
        names.add(site)
        if rec.get('raster_sha256'):
            with file.open('rb') as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest()!=rec['raster_sha256']:
                    raise ValueError(f'Raster checksum mismatch: {file}')
        if float(rec.get("cell_m",2)) != 2:
            raise ValueError("v2 expects 2 m DSM grids")
        z = np.load(file, allow_pickle=False)
        if z.ndim!=2 or not np.issubdtype(z.dtype,np.floating) or np.isinf(z).any():
            raise ValueError(f"expected numeric 2D NPY: {file}")
        out[split].append((site,z.astype(np.float32)))
    if not all(out.values()):
        raise ValueError("manifest must contain train, val and test")
    return out

def features(z, observed, base_method='idw'):
    """All network features derive exclusively from visible observations."""
    sparse = np.where(observed,z,np.nan)
    if base_method == "idw":
        base = interpolate(sparse).astype(np.float32)
    elif base_method == "rbf":
        # Query every unobserved cell, including originally unmeasured cells.
        # Neither the target elevations nor the original validity mask enter the interpolator.
        support=np.where(observed,z,0.0)
        base=classical(support,observed,"rbf").astype(np.float32)
    else:
        raise ValueError(f"unknown base method: {base_method}")
    center = float(np.median(z[observed]))
    yy, xx = np.indices(z.shape)
    dist = cKDTree(np.argwhere(observed)).query(np.stack((yy,xx),axis=-1))[0]
    x = np.stack(((base-center)/10,observed,np.log1p(dist)/4),axis=0).astype(np.float32)
    target = np.where(np.isfinite(z),(z-center)/10,0).astype(np.float32)
    return x, target, np.isfinite(z), center, base

def classical(z, observed, method):
    sparse = np.where(observed,z,np.nan)
    if method=="idw":
        return interpolate(sparse)
    known = np.argwhere(observed)
    query = np.argwhere(~observed & np.isfinite(z))
    result = sparse.copy()
    values = z[observed].astype(float)
    if method=="nearest":
        result[tuple(query.T)] = values[cKDTree(known).query(query)[1]]
    elif method=="rbf":
        # Regularized local thin-plate splines; degree 0 tolerates collinear supports.
        model = RBFInterpolator(known,values,neighbors=min(32,len(known)),
                                smoothing=0.1,kernel="linear",degree=0)
        result[tuple(query.T)] = model(query)
    else:
        raise ValueError(method)
    return result
