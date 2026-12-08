"""Prepare the Autzen LiDAR raster and build masked reconstruction examples."""

import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.spatial import cKDTree


SOURCE = "https://raw.githubusercontent.com/PDAL/PDAL/2.8.4/test/data/las/autzen_trim.las"
SHA256 = "3d351885f3aa03d5ac92358037ba0b850ea4f56f644ffcc56d57cd5d830aaf75"
CELL_M = 2.0
FOOT_M = 0.3048
PATCH = 5
RELIEF_SCALE_M = 5.0


def read_autzen(path: Path) -> np.ndarray:
    """Read XYZ from the exact uncompressed LAS 1.2, point-format-3 fixture."""
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(SOURCE, timeout=60) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError(f"Unexpected SHA-256 for {path}. Expected {SHA256}.")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    point_offset = struct.unpack_from("<I", raw, 96)[0]
    record_size, point_count = struct.unpack_from("<HI", raw, 105)
    scale_offset = np.frombuffer(raw, dtype="<f8", count=6, offset=131)
    xyz = np.ndarray((point_count, 3), dtype="<i4", buffer=raw,
                     offset=point_offset, strides=(record_size, 4))
    return (xyz * scale_offset[:3] + scale_offset[3:]) * FOOT_M


def rasterize(xyz: np.ndarray, cell_m: float = CELL_M) -> np.ndarray:
    """Highest return per cell of a digital surface model, in metres."""
    xy = np.floor((xyz[:, :2] - xyz[:, :2].min(axis=0)) / cell_m).astype(int)
    width, height = xy.max(axis=0) + 1
    grid = np.full((height, width), -np.inf)
    np.maximum.at(grid, (xy[:, 1], xy[:, 0]), xyz[:, 2])
    grid[~np.isfinite(grid)] = np.nan
    return grid


def spatial_split(surface):
    """Return disjoint train, selection, calibration and test strips."""
    width = surface.shape[1]
    return np.split(
        surface,
        [width * 6 // 10, width * 7 // 10, width * 8 // 10],
        axis=1,
    )


def observation_mask(surface, seed, keep=0.4, *, block_cells=1):
    """Keep a fixed budget of measured cells, individually or in square tiles."""
    if not isinstance(block_cells, (int, np.integer)) or block_cells < 1:
        raise ValueError("block_cells must be a positive integer")
    cells = np.flatnonzero(np.isfinite(surface))
    if cells.size < 2 or not 0 < keep < 1:
        raise ValueError("Need at least two measured cells and 0 < keep < 1.")
    count = min(cells.size - 1, max(1, round(keep * cells.size)))
    rng = np.random.default_rng(seed)
    if block_cells == 1:
        selected = rng.choice(cells, count, replace=False)
    else:
        side = min(int(block_cells), max(surface.shape))
        rows, cols = np.unravel_index(cells, surface.shape)
        tile_columns = (surface.shape[1] + side - 1) // side
        tile_ids = (rows // side) * tile_columns + cols // side
        tiles, membership = np.unique(tile_ids, return_inverse=True)
        tile_priority = rng.permutation(tiles.size)
        # A random order within each tile avoids favouring one side of the final tile.
        order = np.lexsort((rng.permutation(cells.size), tile_priority[membership]))
        selected = cells[order[:count]]
    observed = np.zeros(surface.shape, dtype=bool)
    observed.flat[selected] = True
    return observed


def interpolate(sparse, neighbors=8):
    """Inverse squared distance to visible cells; keep all observations exact."""
    known = np.argwhere(np.isfinite(sparse))
    if not len(known):
        raise ValueError("Interpolation needs at least one observation.")
    prediction = sparse.copy()
    rows, cols = np.where(~np.isfinite(sparse))
    if len(rows):
        k = min(neighbors, len(known))
        distances, indices = cKDTree(known).query(
            np.column_stack((rows, cols)), k=list(range(1, k + 1))
        )
        weights = 1.0 / distances**2
        values = sparse[tuple(known.T)][indices]
        prediction[rows, cols] = (weights * values).sum(axis=1) / weights.sum(axis=1)
    return prediction


@dataclass
class Examples:
    patches: np.ndarray
    target: np.ndarray
    baseline: np.ndarray
    coords: tuple
    sparse: np.ndarray


def make_examples(surface, observed):
    """Use only the sparse input for features. Targets exist only at hidden returns."""
    sparse = np.where(observed, surface, np.nan)
    filled = interpolate(sparse)
    coords = np.where(~observed & np.isfinite(surface))
    baseline = filled[coords]
    radius = PATCH // 2
    levels = sliding_window_view(np.pad(filled, radius, mode="edge"), (PATCH, PATCH))[coords]
    masks = sliding_window_view(np.pad(observed, radius), (PATCH, PATCH))[coords]
    # Local relief in units of 5 m makes the input invariant to a vertical offset.
    relief = (levels - baseline[:, None, None]) / RELIEF_SCALE_M
    patches = np.stack((relief, masks), axis=-1).astype(np.float32)
    return Examples(patches, surface[coords], baseline, coords, sparse)
