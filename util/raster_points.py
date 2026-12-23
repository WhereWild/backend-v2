# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Read a raster's values at many points.

Every internal tile that holds a point is read once, and only those, by several
threads at the same time (GDAL decompresses without holding the GIL). So the
cost follows the number of tiles touched: neither the whole raster (23 GB for a
SoilGrids layer) nor one read per point.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import rasterio.errors
import rasterio.transform
from rasterio.windows import Window

from util.remote_layers import READERS, is_remote, retry_reads

_THREADS = int(os.environ.get("WW_RASTER_THREADS") or min(8, os.cpu_count() or 1))
# Neighbouring tiles read together: over the network that is one request.
_MAX_RUN = 8
# Runs per task: enough tasks to keep all threads busy to the end, few enough
# that opening the file for each one doesn't matter.
_TASKS_PER_THREAD = 8


def rowcol(ds: rasterio.DatasetReader, lats: np.ndarray, lons: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The pixel under each point (may be outside the raster)."""
    rows, cols = rasterio.transform.rowcol(ds.transform, lons, lats)
    return np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)


def read_pixels(path: Path, rows: np.ndarray, cols: np.ndarray, *, strict: bool = True) -> np.ndarray:
    """Band 1 at the given pixels as float64, nodata values included as they
    are. NaN outside the raster, and where a read failed unless strict: then
    it raises."""
    out = np.full(len(rows), np.nan, dtype=np.float64)
    with retry_reads(path, rasterio.open, path) as ds:
        height, width = ds.height, ds.width
        tile_h, tile_w = ds.block_shapes[0]
    inside = np.flatnonzero((rows >= 0) & (rows < height) & (cols >= 0) & (cols < width))
    if inside.size == 0:
        return out
    tiles_across = (width + tile_w - 1) // tile_w
    tile = rows[inside] // tile_h * tiles_across + cols[inside] // tile_w
    order = np.argsort(tile, kind="stable")
    points, tile = inside[order], tile[order]

    # Runs of consecutive tiles in the same tile row: [start, end) in points.
    first = np.flatnonzero(np.r_[True, tile[1:] != tile[:-1]])
    ids = tile[first]
    new_run = np.r_[True, (ids[1:] != ids[:-1] + 1) | (ids[1:] % tiles_across == 0)]
    run_start = np.flatnonzero(new_run)
    position = np.arange(len(ids)) - np.repeat(run_start, np.diff(np.r_[run_start, len(ids)]))
    new_run |= position % _MAX_RUN == 0
    bounds = np.r_[first[new_run], len(points)]

    def read_runs(runs: range) -> None:
        with rasterio.open(path) as ds:
            for i in runs:
                at = points[bounds[i]:bounds[i + 1]]
                r, c = rows[at], cols[at]
                top = r[0] // tile_h * tile_h
                left, right = c.min() // tile_w * tile_w, min((c.max() // tile_w + 1) * tile_w, width)
                try:
                    data = ds.read(1, window=Window(left, top, right - left, min(tile_h, height - top)))
                except rasterio.errors.RasterioError:
                    if strict:
                        raise
                    continue
                out[at] = data[r - top, c - left]

    n_runs = len(bounds) - 1
    threads = min(READERS if is_remote(path) else _THREADS, n_runs)
    edges = np.linspace(0, n_runs, min(n_runs, threads * _TASKS_PER_THREAD) + 1).astype(int).tolist()
    tasks = [range(a, b) for a, b in zip(edges, edges[1:])]
    if threads == 1:
        for task in tasks:
            retry_reads(path, read_runs, task)
        return out
    with ThreadPoolExecutor(max_workers=threads) as pool:
        list(pool.map(lambda task: retry_reads(path, read_runs, task), tasks))
    return out
