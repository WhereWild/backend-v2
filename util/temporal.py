# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Temporal enrichment utilities.

Enriches occurrence parquets with time-windowed weather statistics from
Open-Meteo ERA5 data (s3://openmeteo/data/, public/anonymous).

Processing model: see "Windowed values per observation" below.

Elevation correction: lapse-rate correction (model_elev - obs_elev) * 0.0065 °C/m
is applied to temperature-like variables.  Model elevation comes from
s3://openmeteo/data/{model}/static/HSURF.om (cached per model).  Observation
elevation comes from the `elevation` column in occurrence parquets, written by
the DEM pipeline.  When the column is absent or contains NaN (e.g. the upload
path), the correction is a no-op: obs_elev is NaN → offset is 0.
"""
from __future__ import annotations

import functools
import hashlib
import itertools
import json
import os
import shutil
import threading
import time
from bisect import bisect_right
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from weakref import WeakValueDictionary

import aiohttp
import duckdb
import fsspec
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from omfiles import OmFileReader
from rasterio.crs import CRS as _CRS
from rasterio.transform import from_bounds as _from_bounds
from rasterio.warp import Resampling as _Resampling
from rasterio.warp import reproject as _reproject

from config.config import load_config
from util.memory import DUCKDB_MEMORY_LIMIT
from util.taxa import TaxonRecord, get_taxon_by_id, load_catalog

CONFIG = load_config("global")

_LAT_COL = "decimalLatitude"
_LON_COL = "decimalLongitude"
_TIME_COL = "eventTimestamp"


# Variables that receive lapse-rate elevation correction (°C/m × 0.0065).
# Precipitation, cloud cover, and other flux/ratio variables are unaffected.
ELEVATION_CORRECTABLE_VARS: frozenset[str] = frozenset({
    "temperature_2m",
    "dew_point_2m",
    "soil_temperature_0_to_7cm",
    "soil_temperature_7_to_28cm",
    "soil_temperature_28_to_100cm",
    "soil_temperature_100_to_255cm",
})

# Without a value at sea, where 0 is the right one.
ZERO_AT_SEA_VARS: frozenset[str] = frozenset({"snow_depth"})

# Environmental lapse rate: T_corrected = T_ERA5 + (z_ERA5 − z_obs) × Γ
# Adjusts ERA5 grid-cell temperature to the observation's actual elevation.
# Γ = 6.5°C/km from U.S. Standard Atmosphere, 1976 (COESA) — https://www.pdas.com/atmos.html
# Same constant and formula used by Open-Meteo (GenericReader.swift, https://github.com/open-meteo/open-meteo).
_SEA = -999.0  # height of cells without land in HSURF.om
_LAPSE_RATE = 0.0065  # °C per metre

# Per-model HSURF elevation grid cache {model: np.ndarray shape (ny, nx)}.
_MODEL_ELEV_CACHE: dict[str, np.ndarray] = {}


def _model_heights(model: str) -> np.ndarray:
    """Surface height (m) of every grid cell of a weather model; _SEA where a
    cell is all sea.

    Loads HSURF.om from S3 once per model and keeps the full grid in RAM (8 MB
    for ERA5, 50 MB for ERA5-Land). Raises if the file can't be read: without it
    every temperature would silently go uncorrected.
    """
    grid = _MODEL_ELEV_CACHE.get(model)
    if grid is None:
        uri = f"s3://openmeteo/data/{model}/static/HSURF.om"

        def read() -> np.ndarray:
            with fsspec.open(uri, mode="rb", s3={"anon": True}) as fh:
                return np.asarray(OmFileReader(fh)[:, :], dtype=np.float64)

        grid = _MODEL_ELEV_CACHE[model] = _retry(read)
    return grid


def _read_model_elevation(model: str, lat_idx: np.ndarray, lon_idx: np.ndarray) -> np.ndarray:
    """Height (m) of the given grid cells. Sea is at 0 m, as in the Open-Meteo
    API: an island too small for the grid still has mountains."""
    grid = _model_heights(model)
    ny, nx = grid.shape
    height = grid[np.clip(lat_idx, 0, ny - 1), np.clip(lon_idx, 0, nx - 1)]
    return np.where(height <= _SEA, 0.0, height)


def _terrain_cells(
    model: str, step: float, lats: np.ndarray, lons: np.ndarray, elevation: np.ndarray,
    lat_idx: np.ndarray, lon_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The grid cell whose weather fits each place best, given the nearest one.

    Same rule as the Open-Meteo API (findPointTerrainOptimised): the nearest cell
    if its height is within 100 m of the place's. Else the land cell out of the
    3x3 around it with the smallest difference in height, where every km of
    distance counts as another 30 m. Places without an elevation (out at sea)
    keep the nearest cell.
    """
    lat_idx, lon_idx = lat_idx.copy(), lon_idx.copy()
    if not np.isfinite(elevation).any():
        return lat_idx, lon_idx
    grid = _model_heights(model)
    ny, nx = grid.shape
    best = np.abs(grid[lat_idx, lon_idx] - elevation)
    look = np.flatnonzero(best > 100)
    best, lat0, lon0, height = best[look], lat_idx[look], lon_idx[look], elevation[look]
    lats, lons, to_lat, to_lon, found = lats[look], lons[look], lat0.copy(), lon0.copy(), np.zeros(len(look), dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            y, x = lat0 + dy, lon0 + dx
            inside = (y >= 0) & (y < ny) & (x >= 0) & (x < nx)
            there = grid[np.clip(y, 0, ny - 1), np.clip(x, 0, nx - 1)]
            km = 111 * np.hypot(y * step - 90 - lats, x * step - 180 - lons)
            delta = np.abs(there - height) + 30 * km
            better = inside & (there > _SEA) & (delta < best) & (km < 50)
            best, to_lat, to_lon = np.where(better, delta, best), np.where(better, y, to_lat), np.where(better, x, to_lon)
            found |= better
    move = found & (best <= 1500)
    lat_idx[look[move]], lon_idx[look[move]] = to_lat[move], to_lon[move]
    return lat_idx, lon_idx


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ChunkRange:
    chunk_num: int
    start: float    # Unix timestamp of first VALID step (may be after file start)
    end: float      # Unix timestamp of last step
    time_len: int   # Number of VALID timesteps (from start, not from file start)
    source: str     # "chunk" or "year"
    file_offset: int = 0  # steps from file position 0 to the first valid step


@dataclass
class ChunkIndex:
    latest_end_time: float
    resolution: float           # seconds per step
    ranges: list[ChunkRange]    # sorted ascending by start
    model: str = ""


@dataclass
class TemporalLayer:
    id: str
    model: str
    grid_mode: str
    agg: str
    windows: list[int]
    derived: bool = False
    sources: list[str] = field(default_factory=list)
    grid_step: float = 0.25
    accumulated: bool = False
    source_accumulated: list[bool] = field(default_factory=list)
    finer_model: str = ""  # used before `model` where it has data
    freezing: bool = False  # its snow depends on the place's temperature, see layer_parts
    part: str = ""


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------

def load_temporal_layers(catalog_path: str | Path) -> list[TemporalLayer]:
    """Return all temporal layers from catalog.json."""
    with open(catalog_path) as f:
        cat = json.load(f)
    category_windows: list[int] = []
    raw_layers: list[dict] = []
    for category in cat.get("categories", []):
        if category.get("id") != "temporal":
            continue
        category_windows = category.get("windows", [])
        for layer in category.get("layers", []):
            layer["_category_windows"] = category_windows
            raw_layers.append(layer)

    # Build accumulated lookup so derived layers can resolve per-source flags.
    accumulated_by_id: dict[str, bool] = {
        lyr["id"]: bool(lyr.get("accumulated", False)) for lyr in raw_layers
    }

    layers: list[TemporalLayer] = []
    for layer in raw_layers:
        windows = layer.get("windows", layer["_category_windows"])
        sources = list(layer.get("sources", []))
        layers.append(TemporalLayer(
            id=layer["id"],
            model=layer.get("model", ""),
            grid_mode=layer.get("grid_mode", "lat_asc_lon_pm180"),
            agg=layer.get("agg", "avg"),
            windows=list(windows),
            derived=bool(layer.get("derived", False)),
            sources=sources,
            grid_step=float(layer.get("grid_step", 0.25)),
            accumulated=bool(layer.get("accumulated", False)),
            source_accumulated=[accumulated_by_id.get(s, False) for s in sources],
            finer_model=layer.get("finer_model", ""),
            freezing=bool(layer.get("freezing", False)),
        ))
    return layers


# ---------------------------------------------------------------------------
# Pure math: grid indexing
# ---------------------------------------------------------------------------

def grid_indices(
    lat: float,
    lon: float,
    ny: int,
    nx: int,
    mode: str,
    step: float = 0.25,
) -> tuple[int, int]:
    """Map (lat, lon) to (lat_idx, lon_idx) for a given ERA5 grid mode.

    Modes:
        lat_asc_lon_pm180  — latitude ascending, longitude -180..+180
        lat_asc_lon_360    — latitude ascending, longitude 0..360
        lat_desc_lon_pm180 — latitude descending, longitude -180..+180
        lat_desc_lon_360   — latitude descending, longitude 0..360
    """
    if mode == "lat_asc_lon_360":
        li = int(round((lat + 90.0) / step))
        lo = int(round((lon % 360.0) / step))
    elif mode == "lat_asc_lon_pm180":
        li = int(round((lat + 90.0) / step))
        lo = int(round((lon + 180.0) / step))
    elif mode == "lat_desc_lon_360":
        li = int(round((90.0 - lat) / step))
        lo = int(round((lon % 360.0) / step))
    else:  # lat_desc_lon_pm180
        li = int(round((90.0 - lat) / step))
        lo = int(round((lon + 180.0) / step))
    return max(0, min(li, ny - 1)), max(0, min(lo, nx - 1))


def _grid_indices_batch(
    lats: np.ndarray,
    lons: np.ndarray,
    ny: int,
    nx: int,
    mode: str,
    step: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised version of grid_indices for arrays."""
    if mode == "lat_asc_lon_360":
        lat_idx = np.rint((lats + 90.0) / step).astype(np.int32)
        lon_idx = np.rint((np.mod(lons, 360.0)) / step).astype(np.int32)
    elif mode == "lat_asc_lon_pm180":
        lat_idx = np.rint((lats + 90.0) / step).astype(np.int32)
        lon_idx = np.rint((lons + 180.0) / step).astype(np.int32)
    elif mode == "lat_desc_lon_360":
        lat_idx = np.rint((90.0 - lats) / step).astype(np.int32)
        lon_idx = np.rint((np.mod(lons, 360.0)) / step).astype(np.int32)
    else:  # lat_desc_lon_pm180
        lat_idx = np.rint((90.0 - lats) / step).astype(np.int32)
        lon_idx = np.rint((lons + 180.0) / step).astype(np.int32)
    return np.clip(lat_idx, 0, ny - 1), np.clip(lon_idx, 0, nx - 1)


# ---------------------------------------------------------------------------
# Pure math: windowed aggregation
# ---------------------------------------------------------------------------

def window_steps(resolution: float, window_hours: tuple[int, ...]) -> dict[int, int]:
    """Convert window sizes from hours to timestep counts."""
    return {hours: int(round((hours * 3600) / resolution)) for hours in window_hours}


def window_stats_batch(
    series: np.ndarray,
    time_indices: np.ndarray,
    steps: dict[int, int],
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Compute window sums and finite-value counts for many timestamps.

    Uses prefix sums so each (observation, window) lookup is O(1).

    Args:
        series:       1-D float array (one grid cell's full time series).
        time_indices: 1-D int array of indices into series (one per observation).
        steps:        {window_hours: window_steps} from window_steps().

    Returns:
        (sums, counts) — each a dict keyed by window_hours with shape (n_obs,).
        NaN values in series are excluded from both sum and count.
    """
    finite = np.isfinite(series)
    clean = np.where(finite, series, 0.0)
    cumsum = np.cumsum(clean.astype(np.float64))
    ccount = np.cumsum(finite.astype(np.int64))

    sums: dict[int, np.ndarray] = {}
    counts: dict[int, np.ndarray] = {}

    for hours, window_len in steps.items():
        if window_len <= 0 or time_indices.size == 0:
            sums[hours] = np.full(time_indices.shape, np.nan, dtype=np.float64)
            counts[hours] = np.zeros(time_indices.shape, dtype=np.int64)
            continue

        end_idx = time_indices
        start_idx = np.clip(end_idx - (window_len - 1), 0, len(clean) - 1)

        prefix_sum = np.where(start_idx > 0, cumsum[start_idx - 1], 0.0)
        prefix_cnt = np.where(start_idx > 0, ccount[start_idx - 1], np.int64(0))
        sums[hours] = (cumsum[end_idx] - prefix_sum).astype(np.float64)
        counts[hours] = (ccount[end_idx] - prefix_cnt).astype(np.int64)

    return sums, counts


# ---------------------------------------------------------------------------
# Pure math: derived variables
# ---------------------------------------------------------------------------

def vpd_kpa(temp_c: Any, dew_c: Any) -> Any:
    """Vapour-pressure deficit (kPa) from temperature and dew-point (°C).

    VPD = e_s(temp) − e_s(dew), where e_s is the August-Roche-Magnus saturation
    vapour pressure formula. Works on scalars and numpy arrays; NaN propagates naturally.
    Coefficients (17.27, 237.3, 0.6108) from the standard Magnus approximation.
    """
    def _es(t: Any) -> Any:
        return 0.6108 * np.exp(17.27 * t / (t + 237.3))
    # A dew point above the temperature is noise; 0 then, as in the Open-Meteo API
    result = np.maximum(_es(np.asarray(temp_c, dtype=float)) - _es(np.asarray(dew_c, dtype=float)), 0)
    # Return scalar float for scalar inputs so math.isnan() works
    if result.ndim == 0:
        return float(result)
    return result


# Depth of fresh snow per mm of water, as in Open-Meteo.
_SNOW_CM_PER_MM = 0.7


def weather_code_simple(
    cloudcover: float | None,
    precipitation: float | None,
    snowfall_water_equivalent: float | None,
    model_dt_seconds: float,
    temperature_2m: float | None = None,
) -> int | None:
    """Derive simplified WMO weather code from 1-timestep aggregates.

    Thresholds and code table adapted from Open-Meteo (WeatherCode.swift):
      Zippenfenig, P. Open-Meteo.com Weather API [Computer software].
      https://doi.org/10.5281/zenodo.7970649 | https://github.com/open-meteo/open-meteo
    Upstream references cited by Open-Meteo:
      Hoffmann (2008) COSMO Newsletter No. 6 — http://www.cosmo-model.org/content/model/documentation/newsLetters/newsLetter06/cnl6_hoffmann.pdf
      DWD Promet 28(1/2) — https://www.dwd.de/DE/leistungen/pbfb_verlag_promet/pdf_promethefte/28_1_2_pdf.pdf

    Args:
        cloudcover:               Cloud cover percent (0–100).
        precipitation:            Precipitation (mm, snowfall included) over model_dt_seconds.
        snowfall_water_equivalent: Snowfall water equivalent (mm) over model_dt_seconds.
        model_dt_seconds:         Timestep length in seconds (e.g. 3600 for 1h).
        temperature_2m:           Air temperature (°C). When provided, there is no snow at
                                  0°C and above, so the precipitation decides, and rain
                                  codes 61/63/65 → snow below 0°C.

    Returns:
        WMO code (int) or None if any core input is null/NaN.

    Code table:
        Snow:  71 slight / 73 moderate / 75 heavy
        Rain:  51 / 53 / 55 slight–heavy drizzle; 61 / 63 / 65 slight–heavy rain
        Cloud: 0 clear / 1 mainly clear / 2 partly cloudy / 3 overcast
    """
    if not all(
        v is not None and np.isfinite(float(v))
        for v in (cloudcover, precipitation, snowfall_water_equivalent)
    ):
        return None

    dt_hours = model_dt_seconds / 3600.0
    swe = float(snowfall_water_equivalent)
    if temperature_2m is not None and float(temperature_2m) >= 0:
        swe = 0.0
    snow_cm_h = swe * _SNOW_CM_PER_MM / dt_hours

    if 0.01 <= snow_cm_h < 0.2:
        code = 71
    elif 0.2 <= snow_cm_h < 0.8:
        code = 73
    elif snow_cm_h >= 0.8:
        code = 75
    else:
        rain_mm_h = float(precipitation) / dt_hours
        if 0.01 <= rain_mm_h < 0.5:
            code = 51
        elif 0.5 <= rain_mm_h < 1.0:
            code = 53
        elif 1.0 <= rain_mm_h < 1.3:
            code = 55
        elif 1.3 <= rain_mm_h < 2.5:
            code = 61
        elif 2.5 <= rain_mm_h < 7.6:
            code = 63
        elif rain_mm_h >= 7.6:
            code = 65
        else:
            cc = float(cloudcover)
            if cc < 20.0:
                code = 0
            elif cc < 50.0:
                code = 1
            elif cc < 80.0:
                code = 2
            else:
                code = 3

    if temperature_2m is not None and np.isfinite(float(temperature_2m)):
        if float(temperature_2m) < 0:
            if code == 65:
                code = 75
            elif code == 63:
                code = 73
            elif code == 61:
                code = 71

    return code


def weather_code_array(
    cloud: np.ndarray,
    precip: np.ndarray,
    snow: np.ndarray,
    resolution: float,
    temp: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized per-timestep weather codes (NaN where any input is non-finite).

    Same code table and citations as weather_code_simple; uses np.select for speed.
    When temp is provided, there is no snow at 0°C and above; below, rain codes
    61/63/65 → snow. Drizzle codes are unaffected.
    """
    c = np.asarray(cloud, dtype=float)
    p = np.asarray(precip, dtype=float)
    s = np.asarray(snow, dtype=float)
    if temp is not None:
        s = np.where(np.asarray(temp, dtype=float) >= 0, s * 0, s)  # * 0 keeps NaN
    dt_hours = resolution / 3600.0
    snow_cm_h = s * _SNOW_CM_PER_MM / dt_hours
    rain_mm_h = p / dt_hours
    valid = np.isfinite(c) & np.isfinite(p) & np.isfinite(s)
    result = np.select(
        [
            ~valid,
            snow_cm_h >= 0.8,
            snow_cm_h >= 0.2,
            snow_cm_h >= 0.01,
            rain_mm_h >= 7.6,
            rain_mm_h >= 2.5,
            rain_mm_h >= 1.3,
            rain_mm_h >= 1.0,
            rain_mm_h >= 0.5,
            rain_mm_h >= 0.01,
            c >= 80.0,
            c >= 50.0,
            c >= 20.0,
        ],
        [np.nan, 75.0, 73.0, 71.0, 65.0, 63.0, 61.0, 55.0, 53.0, 51.0, 3.0, 2.0, 1.0],
        default=0.0,
    )
    if temp is not None:
        t = np.asarray(temp, dtype=float)
        cold = np.isfinite(t) & (t < 0)
        result = np.where(cold & (result == 65), 75, result)
        result = np.where(cold & (result == 63), 73, result)
        result = np.where(cold & (result == 61), 71, result)
    return result


# ---------------------------------------------------------------------------
# Getting the needed parts of weather files.
#
# A year of one variable is about 4 GB for the whole globe, and the observations
# need a few percent of it. Inside a file the unit is a block: _BLOCK neighbouring
# cells, compressed together, all hours of a block one after the other. So the
# byte ranges of all needed blocks are looked up first, then requested together,
# and written to the same place in a sparse local copy, which the .om reader opens
# like the full file (fetch_blocks). Asking the reader for the blocks over the
# network instead takes several round trips per block, one by one.
#
# A sparse copy reads as zeros where nothing was fetched, so the blocks it has are
# listed next to it, and SeriesReader refuses any other.
#
# The rebuild keeps the copies in its cache folder until no layer needs them, an
# upload in a folder of its own until it is done. Files that the weather job has
# whole (about the last year) aren't downloaded again.
# ---------------------------------------------------------------------------

_BUCKET_URL = "https://openmeteo.s3.amazonaws.com/data"

# Grid cells per compressed block, along longitude
_BLOCK = 6
_MAX_CELLS = 10_000  # more than a row of any grid has
_BLOCK_ID = 10_000  # block id: latitude index * _BLOCK_ID + longitude index // _BLOCK

# Requests at the same time, over all files
FETCH_WORKERS = int(os.environ.get("TEMPORAL_FETCH_WORKERS", "256"))
_FETCH_ATTEMPTS = 4
_FETCH_RETRY_WAIT_S = 1.0
# Unneeded bytes between two ranges that are cheaper to read than a second request
_MERGE_GAP = 64 << 10
_MAX_REQUEST = 8 << 20
_WRITE_BYTES = 256 << 20   # held in memory before they are written, about
_WRITE_REQUESTS = 4096
# The latest files are replaced by newer ones of the same name, older ones aren't
_FINAL_FILE_AGE_S = 7 * 86400
_FILE_END = 4 << 10        # more than the description of the array behind the offset table

# Whole weather files of the weather job (scripts/build_temporal.py)
WEATHER_JOB_DIR = Path(load_config("global").temporal_raster_out_dir).parent / "chunks" / "chunks"

_file_locks: WeakValueDictionary[str, threading.Lock] = WeakValueDictionary()
_file_locks_lock = threading.Lock()


@functools.cache
def _bucket() -> Any:
    """The public bucket over plain HTTPS. The S3 client takes three times the CPU
    per request, and thereby three times as long."""
    async def client(loop: Any = None, **kwargs: Any) -> aiohttp.ClientSession:
        return aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=FETCH_WORKERS),
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=60), **kwargs,
        )
    return fsspec.filesystem("https", get_client=client, skip_instance_cache=True)


def _file_lock(path: Path) -> threading.Lock:
    with _file_locks_lock:
        lock = _file_locks.get(str(path))
        if lock is None:
            lock = _file_locks[str(path)] = threading.Lock()
        return lock


def _retry(read: Callable):
    for attempt in range(_FETCH_ATTEMPTS):
        try:
            return read()
        except Exception:
            if attempt == _FETCH_ATTEMPTS - 1:
                raise
            time.sleep(_FETCH_RETRY_WAIT_S * 2**attempt)


class _WouldReadError(Exception):
    pass


class _OffsetTable:
    """Where the blocks of a remote .om file are stored.

    The offsets are in a compressed table behind the data. Decoding it is left to
    the .om reader: it gets this object as its file system, which answers with what
    it holds of the table and otherwise only notes the byte range asked for."""

    def __init__(self, fs: Any, path: str, size: int) -> None:
        self._fs, self._path, self._size = fs, path, size
        end = max(0, size - _FILE_END)
        self.held: dict[int, bytes] = {end: _retry(lambda: fs.cat_file(path, start=end, end=size))}
        self._starts = [end]
        self._asked: tuple[int, int] | None = None
        self._data_end = 0
        self._reader = OmFileReader.from_fsspec(self, path)
        self.shape = tuple(self._reader.shape)
        chunks = tuple(self._reader.chunks)
        if chunks[:2] != (1, _BLOCK):
            raise ValueError(f"{path}: blocks of {chunks[:2]} cells, expected (1, {_BLOCK})")
        # Whatever is read first is the start of the table; data ends there.
        self._data_end = size
        self._data_end = self._where(0, 0, 0)[0]

    def size(self, _path: str) -> int:
        return self._size

    def cat_file(self, path: str, start: int, end: int) -> bytes:
        if start >= self._data_end:
            for at in reversed(self._starts[:bisect_right(self._starts, start)]):
                if end <= at + len(self.held[at]):
                    return self.held[at][start - at:end - at]
        self._asked = (start, end)
        raise _WouldReadError

    def _where(self, lat: int, block: int, hour: int) -> tuple[int, int]:
        self._asked, error = None, None
        lons = slice(block * _BLOCK, min((block + 1) * _BLOCK, self.shape[1]))
        try:
            self._reader[lat, lons, slice(hour, hour + 1)]
        except Exception as exc:
            error = exc
        if self._asked is None:
            raise RuntimeError(f"no byte range for block {lat},{block} hour {hour}: {error!r}")
        return self._asked

    def byte_ranges(self, blocks: np.ndarray) -> np.ndarray:
        """(blocks, 2): first and last + 1 byte of each block, all hours. Gets the
        parts of the table that takes, which are then in `held`."""
        last_hour = self.shape[2] - 1
        for _ in range(4):
            asked = np.array([
                (self._where(lat, block, 0), self._where(lat, block, last_hour))
                for lat, block in (divmod(i, _BLOCK_ID) for i in blocks.tolist())
            ], dtype=np.int64).reshape(-1, 2)
            of_table = asked[asked[:, 0] >= self._data_end]
            if not len(of_table):
                return np.column_stack([asked[::2, 0], asked[1::2, 1]])
            requests = _merge_ranges(np.unique(of_table, axis=0))
            self.held.update(zip((start for start, _ in requests), _get_ranges(self._fs, self._path, requests)))
            self._starts = sorted(self.held)
        raise RuntimeError(f"{self._path}: can't find the offsets of its blocks")


def _merge_ranges(ranges: np.ndarray) -> list[tuple[int, int]]:
    """Requests that cover the ranges, close ones together."""
    merged: list[tuple[int, int]] = []
    for start, end in ranges[np.argsort(ranges[:, 0])].tolist():
        if merged and start - merged[-1][1] <= _MERGE_GAP and end - merged[-1][0] <= _MAX_REQUEST:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _get_ranges(fs: Any, path: str, ranges: list[tuple[int, int]]) -> list[bytes]:
    """The bytes of every range. Those that fail are asked for again."""
    got: list[Any] = [None] * len(ranges)
    todo = list(range(len(ranges)))
    for attempt in range(_FETCH_ATTEMPTS + 2):
        if attempt:
            time.sleep(_FETCH_RETRY_WAIT_S * 2**attempt)
        parts = fs.cat_ranges(
            [path] * len(todo), [ranges[i][0] for i in todo], [ranges[i][1] for i in todo],
            batch_size=FETCH_WORKERS, on_error="return",
        )
        failed, error = [], None
        for i, part in zip(todo, parts):
            if isinstance(part, bytes) and len(part) == ranges[i][1] - ranges[i][0]:
                got[i] = part
            else:
                failed.append(i)
                error = part if isinstance(part, Exception) else OSError(f"got {len(part)} bytes")
        if not failed:
            return got
        todo = failed
    raise RuntimeError(f"{path}: {len(todo)} of {len(ranges)} byte ranges failed") from error


def blocks_dir(cache_dir: str) -> Path:
    return Path(cache_dir) / "blocks"


def _kept_blocks(folder: Path, name: str) -> tuple[np.ndarray, str, bool]:
    """(ids of the blocks in a local copy, version of the file they are from,
    whether that is the final one)"""
    try:
        with np.load(folder / f"{name}.npz") as kept:
            return kept["blocks"], str(kept["version"]), bool(kept["final"])
    except FileNotFoundError:
        return np.empty(0, dtype=np.int64), "", False


def _save_kept_blocks(folder: Path, name: str, blocks: np.ndarray, version: str, final: bool) -> None:
    tmp = folder / f"{name}.npz.tmp"
    with tmp.open("wb") as f:
        np.savez(f, blocks=blocks, version=version, final=final)
    tmp.replace(folder / f"{name}.npz")


def _link_whole_file(size: int, modified: float, target: Path) -> bool:
    """Use the weather job's copy of a file, if it has this version of it. A link,
    as the job may replace or remove its own at any time."""
    source, tmp = WEATHER_JOB_DIR / target.name, target.with_suffix(".tmp")
    try:
        found = source.stat()
        if found.st_size != size or found.st_mtime < modified:
            return False
        tmp.unlink(missing_ok=True)
        tmp.hardlink_to(source)
    except OSError:  # none, or on another disk
        return False
    tmp.replace(target)
    return True


def _write_batches(requests: list[tuple[int, int]]) -> Iterator[list[tuple[int, int]]]:
    batch, held = [], 0
    for start, end in requests:
        batch.append((start, end))
        held += end - start
        if held >= _WRITE_BYTES or len(batch) >= _WRITE_REQUESTS:
            yield batch
            batch, held = [], 0
    if batch:
        yield batch


def fetch_blocks(name: str, url: str, blocks: np.ndarray, cache_dir: str) -> int:
    """Add the given blocks of a weather file to its local copy (see above).
    Returns the bytes downloaded."""
    folder = blocks_dir(cache_dir)
    fs = _bucket()
    target = folder / f"{name}.om"
    downloaded = 0
    with _file_lock(target):
        folder.mkdir(parents=True, exist_ok=True)
        for _ in range(_FETCH_ATTEMPTS):
            kept, version, final = _kept_blocks(folder, name)
            if final and target.exists() and not len(np.setdiff1d(blocks, kept)):
                return downloaded
            # One copy never mixes two versions of a file.
            info = _retry(lambda: fs.info(url))
            size, modified = info["size"], parsedate_to_datetime(info["Last-Modified"]).timestamp()
            final = time.time() - modified > _FINAL_FILE_AGE_S
            same = version == info["ETag"] and target.exists()
            wanted = np.setdiff1d(blocks, kept) if same else np.union1d(blocks, kept)
            if not len(wanted):
                return downloaded
            if not same and _link_whole_file(size, modified, target):
                ny, nx = OmFileReader(str(target)).shape[:2]
                everything = np.add.outer(np.arange(ny) * _BLOCK_ID, np.arange(-(-nx // _BLOCK))).ravel()
                _save_kept_blocks(folder, name, everything, info["ETag"], final)
                return downloaded
            offsets = _OffsetTable(fs, url, size)
            requests = _merge_ranges(offsets.byte_ranges(wanted))
            # Running workers may have the copy open: only add to it, or replace it.
            out = target if same else target.with_suffix(".tmp")
            with out.open("r+b" if same else "wb") as f:
                if not same:
                    f.truncate(size)
                for position, table in offsets.held.items():
                    f.seek(position)
                    f.write(table)
                for batch in _write_batches(requests):
                    for (start, _), data in zip(batch, _get_ranges(fs, url, batch)):
                        f.seek(start)
                        f.write(data)
                        downloaded += len(data)
            if not final and _retry(lambda: fs.info(url))["ETag"] != info["ETag"]:
                (folder / f"{name}.npz").unlink(missing_ok=True)  # replaced meanwhile
                blocks = np.union1d(blocks, kept)
                continue
            if not same:
                out.replace(target)
            _save_kept_blocks(folder, name, np.union1d(kept, wanted), info["ETag"], final)
            return downloaded
    raise RuntimeError(f"{url} kept changing while it was read")


def open_blocks(name: str, cache_dir: str) -> tuple[OmFileReader, np.ndarray]:
    """Reader for a local copy, and the ids of the blocks it has, ascending."""
    folder = blocks_dir(cache_dir)
    kept, _, _ = _kept_blocks(folder, name)  # before the copy, which is replaced first
    return OmFileReader(str(folder / f"{name}.om")), kept


def drop_blocks(cache_dir: str, model: str, variables: Iterable[str]) -> int:
    """Delete the local copies of these variables. Returns the bytes freed."""
    freed = 0
    for var in variables:
        for prefix in ("chunk_", "year_"):
            for file in blocks_dir(cache_dir).glob(f"{model}_{var}_{prefix}*"):
                found = file.stat()
                freed += found.st_blocks * 512 if found.st_nlink == 1 else 0
                file.unlink(missing_ok=True)
    return freed


# ---------------------------------------------------------------------------
# S3 helpers
# ---------------------------------------------------------------------------

def _open_s3_json(uri: str) -> dict[str, Any] | None:
    try:
        with fsspec.open(uri, mode="rb", s3={"anon": True}) as fh:
            return json.loads(fh.read())
    except Exception:
        return None


def _parse_s3_time(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        try:
            return float(text)
        except ValueError:
            pass
        try:
            if text.endswith("Z"):
                text = text[:-1] + "+00:00"
            return datetime.fromisoformat(text).timestamp()
        except ValueError:
            return None
    return None


def _chunk_filename(chunk_entry: ChunkRange) -> str:
    if chunk_entry.source == "year":
        return f"year_{chunk_entry.chunk_num}.om"
    return f"chunk_{chunk_entry.chunk_num}.om"


class _CachedOmReader:
    """Thin wrapper around OmFileReader that carries a cache key.

    OmFileReader is a C extension and doesn't support arbitrary attribute
    assignment, so we wrap it to attach the local file path for _unpacked_day.
    """
    __slots__ = ("_reader", "_ww_key", "shape")

    def __init__(self, reader: OmFileReader, key: str) -> None:
        self._reader = reader
        self._ww_key = key
        self.shape = reader.shape

    def read_array(self, idx: tuple) -> object:
        return self._reader.read_array(idx)


# When set, accumulate_raster downloads chunks here before reading (faster for large grids).
_RASTER_CHUNK_CACHE_DIR: str | None = None

# Per-file locks so concurrent workers don't race to download the same chunk.
_DOWNLOAD_CHUNK_LOCKS: dict[str, threading.Lock] = {}
_DOWNLOAD_CHUNK_LOCKS_MX = threading.Lock()

# Hours a request may span to be read by way of unpacked days
_MAX_DAY_READ_H = 48
# Values held at once by a read, per source
_BLOCK_VALUES = 16_000_000
_day_locks: defaultdict[str, threading.Lock] = defaultdict(threading.Lock)
_day_files_used: set[str] = set()


def _unpacked_day(reader: _CachedOmReader, day: int) -> np.ndarray:
    """(24, ny, nx) of a file's nth 24 hours, kept on disk.

    A weather file stores all hours of a place together, so one hour of the
    globe takes as long to read as all of the file. The windows move by an hour
    at a time: the other hours of a day are what the next runs need."""
    source = Path(reader._ww_key)
    ny, nx, n = reader.shape
    first, last = day * 24, min((day + 1) * 24, n)
    folder = source.parent.parent / "days"
    # The latest files are replaced by newer ones of the same name
    target = folder / f"{source.name}.{source.stat().st_mtime_ns}.{day}.npy"
    with _DOWNLOAD_CHUNK_LOCKS_MX:
        lock = _day_locks[target.name]
        _day_files_used.add(target.name)
    with lock:
        if not target.exists():
            folder.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".tmp")
            out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(last - first, ny, nx))
            step = max(1, _BLOCK_VALUES // (nx * (last - first)))
            for row in range(0, ny, step):
                rows = slice(row, min(row + step, ny))
                out[:, rows] = np.moveaxis(np.asarray(reader.read_array((rows, slice(0, nx), slice(first, last)))), 2, 0)
            out.flush()
            del out
            tmp.replace(target)
    return np.load(target, mmap_mode="r")


def remove_unused_days(cache_dir: Path) -> None:
    """Remove the unpacked days that this process had no use for."""
    for path in (cache_dir / "days").glob("*"):
        if path.name not in _day_files_used:
            path.unlink(missing_ok=True)


def _read_rows(reader: OmFileReader, rows: slice, t0: int, t1: int, by_day: bool) -> np.ndarray:
    """(rows, nx, t1 - t0), or fewer hours if the file ends before."""
    if not by_day or getattr(reader, "_ww_key", None) is None:
        return np.asarray(reader.read_array((rows, slice(0, reader.shape[1]), slice(t0, t1))), dtype=np.float64)
    t1 = min(t1, reader.shape[2])
    days = [
        _unpacked_day(reader, day)[max(t0 - day * 24, 0):t1 - day * 24, rows]
        for day in range(t0 // 24, (t1 - 1) // 24 + 1)
    ]
    if not days:
        return np.empty((rows.stop - rows.start, reader.shape[1], 0))
    return np.moveaxis(np.concatenate(days), 0, 2).astype(np.float64)


def set_raster_chunk_cache(path: str) -> None:
    global _RASTER_CHUNK_CACHE_DIR
    Path(path).mkdir(parents=True, exist_ok=True)
    _RASTER_CHUNK_CACHE_DIR = path


def _open_chunk(entry: ChunkRange, model: str, variable: str, n_steps: int = -1) -> OmFileReader:
    """Return an OmFileReader for the chunk, attaching _ww_key for _unpacked_day.

    If _RASTER_CHUNK_CACHE_DIR is set, downloads to disk first (fast local reads).
    Already-cached files are reused without re-downloading.
    Falls back to HTTP range requests when no cache dir is set.
    """
    if _RASTER_CHUNK_CACHE_DIR is not None:
        filename = _chunk_filename(entry)
        target = Path(_RASTER_CHUNK_CACHE_DIR) / "chunks" / f"{model}_{variable}_{filename}"
        if not target.exists():
            _download_chunk(entry, model, variable, _RASTER_CHUNK_CACHE_DIR)
        return _CachedOmReader(OmFileReader(str(target)), str(target))

    filename = _chunk_filename(entry)
    path = f"openmeteo/data/{model}/{variable}/{filename}"
    fs = fsspec.filesystem("s3", anon=True)
    return OmFileReader.from_fsspec(fs, path)


def _download_chunk(
    chunk_entry: ChunkRange,
    model: str,
    variable: str,
    cache_dir: str,
    *,
    check_freshness: bool = False,
) -> Path:
    """Download a single .om chunk to local disk via fsspec and return the path.

    Uses per-file locking so concurrent workers don't race to download the same
    file, and writes via a .tmp rename so readers never see a partial file.

    When check_freshness=True and the file is already cached, a cheap S3 HEAD
    request compares LastModified against the local mtime. If S3 is newer the
    local copy is deleted so the file is re-downloaded. Use this for frontier
    chunks (the rolling chunk that Open-Meteo rewrites on each GFS cycle).
    """
    filename = _chunk_filename(chunk_entry)
    uri = f"s3://openmeteo/data/{model}/{variable}/{filename}"

    dest_dir = Path(cache_dir) / "chunks"
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / f"{model}_{variable}_{filename}"

    if target.exists():
        if check_freshness:
            try:
                fs = fsspec.filesystem("s3", anon=True)
                s3_mtime = fs.info(uri).get("LastModified")
                if s3_mtime is not None:
                    local_mtime = datetime.fromtimestamp(target.stat().st_mtime, tz=UTC)
                    if s3_mtime > local_mtime:
                        target.unlink(missing_ok=True)
                    else:
                        return target
                else:
                    return target
            except Exception:
                return target  # HEAD failed — use cached copy
        else:
            return target

    key = str(target)
    with _DOWNLOAD_CHUNK_LOCKS_MX:
        if key not in _DOWNLOAD_CHUNK_LOCKS:
            _DOWNLOAD_CHUNK_LOCKS[key] = threading.Lock()
        lock = _DOWNLOAD_CHUNK_LOCKS[key]

    with lock:
        if target.exists():
            return target
        tmp = target.with_suffix(".tmp")
        fs = fsspec.filesystem("s3", anon=True)
        fs.get(uri, str(tmp))
        tmp.rename(target)

    return target


# ---------------------------------------------------------------------------
# Chunk index (S3 metadata only — no .om downloads)
# ---------------------------------------------------------------------------

_CHUNK_INDEX_CACHE: dict[tuple[str, str], ChunkIndex] = {}


def build_chunk_index(
    model: str,
    variable: str,
    *,
    min_date: str | None = None,
) -> ChunkIndex:
    """Build a time-ordered index of all .om files for a model/variable.

    Fetches only meta.json and the S3 directory listing; does not download
    any .om data.
    """
    cache_key = (model, variable)
    cached = _CHUNK_INDEX_CACHE.get(cache_key)
    if cached is not None:
        return cached

    meta_uri = f"s3://openmeteo/data/{model}/static/meta.json"
    meta = _open_s3_json(meta_uri) or {}
    end_time = _parse_s3_time(meta.get("data_end_time"))
    resolution = float(_parse_s3_time(meta.get("temporal_resolution_seconds")) or 3600.0)
    chunk_time_len = meta.get("chunk_time_length")
    if not isinstance(chunk_time_len, (int, float)):
        chunk_time_len = None

    if end_time is None:
        raise RuntimeError(f"Missing data_end_time in static/meta.json for {model}")

    fs = fsspec.filesystem("s3", anon=True)
    base = f"s3://openmeteo/data/{model}/{variable}"
    listing = fs.ls(base)

    chunk_nums: list[int] = []
    year_files: list[int] = []
    for item in listing:
        leaf = (item.get("name") if isinstance(item, dict) else item).split("/")[-1]
        if leaf.startswith("chunk_") and leaf.endswith(".om"):
            try:
                chunk_nums.append(int(leaf[6:-3]))
            except ValueError:
                pass  # ignore malformed chunk filenames from directory listings
        elif leaf.startswith("year_") and leaf.endswith(".om"):
            try:
                year_files.append(int(leaf[5:-3]))
            except ValueError:
                pass  # ignore malformed year filenames; only numeric suffixes are valid

    ranges: list[ChunkRange] = []

    # chunk_* files: epoch-aligned formula — chunk_N starts at N * chunk_time_len * resolution
    if chunk_nums:
        for chunk_num in sorted(chunk_nums, reverse=True):
            if chunk_time_len is not None:
                tlen = int(chunk_time_len)
            else:
                # Fall back to reading shape from the file (rare)
                uri = f"{base}/chunk_{chunk_num}.om"
                with fsspec.open(uri, mode="rb", s3={"anon": True}) as fh:
                    reader = OmFileReader(fh)
                    tlen = reader.shape[2]
            start = float(chunk_num) * float(tlen) * resolution
            end   = start + (tlen - 1) * resolution
            ranges.append(ChunkRange(
                chunk_num=chunk_num,
                start=start,
                end=end,
                time_len=tlen,
                source="chunk",
            ))

    # year_* files: calendar-aligned Jan 1 boundaries
    for year in sorted(year_files):
        start_dt = datetime(year, 1, 1, tzinfo=UTC)
        end_dt = datetime(year + 1, 1, 1, tzinfo=UTC)
        tlen = int(round((end_dt - start_dt).total_seconds() / resolution))
        start = start_dt.timestamp()
        end = start + (tlen - 1) * resolution
        ranges.append(ChunkRange(
            chunk_num=year,
            start=start,
            end=end,
            time_len=tlen,
            source="year",
        ))

    if not ranges:
        raise RuntimeError(f"No .om files found for {model}/{variable}")

    # Year files are authoritative archival data. Where a rolling chunk overlaps
    # a year file, clip the chunk's effective start to just after the year file
    # ends so searchsorted always prefers the complete year file for that period.
    year_ranges = [r for r in ranges if r.source == "year"]
    if year_ranges:
        clipped: list[ChunkRange] = []
        for r in ranges:
            if r.source != "chunk":
                clipped.append(r)
                continue
            # Find the latest year-file end that overlaps this chunk
            overlap_end = max(
                (y.end for y in year_ranges if y.start <= r.end and y.end >= r.start),
                default=None,
            )
            if overlap_end is None:
                clipped.append(r)  # no overlap — keep as-is
                continue
            new_start = overlap_end + resolution
            if new_start > r.end:
                continue  # chunk entirely within year file(s) — drop it
            new_time_idx = int(round((new_start - r.start) / resolution))
            clipped.append(ChunkRange(
                chunk_num=r.chunk_num,
                start=new_start,
                end=r.end,
                time_len=r.time_len - new_time_idx,
                source=r.source,
                file_offset=new_time_idx,
            ))
        ranges = clipped

    ranges.sort(key=lambda r: r.start)

    if min_date is not None:
        cutoff = datetime.fromisoformat(min_date).replace(tzinfo=UTC).timestamp()
        ranges = [r for r in ranges if r.end >= cutoff]

    result = ChunkIndex(
        latest_end_time=float(end_time),
        resolution=resolution,
        ranges=ranges,
        model=model,
    )
    _CHUNK_INDEX_CACHE[cache_key] = result
    return result


def _chunk_entry_for_time(idx: ChunkIndex, ts: float) -> tuple[ChunkRange | None, int]:
    """Return the ChunkRange containing ts and the file-position index within it."""
    starts: np.ndarray | None = idx.__dict__.get("_starts_cache")
    if starts is None:
        starts = np.array([r.start for r in idx.ranges], dtype=np.float64)
        idx.__dict__["_starts_cache"] = starts
    i = int(np.searchsorted(starts, ts, side="right")) - 1
    if i >= 0:
        entry = idx.ranges[i]
        if ts <= entry.end:
            return entry, int(round((ts - entry.start) / idx.resolution)) + entry.file_offset
    return None, -1


def cell_file_name(entry: ChunkRange, model: str, variable: str) -> str:
    return f"{model}_{variable}_{Path(_chunk_filename(entry)).stem}"


# ---------------------------------------------------------------------------
# Occurrence index
# ---------------------------------------------------------------------------

_OCC_INDEX_SCHEMA = pa.schema([
    pa.field("taxon_path", pa.string()),
    pa.field("row_idx", pa.int64()),
    pa.field("latitude", pa.float64()),
    pa.field("longitude", pa.float64()),
    pa.field("timestamp", pa.float64()),
    pa.field("elevation", pa.float64()),
])


def iter_occ_index_batches(index_path: Path, batch_rows: int) -> Iterable[pa.Table]:
    """Yield occurrence index batches from a parquet file written by build_occ_index."""
    pf = pq.ParquetFile(index_path)
    for batch in pf.iter_batches(batch_size=batch_rows):
        yield pa.Table.from_batches([batch]).combine_chunks()


def _scope_taxon_keys(roots: TaxonRecord | Iterable[TaxonRecord]) -> frozenset[str]:
    """taxon_keys of the given root(s) and every descendant, resolved from
    the in-memory catalog and unioned across roots (independent taxonomy
    roots are disjoint subtrees by construction, so no cross-root dedup
    concerns).

    Occurrence rows carry only taxon_key, not a path — a taxon's ancestry
    already lives once in the catalog, so subtree scoping is a membership
    check against this key set rather than a stored-path prefix match.
    """
    if isinstance(roots, dict):
        roots = (roots,)
    catalog = load_catalog()
    keys: set[str] = set()
    for root in roots:
        prefix = root["path"]
        keys.update(
            str(t["taxon_key"]) for t in catalog.values()
            if t["path"] == prefix or t["path"].startswith(prefix + "/")
        )
    return frozenset(keys)


def _occ_valid_mask(
    df: Any,
    schema_names: set[str],
    cutoff: float | None,
    scope_keys: frozenset[str],
    skip_if_cols: list[list[str]] | None,
    occ_path: Path,
) -> tuple[np.ndarray, int]:
    """Boolean mask over the whole occurrences table: in-scope, valid, not-already-done.

    Row positions in the returned mask are global positions in occ_path — the
    caller must read the WHOLE file (no row-level filter pushed into the read)
    for those positions to remain valid for a later write-back pass.
    """
    valid = (
        df[_TIME_COL].notna() & df[_LAT_COL].notna() & df[_LON_COL].notna()
        & df["taxon_key"].astype(str).isin(scope_keys)
    )
    if cutoff is not None:
        valid &= df[_TIME_COL] >= cutoff

    total_skipped = 0
    if skip_if_cols:
        all_skip_cols = list({c for group in skip_if_cols for c in group})
        present_set = {c for c in all_skip_cols if c in schema_names}
        if present_set:
            skip_table = pq.read_table(occ_path, columns=list(present_set))
            # A row is skippable only when ALL layer groups are complete.
            # Within each group: done = all columns non-null (AND).
            # Across groups: skippable = all groups done (AND).
            # NaN is a real float value in Arrow so is_null returns False —
            # NaN sentinels ("tried, no coverage") correctly count as done.
            already_done = np.ones(len(df), dtype=bool)
            for group in skip_if_cols:
                present_g = [c for c in group if c in present_set]
                if len(present_g) < len(group):
                    # Layer columns absent — not yet enriched, include all rows
                    already_done[:] = False
                    break
                layer_done = np.ones(len(df), dtype=bool)
                for c in present_g:
                    layer_done &= np.asarray(pc.invert(pc.is_null(skip_table.column(c))))
                already_done &= layer_done
            total_skipped = int((already_done & valid).sum())
            valid &= ~already_done

    return np.asarray(valid.to_numpy()), total_skipped


def build_occ_index(
    root_taxon_id: str,
    data_root: str,
    occ_filename: str,
    index_path: Path,
    min_date: str | None = None,
    skip_if_cols: list[list[str]] | None = None,
) -> int:
    """Scan the consolidated occurrences file and write a flat index to disk.

    Reads occurrences.parquet once in full (column-projected), masks down to
    the requested taxon subtree + validity + not-already-done, and writes the
    result as a single-file index — every row's ``row_idx`` is its position in
    the *whole* occurrences file, which stays valid until the run's updates are applied to it at the end
    (apply_staged_updates).

    skip_if_cols: list of per-layer column groups. A row is excluded only when
    every group is fully non-null (i.e. every active layer is already enriched
    for that row). Rows needing enrichment for any one layer are included.

    Single-root only (unlike build_per_layer_occ_indices below) — no
    production call site needs multiple roots here today; generalize if one
    shows up.
    """
    root = get_taxon_by_id(root_taxon_id)
    if root is None:
        raise RuntimeError(f"Unknown root taxon {root_taxon_id}")

    cutoff = (
        datetime.fromisoformat(min_date).replace(tzinfo=UTC).timestamp()
        if min_date is not None
        else None
    )

    occ_path = Path(data_root) / "taxonomy" / occ_filename
    t0 = time.monotonic()
    total_rows = 0

    with pq.ParquetWriter(index_path, _OCC_INDEX_SCHEMA) as writer:
        if occ_path.exists():
            schema = pq.read_schema(occ_path)
            schema_names = set(schema.names)
            read_cols = [_LAT_COL, _LON_COL, _TIME_COL, "taxon_key"]
            has_elev = "elevation" in schema_names
            if has_elev:
                read_cols.append("elevation")
            df = pq.read_table(occ_path, columns=read_cols).to_pandas()

            valid, total_skipped = _occ_valid_mask(
                df, schema_names, cutoff, _scope_taxon_keys(root), skip_if_cols, occ_path
            )

            row_idx = np.nonzero(valid)[0].astype(np.int64)
            if row_idx.size:
                times = df.loc[valid, _TIME_COL].to_numpy(dtype=np.float64)
                lats = df.loc[valid, _LAT_COL].to_numpy(dtype=np.float64)
                lons = df.loc[valid, _LON_COL].to_numpy(dtype=np.float64)
                elevs = (
                    df.loc[valid, "elevation"].to_numpy(dtype=np.float64)
                    if has_elev
                    else np.full(len(row_idx), np.nan)
                )
                writer.write_table(pa.table({
                    "taxon_path": pa.array([str(occ_path)] * len(row_idx), type=pa.string()),
                    "row_idx":    pa.array(row_idx,  type=pa.int64()),
                    "latitude":   pa.array(lats,     type=pa.float64()),
                    "longitude":  pa.array(lons,     type=pa.float64()),
                    "timestamp":  pa.array(times,    type=pa.float64()),
                    "elevation":  pa.array(elevs,    type=pa.float64()),
                }))
            total_rows = int(row_idx.size)
        else:
            total_skipped = 0

    elapsed = time.monotonic() - t0
    print(
        f"[occ_index] done: found={total_rows}  "
        f"skipped={total_skipped}  elapsed={elapsed:.1f}s"
    )
    return total_rows


_OCC_INDEX_DUCKDB_SPILL_DIR = Path("data/tmp/duckdb_spill")
_OCC_INDEX_DUCKDB_MEMORY_LIMIT = DUCKDB_MEMORY_LIMIT


def _occ_index_duckdb_connect() -> duckdb.DuckDBPyConnection:
    _OCC_INDEX_DUCKDB_SPILL_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"PRAGMA memory_limit='{_OCC_INDEX_DUCKDB_MEMORY_LIMIT}'")
    con.execute(f"PRAGMA temp_directory='{_OCC_INDEX_DUCKDB_SPILL_DIR.as_posix()}'")
    con.execute("PRAGMA preserve_insertion_order=false")
    con.execute("PRAGMA threads=6")
    return con


def _sort_occ_index(con: duckdb.DuckDBPyConnection, source: Path, dest: Path, step: float, bit: int) -> None:
    con.execute(f"""
        COPY (
            SELECT * EXCLUDE (needs) FROM read_parquet('{source.as_posix()}')
            WHERE needs & {bit} <> 0
            ORDER BY round(latitude / {step}), round(longitude / {step * _BLOCK}), longitude, "timestamp"
        ) TO '{dest.as_posix()}' (FORMAT PARQUET, ROW_GROUP_SIZE 500000)
    """)


def build_per_layer_occ_indices(
    root_taxon_ids: str | Iterable[str],
    data_root: str,
    occ_filename: str,
    layers: list[TemporalLayer],
    index_paths: dict[str, Path],
    min_date: str | None = None,
) -> dict[str, int]:
    """Single occurrences-file scan; writes one occ_index file per layer in index_paths.

    A row is written to a layer's index only when that layer still has null
    columns for that row — already-enriched rows are never re-processed.
    Row positions are global positions in occ_path (see build_occ_index).
    Returns {layer_id: n_obs}.

    Accepts one or more root taxon ids — independent taxonomy roots (e.g.
    Plantae + Fungi) are scanned together in this one pass, with descendant
    scoping unioned across all of them (see _scope_taxon_keys). Raises if
    ANY given root id is unknown, matching this function's existing
    single-root strictness.

    DuckDB does the whole scan: pq.read_table(...).to_pandas() on every
    skip-check column across every layer OOM-killed in practice on the real
    ~60M-row, ~180-column occurrences.parquet. The rows are written once, with
    a bit per layer that still needs them, rather than once per layer.
    file_row_number is the row's position in the file whatever order several
    threads return the rows in, and each index is sorted by place afterwards.
    """
    if not layers:
        return {}

    if isinstance(root_taxon_ids, str):
        root_taxon_ids = (root_taxon_ids,)
    roots = []
    for root_taxon_id in root_taxon_ids:
        root = get_taxon_by_id(root_taxon_id)
        if root is None:
            raise RuntimeError(f"Unknown root taxon {root_taxon_id}")
        roots.append(root)

    cutoff = (
        datetime.fromisoformat(min_date).replace(tzinfo=UTC).timestamp()
        if min_date is not None
        else None
    )

    occ_path = Path(data_root) / "taxonomy" / occ_filename
    counts: dict[str, int] = {layer.id: 0 for layer in layers}

    per_layer_cols: dict[str, list[str]] = {
        layer.id: [f"{layer.id}_{layer.agg}_{w}h" for w in layer.windows]
        for layer in layers
    }
    t0 = time.monotonic()
    for layer in layers:
        # Not written over: a stopped run leaves these as links to one file.
        index_paths[layer.id].unlink(missing_ok=True)
        pq.write_table(_OCC_INDEX_SCHEMA.empty_table(), index_paths[layer.id])

    if occ_path.exists():
        schema_names = set(pq.read_schema(occ_path).names)

        elevation = "coalesce(elevation::DOUBLE, 'nan')" if "elevation" in schema_names else "'nan'::DOUBLE"

        def missing(layer: TemporalLayer) -> str:
            cols = per_layer_cols[layer.id]
            if not cols or not schema_names.issuperset(cols):
                return "true"  # columns absent → all rows need enrichment
            return "(" + " OR ".join(f'"{c}" IS NULL' for c in cols) + ")"

        bits = {layer.id: 1 << i for i, layer in enumerate(layers)}
        needs_sql = " + ".join(f"CASE WHEN {missing(layer)} THEN {bits[layer.id]} ELSE 0 END" for layer in layers)
        where_parts = [
            f'"{_TIME_COL}" IS NOT NULL',
            f'"{_LAT_COL}" IS NOT NULL',
            f'"{_LON_COL}" IS NOT NULL',
            '"taxon_key" IN (SELECT taxon_key FROM scope_keys)',
        ]
        if cutoff is not None:
            where_parts.append(f'"{_TIME_COL}" >= {cutoff!r}')

        scan = index_paths[layers[0].id].with_name("occ_index_scan.tmp")
        con = _occ_index_duckdb_connect()
        try:
            con.register("scope_keys", pa.table({
                "taxon_key": pa.array(list(_scope_taxon_keys(roots)), type=pa.string()),
            }))
            con.execute(f"""
                COPY (
                    SELECT * FROM (
                        SELECT file_row_number AS row_idx,
                            "{_LAT_COL}"::DOUBLE AS latitude, "{_LON_COL}"::DOUBLE AS longitude,
                            "{_TIME_COL}"::DOUBLE AS "timestamp",
                            {elevation} AS elevation,
                            ({needs_sql})::BIGINT AS needs
                        FROM read_parquet('{occ_path.as_posix()}', file_row_number=true)
                        WHERE {" AND ".join(where_parts)}
                    ) WHERE needs <> 0
                ) TO '{scan.as_posix()}' (FORMAT PARQUET)
            """)
            combinations = con.execute(
                f"SELECT needs, count(*) FROM read_parquet('{scan.as_posix()}') GROUP BY needs"
            ).fetchall()

            # By place, so that a batch holds all observations of a grid cell and
            # its weather is read once. Layers that need the same rows share the
            # sorted file.
            done: dict[tuple, Path] = {}
            for layer in layers:
                wanted = {combo: n for combo, n in combinations if combo & bits[layer.id]}
                counts[layer.id] = sum(wanted.values())
                if not wanted:
                    continue
                path = index_paths[layer.id]
                key = (frozenset(wanted), layer.grid_step)
                tmp = path.with_suffix(".tmp")
                tmp.unlink(missing_ok=True)
                if key in done:
                    os.link(done[key], tmp)
                else:
                    _sort_occ_index(con, scan, tmp, layer.grid_step, bits[layer.id])
                    done[key] = path
                tmp.replace(path)
        finally:
            con.close()
            scan.unlink(missing_ok=True)

    elapsed = time.monotonic() - t0
    summary = "  ".join(f"{layer.id}:{counts[layer.id]}" for layer in layers)
    print(f"[occ_index] done: elapsed={elapsed:.1f}s  {summary}")
    return counts


# ---------------------------------------------------------------------------
# Windowed values per observation
#
# A window ends at the observation's hour and can reach back a year, over many
# weather files (since 2022 one file holds 21 days). So the work is cut up by
# place, not by file: observations in the same grid block (neighbouring cells
# that are compressed together) and close enough in time to share data form a
# unit, and every unit reads the one continuous series it needs from whichever
# files hold it.
#
#   locate            observations → grid cell and hour, sorted by block
#   split_units       runs of observations that share a series
#   plan_files        which files (or only which cells of them) all units need
#   window_values     the values
# ---------------------------------------------------------------------------

# A window needs this share of its hours, else it has no value: a total over
# half of the period would just look like a dry one.
_MIN_COVERAGE = 0.95
# A missing value counts as final when the data has moved on this far, and as
# "not there yet" (null, tried again by the next run) before.
_FINAL_AFTER_S = 30 * 86400
# Temperatures inside VPD are corrected to the observation's elevation in steps
# of this many °C, one series per step; values in between are interpolated.
_ELEVATION_STEP = 1.0
_TEMPERATURE_STEPS = 20  # per °C in the weather files

FileKey = tuple[str, str, int]  # variable, source, chunk_num


@dataclass
class Located:
    """Observations on the weather grid, sorted by latitude, block and hour."""
    row: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    hour: np.ndarray        # nearest hour since 1970, for instantaneous values
    hour_accum: np.ndarray  # the hour whose accumulated value covers the time
    elevation: np.ndarray
    time: np.ndarray
    temp_lat: np.ndarray    # cell of the temperature: only for `freezing` layers
    temp_lon: np.ndarray    # may it be another one
    freezing: np.ndarray    # whether snow depends on the temperature here

    def __len__(self) -> int:
        return len(self.row)

    def take(self, which: slice | np.ndarray) -> Located:
        return Located(*(getattr(self, f)[which] for f in self.__dataclass_fields__))


@dataclass
class Units:
    """Runs [start, end) of a Located that share one series [first, last]."""
    start: np.ndarray
    end: np.ndarray
    lat: np.ndarray
    block: np.ndarray
    first: np.ndarray
    last: np.ndarray

    def __len__(self) -> int:
        return len(self.start)


@dataclass
class FileNeed:
    variable: str
    entry: ChunkRange
    blocks: np.ndarray  # ids of the grid blocks to read
    model: str

    @property
    def key(self) -> FileKey:
        return self.variable, self.entry.source, self.entry.chunk_num


_TEMPERATURE = "temperature_2m"


def layer_variables(layer: TemporalLayer) -> list[str]:
    variables = list(layer.sources) or [layer.id]
    return variables if _TEMPERATURE in variables or not layer.freezing else [*variables, _TEMPERATURE]


def layer_indices(layer: TemporalLayer, min_date: str | None = None) -> dict[str, ChunkIndex]:
    return {
        var: build_chunk_index(
            layer.finer_model if layer.part == "finer" and var == _TEMPERATURE else layer.model, var, min_date=min_date,
        ) for var in layer_variables(layer)
    }


def layer_parts(layer: TemporalLayer) -> list[TemporalLayer]:
    """A layer with a finer model is done in two parts, each with its own
    observations: those the finer model covers, and the rest from `model`. (Like
    "ERA5-Seamless" of the Open-Meteo API, which has ERA5-Land and then ERA5.)

    `freezing` layers have snow, which the finer model lacks: only their
    temperature is from there."""
    if not layer.finer_model:
        return [layer]
    finer = replace(layer, part="finer")
    if not layer.freezing:
        finer = replace(finer, model=layer.finer_model, grid_step=RASTER_GRIDS[layer.finer_model]["step"])
    return [finer, replace(layer, part="rest")]


def _grid_cells(occ_table: pa.Table, model: str, step: float, mode: str) -> tuple[np.ndarray, np.ndarray]:
    lats, lons = (occ_table[c].to_numpy() for c in ("latitude", "longitude"))
    ny, nx = int(round(180.0 / step)) + 1, int(round(360.0 / step))
    lat, lon = _grid_indices_batch(lats, lons, ny, nx, mode, step)
    if "elevation" not in occ_table.schema.names:
        return lat, lon
    return _terrain_cells(model, step, lats, lons, occ_table["elevation"].to_numpy(), lat, lon)


def _in_part(times: np.ndarray, layer: TemporalLayer, height: np.ndarray) -> np.ndarray:
    """Which observations belong to a layer's part. The finer model has data for
    all windows on land, if the longest one fits and its last hour isn't over."""
    indices = [
        build_chunk_index(layer.finer_model, var)
        for var in ([_TEMPERATURE] if layer.freezing else layer_variables(layer))
    ]
    first = max(index.ranges[0].start for index in indices) + max(layer.windows) * 3600
    last = min(index.latest_end_time for index in indices)
    covered = (height > _SEA) & (times >= first) & (times <= last)
    return covered if layer.part == "finer" else ~covered


def locate(occ_table: pa.Table, layer: TemporalLayer, resolution: float) -> Located:
    """The observations on the layer's grid; of a layer's part, only its own."""
    finer = None
    if layer.part:
        lat, lon = _grid_cells(occ_table, layer.finer_model, RASTER_GRIDS[layer.finer_model]["step"], layer.grid_mode)
        height = _model_heights(layer.finer_model)[lat, lon]
        mine = np.flatnonzero(_in_part(occ_table["timestamp"].to_numpy(), layer, height))
        occ_table, finer = occ_table.take(pa.array(mine)).combine_chunks(), (lat[mine], lon[mine])
    times = occ_table["timestamp"].to_numpy()
    elevation = (
        occ_table["elevation"].to_numpy() if "elevation" in occ_table.schema.names else np.full(len(times), np.nan)
    )
    own_grid = layer.part != "finer" or layer.freezing
    lat, lon = _grid_cells(occ_table, layer.model, layer.grid_step, layer.grid_mode) if own_grid else finer
    temp_lat, temp_lon, freezing = lat, lon, np.zeros(len(times), dtype=bool)
    if layer.freezing:
        # As the API: only places that are more than 100 m off have their own
        # temperature decide what is snow. Elsewhere the model's snow is right.
        if finer is not None:
            freezing = np.abs(_read_model_elevation(layer.finer_model, *finer) - elevation) > 100
        else:
            freezing = np.abs(_read_model_elevation(layer.model, lat, lon) - elevation) > 100
        if layer.part == "finer":
            temp_lat, temp_lon = finer
    hours = times / resolution
    hour = np.floor(hours + 0.5).astype(np.int64)
    order = np.lexsort((times, lon // _BLOCK, lat))
    return Located(
        row=occ_table["row_idx"].to_numpy(), lat=lat, lon=lon, hour=hour,
        hour_accum=np.ceil(hours).astype(np.int64), elevation=elevation, time=times,
        temp_lat=temp_lat, temp_lon=temp_lon, freezing=freezing,
    ).take(order)


def split_units(obs: Located, reach: int) -> Units:
    """`reach`: hours in the longest window."""
    block = obs.lon // _BLOCK
    if not len(obs):
        return Units(*(np.empty(0, dtype=np.int64) for _ in range(6)))
    new = np.ones(len(obs), dtype=bool)
    new[1:] = (obs.lat[1:] != obs.lat[:-1]) | (block[1:] != block[:-1]) | (np.diff(obs.hour) > reach)
    start = np.flatnonzero(new)
    end = np.append(start[1:], len(obs))
    return Units(
        start, end, obs.lat[start], block[start],
        first=obs.hour[start] - (reach - 1),
        last=np.maximum(obs.hour[end - 1], obs.hour_accum[end - 1]),
    )


def _valid_hours(entry: ChunkRange, resolution: float) -> tuple[int, int]:
    first = int(round(entry.start / resolution))
    return first, first + entry.time_len - 1


def _temperature_blocks(obs: Located, units: Units) -> tuple[np.ndarray, np.ndarray]:
    """(unit, block id) of the temperature that the units of a `freezing` layer need."""
    need = np.flatnonzero(obs.freezing)
    unit = np.repeat(np.arange(len(units)), units.end - units.start)[need]
    per_unit = np.int64(100_000_000)  # more than there are block ids
    pairs = np.unique(unit * per_unit + obs.temp_lat[need] * _BLOCK_ID + obs.temp_lon[need] // _BLOCK)
    return pairs // per_unit, pairs % per_unit


def plan_files(
    indices: dict[str, ChunkIndex], batches: Iterable[tuple[Located, Units]], freezing: bool = False,
) -> list[FileNeed]:
    """Every file the units read, in time order, and which blocks of it.
    freezing: whether it is for a `freezing` layer."""
    spans, temperature = [np.empty((0, 3), dtype=np.int64)], [np.empty((0, 3), dtype=np.int64)]
    for obs, units in batches:
        spans.append(np.column_stack([units.lat * _BLOCK_ID + units.block, units.first, units.last]))
        if freezing:
            unit, block = _temperature_blocks(obs, units)
            temperature.append(np.column_stack([block, units.first[unit], units.last[unit]]))
    needs = []
    for var, index in indices.items():
        span = np.concatenate(temperature if freezing and var == _TEMPERATURE else spans)
        for entry in index.ranges:
            first, last = _valid_hours(entry, index.resolution)
            used = (span[:, 1] <= last) & (span[:, 2] >= first)
            if used.any():
                needs.append(FileNeed(var, entry, np.unique(span[used, 0]), index.model))
    return needs


def fetch_file(need: FileNeed, cache_dir: str) -> int:
    """Get what `need` asks for into cache_dir. Returns the bytes downloaded."""
    return fetch_blocks(
        cell_file_name(need.entry, need.model, need.variable),
        f"{_BUCKET_URL}/{need.model}/{need.variable}/{_chunk_filename(need.entry)}", need.blocks, cache_dir,
    )


class CellUnavailableError(Exception):
    """A block isn't there; its observations stay null."""


class SeriesReader:
    """Continuous hourly series over all files of a layer's variables, once
    fetch_file has been through the plan."""

    def __init__(self, indices: dict[str, ChunkIndex], cache_dir: str) -> None:
        self._cache_dir = cache_dir
        self._models = {var: index.model for var, index in indices.items()}
        self._files = {
            var: [(entry, *_valid_hours(entry, index.resolution)) for entry in index.ranges]
            for var, index in indices.items()
        }
        self._open: dict[FileKey, Any] = {}

    def _source(self, var: str, entry: ChunkRange):
        key = (var, entry.source, entry.chunk_num)
        source = self._open.get(key)
        if source is None:
            source = self._open[key] = open_blocks(cell_file_name(entry, self._models[var], var), self._cache_dir)
        return source

    def read(self, var: str, lat: int, lons: np.ndarray, first: int, last: int) -> np.ndarray:
        """(lons, hours) from `first` to `last` hour, NaN where there is no data."""
        out = np.full((len(lons), last - first + 1), np.nan, dtype=np.float32)
        for entry, file_first, file_last in self._files[var]:
            a, b = max(first, file_first), min(last, file_last)
            if a > b:
                continue
            file, blocks = self._source(var, entry)
            steps = slice(a - file_first + entry.file_offset, b - file_first + entry.file_offset + 1)
            base = int(lons[0])
            wanted = lat * _BLOCK_ID + base // _BLOCK
            at = int(np.searchsorted(blocks, wanted))
            if at == len(blocks) or blocks[at] != wanted:
                raise CellUnavailableError(f"{var} {entry.source}_{entry.chunk_num} block {lat},{base // _BLOCK}")
            values = np.asarray(file[lat, base:int(lons[-1]) + 1, steps]).reshape(-1, b - a + 1)
            out[:, a - first:b - first + 1] = values[lons - base]
        return out


def _elevation_offsets(layer: TemporalLayer, obs: Located) -> np.ndarray:
    """°C to add to the grid's temperature for each observation; 0 where unknown."""
    if not np.isfinite(obs.elevation).any():
        return np.zeros(len(obs))
    model = layer.finer_model if layer.part == "finer" else layer.model
    offset = (_read_model_elevation(model, obs.temp_lat, obs.temp_lon) - obs.elevation) * _LAPSE_RATE
    return np.where(np.isfinite(offset), offset, 0.0)


def _means(series: np.ndarray, at: np.ndarray, steps: dict[int, int], total: bool = False) -> np.ndarray:
    """(observations, windows) mean or total, NaN where too many hours are missing."""
    sums, counts = window_stats_batch(series, at, steps)
    out = np.full((len(at), len(steps)), np.nan)
    for w, (hours, length) in enumerate(steps.items()):
        enough = counts[hours] >= length * _MIN_COVERAGE
        out[enough, w] = sums[hours][enough] / (1 if total else counts[hours][enough])
    return out


def _cell_values(
    layer: TemporalLayer, series: dict[str, Any], at: np.ndarray, at_accum: np.ndarray,
    offset: np.ndarray, steps: dict[int, int], resolution: float,
) -> np.ndarray:
    """Values of one grid cell's observations. at: their positions in the series."""
    if layer.id in ("wind_speed_10m", "wind_direction_10m"):
        u, v = (series[var] for var in layer.sources)
        if layer.id == "wind_speed_10m":
            return _means(np.hypot(u, v), at, steps)
        gap = np.isnan(u) | np.isnan(v)
        u, v = (_means(np.where(gap, np.nan, x), at, steps) for x in (u, v))
        return np.degrees(np.arctan2(-u, -v)) % 360.0

    if layer.id == "vapor_pressure_deficit":
        # Not linear in temperature: one series per elevation step, and between two of them a line
        low = np.floor(offset / _ELEVATION_STEP)
        share = (offset / _ELEVATION_STEP - low)[:, None]
        out = np.zeros((len(at), len(steps)))
        for step in np.unique(np.concatenate([low, low[share[:, 0] > 0] + 1])):
            weight = np.where(low[:, None] == step, 1 - share, np.where(low[:, None] + 1 == step, share, 0))
            which = np.flatnonzero(weight[:, 0])
            add, (part, now, _) = step * _ELEVATION_STEP, _around(series, at[which], at_accum[which], steps)
            out[which] += weight[which] * _means(vpd_kpa(part[_TEMPERATURE] + add, part["dew_point_2m"] + add), now, steps)
        return out

    if not layer.freezing:
        accumulated = layer.accumulated
        out = _means(series[layer.id], at_accum if accumulated else at, steps, total=layer.agg == "sum")
        return out + offset[:, None] if layer.id in ELEVATION_CORRECTABLE_VARS else out

    if layer.id == "weather_code_simple" and _TEMPERATURE not in series:
        return series["codes"].modes(at, at_accum, steps)
    if _TEMPERATURE not in series:
        return _means(series["snowfall_water_equivalent"], at_accum, steps, total=True)
    out = np.full((len(at), len(steps)), np.nan)
    # Only the side of 0 °C counts, so every offset between two steps of the file's
    # temperatures gives the same as the middle.
    offset = (0.5 - np.ceil(-offset * _TEMPERATURE_STEPS)) / _TEMPERATURE_STEPS
    for step in np.unique(offset):
        which = np.flatnonzero(offset == step)
        if layer.id == "weather_code_simple":
            out[which] = series["codes"].modes(at[which], at_accum[which], steps, series[_TEMPERATURE], -step)
            continue
        part, _, now_accum = _around(series, at[which], at_accum[which], steps)
        temperature = part[_TEMPERATURE] + step
        cut = np.where(np.isnan(temperature), np.nan, np.where(temperature < 0, part["snowfall_water_equivalent"], 0))
        out[which] = _means(cut, now_accum, steps, total=True)
    return out


def _around(
    series: dict[str, np.ndarray], at: np.ndarray, at_accum: np.ndarray, steps: dict[int, int],
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """The part of the series these observations use, and their positions in it."""
    lo = max(0, int(at.min()) - max(steps.values()) + 1)
    hi = int(max(at.max(), at_accum.max())) + 1
    return {var: s[lo:hi] for var, s in series.items()}, at - lo, at_accum - lo


class _HourlyCodes:
    """Weather codes of one grid cell. Observations at many heights share it, and
    differ only in the hours whose code depends on the side of 0 °C."""

    def __init__(self, series: dict[str, np.ndarray], resolution: float) -> None:
        self._weather = [series[v] for v in ("cloud_cover", "precipitation", "snowfall_water_equivalent")]
        self._resolution = resolution

    def _codes(self, temperature: np.ndarray | float | None) -> np.ndarray:
        return weather_code_array(*self._weather, self._resolution, temp=temperature)

    @functools.cached_property
    def _as_is(self) -> np.ndarray:
        return _code_counts(self._codes(None))

    @functools.cached_property
    def _by_side(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Counts if it were always warm, the hours that have another code when it
        is cold, and their codes when warm and when cold."""
        warm, cold = self._codes(1.0), self._codes(-1.0)
        hours = np.flatnonzero((warm != cold) & np.isfinite(warm))
        return _code_counts(warm), hours, warm[hours], cold[hours]

    def modes(
        self, at: np.ndarray, at_accum: np.ndarray, steps: dict[int, int],
        temperature: np.ndarray | None = None, freezing: float = 0.0,
    ) -> np.ndarray:
        """freezing: the grid's temperature at which it is 0 °C at the observations."""
        # In the last hour, use the accumulated values that cover the time.
        cloud, precip, snow = self._weather
        latest = weather_code_array(
            cloud[at], precip[at_accum], snow[at_accum], self._resolution,
            temp=None if temperature is None else temperature[at] - freezing,
        )
        if temperature is None:
            return _modes(self._as_is, at, latest, steps)
        since = max(0, int(at.min()) - max(steps.values()) + 1)
        if np.isnan(temperature[since:int(at.max()) + 1]).any():
            return _modes(_code_counts(self._codes(temperature - freezing)), at, latest, steps)
        counts, hours, warm, cold = self._by_side
        a, b = np.searchsorted(hours, [since, int(at.max())])
        cold_now = a + np.flatnonzero(temperature[hours[a:b]] < freezing)
        return _modes(counts, at, latest, steps, (hours[cold_now], warm[cold_now], cold[cold_now]))


_CODES = np.array([0, 1, 2, 3, 51, 53, 55, 61, 63, 65, 71, 73, 75])


def _code_counts(codes: np.ndarray) -> np.ndarray:
    """(hours + 1, codes): how often each code comes before an hour."""
    out = np.zeros((len(codes) + 1, len(_CODES)), dtype=np.int32)
    np.cumsum(codes[:, None] == _CODES, axis=0, out=out[1:])
    return out


def _modes(
    counts: np.ndarray, at: np.ndarray, latest: np.ndarray, steps: dict[int, int],
    changes: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Most frequent code per window (the lowest of equals), with `latest` in
    place of the last hour's. counts: from _code_counts. changes: hours that have
    another code than was counted, the counted one and the right one."""
    length = np.array(list(steps.values()))[:, None]
    first = np.maximum(at - length + 1, 0)
    n = counts[at] - counts[first]  # (windows, observations, codes)
    if changes is not None:
        hours, counted, right = changes
        moved = np.zeros((len(hours) + 1, len(_CODES)), dtype=np.int32)
        np.cumsum((right[:, None] == _CODES).astype(np.int32) - (counted[:, None] == _CODES), axis=0, out=moved[1:])
        n += moved[np.searchsorted(hours, at)] - moved[np.searchsorted(hours, first)]
    n += latest[:, None] == _CODES
    return np.where(n.sum(axis=2) >= length * _MIN_COVERAGE, _CODES[n.argmax(axis=2)], np.nan).T


def window_values(
    layer: TemporalLayer, obs: Located, units: Units, reader: SeriesReader,
    steps: dict[int, int], resolution: float, latest_end: float,
) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    """{column: [(rows, values)]}, NaN where there is no data. Rows that should
    be tried again later are left out."""
    values = np.full((len(obs), len(steps)), np.nan)
    done = np.zeros(len(obs), dtype=bool)
    offsets = _elevation_offsets(layer, obs)
    unread, error = 0, None
    variables = [var for var in layer_variables(layer) if not (layer.freezing and var == _TEMPERATURE)]
    for start, end, lat, first, last in zip(*(getattr(units, f).tolist() for f in ("start", "end", "lat", "first", "last"))):

        def compute(which: np.ndarray, series: dict[str, Any]) -> None:
            values[which] = _cell_values(
                layer, series, obs.hour[which] - first, obs.hour_accum[which] - first, offsets[which], steps, resolution,
            )

        lons, cell = np.unique(obs.lon[start:end], return_inverse=True)
        try:
            series = {var: reader.read(var, lat, lons, first, last) for var in variables}
            freezing = start + np.flatnonzero(obs.freezing[start:end])
            temp_cell = obs.temp_lat[freezing] * _MAX_CELLS + obs.temp_lon[freezing]
            temperature: dict[int, np.ndarray] = {}
            temp_block = obs.temp_lat[freezing] * _BLOCK_ID + obs.temp_lon[freezing] // _BLOCK
            for block in np.unique(temp_block).tolist():
                cells = np.unique(temp_cell[temp_block == block])
                read = reader.read(_TEMPERATURE, block // _BLOCK_ID, cells % _MAX_CELLS, first, last)
                temperature.update(zip(cells.tolist(), read))
        except CellUnavailableError as exc:
            unread, error = unread + end - start, exc
            continue
        done[start:end] = True
        for i in range(len(lons)):
            here = {var: s[i] for var, s in series.items()}
            if layer.id == "weather_code_simple":
                here["codes"] = _HourlyCodes(here, resolution)
            which = start + np.flatnonzero((cell == i) & ~obs.freezing[start:end])
            if len(which):
                compute(which, here)
            mine = cell[freezing - start] == i
            for k in np.unique(temp_cell[mine]).tolist():
                compute(freezing[mine & (temp_cell == k)], here | {_TEMPERATURE: temperature[k]})
    if unread:
        print(f"[cells] {layer.id}: {unread} observations left for the next run, e.g. {error}")
    if layer.id in ZERO_AT_SEA_VARS:
        values[done & (_model_heights(layer.model)[obs.lat, obs.lon] <= _SEA)] = 0.0
    # Recent hours that have no data yet also make the longer windows premature.
    recent = obs.time > latest_end - _FINAL_AFTER_S
    waiting = recent & np.isnan(values[:, int(np.argmin(list(steps.values())))])
    out: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for w, hours in enumerate(steps):
        keep = done & ~waiting & ~(recent & np.isnan(values[:, w]))
        if keep.any():
            out[f"{layer.id}_{layer.agg}_{hours}h"] = [(obs.row[keep], values[keep, w].astype(np.float32))]
    return out


# Reading and computing keep one CPU busy, and threads would only wait for each
# other (the .om reader holds Python's lock), so enrich_temporal spreads a layer
# over processes.
_worker: dict[str, Any] = {}


def start_worker(layer: TemporalLayer, indices: dict[str, ChunkIndex], cache_dir: str) -> None:
    index = indices[layer_variables(layer)[0]]
    _worker.update(
        layer=layer, resolution=index.resolution, latest_end=index.latest_end_time,
        steps=window_steps(index.resolution, tuple(layer.windows)),
        reader=SeriesReader(indices, cache_dir),
    )


def run_worker(obs: Located) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    units = split_units(obs, max(_worker["steps"].values()))
    return window_values(units=units, obs=obs, **_worker)


# ---------------------------------------------------------------------------
# Weather values on their way into occurrences.parquet.
#
# Rewriting that file takes about ten minutes however little changes, so
# enrich_temporal saves each finished batch next to it (stage_updates) and puts
# them all in with one rewrite at the end (apply_staged_updates).
#
# Updates refer to rows by position. They are therefore tied to the exact file
# they were computed for: if that file is no longer there, they are dropped. A run
# that dies leaves its batches behind, so whatever is about to replace or reorder
# occurrences.parquet has to apply them first.
#
# In an update a null means "not computed" and leaves the row as it is. NaN is a
# value: computed, but there is no weather data.
# ---------------------------------------------------------------------------

ROW_COL = "row_idx"
_UPDATES_SOURCE = "source"  # fingerprint of the file the updates are for
_UPDATE_BATCH_ROWS = 100_000

# {occurrences file: {column: [(row positions, values), ...]}}, later pairs win
Updates = dict[str, dict[str, list[tuple[np.ndarray, np.ndarray]]]]


def _updates_dir(occ_path: Path) -> Path:
    return occ_path.parent / ".temporal_updates"


def has_staged_updates(occ_path: Path) -> bool:
    return _updates_dir(occ_path).exists()


def _file_fingerprint(occ_path: Path) -> str:
    """Hash of the parquet footer, which has the offset, size and statistics of
    every column chunk. Unlike the mtime it survives copying the file."""
    with occ_path.open("rb") as f:
        f.seek(-8, 2)
        size = int.from_bytes(f.read(4), "little")
        f.seek(-8 - size, 2)
        return hashlib.sha256(f.read(size)).hexdigest()


def _row_key(ids: np.ndarray) -> bytes:
    return np.asarray(ids, dtype=np.int64).tobytes()


def stage_updates(updates: Updates) -> None:
    """Save one batch of updates, to be applied after the ones already saved."""
    for name, columns in updates.items():
        # The windows of a layer nearly always have the same rows, and finding
        # the place of millions of rows is slow, so do that once per set of rows.
        sets = {_row_key(ids): ids for pairs in columns.values() for ids, _ in pairs}
        if not sets:
            continue
        rows, places = np.unique(np.concatenate(list(sets.values())).astype(np.int64), return_inverse=True)
        ends = np.cumsum([len(ids) for ids in sets.values()])
        places_of = dict(zip(sets, np.split(places, ends[:-1])))
        table = {ROW_COL: pa.array(rows)}
        for column, pairs in columns.items():
            values, computed = np.zeros(len(rows), dtype=np.float32), np.zeros(len(rows), dtype=bool)
            for ids, vals in pairs:
                at = places_of[_row_key(ids)]
                values[at], computed[at] = vals, True
            table[column] = pa.array(values, mask=~computed, from_pandas=False)

        stage_table(Path(name), _updates_dir(Path(name)), pa.table(table))


def stage_table(occ_path: Path, staging: Path, table: pa.Table) -> None:
    """Save a table of new values for occ_path in the folder `staging`: ROW_COL,
    ascending, and a column per variable, null where a row keeps what it has."""
    staging.mkdir(parents=True, exist_ok=True)
    if not (staging / _UPDATES_SOURCE).exists():
        (staging / _UPDATES_SOURCE).write_text(_file_fingerprint(occ_path))
    dest = staging / f"{len(list(staging.glob('*.parquet'))):05d}.parquet"
    tmp = dest.with_suffix(".tmp")
    pq.write_table(table, tmp, compression="zstd", row_group_size=_UPDATE_BATCH_ROWS)
    tmp.replace(dest)


class _StagedBatch:
    """Reads one staged file from front to back."""

    def __init__(self, path: Path) -> None:
        self._file = pq.ParquetFile(path)
        self.columns = {f.name: f.type for f in self._file.schema_arrow if f.name != ROW_COL}
        self._batches = self._file.iter_batches(batch_size=_UPDATE_BATCH_ROWS)
        self._next = next(self._batches, None)

    def rows_before(self, end: int) -> Iterator[pa.RecordBatch]:
        """The rows not returned yet that are below position `end`."""
        while self._next is not None:
            batch = self._next
            n = int(np.searchsorted(batch[ROW_COL].to_numpy(), end))
            if n:
                yield batch.slice(0, n)
            if n < batch.num_rows:
                self._next = batch.slice(n)
                return
            self._next = next(self._batches, None)

    def close(self) -> None:
        self._file.close()


def _patch_table(table: pa.Table, start: int, columns: dict[str, pa.DataType], updates: list[pa.RecordBatch]) -> pa.Table:
    """`table`, whose first row is at position `start`, with the updates applied
    in order. Every one of `columns` is in the result, null where unknown, in the
    given type (4-byte for weather data)."""
    # Neighbours with the same columns are put in at once: enrich_tree has dozens
    # of batches with rows in every row group, times a hundred columns.
    merged: list[pa.Table] = []
    for _, same in itertools.groupby(updates, key=lambda u: u.schema):
        merged.append(pa.Table.from_batches(list(same)).combine_chunks())
    for column, type_ in columns.items():
        dtype = type_.to_pandas_dtype()
        at = table.schema.get_field_index(column)
        if at >= 0:
            current = table.column(at)
            values = np.array(current.to_numpy(), dtype=dtype)
            known = np.array(current.is_valid().to_numpy())
        else:
            values, known = np.zeros(len(table), dtype=dtype), np.zeros(len(table), dtype=bool)
        for update in merged:
            if column not in update.schema.names or not len(update):
                continue
            new = update[column].chunk(0)
            computed = new.is_valid().to_numpy(zero_copy_only=False)
            rows = update[ROW_COL].to_numpy()[computed] - start
            values[rows], known[rows] = new.to_numpy(zero_copy_only=False)[computed], True
        result = pa.array(values, mask=~known, from_pandas=False)
        table = table.set_column(at, column, result) if at >= 0 else table.append_column(column, result)
    return table


def apply_staged_updates(occ_path: Path, staging: Path | None = None, drop: Iterable[str] = ()) -> None:
    """Rewrite occ_path with all staged updates (by default those of the weather)
    and without the columns `drop`, then delete the updates. Streams one row group
    at a time: the file is far larger than memory."""
    staging = staging or _updates_dir(occ_path)
    drop = list(drop)
    source, paths = staging / _UPDATES_SOURCE, sorted(staging.glob("*.parquet"))
    if paths and not (source.exists() and occ_path.exists() and source.read_text() == _file_fingerprint(occ_path)):
        print(f"[updates] dropping {len(paths)} staged batches: {occ_path.name} is not the file they were made for")
        paths = []
    if not paths and not drop:
        shutil.rmtree(staging, ignore_errors=True)
        return

    t0 = time.monotonic()
    print(f"[updates] applying {len(paths)} staged batches to {occ_path.name}")
    batches = [_StagedBatch(p) for p in paths]
    columns = {name: type_ for b in batches for name, type_ in b.columns.items()}
    source_file = pq.ParquetFile(occ_path)
    kept = [c for c in source_file.schema_arrow.names if c not in drop]
    n_groups = source_file.metadata.num_row_groups
    starts = np.r_[0, np.cumsum([source_file.metadata.row_group(i).num_rows for i in range(n_groups)])].tolist()

    def patched(group: int) -> pa.Table:
        updates = [rows for b in batches for rows in b.rows_before(starts[group + 1])]
        return _patch_table(source_file.read_row_group(group, columns=kept), starts[group], columns, updates)

    tmp = occ_path.with_name(f".{occ_path.name}.updates.tmp")
    writer = None
    try:
        # One thread reads and patches, in order, while this one compresses.
        with ThreadPoolExecutor(max_workers=1) as reader:
            ahead: deque = deque()
            for group in range(n_groups):
                ahead.append(reader.submit(patched, group))
                if len(ahead) < 3 and group < n_groups - 1:
                    continue
                while ahead and (len(ahead) >= 3 or group == n_groups - 1):
                    table = ahead.popleft().result()
                    if writer is None:
                        writer = pq.ParquetWriter(tmp, table.schema, compression="zstd")
                    writer.write_table(table, row_group_size=50_000)
        if writer is not None:
            writer.close()
            tmp.replace(occ_path)
    finally:
        if writer is not None:
            writer.close()
        source_file.close()
        for batch in batches:
            batch.close()
        tmp.unlink(missing_ok=True)
    shutil.rmtree(staging, ignore_errors=True)
    print(f"[updates] done ({time.monotonic() - t0:.0f}s)")


def _atomic_write(parquet_path: Path, table: pa.Table) -> None:
    from util.storage import atomic_write_parquet
    atomic_write_parquet(parquet_path, table, row_group_size=50_000)


# ---------------------------------------------------------------------------
# Derived variables (post-hoc, from already-written windowed columns)
# ---------------------------------------------------------------------------

def derive_vpd(
    root_taxon_id: str,
    data_root: str,
    occ_filename: str,
    window_hours: list[int],
) -> None:
    """Compute vapor_pressure_deficit_avg_{h}h from temperature_2m and dew_point_2m averages.

    A pure per-row column derivation (no cross-row state), so the whole
    consolidated occurrences file is processed in one vectorized pass instead
    of a per-taxon loop — root_taxon_id is accepted for interface parity with
    the other temporal builders but every row in the file already belongs to
    the same rebuild scope, so no path-prefix filtering is needed here.
    """
    root = get_taxon_by_id(root_taxon_id)
    if root is None:
        raise RuntimeError(f"Unknown root taxon {root_taxon_id}")

    path = Path(data_root) / "taxonomy" / occ_filename
    if not path.exists():
        return
    table = pq.read_table(path).combine_chunks()
    df = table.to_pandas()
    if df.empty:
        return

    updated_any = False
    for hours in window_hours:
        t_col = f"temperature_2m_avg_{hours}h"
        td_col = f"dew_point_2m_avg_{hours}h"
        vpd_col = f"vapor_pressure_deficit_avg_{hours}h"
        if t_col not in df.columns or td_col not in df.columns:
            continue
        t = df[t_col].to_numpy(dtype=float)
        td = df[td_col].to_numpy(dtype=float)
        vpd = vpd_kpa(t, td)
        vpd[~np.isfinite(vpd)] = np.nan
        df[vpd_col] = vpd
        updated_any = True

    if updated_any:
        _atomic_write(path, pa.Table.from_pandas(df, preserve_index=False))


# ---------------------------------------------------------------------------
# Raster builder helpers
# ---------------------------------------------------------------------------


_WGS84 = _CRS.from_epsg(4326)

# Per-model grid metadata. GFS ny/nx are determined at runtime from the .om shape
# because its bounds don't align to exact integer steps.
RASTER_GRIDS: dict[str, dict] = {
    "copernicus_era5": {
        "ny": 721, "nx": 1440,
        "lat_min": -90.0, "lat_max": 90.0,
        "lon_min": -180.0, "lon_max": 180.0,
        "step": 0.25, "flipud": False,
    },
    "copernicus_era5_land": {
        "ny": 1801, "nx": 3600,
        "lat_min": -90.0, "lat_max": 90.0,
        "lon_min": -180.0, "lon_max": 180.0,
        "step": 0.1, "flipud": False,
    },
    "ncep_gfs013": {
        # GFS .om files are stored flat: (ny*nx, time). ny=1536, nx=3072 confirmed from shape.
        "ny": 1536, "nx": 3072,
        "lat_min": -89.912125, "lat_max": 89.912125,
        "lon_min": -180.0, "lon_max": 179.88281,
        "step": 0.117188, "flipud": False,
    },
}

# WC code values in the order used for mode count stacks.
RASTER_WC_CODES: tuple[int, ...] = (0, 1, 2, 3, 51, 53, 55, 61, 63, 65, 71, 73, 75)
_WC_CODE_TO_IDX: dict[int, int] = {c: i for i, c in enumerate(RASTER_WC_CODES)}


# Not in the weather files, but summed hour by hour from what is: the average
# speed is not the length of the average wind vector, in which opposite winds
# cancel out.
RASTER_WIND_SPEED = "wind_speed_10m"
WIND_COMPONENTS = ("wind_u_component_10m", "wind_v_component_10m")


def _hour_blocks(
    model: str, start_ts: float, end_ts: float, sources: list[tuple[str, ChunkIndex]],
) -> Iterator[tuple[tuple[int, int], int, slice, list[np.ndarray]]]:
    """Every hour of the first source in [start_ts, end_ts], in blocks of some
    rows by all hours of a file: files are quick to read for few places, not for
    few hours. Yields the grid's shape, the number of hours in the file, the
    rows, and (rows, nx, hours) of every source, NaN where it has no data."""
    resolution = sources[0][1].resolution
    start, end = int(round(start_ts / resolution)), int(round(end_ts / resolution))
    by_day = end - start < _MAX_DAY_READ_H

    for entry in sources[0][1].ranges:
        file_first, file_last = _valid_hours(entry, resolution)
        first, last = max(start, file_first), min(end, file_last)
        if first > last:
            continue
        n = last - first + 1
        parts = []  # per source: (reader, first hour in the file, first hour in the block, hours)
        for variable, index in sources:
            files = []
            for other in index.ranges:
                other_first, other_last = _valid_hours(other, resolution)
                a, b = max(first, other_first), min(last, other_last)
                if a <= b:
                    reader = _open_chunk(other, model, variable, n_steps=b - a + 1)
                    files.append((reader, a - other_first + other.file_offset, a - first, b - a + 1))
            parts.append(files)
        ny, nx = parts[0][0][0].shape[:2]
        step = max(1, _BLOCK_VALUES // (nx * n))
        for row in range(0, ny, step):
            rows = slice(row, min(row + step, ny))
            blocks = []
            for files in parts:
                block = np.full((rows.stop - rows.start, nx, n), np.nan)
                for reader, t0, at, hours in files:
                    data = _read_rows(reader, rows, t0, t0 + hours, by_day)
                    block[:, :, at:at + data.shape[2]] = data
                blocks.append(block)
            yield (ny, nx), n, rows, blocks


def _sum_hours(
    model: str, start_ts: float, end_ts: float, sources: list[tuple[str, ChunkIndex]],
    value: Callable[..., np.ndarray],
) -> tuple[np.ndarray, int]:
    """Sum of value(*sources) over the hours in [start_ts, end_ts], leaving out
    NaN, on the model's grid with the south first, and the number of hours."""
    grid = RASTER_GRIDS[model]
    total: np.ndarray | None = None
    n_steps = 0
    for shape, n, rows, blocks in _hour_blocks(model, start_ts, end_ts, sources):
        if total is None:
            total = np.zeros(shape, dtype=np.float64)
        total[rows] += np.nansum(value(*blocks), axis=2)
        n_steps += n if rows.start == 0 else 0
    if total is None:
        return np.zeros((grid.get("ny", 1), grid.get("nx", 1)), dtype=np.float64), 0
    return (np.flipud(total) if grid["flipud"] else total), n_steps


def accumulate_raster(
    model: str,
    variable: str,
    start_ts: float,
    end_ts: float,
    chunk_index: ChunkIndex,
) -> tuple[np.ndarray, int]:
    """Sum of all hours in [start_ts, end_ts] on the full native grid (float64,
    ny × nx), leaving out NaN, and the number of hours."""
    if variable == RASTER_WIND_SPEED:
        return _sum_hours(model, start_ts, end_ts, [(part, chunk_index) for part in WIND_COMPONENTS], np.hypot)
    return _sum_hours(model, start_ts, end_ts, [(variable, chunk_index)], lambda values: values)


def accumulate_vpd_raster(
    model: str,
    start_ts: float,
    end_ts: float,
    t_cidx: ChunkIndex,
    td_cidx: ChunkIndex,
) -> tuple[np.ndarray, int]:
    """Sum of every hour's vpd_kpa(temperature, dew point), and the number of hours."""
    return _sum_hours(model, start_ts, end_ts, [("temperature_2m", t_cidx), ("dew_point_2m", td_cidx)], vpd_kpa)


def _rh_to_dew_point(t: np.ndarray, rh: np.ndarray) -> np.ndarray:
    """Magnus formula: dew_point (°C) from temperature (°C) and relative humidity (%)."""
    rh_c = np.clip(rh, 1.0, 100.0)
    gamma = np.log(rh_c / 100.0) + 17.625 * t / (243.04 + t)
    return (243.04 * gamma / (17.625 - gamma)).astype(np.float64)


def accumulate_vpd_raster_gfs(
    start_ts: float,
    end_ts: float,
    t_cidx: ChunkIndex,
    rh_cidx: ChunkIndex,
    dst_model: str,
    dew_point: bool = False,
) -> tuple[np.ndarray, int]:
    """Accumulate sum of vpd_kpa(T[t], derive_td(T[t], RH[t])) per GFS timestep.

    Derives dew_point from GFS temperature + relative_humidity per timestep, then
    computes VPD, or keeps the dew point itself if `dew_point`. Neither can be had
    from means of its parts: such sums don't add up. Result is reprojected to dst_model native grid.

    Returns (vpd_sum reprojected to dst_model: float64 (ny, nx), n_steps: int).
    """
    gfs_grid = RASTER_GRIDS["ncep_gfs013"]
    dst_grid = RASTER_GRIDS[dst_model]

    def value(t: np.ndarray, rh: np.ndarray) -> np.ndarray:
        td = _rh_to_dew_point(t, rh)
        return td if dew_point else vpd_kpa(t, td)

    total_sum_gfs, n_steps = _sum_hours(
        "ncep_gfs013", start_ts, end_ts, [("temperature_2m", t_cidx), ("relative_humidity_2m", rh_cidx)], value,
    )

    reprojected = reproject_to_grid(
        total_sum_gfs.astype(np.float32),
        gfs_grid["lat_min"], gfs_grid["lat_max"], gfs_grid["lon_min"], gfs_grid["lon_max"],
        dst_grid["ny"], dst_grid["nx"],
        dst_grid["lat_min"], dst_grid["lat_max"], dst_grid["lon_min"], dst_grid["lon_max"],
    )
    return reprojected.astype(np.float64), n_steps


def accumulate_raster_mode(
    model: str,
    start_ts: float,
    end_ts: float,
    cloud_index: ChunkIndex,
    precip_index: ChunkIndex,
    swe_index: ChunkIndex,
    temp_index: ChunkIndex | None = None,
) -> dict[int, np.ndarray]:
    """Accumulate per-code timestep counts across the full native ERA5 0.25° grid.

    For each timestep in [start_ts, end_ts]: derives weather_code_array from
    cloud/precip/snow, then increments the count grid for the resulting code.

    Args:
        temp_index: Temperature, to tell snow from rain hour by hour as for
                    observations.

    Returns:
        {wc_code: count_array (ny, nx)} for each code in RASTER_WC_CODES.
        Arrays are lat-ascending (flipud applied).
    """
    grid = RASTER_GRIDS[model]
    sources = [("cloud_cover", cloud_index), ("precipitation", precip_index), ("snowfall_water_equivalent", swe_index)]
    if temp_index is not None:
        sources.append(("temperature_2m", temp_index))

    counts: dict[int, np.ndarray] = {}
    for shape, _, rows, blocks in _hour_blocks(model, start_ts, end_ts, sources):
        if not counts:
            counts = {c: np.zeros(shape, dtype=np.int32) for c in RASTER_WC_CODES}
        cloud, precip, swe = blocks[:3]
        codes = weather_code_array(cloud, precip, swe, cloud_index.resolution, temp=blocks[3] if len(blocks) > 3 else None)
        for c in RASTER_WC_CODES:
            counts[c][rows] += np.count_nonzero(codes == c, axis=2)

    if not counts:
        return {c: np.zeros((grid.get("ny", 1), grid.get("nx", 1)), dtype=np.int32) for c in RASTER_WC_CODES}
    return {c: np.flipud(a) for c, a in counts.items()} if grid["flipud"] else counts


def reproject_to_grid(
    src: np.ndarray,
    src_lat_min: float,
    src_lat_max: float,
    src_lon_min: float,
    src_lon_max: float,
    dst_ny: int,
    dst_nx: int,
    dst_lat_min: float,
    dst_lat_max: float,
    dst_lon_min: float,
    dst_lon_max: float,
    resampling: str = "bilinear",
) -> np.ndarray:
    """Reproject src (lat-ascending float array) onto a new WGS84 grid.

    Both grids must be in geographic coordinates (degrees).  src must already
    be lat-ascending (flipud applied before calling).

    resampling: "bilinear" (default, for continuous data), "average"
        (for count/integer data going fine→coarse), or "nearest"
        (for same-resolution grids or classified/discrete data — no interpolation).
    """
    if resampling == "average":
        _resamp = _Resampling.average
    elif resampling == "nearest":
        _resamp = _Resampling.nearest
    else:
        _resamp = _Resampling.bilinear
    src_f = np.asarray(src, dtype=np.float32)
    src_ny, src_nx = src_f.shape

    src_transform = _from_bounds(src_lon_min, src_lat_min, src_lon_max, src_lat_max, src_nx, src_ny)
    dst_transform = _from_bounds(dst_lon_min, dst_lat_min, dst_lon_max, dst_lat_max, dst_nx, dst_ny)

    dst = np.empty((dst_ny, dst_nx), dtype=np.float32)
    _reproject(
        source=src_f, destination=dst,
        src_transform=src_transform, src_crs=_WGS84,
        dst_transform=dst_transform, dst_crs=_WGS84,
        resampling=_resamp,
        src_nodata=np.nan, dst_nodata=np.nan,
    )
    return dst


@functools.cache
def _nearest_cells(fine: str, coarse: str) -> tuple[np.ndarray, np.ndarray]:
    """The row and the column of the coarse grid nearest to each row and column of the fine one."""
    a, b = RASTER_GRIDS[fine], RASTER_GRIDS[coarse]
    rows = np.floor(np.arange(a["ny"]) * a["step"] / b["step"] + 0.5).astype(int).clip(max=b["ny"] - 1)
    return rows, np.floor(np.arange(a["nx"]) * a["step"] / b["step"] + 0.5).astype(int) % b["nx"]


def sea_from_coarse(
    fine_total: np.ndarray, coarse_total: np.ndarray, fine: str, coarse: str, hours: int, lapse: bool,
) -> np.ndarray:
    """fine_total with the coarse model's sums where the fine one is all sea.
    lapse: temperatures, which are brought from the height of the coarse cell to
    sea level, so that the fine model's heights hold for the whole map."""
    rows, cols = _nearest_cells(fine, coarse)
    there = coarse_total[np.ix_(rows, cols)]
    if lapse:
        height = _model_heights(coarse)[np.ix_(rows, cols)]
        there = there + hours * _LAPSE_RATE * np.where(height <= _SEA, 0.0, height)
    return np.where(_model_heights(fine) <= _SEA, there, fine_total)


def zero_at_sea(var_id: str, model: str, totals: list[np.ndarray]) -> list[np.ndarray]:
    """Maps on the grid of `model`; those of ZERO_AT_SEA_VARS with 0 at sea."""
    if var_id not in ZERO_AT_SEA_VARS:
        return totals
    return [np.where(_model_heights(model) <= _SEA, 0.0, total) for total in totals]


@functools.cache
def lapse_from_gfs(model: str) -> np.ndarray:
    """°C to add to GFS temperatures on the grid of `model` for its heights."""
    def heights(name: str) -> np.ndarray:
        found = _model_heights(name)
        return np.where(found <= _SEA, 0.0, found)

    a, b = RASTER_GRIDS["ncep_gfs013"], RASTER_GRIDS[model]
    gfs = reproject_to_grid(
        heights("ncep_gfs013"), a["lat_min"], a["lat_max"], a["lon_min"], a["lon_max"],
        b["ny"], b["nx"], b["lat_min"], b["lat_max"], b["lon_min"], b["lon_max"],
    )
    return (gfs - heights(model)) * _LAPSE_RATE


def compute_raster_final(
    var_id: str,
    agg: str,
    sums: dict[str, np.ndarray],
    n_era5: int,
    n_gfs: int,
) -> np.ndarray:
    """Compute the final output raster from accumulated sums.

    For mode vars sums contains {era5_wc_{code}: count_grid, gfs_stable_wc_…, gfs_forecast_wc_…}.
    For scalar vars sums contains {era5_{raw_var}: sum_grid, gfs_{raw_var}: sum_grid}.
    For VPD, sums contains era5_temperature_2m, era5_dew_point_2m (and optionally gfs_* variants).
    """
    n_total = max(n_era5 + n_gfs, 1)

    if agg == "mode":
        # A window may be made of any of the three: the short ones have no ERA5
        combined = {
            c: sum((counts for key, counts in sums.items() if key == c or str(key).endswith(f"_wc_{c}")), np.zeros_like(next(iter(sums.values()))))
            for c in RASTER_WC_CODES
        }
        if not any(counts.any() for counts in combined.values()):
            raise ValueError(f"{var_id}: no weather codes in {sorted(map(str, sums))}")
        stack = np.stack([combined[c] for c in RASTER_WC_CODES], axis=0)
        best = np.argmax(stack, axis=0)
        return np.array(RASTER_WC_CODES, dtype=np.float32)[best]

    zero = np.zeros_like(next(iter(sums.values())), dtype=np.float64)

    if var_id == "vapor_pressure_deficit":
        vpd_sum = sums.get("era5_vpd", zero) + sums.get("gfs_vpd", zero) + sums.get("gfs_forecast_vpd", zero)
        result = vpd_sum / n_total
        return np.maximum(result, 0.0).astype(np.float32)

    if var_id == "dew_point_2m":
        era5_val = sums.get("era5_dew_point_2m", zero) / max(n_era5, 1)
        gfs_combined = sums.get("gfs_dew_point_2m", zero) + sums.get("gfs_forecast_dew_point_2m", zero)
        if n_gfs > 0 and np.any(gfs_combined != 0):
            gfs_val = gfs_combined / n_gfs
            return ((era5_val * n_era5 + gfs_val * n_gfs) / n_total).astype(np.float32)
        return era5_val.astype(np.float32)

    if var_id == "wind_direction_10m":
        # Keep u and v separate throughout accumulation; derive the direction only here.
        u_sum = (sums.get("era5_wind_u_component_10m", zero)
                 + sums.get("gfs_wind_u_component_10m", zero)
                 + sums.get("gfs_forecast_wind_u_component_10m", zero))
        v_sum = (sums.get("era5_wind_v_component_10m", zero)
                 + sums.get("gfs_wind_v_component_10m", zero)
                 + sums.get("gfs_forecast_wind_v_component_10m", zero))
        mean_u = u_sum / n_total
        mean_v = v_sum / n_total
        # wind_direction_10m: meteorological convention — direction wind comes FROM.
        # atan2(-u, -v): eastward wind (u>0) → 270° (westerly), northward (v>0) → 180° (southerly).
        direction = np.degrees(np.arctan2(-mean_u, -mean_v)) % 360.0
        return direction.astype(np.float32)

    # Generic avg / sum
    combined = zero.copy()
    for key, arr in sums.items():
        combined = combined + arr

    if agg == "avg":
        result = combined / n_total
        if var_id == "cloud_cover":
            result = np.clip(result, 0.0, 100.0)
        elif var_id in ("soil_moisture_0_to_7cm", "shortwave_radiation", "snow_depth"):
            result = np.maximum(result, 0.0)
        return result.astype(np.float32)
    if var_id in ("precipitation", "snowfall_water_equivalent"):
        combined = np.maximum(combined, 0.0)
    return combined.astype(np.float32)


# The sums aren't written as often as the maps, so they have their own meta.
_SUMS_META = "__meta__"


def load_raster_state(
    out_dir: str,
    var_id: str,
    window_label: str,
    suffix: str = "",
) -> tuple[dict[str, np.ndarray] | None, dict | None]:
    """Load existing sums and their meta for a var+window combination.

    Returns (sums, meta) or (None, None) if either file is missing.
    """
    base = Path(out_dir) / f"{var_id}_{window_label}{suffix}"
    meta_path = base.with_suffix(".meta.json")
    sums_path = Path(str(base) + ".sums.npz")
    if not meta_path.exists() or not sums_path.exists():
        return None, None
    with open(meta_path) as fh:
        meta = json.load(fh)
    raw = dict(np.load(sums_path))
    if (saved := raw.pop(_SUMS_META, None)) is not None:
        meta = json.loads(str(saved))
    sums: dict = {}
    for k, v in raw.items():
        try:
            sums[int(k)] = v
        except ValueError:
            sums[k] = v
    return sums, meta


_RASTER_BOUNDS: dict[str, tuple[float, float]] = {
    "cloud_cover": (0.0, 100.0),
}


def _check_raster_bounds(
    final: np.ndarray,
    var_id: str,
    window_label: str,
    suffix: str,
    meta: dict,
) -> None:
    bounds = _RASTER_BOUNDS.get(var_id)
    if bounds is None:
        return
    lo, hi = bounds
    finite = final[np.isfinite(final)]
    if finite.size == 0:
        return
    vmin, vmax = float(finite.min()), float(finite.max())
    eps = 1e-3
    if vmin >= lo - eps and vmax <= hi + eps:
        return
    label = f"{var_id}_{window_label}{suffix}"
    n_era5 = meta.get("n_era5", "?")
    n_gfs_stable = meta.get("n_gfs_stable", "?")
    n_gfs_forecast = meta.get("n_gfs_forecast", "?")
    n_gfs = meta.get("n_gfs", "?")
    ts = meta.get("built_at", "?")
    gfs_start = meta.get("gfs_start_ts", "?")
    gfs_end = meta.get("gfs_end_ts", "?")
    cycle_init = meta.get("gfs_cycle_init_ts", "?")
    print(
        f"  [BOUNDS WARNING] {label} @ {ts}: expected [{lo}, {hi}] "
        f"got [{vmin:.3g}, {vmax:.3g}] "
        f"(n_era5={n_era5} n_gfs_stable={n_gfs_stable} n_gfs_forecast={n_gfs_forecast} n_gfs={n_gfs} "
        f"gfs_start={gfs_start} gfs_end={gfs_end} cycle_init={cycle_init})",
        flush=True,
    )


def save_raster_state(
    out_dir: str,
    var_id: str,
    window_label: str,
    agg: str,
    sums: dict[str, np.ndarray],
    meta: dict,
    suffix: str = "",
    with_sums: bool = True,
) -> None:
    """Write final .npy, .meta.json, and .sums.npz for a var+window combination.
    Without with_sums the old .sums.npz stays, for the next build to go on from.

    The old sums go first and the new ones come last: if this is cut off, there
    are none, and the next build starts the window over instead of going on from
    sums and dates that don't belong together."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    base = Path(out_dir) / f"{var_id}_{window_label}{suffix}"
    npy_path = base.with_suffix(".npy")
    meta_path = base.with_suffix(".meta.json")
    sums_path = Path(str(base) + ".sums.npz")

    final = compute_raster_final(var_id, agg, sums, meta["n_era5"], meta["n_gfs"])
    _check_raster_bounds(final, var_id, window_label, suffix, meta)
    if with_sums:
        sums_path.unlink(missing_ok=True)
    np.save(npy_path, final)
    meta_out = dict(meta)
    if agg != "mode":
        meta_out["render_min"] = float(np.nanmin(final)) if np.any(np.isfinite(final)) else 0.0
        meta_out["render_max"] = float(np.nanmax(final)) if np.any(np.isfinite(final)) else 1.0
    with open(meta_path, "w") as fh:
        json.dump(meta_out, fh, indent=2)
    if not with_sums:
        return
    tmp = Path(str(base) + ".tmp.sums.npz")
    np.savez(tmp, **{str(k): v for k, v in sums.items()}, **{_SUMS_META: np.array(json.dumps(meta_out))})
    tmp.replace(sums_path)

