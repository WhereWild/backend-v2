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

import hashlib
import json
import os
import shutil
import threading
import time
from collections import OrderedDict, defaultdict, deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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

# Environmental lapse rate: T_corrected = T_ERA5 + (z_ERA5 − z_obs) × Γ
# Adjusts ERA5 grid-cell temperature to the observation's actual elevation.
# Γ = 6.5°C/km from U.S. Standard Atmosphere, 1976 (COESA) — https://www.pdas.com/atmos.html
# Same constant and formula used by Open-Meteo (GenericReader.swift, https://github.com/open-meteo/open-meteo).
_LAPSE_RATE = 0.0065  # °C per metre

# Per-model HSURF elevation grid cache {model: np.ndarray shape (ny, nx)}.
_MODEL_ELEV_CACHE: dict[str, np.ndarray] = {}


def _read_model_elevation(model: str, lat_idx: np.ndarray, lon_idx: np.ndarray) -> np.ndarray:
    """Return model surface elevation (m) at the given grid indices.

    Loads HSURF.om from S3 once per model and caches the full grid in RAM
    (~8 MB for ERA5).  Returns NaN for nodata cells (value <= -900 m).
    """
    grid = _MODEL_ELEV_CACHE.get(model)
    if grid is None:
        uri = f"s3://openmeteo/data/{model}/static/HSURF.om"
        try:
            with fsspec.open(uri, mode="rb", s3={"anon": True}) as fh:
                reader = OmFileReader(fh)
                grid = np.asarray(reader[:, :], dtype=np.float64)
        except Exception:
            grid = np.full((1, 1), np.nan)
        grid = np.where(grid <= -900, np.nan, grid)
        _MODEL_ELEV_CACHE[model] = grid
    ny, nx = grid.shape
    li = np.clip(lat_idx, 0, ny - 1)
    lo = np.clip(lon_idx, 0, nx - 1)
    return grid[li, lo]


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
    result = _es(np.asarray(temp_c, dtype=float)) - _es(np.asarray(dew_c, dtype=float))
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
# Reading weather files one grid cell at a time, over the network.
#
# Files that only a few observations need are not downloaded whole. Their cells
# are requested up front, many at once (fetch_cells), and kept: on disk for the
# rest of the run, because layers share variables (temperature is read by three
# of them), or in a dict for an upload.
#
# A cell that can't be read after several tries is reported and has no series.
# Whoever needs it must leave the row null, so that the next run tries again.
# ---------------------------------------------------------------------------

Cell = tuple[int, int]  # (lat_idx, lon_idx)

# Requests at the same time, over all files. The S3 client's own default is 10
# connections, which is what limited this before.
FETCH_WORKERS = int(os.environ.get("TEMPORAL_FETCH_WORKERS", "64"))
S3_OPTIONS = {"anon": True, "config_kwargs": {"max_pool_connections": FETCH_WORKERS}}
_UPLOAD_FETCH_WORKERS = 8  # per layer; an upload runs its layers side by side
_FETCH_ATTEMPTS = 4
_FETCH_RETRY_WAIT_S = 1.0
# Kept per file, so that one file can't grow without limit over many batches.
_MAX_KEPT_CELLS = 5_000

_cell_pool: ThreadPoolExecutor | None = None
_cell_pool_lock = threading.Lock()
_file_locks: defaultdict[str, threading.Lock] = defaultdict(threading.Lock)


def _shared_pool() -> ThreadPoolExecutor:
    global _cell_pool
    with _cell_pool_lock:
        if _cell_pool is None:
            _cell_pool = ThreadPoolExecutor(max_workers=FETCH_WORKERS, thread_name_prefix="cells")
        return _cell_pool


def _retry(read: Callable):
    for attempt in range(_FETCH_ATTEMPTS):
        try:
            return read()
        except Exception:
            if attempt == _FETCH_ATTEMPTS - 1:
                raise
            time.sleep(_FETCH_RETRY_WAIT_S * 2**attempt)


class CellStore:
    """Series already fetched, per file: in `memory` if given, else on disk."""

    def __init__(self, cache_dir: str, memory: dict | None = None) -> None:
        self.memory = memory
        self._dir = cells_dir(cache_dir)

    def load(self, name: str) -> tuple[tuple[int, ...] | None, dict[Cell, np.ndarray]]:
        """(grid shape or None, series by cell)"""
        if self.memory is not None:
            return self.memory.get(name, (None, {}))
        # One mapped array, so that reading a few hours doesn't load all of it
        try:
            kept = np.load(self._dir / f"{name}.npy", mmap_mode="r")
        except FileNotFoundError:
            return None, {}
        cells = kept["cell"][1:].tolist()
        return tuple(kept["cell"][0].tolist()), {(la, lo): kept["series"][i] for i, (la, lo) in enumerate(cells, 1)}

    def save(self, name: str, shape: tuple[int, ...], series: dict[Cell, np.ndarray]) -> None:
        if self.memory is not None:
            self.memory[name] = (shape, series)
            return
        self._dir.mkdir(parents=True, exist_ok=True)
        length = len(next(iter(series.values()))) if series else 0
        table = np.zeros(len(series) + 1, dtype=[("cell", np.int32, (2,)), ("series", np.float32, (length,))])
        table["cell"][0] = shape[:2]  # the first row holds the grid's size
        for i, (cell, values) in enumerate(series.items(), 1):
            table["cell"][i], table["series"][i] = cell, values
        tmp = self._dir / f"{name}.tmp"
        with tmp.open("wb") as f:
            np.save(f, table)
        tmp.replace(self._dir / f"{name}.npy")


def cells_dir(cache_dir: str) -> Path:
    return Path(cache_dir) / "cells"


def clear_cells(cache_dir: str) -> None:
    shutil.rmtree(cells_dir(cache_dir), ignore_errors=True)


def drop_cells(cache_dir: str, model: str, variables: Iterable[str]) -> None:
    for var in variables:
        for prefix in ("chunk_", "year_"):
            for path in cells_dir(cache_dir).glob(f"{model}_{var}_{prefix}*"):
                path.unlink(missing_ok=True)


def fetch_cells(
    name: str, open_file: Callable, cells: Iterable[Cell], store: CellStore,
) -> tuple[tuple[int, ...], dict[Cell, np.ndarray]]:
    """The grid shape of a file and the full series of the given cells; cells
    that couldn't be read are missing. Raises if none could be."""
    with _file_locks[name]:
        shape, kept = store.load(name)
        reader = None
        if shape is None:
            reader = _retry(open_file)
            shape = tuple(reader.shape)
        ny, nx = shape[:2]
        wanted = {(min(max(la, 0), ny - 1), min(max(lo, 0), nx - 1)) for la, lo in cells}
        missing = sorted(wanted - kept.keys())
        if not missing:
            return shape, {c: kept[c] for c in wanted}
        if reader is None:
            reader = _retry(open_file)

        # Neighbours stored in the same compressed block cost one request.
        width = (getattr(reader, "chunks", None) or (1, 1))[1]
        blocks: dict[Cell, list[int]] = defaultdict(list)
        for la, lo in missing:
            blocks[la, lo // width].append(lo)

        def fetch(block: tuple[Cell, list[int]]):
            (la, _), lons = block
            first, last = lons[0], lons[-1]
            try:
                if first == last:
                    return {(la, first): np.asarray(_retry(lambda: reader[la, first, :]))}
                data = np.asarray(_retry(lambda: reader[la, first:last + 1, :]))
                return {(la, lo): data[lo - first].copy() for lo in lons}
            except Exception as exc:
                return exc

        if store.memory is None:
            results = list(_shared_pool().map(fetch, blocks.items()))
        else:
            with ThreadPoolExecutor(max_workers=_UPLOAD_FETCH_WORKERS) as pool:
                results = list(pool.map(fetch, blocks.items()))

        fetched: dict[Cell, np.ndarray] = {}
        failures = [r for r in results if isinstance(r, Exception)]
        for r in results:
            if not isinstance(r, Exception):
                fetched.update(r)
        if failures:
            print(f"[cells] {name}: {len(missing) - len(fetched)} of {len(missing)} cells failed, left for the next run: {failures[0]!r}")
            if not fetched and len(results) > 1:
                raise failures[0]
        found = {c: s for c, s in (kept | fetched).items() if c in wanted}
        everything = kept | fetched
        store.save(name, shape, everything if len(everything) <= _MAX_KEPT_CELLS else found)
        return shape, found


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
    assignment, so we wrap it to attach the local file path for _read_array_cached.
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

# LRU cache for read_array results (keyed by local file path + slice bounds).
# In steady-state incremental runs every window shares the same "add" step, so
# 6 of 7 per-window reads become instant cache hits instead of ~1s disk reads.
# _RA_PENDING coalesces concurrent misses: only the first thread reads; others
# wait on the Event instead of all decompressing the same data simultaneously.
_RA_CACHE: OrderedDict[tuple, np.ndarray] = OrderedDict()
_RA_PENDING: dict[tuple, threading.Event] = {}
_RA_CACHE_MX = threading.Lock()
_RA_CACHE_MAXSIZE = 60  # ~60 × 33 MB ≈ 2 GB worst-case ceiling


def _read_array_cached(reader: OmFileReader, ny: int, nx: int, t0: int, t1: int) -> np.ndarray:
    key = (getattr(reader, "_ww_key", None), t0, t1)
    if key[0] is None:
        return np.asarray(
            reader.read_array((slice(0, ny), slice(0, nx), slice(t0, t1))),
            dtype=np.float64,
        )

    while True:
        with _RA_CACHE_MX:
            if key in _RA_CACHE:
                _RA_CACHE.move_to_end(key)
                return _RA_CACHE[key]
            if key in _RA_PENDING:
                event = _RA_PENDING[key]
            else:
                event = threading.Event()
                _RA_PENDING[key] = event
                break  # this thread is the designated reader
        event.wait()  # another thread is reading — wait then re-check cache

    try:
        data = np.asarray(
            reader.read_array((slice(0, ny), slice(0, nx), slice(t0, t1))),
            dtype=np.float64,
        )
        with _RA_CACHE_MX:
            _RA_CACHE[key] = data
            _RA_CACHE.move_to_end(key)
            while len(_RA_CACHE) > _RA_CACHE_MAXSIZE:
                _RA_CACHE.popitem(last=False)
            del _RA_PENDING[key]
        event.set()
        return data
    except Exception:
        with _RA_CACHE_MX:
            _RA_PENDING.pop(key, None)
        event.set()
        raise


def set_raster_chunk_cache(path: str) -> None:
    global _RASTER_CHUNK_CACHE_DIR
    Path(path).mkdir(parents=True, exist_ok=True)
    _RASTER_CHUNK_CACHE_DIR = path


def _open_chunk(entry: ChunkRange, model: str, variable: str, n_steps: int = -1) -> OmFileReader:
    """Return an OmFileReader for the chunk, attaching _ww_key for the read-array cache.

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


def _open_chunk_s3(entry: ChunkRange, model: str, variable: str) -> OmFileReader:
    """Open a chunk directly from S3 via HTTP range requests — no local download."""
    filename = _chunk_filename(entry)
    path = f"openmeteo/data/{model}/{variable}/{filename}"
    fs = fsspec.filesystem("s3", **S3_OPTIONS)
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


def fetch_source_cells(
    entry: ChunkRange, model: str, variable: str, cells: Iterable[Cell], store: CellStore,
) -> tuple[tuple[int, ...], dict[Cell, np.ndarray]]:
    return fetch_cells(
        cell_file_name(entry, model, variable), lambda: _open_chunk_s3(entry, model, variable), cells, store,
    )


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
_OCC_INDEX_BATCH_ROWS = 500_000


def _occ_index_duckdb_connect() -> duckdb.DuckDBPyConnection:
    """Connection for build_per_layer_occ_indices' scan.

    threads=1 is required for correctness, not just a memory knob: row_idx
    values are how updates find their rows later (apply_staged_updates), so
    row_number() OVER () here must reproduce the exact physical row order of the source file — only guaranteed under
    single-threaded execution. Do not "optimize" this to more threads.
    """
    _OCC_INDEX_DUCKDB_SPILL_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"PRAGMA memory_limit='{_OCC_INDEX_DUCKDB_MEMORY_LIMIT}'")
    con.execute(f"PRAGMA temp_directory='{_OCC_INDEX_DUCKDB_SPILL_DIR.as_posix()}'")
    con.execute("PRAGMA threads=1")
    return con


def _sort_occ_index(source: Path, dest: Path, step: float) -> None:
    con = _occ_index_duckdb_connect()
    try:
        con.execute("RESET threads")
        con.execute(f"""
            COPY (
                SELECT * FROM read_parquet('{source.as_posix()}')
                ORDER BY round(latitude / {step}), round(longitude / {step * _BLOCK}), longitude, "timestamp"
            ) TO '{dest.as_posix()}' (FORMAT PARQUET, ROW_GROUP_SIZE 500000)
        """)
    finally:
        con.close()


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

    Streamed via DuckDB in batches rather than pq.read_table(...).to_pandas()
    on every skip-check column across every layer — that OOM-killed in
    practice on the real ~60M-row, ~180-column occurrences.parquet (up to
    ~77 skip columns loaded fully into memory at once across 11 active
    layers x 7 windows each). row_number() is computed over the whole
    unfiltered table before any filtering is applied, so it still reflects
    true global file positions (matching what a plain sequential read would
    assign) even though validity/scope filtering happens in the same query.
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
    all_skip_cols = list({c for cols in per_layer_cols.values() for c in cols})
    contents = {layer.id: hashlib.sha256() for layer in layers}  # which rows each index holds

    t0 = time.monotonic()

    with ExitStack() as stack:
        writers: dict[str, pq.ParquetWriter] = {
            layer.id: stack.enter_context(pq.ParquetWriter(index_paths[layer.id], _OCC_INDEX_SCHEMA))
            for layer in layers
        }

        if occ_path.exists():
            schema_names = set(pq.read_schema(occ_path).names)
            has_elev = "elevation" in schema_names
            present_skip = [c for c in all_skip_cols if c in schema_names]

            select_cols = [_LAT_COL, _LON_COL, _TIME_COL, "taxon_key"]
            if has_elev:
                select_cols.append("elevation")
            select_cols.extend(present_skip)
            select_sql = ", ".join(f'"{c}"' for c in select_cols)

            where_parts = [
                f'"{_TIME_COL}" IS NOT NULL',
                f'"{_LAT_COL}" IS NOT NULL',
                f'"{_LON_COL}" IS NOT NULL',
                '"taxon_key" IN (SELECT taxon_key FROM scope_keys)',
            ]
            if cutoff is not None:
                where_parts.append(f'"{_TIME_COL}" >= {cutoff!r}')
            where_sql = " AND ".join(where_parts)

            con = _occ_index_duckdb_connect()
            try:
                con.register("scope_keys", pa.table({
                    "taxon_key": pa.array(list(_scope_taxon_keys(roots)), type=pa.string()),
                }))
                reader = con.execute(f"""
                    SELECT row_idx, {select_sql} FROM (
                        SELECT row_number() OVER () - 1 AS row_idx, {select_sql}
                        FROM read_parquet('{occ_path.as_posix()}')
                    )
                    WHERE {where_sql}
                """).to_arrow_reader(_OCC_INDEX_BATCH_ROWS)

                for record_batch in reader:
                    batch = pa.Table.from_batches([record_batch])
                    n_rows = batch.num_rows
                    if n_rows == 0:
                        continue
                    row_idx_arr = batch["row_idx"].to_numpy()
                    times = batch[_TIME_COL].to_numpy(zero_copy_only=False).astype(np.float64)
                    lats = batch[_LAT_COL].to_numpy(zero_copy_only=False).astype(np.float64)
                    lons = batch[_LON_COL].to_numpy(zero_copy_only=False).astype(np.float64)
                    elevs = (
                        batch["elevation"].to_numpy(zero_copy_only=False).astype(np.float64)
                        if has_elev else np.full(n_rows, np.nan)
                    )

                    for layer in layers:
                        layer_cols = per_layer_cols[layer.id]
                        present_g = [c for c in layer_cols if c in present_skip]

                        if layer_cols and len(present_g) == len(layer_cols):
                            layer_done = np.ones(n_rows, dtype=bool)
                            for c in present_g:
                                layer_done &= np.asarray(pc.invert(pc.is_null(batch.column(c))))
                            needs = ~layer_done
                        else:
                            needs = np.ones(n_rows, dtype=bool)  # columns absent → all rows need enrichment

                        contents[layer.id].update(needs.tobytes())
                        if not needs.any():
                            continue

                        writers[layer.id].write_table(pa.table({
                            "taxon_path": pa.array([str(occ_path)] * int(needs.sum()), type=pa.string()),
                            "row_idx":    pa.array(row_idx_arr[needs], type=pa.int64()),
                            "latitude":   pa.array(lats[needs], type=pa.float64()),
                            "longitude":  pa.array(lons[needs], type=pa.float64()),
                            "timestamp":  pa.array(times[needs], type=pa.float64()),
                            "elevation":  pa.array(elevs[needs], type=pa.float64()),
                        }))
                        counts[layer.id] += int(needs.sum())
            finally:
                con.close()

    # By place, so that a batch holds all observations of a grid cell and its
    # weather is read once. Layers that need the same rows share the sorted file.
    done: dict[tuple, Path] = {}
    for layer in layers:
        if not counts[layer.id]:
            continue
        path = index_paths[layer.id]
        key = (contents[layer.id].digest(), layer.grid_step)
        tmp = path.with_suffix(".tmp")
        tmp.unlink(missing_ok=True)
        if key in done:
            os.link(done[key], tmp)
        else:
            _sort_occ_index(path, tmp, layer.grid_step)
            done[key] = path
        tmp.replace(path)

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

# Grid cells per compressed block, along longitude
_BLOCK = 6
# A window needs this share of its hours, else it has no value: a total over
# half of the period would just look like a dry one.
_MIN_COVERAGE = 0.95
# A missing value counts as final when the data has moved on this far, and as
# "not there yet" (null, tried again by the next run) before.
_FINAL_AFTER_S = 30 * 86400
# Temperatures inside VPD and weather codes are corrected to the observation's
# elevation in steps of this many °C, one series per step.
_ELEVATION_STEP = 0.5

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
    cells: set[Cell] | None  # None: enough of them to download the whole file

    @property
    def key(self) -> FileKey:
        return self.variable, self.entry.source, self.entry.chunk_num


def layer_variables(layer: TemporalLayer) -> list[str]:
    return list(layer.sources) or [layer.id]


def layer_indices(layer: TemporalLayer, min_date: str | None = None) -> dict[str, ChunkIndex]:
    return {var: build_chunk_index(layer.model, var, min_date=min_date) for var in layer_variables(layer)}


def locate(occ_table: pa.Table, layer: TemporalLayer, resolution: float) -> Located:
    lats, lons, times = (occ_table[c].to_numpy() for c in ("latitude", "longitude", "timestamp"))
    ny, nx = int(round(180.0 / layer.grid_step)) + 1, int(round(360.0 / layer.grid_step))
    lat, lon = _grid_indices_batch(lats, lons, ny, nx, layer.grid_mode, layer.grid_step)
    hours = times / resolution
    hour = np.floor(hours + 0.5).astype(np.int64)
    elevation = (
        occ_table["elevation"].to_numpy() if "elevation" in occ_table.schema.names else np.full(len(times), np.nan)
    )
    order = np.lexsort((times, lon // _BLOCK, lat))
    return Located(
        row=occ_table["row_idx"].to_numpy(), lat=lat, lon=lon, hour=hour,
        hour_accum=np.ceil(hours).astype(np.int64), elevation=elevation, time=times,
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


def plan_files(
    indices: dict[str, ChunkIndex], batches: Iterable[tuple[Located, Units]], max_requests: float,
) -> list[FileNeed]:
    """Every file the units read, in time order. Files that at most
    `max_requests` blocks need (for a year; less for shorter files) come with
    the grid cells to request."""
    cells, spans = [], []  # (lat, lon) and (block id, first, last) of every cell of every unit
    for obs, units in batches:
        unit = np.repeat(np.arange(len(units)), units.end - units.start)
        pairs = np.unique(unit * 10_000 + obs.lon)
        unit, lon = pairs // 10_000, pairs % 10_000
        cells.append(np.column_stack([units.lat[unit], lon]))
        spans.append(np.column_stack([units.lat[unit] * 10_000 + units.block[unit], units.first[unit], units.last[unit]]))
    if not cells:
        return []
    cell, span = np.concatenate(cells), np.concatenate(spans)
    needs = []
    for var, index in indices.items():
        for entry in index.ranges:
            first, last = _valid_hours(entry, index.resolution)
            used = (span[:, 1] <= last) & (span[:, 2] >= first)
            requests = len(np.unique(span[used, 0]))
            if not requests:
                continue
            sparse = requests <= max_requests * min(1.0, (entry.file_offset + entry.time_len) / 8760)
            needs.append(FileNeed(var, entry, {(la, lo) for la, lo in np.unique(cell[used], axis=0).tolist()} if sparse else None))
    return needs


def fetch_file(need: FileNeed, model: str, cache_dir: str, memory: dict | None = None) -> None:
    if need.cells is None:
        _download_chunk(need.entry, model, need.variable, cache_dir)
    else:
        fetch_source_cells(need.entry, model, need.variable, need.cells, CellStore(cache_dir, memory))


class CellUnavailableError(Exception):
    """A grid cell couldn't be read; its observations stay null."""


class SeriesReader:
    """Continuous hourly series over all files of a layer's variables, once
    fetch_file has been through the plan."""

    def __init__(
        self, indices: dict[str, ChunkIndex], needs: Iterable[FileNeed], model: str, cache_dir: str,
        memory: dict | None = None,
    ) -> None:
        self._model, self._store, self._cache_dir = model, CellStore(cache_dir, memory), cache_dir
        self._whole = {need.key: need.cells is None for need in needs}
        self._files = {
            var: [(entry, *_valid_hours(entry, index.resolution)) for entry in index.ranges]
            for var, index in indices.items()
        }
        self._open: dict[FileKey, Any] = {}

    def _source(self, var: str, entry: ChunkRange):
        key = (var, entry.source, entry.chunk_num)
        source = self._open.get(key)
        if source is None:
            if self._whole.get(key):
                source = OmFileReader(str(_download_chunk(entry, self._model, var, self._cache_dir)))
            else:
                source = self._store.load(cell_file_name(entry, self._model, var))[1]
            self._open[key] = source
        return source

    def read(self, var: str, lat: int, lons: np.ndarray, first: int, last: int) -> np.ndarray:
        """(lons, hours) from `first` to `last` hour, NaN where there is no data."""
        out = np.full((len(lons), last - first + 1), np.nan, dtype=np.float32)
        for entry, file_first, file_last in self._files[var]:
            a, b = max(first, file_first), min(last, file_last)
            if a > b:
                continue
            source = self._source(var, entry)
            steps = slice(a - file_first + entry.file_offset, b - file_first + entry.file_offset + 1)
            to = slice(a - first, b - first + 1)
            if isinstance(source, dict):
                for i, lon in enumerate(lons.tolist()):
                    series = source.get((lat, lon))
                    if series is None:
                        raise CellUnavailableError(f"{var} {entry.source}_{entry.chunk_num} cell {lat},{lon}")
                    out[i, to] = series[steps]
            else:
                base = int(lons[0])
                out[:, to] = np.asarray(source[lat, base:int(lons[-1]) + 1, steps]).reshape(-1, b - a + 1)[lons - base]
        return out


def _elevation_offsets(layer: TemporalLayer, obs: Located) -> np.ndarray:
    """°C to add to the grid's temperature for each observation; 0 where unknown."""
    if not np.isfinite(obs.elevation).any():
        return np.zeros(len(obs))
    offset = (_read_model_elevation(layer.model, obs.lat, obs.lon) - obs.elevation) * _LAPSE_RATE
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
    layer: TemporalLayer, series: dict[str, np.ndarray], at: np.ndarray, at_accum: np.ndarray,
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

    if not layer.sources:
        accumulated = layer.accumulated
        out = _means(series[layer.id], at_accum if accumulated else at, steps, total=layer.agg == "sum")
        return out + offset[:, None] if layer.id in ELEVATION_CORRECTABLE_VARS else out

    # Not linear in temperature, so one series per elevation step
    out = np.full((len(at), len(steps)), np.nan)
    offset = np.round(offset / _ELEVATION_STEP) * _ELEVATION_STEP
    reach = max(steps.values())
    for step in np.unique(offset):
        which = np.flatnonzero(offset == step)
        lo = max(0, int(at[which].min()) - reach + 1)
        hi = int(max(at[which].max(), at_accum[which].max())) + 1
        part = {var: s[lo:hi] for var, s in series.items()}
        now, now_accum = at[which] - lo, at_accum[which] - lo
        temperature = part["temperature_2m"] + step
        if layer.id == "vapor_pressure_deficit":
            out[which] = _means(vpd_kpa(temperature, part["dew_point_2m"] + step), now, steps)
            continue
        cloud, precip, snow = (part[v] for v in ("cloud_cover", "precipitation", "snowfall_water_equivalent"))
        codes = weather_code_array(cloud, precip, snow, resolution, temp=temperature)
        # In the last hour, use the accumulated values that cover the time.
        latest = weather_code_array(cloud[now], precip[now_accum], snow[now_accum], resolution, temp=temperature[now])
        out[which] = _modes(codes, now, latest, steps)
    return out


def _modes(codes: np.ndarray, at: np.ndarray, latest: np.ndarray, steps: dict[int, int]) -> np.ndarray:
    """Most frequent code per window (the lowest of equals), with `latest` in
    place of the last hour's."""
    known = np.unique(np.concatenate([codes[np.isfinite(codes)], latest[np.isfinite(latest)]]))
    out = np.full((len(at), len(steps)), np.nan)
    if not len(known):
        return out
    counts = np.empty((len(steps), len(at), len(known)), dtype=np.int32)
    for k, code in enumerate(known):
        upto = np.concatenate([[0], np.cumsum(codes == code, dtype=np.int32)])
        for w, length in enumerate(steps.values()):
            counts[w, :, k] = upto[at] - upto[np.maximum(at - length + 1, 0)] + (latest == code)
    for w, length in enumerate(steps.values()):
        enough = counts[w].sum(axis=1) >= length * _MIN_COVERAGE
        out[enough, w] = known[counts[w].argmax(axis=1)][enough]
    return out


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
    for start, end, lat, first, last in zip(*(getattr(units, f).tolist() for f in ("start", "end", "lat", "first", "last"))):
        lons, cell = np.unique(obs.lon[start:end], return_inverse=True)
        try:
            series = {var: reader.read(var, lat, lons, first, last) for var in layer_variables(layer)}
        except CellUnavailableError as exc:
            unread, error = unread + end - start, exc
            continue
        done[start:end] = True
        for i in range(len(lons)):
            which = start + np.flatnonzero(cell == i)
            values[which] = _cell_values(
                layer, {var: s[i] for var, s in series.items()},
                obs.hour[which] - first, obs.hour_accum[which] - first, offsets[which], steps, resolution,
            )
    if unread:
        print(f"[cells] {layer.id}: {unread} observations left for the next run, e.g. {error}")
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


def start_worker(layer: TemporalLayer, indices: dict[str, ChunkIndex], needs: list[FileNeed], cache_dir: str) -> None:
    index = indices[layer_variables(layer)[0]]
    _worker.update(
        layer=layer, resolution=index.resolution, latest_end=index.latest_end_time,
        steps=window_steps(index.resolution, tuple(layer.windows)),
        reader=SeriesReader(indices, needs, layer.model, cache_dir),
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

_ROW_COL = "row_idx"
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


def stage_updates(updates: Updates) -> None:
    """Save one batch of updates, to be applied after the ones already saved."""
    for name, columns in updates.items():
        pairs = [ids for pairs in columns.values() for ids, _ in pairs]
        if not pairs:
            continue
        rows = np.unique(np.concatenate(pairs)).astype(np.int64)
        table = {_ROW_COL: pa.array(rows)}
        for column, pairs in columns.items():
            values, computed = np.zeros(len(rows), dtype=np.float32), np.zeros(len(rows), dtype=bool)
            for ids, vals in pairs:
                at = np.searchsorted(rows, ids)
                values[at], computed[at] = vals, True
            table[column] = pa.array(values, mask=~computed, from_pandas=False)

        occ_path = Path(name)
        staging = _updates_dir(occ_path)
        staging.mkdir(exist_ok=True)
        if not (staging / _UPDATES_SOURCE).exists():
            (staging / _UPDATES_SOURCE).write_text(_file_fingerprint(occ_path))
        dest = staging / f"{len(list(staging.glob('*.parquet'))):05d}.parquet"
        tmp = dest.with_suffix(".tmp")
        pq.write_table(pa.table(table), tmp, compression="zstd", row_group_size=_UPDATE_BATCH_ROWS)
        tmp.replace(dest)


class _StagedBatch:
    """Reads one staged file from front to back."""

    def __init__(self, path: Path) -> None:
        self._file = pq.ParquetFile(path)
        self.columns = [c for c in self._file.schema_arrow.names if c != _ROW_COL]
        self._batches = self._file.iter_batches(batch_size=_UPDATE_BATCH_ROWS)
        self._next = next(self._batches, None)

    def rows_before(self, end: int) -> Iterator[pa.RecordBatch]:
        """The rows not returned yet that are below position `end`."""
        while self._next is not None:
            batch = self._next
            n = int(np.searchsorted(batch[_ROW_COL].to_numpy(), end))
            if n:
                yield batch.slice(0, n)
            if n < batch.num_rows:
                self._next = batch.slice(n)
                return
            self._next = next(self._batches, None)

    def close(self) -> None:
        self._file.close()


def _patch_table(table: pa.Table, start: int, columns: list[str], updates: list[pa.RecordBatch]) -> pa.Table:
    """`table`, whose first row is at position `start`, with the updates applied
    in order. Every one of `columns` is in the result, null where unknown, in the
    4-byte precision of the weather data."""
    for column in columns:
        at = table.schema.get_field_index(column)
        if at >= 0:
            current = table.column(at)
            values = np.array(current.to_numpy(), dtype=np.float32)
            known = np.array(current.is_valid().to_numpy())
        else:
            values, known = np.zeros(len(table), dtype=np.float32), np.zeros(len(table), dtype=bool)
        for update in updates:
            if column not in update.schema.names:
                continue
            new = update[column]
            computed = new.is_valid().to_numpy(zero_copy_only=False)
            rows = update[_ROW_COL].to_numpy()[computed] - start
            values[rows], known[rows] = new.to_numpy(zero_copy_only=False)[computed], True
        result = pa.array(values, mask=~known, from_pandas=False)
        table = table.set_column(at, column, result) if at >= 0 else table.append_column(column, result)
    return table


def apply_staged_updates(occ_path: Path) -> None:
    """Rewrite occ_path with all staged updates, then delete them. Streams one
    row group at a time: the file is far larger than memory."""
    staging = _updates_dir(occ_path)
    if not staging.exists():
        return
    source, paths = staging / _UPDATES_SOURCE, sorted(staging.glob("*.parquet"))
    if not (paths and source.exists() and occ_path.exists() and source.read_text() == _file_fingerprint(occ_path)):
        if paths:
            print(f"[updates] dropping {len(paths)} staged batches: {occ_path.name} is not the file they were made for")
        shutil.rmtree(staging)
        return

    t0 = time.monotonic()
    print(f"[updates] applying {len(paths)} staged batches to {occ_path.name}")
    batches = [_StagedBatch(p) for p in paths]
    columns = list(dict.fromkeys(c for b in batches for c in b.columns))
    source_file = pq.ParquetFile(occ_path)
    n_groups = source_file.metadata.num_row_groups
    starts = np.r_[0, np.cumsum([source_file.metadata.row_group(i).num_rows for i in range(n_groups)])].tolist()

    def patched(group: int) -> pa.Table:
        updates = [rows for b in batches for rows in b.rows_before(starts[group + 1])]
        return _patch_table(source_file.read_row_group(group), starts[group], columns, updates)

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
    shutil.rmtree(staging)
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


def _read_hours(
    index: ChunkIndex, model: str, variable: str, start_ts: float, n: int, shape: tuple[int, int],
) -> np.ndarray:
    """(ny, nx, n) from start_ts on, over as many files as it takes; NaN where
    there is no data."""
    out = np.full((*shape, n), np.nan)
    first = int(round(start_ts / index.resolution))
    for entry in index.ranges:
        file_first, file_last = _valid_hours(entry, index.resolution)
        a, b = max(first, file_first), min(first + n - 1, file_last)
        if a > b:
            continue
        t0 = a - file_first + entry.file_offset
        reader = _open_chunk(entry, model, variable, n_steps=b - a + 1)
        data = _read_array_cached(reader, *shape, t0, t0 + b - a + 1)
        out[:, :, a - first:a - first + data.shape[2]] = data
    return out


def accumulate_raster(
    model: str,
    variable: str,
    start_ts: float,
    end_ts: float,
    chunk_index: ChunkIndex,
) -> tuple[np.ndarray, int]:
    """Sum all hourly slices in [start_ts, end_ts] across the full native grid.

    Streams each chunk directly from S3 via fsspec (no local download).

    Returns:
        (sum_grid: float64 shape (ny, nx), n_steps: int)
        NaN values in the source are excluded from the sum.
    """
    grid = RASTER_GRIDS[model]
    flipud = grid["flipud"]

    total_sum: np.ndarray | None = None
    n_steps = 0
    resolution = chunk_index.resolution

    for entry in chunk_index.ranges:
        if entry.end < start_ts:
            continue
        if entry.start > end_ts:
            break

        t0 = int(round((max(entry.start, start_ts) - entry.start) / resolution)) + entry.file_offset
        t1 = int(round((min(entry.end, end_ts) - entry.start) / resolution)) + 1 + entry.file_offset
        t1 = min(entry.file_offset + entry.time_len, t1)
        if t1 <= t0:
            continue

        parts = WIND_COMPONENTS if variable == RASTER_WIND_SPEED else (variable,)
        readers = [_open_chunk(entry, model, part, n_steps=t1 - t0) for part in parts]
        ny, nx, _ = readers[0].shape

        if total_sum is None:
            total_sum = np.zeros((ny, nx), dtype=np.float64)

        sub = 24
        for ts in range(t0, t1, sub):
            te = min(ts + sub, t1)
            chunk_data = _read_array_cached(readers[0], ny, nx, ts, te)
            if len(readers) > 1:
                chunk_data = np.hypot(chunk_data, _read_array_cached(readers[1], ny, nx, ts, te))
            total_sum += np.nansum(chunk_data, axis=2)

        n_steps += t1 - t0

    if total_sum is None:
        g = RASTER_GRIDS[model]
        ny, nx = g.get("ny", 1), g.get("nx", 1)
        return np.zeros((ny, nx), dtype=np.float64), 0

    if flipud:
        total_sum = np.flipud(total_sum)
    return total_sum, n_steps


def accumulate_vpd_raster(
    model: str,
    start_ts: float,
    end_ts: float,
    t_cidx: ChunkIndex,
    td_cidx: ChunkIndex,
) -> tuple[np.ndarray, int]:
    """Accumulate sum of vpd_kpa(T[t], Td[t]) per timestep across the full native grid.

    Both temperature_2m and dew_point_2m are on the same model (e.g. copernicus_era5_land).
    Uses time-range lookup for Td chunks so chunk file naming differences are handled.

    Returns (vpd_sum: float64 (ny, nx), n_steps: int).
    """
    grid = RASTER_GRIDS[model]
    flipud = grid["flipud"]
    resolution = t_cidx.resolution

    total_sum: np.ndarray | None = None
    n_steps = 0

    for t_entry in t_cidx.ranges:
        if t_entry.end < start_ts:
            continue
        if t_entry.start > end_ts:
            break

        t0 = int(round((max(t_entry.start, start_ts) - t_entry.start) / resolution)) + t_entry.file_offset
        t1 = int(round((min(t_entry.end, end_ts) - t_entry.start) / resolution)) + 1 + t_entry.file_offset
        t1 = min(t_entry.file_offset + t_entry.time_len, t1)
        if t1 <= t0:
            continue

        t_reader = _open_chunk(t_entry, model, "temperature_2m", n_steps=t1 - t0)
        ny, nx, _ = t_reader.shape

        if total_sum is None:
            total_sum = np.zeros((ny, nx), dtype=np.float64)

        sub = 24
        for ts in range(t0, t1, sub):
            te = min(ts + sub, t1)
            step_ts = t_entry.start + (ts - t_entry.file_offset) * resolution

            t_data = _read_array_cached(t_reader, ny, nx, ts, te)

            td_entry, td_t0 = _chunk_entry_for_time(td_cidx, step_ts)
            if td_entry is None:
                continue
            td_reader = _open_chunk(td_entry, model, "dew_point_2m", n_steps=t1 - t0)
            batch_len = te - ts
            td_data = _read_array_cached(td_reader, ny, nx, td_t0, td_t0 + batch_len)
            if td_data.shape[2] < batch_len:
                t_data = t_data[:, :, :td_data.shape[2]]

            vpd_batch = vpd_kpa(t_data, td_data)
            total_sum += np.nansum(vpd_batch, axis=2)

        n_steps += t1 - t0

    if total_sum is None:
        g = RASTER_GRIDS[model]
        ny, nx = g.get("ny", 1), g.get("nx", 1)
        return np.zeros((ny, nx), dtype=np.float64), 0

    if flipud:
        total_sum = np.flipud(total_sum)
    return total_sum, n_steps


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
    gfs_model = "ncep_gfs013"
    gfs_grid = RASTER_GRIDS[gfs_model]
    dst_grid = RASTER_GRIDS[dst_model]
    flipud = gfs_grid["flipud"]
    resolution = t_cidx.resolution

    total_sum_gfs: np.ndarray | None = None
    n_steps = 0

    for t_entry in t_cidx.ranges:
        if t_entry.end < start_ts:
            continue
        if t_entry.start > end_ts:
            break

        t0 = int(round((max(t_entry.start, start_ts) - t_entry.start) / resolution)) + t_entry.file_offset
        t1 = int(round((min(t_entry.end, end_ts) - t_entry.start) / resolution)) + 1 + t_entry.file_offset
        t1 = min(t_entry.file_offset + t_entry.time_len, t1)
        if t1 <= t0:
            continue

        t_reader = _open_chunk(t_entry, gfs_model, "temperature_2m", n_steps=t1 - t0)
        ny, nx, _ = t_reader.shape

        if total_sum_gfs is None:
            total_sum_gfs = np.zeros((ny, nx), dtype=np.float64)

        sub = 24
        for ts in range(t0, t1, sub):
            te = min(ts + sub, t1)
            step_ts = t_entry.start + (ts - t_entry.file_offset) * resolution

            t_data = _read_array_cached(t_reader, ny, nx, ts, te)

            rh_entry, rh_t0 = _chunk_entry_for_time(rh_cidx, step_ts)
            if rh_entry is None:
                continue
            rh_reader = _open_chunk(rh_entry, gfs_model, "relative_humidity_2m", n_steps=t1 - t0)
            batch_len = te - ts
            rh_data = _read_array_cached(rh_reader, ny, nx, rh_t0, rh_t0 + batch_len)
            if rh_data.shape[2] < batch_len:
                t_data = t_data[:, :, :rh_data.shape[2]]

            td_batch = _rh_to_dew_point(t_data, rh_data)
            vpd_batch = td_batch if dew_point else vpd_kpa(t_data, td_batch)
            total_sum_gfs += np.nansum(vpd_batch, axis=2)

        n_steps += t1 - t0

    if total_sum_gfs is None:
        ny, nx = gfs_grid.get("ny", 1), gfs_grid.get("nx", 1)
        total_sum_gfs = np.zeros((ny, nx), dtype=np.float64)

    if flipud:
        total_sum_gfs = np.flipud(total_sum_gfs)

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
    flipud = grid["flipud"]
    resolution = cloud_index.resolution

    counts: dict[int, np.ndarray | None] = {c: None for c in RASTER_WC_CODES}

    for cc_entry in cloud_index.ranges:
        if cc_entry.end < start_ts:
            continue
        if cc_entry.start > end_ts:
            break

        t0 = int(round((max(cc_entry.start, start_ts) - cc_entry.start) / resolution)) + cc_entry.file_offset
        t1 = int(round((min(cc_entry.end, end_ts) - cc_entry.start) / resolution)) + 1 + cc_entry.file_offset
        t1 = min(cc_entry.file_offset + cc_entry.time_len, t1)
        if t1 <= t0:
            continue

        cc_reader = _open_chunk(cc_entry, model, "cloud_cover", n_steps=t1 - t0)
        rny, rnx, _ = cc_reader.shape
        ny, nx = rny, rnx

        if counts[0] is None:
            for c in RASTER_WC_CODES:
                counts[c] = np.zeros((ny, nx), dtype=np.int32)

        # Read in batches of 24 (matching accumulate_raster) so _read_array_cached
        # LRU entries are shared with concurrent standalone cloud/precip/snow builds.
        _sub = 24

        for ts in range(t0, t1, _sub):
            te = min(ts + _sub, t1)
            batch_start_ts = cc_entry.start + (ts - cc_entry.file_offset) * resolution
            cc_batch = _read_array_cached(cc_reader, ny, nx, ts, te)
            pr_batch, sw_batch, t_batch = (
                None if index is None else _read_hours(index, model, var, batch_start_ts, te - ts, (ny, nx))
                for index, var in (
                    (precip_index, "precipitation"), (swe_index, "snowfall_water_equivalent"), (temp_index, "temperature_2m"),
                )
            )
            for j in range(te - ts):
                codes = weather_code_array(
                    cc_batch[:, :, j], pr_batch[:, :, j], sw_batch[:, :, j],
                    resolution, temp=None if t_batch is None else t_batch[:, :, j],
                )
                for c in RASTER_WC_CODES:
                    counts[c] += (codes == c).astype(np.int32)

    # Initialise to zero arrays if no data was found
    g = RASTER_GRIDS[model]
    ny0, nx0 = g.get("ny", 1), g.get("nx", 1)
    result: dict[int, np.ndarray] = {}
    for c in RASTER_WC_CODES:
        arr = counts[c] if counts[c] is not None else np.zeros((ny0, nx0), dtype=np.int32)
        result[c] = np.flipud(arr) if (flipud and counts[c] is not None) else arr
    return result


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


def compute_raster_final(
    var_id: str,
    agg: str,
    sums: dict[str, np.ndarray],
    n_era5: int,
    n_gfs: int,
) -> np.ndarray:
    """Compute the final output raster from accumulated sums.

    For mode vars sums contains {wc_code: count_grid}.
    For scalar vars sums contains {era5_{raw_var}: sum_grid, gfs_{raw_var}: sum_grid}.
    For VPD, sums contains era5_temperature_2m, era5_dew_point_2m (and optionally gfs_* variants).
    """
    n_total = max(n_era5 + n_gfs, 1)

    if agg == "mode":
        zero_wc = np.zeros_like(next(iter(sums.values())))
        if f"era5_wc_{RASTER_WC_CODES[0]}" in sums:
            combined = {
                c: sums.get(f"era5_wc_{c}", zero_wc)
                + sums.get(f"gfs_stable_wc_{c}", zero_wc)
                + sums.get(f"gfs_forecast_wc_{c}", zero_wc)
                for c in RASTER_WC_CODES
            }
        else:
            combined = {c: sums.get(c, zero_wc) for c in RASTER_WC_CODES}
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
        elif var_id in ("soil_moisture_0_to_7cm", "shortwave_radiation"):
            result = np.maximum(result, 0.0)
        return result.astype(np.float32)
    if var_id in ("precipitation", "snowfall_water_equivalent"):
        combined = np.maximum(combined, 0.0)
    return combined.astype(np.float32)


def load_raster_state(
    out_dir: str,
    var_id: str,
    window_label: str,
    suffix: str = "",
) -> tuple[dict[str, np.ndarray] | None, dict | None]:
    """Load existing sums and meta for a var+window combination.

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
) -> None:
    """Write final .npy, .meta.json, and .sums.npz for a var+window combination."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    base = Path(out_dir) / f"{var_id}_{window_label}{suffix}"
    npy_path = base.with_suffix(".npy")
    meta_path = base.with_suffix(".meta.json")
    sums_path = Path(str(base) + ".sums.npz")

    final = compute_raster_final(var_id, agg, sums, meta["n_era5"], meta["n_gfs"])
    _check_raster_bounds(final, var_id, window_label, suffix, meta)
    np.save(npy_path, final)
    meta_out = dict(meta)
    if agg != "mode":
        meta_out["render_min"] = float(np.nanmin(final)) if np.any(np.isfinite(final)) else 0.0
        meta_out["render_max"] = float(np.nanmax(final)) if np.any(np.isfinite(final)) else 1.0
    with open(meta_path, "w") as fh:
        json.dump(meta_out, fh, indent=2)
    np.savez(sums_path, **{str(k): v for k, v in sums.items()})

