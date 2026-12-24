# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Build and incrementally update aggregate rasters for all temporal variables.

On first run: full rebuild from ERA5 + GFS013 chunks.
On subsequent runs: incremental sliding-window update —
  1. Drop oldest hours that fell off the window
  2. Add newest hours since last run
  3. Recompute final output and save

Sidecar files per raster:
  {var}_{window}.npy       — final output (avg, sum, or mode); read by the API
  {var}_{window}.meta.json — bookkeeping timestamps and counts
  {var}_{window}.sums.npz  — raw component sums / mode count grids (for incremental updates)

Sources:
  - ERA5 (copernicus_era5, 0.25°): temp, dew_point, soil, vpd, cloud, precip, swe, weather_code
  - ERA5-Land (copernicus_era5_land, 0.1°), with WW_LAND_MAPS=1: as for observations,
    goes before ERA5 where there is land. Such a map is on its grid as a whole.
  - GFS013 (ncep_gfs013, 0.125°): ~6-day ERA5 gap fill
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import fsspec
import httpx
import numpy as np

from config.config import load_config
from util.temporal import (
    ELEVATION_CORRECTABLE_VARS,
    RASTER_GRIDS,
    RASTER_WC_CODES,
    RASTER_WIND_SPEED,
    WIND_COMPONENTS,
    ChunkIndex,
    _chunk_entry_for_time,
    _download_chunk,
    accumulate_raster,
    accumulate_raster_mode,
    accumulate_vpd_raster,
    accumulate_vpd_raster_gfs,
    build_chunk_index,
    lapse_from_gfs,
    load_raster_state,
    remove_unused_days,
    reproject_to_grid,
    save_raster_state,
    sea_from_coarse,
    set_raster_chunk_cache,
    zero_at_sea,
)

_TEMPORAL_STATUS_PUSH_URL = os.environ.get("WHEREWILD_STATUS_PUSH_URL", "")
_NOTIFY_URL = os.environ.get("WHEREWILD_NOTIFY_URL", "")
# A down push target fails every 30-minute tick; ping the bot at most once per
# this many hours per kind of failure.
_PUSH_ALERT_EVERY_S = float(os.environ.get("WW_PUSH_ALERT_HOURS", "6")) * 3600
_PUSH_ALERT_STATE = Path("logs/.push_alert_state.json")


def _floor_to_6h(last_modified: datetime) -> float:
    h = (last_modified.hour // 6) * 6
    return last_modified.replace(hour=h, minute=0, second=0, microsecond=0).timestamp()


def _gfs_detect_cycle(
    gfs_cidx: dict[str, ChunkIndex],
    gfs_end_ts: float,
    max_window_h: int,
    fs: fsspec.AbstractFileSystem,
    prior_last_modified: dict[str, str],
) -> tuple[bool, float, dict[str, str]]:
    """Check S3 LastModified for all GFS chunks that could affect this run.

    Returns (changed, new_cycle_init_ts, new_last_modified_dict).
    new_cycle_init_ts = floor(max(LastModified), 6h), whether or not it is new here:
    a run that was interrupted leaves windows of an earlier cycle behind.
    """
    unique_chunks: dict[str, tuple[object, str, str]] = {}
    for gv, cidx in gfs_cidx.items():
        window_start = gfs_end_ts - max_window_h * 3600
        for ts in [window_start, gfs_end_ts]:
            entry, _ = _chunk_entry_for_time(cidx, ts)
            if entry is not None and entry.source != "year":
                key = f"{gv}_{entry.chunk_num}"
                if key not in unique_chunks:
                    unique_chunks[key] = (entry, "ncep_gfs013", gv)

    new_lm: dict[str, str] = {}
    latest: datetime | None = None
    changed = False

    for key, (entry, model, gv) in unique_chunks.items():
        fname = f"chunk_{entry.chunk_num}.om"
        uri = f"s3://openmeteo/data/{model}/{gv}/{fname}"
        try:
            info = fs.info(uri)
            lm = info.get("LastModified")
            if lm is None:
                continue
            lm_str = str(lm)
            new_lm[key] = lm_str
            changed = changed or lm_str != prior_last_modified.get(key)
            if latest is None or lm > latest:
                latest = lm
        except Exception as e:
            print(f"  [cycle-detect] HEAD {uri}: {e}")

    return changed, _floor_to_6h(latest) if latest else 0.0, new_lm


def _alert_push_failure(kind: str, detail: str) -> None:
    """Tell the WhereWild bot (the same /notify listener rebuild.py uses) that a
    push failed, at most once per _PUSH_ALERT_EVERY_S per kind. Silently drops
    if WHEREWILD_NOTIFY_URL is unset or the bot can't be reached."""
    if not _NOTIFY_URL:
        return
    try:
        try:
            state = json.loads(_PUSH_ALERT_STATE.read_text())
        except (OSError, ValueError):
            state = {}
        now = time.time()
        if now - float(state.get(kind, 0)) < _PUSH_ALERT_EVERY_S:
            return
        httpx.post(_NOTIFY_URL, json={"event": "push_failed", "kind": kind, "detail": detail[:300]}, timeout=5)
        state[kind] = now
        _PUSH_ALERT_STATE.parent.mkdir(parents=True, exist_ok=True)
        _PUSH_ALERT_STATE.write_text(json.dumps(state))
    except Exception as exc:
        print(f"push alert: failed: {exc}")


def _push_temporal_state(state: dict) -> None:
    if not _TEMPORAL_STATUS_PUSH_URL:
        return
    try:
        url = _TEMPORAL_STATUS_PUSH_URL.rstrip("/") + "/internal/temporal-state"
        httpx.post(url, json=state, timeout=5)
    except Exception as exc:
        print(f"temporal status push: failed: {exc}")
        _alert_push_failure("temporal status push", f"{_TEMPORAL_STATUS_PUSH_URL}: {exc}")


# ---------------------------------------------------------------------------
# Variable config
# ---------------------------------------------------------------------------

WINDOW_HOURS = [1, 8, 24, 72, 168, 720, 2160, 4320, 6480, 8760]
WINDOW_LABELS: dict[int, str] = {1: "1h", 8: "8h", 24: "24h", 72: "3d", 168: "7d", 720: "30d", 2160: "90d", 4320: "180d", 6480: "270d", 8760: "365d"}
FORECAST_HOURS = [1, 8, 24, 72, 168]

# Building a long window from nothing keeps a thread's day-sized arrays in memory
# for many minutes, so only this many run at once.
_LONG_WINDOW_H = 720
_long_builds = threading.BoundedSemaphore(int(os.environ.get("TEMPORAL_LONG_BUILDS", "2")))

VAR_CONFIGS: dict[str, dict] = {
    "temperature_2m": {
        "era5_model": "copernicus_era5",
        "era5_var": "temperature_2m",
        "gfs_var": "temperature_2m",
        "agg": "avg",
    },
    "dew_point_2m": {
        "era5_model": "copernicus_era5",
        "era5_var": "dew_point_2m",
        "gfs_derived_needs": ["temperature_2m", "relative_humidity_2m"],
        "agg": "avg",
    },
    "soil_temperature_0_to_7cm": {
        "era5_model": "copernicus_era5",
        "era5_var": "soil_temperature_0_to_7cm",
        "gfs_var": "soil_temperature_0_to_10cm",
        "agg": "avg",
    },
    "soil_moisture_0_to_7cm": {
        "era5_model": "copernicus_era5",
        "era5_var": "soil_moisture_0_to_7cm",
        "gfs_var": "soil_moisture_0_to_10cm",
        "agg": "avg",
    },
    "cloud_cover": {
        "era5_model": "copernicus_era5",
        "era5_var": "cloud_cover",
        "gfs_var": "cloud_cover",
        "agg": "avg",
    },
    "precipitation": {
        "era5_model": "copernicus_era5",
        "era5_var": "precipitation",
        "gfs_var": "precipitation",
        "agg": "sum",
    },
    "snowfall_water_equivalent": {
        "era5_model": "copernicus_era5",
        "era5_var": "snowfall_water_equivalent",
        "gfs_var": "snowfall_water_equivalent",
        "agg": "sum",
    },
    "vapor_pressure_deficit": {
        "era5_model": "copernicus_era5",
        "era5_derived_needs": ["temperature_2m", "dew_point_2m"],
        "gfs_derived_needs": ["temperature_2m", "relative_humidity_2m"],
        "agg": "avg",
    },
    "wind_speed_10m": {
        "era5_model": "copernicus_era5",
        "era5_var": "wind_speed_10m",
        "gfs_var": "wind_speed_10m",
        "agg": "avg",
    },
    "wind_direction_10m": {
        "era5_model": "copernicus_era5",
        "era5_derived_needs": ["wind_u_component_10m", "wind_v_component_10m"],
        "gfs_derived_needs": ["wind_u_component_10m", "wind_v_component_10m"],
        "agg": "avg",
    },
    "shortwave_radiation": {
        "era5_model": "copernicus_era5",
        "era5_var": "shortwave_radiation",
        "gfs_var": "shortwave_radiation",
        "agg": "avg",
    },
    "weather_code_simple": {
        "era5_model": "copernicus_era5",
        "agg": "mode",
        # sources: cloud_cover, precipitation, snowfall_water_equivalent, temperature_2m
    },
}

ERA5_LAND = "copernicus_era5_land"
_LAND_VARS = (
    "temperature_2m", "dew_point_2m", "soil_temperature_0_to_7cm", "soil_moisture_0_to_7cm", "vapor_pressure_deficit",
)
# Goes into the state of a map: sums made by other rules aren't gone on with
_LAND_RULES = "era5-land 1"
# The sums of ERA5-Land's grid are many GB for all maps, and going on from sums
# that are some hours old takes little longer
_LAND_SUMS_EVERY_S = 6 * 3600


def map_configs(land: bool) -> dict[str, dict]:
    """What the maps are made of. land: by the same rules as the values of observations."""
    if not land:
        return VAR_CONFIGS
    configs = {
        var: {**cfg, "finer_model": ERA5_LAND, "rules": _LAND_RULES} if var in _LAND_VARS else cfg
        for var, cfg in VAR_CONFIGS.items()
    }
    # On a map, a cell is at the model's own height, so the model's snow is right
    configs["weather_code_simple"] = {**VAR_CONFIGS["weather_code_simple"], "snow_as_is": True, "rules": _LAND_RULES}
    configs["snow_depth"] = {
        "era5_model": ERA5_LAND, "era5_var": "snow_depth", "gfs_var": "snow_depth", "agg": "avg",
        "rules": _LAND_RULES,
    }
    return configs


# ---------------------------------------------------------------------------
# Helpers: raw variable lists
# ---------------------------------------------------------------------------

def _era5_raw_vars(cfg: dict) -> list[str]:
    if "era5_var" in cfg:
        return [cfg["era5_var"]]
    return list(cfg.get("era5_derived_needs", []))


def _gfs_raw_vars(cfg: dict) -> list[str]:
    if "gfs_var" in cfg:
        return [cfg["gfs_var"]]
    return list(cfg.get("gfs_derived_needs", []))


def _raster_index(model: str, raw_var: str) -> ChunkIndex:
    return build_chunk_index(model, WIND_COMPONENTS[0] if raw_var == RASTER_WIND_SPEED else raw_var)


def _files_by_var(indices: dict, var_of=lambda key: key) -> dict:
    """The indices whose variable has files of its own."""
    return {key: index for key, index in indices.items() if var_of(key) != RASTER_WIND_SPEED}


def _gfs_grid(model: str = "ncep_gfs013") -> dict:
    return RASTER_GRIDS[model]


def _reproject_gfs_to(src: np.ndarray, dst_model: str) -> np.ndarray:
    """Reproject a lat-ascending GFS 0.125° grid to the target model's native grid."""
    gfs = RASTER_GRIDS["ncep_gfs013"]
    dst = RASTER_GRIDS[dst_model]
    return reproject_to_grid(
        src,
        gfs["lat_min"], gfs["lat_max"], gfs["lon_min"], gfs["lon_max"],
        dst["ny"], dst["nx"],
        dst["lat_min"], dst["lat_max"], dst["lon_min"], dst["lon_max"],
    )


def _accum_gfs_mode_reproj(
    start: float, end: float,
    gfs_cc, gfs_pr, gfs_sw,
    dst_model: str,
    gfs_temp=None,
) -> dict | None:
    """Accumulate GFS mode count arrays and reproject to dst_model grid."""
    if end < start or not (gfs_cc and gfs_pr and gfs_sw):
        return None
    counts = accumulate_raster_mode("ncep_gfs013", start, end, gfs_cc, gfs_pr, gfs_sw, gfs_temp)
    gfs_g = RASTER_GRIDS["ncep_gfs013"]
    dst_g = RASTER_GRIDS[dst_model]
    result = {}
    for c in RASTER_WC_CODES:
        result[c] = np.round(reproject_to_grid(
            counts[c].astype(np.float32),
            gfs_g["lat_min"], gfs_g["lat_max"], gfs_g["lon_min"], gfs_g["lon_max"],
            dst_g["ny"], dst_g["nx"],
            dst_g["lat_min"], dst_g["lat_max"], dst_g["lon_min"], dst_g["lon_max"],
            resampling="nearest",
        )).astype(np.int32)
    return result


# ---------------------------------------------------------------------------
# One var + window
#
# A window is made of three buckets of hours, each with its own sums:
#
#   era5      from the start of the window to the last ERA5 hour
#   stable    GFS after that, before the latest GFS cycle: values no longer change
#   forecast  GFS from the latest cycle on: replaced as a whole by the next cycle
#
# As time goes on, hours enter and leave EVERY bucket: ERA5 takes hours over from
# GFS, a new cycle moves forecast hours to stable, and the oldest hours leave the
# window. An hour that isn't taken out of the bucket it leaves is counted twice
# until the next build from nothing. This happened for a long time when there
# were separate functions for a new cycle, for more hours of the same cycle and
# for forecast maps, so there is only this one way to move a window. Whatever
# changes here, test_sliding_equals_a_fresh_build has to hold.
# ---------------------------------------------------------------------------

Hours = tuple[float, float]  # first and last hour; empty if last < first


def _bucket_hours(w_start: float, era5_end: float, gfs_end: float, cycle_init: float, step: float) -> dict[str, Hours]:
    gfs_start = max(era5_end + step, w_start)
    # Without a known cycle all of GFS may still change
    stable_end = min(cycle_init - step, gfs_end) if cycle_init > 0 else gfs_start - step
    return {
        "era5": (w_start, era5_end),
        "stable": (gfs_start, stable_end),
        "forecast": (max(gfs_start, stable_end + step), gfs_end),
    }


def _hour_count(hours: Hours, step: float) -> int:
    return max(0, int(round((hours[1] - hours[0]) / step)) + 1)


def _moves(old: Hours, new: Hours, step: float) -> list[tuple[int, Hours]] | None:
    """What to add (1) and take out (-1) to get from old to new; None if reading
    the new hours from nothing is less work."""
    if _hour_count((max(old[0], new[0]), min(old[1], new[1])), step) == 0:
        return None
    moves = [
        (-1, (old[0], new[0] - step)), (-1, (new[1] + step, old[1])),
        (1, (new[0], old[0] - step)), (1, (old[1] + step, new[1])),
    ]
    moves = [(sign, hours) for sign, hours in moves if _hour_count(hours, step)]
    return moves if sum(_hour_count(hours, step) for _, hours in moves) < _hour_count(new, step) else None


FINER = "finer:"  # before a variable's name: its index in the finer model


def _bucket_keys(var_id: str, cfg: dict, bucket: str) -> list[str]:
    """Names of a bucket's sums, as compute_raster_final expects them."""
    if cfg["agg"] == "mode":
        prefix = {"era5": "era5_wc_", "stable": "gfs_stable_wc_", "forecast": "gfs_forecast_wc_"}[bucket]
        return [f"{prefix}{c}" for c in RASTER_WC_CODES]
    prefix = {"era5": "era5_", "stable": "gfs_", "forecast": "gfs_forecast_"}[bucket]
    if var_id == "vapor_pressure_deficit":
        return [f"{prefix}vpd"]
    if var_id == "dew_point_2m":
        return [f"{prefix}dew_point_2m"]
    return [f"{prefix}{raw}" for raw in (_era5_raw_vars(cfg) if bucket == "era5" else _gfs_raw_vars(cfg))]


def _accumulate_hours(
    var_id: str, cfg: dict, bucket: str, hours: Hours, cidx: dict[str, ChunkIndex],
) -> tuple[list[np.ndarray], int] | None:
    """Sums over the hours, in the order of _bucket_keys, on the variable's own
    grid, and how many hours there were; None if a source is missing."""
    start, end = hours
    is_era5 = bucket == "era5"
    finer = cfg.get("finer_model", "")
    map_model = finer or cfg["era5_model"]
    lapse = var_id in ELEVATION_CORRECTABLE_VARS

    if cfg["agg"] == "mode":
        sources = [cidx.get(v) for v in ("cloud_cover", "precipitation", "snowfall_water_equivalent")]
        if not all(sources):
            return None
        temperature = None if cfg.get("snow_as_is") else cidx.get("_temperature_for_wc" if is_era5 else "temperature_2m")
        if is_era5:
            counts = accumulate_raster_mode(map_model, start, end, *sources, temperature)  # type: ignore[arg-type]
        else:
            counts = _accum_gfs_mode_reproj(start, end, *sources, map_model, temperature)
        return [counts[c] for c in RASTER_WC_CODES], _hour_count(hours, sources[0].resolution)  # type: ignore[index, union-attr]

    raw_vars = _era5_raw_vars(cfg) if is_era5 else _gfs_raw_vars(cfg)
    if not raw_vars or not all(cidx.get(raw) for raw in raw_vars):
        return None

    def era5(model: str, indices: list[ChunkIndex]) -> tuple[list[np.ndarray], int]:
        if var_id == "vapor_pressure_deficit":
            total, n = accumulate_vpd_raster(model, start, end, *indices)
            return [total], n
        found = [accumulate_raster(model, raw, start, end, index) for raw, index in zip(raw_vars, indices)]
        return [total for total, _ in found], found[-1][1]

    if is_era5:
        totals, n = era5(cfg["era5_model"], [cidx[raw] for raw in raw_vars])
        if finer:
            if not all(cidx.get(FINER + raw) for raw in raw_vars):
                return None
            fine, n = era5(finer, [cidx[FINER + raw] for raw in raw_vars])
            totals = [sea_from_coarse(a, b, finer, cfg["era5_model"], n, lapse) for a, b in zip(fine, totals)]
        return zero_at_sea(var_id, map_model, totals), n

    if var_id in ("vapor_pressure_deficit", "dew_point_2m"):
        total, n = accumulate_vpd_raster_gfs(start, end, *(cidx[raw] for raw in raw_vars), map_model, dew_point=var_id == "dew_point_2m")
        totals = [total]
    else:
        totals, n = [], 0
        for raw in raw_vars:
            total, n = accumulate_raster("ncep_gfs013", raw, start, end, cidx[raw])
            totals.append(_reproject_gfs_to(total.astype(np.float32), map_model).astype(np.float64))
    if finer and lapse:
        totals = [total + n * lapse_from_gfs(map_model) for total in totals]
    return zero_at_sea(var_id, map_model, totals), n


class _SharedSums:
    """Sums that several windows of one run need: those that reach further back
    than ERA5 all have the same GFS hours. Whoever comes first adds them up, the
    others wait for it. The arrays must not be changed.

    A key ends with the first and last hour: a forecast further ahead goes on
    from the sums of the one before, which start at the same hour."""

    def __init__(self, max_bytes: int = 4 * 2**30) -> None:
        self._max_bytes = max_bytes
        self._bytes = 0
        self._lock = threading.Lock()
        self._futures: OrderedDict[tuple, Future] = OrderedDict()
        self._sizes: dict[tuple, int] = {}

    def beginning(self, key: tuple) -> tuple[float, tuple[list[np.ndarray], int]] | None:
        """(last hour, sums) of the longest finished sums that start like the key's."""
        with self._lock:
            ends = [k[-1] for k, size in self._sizes.items() if k[:-1] == key[:-1] and k[-1] < key[-1] and size]
            if not ends:
                return None
            return max(ends), self._futures[(*key[:-1], max(ends))].result()

    def get(self, key: tuple, compute: Callable[[], tuple[list[np.ndarray], int] | None]) -> tuple[list[np.ndarray], int] | None:
        with self._lock:
            future = self._futures.get(key)
            mine = future is None
            if future is None:
                future = self._futures[key] = Future()
            self._futures.move_to_end(key)
        if not mine:
            return future.result()
        try:
            result = compute()
        except BaseException as exc:
            with self._lock:
                del self._futures[key]
            future.set_exception(exc)
            raise
        future.set_result(result)
        with self._lock:
            self._sizes[key] = sum(a.nbytes for a in result[0]) if result else 0
            self._bytes += self._sizes[key]
            for old in [k for k in self._futures if k in self._sizes]:
                if self._bytes <= self._max_bytes:
                    break
                del self._futures[old]
                self._bytes -= self._sizes.pop(old)
        return result


def _build_window(
    var_id: str,
    cfg: dict,
    window_h: int,
    window_label: str,
    now_ts: float,
    era5_end_ts: float,
    gfs_end_ts: float,
    era5_cidx: dict[str, ChunkIndex],
    gfs_cidx: dict[str, ChunkIndex],
    out_dir: str,
    suffix: str = "",
    cycle_init_ts: float = 0.0,
    gfs_version: str = "",
    state: tuple[dict[str, np.ndarray] | None, dict | None] = (None, None),
    shared: _SharedSums | None = None,
) -> None:
    """Write a window that ends at now_ts, going on from a saved state if there
    is one and from nothing otherwise. Forecasts are only gone on with while
    `gfs_version`, which stands for the contents of the GFS files, is the same."""
    agg = cfg["agg"]
    step = next((c.resolution for c in list(era5_cidx.values()) + list(gfs_cidx.values()) if c is not None), 3600.0)
    old_sums, old_meta = state
    if old_sums is None or old_meta is None or old_meta.get("rules", "") != cfg.get("rules", ""):
        old_sums, old_meta = {}, {}
    old_cycle = float(old_meta.get("gfs_cycle_init_ts", 0.0))
    old_version = old_meta.get("gfs_version", "")
    cycle_init_ts, gfs_version = cycle_init_ts or old_cycle, gfs_version or old_version

    w_start = now_ts - (window_h - 1) * 3600
    new = _bucket_hours(w_start, era5_end_ts, gfs_end_ts, cycle_init_ts, step)
    old = _bucket_hours(
        float(old_meta["era5_window_start_ts"]), float(old_meta["era5_end_ts"]), float(old_meta["gfs_end_ts"]), old_cycle, step,
    ) if old_meta else {}

    def add_up(bucket: str, hours: Hours) -> tuple[list[np.ndarray], int] | None:
        with _long_builds if _hour_count(hours, step) >= _LONG_WINDOW_H else nullcontext():
            return _accumulate_hours(var_id, cfg, bucket, hours, era5_cidx if bucket == "era5" else gfs_cidx)

    def go_on(shared: _SharedSums, key: tuple, bucket: str, hours: Hours) -> tuple[list[np.ndarray], int] | None:
        begun = shared.beginning(key)
        if begun is None:
            return add_up(bucket, hours)
        last, (totals, n) = begun
        rest = add_up(bucket, (last + step, hours[1]))
        return None if rest is None else ([a + b for a, b in zip(totals, rest[0])], n + rest[1])

    sums: dict[str, np.ndarray] = {}
    counts = {"era5": 0, "stable": 0, "forecast": 0}
    for bucket, hours in new.items():
        keys = _bucket_keys(var_id, cfg, bucket)
        old_n = int(old_meta.get({"era5": "n_era5", "stable": "n_gfs_stable", "forecast": "n_gfs_forecast"}[bucket], 0))
        usable = (
            old_n > 0
            and all(key in old_sums for key in keys)
            # A number of hours that doesn't fit means that it was moved wrongly
            and (bucket == "era5" or old_n == _hour_count(old[bucket], step))
            # Other files have other values for the same hours
            and (bucket != "forecast" or (cycle_init_ts == old_cycle and cycle_init_ts > 0 and gfs_version == old_version))
        )
        moves = _moves(old[bucket], hours, step) if usable else None
        if moves is None:
            totals, n, moves = None, 0, [(1, hours)] if _hour_count(hours, step) else []
        else:
            totals, n = [old_sums[key] for key in keys], old_n
        for sign, part in moves:
            if shared is None:
                got = add_up(bucket, part)
            else:
                # Both kinds of GFS hours come from the same files
                key = (var_id, "era5" if bucket == "era5" else "gfs", *(round(ts) for ts in part))
                got = shared.get(key, partial(go_on, shared, key, bucket, part))
            if got is None:
                totals, n = None, 0
                break
            totals = got[0] if totals is None else [a + sign * b for a, b in zip(totals, got[0])]
            n += sign * got[1]
        if totals is None:
            if bucket == "era5" and _hour_count(hours, step):
                print(f"  [{window_label}] {var_id}: no ERA5 data, skipping")
                return
            continue
        sums.update(zip(keys, [np.maximum(t, 0) for t in totals] if agg == "mode" else totals))
        counts[bucket] = max(n, 0)
    if not sums:
        print(f"  [{window_label}] {var_id}: no data, skipping")
        return

    sums_at = float(old_meta.get("sums_at", 0))
    with_sums = not (
        cfg.get("rules") and now_ts - sums_at < _LAND_SUMS_EVERY_S and cycle_init_ts == old_cycle and gfs_version == old_version
    )
    save_raster_state(out_dir, var_id, window_label, agg, sums, {
        "var_id": var_id, "window_h": window_h, "window_label": window_label,
        "era5_window_start_ts": w_start, "era5_end_ts": era5_end_ts,
        "gfs_start_ts": new["stable"][0],
        "gfs_end_ts": gfs_end_ts,
        "gfs_cycle_init_ts": cycle_init_ts, "gfs_version": gfs_version,
        "n_era5": counts["era5"], "n_gfs": counts["stable"] + counts["forecast"],
        "n_gfs_stable": counts["stable"], "n_gfs_forecast": counts["forecast"],
        "built_at": datetime.fromtimestamp(now_ts, tz=UTC).isoformat(),
        **({"rules": cfg["rules"], "sums_at": now_ts if with_sums else sums_at} if cfg.get("rules") else {}),
    }, suffix=suffix, **({} if with_sums else {"with_sums": False}))
    print(
        f"  [{window_label}] {var_id}{suffix}: {counts['era5']}h ERA5 + {counts['stable']}h GFS-stable + {counts['forecast']}h GFS-fc",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Forecast aggregates
# ---------------------------------------------------------------------------

def _build_forecast_aggregates(
    var_configs: dict,
    windows: list[tuple[int, str]],
    now_ts: float,
    era5_end_ts: float,
    gfs_data_end_ts: float,
    era5_cidx_by_var: dict[str, dict[str, ChunkIndex]],
    gfs_cidx: dict[str, ChunkIndex],
    out_dir: str,
    max_workers: int = 8,
    cycle_init_ts: float = 0.0,
    gfs_version: str = "",
) -> None:
    print("\n=== forecast aggregate builds ===")
    shared = _SharedSums()
    for forecast_h in FORECAST_HOURS:
        future_ts = now_ts + forecast_h * 3600
        suffix = f"__f{forecast_h:03d}h"
        print(f"\n--- +{forecast_h}h forecast ---", flush=True)
        t0 = time.perf_counter()

        def _process(vid: str, cfg: dict, wh: int, wl: str) -> None:
            state = load_raster_state(out_dir, vid, wl, suffix=suffix)
            if state[0] is None:
                state = load_raster_state(out_dir, vid, wl)  # the window that ends now
            _build_window(vid, cfg, wh, wl, future_ts, era5_end_ts, min(gfs_data_end_ts, future_ts),
                          era5_cidx_by_var.get(vid, {}), gfs_cidx, out_dir, suffix=suffix,
                          cycle_init_ts=cycle_init_ts, gfs_version=gfs_version, state=state, shared=shared)

        combos = [(vid, cfg, wh, wl) for vid, cfg in var_configs.items() for wh, wl in windows]
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(_process, vid, cfg, wh, wl): (vid, wl) for vid, cfg, wh, wl in combos}
            for fut in as_completed(futures):
                if exc := fut.exception():
                    vid, wl = futures[fut]
                    print(f"  ERROR [{wl}] {vid} +{forecast_h}h: {exc}", flush=True)

        print(f"  +{forecast_h}h done in {time.perf_counter() - t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _push_rasters(out_dir: str) -> None:
    """Sync temporal rasters to the configured destination.

    Set WW_TEMPORAL_RASTER_DEST to an rclone remote path to push directly to
    the production server (e.g. "user@host:/path/to/data/gis/temporal/rasters").
    Falls back to B2 if unset.
    """
    transfers = os.environ.get("WW_RCLONE_TRANSFERS", "16")
    dest = os.environ.get("WW_TEMPORAL_RASTER_DEST")
    if not dest:
        remote = os.environ.get("WW_B2_WRITER_REMOTE", "wherewild-localdev-writer")
        bucket = os.environ.get("WW_B2_BUCKET", "wherewild-data")
        prefix = os.environ.get("WW_B2_PREFIX", "data")
        dest = f"{remote}:{bucket}/{prefix}/gis/temporal/rasters" if prefix else f"{remote}:{bucket}/gis/temporal/rasters"
    print(f"\n=== pushing rasters to: {dest} ===")
    result = subprocess.run([
        "rclone", "sync", out_dir, dest,
        "--fast-list",
        # The sums are only there for the next build
        "--exclude", "*.sums.npz",
        "--transfers", transfers,
        "--stats-one-line",
        "--stats", "1m",
    ])
    if result.returncode != 0:
        print(f"  rclone sync exited {result.returncode}")
        _alert_push_failure("temporal raster push", f"rclone sync exited {result.returncode} -> {dest}")
    else:
        print("  upload complete")


def _prefetch_chunks(
    gfs_cidx: dict[str, ChunkIndex],
    era5_cidx_flat: dict[tuple[str, str], ChunkIndex],  # (era5_model, raw_var) → ChunkIndex
    gfs_end_ts: float,
    era5_end_ts: float,
    old_era5_end_ts: float,
    window_hours: list[int],
    cache_dir: str,
) -> set[str]:
    """Download all chunk files needed for this run in parallel before processing.

    Covers:
    - GFS: add position (gfs_end_ts) + window drop positions that GFS covers
    - ERA5: window drop positions that ERA5 covers
    - ERA5: quality-swap zone ([old_era5_end, era5_end_ts]) when ERA5 has advanced

    Multiple timestamps that resolve to the same file are deduplicated.
    Returns the set of local filenames that are needed (used by cleanup).
    """
    # needed maps local_filename → (entry, model, raw_var, is_frontier)
    # is_frontier=True triggers an S3 freshness check on the cached file so that
    # new GFS model cycles (which rewrite the rolling frontier chunk in-place on
    # S3) are picked up without waiting for the chunk to age out of the cache.
    needed: dict[str, tuple[object, str, str, bool]] = {}

    # GFS: add step + all window drop steps
    for gv, cidx in gfs_cidx.items():
        # The chunk containing gfs_end_ts is the live frontier — Open-Meteo
        # rewrites it on every GFS cycle run, so we must check S3 freshness.
        frontier_entry, _ = _chunk_entry_for_time(cidx, gfs_end_ts)
        frontier_chunk_num = frontier_entry.chunk_num if frontier_entry is not None else None

        # Hours that ERA5 covers are ERA5's in every window (below); GFS is still
        # read for those it only just took over.
        timestamps = [gfs_end_ts] + [ts for wh in window_hours if (ts := gfs_end_ts - wh * 3600) >= old_era5_end_ts]
        for ts in timestamps:
            entry, _ = _chunk_entry_for_time(cidx, ts)
            if entry is not None and entry.source != "year":
                key = f"ncep_gfs013_{gv}_chunk_{entry.chunk_num}.om"
                is_frontier = entry.chunk_num == frontier_chunk_num
                # Preserve is_frontier=True if already set by an earlier timestamp
                if key not in needed or is_frontier:
                    needed[key] = (entry, "ncep_gfs013", gv, is_frontier)

    # ERA5: quality-swap zone — when ERA5 has advanced since last run we need
    # both the ERA5 data to add and the ERA5 chunk files covering that period.
    # ERA5 chunks are sealed/immutable once written; no freshness check needed.
    if era5_end_ts > old_era5_end_ts:
        for (era5_model, rv), cidx in era5_cidx_flat.items():
            for ts in (old_era5_end_ts + cidx.resolution, era5_end_ts):
                entry, _ = _chunk_entry_for_time(cidx, ts)
                if entry is not None and entry.source != "year":
                    key = f"{era5_model}_{rv}_chunk_{entry.chunk_num}.om"
                    if key not in needed:
                        needed[key] = (entry, era5_model, rv, False)

    # ERA5: the hours that drop out of the longer windows
    for (era5_model, rv), cidx in era5_cidx_flat.items():
        for wh in window_hours:
            ts = gfs_end_ts - wh * 3600
            entry, _ = _chunk_entry_for_time(cidx, ts) if ts <= era5_end_ts else (None, -1)
            if entry is not None and entry.source != "year":
                needed.setdefault(f"{era5_model}_{rv}_chunk_{entry.chunk_num}.om", (entry, era5_model, rv, False))

    if not needed:
        return set()

    frontier_count = sum(1 for _, _, _, f in needed.values() if f)
    print(f"  pre-fetching {len(needed)} chunk(s) ({frontier_count} frontier) in parallel …", flush=True)
    t0 = time.perf_counter()

    def _fetch(entry: object, model: str, rv: str, is_frontier: bool) -> None:
        _download_chunk(entry, model, rv, cache_dir, check_freshness=is_frontier)

    # A file is partly in memory while it is downloaded
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = [pool.submit(_fetch, e, m, v, f) for e, m, v, f in needed.values()]
        for f in futures:
            f.result()

    print(f"  pre-fetch done in {time.perf_counter() - t0:.1f}s", flush=True)
    return set(needed.keys())


def _cleanup_chunk_cache(cache_dir: Path, needed_filenames: set[str]) -> None:
    """Remove chunk_*.om files that aren't needed for this run or the next.

    Any chunk not in needed_filenames is stale — either too old to fall within
    any aggregation window or superseded by a newer chunk.  year_*.om files are
    never touched (they're immutable and kept forever).
    """
    if not cache_dir.exists():
        return

    removed = 0
    for p in cache_dir.rglob("chunk_*.om"):
        if p.name not in needed_filenames:
            try:
                p.unlink()
                removed += 1
            except Exception as exc:
                print(f"  [cleanup] could not remove {p}: {exc}")

    if removed:
        print(f"  [cleanup] removed {removed} stale chunk_*.om file(s) from {cache_dir}")


def main() -> None:
    cfg = load_config("global")
    out_dir = cfg.temporal_raster_out_dir
    force = cfg.temporal_raster_force_rebuild
    only_vars = [v.strip() for v in cfg.temporal_raster_vars.split(",") if v.strip()] or None
    only_windows = [w.strip() for w in cfg.temporal_raster_windows.split(",") if w.strip()] or None

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    set_raster_chunk_cache(str(Path(out_dir).parent / "chunks"))

    t_main = time.perf_counter()

    land = os.environ.get("WW_LAND_MAPS", "0") == "1"
    var_configs = {k: v for k, v in map_configs(land).items() if only_vars is None or k in only_vars}
    windows = [(h, WINDOW_LABELS[h]) for h in WINDOW_HOURS if only_windows is None or WINDOW_LABELS[h] in only_windows]

    state_path = Path(out_dir) / "temporal_state.json"
    started_at = datetime.now(UTC)

    # Read prior state before any S3 contact
    prior_state: dict = {}
    if state_path.exists():
        try:
            prior_state = json.loads(state_path.read_text())
        except Exception:
            pass

    # If a prior run is still in-progress and its PID is alive, exit cleanly.
    if prior_state.get("status") == "running":
        running_pid = prior_state.get("pid")
        if running_pid is not None:
            try:
                os.kill(int(running_pid), 0)
                alive = True
            except (ProcessLookupError, PermissionError):
                alive = False
            if alive:
                print(f"build_temporal already running (pid {running_pid}), exiting.")
                return

    fs = fsspec.filesystem("s3", anon=True)

    def _read_meta(model: str) -> dict:
        with fs.open(f"s3://openmeteo/data/{model}/static/meta.json") as fh:
            return json.loads(fh.read())

    # ── ERA5 meta — short-circuit if unchanged and window hasn't slid ────
    now_ts = round(datetime.now(UTC).timestamp() / 3600) * 3600

    era5_meta   = _read_meta("copernicus_era5")
    era5_end_ts = float(era5_meta["data_end_time"])
    if land:
        # The files say when their data ends: the first hour that isn't there. Counted as
        # there, it is a zero in every sum, and nothing puts its value in later on.
        era5_end_ts = min(era5_end_ts, float(_read_meta(ERA5_LAND)["data_end_time"])) - 3600
    prev_era5_end = prior_state.get("era5_end_ts")

    if (not force
            and prior_state.get("status") == "completed"
            and prev_era5_end == era5_end_ts
            and prior_state.get("now_ts") == now_ts):
        # ERA5 unchanged and window hasn't slid — check GFS before deciding to skip
        gfs_meta        = _read_meta("ncep_gfs013")
        gfs_data_end_ts = float(gfs_meta["data_end_time"])
        gfs_end_ts      = min(gfs_data_end_ts, now_ts)
        if prior_state.get("gfs_end_ts") == gfs_end_ts:
            print("=== no new data and window unchanged, skipping ===")
            return
    else:
        gfs_meta        = _read_meta("ncep_gfs013")
        gfs_data_end_ts = float(gfs_meta["data_end_time"])
        gfs_end_ts      = min(gfs_data_end_ts, now_ts)

    # ── Probe GFS for snow_depth ──────────────────────────────────────────
    try:
        fs.ls("s3://openmeteo/data/ncep_gfs013/snow_depth")
        print("GFS snow_depth: available")
    except Exception:
        if "snow_depth" in var_configs:
            var_configs["snow_depth"] = {k: v for k, v in var_configs["snow_depth"].items() if k != "gfs_var"}
        print("GFS snow_depth: not found, ERA5-land only")

    max_window_h = max(h for h, _ in windows)

    # Log advancement vs prior run so update cadence becomes visible over time
    prev_gfs_end = prior_state.get("gfs_end_ts")
    era5_adv = f"+{int((era5_end_ts - prev_era5_end) / 3600)}h" if prev_era5_end and era5_end_ts > prev_era5_end else "same"
    gfs_adv  = f"+{int((gfs_end_ts  - prev_gfs_end)  / 3600)}h" if prev_gfs_end  and gfs_end_ts  > prev_gfs_end  else "same"
    print(f"ERA5 ends: {datetime.fromtimestamp(era5_end_ts, tz=UTC).strftime('%Y-%m-%dT%HZ')} ({era5_adv})")
    print(f"GFS  ends: {datetime.fromtimestamp(gfs_end_ts,  tz=UTC).strftime('%Y-%m-%dT%HZ')} ({gfs_adv})")
    print(f"Now:       {datetime.fromtimestamp(now_ts, tz=UTC).strftime('%Y-%m-%dT%HZ')}  max_window={max_window_h}h  force={force}\n")

    same_data = (
        prev_era5_end == era5_end_ts
        and prev_gfs_end == gfs_end_ts
        and prior_state.get("now_ts") == now_ts
    )

    _now_real = time.time()

    # Resume vars already finished in a prior interrupted run with the same data
    resume_completed: set[str] = set()
    if same_data and prior_state.get("status") in ("running", "failed"):
        resume_completed = set(prior_state.get("completed_vars", []))
        if resume_completed:
            print(f"=== resuming: skipping {len(resume_completed)} already-completed var(s) ===")

    completed_vars: list[str] = list(resume_completed)
    forecast_done: list[bool] = [
        same_data and bool(prior_state.get("forecast_completed"))
    ]
    gfs_chunk_last_modified: dict = {}  # populated after cycle detection
    new_cycle_init_ts: float = 0.0     # set after cycle detection

    def _write_state(status: str, *, skipped: bool = False, error: str | None = None) -> None:
        state: dict = {
            "status": status,
            "pid": os.getpid() if status == "running" else None,
            "started_at": started_at.isoformat(),
            "era5_end_ts": era5_end_ts,
            "gfs_end_ts": gfs_end_ts,
            "now_ts": now_ts,
            "last_check_ts": _now_real,
            "skipped": skipped,
            "completed_vars": completed_vars,
            "forecast_completed": forecast_done[0],
            "gfs_chunk_last_modified": gfs_chunk_last_modified,
        }
        if status == "completed":
            state["completed_at"] = datetime.now(UTC).isoformat()
            state["duration_s"] = round(time.perf_counter() - t_main)
        if error is not None:
            state["error"] = error
        tmp = state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(state_path)
        _push_temporal_state(state)

    _write_state("running")

    try:
        # ── Build chunk indices ────────────────────────────────────────────────
        print("=== building chunk indices ===")

        # Collect all GFS vars needed
        gfs_raw_needed: set[str] = set()
        for vcfg in var_configs.values():
            gfs_raw_needed.update(_gfs_raw_vars(vcfg))
        # weather_code needs mode GFS sources
        if "weather_code_simple" in var_configs:
            gfs_raw_needed.update(["cloud_cover", "precipitation", "snowfall_water_equivalent", "temperature_2m"])

        gfs_cidx: dict[str, ChunkIndex] = {}
        for gv in sorted(gfs_raw_needed):
            try:
                gfs_cidx[gv] = _raster_index("ncep_gfs013", gv)
                print(f"  GFS {gv}: {len(gfs_cidx[gv].ranges)} range(s)")
            except Exception as e:
                print(f"  GFS {gv}: unavailable ({e})")

        # Detect GFS cycle update via S3 LastModified comparison.
        # chunk_num only changes ~every 20 days; LastModified changes every 6h cycle.
        import fsspec as _fsspec
        _fs = _fsspec.filesystem("s3", anon=True)
        prev_lm: dict = prior_state.get("gfs_chunk_last_modified", {})
        max_window_h = max((h for h, _ in windows), default=168)
        gfs_cycle_changed, new_cycle_init_ts, gfs_chunk_last_modified = _gfs_detect_cycle(
            _files_by_var(gfs_cidx), gfs_end_ts, max_window_h, _fs, prev_lm
        )
        gfs_version = max(gfs_chunk_last_modified.values(), default="")
        if gfs_cycle_changed:
            from datetime import datetime as _dt
            cycle_label = _dt.fromtimestamp(new_cycle_init_ts, tz=UTC).strftime("%Y-%m-%dT%HZ")
            print(f"  GFS cycle changed → new cycle_init_ts={cycle_label}, will re-derive GFS sums", flush=True)

        era5_cidx_by_var: dict[str, dict[str, ChunkIndex]] = {}
        for var_id, vcfg in var_configs.items():
            era5_model = vcfg["era5_model"]
            era5_cidx: dict[str, ChunkIndex] = {}
            raw_vars = _era5_raw_vars(vcfg)
            # For weather_code, also pre-fetch temperature (ERA5 0.25° for snow/rain cutoff)
            if var_id == "weather_code_simple":
                raw_vars = ["cloud_cover", "precipitation", "snowfall_water_equivalent"]
            if var_id == "weather_code_simple" and not vcfg.get("snow_as_is"):
                try:
                    era5_cidx["_temperature_for_wc"] = build_chunk_index("copernicus_era5", "temperature_2m")
                except Exception as e:
                    print(f"  ERA5 temperature_2m (for weather_code): {e}")
            for rv in raw_vars:
                try:
                    era5_cidx[rv] = _raster_index(era5_model, rv)
                    print(f"  ERA5 {var_id}/{rv}: {len(era5_cidx[rv].ranges)} range(s)")
                    if vcfg.get("finer_model"):
                        era5_cidx[FINER + rv] = _raster_index(vcfg["finer_model"], rv)
                except Exception as e:
                    print(f"  ERA5 {var_id}/{rv}: {e}")
            era5_cidx_by_var[var_id] = era5_cidx

        # Flatten ERA5 indices to (model, raw_var) → ChunkIndex for the prefetch.
        era5_cidx_flat: dict[tuple[str, str], ChunkIndex] = {}
        for var_id, vcfg in var_configs.items():
            for rv, cidx in era5_cidx_by_var.get(var_id, {}).items():
                if not rv.startswith("_"):
                    model = vcfg["finer_model"] if rv.startswith(FINER) else vcfg["era5_model"]
                    era5_cidx_flat[(model, rv.removeprefix(FINER))] = cidx

        old_era5_end_ts = float(prior_state.get("era5_end_ts") or 0)

        # ── Pre-fetch all needed chunks in parallel ────────────────────────────
        chunk_cache_dir = Path(out_dir).parent / "chunks"
        _needed_chunks = _prefetch_chunks(
            _files_by_var(gfs_cidx), _files_by_var(era5_cidx_flat, lambda key: key[1]),
            gfs_end_ts, era5_end_ts, old_era5_end_ts,
            [h for h, _ in windows],
            str(chunk_cache_dir),
        )

        # ── Main window loop ───────────────────────────────────────────────────
        _state_lock = threading.Lock()
        shared = _SharedSums()

        def _process_var(var_id: str, vcfg: dict, window_h: int, wl: str) -> None:
            var_key = f"{var_id}_{wl}"
            if var_key in resume_completed:
                print(f"  [{wl}] {var_id} already completed, skipping", flush=True)
                return
            era5_end = era5_end_ts
            era5_cidx = era5_cidx_by_var.get(var_id, {})
            state = (None, None) if force else load_raster_state(out_dir, var_id, wl)
            how = "from nothing" if state[0] is None else "new GFS cycle" if gfs_cycle_changed else "incremental"
            print(f"  [{wl}] {var_id} {how} …", flush=True)
            _build_window(var_id, vcfg, window_h, wl, now_ts, era5_end, gfs_end_ts,
                          era5_cidx, gfs_cidx, out_dir, cycle_init_ts=new_cycle_init_ts,
                          gfs_version=gfs_version, state=state, shared=shared)
            with _state_lock:
                completed_vars.append(var_key)
                _write_state("running")

        t_windows = time.perf_counter()
        all_combos = [(vid, vcfg, wh, wl) for wh, wl in windows for vid, vcfg in var_configs.items()]
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(_process_var, vid, vcfg, wh, wl): (vid, wl)
                       for vid, vcfg, wh, wl in all_combos}
            for fut in as_completed(futures):
                if exc := fut.exception():
                    vid, wl = futures[fut]
                    print(f"  ERROR [{wl}] {vid}: {exc}", flush=True)
        print(f"\n=== windows done in {time.perf_counter() - t_windows:.1f}s ===")

        # ── Forecast aggregates ────────────────────────────────────────────────
        if os.environ.get("WW_DISABLE_FORECASTS", "0") == "1":
            print("=== forecast aggregates disabled (WW_DISABLE_FORECASTS=1), skipping ===", flush=True)
        elif forecast_done[0]:
            print("=== forecast aggregates already completed, skipping ===")
        else:
            if gfs_cycle_changed:
                # Forecast sums were built with the old cycle's GFS forecasts.
                # The slide drop re-fetches from the NEW cycle, producing residuals
                # wherever old and new cycles disagree on the same future timestamp.
                # Simplest correct fix: delete forecast states so they full-build fresh.
                import glob as _glob
                fc_files = _glob.glob(os.path.join(out_dir, "*__f*.sums.npz")) + \
                           _glob.glob(os.path.join(out_dir, "*__f*.meta.json")) + \
                           _glob.glob(os.path.join(out_dir, "*__f*.npy"))
                for _f in fc_files:
                    try:
                        os.remove(_f)
                    except OSError as exc:
                        print(f"  warning: could not remove forecast state {_f}: {exc}", flush=True)
                print(f"  GFS cycle changed → cleared {len(fc_files)} forecast state files for fresh rebuild", flush=True)
            _fc_workers = 1 if (gfs_cycle_changed and int(os.environ.get("WW_FORECAST_WORKERS", "8")) < 8) else 8
            _build_forecast_aggregates(
                var_configs, windows, now_ts, era5_end_ts, gfs_data_end_ts,
                era5_cidx_by_var, gfs_cidx, out_dir, max_workers=_fc_workers,
                cycle_init_ts=new_cycle_init_ts, gfs_version=gfs_version,
            )
            forecast_done[0] = True
            _write_state("running")

        print(f"\n=== total {time.perf_counter() - t_main:.1f}s ===")

        # ── Clean up raster chunk cache ────────────────────────────────────────
        # Keep the latest chunk per variable (reused next run); delete older ones.
        _cleanup_chunk_cache(chunk_cache_dir, _needed_chunks)
        remove_unused_days(chunk_cache_dir)

        # ── Push rasters to B2 ────────────────────────────────────────────────
        if os.environ.get("TEMPORAL_RASTER_NO_PUSH", "0") != "1":
            _push_rasters(out_dir)

        _write_state("completed")

    except Exception as exc:
        _write_state("failed", error=str(exc))
        raise


if __name__ == "__main__":  # pragma: no cover
    main()
