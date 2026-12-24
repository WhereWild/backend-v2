# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Gold-standard end-to-end live tests.

Validates that the complete pipeline (grid indexing → S3 .om range read →
windowed aggregation) produces the same values as the Open-Meteo archive API.
This is the only test that really matters: if these pass, the pipeline is the API.

Run:
    pt --temporal                           # run live tests
    pt --temporal --regenerate-live         # re-fetch API ground truth first

Excluded from the regular test suite (pt without --temporal skips them).
Requires anonymous S3 access; --regenerate-live also requires Open-Meteo archive
API access.

Test locations are chosen at exact 0.5° boundaries so they fall on grid nodes
for both 0.25° (ERA5) and 0.1° (ERA5-Land) grids simultaneously, eliminating
any spatial-interpolation ambiguity.

The .om files store temperatures in steps of 0.05 and the API rounds every hour to
one decimal, so a mean may be off by half a decimal, and no more.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import fsspec
import httpx
import numpy as np
import pyarrow as pa
import pytest
from omfiles import OmFileReader

from scripts.enrich_temporal import CATALOG_PATH
from util.temporal import (
    ZERO_AT_SEA_VARS,
    TemporalLayer,
    grid_indices,
    load_temporal_layers,
    window_stats_batch,
    window_steps,
)
from util.upload import _process_one_layer

pytestmark = pytest.mark.live

_FIXTURES_PATH = Path(__file__).parent / "live_fixtures.json"

_OBS_JUN = 1560556800  # 2019-06-15 00:00 UTC  (mid-year, no boundary issues)
_OBS_JAN = 1547510400  # 2019-01-15 00:00 UTC  (winter, for snow cases)
_OBS_CHK = 1710460800  # 2024-03-15 00:00 UTC  (chunk-file era, time_idx≈260 within chunk)

# Each entry: what to test.  Expected values live in live_fixtures.json.
# model        — S3 model path segment and API models= param
# grid_step    — degrees per cell (0.25 for ERA5, 0.1 for ERA5-Land)
# api_decimals — precision the API rounds every hour to
LIVE_CASES: dict[str, dict[str, Any]] = {
    # --- ERA5 (0.25°), year-file era ---
    "berlin_temp_24h": dict(
        variable="temperature_2m", model="copernicus_era5", grid_step=0.25,
        lat=52.5, lon=13.5, obs_ts=_OBS_JUN, window_hours=24, agg="avg", api_decimals=1,
    ),
    "berlin_temp_72h": dict(
        variable="temperature_2m", model="copernicus_era5", grid_step=0.25,
        lat=52.5, lon=13.5, obs_ts=_OBS_JUN, window_hours=72, agg="avg", api_decimals=1,
    ),
    "berlin_precip_24h": dict(
        variable="precipitation", model="copernicus_era5", grid_step=0.25,
        lat=52.5, lon=13.5, obs_ts=_OBS_JUN, window_hours=24, agg="sum", api_decimals=1,
    ),
    "sydney_precip_24h": dict(
        variable="precipitation", model="copernicus_era5", grid_step=0.25,
        lat=-33.5, lon=151.5, obs_ts=_OBS_JUN, window_hours=24, agg="sum", api_decimals=1,
    ),
    "nairobi_temp_72h": dict(
        variable="temperature_2m", model="copernicus_era5", grid_step=0.25,
        lat=-1.5, lon=37.0, obs_ts=_OBS_JUN, window_hours=72, agg="avg", api_decimals=1,
    ),
    "berlin_cloud_24h": dict(
        variable="cloud_cover", model="copernicus_era5", grid_step=0.25,
        lat=52.5, lon=13.5, obs_ts=_OBS_JUN, window_hours=24, agg="avg", api_decimals=1,
    ),
    "reykjavik_snowfall_24h": dict(
        variable="snowfall_water_equivalent", model="copernicus_era5", grid_step=0.25,
        lat=64.5, lon=-22.0, obs_ts=_OBS_JAN, window_hours=24, agg="sum", api_decimals=1,
    ),
    # --- ERA5-Land (0.1°), year-file era ---
    "berlin_dewpoint_24h": dict(
        variable="dew_point_2m", model="copernicus_era5_land", grid_step=0.1,
        lat=52.5, lon=13.5, obs_ts=_OBS_JUN, window_hours=24, agg="avg", api_decimals=1,
    ),
    "berlin_soiltemp_24h": dict(
        variable="soil_temperature_0_to_7cm", model="copernicus_era5_land", grid_step=0.1,
        lat=52.5, lon=13.5, obs_ts=_OBS_JUN, window_hours=24, agg="avg", api_decimals=1,
    ),
    "berlin_soiltemp_72h": dict(
        variable="soil_temperature_0_to_7cm", model="copernicus_era5_land", grid_step=0.1,
        lat=52.5, lon=13.5, obs_ts=_OBS_JUN, window_hours=72, agg="avg", api_decimals=1,
    ),
    "berlin_soilmoist_24h": dict(
        variable="soil_moisture_0_to_7cm", model="copernicus_era5_land", grid_step=0.1,
        lat=52.5, lon=13.5, obs_ts=_OBS_JUN, window_hours=24, agg="avg", api_decimals=3,
    ),
    "nairobi_soilmoist_72h": dict(
        variable="soil_moisture_0_to_7cm", model="copernicus_era5_land", grid_step=0.1,
        lat=-1.5, lon=37.0, obs_ts=_OBS_JUN, window_hours=72, agg="avg", api_decimals=3,
    ),
    "reykjavik_snow_24h": dict(
        variable="snow_depth", model="copernicus_era5_land", grid_step=0.1,
        lat=64.5, lon=-22.0, obs_ts=_OBS_JAN, window_hours=24, agg="avg", api_decimals=3,
    ),
    # --- chunk-file era (2024-03-15, time_idx≈260 within chunk, well clear of boundary) ---
    "berlin_temp_chunk_24h": dict(
        variable="temperature_2m", model="copernicus_era5", grid_step=0.25,
        lat=52.5, lon=13.5, obs_ts=_OBS_CHK, window_hours=24, agg="avg", api_decimals=1,
    ),
    "berlin_soiltemp_chunk_24h": dict(
        variable="soil_temperature_0_to_7cm", model="copernicus_era5_land", grid_step=0.1,
        lat=52.5, lon=13.5, obs_ts=_OBS_CHK, window_hours=24, agg="avg", api_decimals=1,
    ),
}


# Whole observations, off the grid nodes and with an elevation: which cell, which
# model (ERA5-Land or ERA5), the height corrections and the freezing rule all count.
WINDOWS = [1, 24, 720, 8760]
PLACES: dict[str, dict[str, Any]] = {
    "plains": dict(lat=52.37, lon=13.21, elevation=35.0, obs_ts=_OBS_CHK),
    "volcano_on_an_island": dict(lat=19.8207, lon=-155.4681, elevation=4205.0, obs_ts=1549908000),  # snow, 2019-02-11
    "glacier": dict(lat=45.983, lon=7.785, elevation=3089.0, obs_ts=_OBS_JAN),
    "valley_below_it": dict(lat=46.02, lon=7.75, elevation=1610.0, obs_ts=_OBS_JAN),
    "coast": dict(lat=36.621, lon=-121.904, elevation=8.0, obs_ts=_OBS_JUN),
    "island_smaller_than_a_cell": dict(lat=-15.957, lon=-5.703, elevation=550.0, obs_ts=_OBS_JUN),
    "open_sea": dict(lat=30.11, lon=-45.13, elevation=0.0, obs_ts=_OBS_JUN),
    "before_era5_land": dict(lat=46.02, lon=7.75, elevation=1610.0, obs_ts=-757425600),  # 1945-12-31 12:00
    "recent": dict(lat=-41.31, lon=174.78, elevation=120.0, obs_ts=1774180800),  # 2026-03-22 12:00
}
SEA_PLACES = ("island_smaller_than_a_cell", "open_sea")
# The API rounds every hour to one decimal, the archive has more
PLACE_TOLERANCE = {
    "soil_moisture_0_to_7cm": 0.001, "snow_depth": 0.006, "vapor_pressure_deficit": 0.006, "wind_direction_10m": 1.0, "weather_code_simple": 0.0,
}


def _place_layers() -> list[TemporalLayer]:
    return [layer for layer in load_temporal_layers(CATALOG_PATH) if not layer.derived]


# ---------------------------------------------------------------------------
# Module-level gate: skip unless --live was passed
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True, scope="module")
def _live_gate(request: pytest.FixtureRequest) -> None:
    if not request.config.getoption("--live"):
        pytest.skip("live S3 tests skipped — use: pt --temporal")


# ---------------------------------------------------------------------------
# Expected-value fixture (loads or regenerates live_fixtures.json)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def live_expected(request: pytest.FixtureRequest) -> dict[str, Any]:
    if request.config.getoption("--regenerate-live") or not _FIXTURES_PATH.exists():
        data = _regenerate()
        _FIXTURES_PATH.write_text(json.dumps(data, indent=2))
        print(f"\n[live] wrote {_FIXTURES_PATH}")
        return data
    return json.loads(_FIXTURES_PATH.read_text())


# ---------------------------------------------------------------------------
# Ground-truth: fetch from Open-Meteo archive API and compute windowed value
# ---------------------------------------------------------------------------

def _api_window_value(case: dict[str, Any]) -> float:
    obs_ts = case["obs_ts"]
    obs_hour = (obs_ts // 3600) * 3600
    start_ts = obs_hour - case["window_hours"] * 3600
    start_dt = datetime.fromtimestamp(start_ts, UTC)
    end_dt   = datetime.fromtimestamp(obs_hour, UTC)

    resp = httpx.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={
            "latitude":   case["lat"],
            "longitude":  case["lon"],
            "start_date": start_dt.strftime("%Y-%m-%d"),
            "end_date":   end_dt.strftime("%Y-%m-%d"),
            "hourly":     case["variable"],
            "models":     case["model"],
            "timezone":   "UTC",
            "elevation":  "NaN",
        },
        timeout=60.0,
    )
    resp.raise_for_status()
    data = resp.json()

    times_unix = [
        int(datetime.fromisoformat(t).replace(tzinfo=UTC).timestamp())
        for t in data["hourly"]["time"]
    ]
    vals = data["hourly"][case["variable"]]
    t0 = times_unix[0]
    end_idx = round((obs_hour - t0) / 3600)
    if end_idx < 0 or end_idx >= len(times_unix):
        raise ValueError(f"obs_ts not in API response for {case['variable']}")

    start_idx = max(0, end_idx - case["window_hours"] + 1)
    window_vals = [v for v in vals[start_idx : end_idx + 1] if v is not None]
    if not window_vals:
        raise ValueError(f"all-null window for {case['variable']} at ({case['lat']},{case['lon']})")

    return sum(window_vals) if case["agg"] == "sum" else sum(window_vals) / len(window_vals)


_API_NAMES = {"vapor_pressure_deficit": "vapour_pressure_deficit", "weather_code_simple": "weather_code"}


def _api_place(place: dict[str, Any]) -> dict[str, list[float]]:
    """{layer: one value per window} from the API's hourly values."""
    layers, end = _place_layers(), place["obs_ts"] // 3600
    day = lambda hour: datetime.fromtimestamp(hour * 3600, UTC).strftime("%Y-%m-%d")  # noqa: E731
    resp = httpx.get("https://archive-api.open-meteo.com/v1/archive", params={
        "latitude": place["lat"], "longitude": place["lon"], "elevation": place["elevation"],
        "start_date": day(end - max(WINDOWS)), "end_date": day(end), "models": "era5_seamless", "timeformat": "unixtime",
        "wind_speed_unit": "ms", "hourly": ",".join(_API_NAMES.get(layer.id, layer.id) for layer in layers),
    }, timeout=60.0)
    resp.raise_for_status()
    hourly = {name: np.array(values, dtype=float) for name, values in resp.json()["hourly"].items()}
    last = int(np.flatnonzero(hourly["time"] == end * 3600)[0]) + 1
    wind = hourly["wind_speed_10m"] * np.exp(1j * np.radians(hourly["wind_direction_10m"]))

    def value(layer: TemporalLayer, hours: int) -> float:
        if layer.id == "wind_direction_10m":
            return float(np.degrees(np.angle(wind[last - hours:last].mean())) % 360)
        values = hourly[_API_NAMES.get(layer.id, layer.id)][last - hours:last]
        if layer.agg == "mode":
            codes, n = np.unique(values, return_counts=True)
            return float(codes[n.argmax()])
        return float(values.sum() if layer.agg == "sum" else values.mean())

    return {layer.id: [value(layer, hours) for hours in WINDOWS] for layer in layers}


def _regenerate() -> dict[str, Any]:
    print("\n[live] fetching ground truth from Open-Meteo archive API...")
    with ThreadPoolExecutor(3) as pool:
        result: dict[str, Any] = dict(zip(PLACES, pool.map(_api_place, PLACES.values())))
    for key, case in LIVE_CASES.items():
        print(f"  {key} ... ", end="", flush=True)
        try:
            val = _api_window_value(case)
            result[key] = val
            print(f"{val}")
        except Exception as exc:
            print(f"FAILED ({exc})")
    return result


# ---------------------------------------------------------------------------
# Pipeline: compute windowed value via the real S3 .om file
# ---------------------------------------------------------------------------

# Epoch of first chunk file for copernicus_era5 (chunk_904 = 2021-12-23 00:00 UTC).
# Observations at or after this timestamp live in chunk_NNN.om files, not year files.
_CHUNK_ERA_START = 1640217600  # 2021-12-23 00:00 UTC

_meta_cache: dict[str, dict] = {}


def _get_meta(model: str) -> dict:
    if model not in _meta_cache:
        uri = f"s3://openmeteo/data/{model}/static/meta.json"
        with fsspec.open(uri, mode="rb", s3={"anon": True}) as fh:
            _meta_cache[model] = json.loads(fh.read())
    return _meta_cache[model]


def _pipeline_value(case: dict[str, Any]) -> float:
    obs_ts = case["obs_ts"]
    step   = case["grid_step"]
    model  = case["model"]
    variable = case["variable"]
    mode   = "lat_asc_lon_pm180"

    ny = int(round(180.0 / step)) + 1
    nx = int(round(360.0 / step)) + 1
    lat_idx, lon_idx = grid_indices(case["lat"], case["lon"], ny, nx, mode, step)

    if obs_ts < _CHUNK_ERA_START:
        # Year file — Jan 1 aligned
        year = datetime.fromtimestamp(obs_ts, UTC).year
        uri = f"s3://openmeteo/data/{model}/{variable}/year_{year}.om"
        year_start = int(datetime(year, 1, 1, tzinfo=UTC).timestamp())
        time_idx = int((obs_ts - year_start) // 3600)
    else:
        # Chunk file — epoch-aligned: chunk_N starts at N * chunk_time_len * resolution
        meta = _get_meta(model)
        chunk_time_len = int(meta["chunk_time_length"])
        resolution = float(meta.get("temporal_resolution_seconds", 3600))
        chunk_num = int(obs_ts // (chunk_time_len * resolution))
        uri = f"s3://openmeteo/data/{model}/{variable}/chunk_{chunk_num}.om"
        chunk_start = chunk_num * chunk_time_len * resolution
        time_idx = int((obs_ts - chunk_start) // resolution)

    with fsspec.open(uri, mode="rb", s3={"anon": True}) as fh:
        reader = OmFileReader(fh)
        file_ny, file_nx, _ = reader.shape
        li = min(lat_idx, file_ny - 1)
        lo = min(lon_idx, file_nx - 1)
        series = np.asarray(reader[li, lo, :], dtype=np.float64)

    steps = window_steps(3600.0, (case["window_hours"],))
    sums, counts = window_stats_batch(series, np.array([time_idx]), steps)
    cnt = int(counts[case["window_hours"]][0])
    if cnt == 0:
        return float("nan")
    s = float(sums[case["window_hours"]][0])
    return s if case["agg"] == "sum" else s / cnt


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("key", list(LIVE_CASES))
def test_pipeline_matches_api(
    key: str,
    live_expected: dict[str, float],
) -> None:
    case     = LIVE_CASES[key]
    expected = live_expected.get(key)
    if expected is None:
        pytest.skip(f"no expected value stored for {key!r}")

    result = _pipeline_value(case)

    assert not np.isnan(result), (
        f"{key}: pipeline returned NaN — likely wrong grid cell "
        f"(grid_step={case['grid_step']}, model={case['model']!r})"
    )
    assert result == pytest.approx(expected, abs=0.51 * 10 ** -case["api_decimals"]), (
        f"{key}: pipeline={result}  api={expected}  "
        f"[model={case['model']!r}, grid_step={case['grid_step']}]"
    )


@pytest.mark.parametrize("name", list(PLACES))
def test_observation_matches_api(name: str, live_expected: dict[str, Any], tmp_path: Path) -> None:
    if name not in live_expected:
        pytest.skip(f"no expected values stored for {name!r} — use --regenerate-live")
    place = PLACES[name]
    occ = pa.table({
        "row_idx": [0], "latitude": [place["lat"]], "longitude": [place["lon"]],
        "timestamp": [float(place["obs_ts"])], "elevation": [place["elevation"]],
    })
    wrong = {}
    layers = _place_layers()
    with ThreadPoolExecutor(len(layers)) as pool:
        found = list(pool.map(lambda layer: _process_one_layer(layer, occ, str(tmp_path), WINDOWS)["__upload__"], layers))
    for layer, columns in zip(layers, found):
        got = [float(columns[f"{layer.id}_{layer.agg}_{hours}h"][0][1][0]) for hours in WINDOWS]
        want = np.array(live_expected[name][layer.id])
        if layer.id in ZERO_AT_SEA_VARS and name in SEA_PLACES:
            assert np.isnan(want).all()  # the API has the same cell, and no value for it
            want = np.zeros(len(want))
        diff = np.abs(np.array(got) - want)
        if layer.id == "wind_direction_10m":
            diff = np.minimum(diff, 360 - diff)
        # The sum of a year of rounded values is off by more than one of them
        tolerance = PLACE_TOLERANCE.get(layer.id, 0.06) + (0.001 * np.array(WINDOWS) if layer.agg == "sum" else 0)
        # Snow depth is only in ERA5-Land: none before 1950, there or here
        same = (diff <= tolerance) | (np.isnan(got) & np.isnan(want))
        if not same.all():
            wrong[layer.id] = (got, want.tolist())
    assert not wrong
