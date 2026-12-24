# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for scripts/build_temporal.py — 100% line coverage target."""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

import scripts.build_temporal as bt
import util.temporal as temporal
from util.temporal import RASTER_WC_CODES, ChunkIndex, ChunkRange

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_chunk_index(resolution: float = 3600.0) -> ChunkIndex:
    r = ChunkRange(
        chunk_num=0,
        start=0.0,
        end=100 * resolution,
        time_len=101,
        source="year",
    )
    return ChunkIndex(latest_end_time=100 * resolution, resolution=resolution, ranges=[r])


def _zeros4() -> np.ndarray:
    return np.zeros((4, 4), dtype=np.float64)


def _zeros4_f32() -> np.ndarray:
    return np.zeros((4, 4), dtype=np.float32)


def _zeros4_i32() -> np.ndarray:
    return np.zeros((4, 4), dtype=np.int32)


def _wc_counts() -> dict:
    return {c: _zeros4_i32() for c in RASTER_WC_CODES}


# Common mock for accumulate_raster: returns (zeros_array, 10)
def _fake_accumulate_raster(*args, **kwargs):
    return _zeros4(), 10


# Common mock for accumulate_raster_mode
def _fake_accumulate_raster_mode(*args, **kwargs):
    return _wc_counts()


# Common mock for reproject_to_grid
def _fake_reproject(*args, **kwargs):
    return _zeros4_f32()


# ---------------------------------------------------------------------------
# _era5_raw_vars
# ---------------------------------------------------------------------------

def test_era5_raw_vars_has_era5_var():
    cfg = {"era5_var": "temperature_2m", "agg": "avg"}
    assert bt._era5_raw_vars(cfg) == ["temperature_2m"]


def test_era5_raw_vars_uses_derived_needs():
    cfg = {"era5_derived_needs": ["temperature_2m", "dew_point_2m"], "agg": "avg"}
    assert bt._era5_raw_vars(cfg) == ["temperature_2m", "dew_point_2m"]


def test_era5_raw_vars_empty_when_neither():
    cfg = {"agg": "mode"}
    assert bt._era5_raw_vars(cfg) == []


# ---------------------------------------------------------------------------
# _gfs_raw_vars
# ---------------------------------------------------------------------------

def test_gfs_raw_vars_has_gfs_var():
    cfg = {"gfs_var": "temperature_2m", "agg": "avg"}
    assert bt._gfs_raw_vars(cfg) == ["temperature_2m"]


def test_gfs_raw_vars_uses_derived_needs():
    cfg = {"gfs_derived_needs": ["temperature_2m", "relative_humidity_2m"], "agg": "avg"}
    assert bt._gfs_raw_vars(cfg) == ["temperature_2m", "relative_humidity_2m"]


def test_gfs_raw_vars_empty_when_neither():
    cfg = {"agg": "mode"}
    assert bt._gfs_raw_vars(cfg) == []


# ---------------------------------------------------------------------------
# _gfs_grid
# ---------------------------------------------------------------------------

def test_gfs_grid_default():
    g = bt._gfs_grid()
    assert "lat_min" in g
    assert "lat_max" in g


def test_gfs_grid_explicit_model():
    g = bt._gfs_grid("ncep_gfs013")
    assert g is bt.RASTER_GRIDS["ncep_gfs013"]


# ---------------------------------------------------------------------------
# _reproject_gfs_to
# ---------------------------------------------------------------------------

def test_reproject_gfs_to(monkeypatch):
    monkeypatch.setattr("scripts.build_temporal.reproject_to_grid", _fake_reproject)
    src = np.zeros((4, 4), dtype=np.float32)
    result = bt._reproject_gfs_to(src, "copernicus_era5")
    assert result.shape == (4, 4)


# ---------------------------------------------------------------------------
# _build_window — mode path
# ---------------------------------------------------------------------------

NOW_TS = 1_700_000_000.0
ERA5_END = NOW_TS - 5 * 3600
GFS_END = NOW_TS + 2 * 3600


def _mode_cfg():
    return bt.VAR_CONFIGS["weather_code_simple"].copy()


def _make_era5_cidx_mode(include_t: bool = True, include_cc: bool = True):
    cidx: dict[str, ChunkIndex] = {}
    if include_cc:
        cidx["cloud_cover"] = _make_chunk_index()
        cidx["precipitation"] = _make_chunk_index()
        cidx["snowfall_water_equivalent"] = _make_chunk_index()
    if include_t:
        cidx["_temperature_for_wc"] = _make_chunk_index()
    return cidx


def _make_gfs_cidx_mode():
    return {
        "cloud_cover": _make_chunk_index(),
        "precipitation": _make_chunk_index(),
        "snowfall_water_equivalent": _make_chunk_index(),
    }


def test_build_window_mode_no_cc_cidx_returns_early(monkeypatch):
    """Mode path with no cloud_cover in era5_cidx → early return, no save."""
    saved = []
    monkeypatch.setattr("scripts.build_temporal.save_raster_state", lambda *a, **kw: saved.append(1))
    bt._build_window(
        "weather_code_simple", _mode_cfg(), 24, "24h",
        NOW_TS, ERA5_END, GFS_END,
        {},  # empty era5_cidx → no cc_cidx
        {},
        "/tmp/test_out",
    )
    assert saved == []


def test_build_window_mode_with_t_cidx(monkeypatch):
    """Mode path: t_cidx present, t_n > 0 → temp_grid_025 computed."""
    monkeypatch.setattr("scripts.build_temporal.accumulate_raster", _fake_accumulate_raster)
    monkeypatch.setattr("scripts.build_temporal.accumulate_raster_mode", _fake_accumulate_raster_mode)
    monkeypatch.setattr("scripts.build_temporal.reproject_to_grid", _fake_reproject)
    saved = []
    monkeypatch.setattr("scripts.build_temporal.save_raster_state",
                        lambda *a, **kw: saved.append(kw or a))
    bt._build_window(
        "weather_code_simple", _mode_cfg(), 24, "24h",
        NOW_TS, ERA5_END, GFS_END,
        _make_era5_cidx_mode(include_t=True),
        _make_gfs_cidx_mode(),
        "/tmp/test_out",
    )
    assert len(saved) == 1


def test_build_window_mode_without_t_cidx(monkeypatch):
    """Mode path: t_cidx absent → temp_grid_025 = None."""
    monkeypatch.setattr("scripts.build_temporal.accumulate_raster", _fake_accumulate_raster)
    monkeypatch.setattr("scripts.build_temporal.accumulate_raster_mode", _fake_accumulate_raster_mode)
    monkeypatch.setattr("scripts.build_temporal.reproject_to_grid", _fake_reproject)
    saved = []
    monkeypatch.setattr("scripts.build_temporal.save_raster_state",
                        lambda *a, **kw: saved.append(1))
    bt._build_window(
        "weather_code_simple", _mode_cfg(), 24, "24h",
        NOW_TS, ERA5_END, GFS_END,
        _make_era5_cidx_mode(include_t=False),
        _make_gfs_cidx_mode(),
        "/tmp/test_out",
    )
    assert len(saved) == 1


def test_build_window_mode_t_cidx_n_zero(monkeypatch):
    """Mode path: t_cidx present but accumulate returns n=0 → temp_grid_025 stays None."""
    def _acc_zero(*a, **kw):
        return _zeros4(), 0

    monkeypatch.setattr("scripts.build_temporal.accumulate_raster", _acc_zero)
    monkeypatch.setattr("scripts.build_temporal.accumulate_raster_mode", _fake_accumulate_raster_mode)
    monkeypatch.setattr("scripts.build_temporal.reproject_to_grid", _fake_reproject)
    saved = []
    monkeypatch.setattr("scripts.build_temporal.save_raster_state",
                        lambda *a, **kw: saved.append(1))
    bt._build_window(
        "weather_code_simple", _mode_cfg(), 24, "24h",
        NOW_TS, ERA5_END, GFS_END,
        _make_era5_cidx_mode(include_t=True),
        _make_gfs_cidx_mode(),
        "/tmp/test_out",
    )
    assert len(saved) == 1


def test_build_window_mode_no_gfs_gap_fill(monkeypatch):
    """Mode path: gfs_mode_start >= gfs_end_ts → skip GFS gap-fill."""
    monkeypatch.setattr("scripts.build_temporal.accumulate_raster", _fake_accumulate_raster)
    monkeypatch.setattr("scripts.build_temporal.accumulate_raster_mode", _fake_accumulate_raster_mode)
    monkeypatch.setattr("scripts.build_temporal.reproject_to_grid", _fake_reproject)
    saved = []
    monkeypatch.setattr("scripts.build_temporal.save_raster_state",
                        lambda *a, **kw: saved.append(1))
    # gfs_end_ts < era5_end_ts → gfs_mode_start == era5_end_ts > gfs_end_ts
    bt._build_window(
        "weather_code_simple", _mode_cfg(), 24, "24h",
        NOW_TS, ERA5_END, ERA5_END - 3600,  # gfs_end < era5_end
        _make_era5_cidx_mode(include_t=False),
        _make_gfs_cidx_mode(),
        "/tmp/test_out",
    )
    assert len(saved) == 1


def test_build_window_mode_gfs_missing_vars(monkeypatch):
    """Mode path: GFS cidx missing some vars → no GFS gap-fill."""
    monkeypatch.setattr("scripts.build_temporal.accumulate_raster", _fake_accumulate_raster)
    monkeypatch.setattr("scripts.build_temporal.accumulate_raster_mode", _fake_accumulate_raster_mode)
    monkeypatch.setattr("scripts.build_temporal.reproject_to_grid", _fake_reproject)
    saved = []
    monkeypatch.setattr("scripts.build_temporal.save_raster_state",
                        lambda *a, **kw: saved.append(1))
    bt._build_window(
        "weather_code_simple", _mode_cfg(), 24, "24h",
        NOW_TS, ERA5_END, GFS_END,
        _make_era5_cidx_mode(include_t=False),
        {"cloud_cover": _make_chunk_index()},  # missing precip + swe
        "/tmp/test_out",
    )
    assert len(saved) == 1


# ---------------------------------------------------------------------------
# _build_window — scalar paths
# ---------------------------------------------------------------------------

def _temperature_cfg():
    return bt.VAR_CONFIGS["temperature_2m"].copy()


def _dew_point_cfg():
    return bt.VAR_CONFIGS["dew_point_2m"].copy()


def _vpd_cfg():
    return bt.VAR_CONFIGS["vapor_pressure_deficit"].copy()


def _precip_cfg():
    return bt.VAR_CONFIGS["precipitation"].copy()


def test_build_window_scalar_no_era5_data_returns_early(monkeypatch):
    """Scalar path: no ERA5 cidx → early return."""
    saved = []
    monkeypatch.setattr("scripts.build_temporal.save_raster_state",
                        lambda *a, **kw: saved.append(1))
    bt._build_window(
        "temperature_2m", _temperature_cfg(), 24, "24h",
        NOW_TS, ERA5_END, GFS_END,
        {},  # no ERA5 data
        {},
        "/tmp/test_out",
    )
    assert saved == []


def test_build_window_scalar_temperature_basic(monkeypatch):
    """Scalar path: generic var with GFS raw vars, gfs_start < gfs_end_ts."""
    monkeypatch.setattr("scripts.build_temporal.accumulate_raster", _fake_accumulate_raster)
    monkeypatch.setattr("scripts.build_temporal.reproject_to_grid", _fake_reproject)
    saved = []
    monkeypatch.setattr("scripts.build_temporal.save_raster_state",
                        lambda *a, **kw: saved.append(1))
    bt._build_window(
        "temperature_2m", _temperature_cfg(), 24, "24h",
        NOW_TS, ERA5_END, GFS_END,
        {"temperature_2m": _make_chunk_index()},
        {"temperature_2m": _make_chunk_index()},
        "/tmp/test_out",
    )
    assert len(saved) == 1


def test_build_window_scalar_gfs_start_gte_gfs_end(monkeypatch):
    """Scalar path: gfs_start >= gfs_end_ts → skip GFS."""
    monkeypatch.setattr("scripts.build_temporal.accumulate_raster", _fake_accumulate_raster)
    monkeypatch.setattr("scripts.build_temporal.reproject_to_grid", _fake_reproject)
    saved = []
    monkeypatch.setattr("scripts.build_temporal.save_raster_state",
                        lambda *a, **kw: saved.append(1))
    # Make era5_end_ts > gfs_end_ts so gfs_start >= gfs_end_ts
    bt._build_window(
        "temperature_2m", _temperature_cfg(), 1, "1h",
        NOW_TS, NOW_TS + 3600, NOW_TS,  # era5_end > gfs_end → gfs_start == era5_end > gfs_end
        {"temperature_2m": _make_chunk_index()},
        {"temperature_2m": _make_chunk_index()},
        "/tmp/test_out",
    )
    assert len(saved) == 1


def test_build_window_scalar_gfs_var_no_cidx(monkeypatch):
    """Scalar path: GFS var not in cidx → skip that gv."""
    monkeypatch.setattr("scripts.build_temporal.accumulate_raster", _fake_accumulate_raster)
    monkeypatch.setattr("scripts.build_temporal.reproject_to_grid", _fake_reproject)
    saved = []
    monkeypatch.setattr("scripts.build_temporal.save_raster_state",
                        lambda *a, **kw: saved.append(1))
    bt._build_window(
        "temperature_2m", _temperature_cfg(), 24, "24h",
        NOW_TS, ERA5_END, GFS_END,
        {"temperature_2m": _make_chunk_index()},
        {},  # no GFS cidx
        "/tmp/test_out",
    )
    assert len(saved) == 1


def test_build_window_dew_point_with_gfs(monkeypatch):
    """Scalar dew_point_2m path: t_cidx + rh_cidx present, n > 0."""
    monkeypatch.setattr("scripts.build_temporal.accumulate_raster", _fake_accumulate_raster)
    monkeypatch.setattr("scripts.build_temporal.reproject_to_grid", _fake_reproject)
    saved = []
    monkeypatch.setattr("scripts.build_temporal.save_raster_state",
                        lambda *a, **kw: saved.append(1))
    bt._build_window(
        "dew_point_2m", _dew_point_cfg(), 24, "24h",
        NOW_TS, ERA5_END, GFS_END,
        {"dew_point_2m": _make_chunk_index()},
        {
            "temperature_2m": _make_chunk_index(),
            "relative_humidity_2m": _make_chunk_index(),
        },
        "/tmp/test_out",
    )
    assert len(saved) == 1


def test_build_window_dew_point_gfs_n_zero(monkeypatch):
    """Scalar dew_point_2m: n == 0 → no GFS dew point added."""
    def _acc_zero(*a, **kw):
        return _zeros4(), 0

    monkeypatch.setattr("scripts.build_temporal.accumulate_raster", _acc_zero)
    monkeypatch.setattr("scripts.build_temporal.reproject_to_grid", _fake_reproject)
    # Patch back to return 10 only for ERA5 call but 0 for GFS
    call_count = {"n": 0}

    def _acc_mixed(*a, **kw):
        call_count["n"] += 1
        if a[0] == "copernicus_era5_land":
            return _zeros4(), 10
        return _zeros4(), 0

    monkeypatch.setattr("scripts.build_temporal.accumulate_raster", _acc_mixed)
    saved = []
    monkeypatch.setattr("scripts.build_temporal.save_raster_state",
                        lambda *a, **kw: saved.append(1))
    bt._build_window(
        "dew_point_2m", _dew_point_cfg(), 24, "24h",
        NOW_TS, ERA5_END, GFS_END,
        {"dew_point_2m": _make_chunk_index()},
        {
            "temperature_2m": _make_chunk_index(),
            "relative_humidity_2m": _make_chunk_index(),
        },
        "/tmp/test_out",
    )
    assert len(saved) == 1


def test_build_window_dew_point_no_gfs_cidx(monkeypatch):
    """Scalar dew_point_2m: missing GFS t_cidx → skip GFS branch."""
    monkeypatch.setattr("scripts.build_temporal.accumulate_raster", _fake_accumulate_raster)
    monkeypatch.setattr("scripts.build_temporal.reproject_to_grid", _fake_reproject)
    saved = []
    monkeypatch.setattr("scripts.build_temporal.save_raster_state",
                        lambda *a, **kw: saved.append(1))
    bt._build_window(
        "dew_point_2m", _dew_point_cfg(), 24, "24h",
        NOW_TS, ERA5_END, GFS_END,
        {"dew_point_2m": _make_chunk_index()},
        {},  # no GFS
        "/tmp/test_out",
    )
    assert len(saved) == 1


def test_build_window_vpd_with_gfs(monkeypatch):
    """Scalar vapor_pressure_deficit: both t_cidx + rh_cidx present, n > 0."""
    monkeypatch.setattr("scripts.build_temporal.accumulate_raster", _fake_accumulate_raster)
    monkeypatch.setattr("scripts.build_temporal.reproject_to_grid", _fake_reproject)
    saved = []
    monkeypatch.setattr("scripts.build_temporal.save_raster_state",
                        lambda *a, **kw: saved.append(1))
    bt._build_window(
        "vapor_pressure_deficit", _vpd_cfg(), 24, "24h",
        NOW_TS, ERA5_END, GFS_END,
        {
            "temperature_2m": _make_chunk_index(),
            "dew_point_2m": _make_chunk_index(),
        },
        {
            "temperature_2m": _make_chunk_index(),
            "relative_humidity_2m": _make_chunk_index(),
        },
        "/tmp/test_out",
    )
    assert len(saved) == 1


def test_build_window_vpd_gfs_n_zero(monkeypatch):
    """Scalar VPD: n == 0 → GFS branch skipped."""
    def _acc(model, *a, **kw):
        if model == "copernicus_era5_land":
            return _zeros4(), 10
        return _zeros4(), 0

    monkeypatch.setattr("scripts.build_temporal.accumulate_raster", _acc)
    monkeypatch.setattr("scripts.build_temporal.reproject_to_grid", _fake_reproject)
    saved = []
    monkeypatch.setattr("scripts.build_temporal.save_raster_state",
                        lambda *a, **kw: saved.append(1))
    bt._build_window(
        "vapor_pressure_deficit", _vpd_cfg(), 24, "24h",
        NOW_TS, ERA5_END, GFS_END,
        {
            "temperature_2m": _make_chunk_index(),
            "dew_point_2m": _make_chunk_index(),
        },
        {
            "temperature_2m": _make_chunk_index(),
            "relative_humidity_2m": _make_chunk_index(),
        },
        "/tmp/test_out",
    )
    assert len(saved) == 1


def test_build_window_vpd_no_gfs_cidx(monkeypatch):
    """Scalar VPD: missing GFS cidx → skip."""
    monkeypatch.setattr("scripts.build_temporal.accumulate_raster", _fake_accumulate_raster)
    monkeypatch.setattr("scripts.build_temporal.reproject_to_grid", _fake_reproject)
    saved = []
    monkeypatch.setattr("scripts.build_temporal.save_raster_state",
                        lambda *a, **kw: saved.append(1))
    bt._build_window(
        "vapor_pressure_deficit", _vpd_cfg(), 24, "24h",
        NOW_TS, ERA5_END, GFS_END,
        {
            "temperature_2m": _make_chunk_index(),
            "dew_point_2m": _make_chunk_index(),
        },
        {},
        "/tmp/test_out",
    )
    assert len(saved) == 1


def test_build_window_with_suffix(monkeypatch):
    """suffix is forwarded to save_raster_state."""
    monkeypatch.setattr("scripts.build_temporal.accumulate_raster", _fake_accumulate_raster)
    monkeypatch.setattr("scripts.build_temporal.reproject_to_grid", _fake_reproject)
    suffixes = []
    monkeypatch.setattr("scripts.build_temporal.save_raster_state",
                        lambda out, vid, wl, agg, sums, meta, suffix="": suffixes.append(suffix))
    bt._build_window(
        "temperature_2m", _temperature_cfg(), 1, "1h",
        NOW_TS, ERA5_END, GFS_END,
        {"temperature_2m": _make_chunk_index()},
        {"temperature_2m": _make_chunk_index()},
        "/tmp/test_out",
        suffix="__f001h",
    )
    assert suffixes == ["__f001h"]


# ---------------------------------------------------------------------------
# _build_forecast_aggregates
# ---------------------------------------------------------------------------

def _minimal_var_configs():
    return {
        "temperature_2m": bt.VAR_CONFIGS["temperature_2m"].copy(),
        "weather_code_simple": bt.VAR_CONFIGS["weather_code_simple"].copy(),
    }


def _minimal_windows():
    return [(1, "1h")]


# ---------------------------------------------------------------------------
# main()
# ---------------------------------------------------------------------------

class _FakeCfg:
    temporal_raster_out_dir = "/tmp/test_rasters"
    temporal_raster_force_rebuild = True
    temporal_raster_vars = "temperature_2m"
    temporal_raster_windows = "1h"
    temporal_raster_upload_enabled = False
    temporal_raster_b2_dest = ""


def _patch_main_base(monkeypatch, tmp_path: Path, force: bool = True,
                     vars_str: str = "temperature_2m",
                     windows_str: str = "1h"):
    """Patch all external I/O needed for main()."""
    cfg = _FakeCfg()
    cfg.temporal_raster_out_dir = str(tmp_path)
    cfg.temporal_raster_force_rebuild = force
    cfg.temporal_raster_vars = vars_str
    cfg.temporal_raster_windows = windows_str

    monkeypatch.setenv("TEMPORAL_RASTER_NO_PUSH", "1")
    monkeypatch.setenv("WW_DISABLE_FORECASTS", "0")
    monkeypatch.setattr("scripts.build_temporal.load_config", lambda _: cfg)

    # fsspec.filesystem mock
    fs_mock = MagicMock()
    fs_mock.ls.return_value = []

    meta_data = json.dumps({"data_end_time": str(NOW_TS - 5 * 3600)}).encode()

    class _FakeFile:
        def __init__(self): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def read(self): return meta_data

    fs_mock.open.return_value = _FakeFile()
    monkeypatch.setattr("scripts.build_temporal.fsspec.filesystem", lambda *a, **kw: fs_mock)

    cidx = _make_chunk_index()
    monkeypatch.setattr("scripts.build_temporal.build_chunk_index", lambda *a, **kw: cidx)
    monkeypatch.setattr("scripts.build_temporal.load_raster_state", lambda *a, **kw: (None, None))
    monkeypatch.setattr("scripts.build_temporal._build_window", lambda *a, **kw: None)
    monkeypatch.setattr("scripts.build_temporal._build_forecast_aggregates", lambda *a, **kw: None)
    monkeypatch.setattr("scripts.build_temporal._push_temporal_state", lambda *a, **kw: None)
    monkeypatch.setattr("scripts.build_temporal._push_rasters", lambda *a, **kw: None)

    return cfg


def test_main_force_true_skips_stale_check(monkeypatch, tmp_path: Path):
    """force=True → runs full build, no stale check."""
    _patch_main_base(monkeypatch, tmp_path, force=True)
    full_build_calls = []
    monkeypatch.setattr("scripts.build_temporal._build_window",
                        lambda *a, **kw: full_build_calls.append(a[0]))
    bt.main()
    assert "temperature_2m" in full_build_calls


def test_main_force_false_data_unchanged_skips(monkeypatch, tmp_path: Path):
    """force=False, prior state completed with same timestamps → early return."""
    era5_end = NOW_TS - 5 * 3600
    gfs_end = NOW_TS - 5 * 3600

    _patch_main_base(monkeypatch, tmp_path, force=False)

    # Write a completed state file with matching timestamps
    state_file = tmp_path / "temporal_state.json"
    state_file.write_text(json.dumps({
        "status": "completed",
        "era5_end_ts": era5_end,
        "gfs_end_ts": gfs_end,
        "now_ts": round(__import__("time").time() / 3600) * 3600,
    }))

    full_build_calls = []
    monkeypatch.setattr("scripts.build_temporal._build_window",
                        lambda *a, **kw: full_build_calls.append(a[0]))

    bt.main()
    assert full_build_calls == []


def test_main_prior_state_corrupt_runs_normally(monkeypatch, tmp_path: Path):
    """Corrupt temporal_state.json → prior_state={} → runs normally."""
    _patch_main_base(monkeypatch, tmp_path, force=True)
    (tmp_path / "temporal_state.json").write_text("{not valid json{{")

    full_build_calls = []
    monkeypatch.setattr("scripts.build_temporal._build_window",
                        lambda *a, **kw: full_build_calls.append(a[0]))
    bt.main()
    assert "temperature_2m" in full_build_calls


def test_main_resumes_skips_completed_vars(monkeypatch, tmp_path: Path):
    """Prior run was interrupted (status=running) with same timestamps → resume skips done vars."""
    era5_end = NOW_TS - 5 * 3600
    gfs_end = NOW_TS - 5 * 3600

    _patch_main_base(monkeypatch, tmp_path, force=False)

    (tmp_path / "temporal_state.json").write_text(json.dumps({
        "status": "running",
        "era5_end_ts": era5_end,
        "gfs_end_ts": gfs_end,
        "now_ts": round(__import__("time").time() / 3600) * 3600,
        "completed_vars": ["temperature_2m_1h"],
        "forecast_completed": False,
    }))

    full_build_calls = []
    monkeypatch.setattr("scripts.build_temporal._build_window",
                        lambda *a, **kw: full_build_calls.append(a[0]))
    bt.main()
    # temperature_2m_1h was already done → should NOT be in full_build_calls
    assert "temperature_2m" not in full_build_calls


def test_main_resumes_skips_forecast_if_done(monkeypatch, tmp_path: Path):
    """Prior run completed vars but not forecast → forecast skipped on resume."""
    era5_end = NOW_TS - 5 * 3600
    gfs_end = NOW_TS - 5 * 3600

    _patch_main_base(monkeypatch, tmp_path, force=False)

    (tmp_path / "temporal_state.json").write_text(json.dumps({
        "status": "running",
        "era5_end_ts": era5_end,
        "gfs_end_ts": gfs_end,
        "now_ts": round(__import__("time").time() / 3600) * 3600,
        "completed_vars": [],
        "forecast_completed": True,
    }))

    forecast_calls = []
    monkeypatch.setattr("scripts.build_temporal._build_window", lambda *a, **kw: None)
    monkeypatch.setattr("scripts.build_temporal._build_forecast_aggregates",
                        lambda *a, **kw: forecast_calls.append(1))
    bt.main()
    assert forecast_calls == []


def test_main_force_false_no_existing_meta_runs(monkeypatch, tmp_path: Path, capsys):
    """force=False but no existing meta files → runs normally."""
    _patch_main_base(monkeypatch, tmp_path, force=False)
    full_build_calls = []
    monkeypatch.setattr("scripts.build_temporal._build_window",
                        lambda *a, **kw: full_build_calls.append(a[0]))
    bt.main()
    # No meta files → skips the stale check → proceeds to build
    assert "temperature_2m" in full_build_calls


def test_main_force_false_data_changed_runs(monkeypatch, tmp_path: Path):
    """force=False, data changed → runs."""
    _patch_main_base(monkeypatch, tmp_path, force=False)

    # Write a meta.json with OLD timestamps
    sample_meta = {"era5_end_ts": 0.0, "gfs_end_ts": 0.0}
    meta_file = tmp_path / "temperature_2m_1h.meta.json"
    meta_file.write_text(json.dumps(sample_meta))

    full_build_calls = []
    monkeypatch.setattr("scripts.build_temporal._build_window",
                        lambda *a, **kw: full_build_calls.append(a[0]))
    bt.main()
    assert "temperature_2m" in full_build_calls


def test_main_incremental_path(monkeypatch, tmp_path: Path):
    """force=False, load_raster_state returns existing data → incremental update."""
    _patch_main_base(monkeypatch, tmp_path, force=False)

    # Write a stale meta file so stale check passes
    sample_meta = {"era5_end_ts": 0.0, "gfs_end_ts": 0.0}
    meta_file = tmp_path / "temperature_2m_1h.meta.json"
    meta_file.write_text(json.dumps(sample_meta))

    # load_raster_state returns existing state → incremental path
    existing_sums = {"era5_temperature_2m": _zeros4()}
    existing_meta = {
        "era5_window_start_ts": NOW_TS - 48 * 3600,
        "era5_end_ts": NOW_TS - 10 * 3600,
        "gfs_start_ts": NOW_TS - 10 * 3600,
        "gfs_end_ts": NOW_TS - 2 * 3600,
        "gfs_cycle_init_ts": NOW_TS - 6 * 3600,
        "n_era5": 38,
        "n_gfs": 8,
        "n_gfs_stable": 8,
        "n_gfs_forecast": 0,
    }
    monkeypatch.setattr("scripts.build_temporal.load_raster_state",
                        lambda *a, **kw: (existing_sums, existing_meta))

    incremental_calls = []
    monkeypatch.setattr("scripts.build_temporal._build_window",
                        lambda *a, **kw: incremental_calls.append((a[0], kw["state"])))
    bt.main()
    assert ("temperature_2m", (existing_sums, existing_meta)) in incremental_calls


def test_main_empty_vars_uses_all(monkeypatch, tmp_path: Path):
    """Empty vars string → all VAR_CONFIGS used."""
    _patch_main_base(monkeypatch, tmp_path, force=True, vars_str="", windows_str="1h")

    full_build_calls = []
    monkeypatch.setattr("scripts.build_temporal._build_window",
                        lambda *a, **kw: full_build_calls.append(a[0]))
    bt.main()
    # Should include multiple variables
    assert len(set(full_build_calls)) > 1


@pytest.mark.parametrize("land", [False, True])
def test_main_land_maps(land, monkeypatch, tmp_path: Path):
    _patch_main_base(monkeypatch, tmp_path, force=True, vars_str="", windows_str="1h")
    monkeypatch.setenv("WW_LAND_MAPS", str(int(land)))
    built = {}
    monkeypatch.setattr("scripts.build_temporal._build_window", lambda var, cfg, *a, **kw: built.update({var: (cfg, a)}))
    bt.main()
    assert built.keys() == bt.VAR_CONFIGS.keys() | ({"snow_depth"} if land else set())
    cfg, (_, _, _, era5_end, _, era5, *_) = built["temperature_2m"]
    # The files say when their data ends, which is the first hour without
    assert era5_end == NOW_TS - 5 * 3600 - (3600 if land else 0)
    assert set(era5) == {"temperature_2m"} | ({bt.FINER + "temperature_2m"} if land else set())
    assert "finer_model" not in built["precipitation"][0]


def test_main_empty_windows_uses_all(monkeypatch, tmp_path: Path):
    """Empty windows string → all WINDOW_HOURS used."""
    _patch_main_base(monkeypatch, tmp_path, force=True, vars_str="temperature_2m", windows_str="")

    full_build_calls = []
    monkeypatch.setattr("scripts.build_temporal._build_window",
                        lambda *a, **kw: full_build_calls.append(a[0]))
    bt.main()
    # Should include multiple windows for temperature_2m
    assert len(full_build_calls) > 1


def test_main_build_chunk_index_exception(monkeypatch, tmp_path: Path, capsys):
    """build_chunk_index raises → exception printed, continues."""
    _patch_main_base(monkeypatch, tmp_path, force=True, vars_str="temperature_2m", windows_str="1h")
    monkeypatch.setattr("scripts.build_temporal.build_chunk_index",
                        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("S3 error")))
    # Should not raise
    bt.main()
    out = capsys.readouterr().out
    assert "S3 error" in out


def test_main_weather_code_temperature_prefetch_exception(monkeypatch, tmp_path: Path, capsys):
    """weather_code_simple: ERA5 temperature prefetch fails → logged, continues."""
    _patch_main_base(monkeypatch, tmp_path, force=True, vars_str="weather_code_simple", windows_str="1h")

    call_count = {"n": 0}

    def _selective_fail(model, var):
        call_count["n"] += 1
        if model == "copernicus_era5" and var == "temperature_2m":
            raise RuntimeError("temperature unavailable")
        return _make_chunk_index()

    monkeypatch.setattr("scripts.build_temporal.build_chunk_index", _selective_fail)
    bt.main()
    out = capsys.readouterr().out
    assert "temperature unavailable" in out


def test_main_process_var_exception_printed(monkeypatch, tmp_path: Path, capsys):
    """Exception in _process_var is caught and printed."""
    _patch_main_base(monkeypatch, tmp_path, force=True, vars_str="temperature_2m", windows_str="1h")

    def _raise(*a, **kw):
        raise RuntimeError("full build exploded")

    monkeypatch.setattr("scripts.build_temporal._build_window", _raise)
    bt.main()
    out = capsys.readouterr().out
    assert "ERROR" in out


# ---------------------------------------------------------------------------
# _build_forecast_aggregates: ERA5 cidx missing (line 580) and GFS cidx missing (line 593)
# ---------------------------------------------------------------------------

def test_main_writes_failed_state_on_exception(monkeypatch, tmp_path: Path):
    """Unhandled exception in main work block → temporal_state.json written with status=failed."""
    _patch_main_base(monkeypatch, tmp_path, force=True)
    monkeypatch.setattr("scripts.build_temporal._build_window", lambda *a, **kw: None)
    monkeypatch.setattr("scripts.build_temporal._build_forecast_aggregates",
                        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))

    with pytest.raises(RuntimeError, match="boom"):
        bt.main()

    state = json.loads((tmp_path / "temporal_state.json").read_text())
    assert state["status"] == "failed"
    assert state["error"] == "boom"


def test_main_writes_completed_state(monkeypatch, tmp_path: Path):
    """Successful run → temporal_state.json written with status=completed."""
    _patch_main_base(monkeypatch, tmp_path, force=True)
    monkeypatch.setattr("scripts.build_temporal._build_window", lambda *a, **kw: None)

    bt.main()

    state = json.loads((tmp_path / "temporal_state.json").read_text())
    assert state["status"] == "completed"
    assert "completed_at" in state
    assert state["skipped"] is False


def test_main_exits_if_pid_alive(monkeypatch, tmp_path: Path, capsys):
    """status=running with a live PID → exit immediately, no build."""
    import os
    _patch_main_base(monkeypatch, tmp_path, force=False)
    (tmp_path / "temporal_state.json").write_text(json.dumps({
        "status": "running",
        "pid": os.getpid(),
        "era5_end_ts": NOW_TS - 5 * 3600,
        "gfs_end_ts": NOW_TS - 5 * 3600,
        "completed_vars": [],
        "forecast_completed": False,
    }))

    full_build_calls = []
    monkeypatch.setattr("scripts.build_temporal._build_window",
                        lambda *a, **kw: full_build_calls.append(a[0]))
    bt.main()

    assert full_build_calls == []
    assert "already running" in capsys.readouterr().out


def test_main_resumes_if_pid_dead(monkeypatch, tmp_path: Path):
    """status=running with a dead PID → treat as crashed, proceed with run."""
    _patch_main_base(monkeypatch, tmp_path, force=False)
    era5_end = NOW_TS - 5 * 3600
    gfs_end = NOW_TS - 5 * 3600
    (tmp_path / "temporal_state.json").write_text(json.dumps({
        "status": "running",
        "pid": 99999999,
        "era5_end_ts": era5_end,
        "gfs_end_ts": gfs_end,
        "completed_vars": [],
        "forecast_completed": False,
    }))

    full_build_calls = []
    monkeypatch.setattr("scripts.build_temporal._build_window",
                        lambda *a, **kw: full_build_calls.append(a[0]))
    bt.main()

    assert "temperature_2m" in full_build_calls


# ---------------------------------------------------------------------------
# _alert_push_failure — throttled bot ping when a push target is unreachable
# ---------------------------------------------------------------------------

def test_alert_push_failure_posts_once_then_throttles(monkeypatch, tmp_path):
    posts = []
    monkeypatch.setattr(bt, "_NOTIFY_URL", "http://bot/notify")
    monkeypatch.setattr(bt, "_PUSH_ALERT_STATE", tmp_path / "state.json")
    monkeypatch.setattr(bt, "_PUSH_ALERT_EVERY_S", 3600.0)
    monkeypatch.setattr(bt.httpx, "post", lambda url, **kw: posts.append((url, kw["json"])))

    bt._alert_push_failure("temporal raster push", "rclone sync exited 1")
    bt._alert_push_failure("temporal raster push", "rclone sync exited 1")  # inside the window
    bt._alert_push_failure("temporal status push", "refused")               # a different kind

    assert [p[1]["kind"] for p in posts] == ["temporal raster push", "temporal status push"]
    assert posts[0][0] == "http://bot/notify"
    assert posts[0][1]["event"] == "push_failed"


def test_alert_push_failure_noop_without_url(monkeypatch, tmp_path):
    monkeypatch.setattr(bt, "_NOTIFY_URL", "")
    monkeypatch.setattr(bt, "_PUSH_ALERT_STATE", tmp_path / "state.json")
    monkeypatch.setattr(bt.httpx, "post", lambda *a, **kw: pytest.fail("should not post"))

    bt._alert_push_failure("temporal raster push", "x")

    assert not (tmp_path / "state.json").exists()


def test_alert_push_failure_swallows_bot_errors(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(bt, "_NOTIFY_URL", "http://bot/notify")
    monkeypatch.setattr(bt, "_PUSH_ALERT_STATE", tmp_path / "state.json")

    def boom(*a, **kw):
        raise RuntimeError("bot down")

    monkeypatch.setattr(bt.httpx, "post", boom)
    bt._alert_push_failure("temporal raster push", "x")

    assert "push alert: failed: bot down" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Sliding a window gives what building it from nothing gives
# ---------------------------------------------------------------------------

_SLIDE_T0 = 1_699_920_000.0  # on a full hour


class _SmallReader:
    shape = (2, 3, 400)

    def __init__(self, data):
        self._data = data

    def read_array(self, key):
        return self._data[key]


@pytest.fixture
def small_world(monkeypatch):
    """400 hours of weather on a 2 × 3 grid, near freezing and with changing winds.
    Every GFS cycle replaces the hours from its start on; "cycle" is the latest."""
    rng = np.random.default_rng(3)
    ranges = {"temperature_2m": (-6, 4), "dew_point_2m": (-12, -6), "relative_humidity_2m": (20, 100), "cloud_cover": (0, 100),
              "precipitation": (0, 3), "snowfall_water_equivalent": (0, 0.2), "wind_u_component_10m": (-9, 3), "wind_v_component_10m": (-3, 9)}

    def made_up(v):
        values = rng.uniform(*ranges[v], (2, 3, 400))
        if v in ("precipitation", "snowfall_water_equivalent"):
            values[rng.random(values.shape) < 0.5] = 0.0
        return values

    ranges |= {"snow_depth": (0, 2)}
    world = {("copernicus_era5", v): made_up(v) for v in ranges} | {(bt.ERA5_LAND, v): made_up(v) for v in ranges}
    runs = {(v, cycle): made_up(v) for v in ranges for cycle in range(0, 400, 6)}

    def gfs(v):
        out = runs[v, 0].copy()
        for cycle in range(6, world["cycle"] + 1, 6):
            out[:, :, cycle:] = runs[v, cycle][:, :, cycle:]
        return out

    world["gfs"] = gfs
    monkeypatch.setattr("util.temporal._open_chunk", lambda entry, model, var, **kw: _SmallReader(
        gfs(var) if model == "ncep_gfs013" else world[model, var]))
    for module in ("scripts.build_temporal", "util.temporal"):
        monkeypatch.setattr(f"{module}.reproject_to_grid", lambda src, *a, **kw: src)
    monkeypatch.setitem(temporal.RASTER_GRIDS["ncep_gfs013"], "flipud", False)
    # The first column is sea in ERA5-Land; all grids are the same here
    heights = {bt.ERA5_LAND: _LAND_HEIGHTS, "copernicus_era5": np.full((2, 3), 100.0), "ncep_gfs013": np.full((2, 3), 300.0)}
    monkeypatch.setattr("util.temporal._model_heights", heights.__getitem__)
    monkeypatch.setattr("util.temporal._nearest_cells", lambda *a: (np.arange(2), np.arange(3)))
    temporal.lapse_from_gfs.cache_clear()
    yield world
    temporal.lapse_from_gfs.cache_clear()


_LAND_HEIGHTS = np.array([[temporal._SEA, 500.0, 0.0], [temporal._SEA, 800.0, 200.0]])


def _slide_index() -> ChunkIndex:
    entry = ChunkRange(1, _SLIDE_T0, _SLIDE_T0 + 399 * 3600, 400, "chunk")
    return ChunkIndex(latest_end_time=entry.end, resolution=3600.0, ranges=[entry])


_SLIDE_VARS = ["weather_code_simple", "temperature_2m", "precipitation", "dew_point_2m", "vapor_pressure_deficit",
               "wind_speed_10m", "wind_direction_10m"]
_LAND_SLIDE_VARS = ["land:temperature_2m", "land:dew_point_2m", "land:vapor_pressure_deficit", "land:snow_depth", "land:weather_code_simple"]
# (now, last ERA5 hour, GFS cycle): more hours, more ERA5, a new cycle, all of them at
# once, a skipped cycle, ERA5 beyond the old cycle, a pause longer than a short window
_SLIDE_STEPS = [(200, 180, 192), (201, 180, 192), (205, 184, 192), (206, 184, 198), (212, 195, 204), (213, 195, 204),
                (228, 210, 222), (290, 270, 282)]


def _slide_world(var_id):
    """var_id may start with "land:", for the maps with ERA5-Land."""
    cfg = bt.map_configs(var_id.startswith("land:"))[var_id.removeprefix("land:")]
    if cfg["agg"] == "mode":
        gfs = {v: _slide_index() for v in ("cloud_cover", "precipitation", "snowfall_water_equivalent", "temperature_2m")}
        return cfg, {"_temperature_for_wc" if v == "temperature_2m" else v: index for v, index in gfs.items()}, gfs
    era5 = {v: _slide_index() for v in bt._era5_raw_vars(cfg)}
    if cfg.get("finer_model"):
        era5 |= {bt.FINER + v: index for v, index in era5.items()}
    return cfg, era5, {v: _slide_index() for v in bt._gfs_raw_vars(cfg)}


def _assert_same_state(var_id, got_dir, want_dir, label, suffix=""):
    got, want = (np.load(d / f"{var_id}_w{suffix}.npy") for d in (got_dir, want_dir))
    if var_id == "wind_direction_10m":
        got, want = (got - want + 180) % 360 - 180, 0 * want
    np.testing.assert_allclose(got, want, atol=2e-2, err_msg=f"{label}")
    (got_sums, got_meta), (want_sums, want_meta) = (bt.load_raster_state(str(d), var_id, "w", suffix=suffix) for d in (got_dir, want_dir))
    assert got_sums.keys() == want_sums.keys(), label
    for key in want_sums:
        np.testing.assert_allclose(got_sums[key], want_sums[key], atol=2e-2, err_msg=f"{label} {key}")
    assert {k: v for k, v in got_meta.items() if k.startswith(("n_", "gfs_", "era5_"))} == {
        k: v for k, v in want_meta.items() if k.startswith(("n_", "gfs_", "era5_"))}, label


@pytest.mark.parametrize("var_id", _SLIDE_VARS + _LAND_SLIDE_VARS)
@pytest.mark.parametrize("window_h", [1, 8, 24, 168])
def test_sliding_equals_a_fresh_build(var_id, window_h, small_world, tmp_path, monkeypatch):
    cfg, era5, gfs = _slide_world(var_id)
    var_id = var_id.removeprefix("land:")
    monkeypatch.setattr(bt, "_LAND_SUMS_EVERY_S", 0)
    slid = tmp_path / "slid"

    def build(step, where, state=(None, None)):
        small_world["cycle"] = step[2]
        now, era5_end, cycle = (_SLIDE_T0 + h * 3600 for h in step)
        bt._build_window(var_id, cfg, window_h, "w", now, era5_end, now, era5, gfs, str(where), cycle_init_ts=cycle, state=state)

    build(_SLIDE_STEPS[0], slid)
    for n, step in enumerate(_SLIDE_STEPS[1:]):
        build(step, slid, bt.load_raster_state(str(slid), var_id, "w"))
        build(step, tmp_path / f"fresh{n}")
        _assert_same_state(var_id, slid, tmp_path / f"fresh{n}", step)


@pytest.mark.parametrize("var_id", _SLIDE_VARS)
@pytest.mark.parametrize(("window_h", "now", "era5_end", "cycle"), [
    (24, 213, 195, 204),  # both sources
    (8, 213, 195, 204), (1, 213, 195, 204), (8, 213, 195, 198),  # only GFS, as the short windows always are
    (24, 195, 195, 192),  # only ERA5
])
def test_a_window_is_what_its_hours_say(var_id, window_h, now, era5_end, cycle, small_world, tmp_path):
    cfg, era5, gfs = _slide_world(var_id)
    start = now - window_h + 1
    small_world["cycle"] = cycle
    bt._build_window(var_id, cfg, window_h, "w", *(_SLIDE_T0 + h * 3600 for h in (now, era5_end, now)), era5, gfs, str(tmp_path),
                     cycle_init_ts=_SLIDE_T0 + cycle * 3600)
    result = np.load(tmp_path / f"{var_id}_w.npy")

    def era5_hours(v):
        return small_world["copernicus_era5", v][:, :, start:era5_end + 1]

    def gfs_hours(v):
        return small_world["gfs"](v)[:, :, max(start, era5_end + 1):now + 1]

    def hours(v):
        return np.concatenate([era5_hours(v), gfs_hours(v)], axis=2)

    gfs_dew_point = temporal._rh_to_dew_point(gfs_hours("temperature_2m"), gfs_hours("relative_humidity_2m"))
    dew_point = np.concatenate([era5_hours("dew_point_2m"), gfs_dew_point], axis=2)
    if var_id == "weather_code_simple":
        codes = temporal.weather_code_array(
            *(hours(v) for v in ("cloud_cover", "precipitation", "snowfall_water_equivalent")), 3600.0, temp=hours("temperature_2m"))
        counts = np.stack([(codes == c).sum(axis=2) for c in RASTER_WC_CODES])
        np.testing.assert_array_equal(result, np.array(RASTER_WC_CODES)[counts.argmax(axis=0)])
    elif var_id == "wind_direction_10m":
        u, v = hours("wind_u_component_10m"), hours("wind_v_component_10m")
        want = np.degrees(np.arctan2(-u.mean(axis=2), -v.mean(axis=2))) % 360
        assert np.abs((result - want + 180) % 360 - 180).max() < 1e-2
    else:
        want = {
            "temperature_2m": lambda: hours("temperature_2m").mean(axis=2),
            "precipitation": lambda: hours("precipitation").sum(axis=2),
            "dew_point_2m": lambda: dew_point.mean(axis=2),
            "vapor_pressure_deficit": lambda: temporal.vpd_kpa(hours("temperature_2m"), dew_point).mean(axis=2),
            "wind_speed_10m": lambda: np.hypot(hours("wind_u_component_10m"), hours("wind_v_component_10m")).mean(axis=2),
        }[var_id]()
        np.testing.assert_allclose(result, want, atol=1e-3)


@pytest.mark.parametrize(("window_h", "now", "era5_end"), [(24, 213, 195), (8, 213, 195), (24, 195, 195)])
def test_a_land_map_is_what_its_hours_say(window_h, now, era5_end, small_world, tmp_path):
    small_world["cycle"], start = 204, now - window_h + 1
    maps = {}
    for var_id in ("temperature_2m", "snow_depth"):
        cfg, era5, gfs = _slide_world(f"land:{var_id}")
        bt._build_window(var_id, cfg, window_h, "w", *(_SLIDE_T0 + h * 3600 for h in (now, era5_end, now)), era5, gfs, str(tmp_path),
                         cycle_init_ts=_SLIDE_T0 + 204 * 3600)
        maps[var_id] = np.load(tmp_path / f"{var_id}_w.npy")
    sea, height = _LAND_HEIGHTS <= temporal._SEA, np.maximum(_LAND_HEIGHTS, 0)[:, :, None]

    def gfs_hours(v):
        return small_world["gfs"](v)[:, :, max(start, era5_end + 1):now + 1]

    # Land's own temperature, at sea that of ERA5 brought down from its 100 m; GFS from its 300 m to the height of the cell
    era5_t, land_t = small_world["copernicus_era5", "temperature_2m"], small_world[bt.ERA5_LAND, "temperature_2m"]
    archive = np.where(sea[:, :, None], era5_t + 0.65, land_t)[:, :, start:era5_end + 1]
    recent = gfs_hours("temperature_2m") + (300 - height) * 0.0065
    np.testing.assert_allclose(maps["temperature_2m"], np.concatenate([archive, recent], axis=2).mean(axis=2), atol=1e-3)

    # Snow depth like any other: Land and then GFS; 0 at sea
    land_s = small_world[bt.ERA5_LAND, "snow_depth"]
    want = np.concatenate([land_s[:, :, start:era5_end + 1], gfs_hours("snow_depth")], axis=2).mean(axis=2)
    np.testing.assert_allclose(maps["snow_depth"], np.where(sea, 0, want), atol=1e-3)


def test_sums_of_land_maps_are_written_every_few_hours_only(small_world, tmp_path):
    cfg, era5, gfs = _slide_world("land:temperature_2m")
    small_world["cycle"], written = 192, []
    for hour in range(200, 208):
        now = _SLIDE_T0 + hour * 3600
        for where, state in (("slid", bt.load_raster_state(str(tmp_path / "slid"), "temperature_2m", "w")), ("fresh", (None, None))):
            bt._build_window("temperature_2m", cfg, 24, "w", now, _SLIDE_T0 + 180 * 3600, now, era5, gfs, str(tmp_path / where),
                             cycle_init_ts=_SLIDE_T0 + 192 * 3600, state=state)
        written.append((tmp_path / "slid" / "temperature_2m_w.sums.npz").stat().st_mtime_ns)
        np.testing.assert_allclose(*(np.load(tmp_path / where / "temperature_2m_w.npy") for where in ("slid", "fresh")), atol=1e-3)
    assert len(set(written[:6])) == 1
    assert len(set(written)) == 2


def test_a_state_made_by_other_rules_is_not_built_on(small_world, tmp_path):
    small_world["cycle"] = 192
    times = [_SLIDE_T0 + h * 3600 for h in (200, 180, 200)]
    for where, kinds in (("switched", ("", "land:")), ("fresh", ("land:",))):
        for kind in kinds:
            cfg, era5, gfs = _slide_world(f"{kind}temperature_2m")
            bt._build_window("temperature_2m", cfg, 24, "w", *times, era5, gfs, str(tmp_path / where), cycle_init_ts=_SLIDE_T0 + 192 * 3600,
                             state=bt.load_raster_state(str(tmp_path / where), "temperature_2m", "w"))
    _assert_same_state("temperature_2m", tmp_path / "switched", tmp_path / "fresh", "switched")


@pytest.mark.parametrize("name", ["land:temperature_2m", "precipitation"])
def test_gfs_sums_on_the_grid_in_another_way_are_made_again(name, small_world, tmp_path, monkeypatch):
    cfg, era5, gfs = _slide_world(name)
    var_id = name.removeprefix("land:")
    small_world["cycle"], maps = 192, {}

    def build(folder, hour, state=(None, None)):
        now = _SLIDE_T0 + hour * 3600
        bt._build_window(var_id, cfg, 24, "w", now, _SLIDE_T0 + 190 * 3600, now, era5, gfs, str(tmp_path / folder),
                         cycle_init_ts=_SLIDE_T0 + 192 * 3600, state=state)
        maps[folder] = np.load(tmp_path / folder / f"{var_id}_w.npy")
        return bt.load_raster_state(str(tmp_path / folder), var_id, "w")

    for folder in ("old", "fresh"):
        (tmp_path / folder).mkdir()
    monkeypatch.setattr(bt, "_GFS_ON_GRID", 1)
    sums, meta = build("old", 200)
    broken = {key: value if key.startswith("era5") else value * np.nan for key, value in sums.items()}
    monkeypatch.setattr(bt, "_GFS_ON_GRID", 2)
    sums, meta = build("old", 201, (broken, meta))
    build("fresh", 201)
    np.testing.assert_allclose(maps["old"], maps["fresh"], atol=1e-4)
    assert meta["gfs_on_grid"] == 2
    assert all(np.isfinite(value).all() for value in sums.values())


def test_updated_files_of_the_same_cycle_replace_the_forecast(small_world, tmp_path):
    cfg, era5, gfs = _slide_world("temperature_2m")
    times = [_SLIDE_T0 + h * 3600 for h in (200, 180, 200)]
    for version, cycle in (("first", 186), ("second", 198)):
        small_world["cycle"] = cycle  # what the files hold; both runs take it for cycle 192
        kw = {"cycle_init_ts": _SLIDE_T0 + 192 * 3600, "gfs_version": version}
        state = bt.load_raster_state(str(tmp_path / "slid"), "temperature_2m", "w")
        bt._build_window("temperature_2m", cfg, 24, "w", *times, era5, gfs, str(tmp_path / "slid"), state=state, **kw)
    bt._build_window("temperature_2m", cfg, 24, "w", *times, era5, gfs, str(tmp_path / "fresh"), **kw)
    _assert_same_state("temperature_2m", tmp_path / "slid", tmp_path / "fresh", "same cycle")


def test_wrongly_moved_state_is_not_built_on(small_world, tmp_path):
    cfg, era5, gfs = _slide_world("temperature_2m")
    small_world["cycle"] = 192
    times = [_SLIDE_T0 + h * 3600 for h in (200, 180, 200)]
    for name in ("good", "bad"):
        bt._build_window("temperature_2m", cfg, 24, "w", *times, era5, gfs, str(tmp_path / name), cycle_init_ts=_SLIDE_T0 + 192 * 3600)
    sums, meta = bt.load_raster_state(str(tmp_path / "bad"), "temperature_2m", "w")
    sums["gfs_temperature_2m"] = sums["gfs_temperature_2m"] + 50
    meta["n_gfs_stable"] += 5
    for name, state in (("good", bt.load_raster_state(str(tmp_path / "good"), "temperature_2m", "w")), ("bad", (sums, meta))):
        bt._build_window("temperature_2m", cfg, 24, "w", *(t + 3600 * (n != 1) for n, t in enumerate(times)), era5, gfs, str(tmp_path / name),
                         cycle_init_ts=_SLIDE_T0 + 192 * 3600, state=state)
    _assert_same_state("temperature_2m", tmp_path / "bad", tmp_path / "good", "recovered")


@pytest.mark.parametrize("var_id", _SLIDE_VARS)
def test_windows_that_share_sums_equal_windows_that_do_not(var_id, small_world, tmp_path):
    cfg, era5, gfs = _slide_world(var_id)
    shared = bt._SharedSums()
    first, second = _SLIDE_STEPS[4], _SLIDE_STEPS[6]
    for window_h in (8, 24, 72, 168):
        for where, sums in (("alone", None), ("shared", shared)):
            for step in (first, second):
                small_world["cycle"] = first[2]  # the files stay the same during a run
                now, era5_end, cycle = (_SLIDE_T0 + h * 3600 for h in step)
                out = tmp_path / f"{where}{window_h}"
                bt._build_window(var_id, cfg, window_h, "w", now, era5_end, now, era5, gfs, str(out),
                                 cycle_init_ts=cycle, state=bt.load_raster_state(str(out), var_id, "w"), shared=sums)
        _assert_same_state(var_id, tmp_path / f"shared{window_h}", tmp_path / f"alone{window_h}", window_h)


def test_shared_sums_are_added_up_once_and_dropped_when_too_many():
    shared = bt._SharedSums(max_bytes=800)
    calls = []

    def compute(key):
        calls.append(key)
        time.sleep(0.02)
        return [np.full(50, float(key))], 1

    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda _: shared.get((1,), lambda: compute(1)), range(8)))
    assert calls == [1]
    assert all(g[0][0][0] == 1 for g in got)
    for key in (2, 3, 1):  # 400 bytes each: the third pushes out the first
        shared.get((key,), lambda key=key: compute(key))
    assert calls == [1, 2, 3, 1]


def test_a_forecast_goes_on_from_the_one_before(small_world, tmp_path, monkeypatch):
    cfg, era5, gfs = _slide_world("precipitation")
    read = []
    accumulate = bt._accumulate_hours
    monkeypatch.setattr(bt, "_accumulate_hours", lambda *a: read.append((a[2], bt._hour_count(a[3], 3600))) or accumulate(*a))
    small_world["cycle"] = 192
    for name, shared in (("on", bt._SharedSums()), ("alone", None)):
        read.clear()
        for ahead in (0, 24, 72):
            now, era5_end, cycle = (_SLIDE_T0 + h * 3600 for h in (200 + ahead, 180, 192))
            bt._build_window("precipitation", cfg, 168, "w", now, era5_end, now, era5, gfs, str(tmp_path / f"{name}{ahead}"),
                             cycle_init_ts=cycle, shared=shared)
        assert [n for bucket, n in read if bucket == "forecast"] == ([9, 24, 48] if shared else [9, 33, 81])
    for ahead in (0, 24, 72):
        _assert_same_state("precipitation", tmp_path / f"on{ahead}", tmp_path / f"alone{ahead}", ahead)


def test_shared_sums_pass_errors_on_and_try_again():
    shared = bt._SharedSums()

    def fail():
        raise OSError("no such file")

    with pytest.raises(OSError, match="no such file"):
        shared.get((1,), fail)
    assert shared.get((1,), lambda: None) is None
