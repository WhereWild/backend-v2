# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Phase 5 integration smoke tests.

Each test:
  - Builds a minimal synthetic occurrence parquet at a known fixture location.
  - Mocks _download_chunk and OmFileReader so that the fixture time series are
    read instead of real S3 .om files.
  - Runs window_values → stage_updates + apply_staged_updates (or derive_* for derived vars).
  - Asserts output columns match expected_window() — the same ground-truth
    helper used to verify the fixture data itself.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tests.temporal.conftest import expected_window
from util.temporal import (
    ChunkIndex,
    ChunkRange,
    FileNeed,
    SeriesReader,
    TemporalLayer,
    apply_staged_updates,
    derive_vpd,
    locate,
    split_units,
    stage_updates,
    vpd_kpa,
    window_steps,
    window_values,
)

pytestmark = pytest.mark.usefixtures("require_fixtures")

_BERLIN_LAT = 52.52
_BERLIN_LON = 13.40
_STEP = 0.25
_GRID_MODE = "lat_asc_lon_pm180"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _FakeReader:
    """Minimal OmFileReader stand-in backed by a numpy array."""

    def __init__(self, series: np.ndarray, ny: int = 721, nx: int = 1440) -> None:
        self._series = series
        self.shape = (ny, nx, len(series))

    def __getitem__(self, key: object) -> np.ndarray:
        la, lo, hours = key
        return np.broadcast_to(self._series[hours], (lo.stop - lo.start, len(self._series[hours])))

    def close(self) -> None:
        pass


def write_back(updates) -> None:
    stage_updates(updates)
    for path in updates:
        apply_staged_updates(Path(path))


def _write_occ(path, lat: float, lon: float, ts: float) -> None:
    pq.write_table(
        pa.table({
            "decimalLatitude": pa.array([lat]),
            "decimalLongitude": pa.array([lon]),
            "eventTimestamp": pa.array([ts]),
        }),
        path,
    )


def _chunk_from_fixture(fixture: dict) -> tuple[ChunkIndex, ChunkRange]:
    times = fixture["hourly"]["time_unix"]
    t0, t_end, tlen = float(times[0]), float(times[-1]), len(times)
    entry = ChunkRange(chunk_num=2019, start=t0, end=t_end, time_len=tlen, source="year")
    index = ChunkIndex(latest_end_time=t_end, resolution=3600.0, ranges=[entry])
    return index, entry


def _run_window_values(
    fixture: dict, variable: str, obs_hour: int, window_hours: tuple[int, ...], agg: str,
    occ_path, tmp_path, monkeypatch, lat: float = _BERLIN_LAT, lon: float = _BERLIN_LON,
) -> dict:
    """Wire up a fake .om reader from fixture data, compute and write the values, return parquet columns."""
    series = np.array(fixture["hourly"][variable], dtype=np.float64)
    index, entry = _chunk_from_fixture(fixture)
    obs_ts = float(fixture["hourly"]["time_unix"][obs_hour])
    _write_occ(occ_path, lat, lon, obs_ts)
    monkeypatch.setattr("util.temporal._download_chunk", lambda *a, **kw: tmp_path / "dummy.om")
    monkeypatch.setattr("util.temporal.OmFileReader", lambda fh: _FakeReader(series))

    layer = TemporalLayer(variable, "copernicus_era5", _GRID_MODE, agg, list(window_hours), grid_step=_STEP)
    steps = window_steps(3600.0, window_hours)
    obs = locate(pa.table({"row_idx": [0], "latitude": [lat], "longitude": [lon], "timestamp": [obs_ts]}), layer, 3600.0)
    indices = {variable: index}
    reader = SeriesReader(indices, [FileNeed(variable, entry, None)], layer.model, str(tmp_path))
    units = split_units(obs, max(steps.values()))
    write_back({str(occ_path): window_values(layer, obs, units, reader, steps, 3600.0, latest_end=obs_ts + 1e8)})
    return pq.read_table(occ_path).to_pydict()


# ---------------------------------------------------------------------------
# Values of single variables
# ---------------------------------------------------------------------------

class TestWindowValues:
    def test_precipitation_sum_24h(self, require_fixtures, tmp_path, monkeypatch) -> None:
        fix = require_fixtures["berlin_early"]
        obs_hour = 500
        result = _run_window_values(fix, "precipitation", obs_hour, (24,), "sum",
                                    tmp_path / "occ.parquet", tmp_path, monkeypatch)
        obs_ts = float(fix["hourly"]["time_unix"][obs_hour])
        expected = expected_window(fix, obs_ts, "precipitation", 24, "sum")
        assert result["precipitation_sum_24h"][0] == pytest.approx(expected, abs=1e-3)

    def test_temperature_avg_24h(self, require_fixtures, tmp_path, monkeypatch) -> None:
        fix = require_fixtures["berlin_early"]
        obs_hour = 500
        result = _run_window_values(fix, "temperature_2m", obs_hour, (24,), "avg",
                                    tmp_path / "occ.parquet", tmp_path, monkeypatch)
        obs_ts = float(fix["hourly"]["time_unix"][obs_hour])
        expected = expected_window(fix, obs_ts, "temperature_2m", 24, "avg")
        assert result["temperature_2m_avg_24h"][0] == pytest.approx(expected, abs=1e-3)

    def test_multiple_windows(self, require_fixtures, tmp_path, monkeypatch) -> None:
        fix = require_fixtures["berlin_early"]
        obs_hour = 500
        windows = (1, 24, 168)
        result = _run_window_values(fix, "precipitation", obs_hour, windows, "sum",
                                    tmp_path / "occ.parquet", tmp_path, monkeypatch)
        obs_ts = float(fix["hourly"]["time_unix"][obs_hour])
        for h in windows:
            expected = expected_window(fix, obs_ts, "precipitation", h, "sum")
            assert result[f"precipitation_sum_{h}h"][0] == pytest.approx(expected, abs=1e-3), \
                f"window={h}h mismatch"

    def test_no_value_without_the_whole_window(self, require_fixtures, tmp_path, monkeypatch) -> None:
        # Only 11 of the 24 hours exist: a total over them would be too low
        result = _run_window_values(require_fixtures["berlin_early"], "precipitation", 10, (8, 24), "sum",
                                    tmp_path / "occ.parquet", tmp_path, monkeypatch)
        assert np.isfinite(result["precipitation_sum_8h"][0])
        assert np.isnan(result["precipitation_sum_24h"][0])

    def test_dew_point_avg_24h(self, require_fixtures, tmp_path, monkeypatch) -> None:
        fix = require_fixtures["berlin_early"]
        obs_hour = 500
        result = _run_window_values(fix, "dew_point_2m", obs_hour, (24,), "avg",
                                    tmp_path / "occ.parquet", tmp_path, monkeypatch)
        obs_ts = float(fix["hourly"]["time_unix"][obs_hour])
        expected = expected_window(fix, obs_ts, "dew_point_2m", 24, "avg")
        assert result["dew_point_2m_avg_24h"][0] == pytest.approx(expected, abs=1e-3)

    def test_soil_temperature_avg_72h(self, require_fixtures, tmp_path, monkeypatch) -> None:
        fix = require_fixtures["berlin_early"]
        obs_hour = 1000
        result = _run_window_values(fix, "soil_temperature_0_to_7cm", obs_hour, (72,), "avg",
                                    tmp_path / "occ.parquet", tmp_path, monkeypatch)
        obs_ts = float(fix["hourly"]["time_unix"][obs_hour])
        expected = expected_window(fix, obs_ts, "soil_temperature_0_to_7cm", 72, "avg")
        assert result["soil_temperature_0_to_7cm_avg_72h"][0] == pytest.approx(expected, abs=1e-3)

    def test_snow_depth_avg_1h(self, require_fixtures, tmp_path, monkeypatch) -> None:
        fix = require_fixtures["reykjavik_boundary"]  # Dec–Jan, has snow
        obs_hour = 400
        result = _run_window_values(fix, "snow_depth", obs_hour, (1,), "avg",
                                    tmp_path / "occ.parquet", tmp_path, monkeypatch)
        obs_ts = float(fix["hourly"]["time_unix"][obs_hour])
        expected = expected_window(fix, obs_ts, "snow_depth", 1, "avg")
        assert result["snow_depth_avg_1h"][0] == pytest.approx(expected, abs=1e-4)

    def test_cross_location_sydney(self, require_fixtures, tmp_path, monkeypatch) -> None:
        fix = require_fixtures["sydney_early"]
        result = _run_window_values(fix, "precipitation", 300, (24,), "sum", tmp_path / "occ.parquet", tmp_path,
                                    monkeypatch, lat=-33.87, lon=151.21)
        expected = expected_window(fix, float(fix["hourly"]["time_unix"][300]), "precipitation", 24, "sum")
        assert result["precipitation_sum_24h"][0] == pytest.approx(expected, abs=1e-3)


# ---------------------------------------------------------------------------
# Derived variables
# ---------------------------------------------------------------------------

class TestDerivedVariables:
    def _fake_taxon_node(self) -> dict:
        return {"taxon_key": "1", "path": "Root_1",
                "scientific_name": "Test", "common_name": "", "rank": "SPECIES"}

    def test_derive_vpd_matches_formula(self, require_fixtures, tmp_path, monkeypatch) -> None:
        fix = require_fixtures["berlin_early"]
        obs_hour = 500
        obs_ts = float(fix["hourly"]["time_unix"][obs_hour])

        t_avg = expected_window(fix, obs_ts, "temperature_2m", 24, "avg")
        td_avg = expected_window(fix, obs_ts, "dew_point_2m", 24, "avg")

        occ_dir = tmp_path / "taxonomy"
        occ_dir.mkdir(parents=True)
        occ_path = occ_dir / "occurrences.parquet"
        pq.write_table(
            pa.table({
                "decimalLatitude": pa.array([_BERLIN_LAT]),
                "decimalLongitude": pa.array([_BERLIN_LON]),
                "eventTimestamp": pa.array([obs_ts]),
                "temperature_2m_avg_24h": pa.array([t_avg]),
                "dew_point_2m_avg_24h": pa.array([td_avg]),
            }),
            occ_path,
        )

        monkeypatch.setattr("util.temporal.get_taxon_by_id", lambda _: self._fake_taxon_node())

        derive_vpd("1", str(tmp_path), "occurrences.parquet", [24])

        result = pq.read_table(occ_path).to_pydict()
        expected_vpd = float(vpd_kpa(float(t_avg), float(td_avg)))
        assert result["vapor_pressure_deficit_avg_24h"][0] == pytest.approx(expected_vpd, abs=1e-5)

    def test_derive_vpd_nan_when_source_missing(self, tmp_path, monkeypatch) -> None:
        occ_dir = tmp_path / "taxonomy"
        occ_dir.mkdir(parents=True)
        occ_path = occ_dir / "occurrences.parquet"
        pq.write_table(
            pa.table({
                "decimalLatitude": pa.array([_BERLIN_LAT]),
                "decimalLongitude": pa.array([_BERLIN_LON]),
                "eventTimestamp": pa.array([1.0]),
                # temperature_2m_avg_24h intentionally absent
            }),
            occ_path,
        )
        monkeypatch.setattr("util.temporal.get_taxon_by_id", lambda _: self._fake_taxon_node())

        derive_vpd("1", str(tmp_path), "occurrences.parquet", [24])

        result = pq.read_table(occ_path)
        assert "vapor_pressure_deficit_avg_24h" not in result.column_names


# ---------------------------------------------------------------------------
# derive_vpd / derive_weather_code edge cases
# ---------------------------------------------------------------------------

class TestDeriveVpdEdgeCases:
    def _node(self):
        return {"taxon_key": "1", "path": "Root_1", "scientific_name": "X",
                "common_name": "", "rank": "SPECIES"}

    def test_unknown_root_raises(self, monkeypatch):
        monkeypatch.setattr("util.temporal.get_taxon_by_id", lambda _: None)
        with pytest.raises(RuntimeError, match="Unknown root taxon"):
            derive_vpd("bad", "/data", "occurrences.parquet", [24])

    def test_missing_parquet_skipped(self, tmp_path, monkeypatch):
        monkeypatch.setattr("util.temporal.get_taxon_by_id", lambda _: self._node())
        derive_vpd("1", str(tmp_path), "occurrences.parquet", [24])  # no error, no file written

    def test_empty_df_skipped(self, tmp_path, monkeypatch):
        occ_dir = tmp_path / "taxonomy"
        occ_dir.mkdir(parents=True)
        occ_path = occ_dir / "occurrences.parquet"
        pq.write_table(pa.table({
            "decimalLatitude": pa.array([], type=pa.float64()),
            "decimalLongitude": pa.array([], type=pa.float64()),
            "eventTimestamp": pa.array([], type=pa.float64()),
        }), occ_path)
        monkeypatch.setattr("util.temporal.get_taxon_by_id", lambda _: self._node())
        derive_vpd("1", str(tmp_path), "occurrences.parquet", [24])  # no error
