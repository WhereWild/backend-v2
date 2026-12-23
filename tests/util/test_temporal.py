# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import util.temporal as tu

N = 1000


@pytest.fixture
def occ(tmp_path):
    path = tmp_path / "occurrences.parquet"
    pq.write_table(pa.table({
        "catalogNumber": [str(i) for i in range(N)],
        "t": pa.array([None if i % 3 == 0 else float(i) for i in range(N)]),
    }), path, row_group_size=130)
    return path


def _stage(occ, **columns):
    tu.stage_updates({str(occ): {
        name: [(np.asarray(ids), np.asarray(vals, dtype=float)) for ids, vals in pairs] for name, pairs in columns.items()
    }})


def _read(occ):
    return pq.read_table(occ).to_pydict()


def test_same_as_updating_a_list(occ, monkeypatch):
    monkeypatch.setattr(tu, "_UPDATE_BATCH_ROWS", 37)  # smaller than, and not aligned with, the row groups
    rng = np.random.default_rng(0)
    expected = {**_read(occ), "p": [None] * N}
    for _ in range(12):
        batch = {}
        for name in rng.permutation(["t", "p"])[:rng.integers(1, 3)]:
            batch[name] = [(ids := rng.choice(N, rng.integers(1, 300), replace=False), rng.normal(size=len(ids)).astype(np.float32))
                           for _ in range(2)]
            for ids, vals in batch[name]:
                for i, v in zip(ids, vals):
                    expected[name][i] = v
        _stage(occ, **batch)
    tu.apply_staged_updates(occ)
    assert _read(occ) == expected
    assert [p.name for p in occ.parent.iterdir()] == [occ.name]


def test_nan_is_a_value_and_null_leaves_the_row_alone(occ):
    _stage(occ, t=[([1], [np.nan])], p=[([2], [5.0])])
    tu.apply_staged_updates(occ)
    out = _read(occ)
    assert np.isnan(out["t"][1])
    assert out["t"][2] == 2.0
    assert out["t"][3] is None
    assert out["p"][:3] == [None, None, 5.0]


def test_nothing_staged(occ):
    before = occ.read_bytes()
    tu.stage_updates({})
    tu.stage_updates({str(occ): {"t": []}})
    assert not tu.has_staged_updates(occ)
    tu.apply_staged_updates(occ)
    assert occ.read_bytes() == before


def test_updates_for_another_file_are_dropped(occ, capsys):
    _stage(occ, t=[([0], [1.0])])
    table = pq.read_table(occ)
    pq.write_table(table.take(np.arange(N)[::-1].copy()), occ)
    before = occ.read_bytes()
    tu.apply_staged_updates(occ)
    assert "dropping 1 staged" in capsys.readouterr().out
    assert occ.read_bytes() == before
    assert not tu.has_staged_updates(occ)


def test_a_copy_of_the_file_is_still_the_same_file(occ):
    _stage(occ, t=[([0], [1.0])])
    data = occ.read_bytes()
    occ.unlink()
    occ.write_bytes(data)
    tu.apply_staged_updates(occ)
    assert _read(occ)["t"][0] == 1.0


def test_failure_while_applying_loses_nothing(occ, monkeypatch):
    _stage(occ, t=[([0, 999], [1.0, 2.0])])
    before = occ.read_bytes()
    patch_table, calls = tu._patch_table, []

    def fail_later(*args):
        calls.append(1)
        if len(calls) == 5:
            raise OSError("disk")
        return patch_table(*args)

    monkeypatch.setattr(tu, "_patch_table", fail_later)
    with pytest.raises(OSError, match="disk"):
        tu.apply_staged_updates(occ)
    assert occ.read_bytes() == before
    assert not list(occ.parent.glob("*.tmp")) + list(occ.parent.glob(".*.tmp"))
    monkeypatch.setattr(tu, "_patch_table", patch_table)
    tu.apply_staged_updates(occ)
    assert [_read(occ)["t"][i] for i in (0, 999)] == [1.0, 2.0]


# ---------------------------------------------------------------------------
# fetch_cells
# ---------------------------------------------------------------------------

class _Grid:
    """A weather file of 10 × 20 cells, compressed 6 neighbours at a time."""
    shape, chunks = (10, 20, 5), (1, 6, 5)

    def __init__(self, fail=None):
        self.requests, self.fail = [], fail or (lambda n, la: False)

    def series(self, la, lo):
        return np.arange(5, dtype=np.float32) + 100 * la + lo

    def __getitem__(self, key):
        la, lo, _ = key
        self.requests.append((la, lo))
        if self.fail(len(self.requests), la):
            raise OSError("reset")
        return np.stack([self.series(la, x) for x in range(lo.start, lo.stop)]) if isinstance(lo, slice) else self.series(la, lo)


@pytest.fixture(autouse=True)
def _no_retry_wait(monkeypatch):
    monkeypatch.setattr(tu, "_FETCH_RETRY_WAIT_S", 0)


@pytest.fixture(params=["disk", "memory"])
def store(request, tmp_path):
    return tu.CellStore(str(tmp_path), {} if request.param == "memory" else None)


def test_cells_are_fetched_once_and_neighbours_together(store):
    grid = _Grid()
    shape, got = tu.fetch_cells("f", lambda: grid, [(1, 0), (1, 5), (1, 6), (2, 3)], store)
    assert shape == grid.shape
    assert sorted(grid.requests, key=str) == [(1, 6), (1, slice(0, 6)), (2, 3)]
    for (la, lo), series in got.items():
        np.testing.assert_array_equal(series, grid.series(la, lo))
    _, again = tu.fetch_cells("f", lambda: pytest.fail("opened"), [(1, 5), (2, 3)], store)
    assert again.keys() == {(1, 5), (2, 3)}
    tu.fetch_cells("f", lambda: grid, [(1, 5), (9, 9)], store)
    assert len(grid.requests) == 4


def test_cells_outside_the_grid_are_moved_to_its_edge(store):
    assert tu.fetch_cells("f", _Grid, [(10, 25)], store)[1].keys() == {(9, 19)}


def test_a_failed_request_is_made_again(store):
    grid = _Grid(fail=lambda n, la: n < 3)
    assert (1, 0) in tu.fetch_cells("f", lambda: grid, [(1, 0)], store)[1]


def test_cells_that_keep_failing_are_reported_and_not_kept(store, capsys):
    bad = _Grid(fail=lambda n, la: la == 1)
    assert tu.fetch_cells("f", lambda: bad, [(1, 0), (2, 0)], store)[1].keys() == {(2, 0)}
    assert "1 of 2 cells failed" in capsys.readouterr().out
    assert tu.fetch_cells("f", _Grid, [(1, 0), (2, 0)], store)[1].keys() == {(1, 0), (2, 0)}


def test_raises_when_nothing_can_be_read(store):
    with pytest.raises(OSError, match="reset"):
        tu.fetch_cells("f", lambda: _Grid(fail=lambda n, la: True), [(1, 0), (2, 0)], store)


# ---------------------------------------------------------------------------
# window_values
# ---------------------------------------------------------------------------

H = 3600.0
_LAT, _LON = 400, 720  # grid cell of 10.0, 0.0


class _Archive:
    """Weather files cut every 500 hours; `series` by variable and longitude index."""

    def __init__(self, monkeypatch, series: dict, hours: int, broken=()):
        self.series, self.hours, self.broken = series, hours, broken
        monkeypatch.setattr(tu, "build_chunk_index", self.index)
        monkeypatch.setattr(tu, "_open_chunk_s3", lambda entry, model, var: _ArchiveFile(self, entry, var))
        monkeypatch.setattr(tu, "_read_model_elevation", lambda m, la, lo: np.full(len(la), 1000.0))

    def index(self, model, variable, min_date=None):
        ranges = [tu.ChunkRange(n, n * 500 * H, (n * 500 + 499) * H, 500, "chunk") for n in range(-(-self.hours // 500))]
        return tu.ChunkIndex((self.hours - 1) * H, H, ranges)

    def values(self, layer, hours, lons=None, elevation=np.nan, windows=(1, 24, 2160), memory=None, tmp="", **kw):
        """{column: {row: value}}"""
        n = len(hours)
        layer = tu.TemporalLayer(layer, "m", "lat_asc_lon_pm180", kw.pop("agg", "avg"), list(windows), **kw)
        occ = pa.table({
            "row_idx": np.arange(n), "latitude": np.full(n, 10.0), "longitude": np.asarray(lons or [0] * n) * 0.25,
            "timestamp": np.asarray(hours) * H, "elevation": np.broadcast_to(np.asarray(elevation, dtype=float), n),
        })
        indices, steps = tu.layer_indices(layer), tu.window_steps(H, tuple(windows))
        obs = tu.locate(occ, layer, H)
        units = tu.split_units(obs, max(windows))
        needs = tu.plan_files(indices, [(obs, units)], float("inf"))
        memory = {} if memory is None else memory
        for need in needs:
            tu.fetch_file(need, "m", "", memory)
        out = tu.window_values(layer, obs, units, tu.SeriesReader(indices, needs, "m", "", memory), steps, H, (self.hours - 1) * H)
        return {c: {r: v for rows, vals in pairs for r, v in zip(rows.tolist(), vals.tolist())} for c, pairs in out.items()}


class _ArchiveFile:
    shape, chunks = (721, 1440, 500), (1, 6, 500)

    def __init__(self, archive, entry, var):
        self.a, self.first, self.var = archive, int(entry.start / H), var

    def __getitem__(self, key):
        la, lo, _ = key
        if (self.var, la) in self.a.broken:
            raise OSError("reset")
        series = self.a.series[self.var]
        got = np.full((1440, 500), np.nan, dtype=np.float32)
        part = np.broadcast_to(series, (1440, self.a.hours))[:, self.first:self.first + 500]
        got[:, :part.shape[1]] = part
        return got[lo]


def test_a_long_window_reaches_over_as_many_files_as_it_takes(monkeypatch):
    # No other observation in the cell, so nothing but this one asks for the earlier files
    archive = _Archive(monkeypatch, {"precipitation": np.ones(12_000)}, 12_000)
    got = archive.values("precipitation", [9100], agg="sum", windows=(1, 2160, 4320, 6480, 8760))
    assert got == {f"precipitation_sum_{w}h": {0: float(w)} for w in (1, 2160, 4320, 6480, 8760)}


def test_values_equal_a_plain_calculation(monkeypatch):
    rng = np.random.default_rng(0)
    t = rng.normal(size=(1440, 6000)).astype(np.float32)
    hours, lons = rng.integers(2200, 5900, 80).tolist(), rng.integers(0, 13, 80).tolist()
    got = _Archive(monkeypatch, {"cloud_cover": t}, 6000).values("cloud_cover", hours, lons)
    for w in (1, 24, 2160):
        want = [t[_LON + lo, h - w + 1:h + 1].mean() for h, lo in zip(hours, lons)]
        np.testing.assert_allclose([got[f"cloud_cover_avg_{w}h"][i] for i in range(80)], want, atol=1e-5)


def test_missing_hours(monkeypatch):
    series = np.ones(6000)
    series[:3000] = np.nan
    series[5990:] = np.nan
    got = _Archive(monkeypatch, {"cloud_cover": series}, 6000).values("cloud_cover", [3010, 4000, 5985, 5995])
    # Long ago: final, so NaN. The latest hours aren't there yet: left out, to be tried again.
    assert got["cloud_cover_avg_1h"] == {0: 1.0, 1: 1.0, 2: 1.0}
    assert got["cloud_cover_avg_24h"].keys() == {0, 1, 2}
    assert np.isnan(got["cloud_cover_avg_24h"][0])
    assert np.isnan(got["cloud_cover_avg_2160h"][1])
    assert got["cloud_cover_avg_2160h"][2] == 1.0


def test_accumulated_values_belong_to_the_hour_that_covers_the_time(monkeypatch):
    archive = _Archive(monkeypatch, {"precipitation": np.arange(3000.0), "cloud_cover": np.arange(3000.0)}, 3000)
    assert archive.values("precipitation", [100.2], agg="sum", accumulated=True, windows=(1,)) == {"precipitation_sum_1h": {0: 101.0}}
    assert archive.values("cloud_cover", [100.2], windows=(1,)) == {"cloud_cover_avg_1h": {0: 100.0}}


def test_wind_direction_is_a_mean_of_vectors_and_speed_a_mean_of_speeds(monkeypatch):
    # Hours alternate between 350° and 10°, and between north and south
    angle = np.radians(np.where(np.arange(3000) % 2, 350.0, 10.0))
    sources = ["wind_u_component_10m", "wind_v_component_10m"]
    archive = _Archive(monkeypatch, dict(zip(sources, (-5 * np.sin(angle), -5 * np.cos(angle)))), 3000)
    direction = archive.values("wind_direction_10m", [2900], sources=sources, windows=(1, 24))
    assert direction["wind_direction_10m_avg_1h"][0] == pytest.approx(10.0, abs=1e-3)
    day = direction["wind_direction_10m_avg_24h"][0]
    assert min(day, 360 - day) == pytest.approx(0.0, abs=1e-3)
    archive.series = dict(zip(sources, (np.zeros(3000), np.where(np.arange(3000) % 2, 4.0, -4.0))))
    assert archive.values("wind_speed_10m", [2900], sources=sources, windows=(24,))["wind_speed_10m_avg_24h"][0] == pytest.approx(4.0)


def test_nothing_is_written_when_one_wind_component_cannot_be_read(monkeypatch):
    sources = ["u", "v"]
    archive = _Archive(monkeypatch, {"u": np.ones(3000), "v": np.ones(3000)}, 3000, broken={("v", _LAT)})
    for layer in ("wind_direction_10m", "wind_speed_10m"):
        assert archive.values(layer, [100, 1200], sources=sources, windows=(1,)) == {}


def test_weather_code_uses_each_observations_elevation(monkeypatch):
    # 1 °C with 2 mm of rain at the grid's 1000 m: rain there, snow 500 m higher
    sources = ["temperature_2m", "cloud_cover", "precipitation", "snowfall_water_equivalent"]
    archive = _Archive(monkeypatch, dict(zip(sources, (np.ones(3000), np.full(3000, 90.0), np.full(3000, 2.0), np.zeros(3000)))), 3000)
    got = archive.values("weather_code_simple", [2900] * 3, elevation=[1000, 1500, np.nan], agg="mode", sources=sources)
    for w in (1, 24, 2160):
        assert got[f"weather_code_simple_mode_{w}h"] == {0: 61.0, 1: 71.0, 2: 61.0}


def test_files_are_read_whole_only_when_many_blocks_need_them(monkeypatch):
    archive = _Archive(monkeypatch, {}, 1000)
    layer = tu.TemporalLayer("x", "m", "lat_asc_lon_pm180", "avg", [1])
    occ = pa.table({
        "row_idx": range(4), "latitude": [10.0] * 4, "longitude": [0.0, 0.25, 3.0, 0.0], "timestamp": [H, H, H, 600 * H],
    })
    obs = tu.locate(occ, layer, H)
    needs = tu.plan_files({"x": archive.index("m", "x")}, [(obs, tu.split_units(obs, 1))], 1.5 * 8760 / 500)
    assert [(n.entry.chunk_num, n.cells) for n in needs] == [(0, None), (1, {(_LAT, _LON)})]
