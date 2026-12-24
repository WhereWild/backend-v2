# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import os
import time
from datetime import UTC, datetime
from email.utils import format_datetime

import numpy as np
import omfiles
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


def test_windows_with_the_same_other_and_no_rows(occ):
    _stage(occ, p1=[([9, 2], [1.0, 2.0]), ([5], [3.0])], p2=[([9, 2], [4.0, 5.0]), ([7, 2], [6.0, 8.0])], p3=[([], [])])
    tu.apply_staged_updates(occ)
    out = _read(occ)
    assert {i: v for i, v in enumerate(out["p1"]) if v is not None} == {9: 1.0, 2: 2.0, 5: 3.0}
    assert {i: v for i, v in enumerate(out["p2"]) if v is not None} == {9: 4.0, 2: 8.0, 7: 6.0}
    assert set(out["p3"]) == {None}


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


@pytest.fixture(autouse=True)
def _no_retry_wait(monkeypatch):
    monkeypatch.setattr(tu, "_FETCH_RETRY_WAIT_S", 0)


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
        self.fetched: dict[str, np.ndarray] = {}
        monkeypatch.setattr(tu, "fetch_blocks", lambda name, path, blocks, cache_dir: self.fetched.update({name: blocks}))
        monkeypatch.setattr(tu, "open_blocks", self.open)
        self.heights = {"m": np.full((721, 1440), 1000.0), "copernicus_era5_land": np.full((1801, 3600), 1000.0)}
        monkeypatch.setattr(tu, "_model_heights", self.heights.__getitem__)

    def open(self, name, cache_dir):
        var, n = name.removeprefix("m_").replace("copernicus_era5_land_", "fine:").split("_chunk_")
        blocks = [b for b in self.fetched[name].tolist() if (var, b // tu._BLOCK_ID) not in self.broken]
        return _ArchiveFile(self, int(n) * 500, var), np.array(blocks, dtype=np.int64)

    def index(self, model, variable, min_date=None):
        ranges = [tu.ChunkRange(n, n * 500 * H, (n * 500 + 499) * H, 500, "chunk") for n in range(-(-self.hours // 500))]
        return tu.ChunkIndex((self.hours - 1) * H, H, ranges, model)

    def values(self, layer, hours, lons=None, elevation=np.nan, windows=(1, 24, 2160), **kw):
        """{column: {row: value}}"""
        n = len(hours)
        layer = tu.TemporalLayer(layer, "m", "lat_asc_lon_pm180", kw.pop("agg", "avg"), list(windows), **kw)
        found: dict[str, dict[int, float]] = {}
        occ = pa.table({
            "row_idx": np.arange(n), "latitude": np.full(n, 10.0), "longitude": np.asarray(lons or [0] * n) * 0.25,
            "timestamp": np.asarray(hours) * H, "elevation": np.broadcast_to(np.asarray(elevation, dtype=float), n),
        })
        for part in tu.layer_parts(layer):
            indices, steps = tu.layer_indices(part), tu.window_steps(H, tuple(windows))
            obs = tu.locate(occ, part, H)
            units = tu.split_units(obs, max(windows))
            for need in tu.plan_files(indices, [(obs, units)], part.freezing):
                tu.fetch_file(need, "")
            out = tu.window_values(part, obs, units, tu.SeriesReader(indices, ""), steps, H, (self.hours - 1) * H)
            for column, pairs in out.items():
                for rows, vals in pairs:
                    found.setdefault(column, {}).update(zip(rows.tolist(), vals.tolist()))
        return found


class _ArchiveFile:
    def __init__(self, archive, first, var):
        self.a, self.first, self.var = archive, first, var

    def __getitem__(self, key):
        _, lo, hours = key
        series = self.a.series[self.var]
        width = 3600 if self.var.startswith("fine:") else 1440
        got = np.full((width, 500), np.nan, dtype=np.float32)
        part = np.broadcast_to(series, (width, self.a.hours))[:, self.first:self.first + 500]
        got[:, :part.shape[1]] = part
        return got[lo, hours]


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
    got = archive.values("weather_code_simple", [2900] * 3, elevation=[1000, 1500, np.nan], agg="mode", sources=sources, freezing=True)
    for w in (1, 24, 2160):
        assert got[f"weather_code_simple_mode_{w}h"] == {0: 61.0, 1: 71.0, 2: 61.0}


def test_snow_stays_as_it_is_within_100_m_of_the_grids_height(monkeypatch):
    # The model has snow at 0.5 °C. 90 m lower it still does, 200 m lower it's too
    # warm, 200 m higher it's cold enough.
    archive = _Archive(monkeypatch, {"temperature_2m": np.full(3000, 0.5), "snowfall_water_equivalent": np.ones(3000)}, 3000)
    got = archive.values(
        "snowfall_water_equivalent", [2900] * 4, elevation=[910, 800, 1200, np.nan], agg="sum", accumulated=True, freezing=True,
    )
    for w in (1, 24, 2160):
        assert got[f"snowfall_water_equivalent_sum_{w}h"] == {0: float(w), 1: 0.0, 2: float(w), 3: float(w)}


def test_vpd_between_two_elevation_steps(monkeypatch):
    sources = ["temperature_2m", "dew_point_2m"]
    archive = _Archive(monkeypatch, dict(zip(sources, (np.full(3000, 25.0), np.full(3000, 10.0)))), 3000)
    height = np.arange(700, 1400, 23.0)
    got = archive.values("vapor_pressure_deficit", [2900] * len(height), elevation=height, sources=sources, windows=(24,))
    add = (1000 - height) * 0.0065
    np.testing.assert_allclose(
        list(got["vapor_pressure_deficit_avg_24h"].values()), tu.vpd_kpa(25 + add, 10 + add), atol=2e-3,
    )


LAND = "copernicus_era5_land"
_FINE_LAT, _FINE_LON = 1000, 1800  # the same place on the finer grid


def test_the_finer_model_goes_first_where_it_has_data(monkeypatch):
    archive = _Archive(monkeypatch, {"cloud_cover": np.full(3000, 1.0), "fine:cloud_cover": np.full(3000, 2.0)}, 3000)
    index = archive.index

    def fine_starts_later(model, variable, min_date=None):
        found = index(model, variable)
        return tu.ChunkIndex(2500 * H, H, found.ranges[2:], model) if model == LAND else found

    monkeypatch.setattr(tu, "build_chunk_index", fine_starts_later)
    # At sea, before the finer model starts, too soon after it for the window, in it, after it
    archive.heights[LAND][_FINE_LAT, _FINE_LON + 40] = tu._SEA
    got = archive.values("cloud_cover", [2000, 900, 1010, 2000, 2600], lons=[16, 0, 0, 0, 0], windows=(1, 24), finer_model=LAND)
    for w in (1, 24):
        assert got[f"cloud_cover_avg_{w}h"] == {0: 1.0, 1: 1.0, 2: 1.0, 3: 2.0, 4: 1.0}


def test_snow_with_the_temperature_of_the_finer_model(monkeypatch):
    # Snow is from the coarse model. The two temperatures disagree; the finer one counts, but only
    # where the finer grid's height is more than 100 m off, and not at sea.
    archive = _Archive(monkeypatch, {
        "snowfall_water_equivalent": np.ones(3000), "precipitation": np.full(3000, 2.0), "cloud_cover": np.full(3000, 90.0),
        "temperature_2m": np.full(3000, -9.0), "fine:temperature_2m": np.repeat([[9.0], [-9.0]], [1800 + 30, 3600 - 1830], axis=0) * np.ones(3000),
    }, 3000)
    archive.heights[LAND][_FINE_LAT, 1800 + 80] = tu._SEA
    # warm fine cell, warm but close in height, cold fine cell, sea: 1000 m off its 0 m, coarse temperature
    lons, height = [0, 0, 16, 32], [1200, 1050, 1200, 1000]
    snow = archive.values(
        "snowfall_water_equivalent", [2900] * 4, lons, height, agg="sum", accumulated=True, freezing=True, finer_model=LAND, windows=(1, 24),
    )
    assert snow["snowfall_water_equivalent_sum_24h"] == {0: 0.0, 1: 24.0, 2: 24.0, 3: 24.0}
    sources = ["temperature_2m", "cloud_cover", "precipitation", "snowfall_water_equivalent"]
    code = archive.values("weather_code_simple", [2900] * 4, lons, height, agg="mode", sources=sources, freezing=True, finer_model=LAND)
    assert code["weather_code_simple_mode_2160h"] == {0: 61.0, 1: 73.0, 2: 73.0, 3: 73.0}


def test_vpd_is_never_negative():
    np.testing.assert_allclose(tu.vpd_kpa(np.array([10.0, 10.0, np.nan]), np.array([10.5, 5.0, 5.0])), [0.0, 0.355, np.nan], atol=1e-3)
    assert tu.vpd_kpa(10.0, 10.5) == 0.0


def test_snow_depth_is_zero_at_sea(monkeypatch):
    def values(layer):
        archive = _Archive(monkeypatch, {layer: np.where(np.isin(np.arange(1440), [_LON - 1, _LON + 1]), 0.5, np.nan)[:, None]}, 3000)
        archive.heights["m"][_LAT - 1:_LAT + 2, _LON] = tu._SEA
        # sea, a place on land for which the sea cell is the nearest, land, land without data
        return archive.values(layer, [1000] * 4, [0, 0, 1, 2], [np.nan, 990, 1000, 1000], windows=(24,))[f"{layer}_avg_24h"]

    assert values("snow_depth") == pytest.approx({0: 0.0, 1: 0.5, 2: 0.5, 3: np.nan}, nan_ok=True)
    assert values("soil_moisture_0_to_7cm") == pytest.approx({0: np.nan, 1: 0.5, 2: 0.5, 3: np.nan}, nan_ok=True)


def test_cell_is_the_nearest_unless_another_fits_the_height_better(monkeypatch):
    heights = np.full((721, 1440), 1000.0)
    monkeypatch.setattr(tu, "_model_heights", lambda model: heights)
    heights[401, 720], heights[400, 721], heights[399, 720] = 3000, 3100, tu._SEA

    def cell(elevation):
        lat, lon = tu._terrain_cells("m", 0.25, np.array([10.0]), np.array([0.0]), np.array([elevation]), np.array([400]), np.array([720]))
        return int(lat[0]), int(lon[0])

    assert cell(1090.0) == cell(np.nan) == (400, 720)
    # Each km counts as 30 m, so a cell 28 km away has to fit 833 m better
    assert cell(2400.0) == (400, 720)
    assert cell(2450.0) == cell(3000.0) == (401, 720)
    assert cell(3100.0) == (400, 721)
    assert cell(0.0) == (400, 720)  # the sea cell would fit, but has no land
    assert cell(9000.0) == (400, 720)  # nothing fits


def test_plan_lists_the_blocks_each_file_is_needed_for(monkeypatch):
    archive = _Archive(monkeypatch, {}, 1000)
    layer = tu.TemporalLayer("x", "m", "lat_asc_lon_pm180", "avg", [1])
    occ = pa.table({
        "row_idx": range(4), "latitude": [10.0] * 4, "longitude": [0.0, 0.25, 3.0, 0.0], "timestamp": [H, H, H, 600 * H],
    })
    obs = tu.locate(occ, layer, H)
    batches = [(obs, tu.split_units(obs, 1))]
    block = _LAT * tu._BLOCK_ID + _LON // 6
    needs = tu.plan_files({"x": archive.index("m", "x")}, batches)
    assert [(n.entry.chunk_num, n.blocks.tolist()) for n in needs] == [(0, [block, block + 2]), (1, [block])]
    assert tu.plan_files({"x": archive.index("m", "x")}, []) == []


# ---------------------------------------------------------------------------
# fetch_blocks
# ---------------------------------------------------------------------------

class _S3:
    """A bucket with one real .om file of 30 x 20 cells and 50 hours, 20 per chunk."""

    def __init__(self, tmp_path):
        self.file, self.downloaded, self.fail, self.version = tmp_path / "remote.om", 0, 0, "v1"
        self.infos, self.modified = 0, int(time.time()) - 3600
        self.put(0)

    def put(self, seed):
        self.data = np.round(np.random.default_rng(seed).normal(10, 8, (30, 20, 50)) * 20) / 20
        self.data = self.data.astype(np.float32)
        writer = omfiles.OmFileWriter(str(self.file))
        root = writer.write_array(self.data, chunks=[1, 6, 20], scale_factor=20.0, add_offset=0.0)
        writer.close(root)
        self.bytes = self.file.read_bytes()

    def info(self, url):
        self.infos += 1
        return {"ETag": self.version, "size": len(self.bytes), "Last-Modified": format_datetime(datetime.fromtimestamp(self.modified, UTC))}

    def cat_file(self, path, start, end):
        return self.bytes[start:end]

    def cat_ranges(self, paths, starts, ends, batch_size, on_error):
        out = []
        for a, b in zip(starts, ends):
            self.fail -= 1
            out.append(OSError("503") if self.fail >= 0 else self.bytes[a:b])
            self.downloaded += b - a
        return out


@pytest.fixture
def s3(monkeypatch, tmp_path):
    bucket = _S3(tmp_path)
    monkeypatch.setattr(tu, "_bucket", lambda: bucket)
    monkeypatch.setattr(tu, "_MERGE_GAP", 0)
    monkeypatch.setattr(tu, "_FILE_END", 150)
    monkeypatch.setattr(tu, "WEATHER_JOB_DIR", tmp_path / "job")
    return bucket


def _block(lat, block):
    return lat * tu._BLOCK_ID + block


def _check(s3, cache, blocks):
    reader, kept = tu.open_blocks("f", str(cache))
    assert kept.tolist() == sorted(blocks)
    for b in blocks:
        lat, block = divmod(b, tu._BLOCK_ID)
        lons = slice(block * 6, min(block * 6 + 6, 20))
        np.testing.assert_array_equal(np.asarray(reader[lat, lons, 0:50]), s3.data[lat, lons])


def test_only_the_blocks_asked_for_are_downloaded(s3, tmp_path):
    blocks = [_block(0, 0), _block(4, 1), _block(4, 2), _block(29, 3)]  # first and last of the file, the last one narrower
    size = tu.fetch_blocks("f", "p", np.array(blocks), str(tmp_path))
    assert 0 < size <= s3.downloaded < len(s3.bytes) / 10
    _check(s3, tmp_path, blocks)
    assert tu.fetch_blocks("f", "p", np.array(blocks[:2]), str(tmp_path)) == 0
    more = [_block(12, 0), _block(12, 3)]
    tu.fetch_blocks("f", "p", np.array([*more, blocks[0]]), str(tmp_path))
    _check(s3, tmp_path, [*blocks, *more])


@pytest.mark.parametrize("file_end", [130, 1 << 20])  # with none, and with all of the offset table
def test_offsets_are_found_wherever_they_are(s3, tmp_path, monkeypatch, file_end):
    monkeypatch.setattr(tu, "_FILE_END", file_end)
    blocks = [_block(0, 0), _block(7, 2), _block(29, 3)]
    tu.fetch_blocks("f", "p", np.array(blocks), str(tmp_path))
    _check(s3, tmp_path, blocks)


def _weather_job_file(s3, tmp_path, age=0):
    (tmp_path / "job").mkdir()
    whole = tmp_path / "job" / "f.om"
    whole.write_bytes(s3.bytes)
    os.utime(whole, (s3.modified - age,) * 2)
    return whole


def test_a_whole_file_of_the_weather_job_is_used_instead(s3, tmp_path):
    whole = _weather_job_file(s3, tmp_path)
    assert tu.fetch_blocks("f", "p", np.array([_block(1, 0)]), str(tmp_path)) == 0
    assert s3.downloaded == 0
    whole.unlink()  # the job may remove it at any time
    _check(s3, tmp_path, [_block(lat, b) for lat in range(30) for b in range(4)])
    assert tu.fetch_blocks("f", "p", np.array([_block(9, 1)]), str(tmp_path)) == 0


def test_an_outdated_file_of_the_weather_job_is_not_used(s3, tmp_path):
    whole = _weather_job_file(s3, tmp_path, age=1)
    before = whole.read_bytes()
    assert tu.fetch_blocks("f", "p", np.array([_block(1, 0)]), str(tmp_path)) > 0
    _check(s3, tmp_path, [_block(1, 0)])
    assert whole.read_bytes() == before


def test_the_weather_jobs_file_is_never_written_to(s3, tmp_path):
    whole = _weather_job_file(s3, tmp_path)
    before = whole.read_bytes()
    tu.fetch_blocks("f", "p", np.array([_block(1, 0)]), str(tmp_path))
    s3.version = "v2"
    s3.put(1)
    tu.fetch_blocks("f", "p", np.array([_block(1, 0)]), str(tmp_path))
    assert whole.read_bytes() == before
    tu.drop_blocks(str(tmp_path), "f", {"x"})
    assert whole.exists()


def test_failed_ranges_are_asked_for_again_and_never_left_out(s3, tmp_path):
    s3.fail = 3
    tu.fetch_blocks("f", "p", np.array([_block(1, 0), _block(9, 1), _block(20, 2)]), str(tmp_path))
    _check(s3, tmp_path, [_block(1, 0), _block(9, 1), _block(20, 2)])
    s3.fail = 10_000
    with pytest.raises(RuntimeError, match="byte ranges failed"):
        tu.fetch_blocks("f", "p", np.array([_block(2, 0)]), str(tmp_path))
    _check(s3, tmp_path, [_block(1, 0), _block(9, 1), _block(20, 2)])


def test_a_newer_version_replaces_the_copy(s3, tmp_path):
    tu.fetch_blocks("f", "p", np.array([_block(1, 0)]), str(tmp_path))
    s3.version = "v2"
    s3.put(1)
    tu.fetch_blocks("f", "p", np.array([_block(3, 1)]), str(tmp_path))
    _check(s3, tmp_path, [_block(1, 0), _block(3, 1)])


def test_a_file_replaced_while_it_is_read_is_read_again(s3, tmp_path):
    get = s3.cat_ranges

    def replaced(*args, **kw):
        out = get(*args, **kw)
        if s3.version == "v1":
            s3.version = "v2"
            s3.put(1)
        return out

    s3.cat_ranges = replaced
    tu.fetch_blocks("f", "p", np.array([_block(1, 0)]), str(tmp_path))
    _check(s3, tmp_path, [_block(1, 0)])


def test_an_old_file_is_not_checked_for_changes_again(s3, tmp_path):
    s3.modified -= tu._FINAL_FILE_AGE_S
    blocks = np.array([_block(1, 0), _block(3, 1)])
    tu.fetch_blocks("f", "p", blocks, str(tmp_path))
    tu.fetch_blocks("f", "p", blocks[1:], str(tmp_path))
    assert s3.infos == 1
    _check(s3, tmp_path, blocks.tolist())


@pytest.mark.parametrize("limit", [{"_WRITE_BYTES": 1}, {"_WRITE_REQUESTS": 2}])
def test_blocks_written_in_batches(s3, tmp_path, monkeypatch, limit):
    for name, value in limit.items():
        monkeypatch.setattr(tu, name, value)
    blocks = [_block(lat, 1) for lat in range(0, 30, 3)]
    tu.fetch_blocks("f", "p", np.array(blocks), str(tmp_path))
    _check(s3, tmp_path, blocks)


def test_a_block_that_was_not_fetched_is_refused(s3, tmp_path):
    entry = tu.ChunkRange(0, 0.0, 49 * H, 50, "chunk")
    index = {"x": tu.ChunkIndex(49 * H, H, [entry], "m")}
    tu.fetch_file(tu.FileNeed("x", entry, np.array([_block(5, 1)]), "m"), str(tmp_path))
    reader = tu.SeriesReader(index, str(tmp_path))
    np.testing.assert_array_equal(reader.read("x", 5, np.array([7, 9]), 10, 45), s3.data[5][[7, 9], 10:46])
    with pytest.raises(tu.CellUnavailableError):
        reader.read("x", 5, np.array([1]), 10, 45)


def test_drop_blocks_only_drops_the_named_variables(s3, tmp_path):
    for name in ("m_a_year_2019", "m_a_chunk_3", "m_ab_year_2019"):
        tu.fetch_blocks(name, "p", np.array([_block(1, 0)]), str(tmp_path))
    assert tu.drop_blocks(str(tmp_path), "m", {"a"}) > 0
    assert {f.stem for f in tu.blocks_dir(str(tmp_path)).iterdir()} == {"m_ab_year_2019"}
