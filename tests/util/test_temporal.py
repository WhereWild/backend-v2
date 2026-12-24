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
        monkeypatch.setattr(tu, "_read_model_elevation", lambda m, la, lo: np.full(len(la), 1000.0))

    def open(self, name, cache_dir):
        var, n = name.removeprefix("m_").split("_chunk_")
        blocks = [b for b in self.fetched[name].tolist() if (var, b // tu._BLOCK_ID) not in self.broken]
        return _ArchiveFile(self, int(n) * 500, var), np.array(blocks, dtype=np.int64)

    def index(self, model, variable, min_date=None):
        ranges = [tu.ChunkRange(n, n * 500 * H, (n * 500 + 499) * H, 500, "chunk") for n in range(-(-self.hours // 500))]
        return tu.ChunkIndex((self.hours - 1) * H, H, ranges)

    def values(self, layer, hours, lons=None, elevation=np.nan, windows=(1, 24, 2160), **kw):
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
        for need in tu.plan_files(indices, [(obs, units)]):
            tu.fetch_file(need, "m", "")
        out = tu.window_values(layer, obs, units, tu.SeriesReader(indices, "m", ""), steps, H, (self.hours - 1) * H)
        return {c: {r: v for rows, vals in pairs for r, v in zip(rows.tolist(), vals.tolist())} for c, pairs in out.items()}


class _ArchiveFile:
    def __init__(self, archive, first, var):
        self.a, self.first, self.var = archive, first, var

    def __getitem__(self, key):
        _, lo, hours = key
        series = self.a.series[self.var]
        got = np.full((1440, 500), np.nan, dtype=np.float32)
        part = np.broadcast_to(series, (1440, self.a.hours))[:, self.first:self.first + 500]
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
    got = archive.values("weather_code_simple", [2900] * 3, elevation=[1000, 1500, np.nan], agg="mode", sources=sources)
    for w in (1, 24, 2160):
        assert got[f"weather_code_simple_mode_{w}h"] == {0: 61.0, 1: 71.0, 2: 61.0}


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
    index = {"x": tu.ChunkIndex(49 * H, H, [entry])}
    tu.fetch_file(tu.FileNeed("x", entry, np.array([_block(5, 1)])), "m", str(tmp_path))
    reader = tu.SeriesReader(index, "m", str(tmp_path))
    np.testing.assert_array_equal(reader.read("x", 5, np.array([7, 9]), 10, 45), s3.data[5][[7, 9], 10:46])
    with pytest.raises(tu.CellUnavailableError):
        reader.read("x", 5, np.array([1]), 10, 45)


def test_drop_blocks_only_drops_the_named_variables(s3, tmp_path):
    for name in ("m_a_year_2019", "m_a_chunk_3", "m_ab_year_2019"):
        tu.fetch_blocks(name, "p", np.array([_block(1, 0)]), str(tmp_path))
    assert tu.drop_blocks(str(tmp_path), "m", {"a"}) > 0
    assert {f.stem for f in tu.blocks_dir(str(tmp_path)).iterdir()} == {"m_ab_year_2019"}
