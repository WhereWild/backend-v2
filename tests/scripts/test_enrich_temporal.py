# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for scripts/enrich_temporal.py — script-level logic only."""
from __future__ import annotations

import builtins
import threading
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import scripts.enrich_temporal as et
from util.temporal import ChunkIndex, ChunkRange, FileNeed, TemporalLayer, layer_parts, load_temporal_layers


def _layers() -> list[TemporalLayer]:
    return [
        TemporalLayer(id="temperature_2m", model="copernicus_era5", grid_mode="lat_asc_lon_pm180", agg="avg", windows=[24]),
        TemporalLayer(id="precipitation", model="copernicus_era5", grid_mode="lat_asc_lon_pm180", agg="sum", windows=[24]),
        TemporalLayer(id="snow_depth", model="copernicus_era5", grid_mode="lat_asc_lon_pm180", agg="avg", windows=[1]),
        TemporalLayer(id="vapor_pressure_deficit", model="copernicus_era5", grid_mode="lat_asc_lon_pm180", agg="avg", windows=[24], derived=True),
        TemporalLayer(id="weather_code_simple", model="copernicus_era5", grid_mode="lat_asc_lon_pm180", agg="snapshot", windows=[1], derived=True),
    ]


class TestFilterLayers:
    def test_none_returns_all(self) -> None:
        layers = _layers()
        assert et._filter_layers(layers, None) == layers

    def test_single_temporal_id(self) -> None:
        result = et._filter_layers(_layers(), ["precipitation"])
        assert len(result) == 1
        assert result[0].id == "precipitation"

    def test_multiple_temporal_ids(self) -> None:
        result = et._filter_layers(_layers(), ["precipitation", "snow_depth"])
        ids = {layer.id for layer in result}
        assert ids == {"precipitation", "snow_depth"}

    def test_no_temporal_ids_returns_all(self) -> None:
        # All ids are spatial → treat as "do all temporal"
        layers = _layers()
        result = et._filter_layers(layers, ["bio1", "bio12", "gsl"])
        assert result == layers

    def test_mixed_ids_returns_only_temporal_matches(self) -> None:
        result = et._filter_layers(_layers(), ["bio1", "precipitation"])
        assert len(result) == 1
        assert result[0].id == "precipitation"

    def test_derived_var_included_when_requested(self) -> None:
        result = et._filter_layers(_layers(), ["vapor_pressure_deficit"])
        assert len(result) == 1
        assert result[0].derived is True

    def test_empty_list_returns_all(self) -> None:
        layers = _layers()
        assert et._filter_layers(layers, []) == layers

    def test_order_preserved(self) -> None:
        result = et._filter_layers(_layers(), ["snow_depth", "temperature_2m"])
        assert [layer.id for layer in result] == ["temperature_2m", "snow_depth"]


class TestVarsToEnrichParsing:
    def test_module_level_parsing_none_when_empty(self) -> None:
        # VARS_TO_ENRICH should be None when env var was not set (empty string)
        # This relies on the module being imported without the env var set
        assert et.VARS_TO_ENRICH is None or isinstance(et.VARS_TO_ENRICH, list)


# ---------------------------------------------------------------------------
# _rss_mb
# ---------------------------------------------------------------------------

class TestRssMb:
    def test_returns_float_or_none(self) -> None:
        result = et._rss_mb()
        assert result is None or isinstance(result, float)

    def test_positive_when_present(self) -> None:
        result = et._rss_mb()
        if result is not None:
            assert result > 0

    def test_returns_none_on_open_exception(self, monkeypatch) -> None:
        _orig = builtins.open
        def _raise(path, *a, **kw):
            if "/proc/self/status" in str(path):
                raise OSError("permission denied")
            return _orig(path, *a, **kw)
        monkeypatch.setattr(builtins, "open", _raise)
        assert et._rss_mb() is None

    def test_returns_none_when_no_vmrss_line(self, monkeypatch) -> None:
        _orig = builtins.open
        class _NoVmRSSFile:
            def __enter__(self): return self
            def __exit__(self, *a): pass
            def __iter__(self): return iter(["Name:\tpython3\n", "Pid:\t1\n"])
        def _fake(path, *a, **kw):
            if "/proc/self/status" in str(path):
                return _NoVmRSSFile()
            return _orig(path, *a, **kw)
        monkeypatch.setattr(builtins, "open", _fake)
        assert et._rss_mb() is None


# ---------------------------------------------------------------------------
# _cleanup_cache
# ---------------------------------------------------------------------------

class TestCleanupCache:
    def test_deletes_files(self, tmp_path: Path) -> None:
        f1 = tmp_path / "a.om"
        f2 = tmp_path / "sub" / "b.om"
        f2.parent.mkdir()
        f1.write_bytes(b"x")
        f2.write_bytes(b"y")
        et._cleanup_cache(str(tmp_path))
        assert not f1.exists()
        assert not f2.exists()

    def test_nonexistent_dir_ok(self, tmp_path: Path) -> None:
        et._cleanup_cache(str(tmp_path / "nonexistent"))  # no error

    def test_exception_in_unlink_swallowed(self, tmp_path: Path, monkeypatch) -> None:
        f = tmp_path / "locked.om"
        f.write_bytes(b"data")

        def _raise(self, *args, **kwargs):  # noqa: ANN001
            raise PermissionError("locked")

        monkeypatch.setattr(Path, "unlink", _raise)
        et._cleanup_cache(str(tmp_path))  # must not raise


# ---------------------------------------------------------------------------
# _run_layer
# ---------------------------------------------------------------------------

def _make_layer(layer_id: str = "precipitation") -> TemporalLayer:
    return TemporalLayer(
        id=layer_id, model="copernicus_era5",
        grid_mode="lat_asc_lon_pm180", agg="sum", windows=[24],
    )


class _MockCfg:
    taxonomy_roots = (1,)
    data_root = "/data"
    occurrence_parquet_filename = "occurrence.parquet"
    temporal_min_date = "2000-01-01"
    temporal_cache_dir = "/tmp/test_cache"


def _hours_index(*files: tuple[int, int]) -> ChunkIndex:
    """Weather files that hold these hours (first, last)."""
    ranges = [ChunkRange(n, a * 3600.0, b * 3600.0, b - a + 1, "chunk") for n, (a, b) in enumerate(files, 10)]
    return ChunkIndex(latest_end_time=1e12, resolution=3600.0, ranges=ranges)


def _index_file(tmp_path: Path, hours: list[int], cells: list[int] | None = None) -> Path:
    n = len(hours)
    path = tmp_path / "occ_index.parquet"
    pq.write_table(pa.table({
        "row_idx": pa.array(range(n), type=pa.int64()), "latitude": [10.0] * n,
        "longitude": [c * 1.5 for c in cells or [0] * n], "timestamp": [h * 3600.0 for h in hours], "elevation": [float("nan")] * n,
    }), path)
    return path


@pytest.fixture
def layer_run(monkeypatch):
    """_run_layer on two made-up weather files, in this process."""
    et._plans.clear()
    monkeypatch.setattr(et, "_WORKERS", 1)
    monkeypatch.setattr(et, "_free_gb", lambda _: 1e6)
    monkeypatch.setattr("util.temporal.build_chunk_index", lambda *a, **kw: _hours_index((0, 99), (100, 199)))
    fetched, staged = [], []
    monkeypatch.setattr(et, "fetch_file", lambda need, *a: fetched.append(need) or 0)
    monkeypatch.setattr("util.temporal.SeriesReader.read", lambda self, var, lat, lons, first, last: np.ones((len(lons), last - first + 1)))
    monkeypatch.setattr(et, "stage_updates", staged.append)
    yield fetched, staged
    et._plans.clear()


class TestRunLayer:
    def test_skips_when_the_plan_fails(self, monkeypatch, tmp_path: Path, layer_run, capsys) -> None:
        monkeypatch.setattr(et, "layer_indices", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no S3")))
        et._run_layer(_make_layer(), _index_file(tmp_path, [5]), _MockCfg())
        assert "[skip]" in capsys.readouterr().out
        assert layer_run == ([], [])

    def test_skips_when_no_file_covers_the_observations(self, tmp_path: Path, layer_run, capsys) -> None:
        et._run_layer(_make_layer(), _index_file(tmp_path, [5000]), _MockCfg())
        assert "[skip]" in capsys.readouterr().out

    def test_every_observation_gets_its_value(self, monkeypatch, tmp_path: Path, layer_run, capsys) -> None:
        fetched, staged = layer_run
        monkeypatch.setattr(et, "_BATCH_ROWS", 40)
        monkeypatch.setattr(et, "_PIECE_ROWS", 7)
        rng = np.random.default_rng(0)
        hours, cells = np.sort(rng.integers(30, 199, 100)).tolist(), rng.integers(0, 9, 100).tolist()
        et._run_layer(_make_layer(), _index_file(tmp_path, hours, cells), _MockCfg())
        assert [need.entry.chunk_num for need in fetched] == [10, 11]
        assert len(staged) == 3
        pairs = [pair for update in staged for pair in update["/data/taxonomy/occurrence.parquet"]["precipitation_sum_24h"]]
        assert sorted(np.concatenate([rows for rows, _ in pairs]).tolist()) == list(range(100))
        assert {v for _, values in pairs for v in values.tolist()} == {24.0}
        assert "[done]" in capsys.readouterr().out

    def test_an_error_while_computing_ends_the_run(self, monkeypatch, tmp_path: Path, layer_run) -> None:
        def _raise(*a, **kw):
            raise RuntimeError("compute failed")

        monkeypatch.setattr(et, "run_worker", _raise)
        with pytest.raises(RuntimeError, match="compute failed"):
            et._run_layer(_make_layer(), _index_file(tmp_path, [50]), _MockCfg())

    def test_the_plan_is_made_once(self, monkeypatch, tmp_path: Path, layer_run) -> None:
        path = _index_file(tmp_path, [50])
        plan = et._plan_layer(_make_layer(), path, _MockCfg())
        assert et._plan_layer(_make_layer(), path, _MockCfg()) is plan


# ---------------------------------------------------------------------------
# main()
# ---------------------------------------------------------------------------

def _make_occ_table(n: int = 1) -> pa.Table:
    return pa.table({
        "taxon_path": pa.array(["/data/occ.parquet"] * n),
        "row_idx": pa.array(list(range(n)), type=pa.int64()),
        "latitude": pa.array([52.52] * n, type=pa.float64()),
        "longitude": pa.array([13.40] * n, type=pa.float64()),
        "timestamp": pa.array([1_000_000.0] * n, type=pa.float64()),
    })


def _all_layers() -> list[TemporalLayer]:
    return [
        TemporalLayer(id="precipitation", model="copernicus_era5",
                      grid_mode="lat_asc_lon_pm180", agg="sum", windows=[24]),
        TemporalLayer(id="vapor_pressure_deficit", model="copernicus_era5",
                      grid_mode="lat_asc_lon_pm180", agg="avg", windows=[24],
                      sources=["temperature_2m", "dew_point_2m"]),
        TemporalLayer(id="weather_code_simple", model="copernicus_era5",
                      grid_mode="lat_asc_lon_pm180", agg="mode", windows=[1, 24],
                      sources=["cloud_cover", "precipitation", "snowfall_water_equivalent"]),
    ]


class TestMain:
    def _patch_base(self, monkeypatch, tmp_path: Path, occ_table: pa.Table) -> None:
        class _Cfg:
            taxonomy_roots = (1,)
            data_root = str(tmp_path)
            occurrence_parquet_filename = "occurrence.parquet"
            temporal_min_date = "2000-01-01"
            temporal_cache_dir = str(tmp_path / "cache")

        monkeypatch.setattr("scripts.enrich_temporal.load_config", lambda _: _Cfg())
        monkeypatch.setattr("scripts.enrich_temporal.load_temporal_layers", lambda _: _all_layers())
        monkeypatch.setattr(
            "scripts.enrich_temporal.build_per_layer_occ_indices",
            lambda *a, layers=(), **kw: {lyr.id: occ_table.num_rows for lyr in layers},
        )
        monkeypatch.setattr("scripts.enrich_temporal.VARS_TO_ENRICH", None)
        monkeypatch.setattr("scripts.enrich_temporal._start_prefetcher", lambda *a, **kw: None)

    def test_no_observations_exits_early(self, monkeypatch, tmp_path: Path, capsys) -> None:
        empty = _make_occ_table(0)
        self._patch_base(monkeypatch, tmp_path, empty)
        run_layer_calls: list[str] = []
        monkeypatch.setattr("scripts.enrich_temporal._run_layer",
                            lambda *a, **kw: run_layer_calls.append(a[0].id) or {})
        et.main()
        assert run_layer_calls == []
        assert "[done] no observations" in capsys.readouterr().out

    def test_full_run_calls_run_layer_for_all(self, monkeypatch, tmp_path: Path) -> None:
        self._patch_base(monkeypatch, tmp_path, _make_occ_table())
        run_layer_calls: list[str] = []
        monkeypatch.setattr("scripts.enrich_temporal._run_layer",
                            lambda *a, **kw: run_layer_calls.append(a[0].id) or {})
        et.main()
        assert "precipitation" in run_layer_calls
        assert "weather_code_simple" in run_layer_calls
        assert "vapor_pressure_deficit" in run_layer_calls

    def test_interrupt_skips_cleanup(self, monkeypatch, tmp_path: Path) -> None:
        monkeypatch.setattr(et, "CLEAR_CACHE", True)
        self._patch_base(monkeypatch, tmp_path, _make_occ_table())
        cleaned: list[str] = []
        monkeypatch.setattr("scripts.enrich_temporal._cleanup_cache", lambda d: cleaned.append(d))

        def _interrupt(*a, **kw):
            raise KeyboardInterrupt

        monkeypatch.setattr("scripts.enrich_temporal._run_layer", _interrupt)
        with pytest.raises(KeyboardInterrupt):
            et.main()
        assert cleaned == []

    def test_an_interrupted_run_is_picked_up_by_the_next(self, monkeypatch, tmp_path: Path) -> None:
        self._patch_base(monkeypatch, tmp_path, _make_occ_table())
        occ = tmp_path / "taxonomy" / "occurrence.parquet"
        occ.parent.mkdir()
        pq.write_table(pa.table({"catalogNumber": ["a", "b"]}), occ)

        def _run(layer, *a):
            if layer.id == "vapor_pressure_deficit":
                raise KeyboardInterrupt
            et.stage_updates({str(occ): {layer.id: [(np.array([1]), np.array([2.0]))]}})

        monkeypatch.setattr("scripts.enrich_temporal._run_layer", _run)
        with pytest.raises(KeyboardInterrupt):
            et.main()
        assert pq.read_schema(occ).names == ["catalogNumber"]

        columns_at_scan = []
        monkeypatch.setattr("scripts.enrich_temporal.build_per_layer_occ_indices",
                            lambda *a, **kw: columns_at_scan.extend(pq.read_schema(occ).names) or {})
        et.main()
        assert columns_at_scan == ["catalogNumber", "precipitation"]
        assert pq.read_table(occ)["precipitation"].to_pylist() == [None, 2.0]

    def test_clear_cache_true_calls_cleanup(self, monkeypatch, tmp_path: Path) -> None:
        monkeypatch.setattr(et, "CLEAR_CACHE", True)
        self._patch_base(monkeypatch, tmp_path, _make_occ_table(0))
        cleaned: list[str] = []
        monkeypatch.setattr("scripts.enrich_temporal._cleanup_cache", lambda d: cleaned.append(d))
        et.main()
        assert len(cleaned) == 1

    def test_clear_cache_false_preserves_cache(self, monkeypatch, tmp_path: Path, capsys) -> None:
        monkeypatch.setattr(et, "CLEAR_CACHE", False)
        self._patch_base(monkeypatch, tmp_path, _make_occ_table(0))
        cleaned: list[str] = []
        monkeypatch.setattr("scripts.enrich_temporal._cleanup_cache", lambda d: cleaned.append(d))
        et.main()
        assert cleaned == []
        assert "preserved" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Background prefetch
# ---------------------------------------------------------------------------

def _catalog_layers():
    return load_temporal_layers(et.CATALOG_PATH)


def _index_of(model, variable, **kw):
    return ChunkIndex(latest_end_time=1e12, resolution=3600.0, ranges=[], model=model)


def _one_file_plan(*a, **kw):
    entry = ChunkRange(chunk_num=10, start=0.0, end=1.0, time_len=1, source="chunk")
    return et._Plan({}, {}, [FileNeed("precipitation", entry, np.array([1]), "copernicus_era5")])


def _empty_plan(*a, **kw):
    return et._Plan({}, {}, [])


class TestStartPrefetcher:
    def test_downloads_planned_chunks(self, monkeypatch, tmp_path: Path) -> None:
        idx = tmp_path / "occ_index_precipitation.parquet"
        idx.write_bytes(b"x")
        layer = _make_layer()
        monkeypatch.setattr(et, "_plan_layer", _one_file_plan)
        got: list = []
        monkeypatch.setattr(et, "fetch_file", lambda need, d: got.append((need.entry.chunk_num, need.model, need.variable)))
        monkeypatch.setattr(et, "_free_gb", lambda _: 1e6)
        t = et._start_prefetcher([layer], {"precipitation": idx}, {"precipitation": 5},
                                 _MockCfg(), threading.Event())
        t.join(timeout=5)
        assert got == [(10, "copernicus_era5", "precipitation")]

    def test_skips_layer_without_index_file(self, monkeypatch, tmp_path: Path) -> None:
        called = threading.Event()
        monkeypatch.setattr(et, "_plan_layer", lambda *a, **kw: called.set() or _empty_plan())
        t = et._start_prefetcher([_make_layer()], {"precipitation": tmp_path / "missing.parquet"},
                                 {"precipitation": 5}, _MockCfg(), threading.Event())
        t.join(timeout=5)
        assert not called.is_set()

    def test_prefetch_stop_halts_planning(self, monkeypatch, tmp_path: Path) -> None:
        idx = tmp_path / "occ_index_precipitation.parquet"
        idx.write_bytes(b"x")
        stop_evt = threading.Event()
        stop_evt.set()
        planned = threading.Event()
        monkeypatch.setattr(et, "_plan_layer", lambda *a, **kw: planned.set() or _empty_plan())
        t = et._start_prefetcher([_make_layer()], {"precipitation": idx},
                                 {"precipitation": 5}, _MockCfg(), stop_evt)
        t.join(timeout=5)
        assert not planned.is_set()


# ---------------------------------------------------------------------------
# Disk bounds: per-layer chunk drop, gate, floors, emergency watchdog
# ---------------------------------------------------------------------------

class TestDiskBounds:
    def test_layer_files(self, monkeypatch) -> None:
        monkeypatch.setattr("util.temporal.build_chunk_index", _index_of)
        layers = {f"{lyr.id} {lyr.part}": lyr for layer in _catalog_layers() for lyr in layer_parts(layer)}
        era5, land = "copernicus_era5", "copernicus_era5_land"
        assert et._layer_files(layers["precipitation "]) == {(era5, "precipitation")}
        assert et._layer_files(layers["vapor_pressure_deficit finer"]) == {(land, "temperature_2m"), (land, "dew_point_2m")}
        # Land has no snowfall, only the temperature to go with it
        snow = "snowfall_water_equivalent"
        assert et._layer_files(layers[f"{snow} finer"]) == {(era5, snow), (land, "temperature_2m")}
        assert et._layer_files(layers[f"{snow} rest"]) == {(era5, snow), (era5, "temperature_2m")}

    def test_require_free_disk_raises_below_hard_floor(self, monkeypatch, tmp_path: Path) -> None:
        monkeypatch.setattr(et, "_free_gb", lambda _: 5.0)
        with pytest.raises(RuntimeError, match="refusing to download"):
            et._require_free_disk(str(tmp_path), "x")

    def test_prefetcher_skips_finished_layer(self, monkeypatch, tmp_path: Path) -> None:
        idx = tmp_path / "occ_index_precipitation.parquet"
        idx.write_bytes(b"x")
        monkeypatch.setattr(et, "_plan_layer", _one_file_plan)
        got: list = []
        monkeypatch.setattr(et, "fetch_file", lambda *a: got.append(a))
        monkeypatch.setattr(et, "_free_gb", lambda _: 1e6)
        gate = et._LayerGate()
        gate.advance(1)  # layer 0 already done
        t = et._start_prefetcher([_make_layer()], {"precipitation": idx}, {"precipitation": 5},
                                 _MockCfg(), threading.Event(), gate)
        t.join(timeout=5)
        assert got == []

    def test_prefetcher_waits_for_gate(self, monkeypatch, tmp_path: Path) -> None:
        layers = [_make_layer("precipitation"), _make_layer("cloud_cover"), _make_layer("temperature_2m")]
        paths = {}
        for lyr in layers:
            paths[lyr.id] = tmp_path / f"{lyr.id}.parquet"
            paths[lyr.id].write_bytes(b"x")
        planned: list[str] = []
        monkeypatch.setattr(et, "_plan_layer", lambda layer, *a, **kw: planned.append(layer.id) or _empty_plan())
        stop = threading.Event()
        gate = et._LayerGate()
        t = et._start_prefetcher(layers, paths, {lyr.id: 5 for lyr in layers}, _MockCfg(), stop, gate)
        t.join(timeout=0.5)
        assert planned == ["precipitation", "cloud_cover"]  # one layer ahead only
        gate.advance(1)
        t.join(timeout=5)
        assert planned == ["precipitation", "cloud_cover", "temperature_2m"]

    def test_watchdog_clears_cache_and_interrupts(self, monkeypatch, tmp_path: Path) -> None:
        for folder in ("chunks", "blocks"):
            (tmp_path / folder).mkdir()
            (tmp_path / folder / "copernicus_era5_precipitation_chunk_7.om").write_bytes(b"x")
        monkeypatch.setattr(et, "_EMERGENCY_USED_PCT", 0.0)
        interrupted = threading.Event()
        monkeypatch.setattr(et._thread, "interrupt_main", interrupted.set)
        stop, tripped = threading.Event(), threading.Event()
        t = et._start_disk_watchdog(str(tmp_path), stop, tripped, interval_s=0.01)
        assert interrupted.wait(5)
        stop.set()
        t.join(timeout=5)
        assert tripped.is_set()
        assert not [p for p in tmp_path.rglob("*") if p.is_file()]

    def test_watchdog_quiet_below_threshold(self, monkeypatch, tmp_path: Path) -> None:
        monkeypatch.setattr(et, "_EMERGENCY_USED_PCT", 101.0)
        stop, tripped = threading.Event(), threading.Event()
        t = et._start_disk_watchdog(str(tmp_path), stop, tripped, interval_s=0.01)
        t.join(timeout=0.2)
        stop.set()
        t.join(timeout=5)
        assert not tripped.is_set()


class TestMainDiskBounds(TestMain):
    def test_drops_a_variable_after_its_last_layer(self, monkeypatch, tmp_path: Path) -> None:
        monkeypatch.setattr(et, "CLEAR_CACHE", False)
        self._patch_base(monkeypatch, tmp_path, _make_occ_table())
        monkeypatch.setattr("util.temporal.build_chunk_index", _index_of)
        monkeypatch.setattr("scripts.enrich_temporal.load_temporal_layers", lambda _: _catalog_layers())
        monkeypatch.setattr(
            "scripts.enrich_temporal.build_per_layer_occ_indices", lambda *a, layers, **kw: {lyr.id: 1 for lyr in layers},
        )
        events: list = []
        monkeypatch.setattr("scripts.enrich_temporal.drop_blocks", lambda d, model, v: events.append({(model, var) for var in v}) or 0)
        monkeypatch.setattr("scripts.enrich_temporal._run_layer", lambda layer, *a: events.append(layer))
        et.main()
        gone: set = set()
        for event in events:
            if isinstance(event, set):
                assert not event & gone
                gone |= event
            else:
                assert not et._layer_files(event) & gone
        layers = [part for lyr in _catalog_layers() for part in layer_parts(lyr)]
        assert [event for event in events if not isinstance(event, set)] == layers
        assert gone == set().union(*map(et._layer_files, layers))

    def test_disk_emergency_raises(self, monkeypatch, tmp_path: Path) -> None:
        self._patch_base(monkeypatch, tmp_path, _make_occ_table())

        def _fake_watchdog(cache_dir, stop, tripped, interval_s=10.0):
            tripped.set()
            return threading.Thread(target=lambda: None)

        monkeypatch.setattr("scripts.enrich_temporal._start_disk_watchdog", _fake_watchdog)

        def _interrupt(*a, **kw):
            raise KeyboardInterrupt

        monkeypatch.setattr("scripts.enrich_temporal._run_layer", _interrupt)
        with pytest.raises(et.DiskEmergencyError):
            et.main()
