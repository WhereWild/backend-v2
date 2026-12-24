# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rasterio
import rasterio.errors
import rasterio.transform

import scripts.enrich_tree as et
from util import gis
from util.isolation import run_isolated

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

FAKE_CATALOG_JSON = {
    "categories": [
        {
            "id": "bioclimate",
            "layers": [
                {
                    "id": "bio1",
                    "filename": "bio1.tif",
                    "value_type": "interval",
                    "scale_factor": 0.1,
                    "add_offset": -273.15,
                },
                {
                    "id": "swe",
                    "filename": "swe.tif",
                    "value_type": "ratio",
                    "scale_factor": 0.1,
                    "add_offset": 0.0,
                },
                {
                    "id": "kg2",
                    "filename": "kg2.tif",
                    "value_type": "nominal",
                    "scale_factor": None,
                    "add_offset": None,
                },
            ],
        }
    ]
}

FAKE_TAXON = {
    "taxon_key": "2923970",
    "path": "Plantae_6/Opuntia_2923970",
    "scientific_name": "Opuntia_humifusa",
    "common_name": "devil's tongue",
    "rank": "SPECIES",
}

FAKE_CATALOG = {
    "6": {
        "taxon_key": "6",
        "path": "Plantae_6",
        "scientific_name": "Plantae",
        "common_name": "Plants",
        "rank": "KINGDOM",
    },
    "2923970": {**FAKE_TAXON},
    "9999": {
        "taxon_key": "9999",
        "path": "Fungi_9999",
        "scientific_name": "Fungi",
        "common_name": "Fungi",
        "rank": "SPECIES",
    },
}


def _make_occurrences_parquet(path: Path, rows: dict | None = None) -> None:
    """Write a minimal consolidated occurrences.parquet for worklist tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "decimalLatitude":  [40.0, 41.0],
        "decimalLongitude": [-105.0, -106.0],
        "catalogNumber":    ["obs1", "obs2"],
        "hilbertIdx":       pa.array([1000, 1001], type=pa.int32()),
        "taxon_key":        ["2923970", "2923970"],
    }
    if rows:
        data.update(rows)
    pq.write_table(pa.table(data), path)


def _write_raster(path: Path, values: list[float], nodata: float | None = None, dtype: str = "float32") -> Path:
    """A 1°-pixel world raster holding values[0] at (40, -105) and values[1]
    at (41, -106), the points _make_worklist uses; 1 everywhere else."""
    data = np.ones((180, 360), dtype=dtype)
    for (lat, lon), value in zip([(40.0, -105.0), (41.0, -106.0)], values):
        data[int(90 - lat), int(lon + 180)] = value
    with rasterio.open(
        path, "w", driver="GTiff", height=180, width=360, count=1, dtype=dtype, crs="EPSG:4326",
        transform=rasterio.transform.from_origin(-180, 90, 1, 1), nodata=nodata,
        tiled=True, blockxsize=16, blockysize=16,
    ) as ds:
        ds.write(data, 1)
    return path


def _make_worklist(missing_layers: list[str], hilbert_vals: list[int] | None = None) -> pa.Table:
    n = 2
    if hilbert_vals is None:
        hilbert_vals = [1000, 1001]
    return pa.table({
        "row_idx":          pa.array([0, 1],           type=pa.int64()),
        "hilbertIdx":       pa.array(hilbert_vals,     type=pa.int32()),
        "decimalLatitude":  pa.array([40.0, 41.0],     type=pa.float64()),
        "decimalLongitude": pa.array([-105.0, -106.0], type=pa.float64()),
        "missingLayers":    pa.array([missing_layers] * n, type=pa.list_(pa.string())),
    })


# ---------------------------------------------------------------------------
# _load_layers
# ---------------------------------------------------------------------------

def test_load_layers_returns_all(tmp_path):
    cat_path = tmp_path / "catalog.json"
    cat_path.write_text(json.dumps(FAKE_CATALOG_JSON))
    with patch.object(et, "CATALOG_PATH", cat_path):
        layers = et._load_layers()
    assert len(layers) == 3
    assert layers[0]["id"] == "bio1"
    assert layers[2]["id"] == "kg2"


# ---------------------------------------------------------------------------
# _stale_gis_columns
# ---------------------------------------------------------------------------

def test_stale_gis_columns_noop():
    existing = {"decimalLatitude", "catalogNumber", "taxon_key", "bio1"}
    assert et._stale_gis_columns(["bio1"], existing) == []


def test_stale_gis_columns_removes_unknown():
    existing = {"decimalLatitude", "catalogNumber", "taxon_key", "bio1", "old_layer"}
    assert et._stale_gis_columns(["bio1"], existing) == ["old_layer"]


def test_stale_gis_columns_keeps_temporal_prefixed():
    existing = {"decimalLatitude", "catalogNumber", "taxon_key", "temperature_2m_avg_24h"}
    with patch.object(et, "_temporal_layer_ids", return_value=frozenset({"temperature_2m"})):
        assert et._stale_gis_columns([], existing) == []


# ---------------------------------------------------------------------------
# _write_worklist / _read_worklist
# ---------------------------------------------------------------------------

def _worklist(occ_path: Path, layer_ids: list[str], roots="6", catalog=FAKE_CATALOG, step: int = 1000) -> list[dict]:
    path = occ_path.with_name("worklist.parquet")
    with patch.object(et, "OCCURRENCES_FILE", occ_path), patch.object(et, "load_catalog", return_value=catalog):
        n = et._write_worklist(layer_ids, roots, worklist_path=path)
    tables = [et._read_worklist(path, first, step, layer_ids) for first in range(0, n, step)]
    assert [len(t) for t in tables] == [min(step, n - first) for first in range(0, n, step)]
    return [row for t in tables for row in t.to_pylist()]


def test_worklist_no_occurrences_file(tmp_path):
    assert _worklist(tmp_path / "occurrences.parquet", ["bio1"]) == []


def test_worklist_unknown_root(tmp_path):
    occ_path = tmp_path / "occurrences.parquet"
    _make_occurrences_parquet(occ_path)
    assert _worklist(occ_path, ["bio1"], "999", {}) == []


def test_worklist_is_sorted_and_keeps_file_positions(tmp_path):
    occ_path = tmp_path / "occurrences.parquet"
    _make_occurrences_parquet(occ_path, rows={"hilbertIdx": pa.array([2000, 1000], type=pa.int32())})
    rows = _worklist(occ_path, ["bio1"])
    assert [(r["row_idx"], r["hilbertIdx"], r["decimalLatitude"]) for r in rows] == [(1, 1000, 41.0), (0, 2000, 40.0)]
    assert [r["missingLayers"] for r in rows] == [["bio1"]] * 2  # bio1 absent → all missing


def test_worklist_excludes_complete_rows(tmp_path):
    occ_path = tmp_path / "occurrences.parquet"
    _make_occurrences_parquet(occ_path, rows={"bio1": [1.0, float("nan")]})  # NaN: sampled, no data there
    assert _worklist(occ_path, ["bio1"]) == []


def test_worklist_partial_nulls(tmp_path):
    occ_path = tmp_path / "occurrences.parquet"
    _make_occurrences_parquet(occ_path, rows={"bio1": [1.0, None]})
    assert [r["row_idx"] for r in _worklist(occ_path, ["bio1"])] == [1]


def test_worklist_scopes_by_taxon_key_subtree(tmp_path):
    occ_path = tmp_path / "occurrences.parquet"
    _make_occurrences_parquet(occ_path, rows={"taxon_key": ["9999", "2923970"]})  # the first is under Fungi_9999
    assert [r["row_idx"] for r in _worklist(occ_path, ["bio1"])] == [1]


@pytest.mark.parametrize("step", [1, 90, 256, 1000])
def test_worklist_of_many_layers_and_rows(tmp_path, monkeypatch, step):
    """More layers than fit in one column of bits, read across row groups."""
    monkeypatch.setattr(et, "_WORKLIST_ROW_GROUP", 100)
    n, layers = 700, [f"v{i}" for i in range(130)]
    rng = np.random.default_rng(0)
    null = rng.random((n, len(layers))) < rng.choice([0.0, 0.02, 1.0], n)[:, None]
    present = [i for i in range(len(layers)) if i != 125]  # v125 has no column yet
    occ_path = tmp_path / "occurrences.parquet"
    pq.write_table(pa.table({
        "decimalLatitude": np.zeros(n), "decimalLongitude": np.zeros(n), "catalogNumber": [str(i) for i in range(n)],
        "hilbertIdx": rng.permutation(n), "taxon_key": ["2923970"] * n,
        **{layers[i]: pa.array(np.ones(n), mask=null[:, i]) for i in present},
    }), occ_path)
    null[:, 125] = True
    got = {r["row_idx"]: r["missingLayers"] for r in _worklist(occ_path, layers, step=step)}
    assert got == {i: [layers[j] for j in np.flatnonzero(null[i])] for i in range(n)}
    complete = [lid for lid in layers if lid != "v125"]
    got = {r["row_idx"]: r["missingLayers"] for r in _worklist(occ_path, complete, step=step)}
    assert got == {i: missing for i in range(n) if (missing := [layers[j] for j in np.flatnonzero(null[i]) if j != 125])}


def test_sample_batches_raises_on_unknown_root(tmp_path, monkeypatch):
    """An unknown root would otherwise yield an empty worklist and enrich nothing."""
    monkeypatch.setattr(et.CONFIG, "taxonomy_roots", ("6", "P"))
    with patch.object(et, "load_catalog", return_value=FAKE_CATALOG), \
         patch.object(et, "_write_worklist") as write_worklist, \
         pytest.raises(RuntimeError, match=r"\['P'\]"):
        et._sample_batches([{"id": "bio1"}], tmp_path / "occurrences.parquet", tmp_path)
    write_worklist.assert_not_called()


def test_sample_batches_one_isolated_run_per_batch(tmp_path, monkeypatch):
    """Every ROW_LIMIT rows are sampled in its own process, then the worklist is removed."""
    occ_path = tmp_path / "occurrences.parquet"
    _make_occurrences_parquet(occ_path)  # 2 rows
    monkeypatch.setattr(et.CONFIG, "taxonomy_roots", ("6",))
    monkeypatch.setattr(et, "ROW_LIMIT", 1)
    runs = []

    def _direct(target, *args):
        runs.append(args[1])
        target(*args)
        return 1.0

    seen = []
    with patch.object(et, "OCCURRENCES_FILE", occ_path), \
         patch.object(et, "load_catalog", return_value=FAKE_CATALOG), \
         patch.object(et, "run_isolated", side_effect=_direct), \
         patch.object(et, "_process_batch", side_effect=lambda b, layers: seen.append(b.num_rows)):
        et._sample_batches([{"id": "bio1"}], occ_path, tmp_path / "staging")
        assert not et._worklist_path().exists()
    assert runs == [0, 1]
    assert seen == [1, 1]


def test_scope_taxon_keys_unknown_root(tmp_path):
    with patch.object(et, "load_catalog", return_value=FAKE_CATALOG):
        assert et._scope_taxon_keys("999") is None


def test_scope_taxon_keys_includes_self_and_descendants(tmp_path):
    with patch.object(et, "load_catalog", return_value=FAKE_CATALOG):
        keys = set(et._scope_taxon_keys("6"))
    assert keys == {"6", "2923970"}  # Plantae_6 itself + its descendant, not Fungi_9999


def test_scope_taxon_keys_unions_two_roots(tmp_path):
    with patch.object(et, "load_catalog", return_value=FAKE_CATALOG):
        keys = set(et._scope_taxon_keys(("6", "9999")))
    assert keys == {"6", "2923970", "9999"}


def test_scope_taxon_keys_all_roots_unknown_returns_none(tmp_path):
    with patch.object(et, "load_catalog", return_value=FAKE_CATALOG):
        assert et._scope_taxon_keys(("111", "222")) is None


def test_scope_taxon_keys_partial_unknown_root_returns_found_subset(tmp_path):
    with patch.object(et, "load_catalog", return_value=FAKE_CATALOG):
        keys = set(et._scope_taxon_keys(("6", "999")))
    assert keys == {"6", "2923970"}


# ---------------------------------------------------------------------------
# util.gis.sample_raster
# ---------------------------------------------------------------------------

def test_sample_raster_empty():
    result = gis.sample_raster(Path("x.tif"), "bio1", np.array([]), np.array([]), 1.0, 0.0)
    assert len(result) == 0


def test_sample_raster_applies_scale_offset(tmp_path):
    path = _write_raster(tmp_path / "bio1.tif", [2731.0, 2830.0], nodata=65535.0)
    lats = np.array([40.0, 41.0])
    lons = np.array([-105.0, -106.0])
    result = gis.sample_raster(path, "bio1", lats, lons, 0.1, -273.15)
    assert pytest.approx(result[0], abs=0.01) == 2731.0 * 0.1 - 273.15
    assert pytest.approx(result[1], abs=0.01) == 2830.0 * 0.1 - 273.15


def test_sample_raster_nodata_becomes_nan(tmp_path):
    path = _write_raster(tmp_path / "bio1.tif", [65535.0], nodata=65535.0)
    lats = np.array([40.0])
    lons = np.array([-105.0])
    result = gis.sample_raster(path, "bio1", lats, lons, 0.1, -273.15)
    assert np.isnan(result).tolist() == [True]


def test_sample_raster_swe_nodata_becomes_zero(tmp_path):
    path = _write_raster(tmp_path / "swe.tif", [65535.0], nodata=65535.0)
    lats = np.array([40.0])
    lons = np.array([-105.0])
    result = gis.sample_raster(path, "swe", lats, lons, 0.1, 0.0)
    assert result == [0.0]


def test_sample_raster_no_nodata(tmp_path):
    path = _write_raster(tmp_path / "kg2.tif", [5.0], nodata=None)
    lats = np.array([40.0])
    lons = np.array([-105.0])
    result = gis.sample_raster(path, "kg2", lats, lons, 1.0, 0.0)
    assert result == [5.0]


def test_sample_raster_nominal_no_transform(tmp_path):
    path = _write_raster(tmp_path / "kg2.tif", [15.0], nodata=65535.0)
    lats = np.array([40.0])
    lons = np.array([-105.0])
    result = gis.sample_raster(path, "kg2", lats, lons, 1.0, 0.0)
    assert result == [15.0]


# ---------------------------------------------------------------------------
# _process_batch (returns a staging table)
# ---------------------------------------------------------------------------

def test_process_batch_empty():
    worklist = pa.table({
        "row_idx": pa.array([], type=pa.int64()),
        "hilbertIdx": pa.array([], type=pa.int32()),
        "decimalLatitude": pa.array([], type=pa.float64()),
        "decimalLongitude": pa.array([], type=pa.float64()),
        "missingLayers": pa.array([], type=pa.list_(pa.string())),
    })
    assert et._process_batch(worklist, []) is None


def test_process_batch_unknown_layer(capsys):
    worklist = _make_worklist(["ghost_layer"])
    layers = [{"id": "bio1", "filename": "bio1.tif", "scale_factor": 0.1, "add_offset": 0.0}]
    et._process_batch(worklist, layers)
    out = capsys.readouterr().out
    assert "unknown layer" in out


def test_process_batch_missing_file(tmp_path, capsys):
    worklist = _make_worklist(["bio1"])
    layers = [{"id": "bio1", "filename": "bio1.tif", "scale_factor": 0.1, "add_offset": 0.0}]
    with patch.object(et, "LAYERS_DIR", tmp_path / "nonexistent"):
        staging = et._process_batch(worklist, layers)
    out = capsys.readouterr().out
    assert "not found" in out
    assert staging is None  # left NULL for the next run, not stored as "no data here"


def test_process_batch_unreadable_raster_raises(tmp_path):
    (tmp_path / "bio1.tif").write_bytes(b"not a tiff")
    layers = [{"id": "bio1", "filename": "bio1.tif", "scale_factor": 0.1, "add_offset": 0.0}]
    with patch.object(et, "LAYERS_DIR", tmp_path), pytest.raises(rasterio.errors.RasterioIOError):
        et._process_batch(_make_worklist(["bio1"]), layers)


def test_process_batch_full_flow(tmp_path):
    worklist = _make_worklist(["bio1"])
    layers = [{"id": "bio1", "filename": "bio1.tif", "scale_factor": 0.1, "add_offset": -273.15}]
    layers_dir = tmp_path / "layers"
    layers_dir.mkdir()
    _write_raster(layers_dir / "bio1.tif", [2731.0, 2830.0], nodata=65535.0)
    with patch.object(et, "LAYERS_DIR", layers_dir):
        staging = et._process_batch(worklist, layers)
    assert staging is not None
    assert staging.num_rows == 2
    vals = dict(zip(staging.column("row_idx").to_pylist(), staging.column("bio1").to_pylist()))
    assert pytest.approx(vals[0], abs=0.01) == 2731.0 * 0.1 - 273.15


def test_process_batch_none_scale_offset(tmp_path):
    worklist = _make_worklist(["kg2"])
    layers = [{"id": "kg2", "filename": "kg2.tif", "scale_factor": None, "add_offset": None}]
    layers_dir = tmp_path / "layers"
    layers_dir.mkdir()
    _write_raster(layers_dir / "kg2.tif", [15.0, 3.0], nodata=65535.0)
    with patch.object(et, "LAYERS_DIR", layers_dir):
        staging = et._process_batch(worklist, layers)
    vals = dict(zip(staging.column("row_idx").to_pylist(), staging.column("kg2").to_pylist()))
    assert pytest.approx(vals[0]) == 15.0


def test_process_batch_empty_missing_layers(tmp_path):
    worklist = pa.table({
        "row_idx":          pa.array([0, 1],           type=pa.int64()),
        "hilbertIdx":       pa.array([1000, 1001],     type=pa.int32()),
        "decimalLatitude":  pa.array([40.0, 41.0],     type=pa.float64()),
        "decimalLongitude": pa.array([-105.0, -106.0], type=pa.float64()),
        "missingLayers":    pa.array([[], []],         type=pa.list_(pa.string())),
    })
    assert et._process_batch(worklist, []) is None


# ---------------------------------------------------------------------------
# _process_batch — derived elevation (slope) paths
# ---------------------------------------------------------------------------

def test_process_batch_derived_elevation_not_found(tmp_path, capsys):
    worklist = _make_worklist(["slope"])
    layers = [{"id": "slope", "filename": None, "scale_factor": None, "add_offset": None}]
    layers_dir = tmp_path / "layers"
    layers_dir.mkdir()
    with patch.object(et, "LAYERS_DIR", layers_dir), \
         patch.object(et, "DERIVED_FROM_ELEVATION", frozenset({"slope"})):
        et._process_batch(worklist, layers)
    out = capsys.readouterr().out
    assert "elevation.tif not found" in out


def test_process_batch_derived_slope_success(tmp_path):
    worklist = _make_worklist(["slope"])
    layers = [{"id": "slope", "filename": None, "scale_factor": None, "add_offset": None}]
    layers_dir = tmp_path / "layers"
    layers_dir.mkdir()
    (layers_dir / "elevation.tif").touch()

    with patch.object(et, "LAYERS_DIR", layers_dir), \
         patch.object(et, "DERIVED_FROM_ELEVATION", frozenset({"slope"})), \
         patch.object(gis, "terrain_arrays", return_value={"slope": np.array([5.5, 12.0])}):
        staging = et._process_batch(worklist, layers)
    vals = dict(zip(staging.column("row_idx").to_pylist(), staging.column("slope").to_pylist()))
    assert pytest.approx(vals[0]) == 5.5
    assert pytest.approx(vals[1]) == 12.0


def test_process_batch_derived_heat_load_success(tmp_path):
    worklist = _make_worklist(["heat_load"])
    layers = [{"id": "heat_load", "filename": None, "scale_factor": None, "add_offset": None}]
    layers_dir = tmp_path / "layers"
    layers_dir.mkdir()
    (layers_dir / "elevation.tif").touch()

    with patch.object(et, "LAYERS_DIR", layers_dir), \
         patch.object(gis, "terrain_arrays", return_value={"heat_load": np.array([0.25, 0.95])}):
        staging = et._process_batch(worklist, layers)
    vals = dict(zip(staging.column("row_idx").to_pylist(), staging.column("heat_load").to_pylist()))
    assert pytest.approx(vals[0]) == 0.25
    assert pytest.approx(vals[1]) == 0.95


def test_process_batch_combined_terrain_pass_includes_derived_terrain(tmp_path):
    ids = ["slope", "aspect", "heat_load", "convergence", "plan_curvature", "profile_curvature"]
    worklist = _make_worklist(ids)
    layers = [{"id": lid, "filename": None, "scale_factor": None, "add_offset": None} for lid in ids]
    layers_dir = tmp_path / "layers"
    layers_dir.mkdir()
    (layers_dir / "elevation.tif").touch()

    fake = {
        "slope": [10.0, 20.0], "aspect": [90.0, 180.0], "heat_load": [0.5, 0.6],
        "convergence": [-40.0, 25.0],
        "plan_curvature": [-0.003, 0.002], "profile_curvature": [0.001, -0.004],
    }
    with patch.object(et, "LAYERS_DIR", layers_dir), \
         patch.object(gis, "terrain_arrays", return_value={k: np.array(v) for k, v in fake.items()}) as mock:
        staging = et._process_batch(worklist, layers)
    assert mock.call_count == 1
    assert set(mock.call_args.args[2]) == set(ids)
    for lid in ids:
        assert staging.column(lid).to_pylist() == pytest.approx(fake[lid])


# ---------------------------------------------------------------------------
# _finalize_enrichment
# ---------------------------------------------------------------------------

def _finalize(occ_path: Path, *batches: dict) -> dict:
    staging_dir = occ_path.with_name("staging")
    for batch in batches:
        et.stage_table(occ_path, staging_dir, pa.table(batch))
    run_isolated(et._finalize_enrichment, ["bio1", "bio2"], occ_path, staging_dir)
    assert not staging_dir.exists()
    return pq.read_table(occ_path).to_pydict()


def test_finalize_enrichment_noop_when_nothing_to_do(tmp_path):
    occ_path = tmp_path / "occurrences.parquet"
    _make_occurrences_parquet(occ_path, rows={"bio1": [1.0, 2.0]})
    before = occ_path.stat().st_mtime_ns
    _finalize(occ_path)
    assert occ_path.stat().st_mtime_ns == before  # untouched, nothing staged or stale


def test_finalize_enrichment_fills_without_clobbering(tmp_path):
    occ_path = tmp_path / "occurrences.parquet"
    _make_occurrences_parquet(occ_path, rows={"bio1": [None, 5.0], "old_layer": [1.0, 2.0]})
    value = 9.9123456789012345  # keeps its 8 bytes
    out = _finalize(occ_path, {"row_idx": [1], "bio2": [2.5]}, {"row_idx": [0, 1], "bio1": [value, None]})
    assert out["bio1"] == [value, 5.0]
    assert out["bio2"] == [None, 2.5]
    assert out["catalogNumber"] == ["obs1", "obs2"]
    assert "old_layer" not in out  # no longer in the catalog


def test_finalize_enrichment_only_drops_stale_columns(tmp_path):
    occ_path = tmp_path / "occurrences.parquet"
    _make_occurrences_parquet(occ_path, rows={"old_layer": [1.0, 2.0], "bio1": [1.0, None]})
    out = _finalize(occ_path)
    assert "old_layer" not in out
    assert out["bio1"] == [1.0, None]


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

@pytest.fixture
def in_process_phases():
    """Run main()'s phases in-process — a spawned child wouldn't see the mocks.

    Also roots the run at FAKE_CATALOG's kingdom so _sample_batches' root check passes.
    """
    with patch.object(et, "run_isolated", side_effect=lambda target, *args: (target(*args), 0.0)[1]) as m, \
         patch.object(et.CONFIG, "taxonomy_roots", ("6",)), \
         patch.object(et, "load_catalog", return_value=FAKE_CATALOG):
        yield m


def test_main_runs_sampling_then_finalize_isolated(tmp_path, in_process_phases):
    cat_path = tmp_path / "catalog.json"
    cat_path.write_text(json.dumps(FAKE_CATALOG_JSON))
    staging_dir = tmp_path / "staging"
    with patch.object(et, "CATALOG_PATH", cat_path), \
         patch.object(et, "OCCURRENCES_FILE", tmp_path / "occurrences.parquet"), \
         patch.object(et, "STAGING_DIR", staging_dir):
        et.main()
    targets = [c.args[0] for c in in_process_phases.call_args_list]
    assert targets == [et._sample_batches, et._finalize_enrichment]
    assert in_process_phases.call_args_list[0].args[3] == staging_dir


def test_main_nothing_to_do(tmp_path, capsys, in_process_phases):
    cat_path = tmp_path / "catalog.json"
    cat_path.write_text(json.dumps(FAKE_CATALOG_JSON))
    with patch.object(et, "CATALOG_PATH", cat_path), \
         patch.object(et, "OCCURRENCES_FILE", tmp_path / "occurrences.parquet"), \
         patch.object(et, "STAGING_DIR", tmp_path / "staging"):
        et.main()
    out = capsys.readouterr().out
    assert "Completed" in out


def test_main_processes_batch_and_finalizes(tmp_path, capsys, in_process_phases):
    cat_path = tmp_path / "catalog.json"
    cat_path.write_text(json.dumps(FAKE_CATALOG_JSON))
    layers_dir = tmp_path / "layers"
    layers_dir.mkdir()
    _write_raster(layers_dir / "bio1.tif", [2731.0, 2830.0], nodata=65535.0)

    occ_path = tmp_path / "occurrences.parquet"
    _make_occurrences_parquet(occ_path)

    with patch.object(et, "CATALOG_PATH", cat_path), \
         patch.object(et, "OCCURRENCES_FILE", occ_path), \
         patch.object(et, "STAGING_DIR", tmp_path / "staging"), \
         patch.object(et, "LAYERS_DIR", layers_dir):
        et.main()
    out = capsys.readouterr().out
    assert "processing batch" in out
    assert "Completed" in out
    result = pq.read_table(occ_path).to_pandas().set_index("catalogNumber")
    assert pytest.approx(result.loc["obs1", "bio1"], abs=0.01) == 2731.0 * 0.1 - 273.15


def test_main_keeps_the_finished_batches_of_a_stopped_run(tmp_path, capsys, in_process_phases):
    cat_path = tmp_path / "catalog.json"
    cat_path.write_text(json.dumps(FAKE_CATALOG_JSON))
    layers_dir = tmp_path / "layers"
    layers_dir.mkdir()
    _write_raster(layers_dir / "bio1.tif", [2731.0, 2830.0], nodata=65535.0)
    occ_path, staging = tmp_path / "occurrences.parquet", tmp_path / "staging"
    _make_occurrences_parquet(occ_path)
    n_rows = pq.read_metadata(occ_path).num_rows
    assert n_rows >= 2
    sample, sampled = et._sample_worklist_batch, []

    def stops_after_one(*args):
        if sampled:
            raise RuntimeError("stopped")
        sampled.append(args)
        sample(*args)

    with patch.object(et, "CATALOG_PATH", cat_path), patch.object(et, "OCCURRENCES_FILE", occ_path), \
         patch.object(et, "STAGING_DIR", staging), patch.object(et, "LAYERS_DIR", layers_dir), \
         patch.object(et, "VARS_TO_ENRICH", ["bio1"]), patch.object(et, "ROW_LIMIT", 1):
        with patch.object(et, "_sample_worklist_batch", side_effect=stops_after_one), pytest.raises(RuntimeError, match="stopped"):
            et.main()
        assert len(list(staging.glob("*.parquet"))) == 1
        capsys.readouterr()
        et.main()
    assert f"[worklist] {n_rows - 1:,} rows need values" in capsys.readouterr().out
    assert not staging.exists()
    result = pq.read_table(occ_path)
    assert result.num_rows == n_rows
    assert result["bio1"].null_count == 0


def test_main_vars_to_enrich_filters_layers(tmp_path, in_process_phases):
    cat_path = tmp_path / "catalog.json"
    cat_path.write_text(json.dumps(FAKE_CATALOG_JSON))
    captured_layer_ids = []

    def fake_write_worklist(layer_ids, root_key, *, worklist_path):
        captured_layer_ids.extend(layer_ids)
        return 0

    with patch.object(et, "CATALOG_PATH", cat_path), \
         patch.object(et, "OCCURRENCES_FILE", tmp_path / "occurrences.parquet"), \
         patch.object(et, "STAGING_DIR", tmp_path / "staging"), \
         patch.object(et, "VARS_TO_ENRICH", ["bio1"]), \
         patch.object(et, "_write_worklist", side_effect=fake_write_worklist):
        et.main()

    assert captured_layer_ids == ["bio1"]


def test_main_vars_to_enrich_none_uses_all_layers(tmp_path, in_process_phases):
    cat_path = tmp_path / "catalog.json"
    cat_path.write_text(json.dumps(FAKE_CATALOG_JSON))
    captured_layer_ids = []

    def fake_write_worklist(layer_ids, root_key, *, worklist_path):
        captured_layer_ids.extend(layer_ids)
        return 0

    with patch.object(et, "CATALOG_PATH", cat_path), \
         patch.object(et, "OCCURRENCES_FILE", tmp_path / "occurrences.parquet"), \
         patch.object(et, "STAGING_DIR", tmp_path / "staging"), \
         patch.object(et, "VARS_TO_ENRICH", None), \
         patch.object(et, "_write_worklist", side_effect=fake_write_worklist):
        et.main()

    assert set(captured_layer_ids) == {"bio1", "swe", "kg2"}
