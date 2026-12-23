# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Builds a small real index, then checks tile queries against brute-force answers."""

import numpy as np
import pandas as pd
import pytest

import scripts.build_occurrence_tiles as builder
from util import occurrence_tiles as ot
from util.stats import apply_chained_filters

SPECIES = {"taxon_key": "30", "rank": "SPECIES", "path": "G_20/S_30"}
GENUS = {"taxon_key": "20", "rank": "GENUS", "path": "G_20"}
N = 40_000


@pytest.fixture(scope="module")
def occurrences():
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "catalogNumber": np.arange(N).astype(str),
        "taxon_key": "30",
        # A dense cluster plus a worldwide scatter: thinning must treat them differently.
        "decimalLatitude": np.r_[rng.normal(35, 0.5, N - 500), rng.uniform(-80, 80, 500)],
        "decimalLongitude": np.r_[rng.normal(-110, 0.5, N - 500), rng.uniform(-179, 179, 500)],
        "coordinateUncertaintyInMeters": 10.0,
        "obscured": "No",
        "rcs": np.where(np.arange(N) % 100 == 0, "Flowers | Fruits", None),
        "eventTimestamp": np.arange(N, dtype="int64"),
        "mediaUrl": None,
        "mediaAttribution": None,
        "mediaLicense": None,
        "bio1": rng.normal(15, 5, N),
    })


@pytest.fixture
def index(occurrences, tmp_path, monkeypatch):
    def build(df=occurrences, layers=({"id": "bio1"},)):
        source, target = tmp_path / "occurrences.parquet", tmp_path / "occurrence_tiles.parquet"
        df.to_parquet(source)
        keys = pd.DataFrame([{
            "taxon_key": "30",
            **{ot.key_column(lv): {"GENUS": "20", "SPECIES": "30"}.get(lv) for lv in ot.LEVELS},
        }], dtype=object)
        monkeypatch.setattr(builder, "OCCURRENCES_FILE", source)
        monkeypatch.setattr(builder, "OCCURRENCE_TILES_FILE", target)
        monkeypatch.setattr(builder, "_DUCKDB_SPILL_DIR", tmp_path / "spill")
        monkeypatch.setattr(builder, "ancestor_key_frame", lambda: keys)
        monkeypatch.setattr(builder, "load_layers", lambda: list(layers))
        monkeypatch.setattr(ot, "OCCURRENCE_TILES_FILE", target)
        builder.main()
    return build


def _cells(df, z):
    return ot.morton_codes(df["decimalLatitude"].to_numpy(), df["decimalLongitude"].to_numpy()) >> ot.cell_shift(z)


def _all_tiles(z):
    return [(z, x, y) for x in range(2**z) for y in range(2**z)]


@pytest.mark.parametrize("taxon", [SPECIES, GENUS])
def test_every_occupied_cell_shows_exactly_one_point(index, occurrences, taxon):
    index()
    for z in (0, 2):
        shown = pd.concat(ot.query_tile(taxon, *tile)[0] for tile in _all_tiles(z))
        shown_cells = _cells(shown, z)
        assert len(shown_cells) == len(set(shown_cells))
        assert set(shown_cells) == set(_cells(occurrences, z))


def test_zooming_in_only_adds_points(index):
    index()
    parent = set(ot.query_tile(SPECIES, 1, 0, 0)[0]["catalogNumber"])
    children = pd.concat(ot.query_tile(SPECIES, 2, x, y)[0] for x in (0, 1) for y in (0, 1))
    assert parent < set(children["catalogNumber"])


def test_max_zoom_shows_everything_in_the_tile(index, occurrences):
    index()
    row = occurrences.iloc[0]
    code = ot.morton_codes(np.array([row.decimalLatitude]), np.array([row.decimalLongitude]))[0]
    all_codes = ot.morton_codes(
        occurrences["decimalLatitude"].to_numpy(), occurrences["decimalLongitude"].to_numpy(),
    )
    shift = 2 * (ot.MORTON_ZOOM - ot.MAX_TILE_ZOOM)
    bits = int(code) >> shift
    x = sum(((bits >> (2 * i)) & 1) << i for i in range(ot.MAX_TILE_ZOOM))
    y = sum(((bits >> (2 * i + 1)) & 1) << i for i in range(ot.MAX_TILE_ZOOM))
    expected = set(occurrences["catalogNumber"][(all_codes >> shift) == bits])
    assert set(ot.query_tile(SPECIES, ot.MAX_TILE_ZOOM, x, y)[0]["catalogNumber"]) == expected


def test_filter_is_applied_before_thinning(index, occurrences):
    """Thinning first would hide a rare match wherever a non-match won its cell."""
    index()
    filters = ot.OccurrenceFilters(phenology="flowers")
    shown = ot.query_tile(SPECIES, 0, 0, 0, filters)[0]
    matching = occurrences[occurrences["rcs"].notna()]
    assert set(shown["catalogNumber"]) <= set(matching["catalogNumber"])
    assert set(_cells(shown, 0)) == set(_cells(matching, 0))


def test_filter_with_no_matches_returns_empty_frame(index):
    index()
    df = ot.query_tile(SPECIES, 0, 0, 0, ot.OccurrenceFilters(start_ts=N + 1), variable_id="bio1")[0]
    assert df.empty
    assert "value" in df.columns


def test_small_taxon_is_never_thinned(index, occurrences):
    index(occurrences.head(200))
    assert len(ot.query_tile(SPECIES, 0, 0, 0)[0]) == 200


def test_hidden_rows_do_not_leave_holes(index, occurrences):
    df = occurrences.copy()
    df.loc[df.index % 2 == 0, "obscured"] = "Yes"
    df.loc[df.index % 3 == 0, "coordinateUncertaintyInMeters"] = 5000.0
    index(df)
    visible = df[(df["obscured"] == "No") & (df["coordinateUncertaintyInMeters"] <= 500)]
    shown = ot.query_tile(SPECIES, 0, 0, 0)[0]
    assert set(shown["catalogNumber"]) <= set(visible["catalogNumber"])
    assert set(_cells(shown, 0)) == set(_cells(visible, 0))


def test_value_column_matches_source(index, occurrences):
    index()
    df = ot.query_tile(SPECIES, 0, 0, 0, variable_id="bio1")[0].set_index("catalogNumber")
    expected = occurrences.set_index("catalogNumber")["bio1"].loc[df.index]
    np.testing.assert_allclose(df["value"], expected)


def test_summarize_counts_everything_not_just_drawn_points(index):
    index()
    summary = ot.summarize(SPECIES)
    assert (summary["count"], summary["min_timestamp"], summary["max_timestamp"]) == (N, 0, N - 1)
    assert summary["phenology_counts"] == {"flowers": N // 100, "fruits": N // 100}
    assert ot.summarize(SPECIES, ot.OccurrenceFilters(phenology="fruits"))["count"] == N // 100


def test_sample_rows_caps_size_but_reports_true_total(index):
    index()
    df, total = ot.sample_rows(SPECIES, {"bio1"}, max_rows=2_000)
    assert total == N
    assert 1_600 < len(df) < 2_400
    assert "bio1" in df.columns


def test_tile_range_covers_its_children_exactly():
    start, end = ot.tile_morton_range(3, 2, 5)
    children = sorted(ot.tile_morton_range(4, 4 + dx, 10 + dy) for dx in (0, 1) for dy in (0, 1))
    assert (children[0][0], children[-1][1]) == (start, end)
    assert all(a[1] == b[0] for a, b in zip(children, children[1:]))


@pytest.mark.parametrize("slices", [
    [{"variable": "bio1", "min": 10.0, "max": 12.0}],
    [{"variable": "bio1", "ranges": [{"min": 0.0, "max": 5.0}, {"min": 20.0, "max": 25.0}]}],
    [{"variable": "landcover", "class_values": [1.0, 3.0]}, {"variable": "bio1", "min": 10.0, "max": 20.0}],
    [{"variable": "aspect", "min": 350.0, "max": 10.0, "circular_wrap": True}],
    [{"variable": "not_a_column", "min": 0.0, "max": 1.0}],
])
def test_slices_match_the_pandas_implementation(index, occurrences, slices):
    df = occurrences.assign(landcover=np.arange(N) % 5.0, aspect=np.arange(N) % 360.0)
    df.loc[df.index % 7 == 0, ["bio1", "landcover", "aspect"]] = np.nan
    layers = [{"id": v} for v in ("bio1", "landcover", "aspect")]
    index(df, layers)
    expected = apply_chained_filters(df, slices)
    filters = ot.OccurrenceFilters(slices=tuple(slices))
    assert ot.summarize(SPECIES, filters)["count"] == len(expected)
    shown = ot.query_tile(SPECIES, 0, 0, 0, filters)[0]
    assert set(shown["catalogNumber"]) <= set(expected["catalogNumber"])
    if len(expected):
        assert set(_cells(shown, 0)) == set(_cells(expected, 0))


@pytest.mark.parametrize("filters", [ot.OccurrenceFilters(), ot.OccurrenceFilters(end_ts=N // 2)])
def test_detail_counts_say_what_each_detail_returns(index, filters):
    index()
    results = [ot.query_tile(SPECIES, 1, 0, 0, filters, detail=d) for d in ot.DETAILS]
    assert [len(df) for df, _ in results] == results[0][1]
    for (coarse, _), (fine, _) in zip(results, results[1:]):
        assert set(coarse["catalogNumber"]) <= set(fine["catalogNumber"])


@pytest.mark.parametrize("filters", [ot.OccurrenceFilters(), ot.OccurrenceFilters(start_ts=0)])
def test_one_response_is_capped_however_fine_the_detail(index, filters, monkeypatch):
    index()
    monkeypatch.setattr(ot, "MAX_DETAILED_POINTS", 1_000)
    df, counts = ot.query_tile(SPECIES, 1, 0, 0, filters, detail=4)
    assert counts[-1] > 1_000
    assert len(df) <= max(1_000, counts[-ot.DETAILS.start])
