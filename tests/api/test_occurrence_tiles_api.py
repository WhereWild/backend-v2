# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from unittest.mock import patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import main as main_module

client = TestClient(main_module.app)

GENUS = {"taxon_key": "20", "rank": "GENUS", "path": "Opuntia_20", "scientific_name": "Opuntia", "common_name": None}
CHILD = {"taxon_key": "30", "rank": "SPECIES", "path": "Opuntia_20/S_30", "scientific_name": "Opuntia_humifusa",
         "common_name": None}
ROWS = pd.DataFrame({
    "catalogNumber": ["1", "2"], "taxon_key": ["30", "30"],
    "decimalLatitude": [10.0, 11.0], "decimalLongitude": [20.0, 21.0],
    "mediaUrl": ["https://img.example/1.jpg", None],
    "mediaAttribution": [None, None],
    "mediaLicense": [None, "http://creativecommons.org/licenses/by-nc/4.0/"],
})

COUNTS = [1, 2, 2, 2, 2, 2, 2]


@pytest.fixture(autouse=True)
def _env():
    main_module.limiter.reset()
    main_module._cached_occurrence_tile.cache_clear()
    main_module._cached_occurrence_summary.cache_clear()
    with patch("util.taxa.get_taxon_by_id", return_value=GENUS), \
         patch("util.taxa.load_catalog", return_value={"20": GENUS, "30": CHILD}), \
         patch("util.occurrence_tiles.is_available", return_value=True):
        yield
    main_module._cached_occurrence_tile.cache_clear()
    main_module._cached_occurrence_summary.cache_clear()


def test_tile_returns_columns_with_each_points_own_species():
    with patch("util.occurrence_tiles.query_tile", return_value=(ROWS, COUNTS)):
        r = client.get("/species/20/occurrences/tiles/0/0/0")
    assert r.status_code == 200
    body = r.json()
    assert body["catalog_numbers"] == ["1", "2"]
    assert [body["taxa"][i]["scientific_name"] for i in body["taxon_index"]] == ["Opuntia humifusa"] * 2
    assert body["media_urls"] == ["https://img.example/1.jpg", None]
    assert body["license_index"] == [None, 0]
    assert "values" not in body
    assert body["detail_counts"] == COUNTS


def test_tile_with_variable_keeps_missing_values_null():
    df = ROWS.assign(value=[12.5, float("nan")])
    with patch("util.occurrence_tiles.query_tile", return_value=(df, COUNTS)), \
         patch("main._resolve_variable_id", side_effect=lambda v: v), \
         patch("util.tiles.load_layers", return_value=[{"id": "bio1"}]), \
         patch("util.units.convert_value", side_effect=lambda v, *_: v):
        body = client.get("/species/20/occurrences/tiles/0/0/0?variable=bio1").json()
    assert body["values"] == [12.5, None]
    assert (body["value_range"]["min"], body["value_range"]["max"]) == (12.5, 12.5)


def test_filtered_range_covers_all_matches_not_just_the_dots():
    """One state is a handful of dots on the world tile."""
    dots = ROWS.assign(value=[12.5, 13.0])
    matches = pd.DataFrame({"bio1": [1.0, 12.5, 13.0, 90.0]})
    with patch("util.occurrence_tiles.query_tile", return_value=(dots, COUNTS)), \
         patch("util.occurrence_tiles.sample_rows", return_value=(matches, 4)) as sample_rows, \
         patch("main._resolve_variable_id", side_effect=lambda v: v), \
         patch("util.tiles.load_layers", return_value=[{"id": "bio1"}]), \
         patch("util.units.convert_value", side_effect=lambda v, *_: v):
        url = "/species/20/occurrences/tiles"
        filtered = client.get(f"{url}/0/0/0?variable=bio1&start_ts=5").json()["value_range"]
        assert sample_rows.call_args[0][2].start_ts == 5
        plain = client.get(f"{url}/0/0/0?variable=bio1").json()["value_range"]
        client.get(f"{url}/3/0/0?variable=bio1&start_ts=5")
    assert (filtered["min"], filtered["max"]) == (1.0, 90.0)
    assert (plain["min"], plain["max"]) == (12.5, 13.0)
    assert sample_rows.call_count == 1


@pytest.mark.parametrize("tile", ["17/0/0", "-1/0/0", "3/8/0", "3/0/-1"])
def test_out_of_range_tile_is_rejected(tile):
    assert client.get(f"/species/20/occurrences/tiles/{tile}").status_code == 400


def test_missing_index_is_a_503_not_a_crash():
    with patch("util.occurrence_tiles.is_available", return_value=False):
        assert client.get("/species/20/occurrences/tiles/0/0/0").status_code == 503


def test_panning_does_not_hit_the_rate_limit():
    """The old 20/minute tier was exhausted by a couple of pans."""
    with patch("util.occurrence_tiles.query_tile", return_value=(ROWS, COUNTS)):
        codes = {client.get(f"/species/20/occurrences/tiles/5/{x}/0").status_code for x in range(32)}
    assert codes == {200}


def test_summary_passes_filters_through():
    result = {"count": 3, "min_timestamp": 1, "max_timestamp": 2, "phenology_counts": {"flowers": 3}}
    with patch("util.occurrence_tiles.summarize", return_value=result) as summarize:
        r = client.get("/species/20/occurrences/summary?start_ts=5")
    assert r.json() == {**result, "annotation_counts": {}}
    assert summarize.call_args[0][1].start_ts == 5


def test_unsupported_detail_is_rejected():
    assert client.get("/species/20/occurrences/tiles/0/0/0?detail=9").status_code == 400
