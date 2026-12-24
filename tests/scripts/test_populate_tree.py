# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import json
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import scripts.build_tree as build_tree
import scripts.populate_tree as pt


@pytest.fixture(autouse=True)
def run_phases_in_process(monkeypatch):
    """main() spawns its phases; spawned children wouldn't see the tests' patches."""
    def _direct(target, *args):
        target(*args)
        return 0.0
    monkeypatch.setattr(pt, "run_isolated", _direct)
    monkeypatch.setattr(build_tree, "PARSE_WORKERS", 1)

CATALOG = {
    "2923970": {
        "taxon_key": "2923970", "path": "Plantae_6/Cactaceae/Opuntia_humifusa_2923970",
        "rank": "SPECIES", "scientific_name": "Opuntia_humifusa",
    },
    "9999001": {
        "taxon_key": "9999001",
        "path": "Plantae_6/Cactaceae/Opuntia_fragilis_2923971/Opuntia_fragilis_subsp._novena_9999001",
        "rank": "SUBSPECIES", "scientific_name": "Opuntia_fragilis_subsp._novena",
    },
    "1111001": {
        "taxon_key": "1111001", "path": "Plantae_6/Homonymia/Homonymia_ambigua_1111001",
        "rank": "SPECIES", "scientific_name": "Homonymia_ambigua",
    },
}

# Matches util.taxa.load_name_index()'s shape: normalize_name(scientific/synonym
# name) -> [taxon_key, ...]. "homonymia ambigua" intentionally maps to two
# taxa to exercise the ambiguous-match skip.
NAME_INDEX = {
    "opuntia humifusa": ["2923970"],
    "opuntia fragilis subsp. novena": ["9999001"],
    "homonymia ambigua": ["1111001", "2923970"],
}

COLUMNS = [
    "gbifID", "taxonKey", "taxonRank", "scientificName",
    "decimalLatitude", "decimalLongitude", "catalogNumber",
    "coordinateUncertaintyInMeters", "eventDate", "eventTime",
    "informationWithheld", "dynamicProperties", "reproductiveCondition",
    "vitality", "lifeStage", "sex", "gbifRegion", "level0Gid", "level1Gid", "level2Gid",
]

BASE_ROW = {
    "gbifID": "1",
    "taxonRank": "SPECIES",
    "scientificName": "Opuntia humifusa (Raf.) Raf.",
    "decimalLatitude": "40.0",
    "decimalLongitude": "-105.0",
    "catalogNumber": "obs123",
    "coordinateUncertaintyInMeters": "10.0",
    "eventDate": "2023-06-15",
    "eventTime": "10:30:00",
    "informationWithheld": "",
    "dynamicProperties": '{"evidenceOfPresence":"organism"}',
    "reproductiveCondition": "flowers",
    "vitality": "Alive",
    "lifeStage": "Adult",
    "sex": "Female",
    "gbifRegion": "NORTH_AMERICA",
    "level0Gid": "USA",
    "level1Gid": "USA.5",
    "level2Gid": "USA.5.12",
}


def _make_export(columns: list[str], rows: list[dict]) -> str:
    """GBIF's text files have no quoting."""
    return "".join("\t".join(line) + "\n" for line in [columns, *([row.get(c, "") for c in columns] for row in rows)])


def _make_tsv(rows: list[dict]) -> str:
    return _make_export(COLUMNS, [{**BASE_ROW, **row} for row in rows])


MULTIMEDIA_COLUMNS = [
    "gbifID", "type", "format", "identifier", "references", "title",
    "description", "source", "audience", "created", "creator",
    "contributor", "publisher", "license", "rightsHolder",
]

BASE_MEDIA_ROW = {
    "gbifID": "1",
    "type": "StillImage",
    "format": "image/jpeg",
    "identifier": "https://inaturalist-open-data.s3.amazonaws.com/photos/1/original.jpg",
    "license": "http://creativecommons.org/licenses/by-nc/4.0/",
    "rightsHolder": "Jane Doe",
    "creator": "Jane Doe",
}


def _make_media_tsv(rows: list[dict]) -> str:
    return _make_export(MULTIMEDIA_COLUMNS, [{**BASE_MEDIA_ROW, **row} for row in rows])


def _run_main(tsv: str, tmp_path: Path, media_tsv: str | None = None) -> Path:
    """Run pt.main() against a tmp occurrence.txt (+ optional multimedia.txt)."""
    occurrences_file = tmp_path / "taxonomy" / "occurrences.parquet"
    index_file = tmp_path / "taxonomy" / "catalog_number_index.parquet"
    multimedia_path = tmp_path / "multimedia.txt"
    if media_tsv is not None:
        multimedia_path.write_text(media_tsv)
    with patch.object(pt, "OCCURRENCE_PATH", tmp_path / "occurrence.txt"), \
         patch.object(pt, "MULTIMEDIA_PATH", multimedia_path), \
         patch.object(pt, "OCCURRENCES_FILE", occurrences_file), \
         patch.object(pt, "CATALOG_NUMBER_INDEX_FILE", index_file), \
         patch.object(pt, "load_catalog", return_value=CATALOG), \
         patch.object(pt, "load_name_index", return_value=NAME_INDEX):
        (tmp_path / "occurrence.txt").write_text(tsv)
        pt.main()
    return occurrences_file


def _read_rows(occurrences_file: Path) -> list[dict]:
    if not occurrences_file.exists():
        return []
    return pq.read_table(occurrences_file).to_pylist()


def _index_rows(occurrences_file: Path) -> list[dict]:
    index_file = occurrences_file.with_name("catalog_number_index.parquet")
    if not index_file.exists():
        return []
    return pq.read_table(index_file).to_pylist()


# --- _parse_timestamp ---

def test_parse_timestamp_date_and_time():
    ts = pt._parse_timestamp("2023-06-15", "10:30:00")
    assert isinstance(ts, int)
    assert ts > 0


def test_parse_timestamp_date_only():
    ts = pt._parse_timestamp("2023-06-15", "")
    assert isinstance(ts, int)


def test_parse_timestamp_na_time():
    ts = pt._parse_timestamp("2023-06-15", "NA")
    assert isinstance(ts, int)


def test_parse_timestamp_empty_date():
    assert pt._parse_timestamp("", "10:30:00") is None


def test_parse_timestamp_invalid():
    assert pt._parse_timestamp("not-a-date", "") is None


def test_parse_timestamp_no_timezone_adds_utc():
    ts1 = pt._parse_timestamp("2023-06-15", "10:30:00")
    ts2 = pt._parse_timestamp("2023-06-15", "10:30:00+00:00")
    assert ts1 == ts2


# --- _parse_dp ---

def test_parse_dp_string_value():
    raw = json.dumps({"evidenceOfPresence": "organism"})
    assert pt._parse_dp(raw) == "organism"


def test_parse_dp_list_value():
    raw = json.dumps({"evidenceOfPresence": ["organism", "track"]})
    assert pt._parse_dp(raw) == "organism|track"


def test_parse_dp_empty_json():
    assert pt._parse_dp(json.dumps({})) == ""


def test_parse_dp_empty_string():
    assert pt._parse_dp("") == ""


# --- _parse_obscured ---

def test_parse_obscured_no():
    assert pt._parse_obscured("") == "No"


def test_parse_obscured_hidden_taxon():
    assert pt._parse_obscured("Location obscured for taxon") == "Hidden"


def test_parse_obscured_user():
    assert pt._parse_obscured("Location obscured by user") == "Obscured"


# --- _parse_media_part ---

def _parse_media(tmp_path: Path, rows: list[dict]) -> list[dict]:
    path, dest = tmp_path / "multimedia.txt", tmp_path / "media.parquet"
    path.write_text(_make_media_tsv(rows))
    written = pt._parse_media_part(path, (0, path.stat().st_size), dest)
    found = pq.read_table(dest).to_pylist() if dest.exists() else []
    assert written == len(found)
    return found


def test_parse_media_permissive_license(tmp_path):
    [row] = _parse_media(tmp_path, [{}])
    assert row.pop("position") > 0
    assert row == {
        "gbifID": 1,
        "mediaUrl": "https://inaturalist-open-data.s3.amazonaws.com/photos/1/original.jpg",
        "mediaAttribution": "Jane Doe",
        "mediaLicense": "https://creativecommons.org/licenses/by-nc/4.0/",
    }


@pytest.mark.parametrize("row", [{"license": "all rights reserved"}, {"identifier": ""}, {"gbifID": ""}])
def test_parse_media_skips(tmp_path, row):
    assert _parse_media(tmp_path, [row]) == []


def test_parse_media_falls_back_to_creator_when_no_rights_holder(tmp_path):
    [row] = _parse_media(tmp_path, [{"rightsHolder": "", "creator": "John Smith"}])
    assert row["mediaAttribution"] == "John Smith"


def test_parse_media_first_row_per_gbif_id_wins(tmp_path):
    # The second row for gbifID "1" has a usable license, but the first row
    # seen (rejected for its license) still "consumes" the slot.
    rows = _parse_media(tmp_path, [
        {"gbifID": "1", "license": "all rights reserved"},
        {"gbifID": "1", "license": "cc0", "identifier": "https://example.com/second.jpg"},
        {"gbifID": "2"},
    ])
    assert [row["gbifID"] for row in rows] == [2]


# --- _Rows ---

def test_rows_writes_in_batches(tmp_path, monkeypatch):
    monkeypatch.setattr(pt, "BATCH_ROWS", 2)
    schema = pa.schema([("a", pa.int64()), ("b", pa.string())])
    rows = pt._Rows(tmp_path / "x.parquet", schema)
    for i in range(5):
        rows.add((i, None if i == 3 else str(i)))
    rows.close()
    assert rows.written == 5
    file = pq.ParquetFile(tmp_path / "x.parquet")
    assert file.metadata.num_row_groups == 3
    assert file.read().to_pydict() == {"a": [0, 1, 2, 3, 4], "b": ["0", "1", "2", None, "4"]}


def test_rows_none_writes_no_file(tmp_path):
    rows = pt._Rows(tmp_path / "x.parquet", pt.PARSED_SCHEMA)
    rows.close()
    assert rows.written == 0
    assert not (tmp_path / "x.parquet").exists()


# --- _consolidate ---

def _parsed_row(**overrides) -> dict:
    return {
        "gbifID": 1, "decimalLatitude": 40.0, "decimalLongitude": -105.0,
        "catalogNumber": "obs1", "hilbertIdx": 12345,
        "eventTimestamp": None, "coordinateUncertaintyInMeters": 10.0,
        "obscured": "No", "gbifRegion": None, "level0Gid": None,
        "level1Gid": None, "level2Gid": None,
        "dp": "organism", "vitality": "alive", "rcs": "flowers", "lifeStage": "adult", "sex": "female",
        "taxon_key": "2923970", **overrides,
    }


def _consolidate(tmp_path: Path, occurrences: list[dict], *media: list[dict]) -> pa.Table:
    """Each media list is one part's file."""
    parsed = tmp_path / "parsed"
    parsed.mkdir()
    pq.write_table(pa.Table.from_pylist([_parsed_row(**r) for r in occurrences], pt.PARSED_SCHEMA), parsed / "occurrences_00000.parquet")
    for i, rows in enumerate(media):
        pq.write_table(pa.Table.from_pylist(rows, pt.MEDIA_SCHEMA), parsed / f"media_{i:05d}.parquet")
    dest = tmp_path / "taxonomy" / "occurrences.parquet"
    pt._consolidate(parsed, dest)
    return pq.read_table(dest)


@pytest.mark.parametrize("media", [[], [[{"gbifID": 9, "position": 1, "mediaUrl": "u"}]]])
def test_consolidate_sorts_by_taxon_key_no_dedup(tmp_path, media):
    # catalogNumber is the iNaturalist observation ID, unique by construction,
    # so _consolidate doesn't dedupe on it (see its docstring).
    table = _consolidate(tmp_path, [
        {"catalogNumber": "a", "taxon_key": "333"}, {"catalogNumber": "b", "taxon_key": "111"},
        {"catalogNumber": "a", "taxon_key": "222"},
    ], *media)
    assert table.column("taxon_key").to_pylist() == ["111", "222", "333"]
    assert table.schema.names == pt.SCHEMA.names
    assert table.schema.types == pt.SCHEMA.types
    assert table.column("mediaUrl").to_pylist() == [None] * 3


def test_consolidate_joins_media_and_keeps_the_first_of_a_repeated_id(tmp_path):
    table = _consolidate(
        tmp_path,
        [{"gbifID": 1, "taxon_key": "1"}, {"gbifID": 2, "taxon_key": "2"}, {"gbifID": 3, "taxon_key": "3"}, {"gbifID": None, "taxon_key": "4"}],
        [{"gbifID": 2, "position": 50, "mediaUrl": "later"}],
        [{"gbifID": 1, "position": 90, "mediaUrl": "one"}, {"gbifID": 2, "position": 10, "mediaUrl": "first"}],
    )
    assert table.column("mediaUrl").to_pylist() == ["one", "first", None, None]


# --- _build_catalog_number_index ---

def test_build_catalog_number_index_sorted_with_lookup_fields(tmp_path):
    occurrences_file = tmp_path / "occurrences.parquet"
    index_file = tmp_path / "catalog_number_index.parquet"
    table = pa.table({
        "catalogNumber": ["b2", "a1"],
        "decimalLatitude": [41.0, 40.0],
        "decimalLongitude": [-74.0, -75.0],
        "taxon_key": ["222", "111"],
    })
    pq.write_table(table, occurrences_file)

    with patch.object(pt, "OCCURRENCES_FILE", occurrences_file), \
         patch.object(pt, "CATALOG_NUMBER_INDEX_FILE", index_file):
        pt._build_catalog_number_index()

    out = pq.read_table(index_file).to_pylist()
    assert [r["catalogNumber"] for r in out] == ["a1", "b2"]  # sorted by catalogNumber
    row = next(r for r in out if r["catalogNumber"] == "a1")
    assert row["taxon_key"] == "111"
    assert row["decimalLatitude"] == 40.0
    assert row["decimalLongitude"] == -75.0


# --- main ---

def test_main_writes_consolidated_parquet(tmp_path):
    occurrences_file = _run_main(_make_tsv([{}]), tmp_path)
    rows = _read_rows(occurrences_file)
    assert len(rows) == 1
    assert rows[0]["catalogNumber"] == "obs123"
    assert rows[0]["taxon_key"] == "2923970"


def test_main_writes_catalog_number_index(tmp_path):
    occurrences_file = _run_main(_make_tsv([{}]), tmp_path)
    index_rows = _index_rows(occurrences_file)
    assert len(index_rows) == 1
    assert index_rows[0]["catalogNumber"] == "obs123"
    assert index_rows[0]["taxon_key"] == "2923970"
    assert index_rows[0]["decimalLatitude"] == 40.0
    assert index_rows[0]["decimalLongitude"] == -105.0


def test_main_no_rows_written_skips_catalog_number_index(tmp_path):
    occurrences_file = _run_main(_make_tsv([{"taxonRank": "GENUS"}]), tmp_path)
    assert _index_rows(occurrences_file) == []


def test_main_skips_non_leaf_rank(tmp_path):
    occurrences_file = _run_main(_make_tsv([{"taxonRank": "GENUS"}]), tmp_path)
    assert _read_rows(occurrences_file) == []


def test_main_skips_missing_coords(tmp_path):
    occurrences_file = _run_main(_make_tsv([{"decimalLatitude": ""}]), tmp_path)
    assert _read_rows(occurrences_file) == []


def test_main_skips_invalid_coords(tmp_path):
    occurrences_file = _run_main(_make_tsv([{"decimalLatitude": "not_a_number"}]), tmp_path)
    assert _read_rows(occurrences_file) == []


@pytest.fixture
def no_drop_limits():
    """Single-row runs are 100% dropped; lift the abort to test the per-row skip."""
    with patch.object(pt, "MAX_UNMATCHED_FRACTION", 1.0), \
         patch.object(pt, "MAX_AMBIGUOUS_FRACTION", 1.0):
        yield


def test_main_skips_unknown_taxon(tmp_path, no_drop_limits):
    occurrences_file = _run_main(_make_tsv([{"scientificName": "Nonexistus fakeus"}]), tmp_path)
    assert _read_rows(occurrences_file) == []


def test_main_skips_ambiguous_homonym(tmp_path, no_drop_limits):
    # "homonymia ambigua" maps to two taxon_keys in NAME_INDEX — should be
    # skipped rather than guessing which one is meant.
    occurrences_file = _run_main(_make_tsv([{"scientificName": "Homonymia ambigua"}]), tmp_path)
    assert _read_rows(occurrences_file) == []


def test_main_taxon_key_settles_an_ambiguous_name(tmp_path):
    row = {"scientificName": "Homonymia ambigua", "taxonKey": "1111001"}
    assert _read_rows(_run_main(_make_tsv([row]), tmp_path))[0]["taxon_key"] == "1111001"


@pytest.mark.parametrize("part_bytes", [40, 300, 1000])
def test_main_in_parts(tmp_path, monkeypatch, part_bytes):
    monkeypatch.setattr(build_tree, "_PART_BYTES", part_bytes)
    ids = [str(i) for i in range(1, 21)]
    media = [{"gbifID": i, "identifier": f"https://example.com/{i}_{n}.jpg"} for i in ids for n in range(3)]
    rows = _read_rows(_run_main(_make_tsv([{"gbifID": i, "catalogNumber": i} for i in ids]), tmp_path, _make_media_tsv(media)))
    assert {r["catalogNumber"]: r["mediaUrl"] for r in rows} == {i: f"https://example.com/{i}_0.jpg" for i in ids}
    assert len(rows) == 20


def test_main_removes_its_parsed_files(tmp_path):
    occurrences_file = _run_main(_make_tsv([{}]), tmp_path, _make_media_tsv([{}]))
    assert sorted(p.name for p in occurrences_file.parent.iterdir()) == ["catalog_number_index.parquet", "occurrences.parquet"]


def test_main_subspecies_routing(tmp_path):
    row = {"taxonRank": "SUBSPECIES", "scientificName": "Opuntia fragilis subsp. novena L."}
    occurrences_file = _run_main(_make_tsv([row]), tmp_path)
    rows = _read_rows(occurrences_file)
    assert len(rows) == 1
    assert rows[0]["taxon_key"] == "9999001"


def test_main_species_uses_scientific_name(tmp_path):
    row = {"taxonRank": "SPECIES", "scientificName": "Opuntia humifusa"}
    occurrences_file = _run_main(_make_tsv([row]), tmp_path)
    rows = _read_rows(occurrences_file)
    assert rows[0]["taxon_key"] == "2923970"


def test_main_multi_batch_flush(tmp_path):
    # Force multiple small batches (instead of one 100k-row batch) to exercise
    # the multi-flush + final consolidation path end-to-end.
    n = 7
    rows = [{"catalogNumber": f"obs{i}"} for i in range(n)]
    with patch.object(pt, "BATCH_ROWS", 2):
        occurrences_file = _run_main(_make_tsv(rows), tmp_path)
    out_rows = _read_rows(occurrences_file)
    assert len(out_rows) == n
    assert {r["catalogNumber"] for r in out_rows} == {f"obs{i}" for i in range(n)}


def test_main_uncertainty_invalid_falls_back_to_none(tmp_path):
    occurrences_file = _run_main(_make_tsv([{"coordinateUncertaintyInMeters": "bad"}]), tmp_path)
    rows = _read_rows(occurrences_file)
    assert rows[0]["coordinateUncertaintyInMeters"] is None


def test_main_skips_empty_lookup_key(tmp_path):
    occurrences_file = _run_main(_make_tsv([{"scientificName": ""}]), tmp_path)
    assert _read_rows(occurrences_file) == []


def test_main_no_rows_written_skips_consolidate(tmp_path):
    # All rows filtered out (non-leaf rank) — occurrences.parquet should never be created.
    occurrences_file = _run_main(_make_tsv([{"taxonRank": "GENUS"}]), tmp_path)
    assert not occurrences_file.exists()


# --- main: media join ---

def test_main_attaches_media_with_permissive_license(tmp_path):
    occurrences_file = _run_main(
        _make_tsv([{"gbifID": "1"}]), tmp_path, _make_media_tsv([{"gbifID": "1"}]),
    )
    row = _read_rows(occurrences_file)[0]
    assert row["mediaUrl"] == "https://inaturalist-open-data.s3.amazonaws.com/photos/1/original.jpg"
    assert row["mediaAttribution"] == "Jane Doe"
    assert row["mediaLicense"] == "https://creativecommons.org/licenses/by-nc/4.0/"


def test_main_omits_media_with_unusable_license(tmp_path):
    occurrences_file = _run_main(
        _make_tsv([{"gbifID": "1"}]),
        tmp_path,
        _make_media_tsv([{"gbifID": "1", "license": "all rights reserved"}]),
    )
    row = _read_rows(occurrences_file)[0]
    assert row["mediaUrl"] is None
    assert row["mediaAttribution"] is None
    assert row["mediaLicense"] is None


def test_main_no_media_file_leaves_media_null(tmp_path):
    occurrences_file = _run_main(_make_tsv([{"gbifID": "1"}]), tmp_path, media_tsv=None)
    row = _read_rows(occurrences_file)[0]
    assert row["mediaUrl"] is None


def test_main_no_matching_gbif_id_leaves_media_null(tmp_path):
    occurrences_file = _run_main(
        _make_tsv([{"gbifID": "1"}]), tmp_path, _make_media_tsv([{"gbifID": "999"}]),
    )
    row = _read_rows(occurrences_file)[0]
    assert row["mediaUrl"] is None


def test_main_does_not_dedupe_duplicate_catalog_number(tmp_path):
    # catalogNumber (the iNaturalist observation ID) is unique by
    # construction, so populate_tree no longer dedupes on it — both rows
    # survive even in this artificial collision case.
    rows = [
        {"catalogNumber": "shared", "scientificName": "Opuntia humifusa"},
        {
            "catalogNumber": "shared", "taxonRank": "SUBSPECIES",
            "scientificName": "Opuntia fragilis subsp. novena",
        },
    ]
    occurrences_file = _run_main(_make_tsv(rows), tmp_path)
    out_rows = _read_rows(occurrences_file)
    assert len(out_rows) == 2
    assert {r["catalogNumber"] for r in out_rows} == {"shared"}


# --- routing loss checks ---

def test_check_routing_losses_passes_within_limits():
    pt.check_routing_losses(written=10_000, unmatched=100, ambiguous=10)


def test_check_routing_losses_raises_on_ambiguous():
    with pytest.raises(RuntimeError, match="matched >1 catalog taxon"):
        pt.check_routing_losses(written=850, unmatched=0, ambiguous=150)


def test_check_routing_losses_raises_on_unmatched():
    with pytest.raises(RuntimeError, match="matched no catalog taxon"):
        pt.check_routing_losses(written=500, unmatched=500, ambiguous=0)


def test_check_row_drop_ok_without_old_tree(tmp_path):
    pt.check_row_drop(written=10, old_path=tmp_path / "missing.parquet")


def test_check_row_drop_within_limit(tmp_path):
    old = tmp_path / "old.parquet"
    pq.write_table(pa.table({"x": list(range(100))}), old)
    pt.check_row_drop(written=96, old_path=old)
    pt.check_row_drop(written=150, old_path=old)


def test_check_row_drop_raises_on_big_drop(tmp_path):
    old = tmp_path / "old.parquet"
    pq.write_table(pa.table({"x": list(range(100))}), old)
    with pytest.raises(RuntimeError, match="shrink the tree"):
        pt.check_row_drop(written=86, old_path=old)
