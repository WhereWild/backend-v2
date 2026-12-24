# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from unittest.mock import patch

import duckdb
import pytest

import scripts.process_tree as pt

# Capture before autouse fixture patches it.
_real_load_layers = pt._load_layers

_FAKE_LAYERS = [
    {"id": "bio1", "value_type": "ratio", "scale_factor": 0.1, "add_offset": -273.15},
]

_FAKE_TAXON = {
    "taxon_key": "6",
    "path": "Plantae_6",
    "scientific_name": "Plantae",
    "common_name": "",
    "rank": "KINGDOM",
}


@pytest.fixture(autouse=True)
def patch_load_layers(monkeypatch):
    monkeypatch.setattr(pt, "_load_layers", lambda: _FAKE_LAYERS)


def test_load_layers(monkeypatch):
    monkeypatch.setattr(pt, "_load_layers", _real_load_layers)
    monkeypatch.setattr("scripts.process_tree.load_layers", lambda: _FAKE_LAYERS)
    assert pt._load_layers() == _FAKE_LAYERS


def test_main_root_not_found(capsys, monkeypatch):
    with patch("scripts.process_tree.get_taxon_by_id", return_value=None):
        pt.main()
    assert "not found" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# _setup — multi-root independence
#
# Two configured roots must be treated as fully separate trees: there's no
# "Life" node above kingdom in the catalog, so _setup() just unions each
# root's own subtree. These tests lock in that no taxon from one root's
# subtree ever leaks into the other's, and that a missing root still raises
# (generalizing the single-root test_main_root_not_found behavior above).
# ---------------------------------------------------------------------------

_FAKE_PLANTAE_ROOT = {
    "taxon_key": "P", "path": "Plantae_P", "scientific_name": "Plantae",
    "common_name": "", "rank": "KINGDOM",
}
_FAKE_PLANTAE_CHILD = {
    "taxon_key": "G1", "path": "Plantae_P/GenusA_G1", "scientific_name": "GenusA",
    "common_name": "", "rank": "GENUS",
}
_FAKE_FUNGI_ROOT = {
    "taxon_key": "F", "path": "Fungi_F", "scientific_name": "Fungi",
    "common_name": "", "rank": "KINGDOM",
}
_FAKE_FUNGI_CHILD = {
    "taxon_key": "G2", "path": "Fungi_F/GenusB_G2", "scientific_name": "GenusB",
    "common_name": "", "rank": "GENUS",
}

_FAKE_TWO_ROOT_CATALOG = {
    "P": _FAKE_PLANTAE_ROOT,
    "G1": _FAKE_PLANTAE_CHILD,
    "F": _FAKE_FUNGI_ROOT,
    "G2": _FAKE_FUNGI_CHILD,
}


def _fake_iter_descendants(root, *, include_self=True):
    subtree = {
        "P": [_FAKE_PLANTAE_ROOT, _FAKE_PLANTAE_CHILD],
        "F": [_FAKE_FUNGI_ROOT, _FAKE_FUNGI_CHILD],
    }[root["taxon_key"]]
    return subtree if include_self else subtree[1:]


def test_setup_unions_two_roots(monkeypatch):
    monkeypatch.setattr(pt.CONFIG, "taxonomy_roots", ("P", "F"))
    monkeypatch.setattr(
        "scripts.process_tree.get_taxon_by_id", lambda tid: _FAKE_TWO_ROOT_CATALOG.get(tid)
    )
    monkeypatch.setattr("scripts.process_tree.iter_descendants", _fake_iter_descendants)
    _, _, by_depth, _, _, total = pt._setup()

    assert total == 4
    taxon_keys_by_depth = {
        depth: {t["taxon_key"] for t in taxa} for depth, taxa in by_depth.items()
    }
    assert taxon_keys_by_depth[0] == {"P", "F"}
    assert taxon_keys_by_depth[1] == {"G1", "G2"}
    # No taxon from one root's subtree ever ends up misattributed to the
    # other — every taxon_key present is exactly one of the four fixture nodes.
    all_keys = {t["taxon_key"] for taxa in by_depth.values() for t in taxa}
    assert all_keys == {"P", "G1", "F", "G2"}


def test_setup_raises_if_any_configured_root_missing(monkeypatch):
    monkeypatch.setattr(pt.CONFIG, "taxonomy_roots", ("MISSING", "P"))
    monkeypatch.setattr(
        "scripts.process_tree.get_taxon_by_id", lambda tid: _FAKE_TWO_ROOT_CATALOG.get(tid)
    )
    with pytest.raises(RuntimeError, match="MISSING"):
        pt._setup()

def test_run_stats_isolates_pass_then_finalize(monkeypatch):
    calls = []
    monkeypatch.setattr(pt, "run_isolated", lambda target, *args: calls.append((target, args)))
    pt.run_stats(resume=True)
    staging = pt._stats_staging_dir()
    assert calls == [(pt._compute_stats, (staging, True)), (pt._finalize_stats, (staging,))]


def test_run_rankings_isolates_pass_then_finalize(monkeypatch):
    calls = []
    monkeypatch.setattr(pt, "run_isolated", lambda target, *args: calls.append((target, args)))
    pt.run_rankings()
    staging = pt._rankings_staging_dir()
    assert calls == [(pt._compute_rankings, (staging,)), (pt._finalize_rankings, (staging,))]


def test_chunks_keep_file_order_and_cover_every_taxon():
    taxa = [{"taxon_key": str(i)} for i in range(1003)]
    chunks = pt._chunks(taxa, workers=4)
    assert [t for chunk in chunks for t in chunk] == taxa
    assert max(map(len, chunks)) <= pt._STATS_CHUNK_TAXA
    assert len(pt._chunks(taxa[:3], workers=8)) == 3


def test_finalize_rankings_sorts_in_parts_and_keeps_a_finished_file(monkeypatch, tmp_path):
    con = duckdb.connect()
    staging = tmp_path / ".rankings_staging"
    staging.mkdir()
    for i in range(2):
        con.execute(
            f"""COPY (SELECT 'T' || (hash(range, {i}) % 40) AS taxon_key, 'bio' || (range % 3) AS variable,
            'mean' AS metric, range::DOUBLE AS value, (hash(range, {i}, 1) % 1000)::INT AS position,
            (range % 7 * 10 + range % 3)::INT AS count,
            'C' || (range % 7) AS contextTaxonId, 'SPECIES' AS rank FROM range(3000))
            TO '{(staging / f"level_{i}.parquet").as_posix()}' (FORMAT PARQUET)"""
        )
    rows = con.execute(f"SELECT * FROM read_parquet('{staging.as_posix()}/*.parquet')").fetchall()
    monkeypatch.setattr(pt, "GLOBAL_STATS_DIR", tmp_path)
    monkeypatch.setattr(pt, "_SORT_PART_ROWS", 1000)

    # A failure in the second pass leaves the staging and the first file.
    real = pt._sort_in_parts

    def fail_second(con, sources, dest, order_by):
        if dest.name == pt.RANKINGS_FILE:
            raise RuntimeError("disk full")
        real(con, sources, dest, order_by)

    monkeypatch.setattr(pt, "_sort_in_parts", fail_second)
    with pytest.raises(RuntimeError, match="disk full"):
        pt._finalize_rankings(staging)
    first_written = (tmp_path / pt.POSITION_FILE).stat().st_mtime_ns

    monkeypatch.setattr(pt, "_sort_in_parts", real)
    pt._finalize_rankings(staging)
    assert (tmp_path / pt.POSITION_FILE).stat().st_mtime_ns == first_written
    assert not staging.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([pt.POSITION_FILE, pt.RANKINGS_FILE, pt.RANKING_OPTIONS_FILE])

    def written(name):
        return con.execute(f"SELECT * FROM read_parquet('{(tmp_path / name).as_posix()}')").fetchall()

    positions, rankings = written(pt.POSITION_FILE), written(pt.RANKINGS_FILE)
    assert sorted(positions) == sorted(rankings) == sorted(rows)
    keys = [(r[0], r[1]) for r in positions]
    assert keys == sorted(keys)
    keys = [(r[6], r[7], r[1], r[2], r[4]) for r in rankings]
    assert keys == sorted(keys)
    options = [(r[6], r[7], r[1], r[2], r[5]) for r in rankings]
    assert written(pt.RANKING_OPTIONS_FILE) == sorted(set(options))
