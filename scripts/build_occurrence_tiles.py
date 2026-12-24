# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Build data/taxonomy/occurrence_tiles.parquet: the occurrences the map can show,
laid out so any map tile of any taxon is a small read.

See util/occurrence_tiles.py for the level-of-detail scheme. This script assigns
each observation, per taxonomic level, the zoom it first appears at, then writes
rows sorted by (coarsest zoom at any level, morton). Low zooms therefore read
only the head of the file, and high zooms are pruned spatially.

Observations the API never displays (obscured, or uncertain by more than 500 m)
are dropped before ranking. Dropping them at query time instead would leave a
hole wherever one had been picked to represent its cell.

Purely derived: occurrences.parquet is read, never modified. Must run after
enrichment, since the environmental columns are copied across.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq

from util.occurrence_tiles import (
    FILTER_COLS,
    LEVELS,
    MAX_POINTS_PER_TILE,
    MAX_TILE_ZOOM,
    MEDIA_COLS,
    OCCURRENCE_INDEX_DIR,
    OCCURRENCE_TILES_FILE,
    ancestor_key_frame,
    cell_shift,
    file_fingerprint,
    key_column,
    morton_codes,
    zoom_column,
)
from util.stats import ANNOTATION_COLUMNS, OCCURRENCES_FILE
from util.tiles import load_layers

_DUCKDB_SPILL_DIR = Path("data/tmp/duckdb_spill")
_DUCKDB_MAX_MEMORY_GB = 28

# Sorts after every real zoom: rows no thinned map ever needs early.
_NO_TIER = MAX_TILE_ZOOM + 1

# "Flowers | fruits" -> "|flowers|fruits|", so filtering on one value is a
# substring check instead of a split and trim per row per request.
_LISTS = ("rcs", *ANNOTATION_COLUMNS.values())
_NORMALIZED_LIST_SQL = (
    "CASE WHEN trim(o.\"{0}\") <> '' "
    "THEN '|' || regexp_replace(lower(trim(o.\"{0}\")), '\\s*\\|\\s*', '|', 'g') || '|' END AS \"{0}\""
)


def _duckdb_connect() -> duckdb.DuckDBPyConnection:
    _DUCKDB_SPILL_DIR.mkdir(parents=True, exist_ok=True)
    memory_gb = max(1, min(_DUCKDB_MAX_MEMORY_GB, int(psutil.virtual_memory().total / 2**30 * 0.4)))
    con = duckdb.connect()
    con.execute(f"PRAGMA memory_limit='{memory_gb}GB'")
    con.execute(f"PRAGMA temp_directory='{_DUCKDB_SPILL_DIR.as_posix()}'")
    con.execute("PRAGMA preserve_insertion_order=false")
    con.execute("PRAGMA threads=4")
    return con


def first_visible_zooms(groups: np.ndarray, morton: np.ndarray, priority: np.ndarray) -> np.ndarray:
    """Zoom each row first appears at within its group. Rows must be sorted by (group, morton).

    A row is visible at zoom z when it has the lowest priority in its cell.
    Winners at z are a subset of winners at z+1, so each pass only revisits the
    previous pass's survivors.
    """
    zooms = np.full(len(groups), MAX_TILE_ZOOM, dtype=np.int8)
    survivors = np.arange(len(groups))
    for z in range(MAX_TILE_ZOOM - 1, -1, -1):
        if len(survivors) == 0:
            break
        g, cells, p = groups[survivors], morton[survivors] >> cell_shift(z), priority[survivors]
        is_start = np.empty(len(survivors), dtype=bool)
        is_start[0] = True
        is_start[1:] = (g[1:] != g[:-1]) | (cells[1:] != cells[:-1])
        best = np.minimum.reduceat(p, np.flatnonzero(is_start))
        survivors = survivors[p == best[np.cumsum(is_start) - 1]]
        zooms[survivors] = z
    return zooms


def rank_level(codes: np.ndarray, morton: np.ndarray, priority: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(zoom per row, whether the row's group needed thinning). Rows must be sorted by morton.

    codes: group id per row, -1 for rows without a group at this level. Groups
    small enough to fit in a single tile response are never thinned.
    """
    zooms = np.zeros(len(codes), dtype=np.int8)
    counts = np.bincount(codes[codes >= 0], minlength=1)
    thinned = (codes >= 0) & (counts[np.maximum(codes, 0)] > MAX_POINTS_PER_TILE)
    rows = np.flatnonzero(thinned)
    rows = rows[np.argsort(codes[rows], kind="stable")]
    zooms[rows] = first_visible_zooms(codes[rows], morton[rows], priority[rows])
    return zooms, thinned


def build_index(chunk_rows: int = 4_000_000) -> None:
    """Write OCCURRENCE_INDEX_DIR from OCCURRENCE_TILES_FILE (see util.occurrence_tiles.OccurrenceIndex)."""
    t0 = time.monotonic()
    con = _duckdb_connect()
    source = f"read_parquet('{OCCURRENCE_TILES_FILE.as_posix()}', file_row_number=true)"
    footer = pq.read_metadata(OCCURRENCE_TILES_FILE)
    n = footer.num_rows
    present = set(footer.schema.to_arrow_schema().names)
    url, attribution, license_ = (f'"{c}"::VARCHAR' if c in present else "NULL::VARCHAR" for c in MEDIA_COLS)

    shutil.rmtree(OCCURRENCE_INDEX_DIR, ignore_errors=True)
    out = OCCURRENCE_INDEX_DIR / "tmp"
    out.mkdir(parents=True)

    def array(name: str, dtype: type, length: int = n) -> np.ndarray:
        return np.lib.format.open_memmap(out / f"{name}.npy", mode="w+", dtype=dtype, shape=(length,))

    level_columns = ", ".join(f'"{key_column(lv)}"' for lv in LEVELS)
    taxa = con.execute(f"SELECT DISTINCT taxon_key, {level_columns} FROM {source} ORDER BY taxon_key").fetchdf()
    attributions = con.execute(f"SELECT DISTINCT {attribution} AS a FROM {source} WHERE a IS NOT NULL ORDER BY a").fetchdf()["a"]
    con.register("taxon_codes", pd.DataFrame({"key": taxa["taxon_key"], "code": np.arange(len(taxa), dtype=np.int32)}))
    con.register("attribution_codes", pd.DataFrame({"text": attributions, "code": np.arange(len(attributions), dtype=np.int32)}))

    encoded = [text.encode() for text in attributions]
    offsets = array("attribution_offsets", np.int64, len(encoded) + 1)
    offsets[:] = np.concatenate([[0], np.cumsum([len(e) for e in encoded], dtype=np.int64)])
    np.save(out / "attribution_text.npy", np.frombuffer(b"".join(encoded), dtype=np.uint8))

    columns = {
        "morton": array("morton", np.int64), "catalog_number": array("catalog_number", np.int64),
        "lat": array("lat", np.float64), "lon": array("lon", np.float64), "taxon": array("taxon", np.int32),
        "photo_id": array("photo_id", np.int64), "attribution": array("attribution", np.int32),
        "priority": array("priority", np.uint64), "timestamp": array("timestamp", np.float64), "has_timestamp": array("has_timestamp", np.bool_),
        **{f"zoom_{lv}": array(f"zoom_{lv}", np.int8) for lv in LEVELS},
    }
    filter_columns = [c for c in FILTER_COLS if c in present and c != "eventTimestamp"]
    filter_codes = {c: array(f"filter_{c}", np.int32) for c in filter_columns}
    filter_values: dict[str, dict[str, int]] = {c: {} for c in filter_columns}
    timestamp = 'o."eventTimestamp"' if "eventTimestamp" in present else "NULL"
    filter_select = "".join(f', o."{c}"::VARCHAR AS "filter_{c}"' for c in filter_columns)
    url_pattern, license_code = array("url_pattern", np.int32), array("license", np.int8)
    url_patterns: dict[str, int] = {}
    licenses: dict[str, int] = {}
    zoom_columns = ", ".join(f'o."{zoom_column(lv)}" AS "zoom_{lv}"' for lv in LEVELS)
    for first in range(0, n, chunk_rows):
        chunk = con.execute(f"""
            WITH o AS (
                SELECT *, {url} AS url, {attribution} AS attribution_text, {license_} AS license_url,
                       CASE WHEN NOT contains({url}, '{{}}') THEN regexp_extract({url}, '/photos/([1-9][0-9]{{0,17}})/', 1) END AS photo
                FROM {source} WHERE file_row_number >= {first} AND file_row_number < {first + chunk_rows}
            )
            SELECT o.morton, o."catalogNumber"::BIGINT AS catalog_number, o."decimalLatitude" AS lat, o."decimalLongitude" AS lon,
                   t.code AS taxon, coalesce(a.code, -1) AS attribution, {zoom_columns},
                   coalesce(try_cast(photo AS BIGINT), 0) AS photo_id,
                   CASE WHEN photo <> '' THEN replace(url, '/photos/' || photo || '/', '/photos/{{}}/') ELSE url END AS url_pattern,
                   license_url, o."catalogNumber" <> (o."catalogNumber"::BIGINT)::VARCHAR AS odd, hash(o."catalogNumber") AS priority,
                   coalesce({timestamp}::DOUBLE, 0) AS timestamp, {timestamp} IS NOT NULL AS has_timestamp{filter_select}
            FROM o JOIN taxon_codes t ON o.taxon_key = t.key LEFT JOIN attribution_codes a ON o.attribution_text = a.text
            ORDER BY o.file_row_number
        """).fetchdf()
        here = slice(first, first + len(chunk))
        if len(chunk) != min(chunk_rows, n - first) or chunk["odd"].any():
            raise ValueError("catalog numbers must be plain integers, and every row must have a taxon")
        for name, target in columns.items():
            target[here] = chunk[name].to_numpy()
        for target, known, name in (
            (url_pattern, url_patterns, "url_pattern"), (license_code, licenses, "license_url"),
            *((filter_codes[c], filter_values[c], f"filter_{c}") for c in filter_columns),
        ):
            codes, texts = pd.factorize(chunk[name])
            table = np.array([known.setdefault(text, len(known)) for text in texts] + [-1])
            target[here] = table[codes]

    ranges: dict[str, dict[str, tuple[int, int]]] = {}
    for level in LEVELS:
        codes, keys = pd.factorize(taxa[key_column(level)], sort=True)
        of_row = codes[columns["taxon"]]
        order = np.argsort(of_row, kind="stable")
        array(f"rows_{level}", np.uint32)[:] = order
        ends = np.cumsum(np.bincount(of_row + 1, minlength=len(keys) + 1))
        ranges[level] = {str(key): (int(ends[i]), int(ends[i + 1])) for i, key in enumerate(keys)}

    # Within a tier morton only goes up, and a new tier starts over.
    morton = columns["morton"]
    tier = np.full(n, _NO_TIER, dtype=np.int8)
    for level in LEVELS:
        sizes = np.zeros(len(taxa), dtype=np.int64)
        for i, key in enumerate(taxa[key_column(level)]):
            if isinstance(key, str):
                first, last = ranges[level][key]
                sizes[i] = last - first
        thinned = (sizes > MAX_POINTS_PER_TILE)[columns["taxon"]]
        tier[thinned] = np.minimum(tier[thinned], columns[f"zoom_{level}"][thinned])
    starts = np.flatnonzero(np.r_[True, tier[1:] != tier[:-1]])
    tiers = [(int(tier[a]), int(a), int(b)) for a, b in zip(starts, [*starts[1:], n])]
    if len({t for t, _, _ in tiers}) != len(tiers) or any((np.diff(morton[a:b]) < 0).any() for _, a, b in tiers):
        raise ValueError(f"{OCCURRENCE_TILES_FILE} is not sorted by tier and morton")

    group_sizes = [footer.row_group(i).num_rows for i in range(footer.num_row_groups)]
    (out / "meta.json").write_text(json.dumps({
        "tiers": tiers, "taxa": ranges, "filter_values": {c: list(known) for c, known in filter_values.items()},
        "taxon_keys": taxa["taxon_key"].tolist(), "url_patterns": list(url_patterns), "licenses": list(licenses),
        "row_group_starts": [int(s) for s in np.cumsum([0, *group_sizes[:-1]])],
    }))
    con.close()
    out.replace(OCCURRENCE_INDEX_DIR / file_fingerprint(OCCURRENCE_TILES_FILE))
    print(f"[occurrence_tiles] wrote {OCCURRENCE_INDEX_DIR}  ({time.monotonic() - t0:.1f}s)")


def main() -> None:
    if not OCCURRENCES_FILE.exists():
        print(f"[occurrence_tiles] no occurrences at {OCCURRENCES_FILE}, skipping")
        return
    t0 = time.monotonic()
    con = _duckdb_connect()
    source = OCCURRENCES_FILE.as_posix()

    keys = ancestor_key_frame()
    con.register("taxon_keys", keys)
    con.register("taxon_codes", pd.DataFrame({"taxon_key": keys["taxon_key"], "code": np.arange(len(keys))}))

    print(f"[occurrence_tiles] reading {source}")
    slim = con.execute(f"""
        SELECT o.file_row_number AS rn, t.code::INTEGER AS code, hash(o."catalogNumber") AS priority,
               o."decimalLatitude" AS lat, o."decimalLongitude" AS lon
        FROM read_parquet('{source}', file_row_number=true) o
        JOIN taxon_codes t USING (taxon_key)
        WHERE o.obscured = 'No'
          AND (o."coordinateUncertaintyInMeters" IS NULL OR o."coordinateUncertaintyInMeters" <= 500)
          AND o."catalogNumber" IS NOT NULL
          AND isfinite(o."decimalLatitude") AND isfinite(o."decimalLongitude")
    """).fetchnumpy()
    morton = morton_codes(slim["lat"], slim["lon"])
    order = np.argsort(morton, kind="stable")
    morton = morton[order]
    rn, taxon_code, priority = (np.asarray(slim[c])[order] for c in ("rn", "code", "priority"))
    del slim, order
    print(f"[occurrence_tiles] {len(rn)} displayable rows  ({time.monotonic() - t0:.1f}s)")

    ranks: dict[str, np.ndarray] = {"rn": rn, "morton": morton}
    tier = np.full(len(rn), _NO_TIER, dtype=np.int8)
    for level in LEVELS:
        t_level = time.monotonic()
        group_of_taxon = pd.factorize(keys[key_column(level)])[0]
        zooms, thinned = rank_level(group_of_taxon[taxon_code], morton, priority)
        ranks[zoom_column(level)] = zooms
        tier[thinned] = np.minimum(tier[thinned], zooms[thinned])
        print(f"[occurrence_tiles] {level}: {int(thinned.sum())} rows thinned  ({time.monotonic() - t_level:.1f}s)")
    ranks["tier"] = tier

    present = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{source}')").fetchall()}
    variables = [lyr["id"] for lyr in load_layers() if lyr["id"] in present]
    base_cols = ["catalogNumber", "taxon_key", "decimalLatitude", "decimalLongitude"]
    copied = [*base_cols, *(c for c in (*MEDIA_COLS, *FILTER_COLS) if c in present), *variables]
    select = ", ".join([
        *(_NORMALIZED_LIST_SQL.format(c) if c in _LISTS else f'o."{c}"' for c in copied),
        *(f'k."{key_column(lv)}"' for lv in LEVELS),
        *(f'r."{zoom_column(lv)}"' for lv in LEVELS),
        "r.morton",
    ])

    t_write = time.monotonic()
    con.register("ranks", pd.DataFrame(ranks, copy=False))
    tmp = OCCURRENCE_TILES_FILE.with_suffix(".parquet.tmp")
    con.execute(f"""
        COPY (
            SELECT {select}
            FROM read_parquet('{source}', file_row_number=true) o
            JOIN ranks r ON o.file_row_number = r.rn
            JOIN taxon_keys k ON o.taxon_key = k.taxon_key
            ORDER BY r.tier, r.morton
        ) TO '{tmp.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 50000)
    """)
    con.close()
    tmp.replace(OCCURRENCE_TILES_FILE)
    print(
        f"[occurrence_tiles] wrote {OCCURRENCE_TILES_FILE}  variables={len(variables)}  "
        f"({time.monotonic() - t_write:.1f}s, total {time.monotonic() - t0:.1f}s)"
    )
    build_index()


if __name__ == "__main__":  # pragma: no cover
    main()
