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

import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import psutil

from util.occurrence_tiles import (
    FILTER_COLS,
    LEVELS,
    MAX_POINTS_PER_TILE,
    MAX_TILE_ZOOM,
    MEDIA_COLS,
    OCCURRENCE_TILES_FILE,
    ancestor_key_frame,
    cell_shift,
    key_column,
    morton_codes,
    zoom_column,
)
from util.stats import OCCURRENCES_FILE
from util.tiles import load_layers

_DUCKDB_SPILL_DIR = Path("data/tmp/duckdb_spill")
_DUCKDB_MAX_MEMORY_GB = 28

# Sorts after every real zoom: rows no thinned map ever needs early.
_NO_TIER = MAX_TILE_ZOOM + 1

# "Flowers | fruits" -> "|flowers|fruits|", so filtering on one value is a
# substring check instead of a split and trim per row per request.
_NORMALIZED_RCS_SQL = (
    "CASE WHEN trim(o.rcs) <> '' "
    "THEN '|' || regexp_replace(lower(trim(o.rcs)), '\\s*\\|\\s*', '|', 'g') || '|' END AS rcs"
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
        *(_NORMALIZED_RCS_SQL if c == "rcs" else f'o."{c}"' for c in copied),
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


if __name__ == "__main__":  # pragma: no cover
    main()
