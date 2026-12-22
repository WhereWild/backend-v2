# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Map-tile access to occurrences, for taxa too large to send in one response.

Reads data/taxonomy/occurrence_tiles.parquet, which
scripts/build_occurrence_tiles.py derives from occurrences.parquet.

Level of detail
---------------
Every tile is divided into 128x128 cells, and at a given zoom each cell shows at
most one observation (the one with the lowest catalogNumber hash). A tile
therefore never exceeds MAX_POINTS_PER_TILE points by default, whether it covers
a city park or the whole planet. Cells nest, so the winner of a cell is also the
winner of whichever child cell it falls in: zooming in only ever adds points,
and an isolated population always has a representative. From MAX_TILE_ZOOM on,
everything is shown.

The unfiltered winners are precomputed per taxonomic level (an observation can
be redundant on the Plantae map but the only dot for its species). Filters pick
winners at query time instead: thinning first and filtering second would make
rare matches vanish at low zoom.

Spatial lookup
--------------
"morton" is the observation's tile address at MORTON_ZOOM with x/y bits
interleaved, so any slippy-map tile is exactly one contiguous morton range.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from config.config import load_config
from util.stats import _get_connection
from util.taxa import TaxonRecord, get_ancestors, load_catalog

CONFIG = load_config("global")

OCCURRENCE_TILES_FILE = (
    Path(os.environ.get("WHEREWILD_DATA_ROOT", "data")) / "taxonomy" / "occurrence_tiles.parquet"
)

MAX_TILE_ZOOM = 16
_CELL_BITS = 7
MAX_POINTS_PER_TILE = 4**_CELL_BITS
MORTON_ZOOM = MAX_TILE_ZOOM + _CELL_BITS

# A tile can be asked for at the thinning of a zoom coarser or finer than its
# own. The client picks one detail for its whole view, to fit a dot budget.
DETAILS = range(-2, 5)
# Backstop for one response, however fine the detail asked for.
MAX_DETAILED_POINTS = 25_000

INFRA_LEVEL = "INFRA"
LEVELS: tuple[str, ...] = (
    "KINGDOM", "PHYLUM", "CLASS", "ORDER", "FAMILY", "GENUS", "SPECIES", INFRA_LEVEL,
)

MEDIA_COLS = ("mediaUrl", "mediaAttribution", "mediaLicense")
FILTER_COLS = ("level0Gid", "level1Gid", "level2Gid", "gbifRegion", "rcs", "eventTimestamp")

# Rows fed into on-the-fly stats for a filtered large taxon. The KDE itself
# subsamples to 100k, so this comfortably preserves its accuracy.
MAX_SAMPLE_ROWS = 200_000

_MAX_MERCATOR_LAT = 85.0511287798066


def key_column(level: str) -> str:
    return f"{level.lower()}Key"


def zoom_column(level: str) -> str:
    return f"{level.lower()}Zoom"


def level_for_rank(rank: str) -> str | None:
    if rank in CONFIG.subspecies_equivalents:
        return INFRA_LEVEL
    return rank if rank in LEVELS else None


def level_keys(taxon: TaxonRecord) -> dict[str, str]:
    """{level: taxon_key} for every map an observation of `taxon` belongs on.

    Above species, an observation identified only to that rank is left off its
    own taxon's map, matching how the rest of the API scopes those taxa
    (descendants only; see util.stats.collect_taxon_df).
    """
    keys: dict[str, str] = {}
    own_level = level_for_rank(taxon["rank"])
    if own_level in ("SPECIES", INFRA_LEVEL):
        keys[own_level] = str(taxon["taxon_key"])
    for ancestor in get_ancestors(taxon):
        level = level_for_rank(ancestor["rank"])
        if level is not None and level != INFRA_LEVEL:
            keys.setdefault(level, str(ancestor["taxon_key"]))
    return keys


def _spread_bits(values: np.ndarray) -> np.ndarray:
    v = values.astype(np.uint64)
    for shift, mask in (
        (16, 0x0000FFFF0000FFFF),
        (8, 0x00FF00FF00FF00FF),
        (4, 0x0F0F0F0F0F0F0F0F),
        (2, 0x3333333333333333),
        (1, 0x5555555555555555),
    ):
        v = (v | (v << np.uint64(shift))) & np.uint64(mask)
    return v


def interleave(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (_spread_bits(x) | (_spread_bits(y) << np.uint64(1))).astype(np.int64)


def morton_codes(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    n = 1 << MORTON_ZOOM
    lat_rad = np.radians(np.clip(lat, -_MAX_MERCATOR_LAT, _MAX_MERCATOR_LAT))
    x = np.floor((lon + 180.0) / 360.0 * n)
    y = np.floor((1.0 - np.arcsinh(np.tan(lat_rad)) / np.pi) / 2.0 * n)
    return interleave(np.clip(x, 0, n - 1), np.clip(y, 0, n - 1))


def tile_morton_range(z: int, x: int, y: int) -> tuple[int, int]:
    """Half-open [start, end) morton range covered by one slippy-map tile."""
    shift = 2 * (MORTON_ZOOM - z)
    prefix = int(interleave(np.array([x]), np.array([y]))[0])
    return prefix << shift, (prefix + 1) << shift


def cell_shift(z: int) -> int:
    """Bits to drop from a morton code to get its level-of-detail cell at zoom z."""
    return 2 * (MORTON_ZOOM - z - _CELL_BITS)


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------


def _slice_sql(slice_filter: dict) -> tuple[str, list]:
    """SQL twin of one util.stats.apply_chained_filters entry."""
    variable = slice_filter["variable"]
    if variable not in available_columns():
        return "FALSE", []
    column = f'"{variable}"::DOUBLE'
    classes = slice_filter.get("class_values") or (
        [slice_filter["class_value"]] if "class_value" in slice_filter else []
    )
    if classes:
        return f"{column} IN ({', '.join('?' * len(classes))})", list(classes)
    clauses: list[str] = []
    params: list = []
    for r in slice_filter.get("ranges") or [slice_filter]:
        bounds = [(r["min"], 360.0), (0.0, r["max"])] if r.get("circular_wrap") else [(r["min"], r["max"])]
        for low, high in bounds:
            clauses.append(f"{column} BETWEEN ? AND ?")
            params += [low, high]
    return f"({' OR '.join(clauses)})", params


@dataclass(frozen=True)
class OccurrenceFilters:
    location_col: str | None = None
    location: str | None = None
    phenology: str | None = None
    start_ts: int | None = None
    end_ts: int | None = None
    # Entries in util.stats.apply_chained_filters' shape, ANDed together.
    slices: tuple[dict, ...] = ()

    def is_active(self) -> bool:
        return bool(self.slices) or any(
            v is not None for v in (self.location_col, self.phenology, self.start_ts, self.end_ts)
        )

    def columns(self) -> set[str]:
        cols: set[str] = set()
        if self.location_col is not None:
            cols.add(self.location_col)
        if self.phenology is not None:
            cols.add("rcs")
        if self.start_ts is not None or self.end_ts is not None:
            cols.add("eventTimestamp")
        return cols

    def to_sql(self) -> tuple[str, list]:
        clauses: list[str] = []
        params: list = []
        if self.location_col is not None:
            clauses.append(f'"{self.location_col}" = ?')
            params.append(str(self.location))
        if self.phenology is not None:
            # The build normalizes rcs to "|value|value|", so whole-value matching is a substring check.
            clauses.append("contains(rcs, ?)")
            params.append(f"|{self.phenology}|")
        if self.start_ts is not None:
            clauses.append('"eventTimestamp" >= ?')
            params.append(self.start_ts)
        if self.end_ts is not None:
            clauses.append('"eventTimestamp" <= ?')
            params.append(self.end_ts)
        for slice_filter in self.slices:
            sql, slice_params = _slice_sql(slice_filter)
            clauses.append(sql)
            params += slice_params
        return "".join(f" AND {c}" for c in clauses), params


def is_available() -> bool:
    """False until the build stage has run against this data directory."""
    return OCCURRENCE_TILES_FILE.exists()


@lru_cache(maxsize=2)
def _columns(mtime_ns: int) -> frozenset[str]:
    rows = _connection().execute(f"DESCRIBE SELECT * FROM {_source()}").fetchall()
    return frozenset(r[0] for r in rows)


def available_columns() -> frozenset[str]:
    return _columns(OCCURRENCE_TILES_FILE.stat().st_mtime_ns)


def _source() -> str:
    return f"read_parquet('{OCCURRENCE_TILES_FILE.as_posix()}')"


def _connection():
    con = _get_connection()
    # Several tiles are requested at once, each on its own thread and
    # connection; uncapped, they'd oversubscribe every core against each other.
    con.execute("SET threads=2")
    # The footer describes every row group of 100+ columns; don't re-parse it per tile.
    con.execute("SET parquet_metadata_cache=true")
    return con


def _taxon_scope(taxon: TaxonRecord) -> tuple[str, str]:
    level = level_for_rank(taxon["rank"])
    if level is None:
        raise ValueError(f"no map level for rank {taxon['rank']!r}")
    return level, f'"{key_column(level)}" = ?'


def _effective_zoom(z: int, detail: int) -> int:
    return min(max(z + detail, 0), MAX_TILE_ZOOM)


def _allowed_detail(detail: int, counts: list[int]) -> int:
    """The detail asked for, or the finest below it that MAX_DETAILED_POINTS allows."""
    while detail > 0 and counts[detail - DETAILS.start] > MAX_DETAILED_POINTS:
        detail -= 1
    return detail


def query_tile(
    taxon: TaxonRecord, z: int, x: int, y: int,
    filters: OccurrenceFilters | None = None,
    variable_id: str | None = None,
    detail: int = 0,
) -> tuple[pd.DataFrame, list[int]]:
    """(observations to draw for one tile, how many there'd be at each of DETAILS).

    Rows are ordered by catalogNumber. A requested variable comes back as a
    "value" column; an unknown one is ignored.
    """
    filters = filters or OccurrenceFilters()
    level, scope_sql = _taxon_scope(taxon)
    start, end = tile_morton_range(z, x, y)
    where = f"{scope_sql} AND morton >= ? AND morton < ?"
    params: list = [str(taxon["taxon_key"]), start, end]

    cols = ["catalogNumber", "taxon_key", "decimalLatitude", "decimalLongitude", *MEDIA_COLS]
    select = ", ".join(f'"{c}"' for c in cols)
    if variable_id is not None and variable_id in available_columns():
        select += f', "{variable_id}" AS value'

    con = _connection()
    if filters.is_active():
        rows, counts = _filtered_winners(con, where, params, z, filters, detail)
        con.register("tile_winners", pd.DataFrame({"rn": rows if len(rows) else np.array([-1])}))
        try:
            df = con.execute(
                f"""
                SELECT {select} FROM {_source_with_row_numbers()}
                WHERE file_row_number IN (SELECT rn FROM tile_winners)
                ORDER BY "catalogNumber"
                """
            ).fetchdf()
        finally:
            con.unregister("tile_winners")
        return df, counts

    zoom = f'"{zoom_column(level)}"'
    by_zoom = dict(con.execute(
        f"SELECT {zoom}, COUNT(*) FROM {_source()} WHERE {where} AND {zoom} <= ? GROUP BY 1",
        [*params, _effective_zoom(z, DETAILS[-1])],
    ).fetchall())
    counts = [sum(n for zm, n in by_zoom.items() if zm <= _effective_zoom(z, d)) for d in DETAILS]
    df = con.execute(
        f'SELECT {select} FROM {_source()} WHERE {where} AND {zoom} <= ? ORDER BY "catalogNumber"',
        [*params, _effective_zoom(z, _allowed_detail(detail, counts))],
    ).fetchdf()
    return df, counts


def _source_with_row_numbers() -> str:
    return f"read_parquet('{OCCURRENCE_TILES_FILE.as_posix()}', file_row_number=true)"


def _filtered_winners(
    con, where: str, params: list, z: int, filters: OccurrenceFilters, detail: int,
) -> tuple[np.ndarray, list[int]]:
    """(file row numbers to draw, count at each of DETAILS), reading only narrow columns."""
    filter_sql, filter_params = filters.to_sql()
    finest = _effective_zoom(z, DETAILS[-1])
    source = f"FROM {_source_with_row_numbers()} WHERE {where}{filter_sql}"
    if finest == MAX_TILE_ZOOM:
        sql = f'SELECT file_row_number AS rn, morton, hash("catalogNumber") AS priority {source}'
    else:
        # Cells nest, so every coarser winner is among the finest ones.
        sql = f"""
            SELECT arg_min(file_row_number, hash("catalogNumber")) AS rn, MIN(morton) AS morton,
                   MIN(hash("catalogNumber")) AS priority
            {source} GROUP BY morton >> {cell_shift(finest)}
        """
    found = con.execute(sql, [*params, *filter_params]).fetchnumpy()
    rn, morton, priority = (np.asarray(found[c]) for c in ("rn", "morton", "priority"))

    def winners(d: int) -> np.ndarray:
        zoom = _effective_zoom(z, d)
        if zoom == MAX_TILE_ZOOM:
            return np.arange(len(rn))
        cells = morton >> cell_shift(zoom)
        order = np.lexsort((priority, cells))
        first = np.ones(len(order), dtype=bool)
        first[1:] = cells[order][1:] != cells[order][:-1]
        return order[first]

    by_detail = [winners(d) for d in DETAILS]
    counts = [len(w) for w in by_detail]
    chosen = by_detail[_allowed_detail(detail, counts) - DETAILS.start]
    return rn[chosen].astype(np.int64), counts


def summarize(taxon: TaxonRecord, filters: OccurrenceFilters | None = None) -> dict:
    """Whole-taxon count, time range and phenology counts under `filters`."""
    _, scope_sql = _taxon_scope(taxon)
    filter_sql, filter_params = (filters or OccurrenceFilters()).to_sql()
    rows = _connection().execute(
        f"""
        SELECT rcs, COUNT(*), MIN("eventTimestamp"), MAX("eventTimestamp")
        FROM {_source()} WHERE {scope_sql}{filter_sql}
        GROUP BY rcs
        """,
        [str(taxon["taxon_key"]), *filter_params],
    ).fetchall()
    phenology: dict[str, int] = {}
    for rcs, count, _, _ in rows:
        for part in (rcs or "").split("|"):
            name = part.strip().lower()
            if name:
                phenology[name] = phenology.get(name, 0) + count
    return {
        "count": sum(r[1] for r in rows),
        "min_timestamp": min((int(r[2]) for r in rows if r[2] is not None), default=None),
        "max_timestamp": max((int(r[3]) for r in rows if r[3] is not None), default=None),
        "phenology_counts": dict(sorted(phenology.items(), key=lambda kv: kv[1], reverse=True)),
    }


def sample_rows(
    taxon: TaxonRecord,
    columns: set[str],
    filters: OccurrenceFilters | None = None,
    bounds: tuple[float, float, float, float] | None = None,
    max_rows: int = MAX_SAMPLE_ROWS,
) -> tuple[pd.DataFrame, int]:
    """(rows, total matching) for a taxon: all rows if they fit, else a uniform sample.

    Sampled by catalogNumber hash, not by map zoom level: zoom levels are
    spatially even, so they'd overweight remote observations in any statistic.
    `bounds` is (min_lon, min_lat, max_lon, max_lat), shapely's order.
    """
    filters = filters or OccurrenceFilters()
    _, scope_sql = _taxon_scope(taxon)
    filter_sql, filter_params = filters.to_sql()
    where = scope_sql + filter_sql
    params: list = [str(taxon["taxon_key"]), *filter_params]
    if bounds is not None:
        where += ' AND "decimalLongitude" BETWEEN ? AND ? AND "decimalLatitude" BETWEEN ? AND ?'
        params += [bounds[0], bounds[2], bounds[1], bounds[3]]

    con = _connection()
    total = con.execute(f"SELECT COUNT(*) FROM {_source()} WHERE {where}", params).fetchone()[0]
    wanted = columns | filters.columns() | {"catalogNumber", "decimalLatitude", "decimalLongitude"}
    select = ", ".join(f'"{c}"' for c in sorted(wanted & available_columns()))
    if total > max_rows:
        where += ' AND hash("catalogNumber") % 1000000 < ?'
        params.append(max_rows * 1_000_000 // total)
    return con.execute(f"SELECT {select} FROM {_source()} WHERE {where}", params).fetchdf(), total


def ancestor_key_frame() -> pd.DataFrame:
    """One row per catalog taxon: taxon_key plus its key at each level."""
    rows = []
    for taxon_key, taxon in load_catalog().items():
        keys = level_keys(taxon)
        rows.append({"taxon_key": taxon_key, **{key_column(lv): keys.get(lv) for lv in LEVELS}})
    return pd.DataFrame(rows, columns=["taxon_key", *(key_column(lv) for lv in LEVELS)], dtype=object)
