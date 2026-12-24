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

Index
-----
Finding a tile's few hundred dots in the parquet file means unpacking dozens of
row groups. OCCURRENCE_INDEX_DIR therefore holds what the map needs of every row
as plain arrays, in the file's row order, and per level the row numbers sorted by
taxon: a tile of a taxon is then a few binary searches (see OccurrenceIndex).
Without an index that belongs to the file, the file itself is queried.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from config.config import load_config
from util.stats import ANNOTATION_COLUMNS, phenology_terms
from util.taxa import TaxonRecord, get_ancestors, load_catalog

CONFIG = load_config("global")

OCCURRENCE_TILES_FILE = (
    Path(os.environ.get("WHEREWILD_DATA_ROOT", "data")) / "taxonomy" / "occurrence_tiles.parquet"
)

OCCURRENCE_INDEX_DIR = OCCURRENCE_TILES_FILE.with_name("occurrence_tiles_index")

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
FILTER_COLS = ("level0Gid", "level1Gid", "level2Gid", "gbifRegion", "rcs", "eventTimestamp", *ANNOTATION_COLUMNS.values())

# Rows fed into on-the-fly stats for a filtered large taxon. The KDE itself
# subsamples to 100k, so this comfortably preserves its accuracy.
MAX_SAMPLE_ROWS = 200_000
# From this many rows on, a taxon is filtered with one answer for the whole file
# (see OccurrenceIndex.passing), which its tiles, summary and sample share.
_LARGE_TAXON_ROWS = 500_000
_PASSING_KEPT = 4  # a byte per row each
_BLOCK_ROWS = 2_000_000
_DUCKDB_MEMORY_LIMIT = "4GB"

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


def _slice_terms(slice_filter: dict) -> tuple[list, list[tuple[float, float]]]:
    """(classes, ranges) that a slice lets through; classes go first."""
    classes = slice_filter.get("class_values") or (
        [slice_filter["class_value"]] if "class_value" in slice_filter else []
    )
    bounds: list[tuple[float, float]] = []
    for r in [] if classes else slice_filter.get("ranges") or [slice_filter]:
        bounds += [(r["min"], 360.0), (0.0, r["max"])] if r.get("circular_wrap") else [(r["min"], r["max"])]
    return list(classes), bounds


def _slice_sql(slice_filter: dict) -> tuple[str, list]:
    """SQL twin of one util.stats.apply_chained_filters entry."""
    variable = slice_filter["variable"]
    if variable not in available_columns():
        return "FALSE", []
    column = f'"{variable}"::DOUBLE'
    classes, bounds = _slice_terms(slice_filter)
    if classes:
        return f"{column} IN ({', '.join('?' * len(classes))})", classes
    return f"({' OR '.join([f'{column} BETWEEN ? AND ?'] * len(bounds))})", [limit for pair in bounds for limit in pair]


@dataclass(frozen=True)
class OccurrenceFilters:
    location_col: str | None = None
    location: str | None = None
    phenology: str | None = None  # see util.stats.phenology_terms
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
            cols.update(column for column, _ in phenology_terms(self.phenology))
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
            # The build normalizes these to "|value|value|", so whole-value matching is a substring check.
            for column, value in phenology_terms(self.phenology):
                clauses.append(f'contains("{column}", ?)' if column in available_columns() else "?::VARCHAR IS NULL")
                params.append(f"|{value}|")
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
    if (index := _index()) is not None:
        return index.columns()
    with _load_lock:
        return _columns(OCCURRENCE_TILES_FILE.stat().st_mtime_ns)


def _source() -> str:
    return f"read_parquet('{OCCURRENCE_TILES_FILE.as_posix()}')"


_local = threading.local()
_database: duckdb.DuckDBPyConnection | None = None
_database_lock = threading.Lock()
# A map asks for dozens of tiles at once: the first ones must not all load the
# index and the footer, each with a copy of its own.
_load_lock = threading.RLock()


def _connection() -> duckdb.DuckDBPyConnection:
    """A connection of this thread's own to one shared database, which keeps the
    file's footer: parsing it takes longer than most queries, and request threads
    come and go."""
    global _database
    con = getattr(_local, "con", None)
    if con is None:
        with _database_lock:
            if _database is None:
                _database = duckdb.connect()
                _database.execute("SET threads=4")
                # Rather one failed request than a server out of memory
                _database.execute(f"SET memory_limit='{_DUCKDB_MEMORY_LIMIT}'")
            con = _database.cursor()
        con.execute("SET parquet_metadata_cache=true")
        _local.con = con
    return con


def file_fingerprint(path: Path) -> str:
    """Tells versions of a parquet file apart, also after copying: its footer
    has the offsets and statistics of everything in it."""
    size = path.stat().st_size
    with path.open("rb") as fh:
        fh.seek(max(0, size - (1 << 20)))
        return f"{size}-{hashlib.sha256(fh.read()).hexdigest()[:16]}"


class OccurrenceIndex:
    """What the map shows of every observation, as memory-mapped arrays.

    Rows are the parquet file's: sorted by (tier, morton), where a tier is the
    zoom from which any thinned taxon shows the row. A level's `rows` lists row
    numbers by taxon, ascending, so a taxon's rows within a tile are one slice
    per tier. Written by scripts/build_occurrence_tiles.py."""

    def __init__(self, directory: Path) -> None:
        self.meta = json.loads((directory / "meta.json").read_text())

        def load(name: str) -> np.ndarray:
            return np.load(directory / f"{name}.npy", mmap_mode="r")

        self.morton, self.catalog_number, self.lat, self.lon = (load(n) for n in ("morton", "catalog_number", "lat", "lon"))
        self.taxon, self.photo_id, self.url_pattern = (load(n) for n in ("taxon", "photo_id", "url_pattern"))
        self.attribution, self.license = load("attribution"), load("license")
        self.attribution_offsets, self.attribution_text = load("attribution_offsets"), load("attribution_text")
        self.priority, self.timestamp, self.has_timestamp = load("priority"), load("timestamp"), load("has_timestamp")
        self.filter_codes = {column: load(f"filter_{column}") for column in self.meta["filter_values"]}
        self.rows = {level: load(f"rows_{level}") for level in LEVELS}
        self.zooms = {level: load(f"zoom_{level}") for level in LEVELS}
        self.taxon_keys = np.array(self.meta["taxon_keys"], dtype=object)
        self.url_patterns, self.licenses = self.meta["url_patterns"], np.array([*self.meta["licenses"], None], dtype=object)
        self.tiers: list[tuple[int, int, int]] = [tuple(t) for t in self.meta["tiers"]]
        self.row_group_starts = np.array(self.meta["row_group_starts"], dtype=np.int64)
        self._parquet = threading.local()
        self._readers = ThreadPoolExecutor(4, thread_name_prefix="occurrence-values")
        self._passing: OrderedDict[str, np.ndarray] = OrderedDict()
        self._passing_lock = threading.Lock()

    def is_large(self, level: str, taxon_key: str) -> bool:
        first, last = self.meta["taxa"][level].get(taxon_key, (0, 0))
        return last - first > _LARGE_TAXON_ROWS

    def blocks(
        self, level: str, taxon_key: str, filters: OccurrenceFilters,
        morton_range: tuple[int, int] | None = None,
    ) -> Iterator[np.ndarray]:
        """The rows of a taxon that pass, in pieces that each are in morton order.
        All of them at once would be a gigabyte for a kingdom."""
        first, last = self.meta["taxa"][level].get(taxon_key, (0, 0))
        of_taxon = self.rows[level][first:last]
        large = self.is_large(level, taxon_key)
        passing = self.passing(filters) if large and filters.is_active() else None
        if not large and morton_range is None:
            yield self.matching(np.asarray(of_taxon, dtype=np.int64), filters)
            return
        for _, low, high in self.tiers:
            if morton_range is not None:
                inside = np.searchsorted(self.morton[low:high], np.array(morton_range, dtype=np.int64))
                low, high = low + int(inside[0]), low + int(inside[1])
            a, b = np.searchsorted(of_taxon, np.array([low, high], dtype=of_taxon.dtype)).tolist()
            for start in range(a, b, _BLOCK_ROWS):
                rows = np.asarray(of_taxon[start:min(start + _BLOCK_ROWS, b)])
                rows = (rows if passing is None else rows[passing[rows]]).astype(np.int64)
                yield rows if large else self.matching(rows, filters)

    def passing(self, filters: OccurrenceFilters) -> np.ndarray:
        """For every row of the file whether it passes. A map asks for dozens of
        tiles with the same filters, so the last few answers are kept."""
        key = repr(filters)
        with self._passing_lock:
            if key in self._passing:
                self._passing.move_to_end(key)
                return self._passing[key]
            n = len(self.morton)
            passing = np.empty(n, dtype=bool)
            ends = [*self.row_group_starts[1:].tolist(), n]

            def fill(span: tuple[int, int]) -> None:
                rows = np.arange(*span)
                passing[span[0]:span[1]] = False
                passing[self.matching(rows, filters)] = True

            list(self._readers.map(fill, zip(self.row_group_starts.tolist(), ends)))
            self._passing[key] = passing
            while len(self._passing) > _PASSING_KEPT:
                self._passing.popitem(last=False)
            return passing

    def find(self, level: str, taxon_key: str, start: int, end: int, max_zoom: int) -> tuple[np.ndarray, np.ndarray]:
        """(rows, zoom each appears at) of a taxon in a morton range, up to a zoom."""
        first, last = self.meta["taxa"][level].get(taxon_key, (0, 0))
        of_taxon = self.rows[level][first:last]
        # Only taxa this large are thinned, and those have nothing in later tiers.
        thinned = last - first > MAX_POINTS_PER_TILE
        found = []
        for tier, tier_first, tier_last in self.tiers:
            if thinned and tier > max_zoom:
                continue
            low, high = tier_first + np.searchsorted(self.morton[tier_first:tier_last], np.array([start, end], dtype=np.int64))
            if low < high:
                a, b = np.searchsorted(of_taxon, np.array([low, high], dtype=of_taxon.dtype))
                found.append(np.asarray(of_taxon[a:b]))
        rows = np.concatenate(found).astype(np.int64) if found else np.empty(0, dtype=np.int64)
        zooms = np.asarray(self.zooms[level][rows])
        visible = zooms <= max_zoom
        return rows[visible], zooms[visible]

    def matching(self, rows: np.ndarray, filters: OccurrenceFilters) -> np.ndarray:
        """The rows that pass, as OccurrenceFilters.to_sql has it."""
        def keep_codes(rows: np.ndarray, column: str, wanted: Callable[[str], bool]) -> np.ndarray:
            passing = np.array([wanted(v) for v in self.meta["filter_values"][column]] + [False])  # -1: no value
            return rows[passing[self.filter_codes[column][rows]]]

        if filters.location_col is not None:
            rows = keep_codes(rows, filters.location_col, lambda v: v == str(filters.location))
        if filters.phenology is not None:
            for column, value in phenology_terms(filters.phenology):
                if column not in self.filter_codes:
                    return rows[:0]
                rows = keep_codes(rows, column, lambda v, value=value: f"|{value}|" in v)
        if filters.start_ts is not None or filters.end_ts is not None:
            rows = rows[self.has_timestamp[rows]]
            times = self.timestamp[rows]
            keep = np.ones(len(rows), dtype=bool)
            if filters.start_ts is not None:
                keep &= times >= filters.start_ts
            if filters.end_ts is not None:
                keep &= times <= filters.end_ts
            rows = rows[keep]
        for slice_filter in filters.slices:
            if slice_filter["variable"] not in available_columns():
                return rows[:0]
            values = self.values(slice_filter["variable"], rows)
            classes, bounds = _slice_terms(slice_filter)
            if classes:
                keep = np.isin(values, np.array(classes, dtype=float))
            else:
                keep = np.zeros(len(rows), dtype=bool)
                for low, high in bounds:
                    keep |= (values >= low) & (values <= high)
            rows = rows[keep]
        return rows

    def _attribution_texts(self, codes: np.ndarray) -> list[str | None]:
        return [
            None if c < 0 else bytes(self.attribution_text[self.attribution_offsets[c]:self.attribution_offsets[c + 1]]).decode()
            for c in codes.tolist()
        ]

    def values(self, variable_id: str, rows: np.ndarray) -> np.ndarray:
        """A variable of some rows, from the parquet file."""
        out = np.full(len(rows), np.nan)
        order = np.argsort(rows, kind="stable")
        ordered = rows[order]
        groups = np.searchsorted(self.row_group_starts, ordered, side="right") - 1
        starts = np.flatnonzero(np.r_[True, groups[1:] != groups[:-1]][:len(groups)])

        def read(part: tuple[int, int, int]) -> None:
            group, a, b = part
            parquet = getattr(self._parquet, "file", None)
            if parquet is None:
                parquet = self._parquet.file = pq.ParquetFile(OCCURRENCE_TILES_FILE, metadata=self._metadata())
            column = parquet.read_row_group(group, columns=[variable_id], use_threads=False).column(0)
            out[order[a:b]] = column.to_numpy()[ordered[a:b] - self.row_group_starts[group]]

        parts = zip(groups[starts].tolist(), starts.tolist(), [*starts[1:].tolist(), len(rows)])
        # `passing` calls this from the readers themselves, for one group each.
        if len(starts) > 1:
            list(self._readers.map(read, parts))
        else:
            for part in parts:
                read(part)
        return out

    def columns(self) -> frozenset[str]:
        if not hasattr(self, "_columns"):
            self._columns = frozenset([*self._metadata().schema.names, *self.filter_codes])
        return self._columns

    def _metadata(self) -> pq.FileMetaData:
        with _database_lock:
            if not hasattr(self, "_footer"):
                self._footer = pq.read_metadata(OCCURRENCE_TILES_FILE)
        return self._footer

    def frame(self, rows: np.ndarray, variable_id: str | None) -> pd.DataFrame:
        """The columns query_tile returns, ordered by catalogNumber."""
        catalog_numbers = self.catalog_number[rows].astype(str)
        order = np.argsort(catalog_numbers, kind="stable")
        rows = rows[order]
        codes, inverse = np.unique(self.attribution[rows], return_inverse=True)
        df = pd.DataFrame({
            "catalogNumber": catalog_numbers[order].astype(object),
            "taxon_key": self.taxon_keys[self.taxon[rows]],
            "decimalLatitude": self.lat[rows],
            "decimalLongitude": self.lon[rows],
            "mediaUrl": np.array([
                None if p < 0 else self.url_patterns[p].replace("{}", str(i)) if i else self.url_patterns[p]
                for p, i in zip(self.url_pattern[rows].tolist(), self.photo_id[rows].tolist())
            ], dtype=object),
            "mediaAttribution": np.array([*self._attribution_texts(codes), None], dtype=object)[inverse],
            "mediaLicense": self.licenses[self.license[rows]],
        })
        if variable_id is not None and variable_id in available_columns():
            df["value"] = self.values(variable_id, rows)
        return df


@lru_cache(maxsize=1)
def _index_directory(mtime_ns: int) -> Path:
    # A directory per version of the file: while new data is being copied to
    # another machine, arrays of two versions never get mixed.
    return OCCURRENCE_INDEX_DIR / file_fingerprint(OCCURRENCE_TILES_FILE)


_open_index = lru_cache(maxsize=1)(OccurrenceIndex)


def _index() -> OccurrenceIndex | None:
    """None if there is no (complete) index of the file."""
    try:
        with _load_lock:
            return _open_index(_index_directory(OCCURRENCE_TILES_FILE.stat().st_mtime_ns))
    except FileNotFoundError:
        return None


def preload() -> None:
    """Get what the first map would otherwise wait for."""
    if is_available():
        available_columns()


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
    index = _index()
    if index is not None and filters.is_active():
        key = str(taxon["taxon_key"])
        if index.is_large(level, key):
            finest = _effective_zoom(z, DETAILS[-1])
            rows = np.concatenate([
                np.empty(0, dtype=np.int64),
                *(_winners_of_sorted(rows, index, finest) for rows in index.blocks(level, key, filters, (start, end))),
            ])
        else:
            rows = index.matching(index.find(level, key, start, end, MAX_TILE_ZOOM)[0], filters)
        chosen, counts = _winners(index.morton[rows], index.priority[rows], z, detail)
        return index.frame(rows[chosen], variable_id), counts
    if index is not None:
        rows, zooms = index.find(level, str(taxon["taxon_key"]), start, end, _effective_zoom(z, DETAILS[-1]))
        counts = [int((zooms <= _effective_zoom(z, d)).sum()) for d in DETAILS]
        return index.frame(rows[zooms <= _effective_zoom(z, _allowed_detail(detail, counts))], variable_id), counts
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

    chosen, counts = _winners(morton, priority, z, detail)
    return rn[chosen].astype(np.int64), counts


def _winners(morton: np.ndarray, priority: np.ndarray, z: int, detail: int) -> tuple[np.ndarray, list[int]]:
    """(positions of the rows to draw, count at each of DETAILS): per cell, the lowest priority."""
    def thin(among: np.ndarray, zoom: int) -> np.ndarray:
        if zoom == MAX_TILE_ZOOM:
            return among
        cells = morton[among] >> cell_shift(zoom)
        order = np.lexsort((priority[among], cells))
        first = np.ones(len(order), dtype=bool)
        first[1:] = cells[order][1:] != cells[order][:-1]
        return among[order[first]]

    # Cells nest, so every coarser winner is among the finer ones.
    by_detail: list[np.ndarray] = []
    left = np.arange(len(morton))
    for d in reversed(DETAILS):
        left = thin(left, _effective_zoom(z, d))
        by_detail.insert(0, left)
    counts = [len(w) for w in by_detail]
    return by_detail[_allowed_detail(detail, counts) - DETAILS.start], counts


def _winners_of_sorted(rows: np.ndarray, index: OccurrenceIndex, zoom: int) -> np.ndarray:
    """Per cell the row with the lowest priority, of rows in morton order."""
    if zoom == MAX_TILE_ZOOM or not len(rows):
        return rows
    cells, priority = index.morton[rows] >> cell_shift(zoom), index.priority[rows]
    starts = np.flatnonzero(np.r_[True, cells[1:] != cells[:-1]])
    lowest = np.minimum.reduceat(priority, starts)
    return rows[priority == np.repeat(lowest, np.diff(np.r_[starts, len(rows)]))]


def _summary_rows(index: OccurrenceIndex, level: str, taxon_key: str, filters: OccurrenceFilters) -> list[tuple]:
    """What summarize's query returns."""
    values = [*index.meta["filter_values"].get("rcs", []), None]  # -1: no value
    counts = np.zeros(len(values), dtype=np.int64)
    earliest, latest = np.inf, -np.inf
    for rows in index.blocks(level, taxon_key, filters):
        codes = index.filter_codes["rcs"][rows] if "rcs" in index.filter_codes else np.full(len(rows), -1)
        counts += np.bincount(np.where(codes < 0, len(values) - 1, codes), minlength=len(values))
        times = index.timestamp[rows][index.has_timestamp[rows]]
        if len(times):
            earliest, latest = min(earliest, times.min()), max(latest, times.max())
    limits = (earliest, latest) if earliest <= latest else (None, None)
    return [(value, count, *limits) for value, count in zip(values, counts.tolist()) if count]


def summarize(taxon: TaxonRecord, filters: OccurrenceFilters | None = None) -> dict:
    """Whole-taxon count, time range and phenology counts under `filters`."""
    filters = filters or OccurrenceFilters()
    level, scope_sql = _taxon_scope(taxon)
    key = str(taxon["taxon_key"])
    index = _index()
    if index is not None:
        rows = _summary_rows(index, level, key, filters)
    else:
        filter_sql, filter_params = filters.to_sql()
        rows = _connection().execute(
            f"""
            SELECT rcs, COUNT(*), MIN("eventTimestamp"), MAX("eventTimestamp")
            FROM {_source()} WHERE {scope_sql}{filter_sql}
            GROUP BY rcs
            """,
            [key, *filter_params],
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


def annotation_counts(taxon: TaxonRecord, filters: OccurrenceFilters | None = None) -> dict[str, dict[str, int]]:
    """util.stats.compute_annotation_counts of a whole taxon. Nothing without the index."""
    filters = filters or OccurrenceFilters()
    index = _index()
    columns = {n: c for n, c in ANNOTATION_COLUMNS.items() if index is not None and c in index.filter_codes}
    if not columns:
        return {}
    level, _ = _taxon_scope(taxon)
    values = {c: [None, *index.meta["filter_values"][c]] for c in columns.values()}
    shape = tuple(len(v) for v in values.values())
    # Observations per combination of all annotations, which few of them have
    combinations = np.zeros(np.prod(shape), dtype=np.int64)
    for rows in index.blocks(level, str(taxon["taxon_key"]), replace(filters, phenology=None)):
        code = np.zeros(len(rows), dtype=np.int64)
        for column in columns.values():
            code = code * len(values[column]) + index.filter_codes[column][rows] + 1  # -1: no value
        combinations += np.bincount(code, minlength=len(combinations))
    combinations = combinations.reshape(shape)

    terms = phenology_terms(filters.phenology) if filters.phenology is not None else []
    counts = {}
    for axis, (name, column) in enumerate(columns.items()):
        chosen = combinations
        for other_axis, other in enumerate(columns.values()):
            wanted = [f"|{value}|" for c, value in terms if c == other]
            if other_axis != axis and wanted:
                keep = np.array([v is not None and all(w in v for w in wanted) for v in values[other]])
                chosen = np.compress(keep, chosen, axis=other_axis).sum(axis=other_axis, keepdims=True)
        found: Counter = Counter()
        of_value = chosen.sum(axis=tuple(a for a in range(len(shape)) if a != axis))
        for text, count in zip(values[column], of_value.tolist()):
            for value in (text or "").strip("|").split("|") if count else ():
                if value:
                    found[value] += count
        if found:
            counts[name] = dict(found.most_common())
    return counts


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
    level, scope_sql = _taxon_scope(taxon)
    index = _index()
    if index is not None:
        return _sample_blocks(index, level, str(taxon["taxon_key"]), columns, filters, bounds, max_rows)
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


def _sample_blocks(
    index: OccurrenceIndex, level: str, taxon_key: str, columns: set[str], filters: OccurrenceFilters,
    bounds: tuple[float, float, float, float] | None, max_rows: int,
) -> tuple[pd.DataFrame, int]:
    """sample_rows, from the index."""
    share, total = 1_000_000, 0  # parts per million of the rows so far that are in `sample`
    sample = np.empty(0, dtype=np.int64)
    for rows in index.blocks(level, taxon_key, filters):
        if bounds is not None:
            lon, lat = index.lon[rows], index.lat[rows]
            rows = rows[(lon >= bounds[0]) & (lon <= bounds[2]) & (lat >= bounds[1]) & (lat <= bounds[3])]
        total += len(rows)
        sample = np.concatenate([sample, rows[index.priority[rows] % 1_000_000 < share]])
        while len(sample) > 4 * max_rows:  # what the final share keeps is well within the next one
            share //= 2
            sample = sample[index.priority[sample] % 1_000_000 < share]
    if total > max_rows:
        sample = sample[index.priority[sample] % 1_000_000 < max_rows * 1_000_000 // total]

    df = pd.DataFrame({
        "catalogNumber": index.catalog_number[sample].astype(str).astype(object),
        "decimalLatitude": index.lat[sample], "decimalLongitude": index.lon[sample],
    })
    for column in sorted((columns | filters.columns()) & available_columns()):
        if column == "eventTimestamp":
            df[column] = np.where(index.has_timestamp[sample], index.timestamp[sample], np.nan)
        elif column in index.filter_codes:
            df[column] = np.array([*index.meta["filter_values"][column], None], dtype=object)[index.filter_codes[column][sample]]
        else:
            df[column] = index.values(column, sample)
    return df, total


def ancestor_key_frame() -> pd.DataFrame:
    """One row per catalog taxon: taxon_key plus its key at each level."""
    rows = []
    for taxon_key, taxon in load_catalog().items():
        keys = level_keys(taxon)
        rows.append({"taxon_key": taxon_key, **{key_column(lv): keys.get(lv) for lv in LEVELS}})
    return pd.DataFrame(rows, columns=["taxon_key", *(key_column(lv) for lv in LEVELS)], dtype=object)
