# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Per-taxon summary statistics and density graphs for GIS layers.

For leaf-rank taxa, exact statistics are computed from the single
occurrence.parquet using pandas describe(). For non-leaf taxa, all
descendant parquets are streamed; a T-Digest accumulates quantile
estimates and a reservoir sample drives the KDE.

Outputs per taxon directory:
  summary_stats.parquet     — wide: one row per variable, metrics as columns
  categorical_stats.parquet — tall: (variable, metric, value) for nominal layers
  density_graph.parquet     — KDE curve rows for continuous layers
"""

from __future__ import annotations

import bisect
import json
import math
import os
import pickle
import re
import threading
from collections import Counter, OrderedDict
from collections.abc import Iterable, Iterator
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import shapely
from fastdigest import TDigest
from scipy.optimize import brentq as _brentq
from scipy.special import ive as _bessel_ive
from scipy.stats import circmean, circstd, circvar
from scipy.stats import entropy as _scipy_entropy
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from config.config import ValueType, load_config
from util.storage import ParquetStorage, atomic_write_parquet
from util.taxa import TaxonRecord, load_catalog
from util.ternary import build_ternary_density_grid, composition_group_members

CONFIG = load_config("global")

TREE_ROOT = Path(os.environ.get("WHEREWILD_DATA_ROOT", "data")) / "taxonomy" / "tree"
GLOBAL_STATS_DIR = Path(os.environ.get("WHEREWILD_DATA_ROOT", "data")) / "taxonomy" / "global"
OCCURRENCES_FILE = Path(os.environ.get("WHEREWILD_DATA_ROOT", "data")) / "taxonomy" / "occurrences.parquet"
CATALOG_NUMBER_INDEX_FILE = Path(os.environ.get("WHEREWILD_DATA_ROOT", "data")) / "taxonomy" / "catalog_number_index.parquet"
NUMERICAL_STATS_FILE = "numerical_stats.parquet"
NOMINAL_STATS_FILE = "nominal_stats.parquet"
ORDINAL_STATS_FILE = "ordinal_stats.parquet"
CIRCULAR_STATS_FILE = "circular_stats.parquet"
DENSITY_FILE = "density.parquet"
DENSITY_GRID_FILE = "density_grid.parquet"
PHENOLOGY_COUNTS_FILE = "phenology_counts.json"

_KDE_MAX_SAMPLES = 100_000
_KDE_N_POINTS = 128

# Non-layer columns required for filtering, deduplication, phenology, and indexing.
_OCC_BASE_COLS: frozenset[str] = frozenset({
    "catalogNumber",
    "obscured",
    "coordinateUncertaintyInMeters",
    "rcs",
    "eventTimestamp",
    "decimalLatitude",
    "decimalLongitude",
})


_conn_local = threading.local()


def _get_connection() -> duckdb.DuckDBPyConnection:
    """One DuckDB connection per thread, reused across calls.

    compute_taxon_stats runs once per taxon (hundreds of thousands at full
    scale) — opening a fresh connection every call was a real, measurable
    per-call cost multiplied by every taxon in the tree. STATS_WORKERS=1
    means this is single-threaded in the batch pipeline; in the live API
    each request thread gets its own connection, so no locking is needed.
    """
    conn = getattr(_conn_local, "conn", None)
    if conn is None:
        conn = duckdb.connect()
        _conn_local.conn = conn
    return conn


_schema_cache: dict[str, tuple[float, set[str]]] = {}

# Populated only for the run_stats() batch pass (see preload_stats_occurrence_cache
# below, called from scripts/process_tree.py) — never touched by
# collect_taxon_df or any other per-request/live-API code path, which must
# keep querying on demand.
#
# Every taxon in the tree walk — leaf, species, and non-leaf alike — was
# paying a fresh read_parquet(...) DuckDB query (_read_own_rows or
# _read_rows_for_keys), each with ~0.3-1s of fixed per-query overhead
# (query planning/binding) regardless of how little data it actually
# fetched: EXPLAIN ANALYZE on a single-taxon lookup showed the real
# row-group-pruned scan taking 0.03s out of a 0.35s total. At 187,581 taxa
# that overhead alone was the entire ~0.9 taxa/s bottleneck (vs ~15/s on
# the old per-taxon-file architecture, which paid no query-planning cost at
# all).
#
# Rather than loading the whole file into memory (rejected: at full scale
# the relevant column set is ~169 of the file's 179 columns, so this would
# be nearly the same size as the whole ~35GB file — the same OOM class
# fixed everywhere else in this pipeline today), this indexes each row
# group's taxon_key min/max from parquet metadata alone (no data read) and
# serves lookups from a small LRU cache of decompressed row groups. A
# taxon's rows normally live in exactly one ~50k-row group; occasionally
# two, when they straddle a boundary. Memory is bounded by
# _STATS_RG_CACHE_SIZE regardless of total file size.
_stats_rg_pf: pq.ParquetFile | None = None
_stats_rg_bounds: list[tuple[str, str]] | None = None  # (min, max) taxon_key per row group
_stats_rg_mins: list[str] | None = None  # same order, just the min values, for bisect
_stats_rg_columns: list[str] | None = None
# Row group -> (its quality-filtered rows, {taxon_key: slice of them}).
_stats_rg_cache: OrderedDict[int, tuple[pd.DataFrame, dict[str, slice]]] = OrderedDict()
# Taxa are processed in file order (see scripts/process_tree.py), so only the
# last few groups are ever needed again. A decoded group is ~100 MB.
_STATS_RG_CACHE_SIZE = 3


def _occurrences_schema_names() -> set[str]:
    """Column names in OCCURRENCES_FILE, cached and invalidated on mtime change.

    _select_cols used to call pq.read_schema on every single call — another
    per-taxon disk read multiplied across the whole tree.
    """
    try:
        mtime = OCCURRENCES_FILE.stat().st_mtime
    except OSError:
        return set()
    key = str(OCCURRENCES_FILE)
    cached = _schema_cache.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    names = set(pq.read_schema(OCCURRENCES_FILE).names)
    _schema_cache[key] = (mtime, names)
    return names


def _scope_taxon_keys(taxon: TaxonRecord, *, include_self: bool) -> list[str]:
    """taxon_keys of taxon's descendants (and optionally itself), from the in-memory catalog.

    Occurrence rows carry only taxon_key, not a path — a taxon's ancestry
    already lives once in the catalog, no reason to duplicate it onto every
    one of its rows — so subtree scoping is a membership check against this
    key set rather than a stored-path LIKE predicate.

    This does a full catalog scan, so it's only appropriate for genuinely
    broad/deep scopes (arbitrary non-leaf, non-species ranks via
    collect_taxon_df). The species case has its own cheap path — see
    _read_species_rows — since it's called once per species on every stats
    run and a full-catalog scan there would be O(species count * catalog
    size).
    """
    prefix = taxon["path"]
    catalog = load_catalog()
    if include_self:
        return [
            str(t["taxon_key"]) for t in catalog.values()
            if t["path"] == prefix or t["path"].startswith(prefix + "/")
        ]
    return [str(t["taxon_key"]) for t in catalog.values() if t["path"].startswith(prefix + "/")]


def _select_cols(columns: list[str] | None) -> str:
    """Column list for a SELECT, restricted to columns actually present in the
    file — callers pass in the full set of columns they might want (base cols
    + whatever GIS layers are being processed), but not every occurrence file
    necessarily has every optional base column populated yet."""
    if columns is None:
        return "*"
    existing = _occurrences_schema_names()
    present = [c for c in columns if c in existing]
    return ", ".join(f'"{c}"' for c in present)


def _row_groups_for_key(key: str) -> list[int]:
    """Row group indices whose [min, max] taxon_key range could contain key.

    Almost always exactly one; occasionally more, if a taxon's rows
    straddle a row-group boundary (or, rarely, span several small groups).
    _stats_rg_mins is sorted (the file is physically ORDER BY taxon_key),
    so bisect finds A candidate in O(log n) — but bisect_right lands on the
    *last* group whose min <= key, which is wrong when multiple groups
    share that same min (e.g. one taxon's rows split across several small
    groups all with min == max == key): walk backward first to find the
    true first candidate before scanning forward.
    """
    mins = _stats_rg_mins
    bounds = _stats_rg_bounds
    assert mins is not None
    assert bounds is not None
    i = max(0, bisect.bisect_right(mins, key) - 1)
    while i > 0 and bounds[i - 1][1] >= key:
        i -= 1
    result = []
    n = len(bounds)
    while i < n:
        lo, hi = bounds[i]
        if lo > key:
            break
        if hi >= key:
            result.append(i)
        i += 1
    return result


def _row_group_rows(rg_idx: int) -> tuple[pd.DataFrame, dict[str, slice]]:
    """One decoded row group, from the LRU cache when possible.

    Converted and filtered as a whole: doing either per taxon costs a few ms
    each time, however few rows the taxon has.
    """
    cached = _stats_rg_cache.get(rg_idx)
    if cached is not None:
        _stats_rg_cache.move_to_end(rg_idx)
        return cached
    assert _stats_rg_pf is not None
    df = _filter_df(_stats_rg_pf.read_row_group(rg_idx, columns=_stats_rg_columns).to_pandas())
    keys = df["taxon_key"].to_numpy(dtype=object)
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]]) if len(keys) else np.array([], dtype=int)
    spans = {keys[lo]: slice(lo, hi) for lo, hi in zip(starts, np.r_[starts[1:], len(keys)])}
    _stats_rg_cache[rg_idx] = (df, spans)
    if len(_stats_rg_cache) > _STATS_RG_CACHE_SIZE:
        _stats_rg_cache.popitem(last=False)
    return df, spans


def _own_quality_rows(taxon_key: str, layer_meta: dict[str, dict]) -> pd.DataFrame:
    """Quality-filtered rows of exactly this taxon (no descendants), with the
    base and layer columns. Uses the row-group index if it's loaded."""
    if _stats_rg_bounds is None:
        table = _read_own_rows(taxon_key, columns=[*_OCC_BASE_COLS, *layer_meta])
        return _filter_df(table.to_pandas())
    parts = []
    for rg_idx in _row_groups_for_key(taxon_key):
        df, spans = _row_group_rows(rg_idx)
        if taxon_key in spans:
            parts.append(df.iloc[spans[taxon_key]])
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts) if len(parts) > 1 else parts[0]


def _read_own_rows(taxon_key: str, columns: list[str] | None = None) -> pa.Table:
    """Rows for exactly this taxon (no descendants). Local storage only."""
    if not OCCURRENCES_FILE.exists():
        return pa.table({})
    col_list = _select_cols(columns)
    con = _get_connection()
    return con.execute(
        f'SELECT {col_list} FROM read_parquet(\'{OCCURRENCES_FILE.as_posix()}\') WHERE "taxon_key" = ?',
        [str(taxon_key)],
    ).to_arrow_table()


def _read_rows_for_keys(keys: list[str], columns: list[str] | None = None) -> pa.Table:
    col_list = _select_cols(columns)
    con = _get_connection()
    con.register("scope_keys", pa.table({"taxon_key": pa.array(keys, type=pa.string())}))
    return con.execute(
        f"SELECT {col_list} FROM read_parquet('{OCCURRENCES_FILE.as_posix()}') "
        'WHERE "taxon_key" IN (SELECT "taxon_key" FROM scope_keys)'
    ).to_arrow_table()


def preload_stats_occurrence_cache(layer_meta: dict[str, dict]) -> bool:
    """Index occurrences.parquet's row groups by taxon_key range (pure
    parquet metadata — no data read) so run_stats()'s batch tree walk can
    serve per-taxon lookups from a small LRU cache of decoded row groups
    instead of a fresh DuckDB query per taxon (see _own_quality_rows).

    Safe at any file size — unlike loading the whole file, memory is
    bounded by _STATS_RG_CACHE_SIZE regardless of total row count. Returns
    False only if the file doesn't exist or lacks per-row-group taxon_key
    statistics (e.g. an unsorted or exotically-written file) — callers
    then get the per-taxon query path. Call clear_stats_occurrence_cache when done (e.g. at the end
    of run_stats()).
    """
    global _stats_rg_pf, _stats_rg_bounds, _stats_rg_mins, _stats_rg_columns
    if not OCCURRENCES_FILE.exists():
        return False
    pf = pq.ParquetFile(OCCURRENCES_FILE)
    schema_names = set(pf.schema_arrow.names)
    if "taxon_key" not in schema_names:
        return False
    col_idx = pf.schema_arrow.get_field_index("taxon_key")
    bounds: list[tuple[str, str]] = []
    for i in range(pf.metadata.num_row_groups):
        stats = pf.metadata.row_group(i).column(col_idx).statistics
        if stats is None or stats.min is None:
            print("[stats cache] row group missing taxon_key statistics — skipping cache, using per-taxon queries")
            return False
        bounds.append((stats.min, stats.max))
    columns = ["taxon_key", *sorted(_OCC_BASE_COLS), *layer_meta]
    _stats_rg_pf = pf
    _stats_rg_bounds = bounds
    _stats_rg_mins = [lo for lo, _ in bounds]
    _stats_rg_columns = [c for c in columns if c in schema_names]
    _stats_rg_cache.clear()
    print(f"[stats cache] indexed {len(bounds):,} row groups, {len(_stats_rg_columns)} columns")
    return True


def clear_stats_occurrence_cache() -> None:
    global _stats_rg_pf, _stats_rg_bounds, _stats_rg_mins, _stats_rg_columns
    _stats_rg_pf = None
    _stats_rg_bounds = None
    _stats_rg_mins = None
    _stats_rg_columns = None
    _stats_rg_cache.clear()


_children_index_cache: tuple[dict, dict[str, list[str]]] | None = None


def _children_index(catalog: dict[str, TaxonRecord]) -> dict[str, list[str]]:
    """taxon_key -> direct child taxon_keys, built from the locally-imported
    (and test-patchable) load_catalog() reference.

    util.taxa.get_children() builds this same index from util.taxa's own
    module-level load_catalog(), which has its own independent lru_cache —
    it doesn't see a test's (or a rebuild run's) patched/reloaded catalog
    here. Rebuilding it locally, keyed by catalog object identity, keeps
    this correct while staying O(catalog size) once per catalog rather than
    O(species count * catalog size): the build only reruns when the catalog
    object actually changes, and compute_taxon_stats runs against one
    already-loaded catalog for the whole tree walk.
    """
    global _children_index_cache
    if _children_index_cache is not None and _children_index_cache[0] is catalog:
        return _children_index_cache[1]
    path_to_key = {t["path"]: k for k, t in catalog.items()}
    index: dict[str, list[str]] = {}
    for key, t in catalog.items():
        path = t["path"]
        if "/" not in path:
            continue
        parent_key = path_to_key.get(path.rsplit("/", 1)[0])
        if parent_key:
            index.setdefault(parent_key, []).append(key)
    _children_index_cache = (catalog, index)
    return index


def child_paths_of(taxon_key: str) -> list[str]:
    """The paths of a taxon's direct children."""
    catalog = load_catalog()
    return [catalog[key]["path"] for key in _children_index(catalog).get(str(taxon_key), [])]


def _read_species_rows(taxon: TaxonRecord, columns: list[str] | None = None) -> pa.Table:
    """Species + direct subspecies-equivalent children — a small, shallow set
    resolved via a locally-built children index (O(1) lookup after one O(catalog
    size) build), not a full catalog scan. Called once per species on every
    stats run, so this needs to stay cheap regardless of total catalog size."""
    if not OCCURRENCES_FILE.exists():
        return pa.table({})
    catalog = load_catalog()
    child_keys = _children_index(catalog).get(str(taxon["taxon_key"]), [])
    keys = [str(taxon["taxon_key"]), *child_keys]
    return _read_rows_for_keys(keys, columns=columns)


def _read_subtree_rows(
    taxon: TaxonRecord, *, include_self: bool, columns: list[str] | None = None
) -> pa.Table:
    """Rows for taxon's descendants (and optionally itself). Local storage only."""
    if not OCCURRENCES_FILE.exists():
        return pa.table({})
    keys = _scope_taxon_keys(taxon, include_self=include_self)
    if not keys:
        return pa.table({})
    return _read_rows_for_keys(keys, columns=columns)


def _read_subtree_rows_via_storage(
    storage: ParquetStorage, taxon: TaxonRecord, *, include_self: bool
) -> pa.Table | None:
    """Same scoping as _read_subtree_rows, but via the ParquetStorage abstraction
    (remote-mode fallback — no DuckDB, since B2/S3 credentials live in ParquetStorage,
    not a DuckDB connection). Reads the whole file then masks in Arrow."""
    if not storage.exists(OCCURRENCES_FILE):
        return None
    table = storage.read_table(OCCURRENCES_FILE)
    if "taxon_key" not in table.schema.names:
        return None
    keys = _scope_taxon_keys(taxon, include_self=include_self)
    if not keys:
        return None
    key_col = pc.cast(table.column("taxon_key"), pa.string())
    mask = pc.is_in(key_col, pa.array(keys, type=pa.string()))
    filtered = table.filter(mask)
    return filtered if filtered.num_rows > 0 else None


def apply_phenology_filter(df: pd.DataFrame, phenology: str) -> pd.DataFrame:
    """Keep rows where the rcs column contains phenology (pipe-separated match)."""
    if "rcs" not in df.columns:
        return df.iloc[0:0]
    pheno_lower = phenology.strip().lower()
    mask = df["rcs"].apply(
        lambda val: isinstance(val, str) and pheno_lower in {v.strip().lower() for v in val.split("|")}
    )
    return df.loc[mask]


def apply_timestamp_filter(
    df: pd.DataFrame,
    start_ts: int | None,
    end_ts: int | None,
) -> pd.DataFrame:
    """Keep rows whose eventTimestamp falls within [start_ts, end_ts]."""
    if "eventTimestamp" not in df.columns:
        return df
    col = pd.to_numeric(df["eventTimestamp"], errors="coerce")
    if start_ts is not None:
        df = df[col >= start_ts]
        col = col[col >= start_ts]
    if end_ts is not None:
        df = df[col <= end_ts]
    return df


# Same algorithm Google Maps/Mapbox use for compactly transmitting a
# sequence of coordinates — ~5 bytes per point at 5-decimal precision
# (~1.1m accuracy, plenty for filtering occurrence rows), versus ~20-40
# bytes for a raw JSON [lat, lon] pair. A drawn/uploaded region's vertices
# travel as a single query-string parameter (see the frontend's
# encodePolygonsParam), so this matters for request-size reasons the way
# it wouldn't for a POST body.
def decode_polyline(encoded: str, precision: int = 5) -> list[tuple[float, float]]:
    """Decodes one encoded-polyline ring into a list of (lat, lon) pairs."""
    factor = 10**precision
    coordinates: list[tuple[float, float]] = []
    index = lat = lon = 0
    length = len(encoded)
    while index < length:
        for is_lat in (True, False):
            shift = result = 0
            while True:
                if index >= length:
                    raise ValueError("truncated polyline")
                byte = ord(encoded[index]) - 63
                index += 1
                result |= (byte & 0x1F) << shift
                shift += 5
                if byte < 0x20:
                    break
            delta = ~(result >> 1) if result & 1 else (result >> 1)
            if is_lat:
                lat += delta
            else:
                lon += delta
        coordinates.append((lat / factor, lon / factor))
    return coordinates


_MAX_POLYGON_RINGS = 50
_MAX_POLYGON_RING_VERTICES = 2000
_MAX_POLYGON_PARAM_LENGTH = 40_000


def parse_polygon_param(polygon: str | None) -> BaseGeometry | None:
    """Parses the `polygon` query param — ';'-joined encoded-polyline rings,
    one per drawn/uploaded region (see the frontend's encodePolygonsParam)
    — into a single shapely geometry: the union of every ring, so multiple
    regions filter as "inside ANY of them", matching the client-side map
    filter's semantics (isPointInPolygon in speciesOccurrenceMapHelpers.ts).

    Only the outer ring of each region is used, same limitation as the
    client-side filter — there's no hole/subtraction support.

    Raises ValueError on malformed input or excessive size, so callers can
    turn that into a 400 instead of a 500.
    """
    if not polygon:
        return None
    if len(polygon) > _MAX_POLYGON_PARAM_LENGTH:
        raise ValueError("polygon parameter too long")
    encoded_rings = [r for r in polygon.split(";") if r]
    if not encoded_rings:
        return None
    if len(encoded_rings) > _MAX_POLYGON_RINGS:
        raise ValueError("too many polygon rings")
    polygons: list[ShapelyPolygon] = []
    for encoded_ring in encoded_rings:
        try:
            points = decode_polyline(encoded_ring)
        except (ValueError, IndexError) as exc:
            raise ValueError(f"invalid polygon encoding: {exc}") from exc
        if len(points) > _MAX_POLYGON_RING_VERTICES:
            raise ValueError("too many vertices in a polygon ring")
        if len(points) < 3:
            continue
        # decode_polyline returns (lat, lon); shapely wants (x, y) = (lon, lat).
        polygons.append(ShapelyPolygon([(lon, lat) for lat, lon in points]))
    if not polygons:
        return None
    return unary_union(polygons) if len(polygons) > 1 else polygons[0]


def apply_polygon_filter(df: pd.DataFrame, geometry: BaseGeometry) -> pd.DataFrame:
    """Keep rows whose (decimalLatitude, decimalLongitude) fall inside geometry.

    Vectorized (shapely.contains_xy over the full lat/lon arrays at once)
    rather than a per-row .apply — this runs on every request, same cost
    profile as the location/phenology/timestamp filters it's chained
    alongside.
    """
    if "decimalLatitude" not in df.columns or "decimalLongitude" not in df.columns:
        return df.iloc[0:0]
    lat = pd.to_numeric(df["decimalLatitude"], errors="coerce")
    lon = pd.to_numeric(df["decimalLongitude"], errors="coerce")
    valid = lat.notna() & lon.notna()
    mask = pd.Series(False, index=df.index)
    if valid.any():
        mask.loc[valid] = shapely.contains_xy(
            geometry, lon[valid].to_numpy(), lat[valid].to_numpy()
        )
    return df.loc[mask]


def numeric_range_mask(col: pd.Series, value_min: float, value_max: float, circular_wrap: bool) -> pd.Series:
    if circular_wrap:
        return col.between(value_min, 360.0, inclusive="both") | col.between(0.0, value_max, inclusive="both")
    return col.between(value_min, value_max, inclusive="both")


def apply_chained_filters(df: pd.DataFrame, filters: list[dict] | None) -> pd.DataFrame:
    """ANDs additional per-variable filters onto df, on top of whatever
    primary-variable/location/phenology/timestamp filtering the caller
    already applied. Each filter dict is one of:
      {'variable', 'class_value'} — exact categorical match (single class)
      {'variable', 'class_values'} — categorical match against ANY of a list
        of classes (OR within that one variable, e.g. Forest OR Grassland),
        ANDed against everything else same as the single-value case
      {'variable', 'min', 'max', 'circular_wrap'} — a single numeric range
      {'variable', 'ranges'} — numeric match against ANY of a list of
        {'min', 'max', 'circular_wrap'} ranges (OR within that one variable,
        e.g. a multi-selected histogram/KDE with two disjoint slices),
        ANDed against everything else same as the single-range case
    See main.py's _parse_extra_variable_filters, which builds these from the
    `extra` query param shared by the /slice, /class/:value/samples, and
    plain /environment/:variable_id (stats) endpoints. Supports chaining
    slices across multiple variables (e.g. elevation range AND a landcover
    class) without each variable needing its own dedicated endpoint."""
    for f in filters or []:
        variable_id = f["variable"]
        if variable_id not in df.columns:
            return df.iloc[0:0]
        col = pd.to_numeric(df[variable_id], errors="coerce")
        if "class_value" in f:
            df = df[col == f["class_value"]]
        elif "class_values" in f:
            df = df[col.isin(f["class_values"])]
        elif "ranges" in f:
            mask = pd.Series(False, index=df.index)
            for r in f["ranges"]:
                mask = mask | numeric_range_mask(col, r["min"], r["max"], r.get("circular_wrap", False))
            df = df[mask]
        else:
            df = df[numeric_range_mask(col, f["min"], f["max"], f.get("circular_wrap", False))]
        if df.empty:
            return df
    return df


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _layer_value_type(layer: dict) -> ValueType | None:
    try:
        return ValueType(layer.get("value_type", ""))
    except ValueError:
        return None


_legend_valid_ids_cache: dict[str, frozenset[int] | None] = {}

def _valid_class_ids(layer_id: str) -> frozenset[int] | None:
    """Return the set of valid class IDs from the legend file, or None if no legend exists."""
    if layer_id in _legend_valid_ids_cache:
        return _legend_valid_ids_cache[layer_id]
    base_id = re.sub(r'_(avg|sum|mode|mean|min|max)_\d+h$', '', layer_id)
    legend_path = Path("config/gis/legends") / f"{base_id}_legend.json"
    result: frozenset[int] | None = None
    if legend_path.exists():
        try:
            classes = json.loads(legend_path.read_text()).get("classes", [])
            result = frozenset(int(c["id"]) for c in classes if "id" in c)
        except Exception:
            pass
    _legend_valid_ids_cache[layer_id] = result
    return result


def _filter_to_known_classes(counts: Counter, layer_id: str) -> Counter:
    """Remove class IDs not present in the legend. Returns counts unchanged if no legend."""
    valid = _valid_class_ids(layer_id)
    if valid is None:
        return counts
    return Counter({k: v for k, v in counts.items() if k in valid})


def _is_discrete(layer: dict) -> bool:
    return layer.get("domain") == "discrete"


def compute_phenology_counts(df: pd.DataFrame) -> Counter:
    """Count occurrences per phenology value from the pipe-separated rcs column."""
    counts: Counter = Counter()
    if "rcs" not in df.columns:
        return counts
    for val in df["rcs"].dropna():
        if isinstance(val, str):
            for part in val.split("|"):
                part = part.strip().lower()
                if part:
                    counts[part] += 1
    return counts


def write_phenology_counts(taxon_dir: Path, counts: Counter) -> None:
    if not counts:
        return
    taxon_dir.mkdir(parents=True, exist_ok=True)
    (taxon_dir / PHENOLOGY_COUNTS_FILE).write_text(json.dumps(dict(counts)))


def read_phenology_counts(taxon_dir: Path) -> dict[str, int]:
    taxon_key = taxon_dir.name.rsplit("_", 1)[-1]
    global_path = GLOBAL_STATS_DIR / "phenology_counts.parquet"
    if global_path.exists():
        try:
            rows = pq.read_table(
                global_path,
                filters=[("taxon_key", "=", taxon_key)],
            ).to_pylist()
            if rows:
                return {r["phenology_value"]: r["count"] for r in rows}
        except Exception:
            pass
    # fallback: per-node numerical_stats metadata (pre-consolidation)
    p = taxon_dir / NUMERICAL_STATS_FILE
    if p.exists():
        try:
            meta = pq.read_schema(p).metadata or {}
            raw = meta.get(b"phenology_counts")
            if raw:
                return json.loads(raw)
        except Exception:
            pass
    # legacy JSON fallback
    p = taxon_dir / PHENOLOGY_COUNTS_FILE
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            pass
    return {}


def _filter_df(df: pd.DataFrame) -> pd.DataFrame:
    if "obscured" in df.columns:
        df = df[df["obscured"] == "No"]
    if "coordinateUncertaintyInMeters" in df.columns:
        col = df["coordinateUncertaintyInMeters"]
        df = df[col.isna() | (col <= 500)]
    return df


# ---------------------------------------------------------------------------
# Accumulators
#
# What a taxon hands to its parent. It holds the taxon's rows themselves
# ("sample", one array row per layer, one array column per observation) as long
# as there are at most _KDE_MAX_SAMPLES of them, so stats stay exact. Beyond
# that it keeps a uniform sample of that size for the density curves, plus
# T-Digests and sums over all rows for everything else.
#
# The sample is the rows with the lowest hash of their catalogNumber. That
# makes merging exact (the lowest of the lowest are the lowest) and a rebuild
# of unchanged data gives unchanged curves.
# ---------------------------------------------------------------------------

_ACC_FILE = ".acc"


def _class_counts(values: np.ndarray, layer_id: str) -> Counter:
    ids, counts = np.unique(values[np.isfinite(values)].astype(np.int64), return_counts=True)
    return _filter_to_known_classes(Counter(dict(zip(ids.tolist(), counts.tolist()))), layer_id)


def _df_to_acc(df: pd.DataFrame, layer_meta: dict[str, dict]) -> dict | None:
    """Accumulator holding all of df's rows, or None if df has no layer columns."""
    # Catalog order: accumulators from different processes must line up.
    vtypes = {c: _layer_value_type(layer) for c, layer in layer_meta.items() if c in df.columns}
    if not vtypes:
        return None
    numeric = [c for c, v in vtypes.items() if v in _NUMERIC_LIKE_TYPES]
    classed = [c for c, v in vtypes.items() if v in (ValueType.NOMINAL, ValueType.ORDINAL)]
    catalog_numbers = df["catalogNumber"].to_numpy(dtype=object)
    all_unique = len(set(catalog_numbers)) == len(catalog_numbers)

    def unique(missing: np.ndarray) -> int:
        # The tree's rows are always unique; an upload's may not be.
        return int((~missing).sum()) if all_unique else len(set(catalog_numbers[~missing]))

    block = _bulk_numeric_block(df, [*numeric, *classed]).T if vtypes else np.empty((0, len(df)))
    acc: dict = {
        "columns": numeric,
        "n": len(df),
        "sample": np.ascontiguousarray(block[:len(numeric)]),
        "priority": pd.util.hash_array(catalog_numbers),
        "unique": {c: unique(np.isnan(block[i])) for i, c in enumerate(numeric)},
        "digests": None,
        "circular_sums": None,
        "nominal": {}, "ordinal": {},
        "pheno": dict(compute_phenology_counts(df)),
    }
    for col, values in zip(classed, block[len(numeric):]):
        counts = _class_counts(values, col)
        if counts:
            acc[str(vtypes[col])][col] = {"counts": counts, "unique": unique(np.isnan(values))}
    return acc


def _merge_accs(accs: Iterable[dict], layer_meta: dict[str, dict], max_rows: float = _KDE_MAX_SAMPLES) -> dict | None:
    """Combine accumulators, keeping every row if there are at most max_rows.

    Takes them one at a time and thins as it goes, so accs can be a generator
    that loads each from disk only when its turn comes.
    """
    merged: dict | None = None
    rows: list[tuple[np.ndarray, np.ndarray]] = []
    held = 0
    undigested: list[np.ndarray] = []
    digests: dict[str, TDigest] = {}
    sums: dict[str, tuple[float, float, int]] = {}

    def digest_rows() -> None:
        if not undigested:
            return
        block = np.concatenate(undigested, axis=1)
        undigested.clear()
        part: dict[str, TDigest] = {}
        part_sums: dict[str, tuple[float, float, int]] = {}
        for col, values in zip(merged["columns"], block):
            values = values[np.isfinite(values)]
            if not values.size:
                continue
            if _layer_value_type(layer_meta[col]) == ValueType.CIRCULAR:
                part_sums[col] = _circular_sums(values)
            else:
                part[col] = TDigest()
                part[col].batch_update(values.tolist())
        add_digests(part, part_sums)

    def add_digests(part: dict[str, TDigest], part_sums: dict[str, tuple[float, float, int]]) -> None:
        for col, digest in part.items():
            if col in digests:
                digests[col].merge_inplace(digest)
            else:
                digests[col] = digest
        for col, new in part_sums.items():
            sums[col] = tuple(a + b for a, b in zip(sums.get(col, (0.0, 0.0, 0)), new))

    def thin_rows(limit: float) -> None:
        sample = np.concatenate([r for r, _ in rows], axis=1)
        priority = np.concatenate([p for _, p in rows])
        if len(priority) > limit:
            keep = np.sort(np.argpartition(priority, int(limit))[:int(limit)])
            sample, priority = sample[:, keep], priority[keep]
        rows[:] = [(sample, priority)]

    for acc in accs:
        if merged is None:
            merged = {"columns": acc["columns"], "n": 0, "unique": Counter(),
                      "nominal": {}, "ordinal": {}, "pheno": Counter()}
        elif acc["columns"] != merged["columns"]:
            raise ValueError("accumulators were built from different layer columns")
        merged["n"] += acc["n"]
        merged["unique"].update(acc["unique"])
        merged["pheno"].update(acc["pheno"])
        for kind in ("nominal", "ordinal"):
            for col, part in acc[kind].items():
                into = merged[kind].setdefault(col, {"counts": Counter(), "unique": 0})
                into["counts"].update(part["counts"])
                into["unique"] += part["unique"]
        if acc["digests"] is None:
            undigested.append(acc["sample"])
        else:
            add_digests(acc["digests"], acc["circular_sums"])
        rows.append((acc["sample"], acc["priority"]))
        held += len(acc["priority"])
        if held > 2 * max_rows:
            digest_rows()
            thin_rows(max_rows)
            held = len(rows[0][1])
    if merged is None:
        return None

    complete = merged["n"] <= max_rows and not digests and not sums
    if not complete:
        digest_rows()
    thin_rows(max_rows)
    merged["sample"], merged["priority"] = rows[0]
    merged["digests"] = None if complete else digests
    merged["circular_sums"] = None if complete else sums
    return merged


def _save_acc(taxon_dir: Path, acc: dict) -> None:
    taxon_dir.mkdir(parents=True, exist_ok=True)
    digests = acc["digests"]
    with open(taxon_dir / _ACC_FILE, "wb") as f:
        pickle.dump(
            {**acc, "digests": None if digests is None else {c: d.to_bytes() for c, d in digests.items()}},
            f, protocol=5,
        )


def _load_acc(taxon_dir: Path) -> dict | None:
    path = taxon_dir / _ACC_FILE
    if not path.exists():
        return None
    with open(path, "rb") as f:
        acc = pickle.load(f)
    if acc["digests"] is not None:
        acc["digests"] = {c: TDigest.from_bytes(b) for c, b in acc["digests"].items()}
    return acc


def delete_acc(taxon: TaxonRecord) -> None:
    """Drop a taxon's accumulator once its parent has used it."""
    (TREE_ROOT / taxon["path"] / _ACC_FILE).unlink(missing_ok=True)


def _circular_sums(values: np.ndarray) -> tuple[float, float, int]:
    rad = np.deg2rad(values)
    return float(np.sum(np.cos(rad))), float(np.sum(np.sin(rad))), len(values)


def _discrete_stats(values: np.ndarray, stats: dict) -> tuple[dict, dict]:
    """(stats with mode and entropy filled in, histogram density row) for a whole-number layer."""
    ids, counts = np.unique(values.astype(np.int64), return_counts=True)
    share = counts / counts.sum()
    bins = np.arange(ids[0], ids[-1] + 1)
    density = np.zeros(len(bins))
    density[ids - ids[0]] = share
    stats = {**stats, "mode": int(ids[np.argmax(counts)]), "entropy": float(-(share * np.log(share)).sum())}
    return stats, {
        "points": bins.astype(np.float64), "density": density,
        "min": float(ids[0]), "max": float(ids[-1]), "bandwidth": 0.0,
    }


def _write_stats_from_acc(target, taxon_key: str, acc: dict, layer_meta: dict[str, dict]) -> None:
    """Compute and write all of a taxon's stats from its accumulator."""
    numerical_stats: dict[str, dict] = {}
    circular_stats: dict[str, dict] = {}
    density_rows: list[dict] = []
    exact = acc["digests"] is None
    index = {c: i for i, c in enumerate(acc["columns"])}
    values_by_col = {}
    for col, i in index.items():
        values = acc["sample"][i]
        values = values[np.isfinite(values)]
        if values.size:
            values_by_col[col] = values

    def add_density(col: str, count: int, curve: dict) -> None:
        density_rows.append({
            "variable": col, "count": count, "sampleCount": len(values_by_col[col]),
            "pointCount": len(curve["points"]),
            **{k: curve[k] for k in ("points", "density", "min", "max", "bandwidth")},
        })

    linear = [c for c in values_by_col if _layer_value_type(layer_meta[c]) != ValueType.CIRCULAR]
    if exact:
        base = _batched_continuous_stats(acc["sample"][[index[c] for c in linear]], linear)
    else:
        base = {c: _continuous_stats_streaming(acc["digests"][c], 0, None) for c in linear}
    smooth = [c for c in linear if not _is_discrete(layer_meta[c])]
    curves = dict(zip(smooth, _gaussian_kde_curves(
        [values_by_col[c] for c in smooth],
        [_layer_value_type(layer_meta[c]) == ValueType.RATIO for c in smooth],
    )))
    for col in linear:
        stats = {**base[col], "unique_samples": acc["unique"][col], "mode": None, "entropy": None}
        if _is_discrete(layer_meta[col]):
            stats, curve = _discrete_stats(values_by_col[col], stats)
        else:
            curve = curves[col]
            if curve is not None:
                stats["mode"], stats["entropy"] = curve["mode"], curve["entropy"]
        if curve is not None:
            add_density(col, stats["count"], curve)
        numerical_stats[col] = stats

    for col, values in values_by_col.items():
        if _layer_value_type(layer_meta[col]) != ValueType.CIRCULAR:
            continue
        kde = build_density_curve(values, ValueType.CIRCULAR)
        cos_sum, sin_sum, n = _circular_sums(values) if exact else acc["circular_sums"][col]
        circular_stats[col] = _circ_stats_streaming(cos_sum, sin_sum, n, acc["unique"][col], kde)
        if kde:
            add_density(col, n, kde)

    nominal_entries: list[dict] = []
    for col, a in acc["nominal"].items():
        summary, _ = _nominal_stats(a["counts"], a["unique"])
        nominal_entries.extend(_nominal_cat_entries(col, layer_meta[col], a["counts"], summary))
    ordinal_entries: list[dict] = []
    for col, a in acc["ordinal"].items():
        stats = _ordinal_stats(a["counts"], a["unique"])
        ordinal_entries.extend(_ordinal_stat_entries(col, layer_meta[col], a["counts"], stats))

    density_grid_rows: list[dict] = []
    for group, cols in composition_group_members(layer_meta).items():
        if not all(c in values_by_col for c in cols):
            continue
        grid = build_ternary_density_grid(acc["sample"][[index[c] for c in cols]].T)
        if grid is not None:
            density_grid_rows.append({"variable": group, **grid})

    pheno_meta = {"phenology_counts": json.dumps(dict(acc["pheno"]))} if acc["pheno"] else None
    target.write_numerical(taxon_key, numerical_stats, pheno_meta)
    target.write_circular(taxon_key, circular_stats)
    target.write_nominal(taxon_key, nominal_entries)
    target.write_ordinal(taxon_key, ordinal_entries)
    target.write_density(taxon_key, density_rows)
    target.write_density_grid(taxon_key, density_grid_rows)


def _atomic_write(path: Path, table: pa.Table, custom_metadata: dict[str, str] | None = None) -> None:
    if custom_metadata:
        existing = table.schema.metadata or {}
        merged = {**existing, **{k.encode(): v.encode() for k, v in custom_metadata.items()}}
        table = table.replace_schema_metadata(merged)
    atomic_write_parquet(path, table)


# ---------------------------------------------------------------------------
# KDE / density curve
# ---------------------------------------------------------------------------

_FFT_GRID = 512  # fine grid the kernel is convolved on; a power of 2 for the FFT

_GAUSS_PEAK = 1.0 / math.sqrt(2.0 * math.pi)
# Values handled per step of _gaussian_kde_curves (~80 bytes of working memory each).
_KDE_BLOCK_VALUES = 4_000_000


def _kde_reach(bw: np.ndarray, atol: float = 1e-4) -> np.ndarray:
    """Distance at which a Gaussian kernel of bandwidth bw drops below atol."""
    ratio = atol * bw / _GAUSS_PEAK
    with np.errstate(divide="ignore", invalid="ignore"):
        reach = bw * np.sqrt(-2.0 * np.log(ratio)) + 1e-3
    return np.where(ratio < 1.0, reach, bw * 8.0)


def _gaussian_kde_curves(samples: list[np.ndarray], bounded_at_zero: list[bool]) -> list[dict | None]:
    """A density curve for each sample (finite values only); None for one with
    fewer than 2 values.

    Same method as KDEpy's FFTKDE (spread the values over a grid, convolve with
    the kernel by FFT), which this used to call once per layer, but for all
    layers of a taxon together: ~150 per taxon, so per-call overhead dominated.
    """
    out: list[dict | None] = [None] * len(samples)
    batch: list[int] = []
    size = 0
    for i, sample in enumerate(samples):
        if len(sample) < 2:
            continue
        if batch and size + len(sample) > _KDE_BLOCK_VALUES:
            _kde_batch(samples, bounded_at_zero, batch, out)
            batch, size = [], 0
        batch.append(i)
        size += len(sample)
    if batch:
        _kde_batch(samples, bounded_at_zero, batch, out)
    return out


def _kde_batch(samples: list[np.ndarray], bounded: list[bool], batch: list[int], out: list[dict | None]) -> None:
    n = np.array([len(samples[i]) for i in batch])
    starts = np.cumsum(n) - n
    flat = np.concatenate([samples[i] for i in batch])
    curve = np.repeat(np.arange(len(batch)), n)
    lo, hi = np.minimum.reduceat(flat, starts), np.maximum.reduceat(flat, starts)
    mean = np.add.reduceat(flat, starts) / n
    std = np.sqrt(np.add.reduceat((flat - mean[curve]) ** 2, starts) / (n - 1))

    # (Nearly) identical values: a narrow bump with some room around it.
    fallback = np.abs(flat[starts]) * 0.01
    bw = np.where(std < 1e-10, np.where(fallback > 0, fallback, 0.1), 1.06 * std * n ** -0.2)
    same = np.abs(hi - lo) <= 1e-9 * np.maximum(np.abs(lo), np.abs(hi))
    room = np.where(same, np.where(lo != 0, np.abs(lo) * 0.1, 1.0), 0.0)
    first, last = lo - room, hi + room

    # Reflection at 0: mirror the values below it so the curve isn't pulled
    # down at the boundary, then fold the two halves together.
    mirror = np.array([bounded[i] for i in batch]) & (first >= 0.0)
    grid_lo = np.where(mirror, -hi, lo)
    pad = np.maximum(0.05 * (hi - grid_lo), _kde_reach(bw))
    grid_lo = grid_lo - pad
    dx = (hi + pad - grid_lo) / (_FFT_GRID - 1)

    # Share each value between its two nearest grid points.
    pos = (flat - grid_lo[curve]) / dx[curve]
    cell = np.clip(pos.astype(np.int64), 0, _FFT_GRID - 2)
    frac = pos - cell
    cell += curve * _FFT_GRID
    size = len(batch) * _FFT_GRID
    mass = np.bincount(cell, 1.0 - frac, size) + np.bincount(cell + 1, frac, size)
    mass = mass.reshape(len(batch), _FFT_GRID)
    mass = np.where(mirror[:, None], (mass + mass[:, ::-1]) / 2, mass) / n[:, None]

    # Convolve; twice the grid length so nothing wraps around.
    lag = np.arange(2 * _FFT_GRID)
    lag = np.minimum(lag, 2 * _FFT_GRID - lag) * dx[:, None]
    kernel = np.where(lag <= _kde_reach(bw)[:, None], np.exp(-0.5 * (lag / bw[:, None]) ** 2), 0.0)
    kernel *= (_GAUSS_PEAK / bw)[:, None]
    fine = np.fft.irfft(np.fft.rfft(mass, 2 * _FFT_GRID) * np.fft.rfft(kernel), 2 * _FFT_GRID)[:, :_FFT_GRID]
    upper = fine[:, _FFT_GRID // 2:]
    area = (upper.sum(axis=1) - (upper[:, 0] + upper[:, -1]) / 2) * dx
    fine = np.where(mirror[:, None], fine / np.where(area > 0, area, 1.0)[:, None], fine)

    # Sample the output from the data's own minimum, not from 0: a species that
    # only grows where it's wet shouldn't get a curve reaching down to 0 mm.
    points = np.linspace(first, last, _KDE_N_POINTS, axis=1)
    at = (points - grid_lo[:, None]) / dx[:, None]
    at = np.clip(at, np.where(mirror, _FFT_GRID // 2, 0)[:, None], _FFT_GRID - 1)
    left = np.minimum(at.astype(np.int64), _FFT_GRID - 2)
    weight = at - left
    density = (np.take_along_axis(fine, left, 1) * (1 - weight)
               + np.take_along_axis(fine, left + 1, 1) * weight)
    density = np.maximum(density, 0.0)
    mode = np.take_along_axis(points, density.argmax(axis=1)[:, None], 1)[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        surprisal = np.where(density > 0, -density * np.log(density), 0.0)
    entropy = np.trapezoid(surprisal, points, axis=1)
    for j, i in enumerate(batch):
        out[i] = {
            "points": points[j], "density": density[j], "min": float(first[j]), "max": float(last[j]),
            "bandwidth": float(bw[j]), "mode": float(mode[j]),
            "entropy": float(entropy[j]) if math.isfinite(entropy[j]) else None,
        }


def _gaussian_kde_curve(values: np.ndarray, bounded_at_zero: bool = False) -> dict | None:
    """_gaussian_kde_curves for one sample, as plain lists."""
    curve = _gaussian_kde_curves([values], [bounded_at_zero])[0]
    if curve is None:
        return None
    del curve["entropy"]
    return {**curve, "points": curve["points"].tolist(), "density": curve["density"].tolist()}


def _von_mises_kde_curve(values_deg: np.ndarray) -> dict | None:
    if values_deg.size < 2:
        return None
    try:
        n = len(values_deg)
        values_rad = np.deg2rad(values_deg)
        cstd_rad = float(circstd(values_rad, high=2 * np.pi, low=0.0, nan_policy="omit"))
        if not np.isfinite(cstd_rad) or cstd_rad < 1e-6:
            return None
        h = max((4.0 / (3.0 * n)) ** 0.2 * cstd_rad, 0.05)
        grid_deg = np.linspace(0.0, 360.0, _KDE_N_POINTS, endpoint=False)
        # FFT-based circular KDE: bin on [0,360) grid, convolve with wrapped Gaussian.
        counts, _ = np.histogram(np.degrees(values_rad) % 360.0,
                                 bins=_FFT_GRID, range=(0.0, 360.0))
        bin_width_deg = 360.0 / _FFT_GRID
        freqs = np.fft.rfftfreq(_FFT_GRID, d=bin_width_deg)
        h_deg = np.degrees(h)
        kernel_fft = np.exp(-2.0 * math.pi ** 2 * freqs ** 2 * h_deg ** 2)
        density_fine = np.fft.irfft(np.fft.rfft(counts.astype(np.float64)) * kernel_fft)[:_FFT_GRID]
        density_fine = np.maximum(density_fine, 0.0)
        area = density_fine.sum() * bin_width_deg
        if area > 0:
            density_fine /= area
        fine_centers = np.linspace(0.0, 360.0, _FFT_GRID, endpoint=False)
        density = np.interp(grid_deg, fine_centers, density_fine)
        mode_deg = float(grid_deg[int(np.argmax(density))])
        return {
            "points": grid_deg.tolist(),
            "density": density.tolist(),
            "min": 0.0,
            "max": 360.0,
            "bandwidth": float(np.degrees(h)),
            "mode": mode_deg,
        }
    except Exception:
        return None


def build_density_curve(values: np.ndarray, value_type: ValueType) -> dict | None:
    """Build a density curve for the given values and value type.

    Returns a dict with points/density/min/max/bandwidth/mode, or None.
    """
    match value_type:
        case ValueType.RATIO:
            arr = np.asarray(values, dtype=float)
            arr = arr[np.isfinite(arr)]
            return _gaussian_kde_curve(arr, bounded_at_zero=True)
        case ValueType.INTERVAL:
            arr = np.asarray(values, dtype=float)
            arr = arr[np.isfinite(arr)]
            return _gaussian_kde_curve(arr)
        case ValueType.CIRCULAR:
            arr = np.asarray(values, dtype=float)
            arr = arr[np.isfinite(arr)]
            return _von_mises_kde_curve(arr)
        case _:
            return None
    return None


# ---------------------------------------------------------------------------
# Stats computation — circular
# ---------------------------------------------------------------------------

_CIRC_KW = dict(high=360.0, low=0.0, nan_policy="omit")


def _circ_stats_exact(series: pd.Series, unique_samples: int, kde: dict | None) -> dict:
    values = series.to_numpy(dtype=float)
    var_ = float(circvar(values, **_CIRC_KW))
    return {
        "count": int(series.size),
        "unique_samples": unique_samples,
        "circular_mean": float(circmean(values, **_CIRC_KW)),
        "rbar": 1.0 - var_,
        "circular_var": var_,
        "circular_std": float(circstd(values, **_CIRC_KW)),
        "mode": kde["mode"] if kde else None,
    }


def _circular_entropy(rbar: float) -> float:
    """Von Mises differential entropy on [0, 2π] from mean resultant length rbar.

    Uses exponentially scaled Bessel functions (ive) so the ratio and entropy
    formula stay numerically stable for arbitrarily large kappa.
    """
    if rbar <= 0.0:
        return math.log(2 * math.pi)   # uniform: maximum entropy
    if rbar >= 1.0 - 1e-9:
        return float("-inf")            # near-point-mass: kappa → ∞, entropy → -∞
    # ive(1,k)/ive(0,k) = I1(k)/I0(k) (exp(-k) cancels) — no overflow at large k.
    # A(κ) ≈ 1 - 1/(2κ) for large κ, so κ ≈ 1/(2*(1-rbar)).
    upper = max(1e6, 1.0 / (1.0 - rbar))
    try:
        kappa = _brentq(lambda k: _bessel_ive(1, k) / _bessel_ive(0, k) - rbar, 0.0, upper)
    except ValueError:
        return float("-inf")
    # log(2π·I0(κ)) - κ·rbar  =  log(2π) + log(ive(0,κ)) + κ·(1 - rbar)
    v = float(math.log(2 * math.pi) + math.log(_bessel_ive(0, kappa)) + kappa * (1.0 - rbar))
    return v if math.isfinite(v) else float("-inf")


def _circ_stats_streaming(
    cos_sum: float, sin_sum: float, n: int, unique_samples: int, kde: dict | None
) -> dict:
    xbar = cos_sum / n
    ybar = sin_sum / n
    # Clamp to 1.0: mathematically rbar can't exceed it, but floating-point
    # error on a near-unanimous direction can push it a hair over, which
    # then feeds log() a value > 1 and sqrt() a negative one below.
    rbar = min(float(np.sqrt(xbar ** 2 + ybar ** 2)), 1.0)
    mean_deg = float(np.degrees(np.arctan2(ybar, xbar)) % 360.0)
    var_ = 1.0 - rbar
    std_deg = float(np.degrees(np.sqrt(-2.0 * np.log(max(rbar, 1e-10)))))
    return {
        "count": n,
        "unique_samples": unique_samples,
        "circular_mean": mean_deg,
        "rbar": rbar,
        "circular_var": var_,
        "circular_std": std_deg,
        "mode": kde["mode"] if kde else None,
        "entropy": _circular_entropy(rbar),
    }


# ---------------------------------------------------------------------------
# Stats computation — exact (leaf taxa)
# ---------------------------------------------------------------------------

def _continuous_stats_exact(
    values: np.ndarray, unique_samples: int, kde: dict | None, *, discrete: bool = False,
) -> dict:
    """Exact continuous stats via numpy (faster than pd.describe for small arrays)."""
    q10, q25, q50, q75, q90 = np.percentile(values, [10, 25, 50, 75, 90])
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    if not math.isfinite(std):
        std = 0.0
    if discrete:
        counts = np.unique(np.asarray(values).astype(np.int64), return_counts=True)[1]
        entropy_val: float | None = float(_scipy_entropy(counts)) if len(counts) else None
    elif kde is not None:
        xs = np.array(kde["points"])
        dens = np.array(kde["density"])
        mask = dens > 0
        entropy_val = float(-np.trapezoid(dens[mask] * np.log(dens[mask]), xs[mask]))
        if not math.isfinite(entropy_val):
            entropy_val = None
    else:
        entropy_val = None
    return {
        "count": len(values),
        "unique_samples": unique_samples,
        "min": float(values.min()),
        "10th_percentile": float(q10),
        "25th_percentile": float(q25),
        "median": float(q50),
        "75th_percentile": float(q75),
        "90th_percentile": float(q90),
        "max": float(values.max()),
        "mean": mean,
        "std": std,
        "variance": std ** 2,
        "iqr": float(q75 - q25),
        "10_90_range": float(q90 - q10),
        "range": float(values.max() - values.min()),
        "mode": kde["mode"] if kde else None,
        "entropy": entropy_val,
    }


# ---------------------------------------------------------------------------
# Stats computation — streaming (non-leaf taxa)
# ---------------------------------------------------------------------------

def _continuous_stats_streaming(digest: TDigest, unique_samples: int, kde: dict | None) -> dict:
    """Approximate continuous stats from a T-Digest accumulator."""
    q10 = float(digest.quantile(0.10))
    q25 = float(digest.quantile(0.25))
    q75 = float(digest.quantile(0.75))
    q90 = float(digest.quantile(0.90))
    return {
        "count": int(digest.n_values),
        "unique_samples": unique_samples,
        "min": float(digest.min()),
        "10th_percentile": q10,
        "25th_percentile": q25,
        "median": float(digest.quantile(0.50)),
        "75th_percentile": q75,
        "90th_percentile": q90,
        "max": float(digest.max()),
        "mean": float(digest.mean()),
        "std": float(digest.std()),
        "variance": float(digest.std()) ** 2,
        "iqr": float(digest.iqr()),
        "10_90_range": q90 - q10,
        "range": float(digest.max() - digest.min()),
        "mode": kde["mode"] if kde else None,
    }


# ---------------------------------------------------------------------------
# Stats computation — ordinal
# ---------------------------------------------------------------------------

def _ordinal_quantile(counts: Counter, p: float) -> float:
    """Exact pth quantile from a Counter of integer class IDs."""
    total = sum(counts.values())
    if total == 0:
        return float(min(counts))
    target = p * total
    cum = 0
    for val in sorted(counts):
        cum += counts[val]
        if cum >= target:
            return float(val)
    return float(max(counts))


def _ordinal_stats(counts: Counter, unique_samples: int) -> dict:
    """Ordinal summary stats: ordered quantiles + nominal distribution metrics."""
    total = sum(counts.values())
    if total == 0:
        return {}
    probs = np.array([counts[k] / total for k in sorted(counts)], dtype=float)
    entropy = float(_scipy_entropy(probs))
    mode_cls = counts.most_common(1)[0][0]

    def q(p: float) -> float:
        return _ordinal_quantile(counts, p)

    return {
        "count": total,
        "unique_samples": unique_samples,
        "total_samples": total,
        "unique_classes": len(counts),
        "entropy": entropy,
        "mode": float(mode_cls),
        "10th_percentile": q(0.10),
        "25th_percentile": q(0.25),
        "median": q(0.50),
        "75th_percentile": q(0.75),
        "90th_percentile": q(0.90),
    }


def _ordinal_stat_entries(layer_id: str, layer: dict, counts: Counter, stats: dict) -> list[dict]:
    """All ordinal_stats.parquet tall rows for one variable: quantile metrics + class fractions."""
    total = stats["total_samples"]
    entries: list[dict] = []
    for metric in (
        "count", "unique_samples", "total_samples", "unique_classes", "entropy",
        "mode", "10th_percentile", "25th_percentile", "median", "75th_percentile", "90th_percentile",
    ):
        entries.append({"variable": layer_id, "metric": metric, "value": float(stats[metric])})
    for cls_id, count in counts.items():
        entries.append({"variable": layer_id, "metric": f"class_{cls_id}", "value": count / total if total else 0.0})
    for cls_id in _valid_class_ids(layer_id) or ():
        if cls_id not in counts:
            entries.append({"variable": layer_id, "metric": f"class_{cls_id}", "value": 0.0})
    return entries


# ---------------------------------------------------------------------------
# Stats computation — nominal
# ---------------------------------------------------------------------------

def _nominal_stats(counts: Counter, unique_samples: int) -> tuple[dict, list[dict]]:
    """Nominal summary stats + sorted class distribution."""
    total = sum(counts.values())
    if total == 0:
        return {}, []
    fractions = {k: v / total for k, v in counts.items()}
    probs = np.array(list(fractions.values()), dtype=float)
    entropy = float(_scipy_entropy(probs))
    mode_cls = counts.most_common(1)[0][0]
    summary = {
        "unique_samples": unique_samples,
        "total_samples": total,
        "unique_classes": len(counts),
        "entropy": entropy,
        "mode": mode_cls,
    }
    distribution = sorted(
        [{"class_id": k, "fraction": v} for k, v in fractions.items()],
        key=lambda e: -e["fraction"],
    )
    return summary, distribution


def _nominal_cat_entries(layer_id: str, layer: dict, counts: Counter, summary: dict) -> list[dict]:
    # No zero-expansion here: only classes a taxon actually has observations
    # in get a class_{id} row. Taxa with zero presence in a given class are
    # synthesized at query time in util/rankings.py (via the total_samples
    # column, always written below) rather than materialized per class —
    # for a high-cardinality legend like ecoregions (847 classes) that keeps
    # nominal_stats.parquet at O(taxa) instead of O(taxa * classes).
    total = summary["total_samples"]
    entries: list[dict] = [
        {"variable": layer_id, "metric": "unique_samples", "value": float(summary["unique_samples"])},
        {"variable": layer_id, "metric": "total_samples",  "value": float(total)},
        {"variable": layer_id, "metric": "unique_classes", "value": float(summary["unique_classes"])},
        {"variable": layer_id, "metric": "entropy",        "value": float(summary["entropy"])},
        {"variable": layer_id, "metric": "mode",           "value": float(summary["mode"])},
    ]
    for cls_id, count in counts.items():
        fraction = count / total if total else 0.0
        entries.append({"variable": layer_id, "metric": f"class_{cls_id}", "value": fraction})
    return entries


# ---------------------------------------------------------------------------
# Write helpers
# ---------------------------------------------------------------------------

def _write_stats_frame(path: Path, stats: dict[str, dict], custom_metadata: dict[str, str] | None = None) -> None:
    if not stats:
        return
    frame = pd.DataFrame.from_dict(stats, orient="index")
    frame.index.name = "variable"
    frame = frame.reset_index()
    _atomic_write(path, pa.Table.from_pandas(frame, preserve_index=False), custom_metadata)


def _write_nominal_stats(directory: Path, entries: list[dict]) -> None:
    if not entries:
        return
    frame = pd.DataFrame(entries)
    _atomic_write(directory / NOMINAL_STATS_FILE, pa.Table.from_pandas(frame, preserve_index=False))


def _write_ordinal_stats(directory: Path, entries: list[dict]) -> None:
    if not entries:
        return
    frame = pd.DataFrame(entries)
    _atomic_write(directory / ORDINAL_STATS_FILE, pa.Table.from_pandas(frame, preserve_index=False))


def _write_density(directory: Path, rows: list[dict]) -> None:
    if not rows:
        return
    table = pa.Table.from_pylist(rows)
    _atomic_write(directory / DENSITY_FILE, table)


def _write_density_grid(directory: Path, rows: list[dict]) -> None:
    if not rows:
        return
    table = pa.Table.from_pylist(rows)
    _atomic_write(directory / DENSITY_GRID_FILE, table)


# ---------------------------------------------------------------------------
# Stats output targets
#
# Two implementations of the same write_* interface, so the actual stats
# computation (_process_leaf_df / _write_stats_from_acc) doesn't need to know
# which one it's writing to:
#   - _DirStatsTarget: one small file per stat type under a given directory —
#     the upload pipeline's self-contained-archive behavior, unchanged.
#   - StatsSink: the taxonomy tree pipeline's target — every taxon in a batch
#     (one tree depth level) streams into shared per-type parquet chunks
#     instead of writing its own per-taxon-directory files.
# ---------------------------------------------------------------------------

class _DirStatsTarget:
    def __init__(self, directory: Path):
        self.directory = directory

    def write_numerical(self, taxon_key: str, stats: dict[str, dict], pheno_meta: dict | None = None) -> None:
        if not stats:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        _write_stats_frame(self.directory / NUMERICAL_STATS_FILE, stats, pheno_meta)

    def write_circular(self, taxon_key: str, stats: dict[str, dict]) -> None:
        if not stats:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        _write_stats_frame(self.directory / CIRCULAR_STATS_FILE, stats)

    def write_nominal(self, taxon_key: str, entries: list[dict]) -> None:
        if not entries:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        _write_nominal_stats(self.directory, entries)

    def write_ordinal(self, taxon_key: str, entries: list[dict]) -> None:
        if not entries:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        _write_ordinal_stats(self.directory, entries)

    def write_density(self, taxon_key: str, rows: list[dict]) -> None:
        if not rows:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        _write_density(self.directory, rows)

    def write_density_grid(self, taxon_key: str, rows: list[dict]) -> None:
        if not rows:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        _write_density_grid(self.directory, rows)


def _list_array(arrays: list) -> pa.ListArray:
    offsets = np.cumsum([0, *(len(a) for a in arrays)], dtype=np.int32)
    return pa.ListArray.from_arrays(pa.array(offsets), pa.array(np.concatenate(arrays), type=pa.float64()))


def _row_columns(taxon_key: str, rows: list[dict]) -> dict:
    """Table columns for one taxon's rows (all with the same fields). Going
    through pandas or from_pylist costs ms per taxon."""
    columns: dict = {"taxon_key": [taxon_key] * len(rows)}
    for field in rows[0]:
        values = [r[field] for r in rows]
        columns[field] = _list_array(values) if field in ("points", "density") else values
    return columns


def _stats_columns(taxon_key: str, stats: dict[str, dict]) -> dict:
    """Table columns for one taxon's {variable: {metric: value}}."""
    fields = dict.fromkeys(f for s in stats.values() for f in s)
    return {
        "taxon_key": [taxon_key] * len(stats),
        "variable": list(stats),
        **{f: [s.get(f) for s in stats.values()] for f in fields},
    }


class StatsSink:
    """Buffers one tree-depth level's computed stats into shared per-type
    staged parquet chunks (one streaming ParquetWriter per type, opened on
    first write and closed when the level finishes), keyed by taxon_key —
    replacing one-file-per-taxon-directory output. scripts/process_tree.py
    creates one sink per level and sorts all levels' chunks into the final
    global stats files once the whole stats pass completes.
    """

    # Rows buffered per kind before an actual write_table() call. Every
    # write_numerical/write_circular/etc. call was writing straight to
    # ParquetWriter — a fresh row group (often just 1-170 rows, one per
    # taxon) on every single taxon. py-spy sampling profiling showed
    # write_table as the single largest identifiable hotspot once the
    # occurrence-lookup bottleneck was fixed (~7.4% of total time on its
    # own) — the same "many tiny row groups" cost already fixed on the read
    # side elsewhere in this pipeline, just on the write side here. Batching
    # amortizes write_table's fixed per-call overhead (schema/stats
    # bookkeeping, row group finalization) across many taxa instead of one.
    _BATCH_ROWS = 20_000

    def __init__(self, staging_dir: Path, level_id: str):
        self._staging_dir = staging_dir
        self._level_id = level_id
        self._writers: dict[str, pq.ParquetWriter] = {}
        self._buffers: dict[str, list[pa.Table]] = {}
        self._buffer_rows: dict[str, int] = {}
        self._lock = threading.Lock()

    def _write(self, kind: str, table: pa.Table) -> None:
        if table.num_rows == 0:
            return
        with self._lock:
            self._buffers.setdefault(kind, []).append(table)
            self._buffer_rows[kind] = self._buffer_rows.get(kind, 0) + table.num_rows
            if self._buffer_rows[kind] >= self._BATCH_ROWS:
                self._flush_locked(kind)

    def _flush_locked(self, kind: str) -> None:
        """Concatenate and write out kind's buffered tables. Caller holds self._lock."""
        tables = self._buffers.get(kind)
        if not tables:
            return
        # permissive: a backstop against any other column hitting the same
        # all-None -> null-vs-double dtype mismatch as "mode" (see
        # write_numerical/write_circular) across different taxa's tables
        # landing in the same batch, for columns not explicitly audited.
        batch = pa.concat_tables(tables, promote_options="permissive")
        writer = self._writers.get(kind)
        if writer is None:
            out_dir = self._staging_dir / kind
            out_dir.mkdir(parents=True, exist_ok=True)
            writer = pq.ParquetWriter(out_dir / f"{self._level_id}.parquet", batch.schema)
            self._writers[kind] = writer
        writer.write_table(batch)
        self._buffers[kind] = []
        self._buffer_rows[kind] = 0

    def write_numerical(self, taxon_key: str, stats: dict[str, dict], pheno_meta: dict | None = None) -> None:
        if stats:
            columns = _stats_columns(taxon_key, stats)
            # Same "mode" all-None -> object/null dtype risk as write_circular
            # (mode_val = counts.most_common(1)[0][0] if counts else None) —
            # forces float64 so a taxon with no discrete-mode data doesn't
            # break this level's ParquetWriter schema for every taxon after it.
            if "mode" in columns:
                columns["mode"] = pa.array(columns["mode"], type=pa.float64())
            self._write("numerical_stats", pa.table(columns))
        if pheno_meta:
            counts = json.loads(pheno_meta["phenology_counts"])
            if counts:
                rows = [{"taxon_key": taxon_key, "phenology_value": k, "count": v} for k, v in counts.items()]
                self._write("phenology_counts", pa.Table.from_pylist(rows))

    def write_circular(self, taxon_key: str, stats: dict[str, dict]) -> None:
        if not stats:
            return
        columns = _stats_columns(taxon_key, stats)
        # "mode" is None whenever a variable's KDE couldn't be computed (see
        # _circ_stats_exact/_circ_stats_streaming) — if that happens to be
        # true for every row in this taxon's table, Arrow infers type `null`
        # instead of `double`. The very first taxon this
        # ParquetWriter (one per tree level, see _write) ever sees fixes its
        # schema; every later taxon must match exactly, so a `null`-typed
        # "mode" column here breaks the write the moment it's a different
        # type than whatever the level's first taxon happened to have.
        # Confirmed in practice: repeated "Table schema does not match
        # schema used to create file" failures, all on this exact column.
        columns["mode"] = pa.array(columns["mode"], type=pa.float64())
        self._write("circular_stats", pa.table(columns))

    def write_nominal(self, taxon_key: str, entries: list[dict]) -> None:
        if not entries:
            return
        self._write("nominal_stats", pa.table(_row_columns(taxon_key, entries)))

    def write_ordinal(self, taxon_key: str, entries: list[dict]) -> None:
        if not entries:
            return
        self._write("ordinal_stats", pa.table(_row_columns(taxon_key, entries)))

    def write_density(self, taxon_key: str, rows: list[dict]) -> None:
        if not rows:
            return
        self._write("density", pa.table(_row_columns(taxon_key, rows)))

    def write_density_grid(self, taxon_key: str, rows: list[dict]) -> None:
        if not rows:
            return
        stamped = [{**r, "taxon_key": taxon_key} for r in rows]
        self._write("density_grid", pa.Table.from_pylist(stamped))

    def close(self) -> None:
        with self._lock:
            for kind in list(self._buffers.keys()):
                self._flush_locked(kind)
            for w in self._writers.values():
                w.close()
            self._writers.clear()
            self._buffers.clear()
            self._buffer_rows.clear()


# ---------------------------------------------------------------------------
# Leaf (exact) processing
# ---------------------------------------------------------------------------

# RATIO/INTERVAL/CIRCULAR columns all go through the same to-numeric-then-
# isfinite-filter treatment before their per-type stats branch — see
# _bulk_numeric_block below.
_NUMERIC_LIKE_TYPES = (ValueType.RATIO, ValueType.INTERVAL, ValueType.CIRCULAR)


def _bulk_numeric_block(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """(rows, len(cols)) float64 array for `cols`, built in as few pandas
    conversions as possible — one frame-level .to_numpy() call instead of
    one per column. A taxon has up to ~169 GIS columns, and each individual
    `series.to_numpy(...)` call pays its own fixed pandas/ArrowDtype-boxing
    overhead (confirmed in cProfile: pandas' ArrowExtensionArray.__getitem__
    and Series construction were measurable per-column costs); doing the
    whole block in one call amortizes that across every column at once.

    Fast path: every column already float64 or float32 (the normal case for
    cleanly enriched GIS and weather layers) — a single DataFrame.to_numpy() call. Falls back to
    the old per-column pd.to_numeric(errors="coerce") path only for columns
    that aren't floats already (defensive: not-yet-cleanly-typed data,
    e.g. numeric strings), exactly matching what the un-batched code always
    did for that case.
    """
    sub = df[cols]
    if sub.dtypes.isin([np.dtype(np.float64), np.dtype(np.float32)]).all():
        return sub.to_numpy(dtype=np.float64, na_value=np.nan)
    return np.column_stack([
        (df[c].to_numpy(dtype=np.float64, na_value=np.nan) if df[c].dtype == np.float64
         else pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64))
        for c in cols
    ])


def _batched_continuous_stats(block: np.ndarray, cols: list[str]) -> dict[str, dict]:
    """_continuous_stats_exact's fields, except those that need a density
    curve, for every column at once. block has a row per column of cols, each
    with at least one finite value; others are ignored.

    np.nanpercentile isn't vectorized when columns miss different numbers of
    values, so this sorts once and interpolates, by np.percentile's formula.
    """
    if not cols:
        return {}
    values = np.where(np.isfinite(block), block, np.nan)
    values.sort(axis=1)  # NaN last
    row = np.arange(len(cols))
    n = (~np.isnan(values)).sum(axis=1)
    mean = np.nansum(values, axis=1) / n
    std = np.sqrt(np.nansum((values - mean[:, None]) ** 2, axis=1) / np.maximum(n - 1, 1))

    def quantile(q: float) -> np.ndarray:
        at = (n - 1) * q
        lo = np.floor(at).astype(np.intp)
        below, above = values[row, lo], values[row, np.ceil(at).astype(np.intp)]
        return below + (at - lo) * (above - below)

    q10, q25, q50, q75, q90 = (quantile(q) for q in (0.10, 0.25, 0.50, 0.75, 0.90))
    low, high = values[:, 0], values[row, n - 1]
    fields = {
        "count": n, "unique_samples": n, "min": low,
        "10th_percentile": q10, "25th_percentile": q25, "median": q50,
        "75th_percentile": q75, "90th_percentile": q90, "max": high,
        "mean": mean, "std": std, "variance": std ** 2,
        "iqr": q75 - q25, "10_90_range": q90 - q10, "range": high - low,
    }
    return {
        col: dict(zip(fields, row_values))
        for col, row_values in zip(cols, zip(*(v.tolist() for v in fields.values())))
    }


def _process_leaf_df(target, taxon_key: str, df: pd.DataFrame, layer_meta: dict[str, dict]) -> None:
    """Compute exact stats from a pre-loaded, pre-filtered DataFrame and write all outputs."""
    acc = _df_to_acc(df, layer_meta)
    if acc is not None:
        _write_stats_from_acc(target, taxon_key, acc, layer_meta)


def process_observations_df(directory: Path, df: pd.DataFrame, layer_meta: dict[str, dict]) -> None:
    """Compute stats and write all outputs for an arbitrary observations DataFrame.

    Public entry point used by the upload pipeline. Behaves identically to the
    normal per-taxon leaf processing but operates on a caller-supplied DataFrame
    rather than reading from a fixed occurrence.parquet path.
    """
    _process_leaf_df(_DirStatsTarget(directory), "", df, layer_meta)


def collect_taxon_df(taxon: TaxonRecord, storage: ParquetStorage | None = None) -> pd.DataFrame | None:
    """Quality-filtered occurrence DataFrame for a taxon, deduped by catalogNumber.

    Leaf (subspecies/variety): reads own rows only.
    Species: reads self + descendants (include_self=True), deduplicates.
    Non-leaf: reads all descendants (include_self=False), deduplicates.

    ``storage`` is accepted for callers that always pass the app's storage
    proxy (e.g. main.py); it's only actually needed for genuinely remote
    storage (B2/S3) — for local storage, even when a storage object is
    passed, this queries the consolidated occurrences file directly via
    DuckDB instead, since that's faster than the full-read-then-mask
    fallback ``_read_subtree_rows_via_storage`` uses.
    """
    rank = taxon["rank"]
    is_leaf = rank in CONFIG.subspecies_equivalents
    is_species = rank == CONFIG.species_rank
    include_self = is_leaf or is_species

    if storage is not None and storage.is_remote:
        table = _read_subtree_rows_via_storage(storage, taxon, include_self=include_self)
        if table is None:
            return None
    else:
        if is_leaf:
            table = _read_own_rows(taxon["taxon_key"])
        elif is_species:
            table = _read_species_rows(taxon)
        else:
            table = _read_subtree_rows(taxon, include_self=include_self)
        if table.num_rows == 0:
            return None

    df = _filter_df(table.to_pandas())
    if df.empty:
        return None
    return df.drop_duplicates(subset=["catalogNumber"])


def compute_location_filtered_stats(
    taxon: TaxonRecord,
    variable_id: str,
    filter_col: str | None,
    gid: str | None,
    layer: dict,
    phenology: str | None = None,
    start_ts: int | None = None,
    end_ts: int | None = None,
    storage: ParquetStorage | None = None,
    layer_meta: dict[str, dict] | None = None,
    extra_filters: list[dict] | None = None,
    polygon: BaseGeometry | None = None,
    df: pd.DataFrame | None = None,
) -> dict | None:
    """Compute stats on the fly for variable_id, restricted by location, phenology, timestamp, polygon, and/or chained filters from other variables.

    `layer_meta` (full catalog, {layer_id: layer}) is optional and only used to
    resolve `variable_id` against `composition_group_members` — when the requested
    variable is a ternary composition's classifier, the density grid (normally
    precomputed and read from density_grid.parquet) is instead fit on the fly
    over the same filtered sample, since the precomputed grid reflects the
    unfiltered population and would misrepresent the active filter otherwise.

    `extra_filters` (see apply_chained_filters) restricts the sample further
    by other variables' active slices/class selections — the same mechanism
    behind /slice and /class/:value/samples, applied here too so the
    density curve / histogram / categorical distribution this returns
    reflect a chained filter exactly like they already do for location/
    phenology/timestamp, instead of only the highlighted map markers doing so.

    `df` supplies the rows directly, for a taxon too large to collect whole
    (see util.occurrence_tiles.sample_rows).
    """
    if df is None:
        df = collect_taxon_df(taxon, storage=storage)
    if df is None or df.empty:
        return None
    if filter_col is not None:
        if filter_col not in df.columns:
            return None
        df = df[df[filter_col].astype(str) == str(gid)]
        if df.empty:
            return None
    if phenology is not None:
        df = apply_phenology_filter(df, phenology)
        if df.empty:
            return None
    if start_ts is not None or end_ts is not None:
        df = apply_timestamp_filter(df, start_ts, end_ts)
        if df.empty:
            return None
    if polygon is not None:
        df = apply_polygon_filter(df, polygon)
        if df.empty:
            return None
    if extra_filters:
        df = apply_chained_filters(df, extra_filters)
        if df.empty:
            return None
    if variable_id not in df.columns:
        return None
    vtype = _layer_value_type(layer)
    if vtype is None:
        return None
    unique = int(df[df[variable_id].notna()]["catalogNumber"].nunique())
    if vtype in (ValueType.RATIO, ValueType.INTERVAL):
        series = pd.to_numeric(df[variable_id], errors="coerce").dropna()
        if series.empty:
            return None
        values = series.to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            return None
        if _is_discrete(layer):
            stats = _continuous_stats_exact(series[np.isfinite(series)], unique, None, discrete=True)
            stats["mode"] = int(series.value_counts().idxmax())
            bin_counts = series.value_counts().sort_index()
            min_val, max_val = int(values.min()), int(values.max())
            bin_counts = bin_counts.reindex(range(min_val, max_val + 1), fill_value=0)
            total = int(bin_counts.sum())
            density_curve: dict | None = {
                "points": [float(v) for v in bin_counts.index.tolist()],
                "density": [float(c / total) for c in bin_counts.tolist()],
            } if total > 0 else None
        else:
            kde = build_density_curve(values, vtype)
            stats = _continuous_stats_exact(series[np.isfinite(series)], unique, kde)
            density_curve = {"points": kde["points"], "density": kde["density"]} if kde else None
        return {"type": "continuous", "observation_count": stats["count"], "stats": stats, "density_curve": density_curve}
    if vtype == ValueType.NOMINAL:
        series = df[variable_id].dropna()
        if series.empty:
            return None
        raw_counts: Counter = Counter(int(float(v)) for v in series)
        summary, distribution = _nominal_stats(raw_counts, unique)
        result = {"type": "nominal", "observation_count": summary["total_samples"], "summary": summary, "distribution": distribution}
        if layer_meta is not None:
            cols = composition_group_members(layer_meta).get(variable_id)
            if cols and set(cols) <= set(df.columns):
                triples = df[cols].dropna().to_numpy(dtype=np.float64)
                grid = build_ternary_density_grid(triples)
                if grid is not None:
                    result["ternary_composition_density"] = grid
        return result
    if vtype == ValueType.ORDINAL:
        series = df[variable_id].dropna()
        if series.empty:
            return None
        ord_counts: Counter = Counter(int(float(v)) for v in series)
        stats = _ordinal_stats(ord_counts, unique)
        if not stats:
            return None
        distribution = sorted(
            [{"class_id": k, "fraction": v / stats["total_samples"]} for k, v in ord_counts.items()],
            key=lambda e: e["class_id"],
        )
        return {"type": "ordinal", "observation_count": stats["count"], "stats": stats, "distribution": distribution}
    if vtype == ValueType.CIRCULAR:
        series = pd.to_numeric(df[variable_id], errors="coerce").dropna()
        if series.empty:
            return None
        values = series.to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            return None
        kde = build_density_curve(values, ValueType.CIRCULAR)
        rad = np.deg2rad(values)
        stats = _circ_stats_streaming(float(np.sum(np.cos(rad))), float(np.sum(np.sin(rad))), len(values), unique, kde)
        density_curve = {"points": kde["points"], "density": kde["density"]} if kde else None
        return {"type": "circular", "observation_count": stats["count"], "stats": stats, "density_curve": density_curve}
    return None




# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def compute_taxon_stats(
    taxon: TaxonRecord,
    layers: list[dict],
    sink: StatsSink,
    layer_meta: dict[str, dict] | None = None,
    child_paths: list[str] | None = None,
) -> None:
    """Compute and write summary stats for one taxon node into the given sink.

    Combines the taxon's own rows with its children's accumulators, which already
    cover everything below them. So this must be called bottom-up. SUBSPECIES/
    VARIETY/FORM only use their own rows. Stats of a SPECIES are always exact;
    higher taxa are exact up to _KDE_MAX_SAMPLES rows (see "Accumulators").

    ``sink`` batches this call's output with every other taxon at the same tree
    depth into shared per-level chunk files — see scripts/process_tree.py::run_stats.
    ``layer_meta`` may be pre-built and passed in to avoid rebuilding it for every taxon.
    ``child_paths`` are the paths of its direct children (see child_paths_of); by default
    they come from the catalog, which takes over 1 GB of memory to have loaded.
    """
    if layer_meta is None:
        layer_meta = {layer["id"]: layer for layer in layers}
    key = str(taxon["taxon_key"])

    def parts() -> Iterator[dict]:
        own = _own_quality_rows(key, layer_meta)
        if not own.empty and (acc := _df_to_acc(own, layer_meta)) is not None:
            yield acc
        if taxon["rank"] in CONFIG.subspecies_equivalents:
            return
        for path in child_paths_of(key) if child_paths is None else child_paths:
            if (acc := _load_acc(TREE_ROOT / path)) is not None:
                yield acc

    is_leaf = taxon["rank"] in CONFIG.subspecies_equivalents or taxon["rank"] == CONFIG.species_rank
    acc = _merge_accs(parts(), layer_meta, max_rows=math.inf if is_leaf else _KDE_MAX_SAMPLES)
    if acc is None:
        return
    _write_stats_from_acc(sink, key, acc, layer_meta)
    if len(acc["priority"]) > _KDE_MAX_SAMPLES:
        acc = _merge_accs([acc], layer_meta)
    _save_acc(TREE_ROOT / taxon["path"], acc)
