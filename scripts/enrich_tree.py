# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Enrich the consolidated occurrences.parquet with GIS layer values.

Layers are sampled one after another. Each reads only the raster tiles that
hold a point, once, with several threads (util.gis.read_pixels).

A layer without a local file can be read from another machine
(WW_REMOTE_LAYERS, see util/remote_layers.py).

Missing values: NaN in a layer column means "sampled, no data here" (ocean,
outside the raster) and is never looked at again, because carry_forward keeps
it. NULL means "not sampled yet" and is retried by the next run. So a read
that fails must never give NaN: it raises, the stage stops, and `rebuild.py
--stage enrich_tree` keeps the batches that were finished and does the rest. A layer whose file doesn't exist at all is left NULL.

The rows that need anything are first written to a worklist, ordered by
hilbertIdx, and sampled ROW_LIMIT at a time. A batch's values are staged with the
rows' positions in occurrences.parquet; once all batches are through, the file is
rewritten with them in one pass (util.temporal.apply_staged_updates), a row group
at a time.
"""

from __future__ import annotations

import functools
import gc
import json
import os
import re
import shutil
import time
from collections.abc import Iterable
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import rasterio

from config.config import ZERO_NODATA_LAYERS, load_config
from util.gis import (
    DERIVED_FROM_ELEVATION,
    DERIVED_FROM_SOIL,
    read_pixels,
    rowcol,
    sample_vector_batch,
    soil_texture_array,
    terrain_arrays,
)
from util.isolation import run_isolated
from util.memory import DUCKDB_MEMORY_LIMIT
from util.remote_layers import retry_reads, serve_remote_layers
from util.taxa import load_catalog
from util.temporal import ROW_COL, apply_staged_updates, has_staged_updates, stage_table
from util.tiles import resolve_layer_path

CONFIG = load_config("global")

OCCURRENCES_FILE = Path("data/taxonomy/occurrences.parquet")
STAGING_DIR = Path("data/taxonomy/.enrich_staging")
LAYERS_DIR = Path("data/gis/layers")
CATALOG_PATH = Path("config/gis/catalog.json")
ROW_LIMIT = 2_500_000

# Writing the worklist sorts up to every row: let DuckDB spill, not grow.
_DUCKDB_SPILL_DIR = Path("data/tmp/duckdb_spill")
_DUCKDB_MEMORY_LIMIT = DUCKDB_MEMORY_LIMIT


def _duckdb_connect() -> duckdb.DuckDBPyConnection:
    _DUCKDB_SPILL_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"PRAGMA memory_limit='{_DUCKDB_MEMORY_LIMIT}'")
    con.execute(f"PRAGMA temp_directory='{_DUCKDB_SPILL_DIR.as_posix()}'")
    con.execute("PRAGMA preserve_insertion_order=false")
    con.execute("PRAGMA threads=4")
    return con


def _rss_mb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


_raw_vars = os.environ.get("VARS_TO_ENRICH", "")
VARS_TO_ENRICH: list[str] | None = [v.strip() for v in _raw_vars.split(",") if v.strip()] or None

# Columns written by populate_tree — everything else is a GIS layer.
_BASE_COLS = frozenset([
    "decimalLatitude", "decimalLongitude", "catalogNumber", "hilbertIdx",
    "eventTimestamp", "coordinateUncertaintyInMeters", "obscured",
    "gbifRegion", "level0Gid", "level1Gid", "level2Gid", "dp", "vitality", "rcs",
    "mediaUrl", "mediaAttribution", "mediaLicense",
])
_REQUIRED_COLS = ("decimalLatitude", "decimalLongitude", "catalogNumber", "hilbertIdx")

_LEGENDS_DIR = Path("config/gis/legends")

@functools.cache
def _valid_class_ids(layer_id: str) -> frozenset[int] | None:
    """Return valid class IDs from the legend file, or None if no legend exists."""
    base_id = re.sub(r'_(avg|sum|mode|mean|min|max)_\d+h$', '', layer_id)
    legend_path = _LEGENDS_DIR / f"{base_id}_legend.json"
    if not legend_path.exists():
        return None
    try:
        classes = json.loads(legend_path.read_text()).get("classes", [])
        return frozenset(int(c["id"]) for c in classes if "id" in c)
    except Exception:
        return None


def _load_layers() -> list[dict]:
    with open(CATALOG_PATH) as f:
        cat = json.load(f)
    return [
        layer
        for category in cat["categories"]
        for layer in category["layers"]
        # Include raster layers (have a filename) and derived (no-file) layers
        if layer.get("filename")
        or layer.get("id") in DERIVED_FROM_ELEVATION
        or layer.get("id") in DERIVED_FROM_SOIL
    ]


@functools.lru_cache(maxsize=1)
def _temporal_layer_ids() -> frozenset[str]:
    with open(CATALOG_PATH) as f:
        cat = json.load(f)
    return frozenset(
        layer["id"]
        for category in cat["categories"]
        if category.get("id") == "temporal"
        for layer in category["layers"]
    )


def _existing_columns(occurrences_file: Path | None = None) -> set[str]:
    """Column names currently in occurrences.parquet (empty set if it doesn't exist yet).

    occurrences_file defaults to None (resolved to OCCURRENCES_FILE below at
    call time), not `= OCCURRENCES_FILE` — a literal default is bound once
    at function-definition time, so it would never see a later
    patch.object(et, "OCCURRENCES_FILE", ...) override and every caller that
    calls this bare (e.g. _write_worklist) would silently read
    whatever OCCURRENCES_FILE pointed at when this module was first
    imported instead of the current value.
    """
    if occurrences_file is None:
        occurrences_file = OCCURRENCES_FILE
    if not occurrences_file.exists():
        return set()
    return set(pq.read_schema(occurrences_file).names)


def _stale_gis_columns(layer_ids: list[str], existing: set[str]) -> list[str]:
    """GIS/temporal columns present in the file that are no longer in the layer catalog."""
    allowed = _BASE_COLS | {"taxon_key"} | set(layer_ids)
    temporal_ids = _temporal_layer_ids()
    return [
        col for col in existing
        if col not in allowed
        and not any(col.startswith(tid + "_") for tid in temporal_ids)
    ]


def _scope_taxon_keys(root_keys: str | int | Iterable[str | int]) -> list[str] | None:
    """taxon_keys of the given root(s) and every descendant, resolved from
    the in-memory catalog and unioned across roots (independent taxonomy
    roots are disjoint subtrees by construction, so this is a plain union
    with no cross-root dedup concerns). Returns None only if none of the
    given roots resolve in the catalog.

    Occurrence rows carry only taxon_key (not a path — a taxon's ancestry
    already lives once in the catalog, no reason to duplicate it onto every
    one of its rows), so subtree scoping is a join against this key set
    rather than a stored-path LIKE predicate. Walks the catalog's own path
    field directly (catalog metadata, not per-row data) rather than going
    through util.taxa.iter_descendants, since that helper reads its own
    module-level cached catalog rather than this module's load_catalog.
    """
    if isinstance(root_keys, (str, int)):
        root_keys = (root_keys,)
    catalog = load_catalog()
    keys: set[str] = set()
    found_any = False
    for root_key in root_keys:
        root = catalog.get(str(root_key))
        if root is None:
            continue
        found_any = True
        prefix = root["path"]
        keys.update(
            str(t["taxon_key"]) for t in catalog.values()
            if t["path"] == prefix or t["path"].startswith(prefix + "/")
        )
    return list(keys) if found_any else None


_NEEDS_BITS = 62  # layers per needs_* column of the worklist
_WORKLIST_ROW_GROUP = 250_000


def _write_worklist(
    layer_ids: list[str],
    root_keys: str | int | Iterable[str | int],
    *,
    worklist_path: Path,
) -> int:
    """Write the worklist to worklist_path: the rows missing one of the layers,
    sorted by hilbertIdx. Returns how many there are.

    Which layers a row misses is a bit each, in layer_ids' order, in the columns
    needs_0, needs_1, ... A layer that has no column in the file yet is missing
    for every row. The sort carries nothing else but coordinates and the row's
    position: with the layers' own columns it was several times the size.
    """
    if not layer_ids or not OCCURRENCES_FILE.exists():
        return 0
    scope_keys = _scope_taxon_keys(root_keys)
    if scope_keys is None:
        return 0

    existing = _existing_columns()
    masks = [
        " | ".join(
            f"((\"{lid}\" IS NULL)::BIGINT << {bit})" if lid in existing else f"(1::BIGINT << {bit})"
            for bit, lid in enumerate(layer_ids[first:first + _NEEDS_BITS])
        )
        for first in range(0, len(layer_ids), _NEEDS_BITS)
    ]
    needs = [f"needs_{i}" for i in range(len(masks))]
    # To a file, not streamed: DuckDB can then spill within its limit and free
    # everything before the first raster is loaded.
    con = _duckdb_connect()
    try:
        con.register("scope_keys", pa.table({"taxon_key": pa.array(scope_keys, type=pa.string())}))
        con.execute(f"""
            COPY (
                SELECT * FROM (
                    SELECT file_row_number AS "{ROW_COL}", "hilbertIdx", "decimalLatitude", "decimalLongitude",
                           {", ".join(f"{mask} AS {name}" for mask, name in zip(masks, needs))}
                    FROM read_parquet('{OCCURRENCES_FILE.as_posix()}', file_row_number=true)
                    WHERE "taxon_key" IN (SELECT "taxon_key" FROM scope_keys)
                ) WHERE {" OR ".join(f"{name} <> 0" for name in needs)}
                ORDER BY "hilbertIdx"
            ) TO '{worklist_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE {_WORKLIST_ROW_GROUP})
        """)
    finally:
        con.close()
    return pq.read_metadata(worklist_path).num_rows


def _worklist_path() -> Path:
    return OCCURRENCES_FILE.parent / ".enrich_worklist.tmp.parquet"


def _read_worklist(worklist_path: Path, first: int, n: int, layer_ids: list[str]) -> pa.Table:
    """n rows of the worklist from row `first` on, with a list per row of the
    layers it misses."""
    file = pq.ParquetFile(worklist_path)
    ends = np.cumsum([file.metadata.row_group(i).num_rows for i in range(file.metadata.num_row_groups)])
    groups = range(int(np.searchsorted(ends, first, side="right")), int(np.searchsorted(ends, first + n)) + 1)
    groups = [g for g in groups if g < len(ends)]
    before = int(ends[groups[0] - 1]) if groups and groups[0] else 0
    table = file.read_row_groups(groups).slice(first - before, n)
    needs = np.column_stack([
        (table.column(f"needs_{i // _NEEDS_BITS}").to_numpy() >> (i % _NEEDS_BITS)) & 1 for i in range(len(layer_ids))
    ]).astype(bool)
    # Dictionary-encoded: this can be hundreds of millions of entries.
    missing_layers = pa.ListArray.from_arrays(
        pa.array(np.r_[0, np.cumsum(needs.sum(axis=1))], type=pa.int32()),
        pa.DictionaryArray.from_arrays(
            pa.array(np.nonzero(needs)[1], type=pa.int32()), pa.array(layer_ids, type=pa.string()),
        ),
    )
    return table.select([ROW_COL, "hilbertIdx", "decimalLatitude", "decimalLongitude"]).append_column("missingLayers", missing_layers)


def _sample_cog_batch(
    path: Path,
    layer_id: str,
    lats: np.ndarray,
    lons: np.ndarray,
    scale: float,
    offset: float,
) -> np.ndarray:
    """A raster's values at the given coordinates, as float64 (NaN = nodata or
    outside the raster). Raises if it can't be read (see the module docstring)."""
    if len(lats) == 0:
        return np.empty(0, dtype=np.float64)
    with retry_reads(path, rasterio.open, path) as ds:
        nodata = ds.nodata
        rows, cols = rowcol(ds, lats, lons)
    values = read_pixels(path, rows, cols)
    # Read before scaling: ZERO_NODATA_LAYERS only applies to nodata pixels,
    # not to points outside the raster.
    no_data = values == nodata if nodata is not None else np.zeros(len(values), dtype=bool)
    values = values * scale + offset
    values[no_data] = offset if layer_id in ZERO_NODATA_LAYERS else np.nan
    return values


def _process_batch(worklist: pa.Table, layers: list[dict]) -> pa.Table | None:
    """Sample all layers for every row in the worklist.

    Returns a staging table of (ROW_COL, <sampled layer columns...>), in file
    order, for rows that received at least one value, or None if nothing was
    sampled. Columns are null for any row/layer combination this batch didn't
    touch, which leaves the value there alone.
    """
    print(f"[process] batch start  rss={_rss_mb():.0f}MB  rows={worklist.num_rows}")
    if worklist.num_rows == 0:
        return None
    worklist = worklist.combine_chunks().sort_by("hilbertIdx").combine_chunks()

    lats = worklist["decimalLatitude"].to_numpy().astype(float)
    lons = worklist["decimalLongitude"].to_numpy().astype(float)
    positions = worklist[ROW_COL].to_numpy()

    # Determine which rows need each layer
    missing = worklist["missingLayers"].combine_chunks()
    missing_row = pc.list_parent_indices(missing).to_numpy()
    missing_id = missing.flatten()
    if not pa.types.is_dictionary(missing_id.type):
        missing_id = missing_id.dictionary_encode()
    codes = missing_id.indices.to_numpy()
    by_layer = np.argsort(codes, kind="stable")
    ends = np.cumsum(np.bincount(codes, minlength=len(missing_id.dictionary)))
    layer_rows: dict[str, np.ndarray] = {
        lid: rows for lid, rows in zip(missing_id.dictionary.to_pylist(), np.split(missing_row[by_layer], ends[:-1]))
        if len(rows)
    }

    layer_meta = {layer["id"]: layer for layer in layers}

    terrain_ids = sorted((DERIVED_FROM_ELEVATION | {"elevation"}) & layer_rows.keys())

    def _sample_layer(layer_id: str) -> tuple[str, np.ndarray | None]:
        """Sample one layer; returns (layer_id, full-length float64 array, NaN=no
        data there), or None for the array if the layer can't be sampled (no file)."""
        arr = layer_rows[layer_id]
        layer = layer_meta.get(layer_id)
        if layer is None:
            print(f"[warn] unknown layer {layer_id!r} in worklist; skipping")
            return layer_id, None

        if layer_id in DERIVED_FROM_SOIL:
            vals = soil_texture_array(lats[arr], lons[arr], strict=True)
        elif layer.get("vector_field"):
            vec_path = resolve_layer_path(LAYERS_DIR, layer["filename"])
            if not vec_path.exists():
                print(f"[warn] {vec_path.name} not found; skipping {layer_id}")
                return layer_id, None
            vals = sample_vector_batch(vec_path, layer["vector_field"], lats[arr], lons[arr])
            vtype = layer.get("value_type", "")
            if vtype in ("nominal", "ordinal"):
                valid = _valid_class_ids(layer_id)
                if valid is not None:
                    finite = np.isfinite(vals)
                    int_vals = np.rint(np.where(finite, vals, 0)).astype(np.int64)
                    vals[finite & ~np.isin(int_vals, np.array(sorted(valid), dtype=np.int64))] = np.nan
        else:
            cog_path = resolve_layer_path(LAYERS_DIR, layer["filename"])
            if not cog_path.exists():
                print(f"[warn] {cog_path.name} not found; skipping {layer_id}")
                return layer_id, None
            scale = layer.get("scale_factor") or 1.0
            offset = layer.get("add_offset") or 0.0
            vals = _sample_cog_batch(cog_path, layer_id, lats[arr], lons[arr], scale, offset)
            vtype = layer.get("value_type", "")
            if vtype in ("nominal", "ordinal"):
                valid = _valid_class_ids(layer_id)
                if valid is not None:
                    finite = np.isfinite(vals)
                    int_vals = np.rint(np.where(finite, vals, 0)).astype(np.int64)
                    vals[finite & ~np.isin(int_vals, np.array(sorted(valid), dtype=np.int64))] = np.nan

        full = np.full(len(lats), np.nan, dtype=np.float64)
        full[arr] = vals
        return layer_id, full

    def _sample_terrain() -> dict[str, np.ndarray]:
        """All terrain layers from one pass over elevation.tif, for every row
        that needs any of them (layer_mask drops the rest per layer below)."""
        if not resolve_layer_path(LAYERS_DIR, "elevation.tif").exists():
            print(f"[skip] elevation.tif not found; cannot derive {', '.join(terrain_ids)}")
            return {}
        rows = np.unique(np.concatenate([layer_rows[lid] for lid in terrain_ids]))
        out: dict[str, np.ndarray] = {}
        for lid, vals in terrain_arrays(lats[rows], lons[rows], terrain_ids, strict=True).items():
            meta = layer_meta.get(lid) or {}
            if lid == "elevation" and meta.get("filename"):
                vals = vals * (meta.get("scale_factor") or 1.0) + (meta.get("add_offset") or 0.0)
            out[lid] = np.full(len(lats), np.nan, dtype=np.float64)
            out[lid][rows] = vals
        return out

    # One layer at a time: the reads inside a layer already use every thread.
    other_ids = [lid for lid in layer_rows if lid not in terrain_ids]
    total = len(terrain_ids) + len(other_ids)
    layer_results: dict[str, np.ndarray] = {}
    if terrain_ids:
        t0 = time.monotonic()
        layer_results.update(_sample_terrain())
        print(f"[process] layers {len(terrain_ids)}/{total}: {', '.join(terrain_ids)}  ({time.monotonic() - t0:.1f}s)")
    for done, layer_id in enumerate(other_ids, len(terrain_ids) + 1):
        t0 = time.monotonic()
        _, full_values = _sample_layer(layer_id)
        if full_values is not None:
            layer_results[layer_id] = full_values
        print(f"[process] layer {done}/{total}: {layer_id}  ({time.monotonic() - t0:.1f}s)  rss={_rss_mb():.0f}MB")

    rss_after_sample = _rss_mb()
    print(f"[process] sampling done — rss={rss_after_sample:.0f}MB")

    # Precompute a boolean mask per layer (size = worklist rows) marking which
    # rows this batch actually sampled that layer for.
    n_worklist = len(lats)
    layer_mask: dict[str, np.ndarray] = {}
    for lid, arr in layer_rows.items():
        m = np.zeros(n_worklist, dtype=bool)
        m[arr] = True
        layer_mask[lid] = m

    # Build one staging column per sampled layer, null everywhere this batch
    # didn't sample that row (so what the row has is left alone —
    # NaN is a real "sampled, no coverage" value and must stay distinguishable
    # from "not touched this batch").
    row_has_update = np.zeros(n_worklist, dtype=bool)
    update_arrays: dict[str, pa.Array] = {}
    for layer_id, full_values in layer_results.items():
        mask = layer_mask.get(layer_id)
        if mask is None or not mask.any():
            continue
        row_has_update |= mask
        update_arrays[layer_id] = pa.array(full_values, type=pa.float64(), mask=~mask)

    if not row_has_update.any() or not update_arrays:
        gc.collect()
        pa.default_memory_pool().release_unused()
        return None

    updated = np.flatnonzero(row_has_update)
    updated = updated[np.argsort(positions[updated])]
    idx = pa.array(updated)
    staging = pa.table({
        ROW_COL: pa.array(positions[updated], type=pa.int64()),
        **{lid: arr.take(idx) for lid, arr in update_arrays.items()},
    })

    gc.collect()
    pa.default_memory_pool().release_unused()
    print(f"[process] batch done  rows_updated={staging.num_rows}  rss={_rss_mb():.0f}MB")
    return staging


def _sample_cog(
    path: Path,
    layer_id: str,
    lats: np.ndarray,
    lons: np.ndarray,
    scale: float,
    offset: float,
) -> list:
    """Compatibility shim around _sample_cog_batch; returns list[float | None]."""
    arr = _sample_cog_batch(path, layer_id, lats, lons, scale, offset)
    return [None if np.isnan(v) else float(v) for v in arr]


def _finalize_enrichment(layer_ids: list[str], occurrences_file: Path, staging_dir: Path) -> None:
    """Put every staged batch into occurrences.parquet in one pass, and drop any
    GIS/temporal columns no longer in the layer catalog."""
    stale = _stale_gis_columns(layer_ids, _existing_columns(occurrences_file))
    apply_staged_updates(occurrences_file, staging_dir, drop=stale)
    if stale:
        print(f"[finalize] dropped stale columns: {stale}")


def _sample_batches(layers: list[dict], occurrences_file: Path, staging_dir: Path) -> None:
    """Write the worklist, then sample it and stage the values batch by batch."""
    layer_ids = [layer["id"] for layer in layers]
    catalog = load_catalog()
    missing_roots = [r for r in CONFIG.taxonomy_roots if str(r) not in catalog]
    if missing_roots:
        # Otherwise the worklist is silently empty and every row goes unenriched.
        raise RuntimeError(f"Unknown root taxon(s) {missing_roots}")
    del catalog
    # Each batch is sampled in its own process (util.isolation): rasterio/GDAL
    # buffers and in-RAM rasters from one batch otherwise stay with the
    # process (glibc keeps freed memory), so batch 2+ started at ~40 GB
    # instead of ~12 GB (Dec 2026).
    worklist_path = _worklist_path()
    try:
        n_rows = _write_worklist(layer_ids, CONFIG.taxonomy_roots, worklist_path=worklist_path)
        print(f"[worklist] {n_rows:,} rows need values", flush=True)
        n_batches = -(-n_rows // ROW_LIMIT)
        for i in range(n_batches):
            t0 = time.monotonic()
            peak_mb = run_isolated(
                _sample_worklist_batch, worklist_path, i * ROW_LIMIT, ROW_LIMIT, layers, occurrences_file, staging_dir,
            )
            print(f"[memory] batch {i + 1}/{n_batches}: peak RSS {peak_mb / 1024:.1f} GB, {time.monotonic() - t0:.0f}s", flush=True)
    finally:
        worklist_path.unlink(missing_ok=True)


def _sample_worklist_batch(
    worklist_path: Path, first: int, n: int, layers: list[dict], occurrences_file: Path, staging_dir: Path,
) -> None:
    """Sample n rows of the worklist and stage the result. Runs in its own process."""
    batch = _read_worklist(worklist_path, first, n, [layer["id"] for layer in layers])
    print(f"[worklist] processing batch: {batch.num_rows} rows from {first} on pending GIS lookup", flush=True)
    staging = _process_batch(batch, layers)
    if staging is not None:
        stage_table(occurrences_file, staging_dir, staging)


def main() -> None:
    layers = _load_layers()
    if VARS_TO_ENRICH is not None:
        layers = [layer for layer in layers if layer["id"] in VARS_TO_ENRICH]
    layer_ids = [layer["id"] for layer in layers]

    # Both phases run isolated (see util.isolation): what sampling leaves in
    # memory must not add to the rewrite.
    # Batches that a stopped run had finished: with these in, the worklist only
    # has what is still missing. (Dropped if they are of another file.)
    if STAGING_DIR.exists():
        run_isolated(apply_staged_updates, OCCURRENCES_FILE, STAGING_DIR)
    if has_staged_updates(OCCURRENCES_FILE):
        run_isolated(apply_staged_updates, OCCURRENCES_FILE)
    with serve_remote_layers():
        run_isolated(_sample_batches, layers, OCCURRENCES_FILE, STAGING_DIR)

    print("[finalize] merging staged updates into occurrences.parquet...")
    run_isolated(_finalize_enrichment, layer_ids, OCCURRENCES_FILE, STAGING_DIR)
    shutil.rmtree(STAGING_DIR, ignore_errors=True)
    print("Completed GIS enrichment.")


if __name__ == "__main__":  # pragma: no cover
    main()
