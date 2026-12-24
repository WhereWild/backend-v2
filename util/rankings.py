# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Relative ranking artifacts for the taxonomy tree.

For each ancestor taxon (top-down, level by level), builds:
  {rank}.parquet                    — catalog of all descendants of that rank
  {rank}_index.parquet              — descendants sorted by each variable::metric
  relative_ranks_positions.parquet  — per-taxon position in ancestor rank indexes

Runs after the stats pass (which produces numerical_stats.parquet and
nominal_stats.parquet). Called from scripts/process_tree.py.
"""
from __future__ import annotations

import csv
import math
import os
import threading
from collections.abc import Iterable, Iterator
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from config.config import METRICS_BY_TYPE, ValueType, load_config
from util.stats import (
    CIRCULAR_STATS_FILE,
    GLOBAL_STATS_DIR,
    NOMINAL_STATS_FILE,
    NUMERICAL_STATS_FILE,
    ORDINAL_STATS_FILE,
    build_density_curve,
)
from util.storage import ParquetStorageProxy, sorted_footer
from util.taxa import TaxonRecord, get_taxon_by_id, iter_descendants, search_taxa_by_name

_storage = ParquetStorageProxy(
    data_root=Path(os.environ.get("WHEREWILD_DATA_ROOT", "data")),
    project_root=Path(__file__).parent.parent,
)

# Module-level cache populated by preload_stats_cache().
# Format: taxon_key → (sample_count: int, values: np.ndarray float32)
# values is indexed by _metric_vocab; NaN means metric not present for this taxon.
# ~1.5GB total vs ~8GB if Python float dicts were used.
_stats_cache: dict[str, tuple[int, np.ndarray]] | None = None
_metric_vocab: list[str] = []       # sorted list of all metric keys
_metric_to_idx: dict[str, int] = {} # reverse lookup
_rankings_mask: np.ndarray | None = None  # shape (len(_metric_vocab),), dtype bool; None = include all

def _build_rankings_mask() -> None:
    global _rankings_mask
    _rankings_mask = None  # include all metrics (temporal vars included)

CONFIG = load_config("global")

TREE_ROOT = Path(os.environ.get("WHEREWILD_DATA_ROOT", "data")) / "taxonomy" / "tree"
POSITION_FILE = "relative_ranks_positions.parquet"
RANKINGS_FILE = "relative_rankings.parquet"
# What can be ranked per (contextTaxonId, rank): each (variable, metric) in
# RANKINGS_FILE with its count. A kingdom has half a billion rows in there.
RANKING_OPTIONS_FILE = "relative_ranking_options.parquet"
# Same underlying rows as POSITION_FILE (one taxon's position within one ancestor
# context), just re-sorted by (contextTaxonId, rank, variable, metric, position)
# instead of (taxon_key, variable) — that sort order lets a scoped ranking browse
# query (e.g. "species under Cactaceae, sorted by bio1 mean, page 3") prune
# straight to the matching row group(s) and read rows already in position order,
# instead of reading/sorting the whole context's data at request time.

# Canonical taxonomy rank order used to determine descendant catalog targets.
_RANK_ORDER: tuple[str, ...] = (
    "KINGDOM", "PHYLUM", "CLASS", "ORDER", "FAMILY", "GENUS", "SPECIES", "SUBSPECIES",
)

MIN_RANKING_SAMPLES = 10  # taxa with fewer observations for a variable are excluded from rankings


# Each block repeats a few names over many rows, so they're written as
# dictionary codes. Readers see plain strings.
_WORDS = pa.dictionary(pa.int32(), pa.large_string())
_POSITION_SCHEMA = pa.schema([
    pa.field("taxon_key", _WORDS),
    pa.field("variable", _WORDS),
    pa.field("metric", _WORDS),
    pa.field("value", pa.float64()),
    pa.field("position", pa.int32()),
    pa.field("count", pa.int32()),
    pa.field("sampleCount", pa.int32()),
    pa.field("contextTaxonId", _WORDS),
    pa.field("rank", _WORDS),
    pa.field("contextLabel", _WORDS),
])

_STRUCT_FIELDS = [
    pa.field("taxonKey", pa.large_string()),
    pa.field("value", pa.float64()),
    pa.field("sampleCount", pa.int64()),
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _safe_finite(x) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False

def _resolve_context_label(taxon: TaxonRecord) -> str:
    sci = (taxon.get("scientific_name") or "").replace("_", " ").strip()
    if sci:
        return sci
    common = (taxon.get("common_name") or "").replace("_", " ").strip()
    if common:
        return common
    return str(taxon["taxon_key"])


def _descendant_rank_targets(ancestor_rank: str) -> list[str]:
    """Return canonical ranks below ancestor_rank in taxonomy order."""
    try:
        idx = _RANK_ORDER.index(ancestor_rank)
    except ValueError:
        return []
    return list(_RANK_ORDER[idx + 1:])


# Circular metrics that are angular bearings — included in the sort index but
# excluded from relative_ranks_positions.parquet for circular variables only.
_CIRCULAR_ANGULAR_METRICS: frozenset[str] = frozenset({"circular_mean", "mode"})

# Metrics excluded from ranking for nominal/ordinal variables.
# Ordinal percentiles are ordinal-scale class IDs — numeric ordering is meaningful
# within a variable but not comparable across taxa.  Mode is a class ID too.
_NOMINAL_SKIP_RANK_METRICS: frozenset[str] = frozenset({"mode"})
_ORDINAL_SKIP_RANK_METRICS: frozenset[str] = frozenset({
    "mode",
    "10th_percentile", "25th_percentile", "median", "75th_percentile", "90th_percentile",
})

# Public re-exports -- util.upload's custom-upload parent-taxon ranking needs
# the exact same nominal/ordinal rankable-metric vocabulary this module uses
# when building the real tree's ranking index.
NOMINAL_SKIP_RANK_METRICS = _NOMINAL_SKIP_RANK_METRICS
ORDINAL_SKIP_RANK_METRICS = _ORDINAL_SKIP_RANK_METRICS


def _metrics_for_vtype(layer: dict, vtype: ValueType) -> tuple[str, ...]:
    """Return rankable metric names for a value type.

    Returns () for any value type not explicitly matched below.
    """
    match vtype:
        case ValueType.RATIO | ValueType.INTERVAL:
            return METRICS_BY_TYPE[vtype]
        case ValueType.NOMINAL:
            return METRICS_BY_TYPE[ValueType.NOMINAL]
        case ValueType.ORDINAL:
            return METRICS_BY_TYPE[ValueType.ORDINAL]
        case ValueType.CIRCULAR:
            return METRICS_BY_TYPE[ValueType.CIRCULAR]
        case _:
            return ()


# Row groups of a stats file read at a time (of 50,000 rows each)
_ROW_GROUPS_AT_ONCE = 16


def _stats_batches(path: Path, columns: Iterable[str]) -> Iterator[dict[str, tuple[np.ndarray, list[str]] | np.ndarray]]:
    """The given columns of a stats file, a stretch of rows at a time: names as
    (codes, words), numbers as floats. The files have ~100M rows with all
    kingdoms, so they are never held as a whole, let alone as strings."""
    if not path.exists():
        return
    names = ("taxon_key", "variable", "metric")
    file = pq.ParquetFile(path, read_dictionary=[c for c in names if c in pq.read_schema(path).names])
    present = [c for c in columns if c in file.schema_arrow.names]
    if "taxon_key" not in present:
        return
    groups = range(file.metadata.num_row_groups)
    for first in range(0, len(groups), _ROW_GROUPS_AT_ONCE):
        table = file.read_row_groups(groups[first:first + _ROW_GROUPS_AT_ONCE], present).unify_dictionaries()
        batch = {}
        for name in present:
            column = table.column(name).combine_chunks()
            if name in names:
                batch[name] = (column.indices.to_numpy(), [str(w) for w in column.dictionary.to_pylist()])
            else:
                batch[name] = column.cast(pa.float64()).to_numpy(zero_copy_only=False)
        yield batch


def _metric_rows(batch: dict, ids: set[str], metrics: set[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Which rows of a tall file are rankable, and per row the code of its
    "variable::metric" in the returned list."""
    (variable, variables), (metric, all_metrics) = batch["variable"], batch["metric"]
    known = np.array([v in ids for v in variables], dtype=bool)[variable]
    known &= np.array([m in metrics or m.startswith("class_") for m in all_metrics], dtype=bool)[metric]
    found, codes = np.unique(variable.astype(np.int64) * len(all_metrics) + metric, return_inverse=True)
    names = [f"{variables[v]}::{all_metrics[m]}" for v, m in (divmod(c, len(all_metrics)) for c in found.tolist())]
    return known, codes, names


def _scan_stats(path: Path, ids: set[str], tall_metrics: set[str] | None = None) -> tuple[dict[str, int], set[str]]:
    """({taxon with a row of these variables: its sample count, 0 if unknown},
    vocabulary). A tall file (nominal, ordinal) has a row per metric, and only
    that tells which there are; a wide one has a column per metric. The sample
    count is the first above zero in file order."""
    counts: dict[str, int] = {}
    vocab: set[str] = set()
    for batch in _stats_batches(path, ("taxon_key", "variable", *(("metric", "value") if tall_metrics else ("count",)))):
        taxon, taxa = batch["taxon_key"]
        if tall_metrics:
            known, codes, names = _metric_rows(batch, ids, tall_metrics)
            vocab.update(names[c] for c in np.unique(codes[known]).tolist())
            is_total = np.array([m == "total_samples" for m in batch["metric"][1]], dtype=bool)[batch["metric"][0]]
            count = np.where(is_total, batch["value"], 0.0)
        else:
            variable, variables = batch["variable"]
            known = np.array([v in ids for v in variables], dtype=bool)[variable]
            count = batch.get("count", np.zeros(len(taxon)))
        for t in np.unique(taxon[known]).tolist():
            counts.setdefault(taxa[t], 0)
        rows = np.flatnonzero(known & (count > 0))
        seen, first = np.unique(taxon[rows], return_index=True)
        for t, n in zip(seen.tolist(), count[rows[first]].tolist()):
            counts[taxa[t]] = counts[taxa[t]] or int(n)
    return counts, vocab


def _fill_wide(values: np.ndarray, taxon_row: dict[str, int], path: Path, metrics_by_var: dict[str, tuple[str, ...]]) -> None:
    """Fill `values` (taxa x _metric_vocab) from a file with a column per metric."""
    metrics = sorted({m for of_var in metrics_by_var.values() for m in of_var})
    for batch in _stats_batches(path, ("taxon_key", "variable", *metrics)):
        (taxon, taxa), (variable, variables) = batch["taxon_key"], batch["variable"]
        rows = np.array([taxon_row.get(t, -1) for t in taxa], dtype=np.int64)[taxon]
        for m in metrics:
            if m not in batch:
                continue
            # RATIO and INTERVAL variables can have different metrics
            columns = np.array([
                _metric_to_idx.get(f"{v}::{m}", -1) if m in metrics_by_var.get(v, ()) else -1 for v in variables
            ], dtype=np.int64)[variable]
            valid = np.isfinite(batch[m]) & (columns >= 0)
            values[rows[valid], columns[valid]] = batch[m][valid]


def _fill_tall(values: np.ndarray, taxon_row: dict[str, int], path: Path, ids: set[str], metrics: set[str]) -> None:
    """Fill `values` from a file with a row per metric."""
    for batch in _stats_batches(path, ("taxon_key", "variable", "metric", "value")):
        taxon, taxa = batch["taxon_key"]
        known, codes, names = _metric_rows(batch, ids, metrics)
        valid = known & np.isfinite(batch["value"])
        rows = np.array([taxon_row.get(t, -1) for t in taxa], dtype=np.int64)[taxon[valid]]
        columns = np.array([_metric_to_idx.get(name, -1) for name in names], dtype=np.int64)[codes[valid]]
        values[rows, columns] = batch["value"][valid]


def preload_stats_cache(layers: list[dict]) -> None:
    """Read the global stats files and populate the module-level cache.

    Call this before the rankings pass so every lookup is an O(1) dict access
    instead of a disk read.
    """
    import time as _time

    global _stats_cache
    _stats_cache = {}
    layer_by_id = {lay["id"]: lay for lay in layers}
    nominal_ids = {lay["id"] for lay in layers if lay.get("value_type") == ValueType.NOMINAL}
    nominal_metrics = set(METRICS_BY_TYPE[ValueType.NOMINAL]) - _NOMINAL_SKIP_RANK_METRICS
    ordinal_ids = {lay["id"] for lay in layers if lay.get("value_type") == ValueType.ORDINAL}
    ordinal_metrics = set(METRICS_BY_TYPE[ValueType.ORDINAL]) - _ORDINAL_SKIP_RANK_METRICS

    ratio_interval_ids: set[str] = set()
    circular_ids: set[str] = set()
    layer_metrics: dict[str, tuple[str, ...]] = {}
    for lid, lay in layer_by_id.items():
        try:
            vtype = ValueType(lay.get("value_type", ""))
        except ValueError:
            continue
        if vtype in (ValueType.RATIO, ValueType.INTERVAL):
            ratio_interval_ids.add(lid)
            layer_metrics[lid] = _metrics_for_vtype(lay, vtype)
        elif vtype == ValueType.CIRCULAR:
            circular_ids.add(lid)
    circ_metrics = METRICS_BY_TYPE[ValueType.CIRCULAR]

    t0 = _time.monotonic()
    print("[rankings] preloading stats cache from global stats files...")
    numerical_path = GLOBAL_STATS_DIR / NUMERICAL_STATS_FILE
    nominal_path = GLOBAL_STATS_DIR / NOMINAL_STATS_FILE
    ordinal_path = GLOBAL_STATS_DIR / ORDINAL_STATS_FILE
    circular_path = GLOBAL_STATS_DIR / CIRCULAR_STATS_FILE

    # First which taxa and metrics there are, then the values.
    numerical, _ = _scan_stats(numerical_path, ratio_interval_ids)
    circular, _ = _scan_stats(circular_path, circular_ids)
    nominal, vocab_nom = _scan_stats(nominal_path, nominal_ids, nominal_metrics)
    ordinal, vocab_ord = _scan_stats(ordinal_path, ordinal_ids, ordinal_metrics)

    vocab_num = {f"{v}::{m}" for v, metrics in layer_metrics.items() for m in metrics}
    vocab_circ = {f"{v}::{m}" for v in circular_ids for m in circ_metrics}
    _metric_vocab[:] = sorted(vocab_num | vocab_circ | vocab_nom | vocab_ord)
    _metric_to_idx.clear()
    _metric_to_idx.update({k: i for i, k in enumerate(_metric_vocab)})
    _build_rankings_mask()
    n_metrics = len(_metric_vocab)

    taxa = sorted(numerical.keys() | circular.keys() | nominal.keys() | ordinal.keys())
    taxon_row = {taxon: i for i, taxon in enumerate(taxa)}
    values = np.full((len(taxa), n_metrics), np.nan, dtype=np.float32)
    _fill_wide(values, taxon_row, numerical_path, layer_metrics)
    _fill_tall(values, taxon_row, nominal_path, nominal_ids, nominal_metrics)
    _fill_tall(values, taxon_row, ordinal_path, ordinal_ids, ordinal_metrics)
    _fill_wide(values, taxon_row, circular_path, dict.fromkeys(circular_ids, tuple(circ_metrics)))

    # values[i] is a view into the shared `values` matrix, not a per-taxon
    # copy: one contiguous allocation for all taxa.
    for taxon, i in taxon_row.items():
        count = numerical.get(taxon) or nominal.get(taxon) or ordinal.get(taxon) or 0
        _stats_cache[taxon] = (count, values[i])

    elapsed = _time.monotonic() - t0
    print(f"[rankings] stats cache ready: {len(_stats_cache):,} taxa  {n_metrics:,} metrics  [{elapsed:.1f}s]")


# Looking up this many by key takes longer than reading the counts of all taxa
_MANY_TAXA = 5_000
_all_counts: tuple[tuple, dict[str, int]] | None = None
_all_counts_lock = threading.Lock()


def _all_sample_counts() -> dict[str, int]:
    """_batch_sample_counts of every taxon there is, kept until the files change."""
    global _all_counts
    paths = [GLOBAL_STATS_DIR / NUMERICAL_STATS_FILE, GLOBAL_STATS_DIR / NOMINAL_STATS_FILE]
    version = tuple((str(p), p.stat().st_mtime_ns) for p in paths if p.exists())
    with _all_counts_lock:
        if _all_counts is None or _all_counts[0] != version:
            counts: dict[str, int] = {}
            for path, column, metric in zip(paths, ("count", "value"), (None, "total_samples")):
                if not path.exists():
                    continue
                known = frozenset(counts)
                with pq.ParquetFile(path, read_dictionary=["taxon_key"]) as file:
                    columns = ["taxon_key", column, *(["metric"] if metric else [])]
                    for start in range(0, file.num_row_groups, 100):
                        groups = range(start, min(start + 100, file.num_row_groups))
                        table = file.read_row_groups(groups, columns=columns)
                        keep = pc.field(column).is_valid() & (pc.field("metric") == metric if metric else pc.field(column) > 0)
                        table = table.filter(keep).unify_dictionaries().combine_chunks()
                        if not len(table):
                            continue
                        keys = table["taxon_key"].chunk(0)
                        codes, first = np.unique(keys.indices.to_numpy(), return_index=True)
                        values = table[column].chunk(0).to_numpy()[first].tolist()
                        for taxon_key, value in zip(keys.dictionary.take(pa.array(codes)).to_pylist(), values):
                            if taxon_key not in known:
                                counts.setdefault(taxon_key, int(value))
            _all_counts = (version, counts)
        return _all_counts[1]


def preload() -> None:
    """Get what the first search would otherwise wait for."""
    forget_scopes()
    if not _storage.is_remote:
        for name, key in ((RANKINGS_FILE, "contextTaxonId"), (POSITION_FILE, "taxon_key")):
            if (path := GLOBAL_STATS_DIR / name).exists():
                sorted_footer(_storage.current(), path, key)
        _all_sample_counts()


def _batch_sample_counts(taxon_keys: list[str]) -> dict[str, int]:
    """Approximate each taxon's observation count as the first available
    per-variable 'count' from the global numerical_stats.parquet, falling
    back to nominal_stats.parquet's total_samples row for taxa with no
    numerical data — same approximation this always used, just as one or two
    batched filtered reads against the consolidated files instead of one
    per-taxon-directory file (those stopped existing once stats got
    consolidated straight into the global files)."""
    if not taxon_keys:
        return {}
    if len(taxon_keys) > _MANY_TAXA and not _storage.is_remote:
        counts = _all_sample_counts()
        return {tk: counts[tk] for tk in taxon_keys if tk in counts}
    result: dict[str, int] = {}
    try:
        tbl = _storage.read_table(
            GLOBAL_STATS_DIR / NUMERICAL_STATS_FILE,
            columns=["taxon_key", "count"],
            filters=[("taxon_key", "in", taxon_keys)],
        )
        for tk, val in zip(tbl.column("taxon_key").to_pylist(), tbl.column("count").to_pylist()):
            tk = str(tk)
            if tk in result or val is None:
                continue
            n = int(val)
            if n > 0:
                result[tk] = n
    except Exception:
        pass
    missing = [tk for tk in taxon_keys if tk not in result]
    if missing:
        try:
            tbl = _storage.read_table(
                GLOBAL_STATS_DIR / NOMINAL_STATS_FILE,
                columns=["taxon_key", "metric", "value"],
                filters=[("taxon_key", "in", missing), ("metric", "=", "total_samples")],
            )
            for tk, val in zip(tbl.column("taxon_key").to_pylist(), tbl.column("value").to_pylist()):
                tk = str(tk)
                if tk not in result and val is not None:
                    result[tk] = int(float(val))
        except Exception:
            pass
    return result


def _batch_metric_values(
    taxon_keys: list[str], variable: str, metric: str, *, need_rbar: bool = False,
) -> tuple[dict[str, float], dict[str, float]]:
    """Look up one variable::metric value per taxon_key, batched across the
    global stats files that might hold it (numerical, nominal, circular —
    same fallback order a single-taxon lookup always tried), instead of one
    per-taxon-directory read per candidate.

    class_{id} metrics: a taxon missing from nominal_stats for that class has
    zero presence, not missing data (util/stats.py only writes nonzero class
    rows) — only treat it as truly absent if it also has no total_samples row.

    Returns (values, rbar_values); rbar_values is empty unless need_rbar.
    """
    if not taxon_keys:
        return {}, {}
    values: dict[str, float] = {}
    rbars: dict[str, float] = {}

    try:
        tbl = _storage.read_table(
            GLOBAL_STATS_DIR / NUMERICAL_STATS_FILE,
            columns=["taxon_key", "variable", metric],
            filters=[("taxon_key", "in", taxon_keys), ("variable", "=", variable)],
        )
        for tk, val in zip(tbl.column("taxon_key").to_pylist(), tbl.column(metric).to_pylist()):
            if val is not None and _safe_finite(val):
                values[str(tk)] = float(val)
    except Exception:
        pass

    has_total: set[str] = set()
    try:
        want_metrics = [metric, "total_samples"]
        tbl = _storage.read_table(
            GLOBAL_STATS_DIR / NOMINAL_STATS_FILE,
            columns=["taxon_key", "variable", "metric", "value"],
            filters=[("taxon_key", "in", taxon_keys), ("variable", "=", variable), ("metric", "in", want_metrics)],
        )
        for tk, m, val in zip(
            tbl.column("taxon_key").to_pylist(), tbl.column("metric").to_pylist(), tbl.column("value").to_pylist(),
        ):
            tk = str(tk)
            if m == "total_samples":
                has_total.add(tk)
            elif val is not None and _safe_finite(val):
                values[tk] = float(val)
    except Exception:
        pass
    for tk in has_total:
        values.setdefault(tk, 0.0)

    try:
        columns = ["taxon_key", "variable", metric] + (["rbar"] if need_rbar and metric != "rbar" else [])
        tbl = _storage.read_table(
            GLOBAL_STATS_DIR / CIRCULAR_STATS_FILE,
            columns=columns,
            filters=[("taxon_key", "in", taxon_keys), ("variable", "=", variable)],
        )
        for tk, val in zip(tbl.column("taxon_key").to_pylist(), tbl.column(metric).to_pylist()):
            tk = str(tk)
            if tk not in values and val is not None and _safe_finite(val):
                values[tk] = float(val)
        if need_rbar and "rbar" in tbl.column_names:
            for tk, val in zip(tbl.column("taxon_key").to_pylist(), tbl.column("rbar").to_pylist()):
                if val is not None:
                    rbars[str(tk)] = float(val)
    except Exception:
        pass

    return values, rbars


# ---------------------------------------------------------------------------
# Rank index build
# ---------------------------------------------------------------------------

def _descendants_for_rank(ancestor: TaxonRecord, rank: str) -> list[TaxonRecord]:
    """Return descendant taxa to include in a rank index, respecting species/subspecies combining."""
    ancestor_rank = ancestor.get("rank") or ""
    equiv = frozenset(CONFIG.subspecies_equivalents)
    species_rank = CONFIG.species_rank

    if rank == "SUBSPECIES":
        if ancestor_rank != species_rank:
            return []
        target_ranks = equiv
    elif rank == "SPECIES" and ancestor_rank not in (species_rank, *equiv):
        target_ranks = {species_rank} | equiv
    else:
        target_ranks = {rank}

    return [
        t for t in iter_descendants(ancestor, include_self=False)
        if (t.get("rank") or "").upper() in target_ranks
    ]


# ---------------------------------------------------------------------------
# Rank index
# ---------------------------------------------------------------------------

class RankingsSink:
    """Buffers one tree-depth level's computed ranking-position rows into a
    single shared staged parquet chunk (one streaming ParquetWriter, opened on
    first write and closed when the level finishes) — mirrors
    util.stats.StatsSink, just for the single position-row shape produced
    here instead of stats' several kinds. Replaces writing one
    {rank}_positions.parquet file per ancestor directory: scripts/process_tree.py
    creates one sink per level and sorts all levels' chunks into the two final
    global rankings files once the whole rankings pass completes (see
    _finalize_rankings).
    """

    def __init__(self, staging_dir: Path, level_id: str):
        self._path = staging_dir / f"{level_id}.parquet"
        self._writer: pq.ParquetWriter | None = None
        self._lock = threading.Lock()

    def write(self, table: pa.Table) -> None:
        if table.num_rows == 0:
            return
        with self._lock:
            if self._writer is None:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                self._writer = pq.ParquetWriter(self._path, table.schema)
            self._writer.write_table(table)

    def close(self) -> None:
        with self._lock:
            if self._writer is not None:
                self._writer.close()
                self._writer = None


# Upper bound on taxa x metrics looked at in one step of _write_rank_positions
# (~50 bytes of working memory each).
_RANK_BLOCK_CELLS = 10_000_000


def _metric_columns() -> pd.DataFrame:
    """Per metric in _metric_vocab: its variable and metric name, whether it's a
    class_ fraction, and the vocab index of its variable's sample count and
    total_samples (-1 if none)."""
    global _metric_columns_cache
    key = tuple(_metric_vocab)
    if _metric_columns_cache is None or _metric_columns_cache[0] != key:
        split = [k.split("::", 1) for k in _metric_vocab]
        total = [_metric_to_idx.get(f"{v}::total_samples", -1) for v, _ in split]
        _metric_columns_cache = (key, pd.DataFrame({
            "variable": [v for v, _ in split],
            "metric": [m for _, m in split],
            "is_class": [m.startswith("class_") for _, m in split],
            "count_idx": [_metric_to_idx.get(f"{v}::count", t) for (v, _), t in zip(split, total)],
            "total_idx": total,
        }))
    return _metric_columns_cache[1]


_metric_columns_cache: tuple[tuple[str, ...], pd.DataFrame] | None = None


def _rank_block(
    values: np.ndarray, rankable: np.ndarray, is_class: np.ndarray, population: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """Rank every column of values (taxa x metrics) at once, over its rankable cells.

    Returns (metric, taxon, value, position, count) arrays, ordered by metric
    then value; equal values keep taxon order and share the lowest position.
    population[m] is how many taxa have any data for metric m's variable.
    """
    metric, taxon = np.nonzero(rankable.T)
    value = values[taxon, metric]
    order = np.lexsort((value, metric))
    metric, taxon, value = metric[order], taxon[order], value[order]

    sizes = np.bincount(metric, minlength=values.shape[1])
    starts = np.cumsum(sizes) - sizes
    row = np.arange(len(metric))
    tie_start = np.ones(len(metric), dtype=bool)
    tie_start[1:] = (metric[1:] != metric[:-1]) | (value[1:] != value[:-1])
    position = np.maximum.accumulate(np.where(tie_start, row, 0)) - starts[metric]

    # A class_ metric has no cell for a taxon without that class (see
    # util/stats.py). Those are implicit zeros, below every real value.
    count = np.where(is_class & (population > 0), population, sizes)
    position += np.maximum(count - sizes, 0)[metric]

    keep = ~(is_class[metric] & (value == 0.0))
    return tuple(a[keep] for a in (metric, taxon, value, position, count[metric]))


def _dictionary(codes: np.ndarray, words: pa.Array) -> pa.DictionaryArray:
    return pa.DictionaryArray.from_arrays(pa.array(codes, type=pa.int32()), words)


def _write_rank_positions(
    ancestor: TaxonRecord,
    rank: str,
    layers: list[dict],
    sink: RankingsSink,
) -> None:
    """Rank all of ancestor's descendants of the given rank by every metric, and
    stream the result into sink: one row per (variable, metric, taxon), sorted
    by value, with position and percentile denominator baked in.

    Needs preload_stats_cache() to have run; does nothing otherwise.
    """
    if _stats_cache is None:
        return
    found = [
        (key, entry) for key in (str(t["taxon_key"]) for t in _descendants_for_rank(ancestor, rank))
        if (entry := _stats_cache.get(key)) is not None
    ]
    if not found:
        return

    columns = _metric_columns()
    taxon_keys = pa.array([key for key, _ in found], type=pa.large_string())
    sample_counts = np.array([entry[0] for _, entry in found], dtype=np.int32)
    rows = [entry[1] for _, entry in found]
    context = pa.array([str(ancestor["taxon_key"])], type=pa.large_string())
    context_label = pa.array([_resolve_context_label(ancestor)], type=pa.large_string())
    rank_name = pa.array([rank], type=pa.large_string())

    # A variable's metrics are ranked only over taxa with enough samples of it.
    count_idx = columns["count_idx"].to_numpy()
    total_idx = columns["total_idx"].to_numpy()
    needed = np.unique(np.concatenate([count_idx, total_idx]))
    needed = needed[needed >= 0]
    slot = np.full(len(columns) + 1, -1)  # last entry: index -1, "no count"
    slot[needed] = np.arange(len(needed))
    counts = np.empty((len(rows), len(needed)), dtype=np.float32)
    for i, r in enumerate(rows):
        counts[i] = r[needed]
    enough = np.column_stack([counts >= MIN_RANKING_SAMPLES, np.ones(len(rows), dtype=bool)])
    has_count = np.column_stack([~np.isnan(counts), np.zeros(len(rows), dtype=bool)])

    step = max(1, _RANK_BLOCK_CELLS // len(rows))
    for start in range(0, len(columns), step):
        part = columns.iloc[start:start + step]
        values = np.stack([r[start:start + step] for r in rows])
        rankable = ~np.isnan(values)
        if _rankings_mask is not None:
            rankable &= _rankings_mask[start:start + step]
        eligible = enough[:, slot[part["count_idx"].to_numpy()]]
        rankable &= eligible
        population = (eligible & has_count[:, slot[part["total_idx"].to_numpy()]]).sum(axis=0)
        metric, taxon, value, position, count = _rank_block(
            values, rankable, part["is_class"].to_numpy(), population,
        )
        if not len(metric):
            continue
        same = np.zeros(len(metric), dtype=np.int32)
        sink.write(pa.table({
            "taxon_key": _dictionary(taxon, taxon_keys),
            "variable": _dictionary(metric, pa.array(part["variable"], type=pa.large_string())),
            "metric": _dictionary(metric, pa.array(part["metric"], type=pa.large_string())),
            "value": pa.array(value, type=pa.float64()),
            "position": pa.array(position, type=pa.int32()),
            "count": pa.array(count, type=pa.int32()),
            "sampleCount": pa.array(sample_counts[taxon]),
            "contextTaxonId": _dictionary(same, context),
            "rank": _dictionary(same, rank_name),
            "contextLabel": _dictionary(same, context_label),
        }, schema=_POSITION_SCHEMA))


def build_rank_indexes(ancestor: TaxonRecord, layers: list[dict], sink: RankingsSink) -> None:
    """Stream this ancestor's descendant rank positions into sink."""
    ancestor_rank = ancestor.get("rank") or ""
    targets = _descendant_rank_targets(ancestor_rank)
    if not targets:
        return

    for rank in targets:
        _write_rank_positions(ancestor, rank, layers, sink)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def compute_relative_ranks(ancestor: TaxonRecord, layers: list[dict], sink: RankingsSink) -> None:
    """Compute descendant rank positions for one ancestor and stream them into
    sink. scripts/process_tree.py sorts each level's staged sink output into
    the two final global rankings files once the whole pass completes (see
    _finalize_rankings)."""
    build_rank_indexes(ancestor, layers, sink)


# ---------------------------------------------------------------------------
# Query helpers
# ---------------------------------------------------------------------------

_LOCATIONS_DIR = Path(os.environ.get("WHEREWILD_DATA_ROOT", "data")) / "gis" / "locations"
_LOC_TAXA_PATH = _LOCATIONS_DIR / "location_taxa.parquet"
_HIERARCHY_CSV = _LOCATIONS_DIR / "hierarchy.csv"


@lru_cache(maxsize=1)
def _load_gid_levels() -> dict[str, int]:
    result: dict[str, int] = {}
    try:
        with open(_HIERARCHY_CSV, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                gid = (row.get("gid") or "").strip()
                try:
                    level = int(row.get("level", ""))
                except (ValueError, TypeError):
                    continue
                if gid:
                    result[gid] = level
    except Exception:
        pass
    return result


def _gid_to_scope(gid: str) -> str:
    level = _load_gid_levels().get(gid)
    if level is not None:
        return CONFIG.location_scope_by_level.get(level, "gbif_region")
    return "gbif_region"


@lru_cache(maxsize=256)
def _location_taxon_keys(gid: str) -> tuple[frozenset[str], dict[str, int]]:
    """Return (taxon_key set, per-taxon observation counts) for a GID."""
    scope = _gid_to_scope(gid)
    try:
        tbl = _storage.read_table(
            _LOC_TAXA_PATH,
            filters=[("scope", "=", scope), ("gid", "=", gid)],
        )
        keys = frozenset(str(k) for k in tbl.column("taxon_key").to_pylist())
        counts = {
            str(k): int(c)
            for k, c in zip(
                tbl.column("taxon_key").to_pylist(),
                tbl.column("count").to_pylist(),
            )
        }
        return keys, counts
    except Exception:
        return frozenset(), {}


def _read_rank_positions(context_id: str, rank: str, variable: str, metric: str) -> list[dict]:
    """Read this (context, rank, variable, metric) group's rows from the global
    consolidated rankings file — one filtered read, pruned straight to the
    matching row group(s) since the file is physically sorted by
    (contextTaxonId, rank, variable, metric, position). Used for the sort
    metric itself, and equally for the {variable}::total_samples population
    (implicit-zero reconstruction) and {variable}::rbar lookups, since those
    are just rows with a different `metric` value in the same file."""
    path = GLOBAL_STATS_DIR / RANKINGS_FILE
    if not path.exists():
        return []
    try:
        tbl = _storage.read_sorted_table(
            path,
            columns=["taxon_key", "value", "position", "count", "sampleCount"],
            equal={"contextTaxonId": context_id, "rank": rank, "variable": variable, "metric": metric},
        )
        return tbl.to_pylist()
    except Exception:
        return []


def read_ranking_options(context_id: str, rank: str) -> dict[tuple[str, str], int]:
    """{(variable, metric): how many taxa it ranks} within a context."""
    table = _storage.read_table(
        GLOBAL_STATS_DIR / RANKING_OPTIONS_FILE,
        columns=["variable", "metric", "count"],
        filters=[("contextTaxonId", "=", context_id), ("rank", "=", rank)],
    )
    return {(variable, metric): count for variable, metric, count in zip(*(c.to_pylist() for c in table.columns))}


def resolve_context_label(taxon: TaxonRecord) -> str:
    """Public re-export of _resolve_context_label — util.upload's custom-
    upload parent-taxon ranking needs the exact same ancestor display-label
    convention the real tree pipeline uses (scientific name, falling back to
    common name, falling back to taxon_key), so a synthetic upload's ranking
    row reads identically to a real taxon's."""
    return _resolve_context_label(taxon)


def iter_rank_context_groups(context_id: str, rank: str) -> Iterator[tuple[tuple[str, str], pd.DataFrame]]:
    """Every ((variable, metric), its member rows ascending by value) ranked
    under this (context_id, rank) pair, for util.upload's parent-taxon ranking.

    One pass over the pair's stretch of the file is far cheaper than a filtered
    read per metric. One group at a time, because a kingdom's species have half
    a billion rows."""
    path = GLOBAL_STATS_DIR / RANKINGS_FILE
    if not path.exists():
        return
    parts: dict[tuple[str, str], list[pd.DataFrame]] = {}

    def finished(keys: list[tuple[str, str]]) -> Iterator[tuple[tuple[str, str], pd.DataFrame]]:
        for key in keys:
            yield key, pd.concat(parts.pop(key)).sort_values("value", kind="stable").reset_index(drop=True)

    for table in _storage.iter_sorted_table(
        path, columns=["variable", "metric", "value", "count"], equal={"contextTaxonId": context_id, "rank": rank},
    ):
        for key, group in table.to_pandas().groupby(["variable", "metric"], sort=False):
            parts.setdefault(key, []).append(group)
        yield from finished(list(parts)[:-1])  # the last one can go on in the next part
    yield from finished(list(parts))


def rank_value_against_group(value: float, group: pd.DataFrame) -> dict:
    """Where would `value` slot into this already-sorted sibling group?

    Mirrors _write_rank_positions' min-rank convention exactly: position is
    0-indexed and tied values share the lower position, which is exactly
    what np.searchsorted(..., side="left") gives for a value tied with an
    existing member. count is the group's own size + 1 -- treating `value`
    as genuinely joining the cohort, which keeps the (position+1)/count
    percentile main.py._load_relative_ranks computes in the valid [0, 1]
    range (using the group's un-incremented size would let a value ranked
    above every existing member compute to a percentile over 100%).

    `group`'s own `count` column is the group's full population size, which
    for most metrics equals len(group) -- but for a nominal/ordinal class_
    fraction metric, _write_rank_positions never writes a row for a taxon
    with zero presence in that class, so `group` only holds the nonzero
    members while `count` still reflects the TRUE population including
    those implicit zeros. `offset` (0 for every non-class_ metric) shifts a
    real nonzero `value`'s position up by however many implicit-zero
    members exist below it, exactly like _write_rank_positions' own
    class_-metric offset."""
    sorted_values = group["value"].to_numpy(dtype=np.float64)
    existing_count = int(group["count"].iloc[0]) if len(group) else len(sorted_values)
    offset = existing_count - len(sorted_values)
    local_position = int(np.searchsorted(sorted_values, value, side="left"))
    return {"position": offset + local_position, "count": existing_count + 1}


# ---------------------------------------------------------------------------
# Rank distribution density (computed on the fly from a ranking group)
# ---------------------------------------------------------------------------

# Metrics whose values live on the source variable's own scale (a location
# within its distribution); every other rankable metric is a spread, count,
# concentration, fraction, or entropy with its own scale regardless of the
# variable's value type.
_LOCATION_METRICS: frozenset[str] = frozenset({
    "min", "10th_percentile", "25th_percentile", "median",
    "75th_percentile", "90th_percentile", "max", "mean", "mode",
})


def rank_metric_value_type(variable_vtype: ValueType, metric: str) -> ValueType:
    """Value type of a ranked metric's *values* (not of the variable itself) —
    picks which KDE build_density_curve uses for a ranking group's distribution.

    Location metrics inherit the variable's scale (a circular variable's
    circular_mean/mode are bearings); differential entropy of a continuous
    variable can be negative (interval); everything else — std, variance,
    ranges, counts, rbar, circular_var/std, class_ fractions, Shannon entropy
    of a nominal/ordinal variable — is non-negative (ratio)."""
    if variable_vtype == ValueType.CIRCULAR:
        if metric in _CIRCULAR_ANGULAR_METRICS:
            return ValueType.CIRCULAR
        if metric == "entropy":
            return ValueType.INTERVAL
        return ValueType.RATIO
    if variable_vtype in (ValueType.RATIO, ValueType.INTERVAL):
        if metric in _LOCATION_METRICS:
            return variable_vtype
        if metric == "entropy":
            return ValueType.INTERVAL
    return ValueType.RATIO


def build_rank_density(values, variable_vtype: ValueType | None, metric: str) -> dict | None:
    """Density of one ranking group's metric values across its taxa.

    Returns {"count", "mean", "points", "density", "min", "max", "bandwidth",
    "mode"}, or None when build_density_curve can't build one (fewer than 2
    values) — the same gate as a taxon's own density curve. "mean" is the
    circular mean for a bearing metric."""
    if variable_vtype is None:
        return None
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return None
    value_type = rank_metric_value_type(variable_vtype, metric)
    if value_type == ValueType.CIRCULAR:
        rad = np.deg2rad(arr)
        mean = float(np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360.0)
    else:
        mean = float(arr.mean())
    curve = build_density_curve(arr, value_type)
    if curve is None:
        return None
    return {"count": n, "mean": mean, **curve}


def read_rank_density(
    context_id: str, rank: str, variable: str, metric: str, layers: list[dict],
) -> dict | None:
    """Density of a (context, rank, variable, metric) ranking group's values —
    the same population a relative-rank percentile is computed against,
    including a class_ metric's implicit-zero taxa."""
    rank_key = "SUBSPECIES" if rank in CONFIG.subspecies_equivalents else rank
    entries = _read_rank_positions(context_id, rank_key, variable, metric)
    if not entries:
        return None
    values = [float(e.get("value") or 0.0) for e in entries]
    if metric.startswith("class_"):
        full_population = int(entries[0].get("count") or len(values))
        values.extend([0.0] * max(full_population - len(values), 0))
    return build_rank_density(values, _filter_value_type(variable, layers), metric)


def _accepted_ranks(descendant_rank: str, include_species_like: bool) -> frozenset[str] | None:
    """Return accepted taxon rank set for filtering, or None if no rank filter needed."""
    if descendant_rank == CONFIG.species_rank:
        if include_species_like:
            return frozenset({CONFIG.species_rank} | set(CONFIG.subspecies_equivalents))
        return frozenset({CONFIG.species_rank})
    return None


def _empty_result(empty_reason: str, eligible_total: int = 0) -> dict:
    return {
        "total": 0,
        "matched_total": 0,
        "eligible_total": eligible_total,
        "empty_reason": empty_reason,
        "results": [],
    }


# ---------------------------------------------------------------------------
# Arbitrary stat filters — "at least 10 observations in ecoregion X",
# "avg temp < 25C", "60%+ shrubland cover", chained with scope/sort/text.
#
# Deliberately NOT raw SQL text from the client: every filter is a strict
# variable:metric:op:value tuple, validated against the known layer catalog,
# and applied via _storage.read_table's typed filters= (structured predicate
# pushdown, not a string-interpolated query) — there's no path for a client
# to inject arbitrary SQL.
# ---------------------------------------------------------------------------

class StatFilter(NamedTuple):
    variable: str
    metric: str
    op: str
    value: float
    as_count: bool = False  # nominal/ordinal class_{id} only — see _filter_tall


_FILTER_OPS = {
    "eq": lambda a, b: a == b,
    "ne": lambda a, b: a != b,
    "gt": lambda a, b: a > b,
    "gte": lambda a, b: a >= b,
    "lt": lambda a, b: a < b,
    "lte": lambda a, b: a <= b,
}


def parse_stat_filter(raw: str) -> StatFilter:
    """Parse one 'variable:metric:op:value[:count]' filter string.

    ':count' only applies to nominal/ordinal class_{id} metrics: their value
    is stored as a fraction of the taxon's total observations (see
    util/stats.py), so ':count' reconstructs and compares the raw
    observation count instead (fraction * total_samples).

    Raises ValueError on anything malformed — callers should turn that into
    a 4xx, not swallow it, since a silently-ignored filter would look like a
    query that matched nothing was actually just unfiltered.
    """
    parts = raw.split(":")
    if len(parts) not in (4, 5):
        raise ValueError(f"malformed filter {raw!r}: expected variable:metric:op:value[:count]")
    variable, metric, op, value_str, *rest = parts
    if op not in _FILTER_OPS:
        raise ValueError(f"unknown filter operator {op!r} in {raw!r}")
    try:
        value = float(value_str)
    except ValueError as exc:
        raise ValueError(f"non-numeric filter value in {raw!r}") from exc
    as_count = bool(rest) and rest[0] == "count"
    if rest and not as_count:
        raise ValueError(f"unknown filter modifier {rest[0]!r} in {raw!r}")
    return StatFilter(variable=variable, metric=metric, op=op, value=value, as_count=as_count)


def _filter_value_type(variable: str, layers: list[dict]) -> ValueType | None:
    layer = next((lay for lay in layers if lay.get("id") == variable), None)
    if layer is None:
        return None
    try:
        return ValueType(layer.get("value_type", ""))
    except ValueError:
        return None


def _filter_wide(path: Path, keys: frozenset[str], f: StatFilter) -> frozenset[str]:
    """Numerical/circular metrics are stored wide (one column per metric) —
    a single filtered column read, scoped to the candidate keys, then a
    direct comparison."""
    if not keys or not path.exists():
        return frozenset()
    try:
        tbl = _storage.read_table(
            path, columns=["taxon_key", f.metric],
            filters=[("taxon_key", "in", list(keys)), ("variable", "=", f.variable)],
        )
    except Exception:
        return frozenset()
    op = _FILTER_OPS[f.op]
    return frozenset(
        str(tk) for tk, v in zip(tbl.column("taxon_key").to_pylist(), tbl.column(f.metric).to_pylist())
        if v is not None and op(float(v), f.value)
    )


def _filter_tall(path: Path, keys: frozenset[str], f: StatFilter) -> frozenset[str]:
    """Nominal/ordinal metrics are stored tall (taxon_key, metric, value
    rows). class_{id} rows only exist for taxa with nonzero presence in that
    class (see util/stats.py) — a taxon with a total_samples row but no row
    for this specific class has an implicit value of 0.0, not missing data,
    so total_samples is always fetched alongside to tell "zero" apart from
    "no data for this variable at all"."""
    if not keys or not path.exists():
        return frozenset()
    try:
        tbl = _storage.read_table(
            path, columns=["taxon_key", "metric", "value"],
            filters=[
                ("taxon_key", "in", list(keys)), ("variable", "=", f.variable),
                ("metric", "in", [f.metric, "total_samples"]),
            ],
        )
    except Exception:
        return frozenset()
    values: dict[str, float] = {}
    totals: dict[str, float] = {}
    for tk, m, v in zip(
        tbl.column("taxon_key").to_pylist(), tbl.column("metric").to_pylist(), tbl.column("value").to_pylist(),
    ):
        if v is None:
            continue
        tk = str(tk)
        if m == "total_samples":
            totals[tk] = float(v)
        elif m == f.metric:
            values[tk] = float(v)
    op = _FILTER_OPS[f.op]
    result = set()
    for tk in keys:
        if tk not in totals and tk not in values:
            continue  # no data for this variable at all
        raw_value = values.get(tk, 0.0)  # implicit zero — see docstring
        compare_value = round(raw_value * totals.get(tk, 0.0)) if f.as_count else raw_value
        if op(compare_value, f.value):
            result.add(tk)
    return frozenset(result)


def _apply_stat_filters(candidate_keys: frozenset[str], filters: list[StatFilter], layers: list[dict]) -> frozenset[str]:
    """Narrow candidate_keys by ANDing every filter — one batched read per
    filter (not one read per taxon), scoped to whatever candidates already
    survived scope/text-search narrowing, so this stays cheap regardless of
    how large the underlying tree is."""
    keys = candidate_keys
    for f in filters:
        if not keys:
            return keys
        vtype = _filter_value_type(f.variable, layers)
        if vtype in (ValueType.RATIO, ValueType.INTERVAL):
            keys = _filter_wide(GLOBAL_STATS_DIR / NUMERICAL_STATS_FILE, keys, f)
        elif vtype == ValueType.CIRCULAR:
            keys = _filter_wide(GLOBAL_STATS_DIR / CIRCULAR_STATS_FILE, keys, f)
        elif vtype == ValueType.NOMINAL:
            keys = _filter_tall(GLOBAL_STATS_DIR / NOMINAL_STATS_FILE, keys, f)
        elif vtype == ValueType.ORDINAL:
            keys = _filter_tall(GLOBAL_STATS_DIR / ORDINAL_STATS_FILE, keys, f)
        else:
            return frozenset()  # unknown variable — can't match anything
    return keys


def _query_ranked_scoped(
    *,
    q: str | None,
    within_taxon: TaxonRecord,
    descendant_rank: str,
    sort_variable: str,
    sort_metric: str,
    sort_order: str,
    limit: int,
    offset: int,
    min_samples: int,
    include_species_like: bool,
    loc_keys: frozenset[str] | None,
    loc_counts: dict[str, int],
    reference_value: float | None = None,
    min_rbar: float | None = None,
    stat_filters: list[StatFilter] | None = None,
    layers: list[dict] | None = None,
) -> dict:
    rank_key = "SUBSPECIES" if descendant_rank in CONFIG.subspecies_equivalents else descendant_rank
    context_id = str(within_taxon["taxon_key"])

    entries = _read_rank_positions(context_id, rank_key, sort_variable, sort_metric)
    if not entries:
        return _empty_result("no_column")

    # Build reverse map: taxon_key → (raw_position, value, sample_count).
    # `count` is the same for every row in this (context, rank, variable,
    # metric) group — it's this sort's full eligible population, computed
    # once at build time (see util/rankings.py::_write_rank_positions).
    index_map: dict[str, tuple[int, float, int]] = {}
    full_population = 0
    for entry in entries:
        tk = str(entry.get("taxon_key") or "")
        if tk:
            index_map[tk] = (int(entry["position"]), float(entry.get("value") or 0.0), int(entry.get("sampleCount") or 0))
            full_population = int(entry["count"])

    # class_{id} metrics are no longer zero-expanded at write time (see
    # util/stats.py _nominal_cat_entries) — the rankings file, and thus this
    # group, only has rows for taxa with real (nonzero) presence in the
    # class; full_population above already accounts for the implicit-zero
    # taxa (see _write_rank_positions), but we still need their actual
    # taxon_keys here to synthesize zero-value entries for pagination.
    is_class_metric = sort_metric.startswith("class_")
    implicit_zero: dict[str, int] = {}  # taxon_key → sample_count, value implicitly 0.0
    if is_class_metric:
        for entry in _read_rank_positions(context_id, rank_key, sort_variable, "total_samples"):
            tk = str(entry.get("taxon_key") or "")
            if tk and tk not in index_map:
                implicit_zero[tk] = int(entry.get("sampleCount") or 0)

    eligible_keys = frozenset(index_map) | frozenset(implicit_zero)

    stat_filter_keys: frozenset[str] | None = None
    if stat_filters:
        stat_filter_keys = _apply_stat_filters(eligible_keys, stat_filters, layers or [])

    # Mode 3: restrict to text-matched taxon keys
    candidate_keys: frozenset[str] | None = None
    match_scores: dict[str, float] = {}
    match_names: dict[str, str] = {}
    if q:
        text_matches = search_taxa_by_name(q, limit=max(limit * 10, 200))
        candidate_keys = frozenset(str(t["taxon_key"]) for t, _, _ in text_matches if str(t["taxon_key"]) in eligible_keys)
        match_scores = {str(t["taxon_key"]): score for t, score, _ in text_matches}
        match_names = {str(t["taxon_key"]): name for t, _, name in text_matches}

    accepted_ranks = _accepted_ranks(descendant_rank, include_species_like)

    is_circular_bearing = sort_metric in _CIRCULAR_ANGULAR_METRICS and reference_value is not None

    # For circular sorts, optionally load rbar values for min_rbar filtering
    rbar_map: dict[str, float] = {}
    if is_circular_bearing and min_rbar is not None:
        for entry in _read_rank_positions(context_id, rank_key, sort_variable, "rbar"):
            tk = str(entry.get("taxon_key") or "")
            if tk:
                rbar_map[tk] = float(entry.get("value") or 0.0)

    # Filter — real (nonzero) entries first, then implicit-zero entries.
    # raw_pos for real entries is offset by the implicit-zero count so it
    # still reflects true ascending rank within the full population (used
    # for percentile below); implicit-zero entries occupy the remaining
    # low end of that range, tiebroken by taxon_key for stable pagination
    # since they're all tied at 0.0 with no other meaningful order.
    implicit_count = len(implicit_zero)
    filtered: list[tuple[int, str, float, int]] = []  # (raw_pos, taxon_key, value, sample_count)
    for tk, (pos, val, sc) in index_map.items():
        if candidate_keys is not None and tk not in candidate_keys:
            continue
        if loc_keys is not None and tk not in loc_keys:
            continue
        if stat_filter_keys is not None and tk not in stat_filter_keys:
            continue
        effective_sc = loc_counts.get(tk, 0) if loc_counts else sc
        if effective_sc < min_samples:
            continue
        if rbar_map and rbar_map.get(tk, 0.0) < min_rbar:
            continue
        if accepted_ranks is not None:
            taxon = get_taxon_by_id(tk)
            if taxon is None or taxon.get("rank") not in accepted_ranks:
                continue
        filtered.append((implicit_count + pos, tk, val, sc))

    for local_idx, tk in enumerate(sorted(implicit_zero)):
        if candidate_keys is not None and tk not in candidate_keys:
            continue
        if loc_keys is not None and tk not in loc_keys:
            continue
        if stat_filter_keys is not None and tk not in stat_filter_keys:
            continue
        sc = implicit_zero[tk]
        effective_sc = loc_counts.get(tk, 0) if loc_counts else sc
        if effective_sc < min_samples:
            continue
        if accepted_ranks is not None:
            taxon = get_taxon_by_id(tk)
            if taxon is None or taxon.get("rank") not in accepted_ranks:
                continue
        filtered.append((local_idx, tk, 0.0, sc))

    if is_circular_bearing:
        ref = float(reference_value)  # type: ignore[arg-type]
        if sort_order == "desc":
            filtered.sort(key=lambda e: ((ref - e[2]) % 360.0, e[1]))
        else:
            filtered.sort(key=lambda e: ((e[2] - ref) % 360.0, e[1]))
    else:
        reverse = (sort_order == "desc")
        filtered.sort(key=lambda e: (e[2], e[1]), reverse=reverse)

    total = len(filtered)
    page = filtered[offset:offset + limit]

    # Density of the whole filtered result set (not just this page), with the
    # page's slice of it marked by its first/last sort values — in sort
    # order, so a circular page's highlight runs clockwise (or counter-
    # clockwise for desc) from start to end and may wrap past 0°.
    density = build_rank_density(
        [e[2] for e in filtered], _filter_value_type(sort_variable, layers or []), sort_metric,
    )
    highlight = {"start": page[0][2], "end": page[-1][2]} if page else None

    results = []
    for local_rank, (raw_pos, tk, val, sc) in enumerate(page, start=offset + 1):
        taxon = get_taxon_by_id(tk)
        if taxon is None:
            continue
        percentile = round(raw_pos / full_population * 100, 3) if full_population > 0 else None
        results.append({
            "taxon": taxon,
            "match_score": match_scores.get(tk),
            "match_name": match_names.get(tk),
            "sample_count": loc_counts.get(tk) or sc or None,
            "sort_value": val,
            "location_count": loc_counts.get(tk) or None,
            "position": raw_pos + 1,
            "percentile": percentile,
        })

    return {
        "total": total,
        "matched_total": total,
        "eligible_total": full_population,
        "empty_reason": None if results else "no_results",
        "results": results,
        "density": density,
        "highlight": highlight,
    }


def _query_ranked_text(
    *,
    q: str,
    sort_variable: str,
    sort_metric: str,
    sort_order: str,
    limit: int,
    offset: int,
    min_samples: int,
    include_species_like: bool,
    loc_keys: frozenset[str] | None,
    loc_counts: dict[str, int],
    reference_value: float | None = None,
    min_rbar: float | None = None,
    stat_filters: list[StatFilter] | None = None,
    layers: list[dict] | None = None,
) -> dict:
    candidates = search_taxa_by_name(q, limit=max((limit + offset) * 5, 200))
    if not candidates:
        return _empty_result("no_text_matches")

    is_circular_bearing = sort_metric in _CIRCULAR_ANGULAR_METRICS and reference_value is not None
    need_rbar = is_circular_bearing and min_rbar is not None

    candidate_keys = [str(t["taxon_key"]) for t, _, _ in candidates]
    values, rbars = _batch_metric_values(candidate_keys, sort_variable, sort_metric, need_rbar=need_rbar)
    sample_counts = _batch_sample_counts(candidate_keys)
    stat_filter_keys: frozenset[str] | None = None
    if stat_filters:
        stat_filter_keys = _apply_stat_filters(frozenset(candidate_keys), stat_filters, layers or [])

    enriched: list[tuple[TaxonRecord, float, float, int, str]] = []  # taxon, score, sort_val, sc, match_name
    for taxon, score, match_name in candidates:
        tk = str(taxon["taxon_key"])
        if loc_keys is not None and tk not in loc_keys:
            continue
        if stat_filter_keys is not None and tk not in stat_filter_keys:
            continue
        val = values.get(tk)
        if val is None:
            continue
        sc = sample_counts.get(tk, 0)
        effective_sc = loc_counts.get(tk, 0) if loc_counts else sc
        if effective_sc < min_samples:
            continue
        if need_rbar:
            rbar = rbars.get(tk)
            if rbar is None or rbar < min_rbar:
                continue
        enriched.append((taxon, score, val, sc, match_name))

    if is_circular_bearing:
        ref = float(reference_value)  # type: ignore[arg-type]
        if sort_order == "desc":
            enriched.sort(key=lambda e: ((ref - e[2]) % 360.0, str(e[0]["taxon_key"])))
        else:
            enriched.sort(key=lambda e: ((e[2] - ref) % 360.0, str(e[0]["taxon_key"])))
    else:
        reverse = (sort_order == "desc")
        enriched.sort(key=lambda e: (e[2], str(e[0]["taxon_key"])), reverse=reverse)

    total = len(enriched)
    page = enriched[offset:offset + limit]

    results = []
    for taxon, score, val, sc, match_name in page:
        tk = str(taxon["taxon_key"])
        results.append({
            "taxon": taxon,
            "match_score": score,
            "match_name": match_name,
            "sample_count": loc_counts.get(tk) or sc or None,
            "sort_value": val,
            "location_count": loc_counts.get(tk) or None,
            "position": None,
            "percentile": None,
        })

    return {
        "total": total,
        "matched_total": len(candidates),
        "eligible_total": total,
        "empty_reason": None if results else "no_results",
        "results": results,
    }


def _query_text(
    *,
    q: str,
    within_taxon: TaxonRecord | None,
    descendant_rank: str | None,
    limit: int,
    offset: int,
    min_samples: int,
    include_species_like: bool,
    loc_keys: frozenset[str] | None,
    loc_counts: dict[str, int],
    stat_filters: list[StatFilter] | None = None,
    layers: list[dict] | None = None,
) -> dict:
    candidates = search_taxa_by_name(q, limit=max((limit + offset) * 5, 200))
    if not candidates:
        return _empty_result("no_text_matches")

    scope_keys: frozenset[str] | None = None
    if within_taxon is not None and descendant_rank is not None:
        scope_keys = _load_scope_keys(within_taxon, descendant_rank, include_species_like)

    accepted_ranks = _accepted_ranks(descendant_rank, include_species_like) if descendant_rank else None
    candidate_keys = [str(t["taxon_key"]) for t, _, _ in candidates]
    sample_counts = _batch_sample_counts(candidate_keys)
    stat_filter_keys: frozenset[str] | None = None
    if stat_filters:
        stat_filter_keys = _apply_stat_filters(frozenset(candidate_keys), stat_filters, layers or [])

    filtered: list[tuple[TaxonRecord, float, int, str]] = []
    for taxon, score, match_name in candidates:
        tk = str(taxon["taxon_key"])
        if scope_keys is not None and tk not in scope_keys:
            continue
        if loc_keys is not None and tk not in loc_keys:
            continue
        if stat_filter_keys is not None and tk not in stat_filter_keys:
            continue
        if accepted_ranks is not None and taxon.get("rank") not in accepted_ranks:
            continue
        sc = sample_counts.get(tk, 0)
        effective_sc = loc_counts.get(tk, 0) if loc_counts else sc
        if effective_sc < min_samples:
            continue
        filtered.append((taxon, score, sc, match_name))

    total = len(filtered)
    page = filtered[offset:offset + limit]

    results = []
    for taxon, score, sc, match_name in page:
        tk = str(taxon["taxon_key"])
        results.append({
            "taxon": taxon,
            "match_score": score,
            "match_name": match_name,
            "sample_count": loc_counts.get(tk) or sc or None,
            "sort_value": None,
            "location_count": loc_counts.get(tk) or None,
            "position": None,
            "percentile": None,
        })

    return {
        "total": total,
        "matched_total": len(candidates),
        "eligible_total": total,
        "empty_reason": None if results else ("no_text_matches" if not candidates else "no_results"),
        "results": results,
    }


def _load_scope_keys(
    within_taxon: TaxonRecord,
    descendant_rank: str,
    include_species_like: bool,
) -> frozenset[str]:
    """Return taxon_key set for all descendants of within_taxon at descendant_rank.

    This is pure scope/membership — no ranking data involved — so it's
    resolved straight from the catalog (same DFS _descendants_for_rank uses
    at build time) rather than depending on any ranking file existing.
    """
    accepted_ranks_set: set[str] = {descendant_rank}
    if descendant_rank == CONFIG.species_rank and include_species_like:
        accepted_ranks_set |= set(CONFIG.subspecies_equivalents)
    key = (str(within_taxon["taxon_key"]), frozenset(accepted_ranks_set))
    found = _scope_keys.get(key)
    if found is None:
        found = _find_scope_keys(within_taxon, accepted_ranks_set)
        if len(_scope_keys) >= 16:
            _scope_keys.clear()
        _scope_keys[key] = found
    return found


# Paging through a kingdom asks for the same 268,000 species every time
_scope_keys: dict[tuple[str, frozenset[str]], frozenset[str]] = {}


def forget_scopes() -> None:
    """After the catalog changed."""
    _scope_keys.clear()


def _find_scope_keys(within_taxon: TaxonRecord, accepted_ranks_set: set[str]) -> frozenset[str]:
    return frozenset(
        str(t["taxon_key"])
        for t in iter_descendants(within_taxon, include_self=False)
        if (t.get("rank") or "") in accepted_ranks_set
    )


def _query_catalog(
    *,
    within_taxon: TaxonRecord,
    descendant_rank: str,
    limit: int,
    offset: int,
    min_samples: int,
    include_species_like: bool,
    loc_keys: frozenset[str] | None,
    loc_counts: dict[str, int],
    stat_filters: list[StatFilter] | None = None,
    layers: list[dict] | None = None,
) -> dict:
    """Browse mode: list scope members, no sort. Scope membership (which
    taxa) and ranking/sample-count data (how many observations) are two
    separate concerns here — resolve scope from the catalog, then batch-fetch
    sample counts for just that scope in one filtered read."""
    scope_keys = _load_scope_keys(within_taxon, descendant_rank, include_species_like)
    if not scope_keys:
        return _empty_result("no_catalog")

    eligible_total = len(scope_keys)
    sample_counts = _batch_sample_counts(list(scope_keys))
    stat_filter_keys: frozenset[str] | None = None
    if stat_filters:
        stat_filter_keys = _apply_stat_filters(scope_keys, stat_filters, layers or [])

    filtered: list[tuple[TaxonRecord, int]] = []
    for tk in sorted(scope_keys):
        if loc_keys is not None and tk not in loc_keys:
            continue
        if stat_filter_keys is not None and tk not in stat_filter_keys:
            continue
        sc = sample_counts.get(tk, 0)
        effective_sc = loc_counts.get(tk, 0) if loc_counts else sc
        if effective_sc < min_samples:
            continue
        taxon = get_taxon_by_id(tk)
        if taxon is None:
            continue
        filtered.append((taxon, sc))

    total = len(filtered)
    page = filtered[offset:offset + limit]

    results = []
    for taxon, sc in page:
        tk = str(taxon["taxon_key"])
        results.append({
            "taxon": taxon,
            "match_score": None,
            "sample_count": loc_counts.get(tk) or sc or None,
            "sort_value": None,
            "location_count": loc_counts.get(tk) or None,
            "position": None,
            "percentile": None,
        })

    return {
        "total": total,
        "matched_total": total,
        "eligible_total": eligible_total,
        "empty_reason": None if results else "no_results",
        "results": results,
    }


# ---------------------------------------------------------------------------
# Public query entry point
# ---------------------------------------------------------------------------

def query_taxa(
    q: str | None,
    within_taxon: TaxonRecord | None,
    descendant_rank: str | None,
    sort_variable: str | None,
    sort_metric: str | None,
    sort_order: str,
    limit: int,
    offset: int,
    min_samples: int,
    include_species_like: bool,
    location_gid: str | None,
    reference_value: float | None = None,
    min_rbar: float | None = None,
    stat_filters: list[StatFilter] | None = None,
    layers: list[dict] | None = None,
) -> dict:
    """Search and rank taxa.

    Returns a dict with keys: total, matched_total, eligible_total, empty_reason, results.
    Each result has: taxon, match_score, sample_count, sort_value, location_count, position, percentile.

    ``reference_value`` and ``min_rbar`` are used when sorting by a circular bearing metric
    (circular_mean or mode): results are ordered by forward clockwise distance from
    reference_value, and taxa with rbar below min_rbar are excluded.

    ``stat_filters`` chains arbitrary summary-stat predicates on top of
    scope/sort/text/location — e.g. "avg temp < 25C AND at least 10
    observations in ecoregion X" — ANDed together and applied to whichever
    candidate pool the active mode already resolved (scope population, or
    text-search matches). ``layers`` (the full layer catalog) is required
    whenever stat_filters is non-empty, to resolve each filter's value type.
    """
    has_q = bool(q)
    has_scope = within_taxon is not None and bool(descendant_rank)
    has_sort = bool(sort_variable) and bool(sort_metric)

    loc_keys: frozenset[str] | None = None
    loc_counts: dict[str, int] = {}
    if location_gid:
        loc_keys, loc_counts = _location_taxon_keys(location_gid)

    if has_scope and has_sort:
        return _query_ranked_scoped(
            q=q, within_taxon=within_taxon, descendant_rank=descendant_rank,
            sort_variable=sort_variable, sort_metric=sort_metric,
            sort_order=sort_order, limit=limit, offset=offset,
            min_samples=min_samples, include_species_like=include_species_like,
            loc_keys=loc_keys, loc_counts=loc_counts,
            reference_value=reference_value, min_rbar=min_rbar,
            stat_filters=stat_filters, layers=layers,
        )
    if has_q and has_sort:
        return _query_ranked_text(
            q=q, sort_variable=sort_variable, sort_metric=sort_metric,
            sort_order=sort_order, limit=limit, offset=offset,
            min_samples=min_samples, include_species_like=include_species_like,
            loc_keys=loc_keys, loc_counts=loc_counts,
            reference_value=reference_value, min_rbar=min_rbar,
            stat_filters=stat_filters, layers=layers,
        )
    if has_q:
        return _query_text(
            q=q, within_taxon=within_taxon, descendant_rank=descendant_rank,
            limit=limit, offset=offset, min_samples=min_samples,
            include_species_like=include_species_like,
            loc_keys=loc_keys, loc_counts=loc_counts,
            stat_filters=stat_filters, layers=layers,
        )
    if has_scope:
        return _query_catalog(
            within_taxon=within_taxon, descendant_rank=descendant_rank,
            limit=limit, offset=offset, min_samples=min_samples,
            include_species_like=include_species_like,
            loc_keys=loc_keys, loc_counts=loc_counts,
            stat_filters=stat_filters, layers=layers,
        )
    return _empty_result("no_query")
