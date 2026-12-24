# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Compute per-taxon summary statistics, density graphs, and relative rankings.

Runs after enrich_tree has populated occurrence.parquets with GIS values.

Pass 1 — Stats (bottom-up, deepest level first):
  Each taxon combines its own rows with its children's accumulators (see
  util/stats.py). A level's taxa are independent, so they're split over
  STATS_WORKERS processes, in the order occurrences.parquet is sorted: every
  worker reads its own stretch of the file once, front to back. In any other
  order the same row groups get read and decoded over and over, which is what
  made earlier attempts at running this in parallel thrash the disk.

Pass 2 — Rankings (top-down, shallowest first):
  Ranks every taxon among each ancestor's descendants of the same rank, for
  every metric.
"""

from __future__ import annotations

import os

# OpenBLAS/OpenMP/MKL default to one thread per core, started per call. For the
# many tiny per-taxon operations here that's pure overhead (a 1411-taxon subtree
# took 5m00s with it, 2m40s without), and the stats pass runs in parallel
# processes already. Must be set before numpy/scipy are first imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import shutil
import time
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from config.config import load_config
from util.isolation import run_isolated
from util.memory import DUCKDB_MEMORY_LIMIT, give_back_memory
from util.rankings import (
    POSITION_FILE,
    RANKING_OPTIONS_FILE,
    RANKINGS_FILE,
    RankingsSink,
    compute_relative_ranks,
    preload_stats_cache,
)
from util.stats import (
    CIRCULAR_STATS_FILE,
    DENSITY_FILE,
    DENSITY_GRID_FILE,
    GLOBAL_STATS_DIR,
    NOMINAL_STATS_FILE,
    NUMERICAL_STATS_FILE,
    ORDINAL_STATS_FILE,
    TREE_ROOT,
    StatsSink,
    child_paths_of,
    compute_taxon_stats,
    delete_acc,
    preload_stats_occurrence_cache,
)
from util.taxa import TaxonRecord, get_taxon_by_id, iter_descendants
from util.tiles import load_layers

CONFIG = load_config("global")

# Each worker needs roughly 2 GB, more for the species with the most observations.
STATS_WORKERS = int(os.environ.get("WW_STATS_WORKERS") or min(8, max(1, (os.cpu_count() or 2) // 2)))
_STATS_CHUNK_TAXA = 400
LOG_INTERVAL_S = 10.0

def _load_layers() -> list[dict]:
    return load_layers()


def _fmt_duration(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}m{s:02d}s" if m else f"{s}s"


class _Progress:
    """Counts finished taxa and prints a line every LOG_INTERVAL_S."""

    def __init__(self, label: str, total: int):
        self.label, self.total = label, total
        self.done = self.failed = self._shown_done = 0
        self._t0 = self._shown_at = time.monotonic()
        self._recent: deque[tuple[float, int]] = deque([(self._t0, 0)], maxlen=12)

    def add(self, done: int, failures: list[str], at: str) -> None:
        self.done += done
        self.failed += len(failures)
        now = time.monotonic()
        for failure in failures:
            print(f"[{self.label}] FAIL [{now - self._t0:.0f}s]  {failure}", flush=True)
        if now - self._shown_at < LOG_INTERVAL_S:
            return
        self._shown_at = now
        since, before = self._recent[0]
        self._recent.append((now, self.done))
        rate = (self.done - before) / (now - since)
        eta = _fmt_duration((self.total - self.done) / rate) if rate > 0 else "?"
        print(
            f"[{self.label}] {self.done}/{self.total}  elapsed={_fmt_duration(now - self._t0)}"
            f"  eta={eta}  rate={rate:.1f}/s  ({at})", flush=True,
        )

    def finish(self) -> None:
        print(
            f"[{self.label}] done — {self.done - self.failed} ok, {self.failed} failed, "
            f"{_fmt_duration(time.monotonic() - self._t0)} total", flush=True,
        )


def _describe(node: TaxonRecord) -> str:
    return f"{node['rank']} {node['scientific_name']}"


def _setup() -> tuple[list[dict], dict[str, dict], dict[int, list[TaxonRecord]], list[int], list[int], int]:
    layers = _load_layers()
    layer_meta = {layer["id"]: layer for layer in layers}
    # Each configured root (e.g. Plantae, Fungi) is an independent tree — no
    # combining "Life" node exists above kingdom in the catalog, so this is a
    # plain union of each root's own subtree. Every downstream stats/rankings
    # step already merges purely via a taxon's own children/descendants (see
    # util/taxa.py's catalog-based parent/child index), so mixing multiple
    # roots' taxa into one all_taxa/by_depth just works — no root ever
    # aggregates into another root's context.
    all_taxa: list[TaxonRecord] = []
    for root_key in CONFIG.taxonomy_roots:
        root = get_taxon_by_id(root_key)
        if root is None:
            raise RuntimeError(f"[process_tree] root taxon {root_key} not found")
        all_taxa.extend(iter_descendants(root, include_self=True))
    total = len(all_taxa)
    by_depth: dict[int, list[TaxonRecord]] = defaultdict(list)
    for t in all_taxa:
        by_depth[t["path"].count("/")].append(t)
    stats_levels = sorted(by_depth.keys(), reverse=True)
    rank_levels = sorted(by_depth.keys())
    return layers, layer_meta, by_depth, stats_levels, rank_levels, total


_STATS_FILES = [
    ("numerical_stats", NUMERICAL_STATS_FILE),
    ("nominal_stats",   NOMINAL_STATS_FILE),
    ("ordinal_stats",   ORDINAL_STATS_FILE),
    ("circular_stats",  CIRCULAR_STATS_FILE),
    ("density",         DENSITY_FILE),
    ("density_grid",    DENSITY_GRID_FILE),
    # positions handled separately — built inline during rank index pass, merged at consolidation
]

_CONSOLIDATION_ROW_GROUP_SIZE = 50_000

# _finalize_stats and the rankings/positions builder below both do an
# ORDER BY + COPY over a glob of staged chunk files with a bare
# duckdb.connect() — the same shape that OOM-killed populate_tree's
# _consolidate, carry_forward's join+sort, and enrich_tree's finalize join
# (all now fixed the same way). Staged stat/ranking chunks are much smaller
# than raw occurrences, but applying the same defensive config here is cheap
# insurance against the same failure mode as this data grows.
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


_STATS_STAGING_DIRNAME = ".stats_staging"
_RANKINGS_STAGING_DIRNAME = ".rankings_staging"


def _stats_staging_dir() -> Path:
    return GLOBAL_STATS_DIR / _STATS_STAGING_DIRNAME


def _rankings_staging_dir() -> Path:
    return GLOBAL_STATS_DIR / _RANKINGS_STAGING_DIRNAME


def _level_marker_path(staging_dir: Path, depth: int) -> Path:
    return staging_dir / ".done" / f"level_{depth:04d}"


def _finalize_rankings(staging_dir: Path) -> None:
    """Sort the staged per-level ranking-position chunks into the two final
    global rankings files:
      - POSITION_FILE  sorted by (taxon_key, variable) — per-taxon lookup
        (main.py's "your rank in each ancestor context" display).
      - RANKINGS_FILE  sorted by (contextTaxonId, rank, variable, metric,
        position) — scoped ranking browse/search, pruned straight to the
        matching row group(s) and already in position order, so pagination
        never needs a live sort even for a near-root context.
    Two passes over the same staged chunks, one per sort order. A file that is
    already newer than all chunks is kept: a rerun after a failure in the second
    pass doesn't have to repeat the first.
    """
    GLOBAL_STATS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    chunks = sorted(staging_dir.glob("*.parquet"))
    if not chunks:
        print("[rankings] no position data staged, skipping")
        shutil.rmtree(staging_dir, ignore_errors=True)
        return

    staged_at = max(chunk.stat().st_mtime for chunk in chunks)
    con = _duckdb_connect()
    try:
        for filename, order_by in (
            (POSITION_FILE, ("taxon_key", "variable")),
            (RANKINGS_FILE, ("contextTaxonId", "rank", "variable", "metric", "position")),
        ):
            dest = GLOBAL_STATS_DIR / filename
            if dest.exists() and dest.stat().st_mtime > staged_at:
                print(f"[rankings] {filename} is already there")
                continue
            _sort_in_parts(con, chunks, dest, order_by)
            size_mb = dest.stat().st_size / 1e6
            print(f"[rankings] {filename} -> {size_mb:.0f}MB  [{time.monotonic()-t0:.1f}s]")
    finally:
        con.close()
    _write_ranking_options()
    print(f"[rankings] {RANKING_OPTIONS_FILE}  [{time.monotonic()-t0:.1f}s]")
    shutil.rmtree(staging_dir, ignore_errors=True)


def _write_ranking_options() -> None:
    """Write RANKING_OPTIONS_FILE: the first row of every group in RANKINGS_FILE."""
    keys = ["contextTaxonId", "rank", "variable", "metric"]
    dest = GLOBAL_STATS_DIR / RANKING_OPTIONS_FILE
    tmp = dest.with_suffix(".parquet.tmp")
    schema = pa.schema([*((key, pa.string()) for key in keys), ("count", pa.int32())])
    with (
        pq.ParquetFile(GLOBAL_STATS_DIR / RANKINGS_FILE, read_dictionary=keys) as rankings,
        pq.ParquetWriter(tmp, schema, compression="zstd") as writer,
    ):
        last = None  # a group can go on in the next batch
        for start in range(0, rankings.num_row_groups, 40):
            groups = range(start, min(start + 40, rankings.num_row_groups))
            table = rankings.read_row_groups(groups, columns=[*keys, "count"]).unify_dictionaries().combine_chunks()
            first = np.zeros(len(table), dtype=bool)
            first[:1] = True
            for key in keys:
                codes = table[key].chunk(0).indices.to_numpy()
                first[1:] |= codes[1:] != codes[:-1]
            options = table.filter(pa.array(first)).select(schema.names).cast(schema)
            if options.slice(0, 1).select(keys).to_pylist() == last:
                options = options.slice(1)
            last = table.slice(len(table) - 1).select(keys).cast(pa.schema(list(schema)[:-1])).to_pylist()
            writer.write_table(options)
    tmp.replace(dest)


# Sorting takes about 120 bytes of memory or disk per ranking row, and there are
# 5 billion of them.
_SORT_PART_ROWS = 500_000_000
# The API keeps the footers of these files in memory: with 50,000 rows a gigabyte each.
_RANKINGS_ROW_GROUP_SIZE = 250_000


def _sort_in_parts(
    con: duckdb.DuckDBPyConnection, sources: list[Path], dest: Path, order_by: tuple[str, ...],
    part_rows: int | None = None,
) -> None:
    """Sort parquet files into one, a range of the first column's values at a
    time, so that only one part has to fit on the disk unsorted."""
    part_rows = part_rows or _SORT_PART_ROWS
    source = f"read_parquet({[f.as_posix() for f in sources]}, union_by_name=True)"
    first, order = order_by[0], ", ".join(f'"{column}"' for column in order_by)
    options = f"(FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE {_RANKINGS_ROW_GROUP_SIZE})"

    ranges: list[list] = []  # [first value, last value, rows]
    for value, rows in con.execute(f'SELECT "{first}", count(*) FROM {source} GROUP BY 1 ORDER BY 1').fetchall():
        if ranges and ranges[-1][2] + rows <= part_rows:
            ranges[-1][1:] = [value, ranges[-1][2] + rows]
        else:
            ranges.append([value, value, rows])

    parts_dir = dest.with_name(f".{dest.name}.parts")
    shutil.rmtree(parts_dir, ignore_errors=True)
    parts_dir.mkdir()
    tmp = dest.with_suffix(".parquet.tmp")
    try:
        parts = []
        for i, (low, high, rows) in enumerate(ranges):
            t0 = time.monotonic()
            parts.append((parts_dir / f"{i:04d}.parquet").as_posix())
            con.execute(
                f"""COPY (SELECT * FROM {source} WHERE "{first}" BETWEEN '{low}' AND '{high}' ORDER BY {order})
                TO '{parts[-1]}' {options}"""
            )
            print(f"  {dest.name}: part {i + 1}/{len(ranges)}, {rows:,} rows  [{time.monotonic() - t0:.1f}s]", flush=True)
        con.execute("SET preserve_insertion_order=true")
        con.execute(f"COPY (SELECT * FROM read_parquet({parts})) TO '{tmp.as_posix()}' {options}")
        con.execute("SET preserve_insertion_order=false")
        written, staged = (
            con.execute(f"SELECT count(*) FROM {files}").fetchone()[0]
            for files in (f"read_parquet('{tmp.as_posix()}')", source)
        )
        if written != staged:
            raise RuntimeError(f"{dest.name}: {written:,} rows written of {staged:,}")
        tmp.replace(dest)
    finally:
        shutil.rmtree(parts_dir, ignore_errors=True)


def _finalize_stats(staging_dir: Path) -> None:
    """Sort each stat type's per-level chunks by taxon_key into its final
    global file — one DuckDB pass per type, replacing what used to be a
    separate glob-thousands-of-per-taxon-files consolidation stage, since
    run_stats() now streams straight into these staged chunks instead of
    one file per taxon directory."""
    GLOBAL_STATS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    kinds = [*_STATS_FILES, ("phenology_counts", "phenology_counts.parquet")]
    con = _duckdb_connect()
    try:
        for kind, filename in kinds:
            chunk_dir = staging_dir / kind
            if not chunk_dir.exists() or not any(chunk_dir.glob("*.parquet")):
                continue
            dest = GLOBAL_STATS_DIR / filename
            tmp_dest = dest.with_suffix(".parquet.tmp")
            con.execute(f"""
                COPY (
                    SELECT * FROM read_parquet('{(chunk_dir / "*.parquet").as_posix()}', union_by_name=True)
                    ORDER BY taxon_key
                ) TO '{tmp_dest.as_posix()}'
                (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE {_CONSOLIDATION_ROW_GROUP_SIZE})
            """)
            tmp_dest.replace(dest)
            print(f"[stats] {kind} -> {filename}  [{time.monotonic()-t0:.1f}s]")
    finally:
        con.close()
    shutil.rmtree(staging_dir, ignore_errors=True)


def run_consolidation() -> None:
    """Clean up now-unneeded per-node intermediate state (.acc accumulators,
    rank catalogs, and everything else under TREE_ROOT). Summary stats and
    rankings no longer need consolidating here — run_stats()/run_rankings()
    already stream them straight into their final global files (see
    _finalize_stats/_finalize_rankings).

    TREE_ROOT itself is wholly disposable at this point: every taxon's
    accumulator has already been merged upward and consumed by its parent,
    and everything the live API reads (main.py, read_phenology_counts, ...)
    comes from GLOBAL_STATS_DIR, with any TREE_ROOT-based path only a
    legacy/defensive fallback that's never actually hit once the global
    files exist. Deleting files by pattern (the old approach) left behind
    an empty directory for every one of the ~187k taxa in the tree — pure
    dead weight that still had to be rclone-synced to production on every
    push for zero benefit. Removing the whole directory avoids that; the
    next stats run recreates only the directories it actually needs.
    """
    GLOBAL_STATS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    if TREE_ROOT.exists():
        shutil.rmtree(TREE_ROOT)
        print("[consolidate] removed TREE_ROOT (all per-node intermediate state)")

    print(f"[consolidate] done — {time.monotonic() - t0:.1f}s total")


def run_stats(resume: bool = False) -> None:
    """Compute stats bottom-up into staged files per level and chunk (see
    util.stats.StatsSink), then sort those into the final global stats files.
    Resume checkpoints at the level boundary: a level with a completion marker
    from a prior run is skipped, any other is computed from scratch.

    The level pass and the final sort each run isolated (see
    util.isolation), so the pass's occurrence cache and leftover heap are
    gone before the sort's 28GB DuckDB limit starts counting.
    """
    staging_dir = _stats_staging_dir()
    run_isolated(_compute_stats, staging_dir, resume)
    print("[stats] finalizing global stats files...")
    run_isolated(_finalize_stats, staging_dir)


def _chunks(taxa: list[TaxonRecord], workers: int) -> list[list[TaxonRecord]]:
    """Consecutive runs of taxa, small enough that no worker is left with a
    long tail while the others are done."""
    size = min(_STATS_CHUNK_TAXA, max(1, len(taxa) // (workers * 4)))
    return [taxa[i:i + size] for i in range(0, len(taxa), size)]


_worker_layers: tuple[list[dict], dict[str, dict]] = ([], {})


def _init_stats_worker() -> None:
    global _worker_layers
    layers = _load_layers()
    _worker_layers = (layers, {layer["id"]: layer for layer in layers})
    preload_stats_occurrence_cache(_worker_layers[1])


def _stats_chunk(
    staging_dir: Path, chunk_id: str, taxa: list[TaxonRecord], child_paths: list[list[str]],
) -> list[str]:
    """Compute one chunk of a level into its own staged files. child_paths: those
    of each taxon, so that not every worker has to hold the catalog. Returns the
    failures."""
    layers, layer_meta = _worker_layers
    failures = []
    sink = StatsSink(staging_dir, chunk_id)
    for node, children in zip(taxa, child_paths, strict=True):
        try:
            compute_taxon_stats(node, layers=layers, layer_meta=layer_meta, sink=sink, child_paths=children)
        except Exception as exc:
            failures.append(f"{_describe(node)}: {exc!r}")
        give_back_memory()
    sink.close()
    return failures


def _compute_stats(staging_dir: Path, resume: bool) -> None:
    _, _, by_depth, stats_levels, _, total = _setup()
    print(f"[process_tree] {total} taxa — stats:{STATS_WORKERS} workers" + (" — RESUME" if resume else ""))

    if not resume and staging_dir.exists():
        shutil.rmtree(staging_dir)
    (staging_dir / ".done").mkdir(parents=True, exist_ok=True)

    progress = _Progress("stats", total)
    with ProcessPoolExecutor(
        max_workers=STATS_WORKERS, mp_context=get_context("spawn"), initializer=_init_stats_worker,
    ) as pool:
        for depth in stats_levels:
            taxa = sorted(by_depth[depth], key=lambda t: str(t["taxon_key"]))  # file order
            marker = _level_marker_path(staging_dir, depth)
            if resume and marker.exists():
                progress.add(len(taxa), [], f"level {depth} already done")
                continue
            # An interrupted run may have split this level differently.
            for stale in staging_dir.glob(f"*/{marker.name}_*.parquet"):
                stale.unlink()
            futures = {
                pool.submit(
                    _stats_chunk, staging_dir, f"{marker.name}_{i:05d}", chunk,
                    [child_paths_of(t["taxon_key"]) for t in chunk],
                ): chunk
                for i, chunk in enumerate(_chunks(taxa, STATS_WORKERS))
            }
            for future in as_completed(futures):
                chunk = futures[future]
                progress.add(len(chunk), future.result(), _describe(chunk[-1]))
            marker.touch()
            for child in by_depth.get(depth + 1, []):
                delete_acc(child)
    progress.finish()


def run_rankings() -> None:
    """Compute relative rankings, streaming each tree-depth level's computed
    position rows straight into a shared per-level staging chunk (see
    util.rankings.RankingsSink) instead of one {rank}_positions.parquet file
    per ancestor directory, then sort those chunks into the two final global
    rankings files. Same pattern as run_stats()/StatsSink — nothing gets
    written under the tree directories at all.

    The level pass and the final sort each run isolated (see
    util.isolation). Run in one process, the pass's preloaded stats cache
    and leftover heap (~36GB RSS by its end) stacked on top of the sort's
    28GB DuckDB limit, and the whole rebuild was OOM-killed 14s into the
    first sort (53.5GB RSS + 5.5GB swap), after a 3h44m pass.
    """
    staging_dir = _rankings_staging_dir()
    run_isolated(_compute_rankings, staging_dir)
    print("[rankings] finalizing global rankings files...")
    run_isolated(_finalize_rankings, staging_dir)


def _compute_rankings(staging_dir: Path) -> None:
    layers, _, by_depth, _, rank_levels, total = _setup()
    print(f"[process_tree] {total} taxa — rankings")
    preload_stats_cache(layers)

    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    progress = _Progress("rankings", total)
    for depth in rank_levels:
        sink = RankingsSink(staging_dir, f"level_{depth:04d}")
        for node in by_depth[depth]:
            failures = []
            try:
                compute_relative_ranks(node, layers=layers, sink=sink)
            except Exception as exc:
                failures.append(f"{_describe(node)}: {exc!r}")
            progress.add(1, failures, _describe(node))
        sink.close()
    progress.finish()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=["stats", "rankings", "consolidate", "all"],
        default="all",
        help="Run stats, rankings, consolidate, or all (default: all).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip tree-depth levels whose stats are already finalized (for restarts).",
    )
    args, _ = parser.parse_known_args()

    try:
        _setup()
    except RuntimeError as exc:
        print(str(exc))
        return

    print(f"[process_tree] phase:{args.phase}" + (" — RESUME" if args.resume else ""))

    if args.phase in ("stats", "all"):
        run_stats(resume=args.resume)
        if args.phase == "all":
            print("[process_tree] stats complete — starting rankings pass")

    if args.phase in ("rankings", "all"):
        run_rankings()
        if args.phase == "all":
            print("[process_tree] rankings complete — starting consolidation pass")

    if args.phase in ("consolidate", "all"):
        run_consolidation()


if __name__ == "__main__":  # pragma: no cover
    main()
