# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Enrich per-taxon occurrence parquets with time-windowed ERA5 weather statistics.

Reads temporal layers from config/gis/catalog.json (category id="temporal").
Respects VARS_TO_ENRICH env var — same semantics as enrich_tree: if set,
only enriches temporal variables whose id appears in the comma-separated list.
Non-temporal ids in VARS_TO_ENRICH are silently ignored here (enrich_tree
handles them; temporal ids are ignored there).
If VARS_TO_ENRICH is set but contains no temporal variable ids, all temporal
variables are enriched (the assumption is the list was meant for enrich_tree).

Usage:
    python -m scripts.enrich_temporal
    VARS_TO_ENRICH=precipitation,temperature_2m python -m scripts.enrich_temporal
    CLEAR_CACHE=0 python -m scripts.enrich_temporal   # keep cache for quick re-runs

The .om chunk cache under cfg.temporal_cache_dir is bounded to roughly two
layers' worth of chunks: the background prefetcher works at most one layer ahead
of processing, and each layer's chunk files are deleted once it finishes (unless
the next layer reads the same variable). Prefetching also pauses while free disk
is below TEMPORAL_MIN_FREE_GB, and the main thread refuses to download below
TEMPORAL_HARD_MIN_FREE_GB rather than filling the disk. A rebuild that has to
re-enrich most of the tree needs hundreds of GB per variable, so an unbounded
cache filled the 3.6 TB disk on 2026-12-21.

Values are saved batch by batch and go into occurrences.parquet in one rewrite
at the end, or at the start of the next run if this one doesn't get there (see
util.temporal.apply_staged_updates).

Whatever is left after a clean run is cleared at the end. If the run is
interrupted the remaining chunks stay as a warm cache for the rerun; stale .tmp
partials from an interrupted download are removed on startup.
"""
from __future__ import annotations

import _thread
import gc
import os
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc

from config.config import load_config
from util.disk import DISK_EMERGENCY_USED_PCT, free_gb, start_disk_watchdog
from util.temporal import (
    _PREFETCH_WORKERS,
    READ_TIMES,
    CellStore,
    ChunkIndex,
    ChunkRange,
    TailBuffer,
    TemporalLayer,
    _download_layer_chunk,
    apply_staged_updates,
    build_chunk_index,
    build_per_layer_occ_indices,
    clear_cells,
    drop_cells,
    fetch_source_cells,
    iter_occ_index_batches,
    load_temporal_layers,
    map_to_worklist,
    process_chunk,
    process_chunk_mode,
    process_chunk_vpd,
    process_chunk_wind,
    source_files,
    stage_updates,
    window_steps,
)

# Chunks with this many observations or fewer are read via HTTP range requests
# instead of a full download. Pre-2010 chunks and carry-forward tails are
# typically sparse, so this avoids downloading GB-sized files for a handful of points.
_RANGE_REQUEST_THRESHOLD = int(os.environ.get("TEMPORAL_RANGE_REQUEST_THRESHOLD", "1000"))

CATALOG_PATH = Path("config/gis/catalog.json")

_raw_vars = os.environ.get("VARS_TO_ENRICH", "")
VARS_TO_ENRICH: list[str] | None = [v.strip() for v in _raw_vars.split(",") if v.strip()] or None

CLEAR_CACHE: bool = os.environ.get("CLEAR_CACHE", "1") != "0"

# Free-disk floors for the chunk cache. Background prefetch waits while free space
# is under the soft floor; a download on the critical path fails under the hard
# floor instead of running the disk (and everything else on it) out of space.
_MIN_FREE_GB = float(os.environ.get("TEMPORAL_MIN_FREE_GB", "100"))
_HARD_MIN_FREE_GB = float(os.environ.get("TEMPORAL_HARD_MIN_FREE_GB", "20"))

# Emergency escape: if the disk holding the cache reaches this % used (df-style,
# see util.disk) while the stage runs, the watchdog clears the chunk cache and
# aborts the stage.
_EMERGENCY_USED_PCT = float(os.environ.get("TEMPORAL_EMERGENCY_USED_PCT", str(DISK_EMERGENCY_USED_PCT)))

# Number of occurrence rows processed per batch. Keeps peak RSS bounded
# regardless of total observation count.
_BATCH_ROWS = int(os.environ.get("TEMPORAL_BATCH_ROWS", "5000000"))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cleanup_cache(cache_dir: str) -> None:
    cache_root = Path(cache_dir)
    if not cache_root.exists():
        return
    for path in cache_root.rglob("*"):
        try:
            if path.is_file():
                path.unlink()
        except Exception as exc:
            print(f"[cleanup] failed to remove {path}: {exc}")


def _free_gb(path: str) -> float:
    return free_gb(path)


def _require_free_disk(cache_dir: str, what: str) -> None:
    free = _free_gb(cache_dir)
    if free < _HARD_MIN_FREE_GB:
        raise RuntimeError(
            f"{what}: only {free:.0f} GB free on the cache disk "
            f"(< TEMPORAL_HARD_MIN_FREE_GB={_HARD_MIN_FREE_GB:.0f}); refusing to download more chunks"
        )


class DiskEmergencyError(RuntimeError):
    pass


def _start_disk_watchdog(cache_dir: str, stop: threading.Event, tripped: threading.Event,
                         interval_s: float = 10.0) -> threading.Thread:
    """Poll disk usage; at _EMERGENCY_USED_PCT clear the chunk cache and abort.

    The abort interrupts the main thread (KeyboardInterrupt, turned into
    DiskEmergencyError in main). If the main thread is stuck in C code and doesn't
    return within two minutes, the process exits hard so the disk can't fill.
    """

    def _on_trip(_pct: float, _free: float) -> None:
        print("[EMERGENCY] clearing temporal chunk cache and aborting enrich_temporal", flush=True)
        tripped.set()
        _cleanup_cache(cache_dir)
        _thread.interrupt_main()
        if not stop.wait(120):
            print("[EMERGENCY] main thread did not stop; exiting", flush=True)
            _cleanup_cache(cache_dir)
            os._exit(75)

    return start_disk_watchdog(
        cache_dir, _on_trip, stop, threshold_pct=_EMERGENCY_USED_PCT,
        interval_s=interval_s, name="temporal-disk-watchdog",
    )


def _layer_vars(layer: TemporalLayer) -> set[str]:
    """ERA5 variables whose chunk files `layer` reads."""
    return set(layer.sources) if layer.sources else {layer.id}


def _remove_tmp_partials(cache_dir: str) -> None:
    chunks = Path(cache_dir) / "chunks"
    if not chunks.is_dir():
        return
    removed = 0
    for path in chunks.glob("*.tmp"):
        path.unlink(missing_ok=True)
        removed += 1
    if removed:
        print(f"[cleanup] removed {removed} partial chunk downloads")


def _drop_var_chunks(cache_dir: str, model: str, variables: set[str]) -> None:
    """Delete cached chunk files (and partials) for `variables`."""
    chunks = Path(cache_dir) / "chunks"
    freed = 0
    for var in variables:
        for prefix in ("chunk_", "year_"):
            for path in chunks.glob(f"{model}_{var}_{prefix}*"):
                try:
                    freed += path.stat().st_size
                    path.unlink()
                except FileNotFoundError:
                    pass
    if freed:
        print(f"[cleanup] dropped {freed / 1e9:.1f} GB of chunks for {sorted(variables)}")


def _rss_mb() -> float | None:
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        return None
    return None


def _filter_layers(all_layers: list[TemporalLayer], vars_to_enrich: list[str] | None) -> list[TemporalLayer]:
    if vars_to_enrich is None:
        return all_layers
    temporal_ids = {layer.id for layer in all_layers}
    requested = [v for v in vars_to_enrich if v in temporal_ids]
    if not requested:
        return all_layers
    requested_set = set(requested)
    return [layer for layer in all_layers if layer.id in requested_set]


# ---------------------------------------------------------------------------
# Which files a layer needs
# ---------------------------------------------------------------------------

def _secondary_indices(layer: TemporalLayer, cfg) -> dict[str, ChunkIndex]:
    indices = {}
    for var in layer.sources[1:]:
        try:
            indices[var] = build_chunk_index(layer.model, var, min_date=cfg.temporal_min_date)
        except Exception as exc:
            print(f"[warn] {layer.id}: could not build chunk index for {var} — {exc}")
    return indices


def _split_by_chunk(layer: TemporalLayer, chunk_index: ChunkIndex, occ_batch: pa.Table) -> list[tuple[ChunkRange, pa.Table]]:
    """The batch's observations per weather file of the layer's first variable, in time order."""
    worklist = map_to_worklist(occ_batch, chunk_index, layer.grid_mode, layer.grid_step, accumulated=layer.accumulated)
    if worklist.num_rows == 0:
        return []
    slices = [(e, worklist.filter(pc.equal(worklist["chunk_num"], e.chunk_num))) for e in chunk_index.ranges]
    return [(e, sl) for e, sl in slices if sl.num_rows > 0]


def _is_sparse(worklist: pa.Table) -> bool:
    return worklist.num_rows <= _RANGE_REQUEST_THRESHOLD


def _files_needed(
    layer: TemporalLayer, chunk_index: ChunkIndex, secondary: dict[str, ChunkIndex],
    chunks: list[tuple[ChunkRange, pa.Table]],
) -> list[tuple[ChunkRange, str, set | None]]:
    """(file, variable, grid cells) for everything process_chunk* will read;
    None instead of cells where the whole file is downloaded."""
    needed: dict[tuple, tuple[ChunkRange, str, set | None]] = {}
    for chunk_entry, worklist in chunks:
        cells = (
            set(zip(worklist["lat_idx"].to_pylist(), worklist["lon_idx"].to_pylist())) if _is_sparse(worklist) else None
        )
        for f in source_files(chunk_entry, layer.sources or [layer.id], secondary, chunk_index.resolution):
            for entry in f.entries():
                key = (entry.source, entry.chunk_num, f.variable, cells is None)
                if key not in needed:
                    needed[key] = (entry, f.variable, None if cells is None else set(cells))
                elif cells is not None:
                    needed[key][2].update(cells)
    return list(needed.values())


def _fetch_file(entry: ChunkRange, model: str, var: str, cells: set | None, cache_dir: str) -> None:
    if cells is None:
        _download_layer_chunk(entry, model, [var], cache_dir)
    else:
        fetch_source_cells(entry, model, var, cells, CellStore(cache_dir))


# ---------------------------------------------------------------------------
# Per-layer processing
# ---------------------------------------------------------------------------

def _run_layer(
    layer: TemporalLayer,
    occ_index_path: Path,
    cfg,
) -> None:
    print(
        f"[layer] id={layer.id} model={layer.model} agg={layer.agg} "
        f"windows={layer.windows} grid_mode={layer.grid_mode}"
    )

    chunk_var = layer.sources[0] if layer.sources else layer.id
    try:
        chunk_index = build_chunk_index(
            layer.model, chunk_var, min_date=cfg.temporal_min_date
        )
    except Exception as exc:
        print(f"[skip] {layer.id}: could not build chunk index — {exc}")
        return

    print(
        f"[chunks] {layer.id}: {len(chunk_index.ranges)} chunks, "
        f"resolution={chunk_index.resolution:.0f}s"
    )

    steps = window_steps(chunk_index.resolution, tuple(layer.windows))
    secondary_indices = _secondary_indices(layer, cfg)

    t_start = time.monotonic()
    total_rows_done = 0
    batch_num = 0

    for occ_batch in iter_occ_index_batches(occ_index_path, _BATCH_ROWS):
        batch_num += 1

        chunks = _split_by_chunk(layer, chunk_index, occ_batch)
        if not chunks:
            continue

        # Weather files that few observations need are read cell by cell over
        # the network (range-req), the others are downloaded in full first.
        n_sparse = sum(_is_sparse(sl) for _, sl in chunks)
        print(
            f"[prefetch] {layer.id} batch={batch_num}: "
            f"{len(chunks) - n_sparse} download + {n_sparse} range-req "
            f"({sum(sl.num_rows for _, sl in chunks if not _is_sparse(sl))} dense obs, "
            f"{sum(sl.num_rows for _, sl in chunks if _is_sparse(sl))} sparse obs)"
        )
        files = _files_needed(layer, chunk_index, secondary_indices, chunks)
        for kind, todo in (
            ("downloads", [f for f in files if f[2] is None]),
            ("range requests", [f for f in files if f[2] is not None]),
        ):
            if not todo:
                continue
            _require_free_disk(cfg.temporal_cache_dir, f"{layer.id} batch={batch_num}")
            t_dl = time.monotonic()
            with ThreadPoolExecutor(max_workers=_PREFETCH_WORKERS) as pool:
                futs = [pool.submit(_fetch_file, e, layer.model, v, cells, cfg.temporal_cache_dir) for e, v, cells in todo]
                for fut in futs:
                    fut.result()
            n_cells = sum(len(f[2]) for f in todo if f[2] is not None)
            print(
                f"[prefetch] {layer.id} batch={batch_num}: {kind} done — {len(todo)} files"
                f"{f', {n_cells} cells' if n_cells else ''} ({time.monotonic() - t_dl:.1f}s)"
            )

        batch_rows_done = 0
        tail_buffer: TailBuffer = {}
        batch_updates: dict[str, dict[str, list]] = {}

        # Seconds per mode: fetching/opening files, reading series, the rest
        spent = {mode: dict.fromkeys(("fetch", "read", "compute"), 0.0) for mode in ("download", "range-req")}

        for chunk_entry, chunk_worklist in chunks:
            use_range = _is_sparse(chunk_worklist)
            t_chunk = time.perf_counter()
            READ_TIMES.update(fetch=0.0, read=0.0)
            print(
                f"[chunk] {layer.id} chunk={chunk_entry.chunk_num} "
                f"obs={chunk_worklist.num_rows} mode={'range-req' if use_range else 'download'}"
            )
            try:
                if layer.id == "vapor_pressure_deficit":
                    updates, tail_buffer = process_chunk_vpd(
                        chunk_entry, chunk_worklist, tail_buffer,
                        layer.model, layer.sources, layer.id,
                        steps, chunk_index.resolution, cfg.temporal_cache_dir,
                        secondary_indices=secondary_indices,
                        range_request=use_range,
                    )
                elif layer.id in ("wind_speed_10m", "wind_direction_10m"):
                    updates, tail_buffer = process_chunk_wind(
                        chunk_entry, chunk_worklist, tail_buffer,
                        layer.model, layer.sources, layer.id,
                        steps, chunk_index.resolution, cfg.temporal_cache_dir,
                        secondary_indices=secondary_indices,
                        range_request=use_range,
                    )
                elif layer.sources:
                    updates, tail_buffer = process_chunk_mode(
                        chunk_entry, chunk_worklist, tail_buffer,
                        layer.model, layer.sources, layer.id,
                        steps, chunk_index.resolution, cfg.temporal_cache_dir,
                        secondary_indices=secondary_indices,
                        range_request=use_range,
                        source_accumulated=layer.source_accumulated,
                    )
                else:
                    updates, tail_buffer = process_chunk(
                        chunk_entry, chunk_worklist, tail_buffer,
                        layer.model, layer.id, steps, layer.agg, cfg.temporal_cache_dir,
                        range_request=use_range,
                    )
                for tpath, colmap in updates.items():
                    batch_updates.setdefault(tpath, {})
                    for col, pairs in colmap.items():
                        batch_updates[tpath].setdefault(col, []).extend(pairs)
            except Exception:
                print(f"[error] {layer.id} batch={batch_num} chunk={chunk_entry.chunk_num}")
                traceback.print_exc()
                raise

            batch_rows_done += chunk_worklist.num_rows
            times = spent["range-req" if use_range else "download"]
            for part, seconds in READ_TIMES.items():
                times[part] += seconds
            times["compute"] += time.perf_counter() - t_chunk - sum(READ_TIMES.values())

        total_rows_done += batch_rows_done
        rss = _rss_mb()
        rss_str = f" rss={rss:.0f}MB" if rss is not None else ""
        print(
            f"[batch] {layer.id} batch={batch_num} "
            f"rows={total_rows_done}{rss_str} elapsed={time.monotonic() - t_start:.0f}s"
        )

        for mode, times in spent.items():
            if any(times.values()):
                print(f"[time] {layer.id} batch={batch_num} {mode}: " + "  ".join(f"{k}={v:.0f}s" for k, v in times.items()))

        if batch_updates:
            stage_updates(batch_updates)

        gc.collect()
        pa.default_memory_pool().release_unused()

    if total_rows_done == 0:
        print(f"[skip] {layer.id}: no observations mapped to any chunk")
    else:
        print(f"[done] {layer.id} rows={total_rows_done} elapsed={time.monotonic() - t_start:.1f}s")


# ---------------------------------------------------------------------------
# Background prefetch
# ---------------------------------------------------------------------------
#
# Each layer is processed as a single pass: every dense chunk is downloaded in
# full up front, then processing runs. That download phase is pure dead time on
# the critical path (~20-45% of each layer's wall time in practice).
#
# The prefetcher below runs on its own thread from the moment the occurrence
# indices are built. It walks the layers in processing order, works out which
# files each one needs (_files_needed, as in _run_layer), and gets them ahead of
# time: whole files or, where few observations need one, only their grid cells
# (kept on disk by CellStore). Downloads land atomically via
# _download_chunk's .tmp+rename, and per-file locks stop the main thread and the
# prefetcher racing on the same file, so by the time _run_layer asks for a chunk
# it is usually already on disk and its own prefetch call returns immediately.


def _plan_layer_downloads(layer: TemporalLayer, occ_index_path: Path, cfg):
    """Yield (chunk_entry, model, variable, cells) for every file `layer` will
    need, batch by batch as in _run_layer; see _files_needed for cells."""
    chunk_index = build_chunk_index(layer.model, layer.sources[0] if layer.sources else layer.id, min_date=cfg.temporal_min_date)
    secondary = _secondary_indices(layer, cfg)
    downloads: set[tuple] = set()
    for occ_batch in iter_occ_index_batches(occ_index_path, _BATCH_ROWS):
        chunks = _split_by_chunk(layer, chunk_index, occ_batch)
        for entry, var, cells in _files_needed(layer, chunk_index, secondary, chunks):
            if cells is None:
                key = (entry.source, entry.chunk_num, var)
                if key in downloads:
                    continue
                downloads.add(key)
            yield entry, layer.model, var, cells


class _LayerGate:
    """Tracks which layer the main thread is on so the prefetcher stays at most
    one layer ahead and never re-downloads chunks of a layer already finished."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self.current = 0

    def advance(self, idx: int) -> None:
        with self._cond:
            self.current = idx
            self._cond.notify_all()

    def wait_until(self, idx: int, stop: threading.Event) -> bool:
        """Block until the main thread reaches layer `idx`; False if stopped."""
        with self._cond:
            while self.current < idx and not stop.is_set():
                self._cond.wait(timeout=1.0)
        return not stop.is_set()


def _start_prefetcher(
    active_layers: list[TemporalLayer],
    layer_index_paths: dict[str, Path],
    counts: dict[str, int],
    cfg,
    prefetch_stop: threading.Event,
    gate: _LayerGate | None = None,
) -> threading.Thread:
    """Prefetch dense chunks for layer i while the main thread is on layer i-1.

    `active_layers` indices must match the indices passed to gate.advance().
    Without a gate, nothing is held back (tests only).
    """

    def _fetch(layer_idx: int, entry, model: str, var: str, cells: set | None):
        # Skip work for a layer the main thread has already finished: its chunks
        # were (or are about to be) dropped and must not be re-downloaded.
        if gate is not None and gate.current > layer_idx:
            return None
        while not prefetch_stop.is_set() and _free_gb(cfg.temporal_cache_dir) < _MIN_FREE_GB:
            if gate is not None and gate.current > layer_idx:
                return None
            time.sleep(15)
        if prefetch_stop.is_set():
            return None
        return _fetch_file(entry, model, var, cells, cfg.temporal_cache_dir)

    def _run() -> None:
        submitted = 0
        failures = 0
        try:
            with ThreadPoolExecutor(max_workers=_PREFETCH_WORKERS) as pool:
                futs = []
                for layer_idx, layer in enumerate(active_layers):
                    if layer.derived or prefetch_stop.is_set():
                        continue
                    if counts.get(layer.id, 0) == 0:
                        continue
                    idx_path = layer_index_paths.get(layer.id)
                    if idx_path is None or not idx_path.exists():
                        continue
                    if gate is not None and not gate.wait_until(layer_idx - 1, prefetch_stop):
                        break
                    try:
                        for entry, model, var, cells in _plan_layer_downloads(layer, idx_path, cfg):
                            if prefetch_stop.is_set():
                                break
                            futs.append(pool.submit(_fetch, layer_idx, entry, model, var, cells))
                            submitted += 1
                    except Exception as exc:
                        print(f"[prefetch-bg] {layer.id}: planning failed — {exc}")
                for fut in futs:
                    if prefetch_stop.is_set():
                        break
                    try:
                        fut.result()
                    except Exception as exc:
                        failures += 1
                        print(f"[prefetch-bg] download failed — {exc}")
                if prefetch_stop.is_set():
                    pool.shutdown(wait=False, cancel_futures=True)
            print(f"[prefetch-bg] done: {submitted} files, {failures} failures")
        except Exception:
            traceback.print_exc()

    thread = threading.Thread(target=_run, name="temporal-prefetch", daemon=True)
    thread.start()
    return thread


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # No custom signal handling: Ctrl-C / SIGTERM propagate as usual and the
    # process exits immediately. Finished batches are on disk and the next
    # run picks them up, so there's nothing worth stopping cleanly for.
    cfg = load_config("global")

    Path(cfg.temporal_cache_dir).mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cfg.temporal_cache_dir)
    _remove_tmp_partials(cfg.temporal_cache_dir)
    clear_cells(cfg.temporal_cache_dir)  # the latest files are rewritten daily, so not from an earlier run

    # Left behind by a run that didn't finish: with these in, the scan below
    # finds only what is still missing.
    occ_path = Path(cfg.data_root) / "taxonomy" / cfg.occurrence_parquet_filename
    apply_staged_updates(occ_path)

    all_layers = load_temporal_layers(CATALOG_PATH)
    active_layers = _filter_layers(all_layers, VARS_TO_ENRICH)
    print(f"[init] active layers: {[layer.id for layer in active_layers]}")

    non_derived = [layer for layer in active_layers if not layer.derived]
    layer_index_paths: dict[str, Path] = {
        layer.id: cache_dir / f"occ_index_{layer.id}.parquet"
        for layer in non_derived
    }

    prefetch_stop = threading.Event()
    prefetch_thread: threading.Thread | None = None
    gate = _LayerGate()
    disk_tripped = threading.Event()
    _start_disk_watchdog(cfg.temporal_cache_dir, prefetch_stop, disk_tripped)
    try:
        print(f"[occ_index] scanning roots={list(cfg.taxonomy_roots)}")
        counts = build_per_layer_occ_indices(
            list(cfg.taxonomy_roots),
            cfg.data_root,
            cfg.occurrence_parquet_filename,
            layers=non_derived,
            index_paths=layer_index_paths,
            min_date=cfg.temporal_min_date,
        )

        if all(n == 0 for n in counts.values()):
            print("[done] no observations to enrich")
        else:
            prefetch_thread = _start_prefetcher(
                active_layers, layer_index_paths, counts, cfg, prefetch_stop, gate,
            )
            for layer_idx, layer in enumerate(active_layers):
                gate.advance(layer_idx)
                if layer.derived:
                    continue
                n = counts.get(layer.id, 0)
                if n == 0:
                    print(f"[skip] {layer.id}: no observations to enrich")
                    continue
                print(f"[occ_index] {layer.id}: {n} observations")
                _run_layer(layer, layer_index_paths[layer.id], cfg)
                # Free this layer's chunks unless the next layer reads them too.
                next_vars: set[str] = set()
                for nxt in active_layers[layer_idx + 1:]:
                    if not nxt.derived and counts.get(nxt.id, 0) > 0:
                        next_vars = _layer_vars(nxt)
                        break
                # Drop before advancing: the prefetcher may only start on the
                # layer after next once nothing is deleting under it.
                _drop_var_chunks(cfg.temporal_cache_dir, layer.model, _layer_vars(layer) - next_vars)
                later = {v for nxt in active_layers[layer_idx + 1:] if counts.get(nxt.id, 0) > 0 for v in _layer_vars(nxt)}
                drop_cells(cfg.temporal_cache_dir, layer.model, _layer_vars(layer) - later)
                gate.advance(layer_idx + 1)
            apply_staged_updates(occ_path)
    except KeyboardInterrupt:
        if disk_tripped.is_set():
            raise DiskEmergencyError(
                f"aborted: disk reached {_EMERGENCY_USED_PCT:.0f}% used; temporal chunk cache cleared"
            ) from None
        raise
    finally:
        # Always tell the prefetcher to stop; it's a daemon thread so the wait
        # is short. Nothing else runs here — cache cleanup below is reached only
        # on a clean, complete run, never on Ctrl-C / SIGTERM / a crash.
        prefetch_stop.set()
        if prefetch_thread is not None:
            prefetch_thread.join(timeout=10)

    for idx_path in layer_index_paths.values():
        try:
            if idx_path.exists():
                idx_path.unlink()
        except Exception:
            pass
    if CLEAR_CACHE:
        print(f"[cleanup] clearing cache {cfg.temporal_cache_dir}")
        _cleanup_cache(cfg.temporal_cache_dir)
    else:
        print(f"[cleanup] cache preserved (CLEAR_CACHE=0): {cfg.temporal_cache_dir}")


if __name__ == "__main__":  # pragma: no cover
    main()
