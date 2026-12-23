# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

import multiprocessing
import resource
import traceback
from collections.abc import Callable


def _peak_rss_mb() -> float:
    # ru_maxrss is in KB on Linux. RUSAGE_CHILDREN covers processes this one
    # waited on, e.g. a nested run_isolated.
    self_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return max(self_kb, child_kb) / 1024.0


def _child_main(conn, target: Callable[..., object], args: tuple) -> None:
    try:
        target(*args)
    except SystemExit:
        raise
    except BaseException as e:
        conn.send(("error", f"{type(e).__name__}: {e}", traceback.format_exc()))
        conn.close()
        raise
    conn.send(("ok", _peak_rss_mb(), None))
    conn.close()


def run_isolated(target: Callable[..., object], *args: object) -> float:
    """Run target(*args) in a fresh spawned process and wait for it.

    For pipeline phases whose memory must be gone before the next phase
    starts. Python frees large arrays, rasterio/GDAL buffers and caches, but
    glibc's allocator mostly doesn't return that memory to the OS, so a
    process that ran a heavy pass keeps tens of GB of RSS for the rest of its
    life. A phase run here gives all of it back when its process exits.

    Spawning the next phase isn't enough on its own: the parent then sits in
    join() still holding everything. Both the heavy pass and whatever follows
    it need to run this way, so the parent stays small.

    spawn (not fork) gives each child a genuinely fresh interpreter and heap.
    It also re-imports the target's module, so any runtime override of a
    module global (tests patch them) is lost in the child: pass paths and
    settings explicitly as args.

    Returns the child's peak RSS in MB (its own or that of any process it
    waited on, whichever is larger), so callers can log memory per phase.

    Raises RuntimeError if the child exits non-zero, carrying the child's own
    error message when it raised, or naming an OOM kill (signal 9).
    """
    ctx = multiprocessing.get_context("spawn")
    recv, send = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child_main, args=(send, target, args))
    proc.start()
    send.close()
    try:
        result = recv.recv()  # blocks until the child reports or dies (EOF)
    except EOFError:
        result = None
    proc.join()
    recv.close()
    name = getattr(target, "__name__", repr(target))
    if proc.exitcode == 0 and result and result[0] == "ok":
        return float(result[1])
    if result and result[0] == "error":
        raise RuntimeError(f"{name} subprocess failed: {result[1]}")
    if proc.exitcode == -9:
        raise RuntimeError(f"{name} subprocess was killed by signal 9 (exit code -9), most likely out of memory")
    raise RuntimeError(f"{name} subprocess failed (exit code {proc.exitcode})")
