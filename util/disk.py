# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Disk-space checks and an emergency watchdog for long pipeline runs.

Usage is measured the way `df` reports it: used / (used + available). ext4
reserves ~5% of the disk for root, so used / total tops out near 95% for a
normal user and a 99% trigger on that scale would never fire. On the rebuild host's
3.6 TB disk the default 98% trip point leaves ~70 GB free.
"""
from __future__ import annotations

import os
import shutil
import threading
from collections.abc import Callable

DISK_EMERGENCY_USED_PCT = float(os.environ.get("WW_DISK_EMERGENCY_PCT", "98"))


def used_pct(path: str | os.PathLike) -> float:
    usage = shutil.disk_usage(path)
    return 100.0 * usage.used / (usage.used + usage.free)


def free_gb(path: str | os.PathLike) -> float:
    return shutil.disk_usage(path).free / 1e9


def start_disk_watchdog(
    path: str | os.PathLike,
    on_trip: Callable[[float, float], None],
    stop: threading.Event,
    *,
    threshold_pct: float | None = None,
    interval_s: float = 10.0,
    name: str = "disk-watchdog",
) -> threading.Thread:
    """Poll `path`'s disk; call on_trip(used_pct, free_gb) once when it crosses
    the threshold, then exit. Setting `stop` ends the watchdog."""
    threshold = DISK_EMERGENCY_USED_PCT if threshold_pct is None else threshold_pct

    def _run() -> None:
        while not stop.wait(interval_s):
            try:
                pct = used_pct(path)
            except OSError:
                continue
            if pct >= threshold:
                print(
                    f"[EMERGENCY] disk {pct:.1f}% used (>= {threshold:.0f}%), "
                    f"{free_gb(path):.0f} GB free",
                    flush=True,
                )
                on_trip(pct, free_gb(path))
                return

    thread = threading.Thread(target=_run, name=name, daemon=True)
    thread.start()
    return thread
