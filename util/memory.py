# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared memory budget for the rebuild pipeline.

Each pipeline stage, and each heavy phase inside one, runs in its own process
(util.isolation), so at any time one phase has the machine to itself. Its
budget: one DuckDB query (DUCKDB_MEMORY_LIMIT) plus the phase's own Python data.
The default fits a 64 GB host; override it in .env on smaller ones.
"""

from __future__ import annotations

import contextlib
import ctypes
import os

DUCKDB_MEMORY_LIMIT = os.environ.get("WW_DUCKDB_MEMORY_LIMIT", "28GB")

_kept_bytes = 0


def give_back_memory(grown_bytes: int = 1 << 30) -> bool:
    """Return freed memory to the system if this process has grown by
    grown_bytes since the last time. Returns whether it did.

    For loops over items of very different sizes: glibc and Arrow keep what a
    large one used for the rest of the process's life, so parallel workers each
    end up at the size of the largest item they ever had. Cheap to call often.
    """
    global _kept_bytes
    if _resident_bytes() < _kept_bytes + grown_bytes:
        return False
    import pyarrow as pa

    pa.default_memory_pool().release_unused()
    with contextlib.suppress(OSError, AttributeError):  # no glibc
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    _kept_bytes = _resident_bytes()
    return True


def _resident_bytes() -> int:
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except OSError:  # not Linux
        return 0
