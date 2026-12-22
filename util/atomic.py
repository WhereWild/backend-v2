# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Crash- and disk-full-safe file writes."""
from __future__ import annotations

import json
import os
from pathlib import Path


def write_json_atomic(path: Path, obj: object, *, indent: int | None = 2) -> None:
    """Write JSON via a temp file + rename so `path` is never left empty or partial.

    Path.write_text truncates first, so a failed write (e.g. disk full) leaves a
    0-byte file; that wiped data/sync_state.json on 2026-12-21.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=indent)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
