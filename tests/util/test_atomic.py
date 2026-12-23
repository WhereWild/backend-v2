# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

import json
from pathlib import Path

import pytest

import util.atomic as atomic


def test_writes_json(tmp_path: Path) -> None:
    p = tmp_path / "s.json"
    atomic.write_json_atomic(p, {"a": 1})
    assert json.loads(p.read_text()) == {"a": 1}
    assert list(tmp_path.iterdir()) == [p]


def test_failed_write_keeps_old_file(tmp_path: Path, monkeypatch) -> None:
    p = tmp_path / "s.json"
    p.write_text('{"old": true}')

    def _boom(*a, **kw):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(atomic.json, "dump", _boom)
    with pytest.raises(OSError, match="No space"):
        atomic.write_json_atomic(p, {"new": True})
    assert json.loads(p.read_text()) == {"old": True}
    assert list(tmp_path.iterdir()) == [p]
