# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

import shutil
import threading
from collections import namedtuple
from pathlib import Path

import util.disk as disk

_Usage = namedtuple("_Usage", "total used free")


def test_used_pct_is_df_style(monkeypatch, tmp_path: Path) -> None:
    # 1000 total, 50 root-reserved: used/total = 90%, df-style = 900/950.
    monkeypatch.setattr(shutil, "disk_usage", lambda _: _Usage(1000, 900, 50))
    assert abs(disk.used_pct(tmp_path) - 100 * 900 / 950) < 1e-9


def test_watchdog_trips_once(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(disk, "used_pct", lambda _: 99.0)
    trips: list = []
    done = threading.Event()
    stop = threading.Event()
    t = disk.start_disk_watchdog(tmp_path, lambda p, f: (trips.append(p), done.set()), stop,
                                 threshold_pct=98, interval_s=0.01)
    assert done.wait(5)
    t.join(timeout=5)
    assert trips == [99.0]


def test_watchdog_quiet_and_stoppable(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(disk, "used_pct", lambda _: 50.0)
    trips: list = []
    stop = threading.Event()
    t = disk.start_disk_watchdog(tmp_path, lambda p, f: trips.append(p), stop,
                                 threshold_pct=98, interval_s=0.01)
    t.join(timeout=0.1)
    stop.set()
    t.join(timeout=5)
    assert not t.is_alive()
    assert trips == []
