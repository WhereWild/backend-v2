# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import sys
from pathlib import Path

import pytest

from util import memory
from util.isolation import run_isolated


def test_run_isolated_runs_target_in_child(tmp_path):
    marker = tmp_path / "ran"
    run_isolated(Path.touch, marker)
    assert marker.exists()


def test_run_isolated_raises_on_child_failure():
    with pytest.raises(RuntimeError, match="exit code 3"):
        run_isolated(sys.exit, 3)


def _raise_value_error():
    raise ValueError("bad catalog")


def test_run_isolated_forwards_child_error_message():
    with pytest.raises(RuntimeError, match="ValueError: bad catalog"):
        run_isolated(_raise_value_error)


def _kill_self():
    import os
    import signal

    os.kill(os.getpid(), signal.SIGKILL)


def test_run_isolated_names_oom_kill():
    with pytest.raises(RuntimeError, match="out of memory"):
        run_isolated(_kill_self)


def test_run_isolated_returns_peak_rss_mb(tmp_path):
    peak = run_isolated(Path.touch, tmp_path / "ran")
    assert peak > 1


def test_give_back_memory_only_after_growing(monkeypatch):
    sizes = iter([5 << 30, 2 << 30, (3 << 30) - 1, 3 << 30, 3 << 30])
    monkeypatch.setattr(memory, "_kept_bytes", 0)
    monkeypatch.setattr(memory, "_resident_bytes", lambda: next(sizes))
    assert memory.give_back_memory()  # 5 GB, of which 2 GB are still used
    assert not memory.give_back_memory()
    assert memory.give_back_memory()  # 1 GB more than the 2 GB
