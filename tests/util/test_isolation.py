# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import sys
from pathlib import Path

import pytest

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
