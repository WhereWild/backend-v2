# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

import scripts.enrich_tree as et
import util.gis as gis
import util.remote_layers as rl
from util.tiles import resolve_layer_path


@pytest.fixture
def layer_dir(tmp_path):
    """A 'remote' directory with one tiled raster: value = row * 1000 + col."""
    d = tmp_path / "remote"
    d.mkdir()
    data = (np.arange(600)[:, None] * 1000 + np.arange(600)[None, :]).astype("int32")
    with rasterio.open(d / "elevation.tif", "w", driver="GTiff", width=600, height=600, count=1, dtype="int32",
                       crs="EPSG:4326", transform=from_origin(0, 60, 0.1, 0.1), tiled=True, compress="deflate") as ds:
        ds.write(data, 1)
    (d / "notes.txt").write_text("not a layer")
    return d


@pytest.fixture
def second_dir(tmp_path):
    d = tmp_path / "remote2"
    d.mkdir()
    (d / "small.tif").write_bytes(bytes(range(200)) * 10)
    (d / "zones.parquet").write_bytes(b"p" * 5000)
    return d


@pytest.fixture
def served(layer_dir, second_dir, tmp_path, monkeypatch):
    """serve_remote_layers with the server run here instead of over ssh. Yields the server processes."""
    procs = []

    def connect(host, directories, port):
        procs.append(subprocess.Popen([sys.executable, "-c", rl._SERVER, str(port), *directories], stdin=subprocess.PIPE))
        return procs[-1]

    monkeypatch.setattr(rl, "_connect", connect)
    monkeypatch.setenv(rl.SOURCE_ENV, f"otherhost:{layer_dir}:{second_dir}")
    monkeypatch.setenv("WHEREWILD_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setattr(rl, "FETCH_MAX_GB", 2e-6)  # elevation.tif is read in place, the 2 KB files are copied
    monkeypatch.setitem(rl._GDAL_ENV, "GDAL_HTTP_MAX_RETRY", "0")
    with rl.serve_remote_layers():
        yield procs


POINTS = np.array([[59.95, 0.05], [30.05, 29.95], [0.05, 59.95], [45.55, 12.35]])


def test_does_nothing_when_not_configured(monkeypatch, tmp_path):
    monkeypatch.delenv(rl.SOURCE_ENV, raising=False)
    with rl.serve_remote_layers():
        assert rl.remote_layer_path("elevation.tif") is None
        assert resolve_layer_path(tmp_path, "elevation.tif") == tmp_path / "elevation.tif"


def test_bad_setting_raises(monkeypatch):
    monkeypatch.setenv(rl.SOURCE_ENV, "/just/a/path")
    with pytest.raises(RuntimeError, match="host:/path"), rl.serve_remote_layers():
        pass


def test_unreachable_raises_and_restores_environment(monkeypatch):
    monkeypatch.setenv(rl.SOURCE_ENV, "otherhost:/layers")
    monkeypatch.setattr(rl, "_connect", lambda *a: subprocess.Popen(["false"], stdin=subprocess.PIPE))
    with pytest.raises(RuntimeError, match="can't read the remote layers"), rl.serve_remote_layers():
        pass
    assert rl._URL_ENV not in os.environ


def test_only_missing_layers_come_from_the_remote(served, tmp_path):
    local = tmp_path / "local"
    local.mkdir()
    remote = resolve_layer_path(local, "elevation.tif")
    assert rl.is_remote(remote)
    assert remote.exists()
    assert resolve_layer_path(local, "bio1.tif") == local / "bio1.tif"
    assert not resolve_layer_path(local, "notes.txt").exists()
    (local / "elevation.tif").touch()
    assert resolve_layer_path(local, "elevation.tif") == local / "elevation.tif"


def test_server_only_gives_out_layers(served):
    url = os.environ[rl._URL_ENV]
    for name in ("notes.txt", "../remote/elevation.tif", "%2e%2e/remote/elevation.tif"):
        with pytest.raises(urllib.error.HTTPError, match="404"):
            urllib.request.urlopen(url + name)


def test_remote_samples_equal_local(served, layer_dir, tmp_path, monkeypatch):
    remote = resolve_layer_path(tmp_path, "elevation.tif")
    monkeypatch.setattr(et, "_MEMORY_MB_THRESHOLD", -1)  # take the large-raster path
    lats, lons = POINTS[:, 0], POINTS[:, 1]
    local_vals = et._sample_cog_batch(layer_dir / "elevation.tif", "twi", lats, lons, 0.5, 1.0)
    assert local_vals.tolist() == pytest.approx([1.0, 299 * 500 + 299 * 0.5 + 1, 599 * 500 + 599 * 0.5 + 1, 144 * 500 + 123 * 0.5 + 1])
    assert et._sample_cog_batch(remote, "twi", lats, lons, 0.5, 1.0).tolist() == local_vals.tolist()


def test_lost_connection_fails_the_read(served, tmp_path, monkeypatch):
    remote = resolve_layer_path(tmp_path, "elevation.tif")
    monkeypatch.setattr(rl, "_connect", lambda *a: subprocess.Popen(["false"], stdin=subprocess.PIPE))
    monkeypatch.setattr(gis, "LAYERS_DIR", tmp_path)
    monkeypatch.setattr(rl, "_RECONNECT_WAIT_S", 1.0)
    served[0].kill()
    served[0].wait()
    with pytest.raises(rasterio.errors.RasterioIOError):
        et._sample_cog_batch(remote, "twi", POINTS[:, 0], POINTS[:, 1], 1.0, 0.0)
    with pytest.raises(rasterio.errors.RasterioIOError):
        gis.sample_slope_batch(POINTS[1:2, 0], POINTS[1:2, 1], strict=True)
    # The API's use of the same function still just has no value.
    assert gis.sample_slope_batch(POINTS[1:2, 0], POINTS[1:2, 1]) == [None]


def test_reconnects(served, tmp_path):
    served[0].kill()
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        try:
            urllib.request.urlopen(os.environ[rl._URL_ENV], timeout=1).close()
            break
        except OSError:
            time.sleep(0.1)
    assert len(served) >= 2
    with rasterio.open(resolve_layer_path(tmp_path, "elevation.tif")) as ds:
        assert ds.shape == (600, 600)


def test_reads_made_while_the_connection_is_down_are_done_again(served, layer_dir, tmp_path, monkeypatch):
    remote = resolve_layer_path(tmp_path, "elevation.tif")
    monkeypatch.setattr(et, "_MEMORY_MB_THRESHOLD", -1)
    lats, lons = POINTS[:, 0], POINTS[:, 1]
    expected = et._sample_cog_batch(layer_dir / "elevation.tif", "twi", lats, lons, 1.0, 0.0)
    served[0].kill()
    served[0].wait()
    # The first open and reads hit a closed port.
    assert et._sample_cog_batch(remote, "twi", lats, lons, 1.0, 0.0).tolist() == expected.tolist()
    assert len(served) >= 2


def test_a_read_that_keeps_failing_raises(served, tmp_path):
    calls = []

    def read():
        calls.append(1)
        raise rasterio.errors.RasterioIOError("bad block")

    with pytest.raises(rasterio.errors.RasterioIOError, match="bad block"):
        rl.retry_reads(resolve_layer_path(tmp_path, "elevation.tif"), read)
    assert len(calls) == rl._ATTEMPTS
    calls.clear()
    with pytest.raises(rasterio.errors.RasterioIOError):
        rl.retry_reads(tmp_path / "local.tif", read)
    assert len(calls) == 1


def test_small_files_are_copied_once_and_removed_at_the_end(layer_dir, second_dir, tmp_path, monkeypatch):
    monkeypatch.setenv(rl.SOURCE_ENV, f"otherhost:{layer_dir}:{second_dir}")
    monkeypatch.setenv("WHEREWILD_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setattr(rl, "FETCH_MAX_GB", 2e-6)
    monkeypatch.setattr(rl, "_connect", lambda host, dirs, port: subprocess.Popen(
        [sys.executable, "-c", rl._SERVER, str(port), *dirs], stdin=subprocess.PIPE))
    with rl.serve_remote_layers():
        small = resolve_layer_path(tmp_path, "small.tif")
        assert not rl.is_remote(small)
        assert small.read_bytes() == (second_dir / "small.tif").read_bytes()
        before = small.stat().st_mtime_ns
        assert resolve_layer_path(tmp_path, "small.tif") == small
        assert small.stat().st_mtime_ns == before
        # Not a raster, so it is copied whatever its size.
        assert resolve_layer_path(tmp_path, "zones.parquet").read_bytes() == b"p" * 5000
        assert rl.is_remote(resolve_layer_path(tmp_path, "elevation.tif"))
    assert list((tmp_path / "data" / "tmp").iterdir()) == []


def test_copy_continues_after_a_lost_connection(served, second_dir, tmp_path):
    served[0].kill()
    served[0].wait()
    assert resolve_layer_path(tmp_path, "small.tif").read_bytes() == (second_dir / "small.tif").read_bytes()


def test_copy_that_keeps_failing_raises(served, tmp_path, monkeypatch):
    rl._listing(os.environ[rl._URL_ENV])
    monkeypatch.setattr(rl, "_RECONNECT_WAIT_S", 1.0)
    monkeypatch.setattr(rl, "_connect", lambda *a: subprocess.Popen(["false"], stdin=subprocess.PIPE))
    served[0].kill()
    served[0].wait()
    with pytest.raises(OSError, match="can't copy small.tif"):
        resolve_layer_path(tmp_path, "small.tif")
