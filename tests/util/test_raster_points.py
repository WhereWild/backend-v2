# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

import util.raster_points as rp

SHAPE = (150, 230)  # not a multiple of the tile size


@pytest.fixture
def raster(tmp_path):
    data = np.random.default_rng(0).integers(0, 30_000, SHAPE).astype("int16")
    path = tmp_path / "r.tif"
    with rasterio.open(path, "w", driver="GTiff", height=SHAPE[0], width=SHAPE[1], count=1, dtype="int16",
                       crs="EPSG:4326", transform=from_origin(-10, 20, 0.1, 0.1), tiled=True,
                       blockxsize=16, blockysize=16) as ds:
        ds.write(data, 1)
    return path, data


@pytest.mark.parametrize(("n", "threads", "max_run"), [(1, 4, 8), (40, 1, 8), (5000, 4, 1), (5000, 4, 8), (5000, 3, 100)])
def test_same_as_indexing_the_whole_raster(raster, monkeypatch, n, threads, max_run):
    monkeypatch.setattr(rp, "_THREADS", threads)
    monkeypatch.setattr(rp, "_MAX_RUN", max_run)
    path, data = raster
    rng = np.random.default_rng(n)
    rows, cols = rng.integers(0, SHAPE[0], n), rng.integers(0, SHAPE[1], n)
    np.testing.assert_array_equal(rp.read_pixels(path, rows, cols), data[rows, cols])


def test_outside_the_raster_is_nan(raster):
    path, data = raster
    out = rp.read_pixels(path, np.array([-1, 0, 150, 5]), np.array([0, 0, 0, 230]))
    np.testing.assert_array_equal(out, [np.nan, data[0, 0], np.nan, np.nan])


def test_no_points(raster):
    assert rp.read_pixels(raster[0], np.array([], dtype=int), np.array([], dtype=int)).size == 0


def test_failed_read_raises_only_when_strict(raster):
    path, _ = raster
    path.write_bytes(path.read_bytes()[:20_000])  # tiles are missing at the end
    rows, cols = np.array([0, 149]), np.array([0, 229])
    with pytest.raises(rasterio.errors.RasterioError):
        rp.read_pixels(path, rows, cols)
    assert np.isnan(rp.read_pixels(path, rows, cols, strict=False)[1])
