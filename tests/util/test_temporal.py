# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import util.temporal as tu

N = 1000


@pytest.fixture
def occ(tmp_path):
    path = tmp_path / "occurrences.parquet"
    pq.write_table(pa.table({
        "catalogNumber": [str(i) for i in range(N)],
        "t": pa.array([None if i % 3 == 0 else float(i) for i in range(N)]),
    }), path, row_group_size=130)
    return path


def _stage(occ, **columns):
    tu.stage_updates({str(occ): {
        name: [(np.asarray(ids), np.asarray(vals, dtype=float)) for ids, vals in pairs] for name, pairs in columns.items()
    }})


def _read(occ):
    return pq.read_table(occ).to_pydict()


def test_same_as_updating_a_list(occ, monkeypatch):
    monkeypatch.setattr(tu, "_UPDATE_BATCH_ROWS", 37)  # smaller than, and not aligned with, the row groups
    rng = np.random.default_rng(0)
    expected = {**_read(occ), "p": [None] * N}
    for _ in range(12):
        batch = {}
        for name in rng.permutation(["t", "p"])[:rng.integers(1, 3)]:
            batch[name] = [(ids := rng.choice(N, rng.integers(1, 300), replace=False), rng.normal(size=len(ids)))
                           for _ in range(2)]
            for ids, vals in batch[name]:
                for i, v in zip(ids, vals):
                    expected[name][i] = v
        _stage(occ, **batch)
    tu.apply_staged_updates(occ)
    assert _read(occ) == expected
    assert [p.name for p in occ.parent.iterdir()] == [occ.name]


def test_nan_is_a_value_and_null_leaves_the_row_alone(occ):
    _stage(occ, t=[([1], [np.nan])], p=[([2], [5.0])])
    tu.apply_staged_updates(occ)
    out = _read(occ)
    assert np.isnan(out["t"][1])
    assert out["t"][2] == 2.0
    assert out["t"][3] is None
    assert out["p"][:3] == [None, None, 5.0]


def test_nothing_staged(occ):
    before = occ.read_bytes()
    tu.stage_updates({})
    tu.stage_updates({str(occ): {"t": []}})
    assert not tu.has_staged_updates(occ)
    tu.apply_staged_updates(occ)
    assert occ.read_bytes() == before


def test_updates_for_another_file_are_dropped(occ, capsys):
    _stage(occ, t=[([0], [1.0])])
    table = pq.read_table(occ)
    pq.write_table(table.take(np.arange(N)[::-1].copy()), occ)
    before = occ.read_bytes()
    tu.apply_staged_updates(occ)
    assert "dropping 1 staged" in capsys.readouterr().out
    assert occ.read_bytes() == before
    assert not tu.has_staged_updates(occ)


def test_a_copy_of_the_file_is_still_the_same_file(occ):
    _stage(occ, t=[([0], [1.0])])
    data = occ.read_bytes()
    occ.unlink()
    occ.write_bytes(data)
    tu.apply_staged_updates(occ)
    assert _read(occ)["t"][0] == 1.0


def test_failure_while_applying_loses_nothing(occ, monkeypatch):
    _stage(occ, t=[([0, 999], [1.0, 2.0])])
    before = occ.read_bytes()
    patch_table, calls = tu._patch_table, []

    def fail_later(*args):
        calls.append(1)
        if len(calls) == 5:
            raise OSError("disk")
        return patch_table(*args)

    monkeypatch.setattr(tu, "_patch_table", fail_later)
    with pytest.raises(OSError, match="disk"):
        tu.apply_staged_updates(occ)
    assert occ.read_bytes() == before
    assert not list(occ.parent.glob("*.tmp")) + list(occ.parent.glob(".*.tmp"))
    monkeypatch.setattr(tu, "_patch_table", patch_table)
    tu.apply_staged_updates(occ)
    assert [_read(occ)["t"][i] for i in (0, 999)] == [1.0, 2.0]


# ---------------------------------------------------------------------------
# fetch_cells
# ---------------------------------------------------------------------------

class _Grid:
    """A weather file of 10 × 20 cells, compressed 6 neighbours at a time."""
    shape, chunks = (10, 20, 5), (1, 6, 5)

    def __init__(self, fail=None):
        self.requests, self.fail = [], fail or (lambda n, la: False)

    def series(self, la, lo):
        return np.arange(5, dtype=np.float32) + 100 * la + lo

    def __getitem__(self, key):
        la, lo, _ = key
        self.requests.append((la, lo))
        if self.fail(len(self.requests), la):
            raise OSError("reset")
        return np.stack([self.series(la, x) for x in range(lo.start, lo.stop)]) if isinstance(lo, slice) else self.series(la, lo)


@pytest.fixture(autouse=True)
def _no_retry_wait(monkeypatch):
    monkeypatch.setattr(tu, "_FETCH_RETRY_WAIT_S", 0)


@pytest.fixture(params=["disk", "memory"])
def store(request, tmp_path):
    return tu.CellStore(str(tmp_path), {} if request.param == "memory" else None)


def test_cells_are_fetched_once_and_neighbours_together(store):
    grid = _Grid()
    shape, got = tu.fetch_cells("f", lambda: grid, [(1, 0), (1, 5), (1, 6), (2, 3)], store)
    assert shape == grid.shape
    assert sorted(grid.requests, key=str) == [(1, 6), (1, slice(0, 6)), (2, 3)]
    for (la, lo), series in got.items():
        np.testing.assert_array_equal(series, grid.series(la, lo))
    _, again = tu.fetch_cells("f", lambda: pytest.fail("opened"), [(1, 5), (2, 3)], store)
    assert again.keys() == {(1, 5), (2, 3)}
    tu.fetch_cells("f", lambda: grid, [(1, 5), (9, 9)], store)
    assert len(grid.requests) == 4


def test_cells_outside_the_grid_are_moved_to_its_edge(store):
    assert tu.fetch_cells("f", _Grid, [(10, 25)], store)[1].keys() == {(9, 19)}


def test_a_failed_request_is_made_again(store):
    grid = _Grid(fail=lambda n, la: n < 3)
    assert (1, 0) in tu.fetch_cells("f", lambda: grid, [(1, 0)], store)[1]


def test_cells_that_keep_failing_are_reported_and_not_kept(store, capsys):
    bad = _Grid(fail=lambda n, la: la == 1)
    assert tu.fetch_cells("f", lambda: bad, [(1, 0), (2, 0)], store)[1].keys() == {(2, 0)}
    assert "1 of 2 cells failed" in capsys.readouterr().out
    assert tu.fetch_cells("f", _Grid, [(1, 0), (2, 0)], store)[1].keys() == {(1, 0), (2, 0)}


def test_raises_when_nothing_can_be_read(store):
    with pytest.raises(OSError, match="reset"):
        tu.fetch_cells("f", lambda: _Grid(fail=lambda n, la: True), [(1, 0), (2, 0)], store)


def test_wind_direction_stays_null_when_one_component_cannot_be_read(tmp_path, monkeypatch):
    class Wind(_Grid):
        shape, chunks = (721, 1440, 5), (1, 1, 5)

    monkeypatch.setattr(tu, "_open_chunk_s3", lambda e, m, var: Wind(fail=lambda n, la: var == "v" and la == 7))
    n = 2
    worklist = pa.table({
        "taxon_path": ["/x"] * n, "row_idx": [0, 1], "chunk_num": pa.array([1] * n, pa.int32()),
        "lat_idx": pa.array([7, 8], pa.int32()), "lon_idx": pa.array([3, 3], pa.int32()),
        "time_idx": pa.array([4, 4], pa.int32()),
    })
    for layer in ("wind_direction_10m", "wind_speed_10m"):
        updates, _ = tu.process_chunk_wind(
            tu.ChunkRange(1, 0.0, 4 * 3600.0, 5, "chunk"), worklist, {}, "m", ["u", "v"], layer, {1: 1}, 3600.0,
            str(tmp_path), range_request=True,
        )
        assert [r.tolist() for r, _ in updates["/x"][f"{layer}_avg_1h"]] == [[1]]
