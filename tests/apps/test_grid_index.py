"""`noodl.modelica.timeline.grid_index` (shared by the building and electrical Modelica
runners): the sorted-grid lookup equals the old all-pairs algorithm."""

from __future__ import annotations

import pytest
import torch

from noodl.modelica.timeline import grid_index as _shared_grid_index

F64 = torch.float64


@pytest.fixture(params=["simulate", "simulate_circuit"])
def grid_index(request):
    """The shared helper, as each runner calls it."""
    return lambda grid, times: _shared_grid_index(grid, times, caller=request.param)


def _reference(grid, times):
    """The quadratic algorithm `_grid_index` replaced, kept here as the specification."""
    tol = 1e-9 * max(1.0, float(grid.abs().max()))
    diff = (times.unsqueeze(1) - grid.unsqueeze(0)).abs()
    idx = diff.argmin(dim=1)
    off = diff.gather(1, idx.unsqueeze(1)).squeeze(1) > tol
    if bool(off.any()):
        return ("off", int(torch.nonzero(off)[0]))
    out = idx.tolist()
    if any(b <= a for a, b in zip(out, out[1:], strict=False)):
        return ("order", None)
    return ("ok", out)


def _new(grid_index, grid, times):
    try:
        return ("ok", grid_index(grid, times))
    except ValueError as exc:
        msg = str(exc)
        if "not a grid time" in msg:
            return ("off", int(msg.split("times[")[1].split("]")[0]))
        assert "must be increasing" in msg
        return ("order", None)


def _t(*v):
    return torch.tensor(v, dtype=F64)


def test_exact_grid_times_and_a_subset(grid_index):
    grid = torch.arange(0.0, 101.0, dtype=F64) * 0.5
    assert grid_index(grid, grid) == list(range(101))
    assert grid_index(grid, _t(0.0, 5.0, 50.0)) == [0, 10, 100]
    assert grid_index(grid, _t()) == []


def test_tolerance_edges_match_the_reference(grid_index):
    grid = _t(0.0, 1.0, 2.0, 1e6)
    tol_small, tol_big = 1e-9 * 1e6, 1e-9 * 1e6  # the grid's max sets tol
    cases = [
        _t(1.0 + 0.5 * tol_small),
        _t(1.0 + tol_small),
        _t(1.0 + 1.001 * tol_small),
        _t(1.0 - 0.999 * tol_big),
        _t(1.0 - 1.001 * tol_big),
        _t(-0.5 * tol_small),
        _t(1e6 + 0.5 * tol_small),
        _t(1e6 + 2 * tol_small),
        _t(-1.0),
        _t(2e6),
    ]
    for times in cases:
        assert _new(grid_index, grid, times) == _reference(grid, times), times.tolist()


def test_a_time_off_the_grid_names_the_first_offender(grid_index):
    grid = _t(0.0, 1.0, 2.0, 3.0)
    with pytest.raises(ValueError, match=r"times\[1\] = 1\.5 is not a grid time"):
        grid_index(grid, _t(0.0, 1.5, 2.5))
    with pytest.raises(ValueError, match=r"times\[0\] = 7\.0 is not a grid time"):
        grid_index(grid, _t(7.0))


def test_times_must_increase(grid_index):
    grid = _t(0.0, 1.0, 2.0)
    for times in (_t(1.0, 0.0), _t(1.0, 1.0), _t(0.0, 2.0, 1.0)):
        with pytest.raises(ValueError, match="times must be increasing"):
            grid_index(grid, times)


def test_unsorted_and_duplicate_grids_follow_the_reference(grid_index):
    for grid in (_t(3.0, 0.0, 2.0, 1.0), _t(0.0, 1.0, 1.0, 2.0), _t(2.0, 2.0, 2.0)):
        for times in (_t(0.0, 2.0), _t(2.0), _t(1.0), _t(0.0, 1.0, 3.0), _t(3.0, 0.0)):
            assert _new(grid_index, grid, times) == _reference(grid, times), (
                grid.tolist(),
                times.tolist(),
            )


def test_random_small_grids_agree_with_the_reference(grid_index):
    gen = torch.Generator().manual_seed(7)
    for _ in range(300):
        m = int(torch.randint(1, 9, (1,), generator=gen))
        n = int(torch.randint(0, 7, (1,), generator=gen))
        grid = torch.randint(-4, 12, (m,), generator=gen).to(F64) * 0.5
        # times near grid points, half a step away (a tie between two entries) or exact
        times = (
            torch.randint(-5, 14, (n,), generator=gen).to(F64) * 0.25
            + torch.randint(0, 2, (n,), generator=gen).to(F64) * 1e-10
        )
        assert _new(grid_index, grid, times) == _reference(grid, times), (
            grid.tolist(),
            times.tolist(),
        )
        sorted_times = torch.sort(times).values
        assert _new(grid_index, grid, sorted_times) == _reference(grid, sorted_times)


def test_the_building_reader_row_lookup_equals_the_all_pairs_argmin():
    from noodl.apps.building_physics.modelica.assemble import _rows

    gen = torch.Generator().manual_seed(3)
    for _ in range(100):
        grid = torch.sort(torch.randint(0, 40, (12,), generator=gen).to(F64) * 0.5).values
        times = torch.randint(0, 40, (7,), generator=gen).to(F64) * 0.5
        old = (grid.unsqueeze(0) - times.unsqueeze(1)).abs().argmin(dim=1)
        assert torch.equal(_rows(grid, times), old)


@pytest.mark.parametrize(
    ("grid", "times"),
    [
        (_t(2.0), _t(-1.0, 2.0, 5.0)),
        (_t(0.0, 1.0, 2.0, 3.0), _t(-0.5, 0.0, 0.5, 1.5, 2.5, 3.0, 4.0)),
        (_t(0.0, 1.0, 1.0, 1.0, 3.0), _t(0.5, 1.0, 2.0, 2.5)),
        (_t(2.0, 2.0, 2.0), _t(0.0, 2.0, 4.0)),
        (_t(3.0, 1.0, 1.0, 0.0, 2.0), _t(-1.0, 0.5, 1.0, 1.5, 2.5, 4.0)),
    ],
    ids=["single", "sorted_ties", "sorted_duplicates", "all_equal", "unsorted_duplicates"],
)
def test_nearest_matches_brute_force_on_sorted_and_unsorted_grids(grid, times):
    from noodl.modelica.timeline import _nearest

    diff = (times.unsqueeze(1) - grid.unsqueeze(0)).abs()
    ref_idx = diff.argmin(dim=1)
    ref_dist = diff.gather(1, ref_idx.unsqueeze(1)).squeeze(1)

    idx, dist = _nearest(grid, times)
    assert torch.equal(idx, ref_idx)
    torch.testing.assert_close(dist, ref_dist, rtol=0.0, atol=0.0)

    # Non-contiguous `times` slice exercises `.contiguous()` before `searchsorted`.
    sub_times = times[::2]
    sub_diff = (sub_times.unsqueeze(1) - grid.unsqueeze(0)).abs()
    sub_ref_idx = sub_diff.argmin(dim=1)
    sub_ref_dist = sub_diff.gather(1, sub_ref_idx.unsqueeze(1)).squeeze(1)
    s_idx, s_dist = _nearest(grid, sub_times)
    assert torch.equal(s_idx, sub_ref_idx)
    torch.testing.assert_close(s_dist, sub_ref_dist, rtol=0.0, atol=0.0)


def test_nearest_sorted_fast_path_matches_brute_force_on_random_grids():
    from noodl.modelica.timeline import _nearest

    gen = torch.Generator().manual_seed(19)
    for _ in range(200):
        m = int(torch.randint(1, 15, (1,), generator=gen))
        n = int(torch.randint(0, 12, (1,), generator=gen))
        grid = torch.sort(torch.randint(-4, 12, (m,), generator=gen).to(F64) * 0.5).values
        times = torch.randint(-6, 16, (n,), generator=gen).to(F64) * 0.25
        idx, dist = _nearest(grid, times)
        if n == 0:
            assert idx.numel() == 0 and dist.numel() == 0
            continue
        diff = (times.unsqueeze(1) - grid.unsqueeze(0)).abs()
        ref_idx = diff.argmin(dim=1)
        ref_dist = diff.gather(1, ref_idx.unsqueeze(1)).squeeze(1)
        assert torch.equal(idx, ref_idx)
        torch.testing.assert_close(dist, ref_dist, rtol=0.0, atol=0.0)
