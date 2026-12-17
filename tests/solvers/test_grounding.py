"""Tests for the per-instance SPD grounding certificate: every interior node reaches a
boundary node through a path of STRICTLY POSITIVE slopes, in that instance. Unweighted
connectivity is not sufficient -- this is exactly the blind spot of an unweighted
floating-group check (slopes
[[1, 1], [0, 1]] on a grounded three-node chain: instance 0 has minimum eigenvalue 0.382,
instance 1 has 0.0, and an unweighted connectivity check reports nothing wrong with either).
"""

from __future__ import annotations

import pytest
import torch

from noodl.solvers.grounding import spd_certificate, spd_diagnosis


def _chain():
    """g (boundary) -> a -> b (both interior); src/tgt/interior_of_node/boundary_mask for it."""
    src = torch.tensor([0, 1])
    tgt = torch.tensor([1, 2])
    interior_of_node = torch.tensor([-1, 0, 1])
    boundary_mask = torch.tensor([True, False, False])
    return src, tgt, interior_of_node, boundary_mask


def test_src_tgt_shape_mismatch_raises_valueerror():
    _, _, interior_of_node, boundary_mask = _chain()
    slopes = torch.tensor([1.0, 1.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="src and tgt"):
        spd_certificate(
            torch.tensor([[0, 1]]),
            torch.tensor([1, 2]),
            slopes,
            interior_of_node,
            boundary_mask,
        )


def test_interior_of_node_and_boundary_mask_length_mismatch_raises_valueerror():
    src, tgt, _, _ = _chain()
    slopes = torch.tensor([1.0, 1.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="boundary_mask"):
        spd_certificate(
            src,
            tgt,
            slopes,
            torch.tensor([-1, 0, 1]),
            torch.tensor([True, False]),
        )


def test_src_tgt_equal_ndim_but_different_length_raises_valueerror():
    """Distinct from `test_src_tgt_shape_mismatch_raises_valueerror` above, which mismatches
    NDIM (2-D src vs 1-D tgt): both 1-D here, but different edge counts, exercising
    `_validate`'s separate `src.shape != tgt.shape` check.
    """
    _, _, interior_of_node, boundary_mask = _chain()
    slopes = torch.tensor([1.0, 1.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="src and tgt"):
        spd_certificate(
            torch.tensor([0, 1, 2]),
            torch.tensor([1, 2]),
            slopes,
            interior_of_node,
            boundary_mask,
        )


def test_non_1d_interior_of_node_raises_valueerror():
    # Shaped (3, 1), not (1, 3): shape[0] == 3 still agrees with boundary_mask's own length,
    # so a coincidental fall-through to the LENGTH-mismatch check below (which also mentions
    # "interior_of_node" in its message) cannot mask a missing ndim check here -- confirmed
    # by temporarily deleting the ndim check and re-running this test, which then failed to
    # raise at all instead of raising the wrong message.
    src, tgt, _, boundary_mask = _chain()
    slopes = torch.tensor([1.0, 1.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="interior_of_node must be 1-D"):
        spd_certificate(
            src,
            tgt,
            slopes,
            torch.tensor([[-1], [0], [1]]),
            boundary_mask,
        )


def test_non_1d_boundary_mask_raises_valueerror():
    # Shaped (3, 1), matching interior_of_node's own length, for the same reason as above:
    # a fall-through to the length-mismatch check (also naming "boundary_mask") must not be
    # able to pass this test in place of the intended ndim check.
    src, tgt, interior_of_node, _ = _chain()
    slopes = torch.tensor([1.0, 1.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="boundary_mask must be 1-D"):
        spd_certificate(
            src,
            tgt,
            slopes,
            interior_of_node,
            torch.tensor([[True], [False], [False]]),
        )


def test_slopes_edge_count_mismatch_raises_valueerror():
    src, tgt, interior_of_node, boundary_mask = _chain()
    slopes = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64)  # 3 edges, but src/tgt have 2
    with pytest.raises(ValueError, match="slopes"):
        spd_certificate(src, tgt, slopes, interior_of_node, boundary_mask)


def test_result_is_bool_with_the_batch_shape_of_slopes():
    src, tgt, interior_of_node, boundary_mask = _chain()
    slopes = torch.ones(6, 2, dtype=torch.float64)
    result = spd_certificate(src, tgt, slopes, interior_of_node, boundary_mask)
    assert result.shape == (6,)
    assert result.dtype == torch.bool


def test_no_interior_nodes_is_vacuously_true():
    src = torch.tensor([0])
    tgt = torch.tensor([1])
    interior_of_node = torch.tensor([-1, -1])  # both nodes are boundary
    boundary_mask = torch.tensor([True, True])
    slopes = torch.tensor([1.0], dtype=torch.float64)
    result = spd_certificate(src, tgt, slopes, interior_of_node, boundary_mask)
    assert bool(result)


def test_no_boundary_nodes_certifies_false():
    src = torch.tensor([0])
    tgt = torch.tensor([1])
    interior_of_node = torch.tensor([0, 1])  # both nodes are interior
    boundary_mask = torch.tensor([False, False])
    slopes = torch.tensor([1.0], dtype=torch.float64)
    result = spd_certificate(src, tgt, slopes, interior_of_node, boundary_mask)
    assert not bool(result)


def test_an_isolated_interior_component_certifies_false():
    # g (boundary) -- a (interior); b -- c (interior pair, isolated: no path to g at all).
    src = torch.tensor([0, 2])
    tgt = torch.tensor([1, 3])
    interior_of_node = torch.tensor([-1, 0, 1, 2])
    boundary_mask = torch.tensor([True, False, False, False])
    slopes = torch.tensor([1.0, 1.0], dtype=torch.float64)
    result = spd_certificate(src, tgt, slopes, interior_of_node, boundary_mask)
    assert not bool(result)


def test_verified_counterexample_chain_certifies_true_then_false():
    """The exact case the design cites: slopes [[1, 1], [0, 1]] on g->a->b certify
    [True, False] -- unweighted connectivity alone (what `_floating_group_nodes` checked)
    would see BOTH instances as one connected component and report neither as floating.
    """
    src, tgt, interior_of_node, boundary_mask = _chain()
    slopes = torch.tensor([[1.0, 1.0], [0.0, 1.0]], dtype=torch.float64)
    result = spd_certificate(src, tgt, slopes, interior_of_node, boundary_mask)
    assert result.tolist() == [True, False]


def test_verified_counterexample_matches_explicit_jacobian_eigenvalues():
    """Cross-check against the actual mathematics, not just against the certificate's own
    logic: A_I diag(slopes) A_I^T for this chain has minimum eigenvalue ~0.382 for the
    grounded instance and exactly 0.0 for the ungrounded one.
    """
    A_I = torch.tensor([[-1.0, 1.0], [0.0, -1.0]], dtype=torch.float64)  # rows a, b
    slopes = torch.tensor([[1.0, 1.0], [0.0, 1.0]], dtype=torch.float64)
    expected_min_eig = [0.38196601125010515, 0.0]
    for i in range(2):
        J = A_I @ torch.diag(slopes[i]) @ A_I.T
        min_eig = torch.linalg.eigvalsh(J).min().item()
        assert abs(min_eig - expected_min_eig[i]) < 1e-9

    src, tgt, interior_of_node, boundary_mask = _chain()
    result = spd_certificate(src, tgt, slopes, interior_of_node, boundary_mask)
    assert result.tolist() == [True, False]  # grounded iff minimum eigenvalue > 0


def test_fully_grounded_network_certifies_all_true():
    # 4-node star: node 0 boundary, nodes 1-3 interior, all directly grounded.
    src = torch.tensor([0, 0, 0])
    tgt = torch.tensor([1, 2, 3])
    interior_of_node = torch.tensor([-1, 0, 1, 2])
    boundary_mask = torch.tensor([True, False, False, False])
    slopes = torch.ones(5, 3, dtype=torch.float64)
    result = spd_certificate(src, tgt, slopes, interior_of_node, boundary_mask)
    assert bool(result.all())


def test_zero_slope_only_path_certifies_false():
    # Same chain as _chain(), but the only path from b to the boundary has slope exactly 0.
    src, tgt, interior_of_node, boundary_mask = _chain()
    slopes = torch.tensor([1.0, 0.0], dtype=torch.float64)
    result = spd_certificate(src, tgt, slopes, interior_of_node, boundary_mask)
    assert not bool(result)


def test_atol_excludes_a_tiny_but_nonzero_slope():
    src, tgt, interior_of_node, boundary_mask = _chain()
    slopes = torch.tensor([1.0, 1e-9], dtype=torch.float64)
    assert bool(spd_certificate(src, tgt, slopes, interior_of_node, boundary_mask, atol=0.0))
    assert not bool(spd_certificate(src, tgt, slopes, interior_of_node, boundary_mask, atol=1e-6))


def test_batching_matches_looped_single_instance_calls():
    src, tgt, interior_of_node, boundary_mask = _chain()
    torch.manual_seed(0)
    slopes = torch.rand(9, 2, dtype=torch.float64)
    batched = spd_certificate(src, tgt, slopes, interior_of_node, boundary_mask)
    looped = torch.stack(
        [spd_certificate(src, tgt, slopes[i], interior_of_node, boundary_mask) for i in range(9)]
    )
    assert torch.equal(batched, looped)


def test_spd_diagnosis_names_negative_slope_edges():
    # g(boundary, node 0) -- a -- b ; edge 1 (a-b) negative in instance 1 only
    src = torch.tensor([0, 1])
    tgt = torch.tensor([1, 2])
    interior_of_node = torch.tensor([-1, 0, 1])
    boundary_mask = torch.tensor([True, False, False])
    slopes = torch.tensor([[1.0, 1.0], [1.0, -0.5]], dtype=torch.float64)
    out = spd_diagnosis(src, tgt, slopes, interior_of_node, boundary_mask)
    assert out == [{"instance": 1, "reason": "negative_slope", "edges": [1], "nodes": [2]}]


def test_spd_diagnosis_names_ungrounded_nodes():
    src = torch.tensor([0, 1])
    tgt = torch.tensor([1, 2])
    interior_of_node = torch.tensor([-1, 0, 1])
    boundary_mask = torch.tensor([True, False, False])
    slopes = torch.tensor([[1.0, 1.0], [0.0, 1.0]], dtype=torch.float64)  # verified counterexample
    out = spd_diagnosis(src, tgt, slopes, interior_of_node, boundary_mask)
    assert out == [{"instance": 1, "reason": "ungrounded", "edges": [], "nodes": [1, 2]}]


def test_spd_diagnosis_is_empty_when_every_instance_certifies():
    src = torch.tensor([0, 1])
    tgt = torch.tensor([1, 2])
    interior_of_node = torch.tensor([-1, 0, 1])
    boundary_mask = torch.tensor([True, False, False])
    slopes = torch.ones(3, 2, dtype=torch.float64)
    assert spd_diagnosis(src, tgt, slopes, interior_of_node, boundary_mask) == []


# ---------------------------------------------------- condition 2: g >= 0
# A certificate that implemented only condition 3 (grounding through strictly positive
# slopes) would be wrong: a NEGATIVE slope merely makes an edge inactive for propagation,
# so an instance grounded through other positive edges would certify True while its
# assembled operator is indefinite -- and `method="auto"` would then dispatch PCG to it.
# Law slopes are non-negative by construction, but a learnable conductance driven
# negative by an optimiser (the calibration use case) reaches it.


def _chain_with_parallel_edge():
    """g (boundary, node 0) -- a -- b, plus a SECOND a--b edge (so a negative slope on it
    still leaves every interior node grounded through the positive ones)."""
    src = torch.tensor([0, 1, 1])
    tgt = torch.tensor([1, 2, 2])
    interior_of_node = torch.tensor([-1, 0, 1])
    boundary_mask = torch.tensor([True, False, False])
    return src, tgt, interior_of_node, boundary_mask


def test_a_grounded_instance_with_a_negative_slope_does_not_certify():
    src, tgt, interior_of_node, boundary_mask = _chain_with_parallel_edge()
    slopes = torch.tensor([1.0, 1.0, -5.0], dtype=torch.float64)
    assert not bool(spd_certificate(src, tgt, slopes, interior_of_node, boundary_mask))


def test_negative_slope_instance_is_diagnosed_as_negative_slope_not_ungrounded():
    src, tgt, interior_of_node, boundary_mask = _chain_with_parallel_edge()
    slopes = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, -5.0]], dtype=torch.float64)
    out = spd_diagnosis(src, tgt, slopes, interior_of_node, boundary_mask)
    assert len(out) == 1
    assert out[0]["instance"] == 1
    assert out[0]["reason"] == "negative_slope"
    assert out[0]["edges"] == [2]
    assert out[0]["nodes"] == []  # every interior node IS grounded; the slope is the defect


# ---------------------------------------------------- structurally_grounded fast path


@pytest.mark.parametrize("atol", [-1e-3, 0.0, 1e-3])
def test_structurally_grounded_fast_path_matches_slow_path_on_mixed_batches(atol):
    """Covers `atol < 0`, `atol == 0`, `atol > 0`, all-active early return, negative-only
    rejection (`need.any()` False), and mixed batches with partial fallback and
    `extra_grounded`."""
    src, tgt, interior_of_node, boundary_mask = _chain_with_parallel_edge()
    # 0: all active (> max(0, atol))
    # 1: parallel edge zero -> still grounded via edge 1
    # 2: edge 0 zero -> ungrounded (unless rescued by extra_grounded)
    # 3: slightly negative slope (-5e-4 > -1e-3 when atol < 0, but still non-SPD!)
    # 4: sub-atol positive slope (5e-4: active for atol <= 0, inactive for atol = 1e-3)
    slopes = torch.tensor(
        [
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, -5e-4],
            [5e-4, 1.0, 1.0],
        ],
        dtype=torch.float64,
    )
    # All-active batch (hits early return)
    all_active = slopes[:1].expand(3, 3).clone()
    ref_all = spd_certificate(
        src,
        tgt,
        all_active,
        interior_of_node,
        boundary_mask,
        atol=atol,
        structurally_grounded=False,
    )
    fast_all = spd_certificate(
        src,
        tgt,
        all_active,
        interior_of_node,
        boundary_mask,
        atol=atol,
        structurally_grounded=True,
    )
    assert torch.equal(fast_all, ref_all) and bool(fast_all.all())

    # Active + negative only (need.any() is False, no fallback propagation)
    no_need = slopes[[0, 3]]
    ref_nn = spd_certificate(
        src,
        tgt,
        no_need,
        interior_of_node,
        boundary_mask,
        atol=atol,
        structurally_grounded=False,
    )
    fast_nn = spd_certificate(
        src,
        tgt,
        no_need,
        interior_of_node,
        boundary_mask,
        atol=atol,
        structurally_grounded=True,
    )
    assert torch.equal(fast_nn, ref_nn)
    assert fast_nn.tolist() == [True, False]

    # Full mixed batch (2D batch shape) without and with extra_grounded
    slopes_2d = torch.stack([slopes, slopes.flip(0)], dim=0)
    extra_bcast = torch.tensor([False, True, False])
    extra_per = torch.zeros(2, 5, 3, dtype=torch.bool)
    extra_per[0, 2, 1] = True  # rescues instance (0, 2) via node 1 -> edge 1 -> node 2
    for extra in (None, extra_bcast, extra_per):
        ref = spd_certificate(
            src,
            tgt,
            slopes_2d,
            interior_of_node,
            boundary_mask,
            atol=atol,
            extra_grounded=extra,
            structurally_grounded=False,
        )
        fast = spd_certificate(
            src,
            tgt,
            slopes_2d,
            interior_of_node,
            boundary_mask,
            atol=atol,
            extra_grounded=extra,
            structurally_grounded=True,
        )
        assert torch.equal(fast, ref), (atol, extra is not None)


@pytest.mark.parametrize("atol", [-1e-3, 0.0, 1e-3])
def test_structurally_grounded_matches_slow_path_on_random_graphs(atol):
    gen = torch.Generator().manual_seed(42)
    palette = torch.tensor([-1.0, -5e-4, 0.0, 5e-4, 1.0], dtype=torch.float64)
    for _ in range(60):
        n = int(torch.randint(2, 9, (1,), generator=gen))
        n_bnd = int(torch.randint(1, n, (1,), generator=gen))
        boundary_mask = torch.zeros(n, dtype=torch.bool)
        boundary_mask[:n_bnd] = True
        interior_of_node = torch.full((n,), -1, dtype=torch.long)
        interior_of_node[n_bnd:] = torch.arange(n - n_bnd)
        # Spanning tree from node 0 guarantees structural grounding, plus extra random edges
        s_list, t_list = [], []
        for u in range(1, n):
            parent = int(torch.randint(0, u, (1,), generator=gen))
            s_list.append(parent)
            t_list.append(u)
        extra_e = int(torch.randint(0, n, (1,), generator=gen))
        for _ in range(extra_e):
            s_list.append(int(torch.randint(0, n, (1,), generator=gen)))
            t_list.append(int(torch.randint(0, n, (1,), generator=gen)))
        src = torch.tensor(s_list, dtype=torch.long)
        tgt = torch.tensor(t_list, dtype=torch.long)
        slopes = palette[torch.randint(0, len(palette), (6, len(s_list)), generator=gen)]
        extra_g = torch.rand((6, n), generator=gen) < 0.15
        ref = spd_certificate(
            src,
            tgt,
            slopes,
            interior_of_node,
            boundary_mask,
            atol=atol,
            extra_grounded=extra_g,
            structurally_grounded=False,
        )
        fast = spd_certificate(
            src,
            tgt,
            slopes,
            interior_of_node,
            boundary_mask,
            atol=atol,
            extra_grounded=extra_g,
            structurally_grounded=True,
        )
        assert torch.equal(fast, ref)
