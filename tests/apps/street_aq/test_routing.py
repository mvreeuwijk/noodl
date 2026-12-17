"""Intersection routing, node closure and direction averaging.

Every pinned number is a worked case traced by hand through MUNICH's source, matching the
corresponding checks in `tests/verification/test_munich.py`.
"""

from __future__ import annotations

import math

import pytest
import torch

from noodl.apps.street_aq.canyon import KAPPA_040, KAPPA_041
from noodl.apps.street_aq.routing import (
    MAX_N_THETA,
    MAX_SIGMA_THETA,
    StreetFlows,
    StreetGeometry,
    direction_offsets,
    exact_gaussian_direction_samples,
    n_theta_rectangle_rule,
    node_closure,
    order_slots,
    routing_matrix,
    sigma_theta_turbulence_intensity,
)
from noodl.layers.transport import TransportLayer
from noodl.topology import Network

DT = torch.float64


def test_sirane_routing_is_munich_s_worked_two_in_two_out_example():
    # Worked case traced through MUNICH's code: inflows [10, 4] counter-clockwise against
    # outflows [6, 8] clockwise, already balanced, give the greedy non-crossing fill.
    flux_in = torch.tensor([10.0, 4.0], dtype=DT)
    flux_out = torch.tensor([6.0, 8.0], dtype=DT)
    sirane = routing_matrix(flux_in, flux_out, junction_routing="non_crossing_streamlines")
    torch.testing.assert_close(
        sirane, torch.tensor([[6.0, 4.0], [0.0, 4.0]], dtype=DT), rtol=0, atol=1e-14
    )
    mixing = routing_matrix(flux_in, flux_out, junction_routing="perfect_mixing")
    torch.testing.assert_close(
        mixing,
        torch.tensor([[30.0 / 7.0, 40.0 / 7.0], [12.0 / 7.0, 16.0 / 7.0]], dtype=DT),
        rtol=1e-14,
        atol=0,
    )
    # The two models are unambiguously different, which is the point of the test.
    assert float((sirane - mixing).abs().max()) > 1.0


@pytest.mark.parametrize("model", ["non_crossing_streamlines", "perfect_mixing"])
def test_routing_matrix_reproduces_both_marginals_exactly(model):
    flux_in = torch.tensor([[3.0, 0.0, 5.0, 2.0], [1.0, 1.0, 1.0, 1.0]], dtype=DT)
    flux_out = torch.tensor([[4.0, 6.0, 0.0, 0.0], [2.0, 0.0, 2.0, 0.0]], dtype=DT)
    f = routing_matrix(flux_in, flux_out, junction_routing=model)
    torch.testing.assert_close(f.sum(-1), flux_in, rtol=1e-14, atol=1e-15)
    torch.testing.assert_close(f.sum(-2), flux_out, rtol=1e-14, atol=1e-15)
    assert bool((f >= 0).all())


def test_zero_rows_do_not_move_the_other_entries():
    """A zero entry anywhere in either ordered marginal leaves the rest of F alone."""
    a = routing_matrix(
        torch.tensor([10.0, 4.0], dtype=DT),
        torch.tensor([6.0, 8.0], dtype=DT),
        junction_routing="non_crossing_streamlines",
    )
    b = routing_matrix(
        torch.tensor([10.0, 0.0, 4.0], dtype=DT),
        torch.tensor([6.0, 0.0, 8.0], dtype=DT),
        junction_routing="non_crossing_streamlines",
    )
    torch.testing.assert_close(b[[0, 2]][:, [0, 2]], a, rtol=0, atol=1e-14)


def test_routing_matrix_is_differentiable_in_the_fluxes():
    # Deliberately NOT balanced. At a balanced node the two cumulative sums tie exactly at
    # the last entry, which is a kink of the piecewise-linear fill; what autograd returns
    # there is a legitimate average of the two one-sided slopes, not a value worth
    # asserting. Away from the tie, sum(F) = min(sum in, sum out) = 14, so it moves one
    # for one with each inflow and not at all with the outflows.
    flux_in = torch.tensor([10.0, 4.0], dtype=DT, requires_grad=True)
    flux_out = torch.tensor([6.0, 9.0], dtype=DT, requires_grad=True)
    f = routing_matrix(flux_in, flux_out, junction_routing="non_crossing_streamlines")
    gi, go = torch.autograd.grad(f.sum(), (flux_in, flux_out))
    torch.testing.assert_close(gi, torch.ones(2, dtype=DT), rtol=0, atol=1e-12)
    torch.testing.assert_close(go, torch.zeros(2, dtype=DT), rtol=0, atol=1e-12)
    entry = routing_matrix(flux_in, flux_out, junction_routing="non_crossing_streamlines")[0, 1]
    (grad,) = torch.autograd.grad(entry, flux_in)
    step = 1e-7
    for i in range(2):
        plus = flux_in.detach().clone()
        minus = flux_in.detach().clone()
        plus[i] += step
        minus[i] -= step
        central = (
            routing_matrix(plus, flux_out.detach(), junction_routing="non_crossing_streamlines")[
                0, 1
            ]
            - routing_matrix(minus, flux_out.detach(), junction_routing="non_crossing_streamlines")[
                0, 1
            ]
        ) / (2.0 * step)
        assert abs(float(grad[i]) - float(central)) < 1e-6


def test_node_closure_matches_munich_both_ways():
    # Exporting node: P_in = [10, 4], P_out = [6, 5] -> P0 = +3, alpha0 = 3/14.
    p_in, p_out, to_atm, from_atm = node_closure(torch.tensor([10.0, 4.0, -6.0, -5.0], dtype=DT))
    torch.testing.assert_close(
        to_atm,
        torch.tensor([2.142857142857143, 0.8571428571428571, 0.0, 0.0], dtype=DT),
        rtol=1e-13,
        atol=0,
    )
    torch.testing.assert_close(
        p_in,
        torch.tensor([7.857142857142858, 3.142857142857143, 0.0, 0.0], dtype=DT),
        rtol=1e-13,
        atol=0,
    )
    assert float(from_atm.abs().max()) == 0.0
    torch.testing.assert_close(p_in.sum(), p_out.sum(), rtol=1e-14, atol=0)
    # The mirror case, an importing node: P_in = [4, 2], P_out = [6, 5] -> alpha0 = 5/11.
    p_in2, p_out2, to2, from2 = node_closure(torch.tensor([4.0, 2.0, -6.0, -5.0], dtype=DT))
    torch.testing.assert_close(
        from2,
        torch.tensor([0.0, 0.0, 2.727272727272727, 2.2727272727272725], dtype=DT),
        rtol=1e-13,
        atol=0,
    )
    assert float(to2.abs().max()) == 0.0
    torch.testing.assert_close(p_in2.sum(), p_out2.sum(), rtol=1e-14, atol=0)


def test_node_closure_is_one_sided_and_survives_an_empty_junction():
    p_in, p_out, to_atm, from_atm = node_closure(torch.zeros(4, dtype=DT))
    for tensor in (p_in, p_out, to_atm, from_atm):
        assert float(tensor.abs().max()) == 0.0
    # A dead end: one inflow and nothing else. Its whole flux goes to the atmosphere.
    p_in, p_out, to_atm, from_atm = node_closure(torch.tensor([5.0, 0.0], dtype=DT))
    torch.testing.assert_close(to_atm, torch.tensor([5.0, 0.0], dtype=DT), rtol=0, atol=0)
    assert float(p_in.abs().max()) == 0.0
    # A dead end the other way: one outflow, fed entirely from the atmosphere.
    p_in, p_out, to_atm, from_atm = node_closure(torch.tensor([-5.0, 0.0], dtype=DT))
    torch.testing.assert_close(from_atm, torch.tensor([5.0, 0.0], dtype=DT), rtol=0, atol=0)
    assert float(p_out.abs().max()) == 0.0


@pytest.mark.parametrize(
    "n, expected",
    [
        (2, 0.431928),
        (3, 1.013848),
        (4, 0.995837),
        (5, 0.990866),
        (6, 0.986315),
        (7, 0.982560),
        (8, 0.979509),
        (9, 0.977016),
        (10, 0.974953),
    ],
)
def test_munich_quadrature_weights_are_unnormalised_exactly_as_munich_leaves_them(n, expected):
    """The rectangle rule on a truncated +-2 sigma range with both endpoints at full
    weight does not sum to one, and reproducing that is the point: normalising it would put
    a uniform few-percent bias between this model and MUNICH."""
    sigma = torch.tensor([(n + 0.5) * math.pi / 180.0], dtype=DT)
    _, weights = direction_offsets("rectangle_rule", sigma)
    assert weights.shape[-1] == n
    # The published sums are quoted to six decimal places, which is what 1e-6 reflects.
    assert abs(float(weights.sum()) - expected) < 1e-6


def test_munich_sample_count_and_sigma_theta():
    assert abs(MAX_SIGMA_THETA - math.pi / 18.0) < 1e-15
    assert MAX_N_THETA == 10
    sigma_v = torch.tensor([0.36, 0.36, 5.0], dtype=DT)
    u_ref = torch.tensor([5.0, 10.0, 1.0], dtype=DT)
    sigma = sigma_theta_turbulence_intensity(sigma_v, u_ref)
    torch.testing.assert_close(
        sigma, torch.tensor([0.072, 0.036, math.pi / 18.0], dtype=DT), rtol=1e-13, atol=0
    )
    # u* = 0.3, PBLH = 500 -> sigma_v = 1.2 u* = 0.36; U = 5 gives 4.1253 deg (n = 4)
    # and U = 10 gives 2.0626 deg (n = 2).
    assert n_theta_rectangle_rule(sigma).tolist() == [4, 2, 10]


def test_direction_offsets_handle_a_batch_with_different_sample_counts():
    sigma = torch.tensor([0.072, 0.036, 0.001], dtype=DT)
    offsets, weights = direction_offsets("rectangle_rule", sigma)
    assert offsets.shape == weights.shape == (3, 4)
    # Row 1 needs two samples, so its two surplus slots carry exactly zero weight and its
    # sum is the one MUNICH computes for n = 2.
    assert abs(float(weights[1].sum()) - 0.431928) < 1e-6
    assert float(weights[1, 2]) == 0.0 and float(weights[1, 3]) == 0.0
    # Row 2 is below two degrees: MUNICH skips the averaging entirely.
    torch.testing.assert_close(
        weights[2], torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=DT), rtol=0, atol=0
    )
    torch.testing.assert_close(offsets[2], torch.zeros(4, dtype=DT), rtol=0, atol=0)


def test_none_and_gauss_schemes():
    sigma = torch.tensor([0.1, 0.2], dtype=DT)
    offsets, weights = direction_offsets("none", sigma)
    assert offsets.shape == (2, 1)
    torch.testing.assert_close(offsets, torch.zeros(2, 1, dtype=DT), rtol=0, atol=0)
    torch.testing.assert_close(weights, torch.ones(2, 1, dtype=DT), rtol=0, atol=0)
    offsets, weights = direction_offsets("gauss_hermite", sigma, n_theta=5)
    assert offsets.shape == (2, 5)
    # Gauss-Hermite weights ARE normalised -- that is the whole difference from "munich".
    torch.testing.assert_close(weights.sum(-1), torch.ones(2, dtype=DT), rtol=1e-13, atol=0)
    torch.testing.assert_close((weights * offsets**2).sum(-1), sigma**2, rtol=1e-12, atol=0)
    with pytest.raises(ValueError, match="direction_averaging='gauss_hermite' needs n_theta"):
        direction_offsets("gauss_hermite", sigma)
    with pytest.raises(
        ValueError,
        match=r"\('none', 'exact_gaussian', 'rectangle_rule', "
        r"'gauss_hermite'\), got 'rectangle'",
    ):
        direction_offsets("rectangle", sigma)
    with pytest.raises(
        ValueError,
        match=r"direction_averaging='exact_gaussian' needs the junction "
        r"geometry",
    ):
        direction_offsets("exact_gaussian", sigma)


def test_sirane_samples_are_one_per_interval_between_switch_angles():
    # Junction 0: slots at 0 and pi/2 -> switches at +-pi/2 and 0, pi (mod 2 pi).
    # Junction 1: one slot at pi/4 -> switches at 3 pi/4 and -pi/4. Padded to d = 2.
    slot_angle = torch.tensor([[0.0, math.pi / 2.0], [math.pi / 4.0, 0.0]], dtype=DT)
    slot_active = torch.tensor([[True, True], [True, False]])
    theta = torch.tensor([0.1, 0.1], dtype=DT)
    sigma = torch.tensor([0.05, 0.05], dtype=DT)
    offsets, weights = exact_gaussian_direction_samples(theta, sigma, slot_angle, slot_active)
    # Junction 0 has one switch in reach (0, at -0.1 = -2 sigma); junction 1 none, so it
    # gets one sample at the mean and a zero-weight pad.
    assert offsets.shape == weights.shape == (2, 2)
    below = 0.5 * math.erfc(2.0 / math.sqrt(2.0))
    torch.testing.assert_close(
        weights[0], torch.tensor([below, 1.0 - below], dtype=DT), rtol=1e-14, atol=0
    )
    torch.testing.assert_close(weights[1], torch.tensor([1.0, 0.0], dtype=DT), rtol=0, atol=0)
    # Midpoints of the window-clipped intervals [-8 sigma, -0.1] and [-0.1, 8 sigma].
    torch.testing.assert_close(
        offsets[0], torch.tensor([-0.25, 0.15], dtype=DT), rtol=1e-14, atol=1e-15
    )
    assert float(offsets[1, 0]) == 0.0
    # Every junction's weights sum to one, whatever its number of switches in reach.
    torch.testing.assert_close(weights.sum(-1), torch.ones(2, dtype=DT), rtol=1e-15, atol=0)
    # No spread: one sample at the mean for every junction.
    offsets, weights = exact_gaussian_direction_samples(
        theta, torch.zeros(2, dtype=DT), slot_angle, slot_active
    )
    assert offsets.shape == (2, 1)
    torch.testing.assert_close(weights, torch.ones(2, 1, dtype=DT), rtol=0, atol=0)
    with pytest.raises(
        ValueError,
        match=r"direction_averaging='exact_gaussian' needs "
        r"0 <= sigma_theta < pi/4",
    ):
        exact_gaussian_direction_samples(
            theta, torch.full((2,), 0.8, dtype=DT), slot_angle, slot_active
        )


def test_sirane_samples_never_cross_a_switch_of_the_next_turn():
    # With 8 sigma > pi, an end interval clipped only to the window would reach past +-pi
    # and its midpoint cross a WRAPPED switch (here 3.18 = -3.1 + 2 pi): its whole mass
    # would then be routed with the wrong in/out pattern.
    slot_angle = torch.tensor([[0.5 - math.pi / 2.0, -3.1 + math.pi / 2.0]], dtype=DT)
    slot_active = torch.tensor([[True, True]])
    theta = torch.zeros(1, dtype=DT)
    sigma = torch.full((1,), 0.75, dtype=DT)
    offsets, weights = exact_gaussian_direction_samples(theta, sigma, slot_angle, slot_active)
    assert bool((offsets.abs() < math.pi).all())

    def pattern(phi):  # the in/out classification
        return (torch.cos(phi[..., None] - slot_angle[0]) < 0).to(DT)

    # The averaged classification against a fine rectangle rule over (-pi, pi): they
    # differ only by the Gaussian mass beyond +-pi (2.7e-5) and the rule's own error.
    x = torch.linspace(-math.pi, math.pi, 400001, dtype=DT)[1:-1]
    pdf = torch.exp(-0.5 * (x / 0.75) ** 2)
    brute = ((pdf / pdf.sum())[:, None] * pattern(x)).sum(0)
    exact = (weights[0, :, None] * pattern(offsets[0])).sum(0)
    torch.testing.assert_close(exact, brute, rtol=0, atol=1e-4)


def test_order_slots_sorts_and_rotates_at_most_once():
    angle = torch.tensor([[0.1, 1.0, 3.0, 5.0]], dtype=DT)
    active = torch.tensor([[True, True, True, False]])
    assert order_slots(angle, active, descending=True).tolist() == [[2, 1, 0, 3]]
    assert order_slots(angle, active, descending=False).tolist() == [[0, 1, 2, 3]]
    # The leading gap 4.0 - 0.2 = 3.8 exceeds pi, so one rotation settles it.
    wide = torch.tensor([[0.1, 0.2, 4.0, 0.0]], dtype=DT)
    assert order_slots(wide, active, descending=True).tolist() == [[1, 0, 2, 3]]
    assert order_slots(wide, active, descending=False).tolist() == [[2, 0, 1, 3]]


def test_routing_matrix_names_an_unknown_model():
    with pytest.raises(
        ValueError,
        match=r"routing_matrix: junction_routing must be one of "
        r"\('non_crossing_streamlines', 'perfect_mixing'\), "
        r"got 'soulhac'",
    ):
        routing_matrix(torch.ones(2, dtype=DT), torch.ones(2, dtype=DT), junction_routing="soulhac")


def _flows_fixture() -> tuple[Network, StreetGeometry]:
    """Two streets end to end (`s1`: a->b, `s2`: b->c): one real junction of degree two
    (`b`) and two dead ends (`a`, `c`). Built by hand, replicating `build_model`'s
    own edge-construction pattern -- `route`/`vent`/`exchange` edges carrying
    exactly the attributes `StreetFlows._read_edges` reads -- without going through
    `network.py`. Used only to construct `StreetFlows`, never called: this is the
    fixture the kappa-resolution test needs, not an end-to-end run.
    """
    names = ["s1", "s2"]
    graph = Network(dtype=torch.float64)
    graph.add_node("atmosphere")
    for name in names:
        graph.add_node(name)
    # Junction 0 = "a" (slot 0: s1 end u); junction 1 = "b" (slot 0: s1 end v, slot 1: s2
    # end u); junction 2 = "c" (slot 0: s2 end v) -- first-appearance order over (u, v)
    # per street, exactly as `StreetNetwork.junctions` walks it.
    graph.add_edge("s1", "s2", kind="route", junction=1, slot_a=0, slot_b=1)
    graph.add_edge("s2", "s1", kind="route", junction=1, slot_a=1, slot_b=0)
    graph.add_edge(
        "s1", "atmosphere", kind="vent", junction=0, slot=0, street=0, end="u", direction="out"
    )
    graph.add_edge(
        "atmosphere", "s1", kind="vent", junction=0, slot=0, street=0, end="u", direction="in"
    )
    graph.add_edge(
        "s1", "atmosphere", kind="vent", junction=1, slot=0, street=0, end="v", direction="out"
    )
    graph.add_edge(
        "atmosphere", "s1", kind="vent", junction=1, slot=0, street=0, end="v", direction="in"
    )
    graph.add_edge(
        "s2", "atmosphere", kind="vent", junction=1, slot=1, street=1, end="u", direction="out"
    )
    graph.add_edge(
        "atmosphere", "s2", kind="vent", junction=1, slot=1, street=1, end="u", direction="in"
    )
    graph.add_edge(
        "s2", "atmosphere", kind="vent", junction=2, slot=0, street=1, end="v", direction="out"
    )
    graph.add_edge(
        "atmosphere", "s2", kind="vent", junction=2, slot=0, street=1, end="v", direction="in"
    )
    graph.add_edge("s1", "atmosphere", kind="exchange", street=0, direction="out")
    graph.add_edge("atmosphere", "s1", kind="exchange", street=0, direction="in")
    graph.add_edge("s2", "atmosphere", kind="exchange", street=1, direction="out")
    graph.add_edge("atmosphere", "s2", kind="exchange", street=1, direction="in")
    geometry = StreetGeometry(
        names=names,
        u=["a", "b"],
        v=["b", "c"],
        length=torch.tensor([100.0, 100.0], dtype=DT),
        width=torch.tensor([20.0, 20.0], dtype=DT),
        height=torch.tensor([20.0, 20.0], dtype=DT),
        z0_b=torch.tensor([0.15, 0.15], dtype=DT),
        azimuth=torch.tensor([0.0, 0.0], dtype=DT),
    )
    return graph, geometry


def test_street_flows_resolves_kappa_by_formulation():
    """`kappa=None` is the preset's constant; with a closure option given explicitly it
    resolves to 0.41 whenever a choice written with it (`canyon_wind='exponential_profile'`,
    `roof_exchange='aspect_ratio_scaled'`, `roof_wind='canopy_log_law'`) is selected, and to
    0.40 otherwise; an explicit float always wins."""
    net, geometry = _flows_fixture()

    def make(**kwargs) -> StreetFlows:
        return StreetFlows(net, None, geometry, **kwargs)

    assert make().kappa == KAPPA_040
    assert make(canyon_wind="exponential_profile").kappa == KAPPA_041
    assert make(roof_exchange="aspect_ratio_scaled").kappa == KAPPA_041
    assert make(roof_wind="canopy_log_law").kappa == KAPPA_041
    assert make(canyon_wind="exponential_profile", kappa=0.38).kappa == 0.38
    assert make(preset="munich").kappa == KAPPA_041
    assert (
        make(
            preset="munich", canyon_wind="bessel_profile", roof_exchange="turbulent_velocity"
        ).kappa
        == KAPPA_040
    )


def _street_layer(net, kinds) -> TransportLayer:
    """The transport layer `build_model` builds, with `flow_kinds` as given."""
    return TransportLayer(
        net,
        "street",
        capacity=torch.tensor([40000.0, 40000.0], dtype=DT),
        flow_kind=kinds,
        boundary=["atmosphere"],
        scheme="backward_euler",
        quantity="concentration",
        unit="kg/m3",
    )


def test_street_flows_refuses_an_unknown_option_at_construction():
    """Every closure option is validated in `__init__`, in the same house style as
    `meteo` -- so a bad value (e.g. `stability='impaq'`) fails when `build_model`
    constructs the closure, not later at the first `steady`/`solve` call that happens to
    read the bad attribute."""
    net, geometry = _flows_fixture()
    with pytest.raises(
        ValueError,
        match=r"StreetFlows: stability must be one of "
        r"\('neutral', 'monin_obukhov'\), got 'impaq'",
    ):
        StreetFlows(net, None, geometry, stability="impaq")
    with pytest.raises(
        ValueError,
        match=r"StreetFlows: roof_exchange must be one of "
        r"\('turbulent_velocity', 'aspect_ratio_scaled'\), "
        r"got 'impaq'",
    ):
        StreetFlows(net, None, geometry, roof_exchange="impaq")
    with pytest.raises(
        ValueError,
        match=r"StreetFlows: junction_routing must be one of "
        r"\('non_crossing_streamlines', 'perfect_mixing'\), "
        r"got 'impaq'",
    ):
        StreetFlows(net, None, geometry, junction_routing="impaq")
    with pytest.raises(
        ValueError,
        match=r"StreetFlows: direction_spread must be one of "
        r"\('driver', 'turbulence_intensity'\), got 'x'",
    ):
        StreetFlows(net, None, geometry, direction_spread="x")
    with pytest.raises(
        ValueError,
        match=r"StreetFlows: sigma_w_min must be finite and "
        r">= 0, got -0.1",
    ):
        StreetFlows(net, None, geometry, sigma_w_min=-0.1)
    with pytest.raises(ValueError, match=r"preset must be one of \('sirane', 'munich'\)"):
        StreetFlows(net, None, geometry, preset="impaq")
    with pytest.raises(TypeError, match=r"unexpected keyword argument 'wind'"):
        StreetFlows(net, None, geometry, wind="x")


def test_street_flows_refuses_a_layer_whose_flow_kinds_are_in_another_order():
    """The closure writes `q` as one concatenated block in the order
    `("route", "vent", "exchange")`, so a layer built with the same kinds in any other
    order would read the route flows as vent flows with no error anywhere. `layer=None`
    stays legal -- the fixtures above drive `_flows` without a Model at all."""
    net, geometry = _flows_fixture()
    good = StreetFlows(net, _street_layer(net, ("route", "vent", "exchange")), geometry)
    assert good.layer.flow_kinds == ("route", "vent", "exchange")
    swapped = _street_layer(net, ("vent", "route", "exchange"))
    with pytest.raises(ValueError, match=r"StreetFlows.*'street'.*vent.*route.*exchange"):
        StreetFlows(net, swapped, geometry)


def test_high_degree_junction_is_walked_in_munich_s_bearing_order():
    """A six-street junction whose four outflows straddle EAST: the in/out lists must be
    sorted on MUNICH's compass bearing (clockwise from north), not on the
    counter-clockwise-from-east azimuth, or the non-crossing fill pairs the wrong streets.

    Bearings away from the junction A 5, B 55, C 115, D 150, E 200, F 285 degrees, wind
    TOWARD bearing 70 (math angle 20 degrees), no direction averaging. Every canyon wind
    sits on the floor `canyon_wind_min = 5 m/s`, so the volume fluxes are exactly
    `5 W H`: outflows A..D 50, 100, 150, 200 and inflows E 250, F 300 m3/s. Traced by hand
    through MUNICH v2.2 `ComputeIntersectionFlux`/`ComputeAlpha`
    (`StreetNetworkTransport.cxx:2851-3033`, `:3620-3647`): inflows [F, E] (decreasing
    bearing), outflows [A, B, C, D] (increasing bearing); P0 = 50 exports
    alpha0 = 1/11 from each inflow; the greedy fill then gives F->A 50, F->B 100,
    F->C 1350/11, E->C 300/11, E->D 200 and zero elsewhere. Sorting on the azimuth
    instead walks the outflows as [B, A, D, C] and gives F->C 150, F->D 1350/11, ...
    """
    from noodl.apps.street_aq.network import Street, StreetNetwork, build_model

    bearing = {"A": 5.0, "B": 55.0, "C": 115.0, "D": 150.0, "E": 200.0, "F": 285.0}
    width = {"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0, "E": 5.0, "F": 6.0}
    x, y, streets = {"hub": 0.0}, {"hub": 0.0}, []
    for name, b in bearing.items():
        x[name.lower()] = 100.0 * math.sin(math.radians(b))
        y[name.lower()] = 100.0 * math.cos(math.radians(b))
        streets.append(Street(name, "hub", name.lower(), 100.0, width[name], 10.0))
    model, state, _ = build_model(
        StreetNetwork(streets=streets, x=x, y=y),
        preset="munich",
        direction_averaging="none",
        canyon_wind_min=5.0,
    )
    flows = model.closures[0]
    out = flows(
        state,
        {
            "U_ref": torch.tensor(0.01, dtype=DT),
            "theta_w": torch.tensor(math.radians(20.0), dtype=DT),
            "h_abl": torch.tensor(1000.0, dtype=DT),
        },
    )
    torch.testing.assert_close(
        out["street.u_canyon"].abs(), torch.full((6,), 5.0, dtype=DT), rtol=0, atol=1e-12
    )
    route = model.net.edge_index("route").tolist()
    q = out["street.q"][: len(route)]
    got = {
        (model.net.edges[col][0], model.net.edges[col][1]): float(v)
        for col, v in zip(route, q.tolist(), strict=True)
    }
    want = {
        ("F", "A"): 50.0,
        ("F", "B"): 100.0,
        ("F", "C"): 1350.0 / 11.0,
        ("E", "C"): 300.0 / 11.0,
        ("E", "D"): 200.0,
    }
    for pair, value in got.items():
        assert value == pytest.approx(want.get(pair, 0.0), rel=1e-12, abs=1e-9), pair


def test_street_flows_static_geometry_cache_matches_uncached_and_preserves_gradients():
    """The static Bessel/geometry factor cache on `StreetFlows` reproduces the uncached
    calculation to machine precision across calls, keeps meteorology gradients exact, and
    bypasses the cache whenever geometry itself requires gradients."""
    from noodl.apps.street_aq.network import Street, StreetNetwork, build_model

    net = StreetNetwork(
        streets=[
            Street("S1", "a", "b", 100.0, 12.0, 18.0),
            Street("S2", "b", "c", 120.0, 18.0, 14.0),
            Street("S3", "b", "d", 80.0, 8.0, 20.0),
        ],
        x={"a": 0.0, "b": 100.0, "c": 220.0, "d": 100.0},
        y={"a": 0.0, "b": 0.0, "c": 0.0, "d": 80.0},
    )
    model, state, _ = build_model(net, preset="munich", direction_averaging="none")
    flows = model.closures[0]

    # Prime the cache and compare against a fresh uncached evaluation with differing drivers.
    drivers_1 = {
        "U_ref": torch.tensor(4.0, dtype=DT, requires_grad=True),
        "theta_w": torch.tensor(0.3, dtype=DT, requires_grad=True),
        "h_abl": torch.tensor(800.0, dtype=DT),
    }
    flows(state, drivers_1)
    assert flows._geom_cache is not None

    # Second call reuses the cached static factors with different forcing and still differentiates.
    u_ref_cached = torch.tensor(7.5, dtype=DT, requires_grad=True)
    theta_cached = torch.tensor(1.1, dtype=DT, requires_grad=True)
    out_cached = flows(
        state,
        {"U_ref": u_ref_cached, "theta_w": theta_cached, "h_abl": torch.tensor(800.0, dtype=DT)},
    )
    (g_u_cached, g_th_cached) = torch.autograd.grad(
        out_cached["street.u_canyon"].sum() + out_cached["street.q"].sum(),
        (u_ref_cached, theta_cached),
    )

    # Compare against the uncached path by enabling requires_grad on street width.
    import dataclasses

    orig_geom = flows.geometry
    grad_width = orig_geom.width.detach().clone().requires_grad_(True)
    try:
        flows.geometry = dataclasses.replace(orig_geom, width=grad_width)
        u_ref_uncached = torch.tensor(7.5, dtype=DT, requires_grad=True)
        theta_uncached = torch.tensor(1.1, dtype=DT, requires_grad=True)
        out_uncached = flows(
            state,
            {
                "U_ref": u_ref_uncached,
                "theta_w": theta_uncached,
                "h_abl": torch.tensor(800.0, dtype=DT),
            },
        )
        (g_u_uncached, g_th_uncached, g_w) = torch.autograd.grad(
            out_uncached["street.u_canyon"].sum() + out_uncached["street.q"].sum(),
            (u_ref_uncached, theta_uncached, grad_width),
        )
    finally:
        flows.geometry = orig_geom

    torch.testing.assert_close(
        out_cached["street.q"], out_uncached["street.q"], rtol=1e-13, atol=1e-14
    )
    torch.testing.assert_close(
        out_cached["street.u_canyon"], out_uncached["street.u_canyon"], rtol=1e-13, atol=1e-14
    )
    torch.testing.assert_close(g_u_cached, g_u_uncached, rtol=1e-12, atol=1e-13)
    torch.testing.assert_close(g_th_cached, g_th_uncached, rtol=1e-12, atol=1e-13)
    assert float(g_w.abs().max()) > 0.0


def test_street_flows_cache_survives_replace_id_reuse_and_invalidate():
    """Holding tensor references in `_geom_cache` prevents Python `id()` reuse from
    returning stale factors after `dataclasses.replace(...)`, and `invalidate()` clears the
    cache after raw `.data` edits."""
    import dataclasses

    from noodl.apps.street_aq.network import Street, StreetNetwork, build_model

    net = StreetNetwork(
        streets=[
            Street("S1", "a", "b", 100.0, 12.0, 18.0),
            Street("S2", "b", "c", 120.0, 18.0, 14.0),
            Street("S3", "b", "d", 80.0, 8.0, 20.0),
        ],
        x={"a": 0.0, "b": 100.0, "c": 220.0, "d": 100.0},
        y={"a": 0.0, "b": 0.0, "c": 0.0, "d": 80.0},
    )
    model, state, _ = build_model(net, preset="munich", direction_averaging="none")
    flows = model.closures[0]
    g0 = flows.geometry
    drv = {
        "U_ref": torch.tensor(5.0, dtype=DT),
        "theta_w": torch.tensor(0.4, dtype=DT),
        "h_abl": torch.tensor(800.0, dtype=DT),
    }

    # Reference for width * 3 computed with a freshly cleared cache.
    flows.geometry = dataclasses.replace(g0, width=g0.width * 3.0)
    flows.invalidate()
    expected = flows(state, drv)["street.u_canyon"].clone()

    # Repeatedly swap temporary geometries and free them so Python reuses tensor ids.
    for _ in range(50):
        w1 = g0.width * 1.5
        flows.geometry = dataclasses.replace(g0, width=w1)
        flows(state, drv)
        del w1
        flows.geometry = g0
        flows.geometry = dataclasses.replace(g0, width=g0.width * 3.0)
        got = flows(state, drv)["street.u_canyon"]
        torch.testing.assert_close(got, expected, rtol=0.0, atol=0.0)

    # Raw `.data` mutation bypasses `_version`; `invalidate()` restores exact agreement.
    flows.geometry = dataclasses.replace(g0, width=g0.width.clone())
    flows.invalidate()
    flows(state, drv)
    flows.geometry.width.data.mul_(3.0)
    flows.invalidate()
    after_invalidate = flows(state, drv)["street.u_canyon"]
    torch.testing.assert_close(after_invalidate, expected, rtol=1e-13, atol=1e-14)
