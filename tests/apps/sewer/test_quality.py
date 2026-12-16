"""Thermodynamics, kinetics and two-film transfer."""

import pytest
import torch

from noodl.apps.sewer import quality as q

F64 = torch.float64


def test_henry_constant_against_sander_2023():
    """Measured: H(293.15) = 0.363854, H(298.15) = 0.403418."""
    assert float(q.henry_h2s(torch.tensor(293.15, dtype=F64))) == pytest.approx(0.36, abs=0.01)
    assert float(q.henry_h2s(torch.tensor(293.15, dtype=F64))) == pytest.approx(0.363854, abs=1e-6)
    assert float(q.henry_h2s(torch.tensor(298.15, dtype=F64))) == pytest.approx(0.403418, abs=1e-6)


def test_henry_increases_with_temperature():
    temps = torch.tensor([283.15, 293.15, 303.15], dtype=F64)
    values = q.henry_h2s(temps)
    assert bool((values[1:] > values[:-1]).all())


def test_free_fraction_is_one_half_at_the_pka():
    assert float(q.free_fraction(torch.tensor(7.0, dtype=F64))) == pytest.approx(0.5)
    assert float(q.free_fraction(torch.tensor(6.0, dtype=F64))) == pytest.approx(
        1.0 / 1.1, rel=1e-12
    )
    assert float(q.free_fraction(torch.tensor(8.0, dtype=F64))) == pytest.approx(
        1.0 / 11.0, rel=1e-12
    )


def test_kla_matches_the_published_form():
    slope = torch.tensor([0.01], dtype=F64)
    velocity = torch.tensor([1.3795], dtype=F64)
    depth = torch.tensor([0.1085], dtype=F64)
    froude2 = 1.3795**2 / (9.80665 * 0.1085)
    expected = 0.86 * (1.0 + 0.20 * froude2) * (0.01 * 1.3795) ** 0.375 / 0.1085 / 3600.0
    assert float(q.kla_h2s(slope, velocity, depth)) == pytest.approx(expected, rel=1e-14)
    # measured: 5.997451395e-04 1/s, i.e. 2.159083 1/h -- inside the 0.1-20 1/h plausibility
    # band from the literature
    assert 0.1 < float(q.kla_h2s(slope, velocity, depth)) * 3600.0 < 20.0


def test_kla_is_zero_and_finite_on_a_dry_pipe():
    zero = torch.zeros(1, dtype=F64, requires_grad=True)
    value = q.kla_h2s(torch.tensor([0.01], dtype=F64), zero, torch.zeros(1, dtype=F64))
    # value tracks grad through `zero`, so float() gets .detach() first.
    assert float(value.detach()) == 0.0
    value.sum().backward()
    assert torch.isfinite(zero.grad).all()


def test_sulfide_rate_against_the_closed_form():
    """Measured: exact agreement (relative difference 0.0)."""
    theta = 1.07 ** (18.0 - 20.0)
    expected = (
        0.32e-3 * 0.3 * theta / 0.0764 - 0.64 * 2.0e-3 * theta * (0.01 * 1.3795) ** 0.375 / 0.1085
    ) / 3600.0
    value = q.sulfide_rate(
        torch.tensor([0.3], dtype=F64),
        torch.tensor([2.0e-3], dtype=F64),
        torch.tensor([18.0], dtype=F64),
        torch.tensor([0.0764], dtype=F64),
        torch.tensor([0.01], dtype=F64),
        torch.tensor([1.3795], dtype=F64),
        torch.tensor([0.1085], dtype=F64),
    )
    assert float(value) == pytest.approx(expected, rel=1e-12)


def test_sulfide_rate_is_zero_on_a_dry_pipe():
    value = q.sulfide_rate(
        torch.tensor([0.3], dtype=F64),
        torch.tensor([2.0e-3], dtype=F64),
        torch.tensor([18.0], dtype=F64),
        torch.zeros(1, dtype=F64),
        torch.tensor([0.01], dtype=F64),
        torch.zeros(1, dtype=F64),
        torch.zeros(1, dtype=F64),
    )
    assert float(value) == 0.0


def test_bod_decay_is_first_order_with_the_temperature_factor():
    theta = 1.07 ** (18.0 - 20.0)
    expected = -0.2 * theta * 0.3 / 86400.0
    value = q.bod_rate(torch.tensor([0.3], dtype=F64), torch.tensor([18.0], dtype=F64))
    assert float(value) == pytest.approx(expected, rel=1e-12)


def test_two_film_flux_against_the_closed_form():
    """Measured: exact agreement (relative difference 0.0)."""
    sulfide = torch.tensor([2.0e-3], dtype=F64)
    gas = torch.tensor([5.0e-5], dtype=F64)
    volume = torch.tensor([7.25], dtype=F64)
    kla = q.kla_h2s(
        torch.tensor([0.01], dtype=F64),
        torch.tensor([1.3795], dtype=F64),
        torch.tensor([0.1085], dtype=F64),
    )
    free = q.free_fraction(torch.tensor([7.0], dtype=F64))
    henry = q.henry_h2s(torch.tensor([293.15], dtype=F64))
    flux = q.two_film_flux(sulfide, gas, volume, kla, free, henry)
    expected = float(kla) * 7.25 * (0.5 * 2.0e-3 - 5.0e-5 * (32.06 / 34.08) / float(henry))
    assert float(flux) == pytest.approx(expected, rel=1e-12)
    assert float(flux) > 0.0


def test_the_flux_vanishes_at_henry_equilibrium():
    """The two-film flux's algebraic core: at C_G = H f C_S M_H2S / M_S there is no net
    transfer."""
    sulfide = torch.tensor([2.0e-3], dtype=F64)
    volume = torch.tensor([7.25], dtype=F64)
    kla = torch.tensor([1e-3], dtype=F64)
    free = q.free_fraction(torch.tensor([7.0], dtype=F64))
    henry = q.henry_h2s(torch.tensor([293.15], dtype=F64))
    gas = henry * free * sulfide * (q.M_H2S / q.M_S)
    assert float(q.two_film_flux(sulfide, gas, volume, kla, free, henry)) == (
        pytest.approx(0.0, abs=1e-18)
    )


def test_ppm_conversion_uses_the_ideal_gas_law():
    gas = torch.tensor([3.867789040e-4], dtype=F64)
    ppm = q.ppm_from_concentration(gas, torch.tensor([293.15], dtype=F64))
    assert float(ppm) == pytest.approx(272.990, abs=1e-3)


def test_sulfide_generation_reaction_advances_both_species():
    from noodl.apps.sewer.quality import SulfideGeneration

    reaction = SulfideGeneration()
    x = torch.tensor([[0.3, 2.0e-3]], dtype=F64)
    drivers = {
        "sewer.R_h": torch.tensor([0.0764], dtype=F64),
        "sewer.q_slope": torch.tensor([0.01], dtype=F64),
        "sewer.v": torch.tensor([1.3795], dtype=F64),
        "sewer.d_m": torch.tensor([0.1085], dtype=F64),
        "T_water": torch.tensor([18.0], dtype=F64),
    }
    out = reaction.apply(x, 60.0, drivers)
    expected_s = float(x[0, 1]) + 60.0 * float(
        q.sulfide_rate(
            x[:, 0],
            x[:, 1],
            drivers["T_water"],
            drivers["sewer.R_h"],
            drivers["sewer.q_slope"],
            drivers["sewer.v"],
            drivers["sewer.d_m"],
        )
    )
    expected_b = float(x[0, 0]) + 60.0 * float(q.bod_rate(x[:, 0], drivers["T_water"]))
    assert float(out[0, 1]) == pytest.approx(expected_s, rel=1e-12)
    assert float(out[0, 0]) == pytest.approx(expected_b, rel=1e-12)


def test_sulfide_generation_refuses_a_missing_driver():
    from noodl.apps.sewer.quality import SulfideGeneration

    with pytest.raises(KeyError, match="'sewer.R_h'"):
        SulfideGeneration().apply(torch.zeros(1, 2, dtype=F64), 60.0, {})


def test_transfer_sources_are_exactly_opposite_in_moles_of_sulfur():
    """The cross-phase conservation check's algebraic core, node by node."""
    from noodl.apps.sewer.quality import H2STransfer

    closure = H2STransfer(4, torch.tensor([0, 1, 2]))
    state = {
        "water_quality.x": torch.tensor([[0.3, 2.0e-3]] * 3, dtype=F64),
        "air_quality.x": torch.tensor([5.0e-5] * 3, dtype=F64),
    }
    drivers = {
        "sewer.V_wet": torch.tensor([7.25, 10.5, 5.0], dtype=F64),
        "sewer.q_slope": torch.tensor([0.01, 0.01, 0.01], dtype=F64),
        "sewer.v": torch.tensor([1.38, 1.53, 1.21], dtype=F64),
        "sewer.d_m": torch.tensor([0.1085, 0.14, 0.09], dtype=F64),
        "T_water": torch.tensor(18.0, dtype=F64),
        "T_head": torch.tensor(293.15, dtype=F64),
        "pH": torch.tensor(7.0, dtype=F64),
    }
    out = closure(state, drivers)
    water = out["water_quality.sources"][..., 1]
    air = out["air_quality.sources"]
    moles_out = -water / q.M_S
    moles_in = air / q.M_H2S
    assert torch.allclose(moles_out, moles_in, atol=1e-30, rtol=1e-14)


def test_out_pipe_gathers_per_pipe_drivers_into_manhole_order():
    """A non-identity out_pipe permutes the per-pipe drivers before use,
    while sewer.q_slope (already per manhole) is used as given."""
    from noodl.apps.sewer.quality import H2STransfer, SulfideGeneration

    out_pipe = torch.tensor([0, 1, 3, 2, 4])
    per_pipe_v = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=F64)
    per_pipe_r_h = torch.tensor([0.05, 0.06, 0.07, 0.08, 0.09], dtype=F64)
    per_pipe_d_m = torch.tensor([0.10, 0.11, 0.12, 0.13, 0.14], dtype=F64)
    per_pipe_v_wet = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=F64)
    q_slope = torch.tensor([0.01, 0.01, 0.01, 0.01, 0.01], dtype=F64)

    x = torch.tensor([[0.3, 2.0e-3]] * 5, dtype=F64)
    t_water = torch.full((5,), 18.0, dtype=F64)

    reaction = SulfideGeneration(out_pipe=out_pipe)
    drivers = {
        "sewer.R_h": per_pipe_r_h,
        "sewer.q_slope": q_slope,
        "sewer.v": per_pipe_v,
        "sewer.d_m": per_pipe_d_m,
        "T_water": t_water,
    }
    out = reaction.apply(x, 60.0, drivers)

    # Manhole 2's outgoing pipe is 3; manhole 3's outgoing pipe is 2 (out_pipe = [0,1,3,2,4]).
    expected_rate_m2 = q.sulfide_rate(
        x[2:3, 0],
        x[2:3, 1],
        t_water[2:3],
        per_pipe_r_h[3:4],
        q_slope[2:3],
        per_pipe_v[3:4],
        per_pipe_d_m[3:4],
    )
    expected_rate_m3 = q.sulfide_rate(
        x[3:4, 0],
        x[3:4, 1],
        t_water[3:4],
        per_pipe_r_h[2:3],
        q_slope[3:4],
        per_pipe_v[2:3],
        per_pipe_d_m[2:3],
    )
    assert float(out[2, 1]) == pytest.approx(
        float(x[2, 1]) + 60.0 * float(expected_rate_m2), rel=1e-12
    )
    assert float(out[3, 1]) == pytest.approx(
        float(x[3, 1]) + 60.0 * float(expected_rate_m3), rel=1e-12
    )

    closure = H2STransfer(5, torch.tensor([0, 1, 2, 3, 4]), out_pipe=out_pipe)
    state = {
        "water_quality.x": x,
        "air_quality.x": torch.tensor([5.0e-5] * 5, dtype=F64),
    }
    transfer_drivers = {
        "sewer.V_wet": per_pipe_v_wet,
        "sewer.q_slope": q_slope,
        "sewer.v": per_pipe_v,
        "sewer.d_m": per_pipe_d_m,
        "T_water": torch.tensor(18.0, dtype=F64),
        "T_head": torch.tensor(293.15, dtype=F64),
        "pH": torch.tensor(7.0, dtype=F64),
    }
    out_h2s = closure(state, transfer_drivers)

    kla_m2 = q.kla_h2s(q_slope[2:3], per_pipe_v[3:4], per_pipe_d_m[3:4])
    kla_m3 = q.kla_h2s(q_slope[3:4], per_pipe_v[2:3], per_pipe_d_m[2:3])
    free = q.free_fraction(transfer_drivers["pH"])
    henry = q.henry_h2s(transfer_drivers["T_head"])
    expected_flux_m2 = q.two_film_flux(
        x[2:3, 1], state["air_quality.x"][2:3], per_pipe_v_wet[3:4], kla_m2, free, henry
    )
    expected_flux_m3 = q.two_film_flux(
        x[3:4, 1], state["air_quality.x"][3:4], per_pipe_v_wet[2:3], kla_m3, free, henry
    )
    assert float(out_h2s["water_quality.sources"][2, 1]) == pytest.approx(
        float(-expected_flux_m2), rel=1e-12
    )
    assert float(out_h2s["water_quality.sources"][3, 1]) == pytest.approx(
        float(-expected_flux_m3), rel=1e-12
    )


# ------------------------------------------------------------------------ lateral loads


def test_lateral_loads_writes_only_the_named_columns_at_the_named_nodes():
    """`LateralLoads` writes `inflow * c_in` (kg/s) at exactly the nodes
    `inflow` names, in exactly the species columns `columns` names, and zero everywhere
    (and every other species) else -- the full-node, full-species `"...sources"` tensor
    `H2STransfer` (registered after it) is required to ADD to rather than overwrite."""
    closure = q.LateralLoads(5, columns={0: "bod_in", 1: "sulfide_in"}, n_species=2)
    inflow = torch.tensor([0.05, 0.0, 0.03, 0.0, 0.0], dtype=F64)
    bod_in = torch.tensor([0.3, 0.0, 0.0, 0.0, 0.0], dtype=F64)
    sulfide_in = torch.tensor([0.0, 0.0, 0.1, 0.0, 0.0], dtype=F64)
    out = closure({}, {"inflow": inflow, "bod_in": bod_in, "sulfide_in": sulfide_in})
    sources = out["water_quality.sources"]
    assert sources.shape == (5, 2)
    expected = torch.zeros(5, 2, dtype=F64)
    expected[0, 0] = 0.05 * 0.3
    expected[2, 1] = 0.03 * 0.1
    assert torch.equal(sources, expected)


def test_lateral_loads_does_not_load_a_withdrawal_at_the_external_concentration():
    """A negative inflow is an outflow at the local concentration (applied by the dynamic-wave
    hydraulics' loss fraction), so it contributes no source whatever `c_in` is."""
    closure = q.LateralLoads(2, columns={0: "bod_in"}, n_species=1)
    out = closure(
        {},
        {
            "inflow": torch.tensor([-0.01, 0.02], dtype=F64),
            "bod_in": torch.tensor([0.5, 0.5], dtype=F64),
        },
    )
    torch.testing.assert_close(out["water_quality.sources"], torch.tensor([0.0, 0.01], dtype=F64))


def test_lateral_loads_refuses_a_wrong_shaped_driver_by_name():
    closure = q.LateralLoads(5, columns={0: "bod_in"}, n_species=1)
    with pytest.raises(ValueError, match="'inflow'"):
        closure({}, {"inflow": torch.zeros(3, dtype=F64), "bod_in": torch.zeros(5, dtype=F64)})
    with pytest.raises(ValueError, match="'bod_in'"):
        closure({}, {"inflow": torch.zeros(5, dtype=F64), "bod_in": torch.zeros(3, dtype=F64)})


def test_h2stransfer_adds_to_an_existing_sources_driver_rather_than_overwriting():
    """`H2STransfer` must ADD its own transfer term to a `"...sources"` driver a
    prior closure (`LateralLoads`) already wrote, not silently discard it."""
    closure = q.H2STransfer(5, torch.tensor([0, 1, 2, 3, 4]))
    x = torch.zeros(5, 2, dtype=F64)
    x[:, 1] = 1.0e-3
    state = {"water_quality.x": x, "air_quality.x": torch.zeros(5, dtype=F64)}
    per_pipe = torch.full((5,), 0.1, dtype=F64)
    drivers = {
        "sewer.V_wet": per_pipe,
        "sewer.q_slope": per_pipe,
        "sewer.v": per_pipe,
        "sewer.d_m": per_pipe,
        "T_water": torch.tensor(18.0, dtype=F64),
        "T_head": torch.tensor(293.15, dtype=F64),
        "pH": torch.tensor(7.0, dtype=F64),
    }
    existing = torch.zeros(5, 2, dtype=F64)
    existing[0, 0] = 0.015  # a pre-existing lateral BOD load at node 0
    drivers_with_existing = dict(drivers)
    drivers_with_existing["water_quality.sources"] = existing
    drivers_with_existing["air_quality.sources"] = torch.full((5,), 2.0e-7, dtype=F64)

    out_plain = closure(state, drivers)
    out_with_existing = closure(state, drivers_with_existing)
    assert torch.allclose(
        out_with_existing["water_quality.sources"], out_plain["water_quality.sources"] + existing
    )
    assert torch.allclose(
        out_with_existing["air_quality.sources"],
        out_plain["air_quality.sources"] + torch.full((5,), 2.0e-7, dtype=F64),
    )


def test_h2stransfer_refuses_an_out_of_range_sulfide_index():
    """An out-of-range species index names the driver/column rather than a bare
    IndexError from `water[..., self.sulfide]`."""
    closure = q.H2STransfer(5, torch.tensor([0, 1, 2, 3, 4]), sulfide=5)
    x = torch.zeros(5, 2, dtype=F64)
    state = {"water_quality.x": x, "air_quality.x": torch.zeros(5, dtype=F64)}
    with pytest.raises(ValueError, match="sulfide=5"):
        closure(state, {})


def test_sulfidegeneration_refuses_an_out_of_range_species_index():
    """Same, for `SulfideGeneration`'s `bod`/`sulfide` indices."""
    reaction = q.SulfideGeneration(sulfide=5)
    x = torch.zeros(1, 2, dtype=F64)
    with pytest.raises(ValueError, match="sulfide=5"):
        reaction.apply(x, 60.0, {"sewer.R_h": torch.tensor([0.1], dtype=F64)})


def test_h2stransfer_refuses_a_wrong_length_ph_naming_the_driver():
    """A wrong-length `pH` (neither scalar, full-node nor a trailing singleton)
    is refused naming the driver, through the shared `resolve_nodal_driver` helper."""
    closure = q.H2STransfer(5, torch.tensor([0, 1, 2, 3, 4]))
    x = torch.zeros(5, 2, dtype=F64)
    state = {"water_quality.x": x, "air_quality.x": torch.zeros(5, dtype=F64)}
    per_pipe = torch.full((5,), 0.1, dtype=F64)
    drivers = {
        "sewer.V_wet": per_pipe,
        "sewer.q_slope": per_pipe,
        "sewer.v": per_pipe,
        "sewer.d_m": per_pipe,
        "T_water": torch.tensor(18.0, dtype=F64),
        "T_head": torch.tensor(293.15, dtype=F64),
        "pH": torch.tensor([1.0, 2.0, 3.0], dtype=F64),
    }
    with pytest.raises(ValueError, match=r"'pH'.*trailing shape 3"):
        closure(state, drivers)


def test_sulfide_generation_continues_in_a_full_conduit():
    """A conduit flowing full (dynamic wave) has a hydraulic radius but no free surface:
    its mean depth ``A/T`` is 0. Generation ``M' EBOD / R_h`` goes on; the loss term, whose
    ``(S0 V)^(3/8) / d_m`` is the free-surface exchange, vanishes (its limit as the top width
    closes, ``d_m -> inf``)."""
    theta = 1.07 ** (18.0 - 20.0)
    depth = torch.zeros(1, dtype=F64, requires_grad=True)
    value = q.sulfide_rate(
        torch.tensor([0.3], dtype=F64),
        torch.tensor([2.0e-3], dtype=F64),
        torch.tensor([18.0], dtype=F64),
        torch.tensor([0.1125], dtype=F64),
        torch.tensor([0.01], dtype=F64),
        torch.tensor([1.2], dtype=F64),
        depth,
    )
    assert float(value.detach()) == pytest.approx(
        0.32e-3 * 0.3 * theta / 0.1125 / 3600.0, rel=1e-12
    )
    value.sum().backward()  # both branches of the where stay finite
    assert torch.isfinite(depth.grad).all()


def test_sulfide_loss_reads_the_speed_on_a_reversed_conduit():
    """A dynamic-wave conduit can carry its flow against its own direction (q < 0): the
    loss term's ``S0 V`` uses the speed, so the rate does not depend on the sign of V."""
    args = [torch.tensor([v], dtype=F64) for v in (0.3, 2.0e-3, 18.0, 0.0764, 0.01)]
    forward = q.sulfide_rate(
        *args, torch.tensor([1.3795], dtype=F64), torch.tensor([0.1085], dtype=F64)
    )
    reverse = q.sulfide_rate(
        *args, torch.tensor([-1.3795], dtype=F64), torch.tensor([0.1085], dtype=F64)
    )
    assert float(reverse) == float(forward)


def test_bod_decay_alone_reads_no_hydraulic_driver():
    """``SulfideGeneration(sulfide=None)``: BOD decay only, so it needs neither a conduit
    nor its hydraulics (`T_water` alone): a dynamic-wave junction without a unique outgoing
    conduit can still carry BOD."""
    reaction = q.SulfideGeneration(bod=0, sulfide=None)
    x = torch.tensor([[0.3], [0.1]], dtype=F64)
    out = reaction.apply(x, 60.0, {"T_water": torch.tensor(18.0, dtype=F64)})
    rate = q.bod_rate(x[:, 0], torch.tensor(18.0, dtype=F64))
    torch.testing.assert_close(out[:, 0], x[:, 0] + 60.0 * rate, rtol=1e-14, atol=0.0)


def test_bod_decay_on_a_one_species_layer_keeps_the_layout_it_was_given():
    """A one-species layer (``species=("bod",)``) holds its state REDUCED, ``(manholes,)``
    or batched ``(B, manholes)``, with no species axis; with `n_species=1` the reaction
    reads it through `noodl.layout` and returns it in the same layout, as it does a stacked
    ``(manholes, 1)`` column."""
    reaction = q.SulfideGeneration(
        bod=0, sulfide=None, n_species=1, manhole_idx=torch.tensor([0, 1, 2]), n_nodes=4
    )
    t = {"T_water": torch.tensor(18.0, dtype=F64)}
    reduced = torch.tensor([0.3, 0.1, 0.2], dtype=F64)
    want = reduced + 60.0 * q.bod_rate(reduced, torch.tensor(18.0, dtype=F64))
    torch.testing.assert_close(reaction.apply(reduced, 60.0, t), want, rtol=1e-14, atol=0.0)
    batched = torch.stack([reduced, 2.0 * reduced])
    out = reaction.apply(batched, 60.0, t)
    assert out.shape == (2, 3)
    torch.testing.assert_close(out[0], want, rtol=1e-14, atol=0.0)
    stacked = reaction.apply(reduced.unsqueeze(-1), 60.0, t)
    assert stacked.shape == (3, 1)
    torch.testing.assert_close(stacked[:, 0], want, rtol=1e-14, atol=0.0)


def test_declared_species_columns_agree_with_the_builder_layer():
    """The R05 class, §1.6: the columns each sewer quality component addresses by index are
    declared and checked against the layer's `species_names`, in any species order."""
    from noodl.apps.sewer.quality import H2STransfer, LateralLoads, SulfideGeneration
    from noodl.contracts import check_species_columns, closure_spec, reaction_species_columns
    from noodl.layers.transport import TransportLayer  # noqa: F401

    class _Layer:
        n_species = 2
        species_names = ("sulfide", "bod")

    transport = {"water_quality": _Layer()}
    idx = torch.tensor([0])
    gen = SulfideGeneration(bod=1, sulfide=0)
    xfer = H2STransfer(1, idx, sulfide=0)
    loads = LateralLoads(1, columns={0: "sulfide_in", 1: "bod_in"}, n_species=2)
    check_species_columns("gen", reaction_species_columns(gen), transport)
    check_species_columns("xfer", closure_spec(xfer, index=0).species_columns, transport)
    check_species_columns("loads", closure_spec(loads, index=0).species_columns, transport)
    # the defaults (bod=0, sulfide=1) over species ("sulfide", "bod") are refused by name
    for bad in (
        SulfideGeneration(),
        H2STransfer(1, idx),
        LateralLoads(1, columns={0: "bod_in", 1: "sulfide_in"}, n_species=2),
    ):
        declared = (
            reaction_species_columns(bad)
            if isinstance(bad, SulfideGeneration)
            else closure_spec(bad, index=0).species_columns
        )
        with pytest.raises(ValueError, match="species_names"):
            check_species_columns("bad", declared, transport)


def test_kinematic_quality_gradient_wrt_inflow_at_a_zero_inflow_manhole():
    """d(sum concentration)/d(inflow) at a manhole whose inflow is exactly 0 matches the
    forward finite difference (`clamp(inflow, min=0)` had a zero gradient there)."""
    from noodl.apps.sewer import build_model, tree_steady

    model, state, drivers = build_model(tree_steady(), air=False, quality=True)
    n = model.net.n
    inflow = drivers["inflow"].clone()
    k = 3
    inflow[k] = 0.0
    cin = {
        key: torch.full((n,), 0.2, dtype=torch.float64) for key in drivers if key.endswith("_in")
    }

    def run(infl):
        st = dict(state)
        d = dict(drivers, inflow=infl, **cin)
        st.update(model.initial_capacities(st, d))
        for _ in range(3):
            st = model.step(st, d, 60.0)
        return st["water_quality.x"].sum()

    a = inflow.clone().requires_grad_(True)
    run(a).backward()
    h = 1e-6
    e = torch.zeros_like(inflow)
    e[k] = h
    with torch.no_grad():
        fd = float(run(inflow + e) - run(inflow)) / h
    assert abs(fd) > 1e-3
    assert float(a.grad[k]) == pytest.approx(fd, rel=1e-3)
