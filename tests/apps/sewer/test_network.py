"""SewerNetwork validation, the builder and the steady driver."""

import dataclasses

import pytest
import torch

from noodl.apps.sewer.dynwave import DynamicWaveOptions
from noodl.apps.sewer.network import (
    ROUTING_ALIASES,
    Manhole,
    Outfall,
    Pipe,
    SewerNetwork,
    build_model,
    initial_state,
    sewer_steady,
    tree_steady,
)
from noodl.heads import EdgeHeads, Stack

F64 = torch.float64


def test_the_fixture_tree_is_the_reference_tree():
    net = tree_steady()
    assert [m.name for m in net.manholes] == ["J1", "J2", "J5", "J3", "J4"]
    assert [p.name for p in net.pipes] == ["C1", "C2", "C4", "C3", "C5"]
    assert [o.name for o in net.outfalls] == ["Outfall"]
    assert [p.diameter for p in net.pipes] == [0.30, 0.30, 0.30, 0.45, 0.45]
    assert [round(p.slope, 6) for p in net.pipes] == [0.01, 0.01, 0.01, 0.005, 0.005]
    net.validate()


def test_a_manhole_with_two_outgoing_pipes_is_refused():
    net = SewerNetwork(
        manholes=(Manhole("J1", 12.0), Manhole("J2", 11.0)),
        pipes=(
            Pipe("A", "J1", "J2", 100, 0.3, 0.013, 0.01),
            Pipe("B", "J1", "Out", 100, 0.3, 0.013, 0.01),
            Pipe("C", "J2", "Out", 100, 0.3, 0.013, 0.01),
        ),
        outfalls=(Outfall("Out", 9.0),),
    )
    with pytest.raises(ValueError, match=r"manhole 'J1' has 2 outgoing pipes"):
        net.validate()


def test_a_cycle_is_refused():
    net = SewerNetwork(
        manholes=(Manhole("J1", 12.0), Manhole("J2", 11.0)),
        pipes=(
            Pipe("A", "J1", "J2", 100, 0.3, 0.013, 0.01),
            Pipe("B", "J2", "J1", 100, 0.3, 0.013, 0.01),
        ),
        outfalls=(Outfall("Out", 9.0),),
    )
    with pytest.raises(ValueError, match="does not reach an outfall"):
        net.validate()


def test_a_component_without_an_outfall_is_refused():
    net = SewerNetwork(
        manholes=(Manhole("J1", 12.0), Manhole("J2", 11.0), Manhole("J3", 10.0)),
        pipes=(
            Pipe("A", "J1", "J2", 100, 0.3, 0.013, 0.01),
            Pipe("B", "J2", "Out", 100, 0.3, 0.013, 0.01),
            Pipe("C", "J3", "J3", 100, 0.3, 0.013, 0.01),
        ),
        outfalls=(Outfall("Out", 9.0),),
    )
    with pytest.raises(ValueError, match=r"'J3'"):
        net.validate()


@pytest.mark.parametrize("slope", [0.0, -0.001])
def test_a_zero_or_adverse_slope_is_refused(slope):
    net = SewerNetwork(
        manholes=(Manhole("J1", 12.0),),
        pipes=(Pipe("A", "J1", "Out", 100, 0.3, 0.013, slope),),
        outfalls=(Outfall("Out", 9.0),),
    )
    with pytest.raises(ValueError, match=r"pipe 'A' has slope"):
        net.validate()


def test_a_duplicate_name_is_refused():
    net = SewerNetwork(
        manholes=(Manhole("J1", 12.0), Manhole("J1", 11.0)),
        pipes=(Pipe("A", "J1", "Out", 100, 0.3, 0.013, 0.01),),
        outfalls=(Outfall("Out", 9.0),),
    )
    with pytest.raises(ValueError, match="duplicate node name 'J1'"):
        net.validate()


def test_builder_returns_a_model_a_state_and_drivers():
    model, state, drivers = build_model(tree_steady())
    assert set(model.kirchhoff) == {"air"}
    assert set(model.transport) == {"water_quality", "air_quality"}
    assert model.net.nodes == ["J1", "J2", "J5", "J3", "J4", "Outfall", "ambient"]
    for key in ("air.phi", "air.q", "water_quality.x", "air_quality.x"):
        assert key in state
    for key in (
        "inflow",
        "T_water",
        "T_head",
        "T_amb",
        "pH",
        "bod_in",
        "sulfide_in",
        "air.phi_boundary",
        "water_quality.x_boundary",
        "air_quality.x_boundary",
        "sewer.q_slope",
    ):
        assert key in drivers, key


def test_the_air_layer_carries_every_kind():
    model, _, _ = build_model(tree_steady(), fans=("J3",))
    assert set(model.kirchhoff["air"].kinds) == {"headspace", "leak", "fan"}
    # one headspace edge per pipe, plus the outfall edge
    assert model.net.edge_index("headspace").numel() == 6
    assert model.net.edge_index("leak").numel() == 5
    assert model.net.edge_index("fan").numel() == 1


def test_air_false_builds_the_water_only_model():
    model, state, drivers = build_model(tree_steady(), air=False)
    assert model.kirchhoff == {}
    assert set(model.transport) == {"water_quality"}
    assert "ambient" not in model.net.nodes
    assert "air.phi_boundary" not in drivers


def test_quality_false_drops_both_quality_layers():
    model, _, _ = build_model(tree_steady(), quality=False)
    assert model.transport == {}


def test_storage_true_registers_the_closure_state_key():
    model, state, _ = build_model(tree_steady(), storage=True, dt_storage=60.0)
    assert "sewer.H" in model.closure_state_keys
    assert state["sewer.H"].shape == (5,)


def test_a_single_step_runs_and_conserves_the_air_balance():
    model, state, drivers = build_model(tree_steady())
    new = model.step(state, drivers, 60.0)
    residuals = model.residuals(new, drivers)
    assert float(residuals["air"].abs().max()) < 1e-10


def test_sewer_steady_reaches_a_fixed_point():
    model, state, drivers = build_model(tree_steady())
    final = sewer_steady(model, state, drivers)
    residuals = model.residuals(final, drivers)
    for name, value in residuals.items():
        assert float(value.abs().max()) < 1e-8, name


def test_initial_state_refuses_an_unknown_quantity():
    model, _, drivers = build_model(tree_steady())
    model.transport["water_quality"].quantity = "nonsense"
    with pytest.raises(ValueError, match="nonsense"):
        initial_state(model, drivers)


def test_read_swmm_inp_sulfide_source_uses_each_manholes_own_outgoing_pipe():
    """`tree_steady.inp`'s `[CONDUITS]` order (C1..C5) does not match
    its `[JUNCTIONS]` order (J1, J2, J5, J3, J4), so `read_swmm_inp` gives the non-identity
    `out_pipe = [0, 1, 3, 2, 4]`. The model's sulfide source at each manhole must equal
    `sulfide_rate` evaluated on THAT manhole's own outgoing pipe's hydraulics, not on the
    pipe at the same position -- exercised end to end through `read_swmm_inp` and
    `build_model`."""
    from pathlib import Path

    from noodl.apps.sewer.inp import read_swmm_inp
    from noodl.apps.sewer.quality import sulfide_rate

    data = Path(__file__).resolve().parents[2] / "data" / "sewer"
    net, _, _ = read_swmm_inp(data / "tree_steady.inp")
    assert [p.name for p in net.pipes] == ["C1", "C2", "C3", "C4", "C5"]
    assert [m.name for m in net.manholes] == ["J1", "J2", "J5", "J3", "J4"]

    model, state, drivers = build_model(net, air=False, quality=True)
    assert model.out_pipe.tolist() == [0, 1, 3, 2, 4]

    reaction = dict(model.reactions)["water_quality"]
    resolved = model._apply_closures(state, drivers)

    bod = torch.tensor([1e-3, 2e-3, 3e-3, 4e-3, 5e-3], dtype=F64)
    sulfide = torch.tensor([1e-4, 2e-4, 3e-4, 4e-4, 5e-4], dtype=F64)
    x = torch.stack([bod, sulfide], dim=-1)
    dt = 60.0
    out = reaction.apply(x, dt, resolved)

    radius = resolved["sewer.R_h"].index_select(-1, model.out_pipe)
    velocity = resolved["sewer.v"].index_select(-1, model.out_pipe)
    depth = resolved["sewer.d_m"].index_select(-1, model.out_pipe)
    slope = drivers["sewer.q_slope"]
    d_sulfide = sulfide_rate(bod, sulfide, drivers["T_water"], radius, slope, velocity, depth)
    expected_sulfide = torch.clamp(sulfide + dt * d_sulfide, min=0.0)
    assert torch.allclose(out[..., 1], expected_sulfide)


def test_the_outfall_pipe_is_found_by_where_it_drains_not_by_position():
    """`outfall_manhole = net.pipes[-1].u` would assume the LAST pipe drains to the
    outfall. Moving C5 (J4 -> Outfall) to the FRONT of `net.pipes` would then attach the
    outfall-flagged `headspace` edge (and the geometry it borrows) to J3 -- the upstream
    end of whatever pipe happened to be last, C3 (J3 -> J4) -- instead of J4. The builder
    finds the pipe whose `v` is an outfall, wherever it sits; both orderings must attach the outfall
    edge to J4 and produce identical air-side steady results, compared by node NAME (node order is
    the same for both builds -- only `net.pipes`' order differs -- so this also incidentally checks
    position-for-position, but the comparison is done by name)."""
    canonical = tree_steady()
    reordered = SewerNetwork(
        manholes=canonical.manholes,
        pipes=(canonical.pipes[-1], *canonical.pipes[:-1]),
        outfalls=canonical.outfalls,
    )
    reordered.validate()
    assert [p.name for p in reordered.pipes] == ["C5", "C1", "C2", "C4", "C3"]

    model_a, state_a, drivers_a = build_model(canonical)
    model_b, state_b, drivers_b = build_model(reordered)
    assert model_a.net.nodes == model_b.net.nodes

    def outfall_edge_names(model):
        src, tgt = model.net.endpoints("headspace")
        flagged = model.net.edge_attr("outfall", kind="headspace", default=0.0)
        (idx,) = flagged.nonzero().flatten().tolist()
        return model.net.nodes[int(src[idx])], model.net.nodes[int(tgt[idx])]

    assert outfall_edge_names(model_a) == ("J4", "ambient")
    assert outfall_edge_names(model_b) == ("J4", "ambient")

    new_a = model_a.step(state_a, drivers_a, 60.0)
    new_b = model_b.step(state_b, drivers_b, 60.0)
    phi_a = dict(zip(model_a.net.nodes, new_a["air.phi"].tolist(), strict=True))
    phi_b = dict(zip(model_b.net.nodes, new_b["air.phi"].tolist(), strict=True))
    assert set(phi_a) == set(phi_b)
    for name in phi_a:
        assert phi_a[name] == pytest.approx(phi_b[name], abs=1e-10), name


def _air_stack(model, kind):
    """The `Stack` term of the air layer's `EdgeHeads` closure on edge kind `kind`."""
    heads = next(c for c in model.closures if isinstance(c, EdgeHeads) and c.layer_name == "air")
    return next(t for t in heads.terms if isinstance(t, Stack) and t.kind == kind)


def test_the_headspace_stack_head_uses_the_pipe_crown_not_the_mean_invert():
    """`_stack_for`'s `headspace` branch must use the pipe CROWN
    elevation (mean invert plus diameter), not the bare mean invert, as `z_path`. Built
    with `T_head != T_amb` (the builder's own defaults, 293.15 K vs 283.15 K) so the head
    carries a non-trivial value, and checked against the term's own formula
    (`heads.Stack`'s docstring) evaluated by hand with the crown `z_path`."""
    net = SewerNetwork(
        manholes=(Manhole("J1", 12.0),),
        pipes=(Pipe("A", "J1", "Out", 100.0, 0.3, 0.013, 0.01),),
        outfalls=(Outfall("Out", 9.0),),
    )
    model, state, drivers = build_model(net, quality=False)
    assert float(drivers["T_head"]) != float(drivers["T_amb"])
    resolved = model._apply_closures(state, drivers)

    stack = _air_stack(model, "headspace")
    value = stack(resolved)

    graph = model.net
    invert = torch.tensor(
        [graph.graph.nodes[n].get("invert", 0.0) or 0.0 for n in graph.nodes], dtype=F64
    )
    ground = torch.tensor(
        [
            graph.graph.nodes[n].get("ground") or graph.graph.nodes[n].get("invert", 0.0) or 0.0
            for n in graph.nodes
        ],
        dtype=F64,
    )
    src, tgt = graph.endpoints("headspace")
    diameter = net.pipes[0].diameter
    z_path = 0.5 * (invert[src] + invert[tgt]) + diameter
    rho = resolved["rho_air_nodes"]
    expected = 9.80665 * (
        rho[..., src] * (ground[src] - z_path) - rho[..., tgt] * (ground[tgt] - z_path)
    )
    assert torch.allclose(value, expected)


# ------------------------------------------------------------------------- leak dtype


def test_the_leak_element_is_built_float64_not_the_default_dtype():
    """The leak's `PowerLaw` is built DIRECTLY (never through `Orifice`, which casts
    with `torch.get_default_dtype()` -- float32 in this repository -- regardless of its
    inputs' own dtype); both `C` and `n` must be float64."""
    model, _, _ = build_model(tree_steady())
    leak = next(el for el in model.kirchhoff["air"]._laws if el.kind == "leak")
    assert leak.C.dtype == torch.float64
    assert leak.n.dtype == torch.float64


# ------------------------------------------------------------------------------ forests


def _two_component_forest():
    return SewerNetwork(
        manholes=(Manhole("A", invert=10.0, inflow=0.05), Manhole("B", invert=8.0, inflow=0.03)),
        pipes=(
            Pipe("PA", "A", "OutA", 100.0, 0.30, 0.013, 0.01),
            Pipe("PB", "B", "OutB", 100.0, 0.30, 0.013, 0.01),
        ),
        outfalls=(Outfall("OutA", 5.0), Outfall("OutB", 3.0)),
    )


def test_a_two_component_forest_builds_and_steps_with_air_false():
    net = _two_component_forest()
    model, state, drivers = build_model(net, air=False, quality=False)
    resolved = model._apply_closures(state, drivers)
    assert resolved["sewer.q"].tolist() == pytest.approx([0.05, 0.03], abs=1e-15)


def test_a_two_component_forest_builds_and_steps_with_air_true():
    """`build_model(air=True)` accepts a network whose pipe subgraph is not a single tree
    with exactly one outfall pipe. A forest gets one outfall-to-
    ambient headspace edge PER outfall pipe instead, each borrowing its own pipe's length
    and diameter, with the head zeroed on both appended edges."""
    net = _two_component_forest()
    model, state, drivers = build_model(net, air=True, quality=True)
    assert model.net.edge_index("headspace").numel() == 4  # 2 pipes + 2 outfall edges
    new = model.step(state, drivers, 60.0)
    residuals = model.residuals(new, drivers)
    assert float(residuals["air"].abs().max()) < 1e-9


def test_two_manholes_draining_into_one_outfall_is_still_refused_by_name():
    """The forest generalisation must not silently accept two DIFFERENT manholes
    draining directly into the SAME outfall."""
    net = SewerNetwork(
        manholes=(Manhole("A", invert=10.0), Manhole("B", invert=9.0)),
        pipes=(
            Pipe("PA", "A", "Out", 100.0, 0.30, 0.013, 0.01),
            Pipe("PB", "B", "Out", 100.0, 0.30, 0.013, 0.01),
        ),
        outfalls=(Outfall("Out", 5.0),),
    )
    with pytest.raises(ValueError, match=r"more than one pipe.*draining"):
        build_model(net, air=True)


# ---------------------------------------------------------------------- ground levels


def test_a_ground_level_of_exactly_zero_is_not_dropped():
    """`_stack_for` must not use an `or`-chain (`node.get("ground") or
    node.get("invert", 0.0) or 0.0`), which treats an explicitly given `ground=0.0` as falsy and
    falls through to the invert instead. A manhole with `invert=-5.0, ground=0.0` must give the
    leak's own `z_path` (the manhole's ground, `_stack_for`'s `kind='leak'` branch) as exactly 0.0,
    not -5.0."""
    net = SewerNetwork(
        manholes=(Manhole("A", invert=-5.0, ground=0.0),),
        pipes=(Pipe("PA", "A", "Out", 100.0, 0.30, 0.013, 0.01),),
        outfalls=(Outfall("Out", -10.0),),
    )
    model, state, drivers = build_model(net, quality=False)
    leak_stack = _air_stack(model, "leak")
    src, _ = model.net.endpoints("leak")
    manhole_node = model.net.nodes.index("A")
    (pos,) = (src == manhole_node).nonzero().flatten().tolist()
    assert float(leak_stack.z_path[pos]) == 0.0


# ---------------------------------------------------------------- notes, initial state


def test_model_notes_reflects_the_closures_own_notes_dict():
    """`model.notes` is the SAME dict object as the hydraulics closure's own `notes`,
    not a one-time copy taken at build time, so a note the closure adds only once a step
    actually hits it (`capacity_floor`, added lazily on a dry pipe) shows up on
    `model.notes` too. `build_model`'s initial-storage query
    (`Model.initial_capacities`) already evaluates the closure once at construction, so on a
    network that is dry from the start the `capacity_floor` note can already be present
    before the first `model.step` call -- this test therefore checks the identity through the
    note surviving (and staying legible) across a step, not through its absence beforehand."""
    net = SewerNetwork(
        manholes=(Manhole("A", invert=5.0, inflow=0.0),),
        pipes=(Pipe("PA", "A", "Out", 100.0, 0.3, 0.013, 0.01),),
        outfalls=(Outfall("Out", 0.0),),
    )
    model, state, drivers = build_model(net, air=False, quality=True)
    model.step(state, drivers, 60.0)
    assert "capacity_floor" in model.notes
    assert "PA" in model.notes["capacity_floor"]


def test_one_step_with_a_lateral_bod_load_raises_only_j1():
    """`bod_in = 0.3` at J1 only. `LateralLoads`'s own contract puts the
    resulting source at EXACTLY J1's row and EXACTLY the BOD column (verified directly at
    the closure level in `test_quality.py`); this test verifies the FULL WIRING through
    `build_model` and one `model.step`.

    J1 is a HEADWATER manhole (no upstream inflow, only its own lateral source), so its own
    concentration after one implicit step of the water_quality transport layer is the
    closed form for that case: `x = source * dt / (V_wet + Q_out * dt)`
    (`source = inflow * bod_in`, `Q_out` = J1's own outgoing pipe discharge) -- NOT the
    first-order-in-dt sketch `inflow * bod_in * dt / V_wet`, which is the SAME
    formula only in the limit `Q_out * dt << V_wet`; here `Q_out * dt / V_wet = 0.414`, so
    that limit does not hold and the naive figure is measured 41% off. MEASURED: the
    transport-layer-only step (bypassing `SulfideGeneration`'s reaction, verified separately
    in `tests/apps/sewer/test_quality.py::test_sulfide_rate_against_the_closed_form`)
    matches the closed form above to rel 0.0 (bit-exact -- it is that layer's OWN
    scheme, not an approximation of it)."""
    model, state, drivers = build_model(tree_steady())
    n = model.net.n
    j1_node = int(model.manhole_idx[0])
    drivers = dict(drivers)
    bod_in = torch.zeros(n, dtype=F64)
    bod_in[j1_node] = 0.3
    drivers["bod_in"] = bod_in
    resolved = model._apply_closures(state, drivers)
    sources = resolved["water_quality.sources"]

    other_mask = torch.ones(n, dtype=torch.bool)
    other_mask[j1_node] = False
    assert torch.equal(sources[other_mask], torch.zeros_like(sources[other_mask]))
    assert float(sources[j1_node, 0]) == pytest.approx(0.05 * 0.3, rel=1e-12)
    assert float(sources[j1_node, 1]) == 0.0

    layer = model.transport["water_quality"]
    q = resolved["water_quality.q"]
    cap = resolved["water_quality.capacity"]
    new_x = layer.step(
        state["water_quality.x"],
        q,
        sources,
        drivers["water_quality.x_boundary"],
        60.0,
        capacity=cap,
    )
    v_wet = float(cap[0])
    q_out = float(q[int(model.out_pipe[0])])
    source = 0.05 * 0.3
    expected = source * 60.0 / (v_wet + q_out * 60.0)
    assert float(new_x[0, 0]) == pytest.approx(expected, rel=1e-12)


def test_initial_state_builds_sewer_h_and_a_storage_step_runs():
    """`initial_state(model)` must build `"sewer.H"` itself when `storage=True`, as
    `SewerHydraulics`'s own `KeyError` message already promises."""
    model, _, drivers = build_model(tree_steady(), storage=True, dt_storage=60.0)
    state = initial_state(model, drivers)
    assert "sewer.H" in state
    new = model.step(state, drivers, 60.0)
    assert torch.isfinite(new["sewer.H"]).all()


def test_routing_aliases_normalise_swmm_keywords():
    net = tree_steady()
    for swmm, physical in ROUTING_ALIASES.items():
        assert dataclasses.replace(net, routing=swmm).routing == physical


def test_unknown_routing_is_refused_by_name():
    with pytest.raises(ValueError, match="routing"):
        dataclasses.replace(tree_steady(), routing="muskingum").validate()


def test_dynamic_wave_allows_loops_and_flat_pipes():
    m = [Manhole("A", 1.0), Manhole("B", 1.0), Manhole("C", 0.9)]
    p = [
        Pipe("AB", "A", "B", 100.0, 0.3, 0.013, 1e-6),
        Pipe("AC", "A", "C", 100.0, 0.3, 0.013, 0.001),
        Pipe("BC", "B", "C", 100.0, 0.3, 0.013, 0.001),
        Pipe("CO", "C", "O", 100.0, 0.3, 0.013, 0.001),
    ]
    net = SewerNetwork(tuple(m), tuple(p), (Outfall("O", 0.8),), routing="dynamic_wave")
    net.validate()  # A has two outgoing pipes: allowed
    with pytest.raises(ValueError, match="outgoing"):
        dataclasses.replace(net, routing="kinematic_wave").validate()


def test_dynamic_wave_allows_a_component_without_an_outfall_but_the_tree_rules_do_not():
    """SWMM asks for one outfall in the network (flowrout.c:325), not one per component."""
    net = SewerNetwork(
        (Manhole("A", 1.0), Manhole("B", 1.0), Manhole("X", 1.0), Manhole("Y", 1.0)),
        (
            Pipe("AB", "A", "B", 100.0, 0.3, 0.013, 0.001),
            Pipe("BO", "B", "O", 100.0, 0.3, 0.013, 0.001),
            Pipe("XY", "X", "Y", 100.0, 0.3, 0.013, 0.001),
        ),
        (Outfall("O", 0.8),),
        routing="dynamic_wave",
    )
    net.validate()
    with pytest.raises(ValueError, match="manhole 'Y' has 0 outgoing"):
        dataclasses.replace(net, routing="kinematic_wave").validate()


def test_dynamic_wave_refuses_an_outfall_with_two_conduits():
    net = SewerNetwork(
        (Manhole("A", 1.0), Manhole("B", 1.0)),
        (
            Pipe("AO", "A", "O", 100.0, 0.3, 0.013, 0.001),
            Pipe("BO", "B", "O", 100.0, 0.3, 0.013, 0.001),
        ),
        (Outfall("O", 0.8),),
        routing="dynamic_wave",
    )
    with pytest.raises(ValueError, match="outfall 'O'"):
        net.validate()


def test_fixed_outfall_needs_a_stage():
    with pytest.raises(ValueError, match="stage"):
        dataclasses.replace(
            tree_steady(), outfalls=(Outfall("Outfall", 8.0, kind="fixed"),), routing="dynamic_wave"
        ).validate()


@pytest.mark.parametrize(
    "tide,match",
    [
        (None, "tide"),
        ((), "tide"),
        (((0.0, 8.1), (0.0, 8.2)), "increasing"),
        (((0.0, 8.1), (6.0, float("nan"))), "finite"),
    ],
)
def test_tidal_outfall_needs_a_valid_tide_curve(tide, match):
    net = dataclasses.replace(
        tree_steady(),
        routing="dynamic_wave",
        outfalls=(Outfall("Outfall", 8.0, kind="tidal", tide=tide),),
    )
    with pytest.raises(ValueError, match=f"Outfall.*{match}"):
        net.validate()


def test_tidal_and_timeseries_outfalls_validate():
    for outfall in (
        Outfall("Outfall", 8.0, kind="tidal", tide=((0.0, 8.1), (12.0, 8.4))),
        Outfall("Outfall", 8.0, kind="timeseries", series="Tide1"),
    ):
        dataclasses.replace(tree_steady(), routing="dynamic_wave", outfalls=(outfall,)).validate()


def test_unknown_outfall_kind_and_negative_offset_are_refused_by_name():
    net = tree_steady()
    with pytest.raises(ValueError, match="kind"):
        dataclasses.replace(net, outfalls=(Outfall("Outfall", 8.0, kind="bogus"),)).validate()
    bad = (dataclasses.replace(net.pipes[0], inlet_offset=-0.1), *net.pipes[1:])
    with pytest.raises(ValueError, match="C1.*offset"):
        dataclasses.replace(net, pipes=bad).validate()


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"routing_step": 0.0}, "routing_step"),
        ({"inertial_damping": "most"}, "inertial_damping"),
        ({"normal_flow_limited": "x"}, "normal_flow_limited"),
        ({"surcharge_method": "preissmann"}, "surcharge_method"),
        ({"min_surface_area": -1.0}, "min_surface_area"),
    ],
)
def test_dynamic_wave_options_are_validated(kwargs, match):
    with pytest.raises(ValueError, match=match):
        DynamicWaveOptions(**kwargs).validate()


# ----------------------------------------------------- species by name (kinematic wave)


def _quality_step(species, concentrations, steps=3):
    """`tree_steady()` with a quality layer of `species` started at `concentrations`
    ({name: kg/m3}), stepped `steps` times; returns the model and the final state."""
    model, state, drivers = build_model(tree_steady(), species=species)
    x = state["water_quality.x"].clone()
    for i, name in enumerate(species):
        if x.dim() == 1:  # a single species has no species axis
            x[:] = concentrations[name]
        else:
            x[..., i] = concentrations[name]
    state = dict(state, **{"water_quality.x": x})
    for _ in range(steps):
        state = model.step(state, drivers, 60.0)
    return model, state


def test_species_order_does_not_change_the_chemistry():
    start = {"bod": 0.2, "sulfide": 0.001}
    _, a = _quality_step(("bod", "sulfide"), start)
    _, b = _quality_step(("sulfide", "bod"), start)
    xa, xb = a["water_quality.x"], b["water_quality.x"]
    torch.testing.assert_close(xa[..., 0], xb[..., 1], rtol=1e-12, atol=0.0)
    torch.testing.assert_close(xa[..., 1], xb[..., 0], rtol=1e-12, atol=0.0)
    torch.testing.assert_close(a["air_quality.x"], b["air_quality.x"], rtol=1e-12, atol=0.0)
    assert float(xa[..., 1].max()) != 0.001  # the chemistry did act


def test_passive_tracers_get_no_reactions_and_the_chemistry_follows_the_names():
    model, state = _quality_step(("tracer", "other"), {"tracer": 0.3, "other": 0.1})
    assert len(model.reactions) == 0
    assert "air_quality" not in model.transport  # no sulfide: nothing to exchange
    # passive: each tracer evolves as it would alone (pure transport, no decay/generation)
    x = state["water_quality.x"]
    _, alone = _quality_step(("tracer",), {"tracer": 0.3})
    torch.testing.assert_close(x[..., 0], alone["water_quality.x"], rtol=1e-12, atol=0.0)
    _, flipped = _quality_step(("other", "tracer"), {"tracer": 0.3, "other": 0.1})
    torch.testing.assert_close(x, flipped["water_quality.x"].flip(-1), rtol=1e-12, atol=0.0)
    # a tracer riding with bod is not decayed or generated; bod alone decays
    _, ref = _quality_step(("bod", "sulfide"), {"bod": 0.2, "sulfide": 0.0})
    _, mixed = _quality_step(("tracer", "bod"), {"tracer": 0.3, "bod": 0.2})
    torch.testing.assert_close(
        mixed["water_quality.x"][..., 1], ref["water_quality.x"][..., 0], rtol=1e-12, atol=0.0
    )
    torch.testing.assert_close(
        mixed["water_quality.x"][..., 0], alone["water_quality.x"], rtol=1e-12, atol=0.0
    )


@pytest.mark.parametrize("air", [False, True])
def test_every_partial_species_selection_steps_with_its_own_chemistry(air):
    """Each documented selection steps, and each species evolves as in the full
    ``("bod", "sulfide", "tracer")`` run: a one-species layer holds its state with no
    species axis, which `SulfideGeneration` reads through `noodl.layout` (BOD alone raised
    in `expand` here), BOD decays, sulfide is generated only beside BOD, and a tracer is
    conservative."""
    start = {"bod": 0.2, "sulfide": 0.001, "tracer": 0.2}

    def run(species):
        model, state, drivers = build_model(tree_steady(), air=air, species=species)
        x = state["water_quality.x"].clone()
        for i, name in enumerate(species):
            if x.dim() == 1:
                x[:] = start[name]
            else:
                x[..., i] = start[name]
        state = dict(state, **{"water_quality.x": x})
        for _ in range(3):
            state = model.step(state, drivers, 60.0)
        x = state["water_quality.x"]
        return {name: (x if x.dim() == 1 else x[..., i]) for i, name in enumerate(species)}

    full = run(("bod", "sulfide", "tracer"))
    assert float(full["bod"].sum()) < float(full["tracer"].sum())  # BOD decays
    assert float(full["sulfide"].max()) != 0.001  # sulfide generated
    for species in [
        ("bod",),
        ("tracer",),
        ("bod", "tracer"),
        ("bod", "sulfide"),
        ("sulfide", "bod"),
    ]:
        got = run(species)
        assert set(got) == set(species)
        for name, x in got.items():
            assert x.shape == full[name].shape
            torch.testing.assert_close(x, full[name], rtol=1e-12, atol=0.0)


def test_sulfide_without_bod_and_duplicate_species_are_refused_by_name():
    with pytest.raises(ValueError, match="'sulfide' needs 'bod'"):
        build_model(tree_steady(), species=("sulfide", "tracer"))
    with pytest.raises(ValueError, match="distinct"):
        build_model(tree_steady(), species=("bod", "bod"))


def test_initial_state_defaults_drivers_from_driver_template():
    for kw in ({}, {"storage": True}):
        model, _, drivers = build_model(tree_steady(), **kw)
        from_template = initial_state(model)
        from_explicit = initial_state(model, drivers)
        assert set(from_template) == set(from_explicit)
        for key in from_explicit:
            assert torch.equal(from_template[key], from_explicit[key])

    model, _, _ = build_model(tree_steady())
    del model.driver_template
    with pytest.raises(ValueError, match="drivers are required"):
        initial_state(model)
