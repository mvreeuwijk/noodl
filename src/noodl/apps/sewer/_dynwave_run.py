"""Model assembly, stepping, and simulation loop for `noodl.apps.sewer.dynwave`.

Private submodule of `noodl.apps.sewer.dynwave`; public symbols are re-exported there.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import torch

from noodl import layout
from noodl.apps.sewer._dynwave_laws import (
    _AREA_SI,
    _BED_FLOOR_MARGIN,
    _JUNCTION_SCHEME,
    DEFAULT_MIN_SURFACE_AREA_FT2,
    DENSE_SOLVE_MAX_JUNCTIONS,
    F64,
    FLOW_TOL_FLOOR,
    HEAD_SOLVE_NEWTON,
    K_BED,
    MIN_TIME_STEP,
    SOLVE_ATOL,
    STRUCTURE_KINDS,
    Drivers,
    DynamicWaveConduit,
    DynamicWaveOptions,
    JunctionStorage,
    OverflowLoss,
    State,
    StructureLink,
    Tensor,
)
from noodl.apps.sewer.air import (
    F_AIR_DEFAULT,
    F_I_DEFAULT,
    add_air_edges,
    air_heads,
    air_layer,
    check_air_topology,
)
from noodl.apps.sewer.controls import start_serial
from noodl.apps.sewer.dynwave_terms import FUDGE
from noodl.apps.sewer.linkcontrol import LinkControl
from noodl.apps.sewer.losses import (
    EVAP_DRIVER,
    HYDCON_DRIVER,
    STORAGE_DRIVER,
    ClimateClock,
)
from noodl.apps.sewer.quality import H2STransfer, LateralLoads, SulfideGeneration
from noodl.apps.sewer.runoff import RunoffModel
from noodl.apps.sewer.xsect_tables import LCF, QCF
from noodl.layers.kirchhoff import KirchhoffLayer
from noodl.layers.transport import TransportLayer, active_interior
from noodl.model import Model
from noodl.refs import _clone_drivers
from noodl.topology import Network

if TYPE_CHECKING:
    from noodl.apps.sewer.dynwave import DynamicWaveHydraulics
    from noodl.apps.sewer.network import SewerNetwork


def control_start(controls) -> float:
    """SWMM's ``StartDate`` (link.c:526): the DateTime (days) of the midnight of the day a run
    starts, which a link's time since last set counts from until its first change."""
    return float(int(start_serial(controls.start)))


def iterate_tolerances(
    options: DynamicWaveOptions,
    *,
    iterate_tol: float | None = None,
    iterate_max: int | None = None,
    iterate_flow_tol: float | None = None,
) -> dict:
    """The iteration controls `build_dynamic_wave_model` builds with: ``{"iterate_tol",
    "iterate_flow_tol", "iterate_max", "on_limit"}``. Each argument given is used as is;
    each left ``None`` follows the file (`options`) as SWMM does:

    - `iterate_tol` (m) is SWMM's ``HeadTol`` (`DynamicWaveOptions.head_tol`: HEAD_TOLERANCE,
      or 0.005 ft). SWMM's trial test is the depth change of every node between trials
      (`dynwave.c::findNodeDepths`, ``|yNew - yOld| > HeadTol``); noodl's is the head
      change between passes, the same test.
    - `iterate_flow_tol` (m3/s): SWMM judges the heads alone, but on noodl's normal-flow
      slope switch the heads can stop moving while the flows the closure reads still do
      (`build_dynamic_wave_model`), so noodl judges the flows too, to the flow residual that
      matches the head tolerance at the smallest junction: a flow residual ``dQ`` changes a
      junction's next depth by ``dt dQ / (2 A_s)`` (SWMM's trapezoid, dynwave.c:694-711),
      so ``dQ = 2 A_min iterate_tol / dt`` moves the head by `iterate_tol` at the
      surface-area floor A_min (MIN_SURFAREA, dynwave.c:186-187), the largest move any
      junction makes for it, ``dt`` the routing step (the longest). It is floored at
      `FLOW_TOL_FLOOR`.
    - `iterate_max` is SWMM's ``MaxTrials`` (`DynamicWaveOptions.trials`: MAX_TRIALS, or 8;
      at least 2, `Model`'s minimum). Then ``"on_limit"`` is ``"accept"``: as SWMM, a step
      that uses up its trials is taken with its last pass and counted as not converging
      (`dynwave.c::dynwave_execute`, ``NonConvergeCount``; `simulate_dynamic_wave`'s
      ``"converged"``), not refused. An explicit `iterate_max` keeps ``"raise"``, `Model`'s default.
    """
    tol = options.head_tol if iterate_tol is None else float(iterate_tol)
    if iterate_flow_tol is None:
        min_area = (
            DEFAULT_MIN_SURFACE_AREA_FT2 * _AREA_SI
            if options.min_surface_area is None
            else options.min_surface_area
        )
        iterate_flow_tol = max(FLOW_TOL_FLOOR, 2.0 * min_area * tol / options.routing_step)
    return {
        "iterate_tol": tol,
        "iterate_flow_tol": float(iterate_flow_tol),
        "iterate_max": max(2, options.trials) if iterate_max is None else int(iterate_max),
        "on_limit": "accept" if iterate_max is None else "raise",
    }


def build_dynamic_wave_model(
    net: SewerNetwork,
    *,
    iterate_tol: float | None = None,
    iterate_max: int | None = None,
    relaxation: float = 0.5,
    acceleration: str | None = "anderson",
    memory: int = 5,
    iterate_flow_tol: float | None = None,
    outfall_stage: Mapping | None = None,
    quality: bool = False,
    species: tuple[str, ...] = ("bod", "sulfide"),
    scheme: str = "backward_euler",
    air: bool = False,
    f_air: float = F_AIR_DEFAULT,
    f_i: float = F_I_DEFAULT,
    c_s: float = 1.0,
    leak_area: float = 8e-4,
    leak_cd: float = 0.6,
    fans: tuple = (),
) -> tuple[Model, State, Drivers]:
    """Assemble a dynamic-wave sewer and return ``(model, state, drivers)``.

    One `KirchhoffLayer` ``"water"`` (quantity ``"head"``, m; flows m3/s) over the pipes,
    with the outfalls as its boundary and a `JunctionStorage` at every junction, and the
    `DynamicWaveHydraulics` closure; ``coupling="iterate"`` converges on the junction heads
    to `iterate_tol` (m) and the conduit flows to `iterate_flow_tol` (m3/s) within
    `iterate_max` passes, by default the file's own HEAD_TOLERANCE and MAX_TRIALS and the
    flow tolerance matching them (`iterate_tolerances`; as SWMM, a step that uses up the
    file's trials is then accepted and reported, not refused). The passes are Anderson-accelerated
    over the last `memory` of them by default (``acceleration="anderson"``, `Model`'s
    `iterate_acceleration`), with `relaxation` the damping of the steps it falls back to;
    ``acceleration=None`` is plain relaxation, which reaches the same fixed point in two to
    three times the passes. `outfall_stage` gives each TIMESERIES outfall its stage
    elevation: ``{outfall name: stage (m) or a function of the elapsed time t (s) returning
    it}``, refused for any outfall that is not a TIMESERIES one (a TIDAL outfall reads its
    tide curve); a TIMESERIES outfall read from a SWMM file defaults to the file's series
    (`Outfall.stage_series`, held at its ends as SWMM does) and this overrides it, and one
    built by hand needs it (`DynamicWaveHydraulics.outfall_stage`); it sets the initial heads (at
    t = 0) and is the default of `simulate_dynamic_wave`'s own `outfall_stage`.
    `iterate_flow_tol` (m3/s) is the tolerance on the conduit
    flows' own fixed-point residual, judged alongside the heads (`Model`'s
    `iterate_flow_tol`); the heads are never judged alone. On the normal-flow slope switch
    (`DynamicWaveConduit`) the heads
    bound the flow residual only through the wall slope S over the junction's grounding,
    so a heads-only test can stop a pass short of the fixed point (an example residual:
    docs/project/design/sewer.md#wall-slope-k_switch). The state is
    SWMM's initial state (`DynamicWaveHydraulics.initial_state`: cold and dry, or its
    InitDepth and InitFlow). Attached to the model: `junction_idx`, `junction_invert` (m),
    `outfall_link_idx` (each outfall's link's ``"water.q"`` column), `outfall_stage` (the
    TIMESERIES outfalls' stage functions), `dynamic_wave` (the
    closure), `routing_step` (s), `pipe_names`,
    `link_names` (every ``"water.q"`` column: the pipes, then the orifices, weirs and
    outlets, each a `StructureLink` edge of its own kind), `pipe_columns`, `notes`,
    `input_specs`, `driver_template`.

    ``quality=True`` adds the `TransportLayer` ``"water_quality"`` of `species` (`_quality_parts`;
    `scheme` is its time scheme), judged by the iteration alongside the heads, and attaches
    `manhole_idx` (the junctions' node indices) and, with sulfide, `out_pipe` (each junction's
    outgoing conduit).

    ``air=True`` adds the headspace air of the kinematic path on the solved conduits (docs:
    "Headspace air on the dynamic wave"): the ``"air"`` layer (`f_air`, `f_i`,
    `c_s`, `leak_area` (m2), `leak_cd`, `fans` as in `build_model`) reading the conduits'
    headspace drivers from their link depth, and, with quality and sulfide, the
    ``"air_quality"`` layer of H2S and the two-film transfer `H2STransfer`. It needs a
    dendritic network: a loop, a junction with several outgoing conduits or none (an adverse
    conduit, a junction drained by a regulator) is refused by name
    (`air.check_air_topology`).
    """
    net.validate()
    if net.routing != "dynamic_wave":
        raise ValueError(
            f"build_dynamic_wave_model: network routing is {net.routing!r}, not 'dynamic_wave'"
        )
    if net.geometry != "tabulated":
        raise ValueError(
            f"build_dynamic_wave_model: network geometry is {net.geometry!r}; dynamic wave "
            f"always routes on SWMM's tabulated circle (xsect_tables.py), so build the "
            f"network with geometry='tabulated' (read_swmm_inp's default)"
        )
    controls = iterate_tolerances(
        net.dynamic_wave,
        iterate_tol=iterate_tol,
        iterate_max=iterate_max,
        iterate_flow_tol=iterate_flow_tol,
    )
    iterate_tol, iterate_max = controls["iterate_tol"], controls["iterate_max"]
    iterate_flow_tol = controls["iterate_flow_tol"]
    if air:
        check_air_topology(net)
    if air or quality:
        shaped = [p.name for p in net.pipes if p.xsect is not None and p.xsect.kind != "CIRCULAR"]
        if shaped:
            raise ValueError(
                f"build_dynamic_wave_model: conduit(s) {shaped} have a non-circular cross "
                f"section; the water quality and headspace air models are circular-pipe "
                f"geometry (the sulfide and two-film correlations, the headspace law) and "
                f"are refused for them (build with air=False, quality=False)"
            )
    graph = Network(dtype=F64)
    for manhole in net.manholes:
        graph.add_node(manhole.name, invert=manhole.invert, ground=manhole.ground)
    for outfall in net.outfalls:
        graph.add_node(outfall.name, invert=outfall.invert)
    if air:
        graph.add_node("ambient")
    for pipe in net.pipes:
        graph.add_edge(pipe.u, pipe.v, kind="pipe", name=pipe.name)
    # the regulators after the pipes, kind by kind: the layer's column order
    for kind in STRUCTURE_KINDS:
        for device in net.structures[kind]:
            graph.add_edge(device.u, device.v, kind=kind, name=device.name)
    plan = add_air_edges(graph, net, fans) if air else None
    boundary = [o.name for o in net.outfalls]
    sulfide_air = air and quality and "sulfide" in species
    from noodl.apps.sewer.dynwave import DynamicWaveHydraulics

    closure = DynamicWaveHydraulics(
        graph, net, quality_layer="water_quality" if quality else None, air=air
    )
    if quality and closure._storage_inputs is not None:
        raise ValueError(
            "build_dynamic_wave_model: the network has storage units that evaporate or "
            "exfiltrate; water quality with those losses is not modelled (SWMM's choice of "
            "what mass they take is not reproduced) -- build with quality=False. Conduit "
            "seepage and evaporation are modelled: seepage takes its mass, evaporation "
            "concentrates"
        )
    junction_idx = closure.junction_idx
    junction_invert = closure.node_invert[junction_idx]

    def laws():
        return [DynamicWaveConduit(), *(StructureLink(k) for k in closure.structures)]

    layer = KirchhoffLayer(
        graph,
        "water",
        laws(),
        boundary=boundary,
        storage=[closure.storage],
        scheme=_JUNCTION_SCHEME,
        quantity="head",
        unit="m",
        flow_unit="m3/s",
        linear_solver="direct" if len(net.manholes) <= DENSE_SOLVE_MAX_JUNCTIONS else "auto",
        newton_defaults=HEAD_SOLVE_NEWTON,
    )
    if layer.bound.tolist() != closure.outfall_idx.tolist():
        raise ValueError(
            "build_dynamic_wave_model: the layer's boundary order differs from "
            "the outfall order the closure writes 'water.phi_boundary' in"
        )
    layers: dict = {"water": layer}
    closures: list = [closure]
    tolerances = {"water": iterate_tol}
    parts: dict = {"reactions": [], "drivers": {}, "specs": {}}
    if quality:
        parts = _quality_parts(net, graph, closure, tuple(species), scheme)
        layers["water_quality"] = parts["layer"]
        closures.append(parts["loads"])
        tolerances["water_quality"] = QUALITY_ITERATE_TOL
    if air:
        layers["air"] = air_layer(
            graph,
            net,
            plan,
            f_air=f_air,
            f_i=f_i,
            c_s=c_s,
            leak_area=leak_area,
            leak_cd=leak_cd,
            fans=fans,
        )
        closures.append(air_heads(layers["air"], graph, net, plan, f_i=f_i, c_s=c_s))
        air_parts = _air_parts(graph, closure, scheme, fans, sulfide=sulfide_air)
        parts["drivers"].update(air_parts["drivers"])
        parts["specs"].update(air_parts["specs"])
        if "layer" in air_parts:
            layers["air_quality"] = air_parts["layer"]
            tolerances["air_quality"] = QUALITY_ITERATE_TOL
            closures.append(
                H2STransfer(
                    graph.n,
                    closure.junction_idx,
                    sulfide=layout.species_columns(species, ["sulfide"], where="build_model")[0],
                    out_pipe=parts["out_pipe"],
                )
            )
    # "before_transport": SWMM reacts a conduit's step-start concentration, then mixes it
    # with the inflow (qualrout.c:337-341), as the kinematic path does
    model = Model(
        graph,
        layers,
        closures=closures,
        reactions=parts["reactions"],
        coupling="iterate",
        reaction_order="before_transport",
        iterate_tol=tolerances,
        iterate_max=iterate_max,
        iterate_relaxation=relaxation,
        iterate_acceleration=acceleration,
        iterate_memory=memory,
        iterate_flow_tol={"water": iterate_flow_tol},
        iterate_on_limit=controls["on_limit"],
    )
    inflow = torch.zeros(graph.n, dtype=F64)
    inflow[junction_idx] = torch.tensor([m.inflow for m in net.manholes], dtype=F64)
    # a TIMESERIES outfall's file series is its stage unless `outfall_stage` overrides it
    stage_functions = closure.check_outfall_stage(
        {
            **{
                o.name: o.stage_series.held
                for o in net.outfalls
                if o.kind == "timeseries" and o.stage_series is not None
            },
            **({} if outfall_stage is None else outfall_stage),
        }
    )
    initial = {"inflow": inflow}
    if bool(closure.outfall_staged.any()):
        initial["outfall_stage"] = closure.outfall_stage(0.0, stage_functions)
    state = closure.initial_state(initial)
    drivers: Drivers = {
        "inflow": inflow,
        "water.phi_boundary": state["water.phi"][closure.outfall_idx].clone(),
    }
    if "outfall_stage" in initial:
        drivers["outfall_stage"] = initial["outfall_stage"]
    if closure.has_wet_losses:
        # the climate at the start of the run; `simulate_dynamic_wave` sets it each step
        start = ClimateClock(
            None
            if closure.climate is None
            else dataclasses.replace(closure.climate, subcatchments=(), gages=())
        )
        first = start.at(0.0, 0.0)
        drivers[EVAP_DRIVER] = torch.tensor(first.evap * LCF, dtype=F64)
        drivers[HYDCON_DRIVER] = torch.tensor(first.hydcon, dtype=F64)
        if closure.storage_losses is not None:
            drivers[STORAGE_DRIVER] = torch.zeros(len(net.manholes), dtype=F64)
    drivers.update(parts["drivers"])
    if air:
        state.update(air_state(model))
    if quality:
        state.update(quality_state(model, state, drivers))
    closure.notes["routing"] = (
        f"dynamic wave (SWMM 5.2.4 fixed point): heads converged to {iterate_tol} m"
        + f" and flows to {iterate_flow_tol} m3/s"
        + f" within {iterate_max} passes"
        + ("" if acceleration is None else f" ({acceleration}-accelerated)")
        + (
            "; a step that uses them up is accepted, as SWMM does"
            if controls["on_limit"] == "accept"
            else ""
        )
    )
    model.notes = closure.notes
    model.junction_idx = junction_idx
    model.junction_invert = junction_invert
    model.outfall_link_idx = closure.outfall_link
    model.dynamic_wave = closure
    model.outfall_stage = stage_functions
    model.routing_step = float(net.dynamic_wave.routing_step)
    model.pipe_names = list(closure.pipe_names)
    model.link_names = list(closure.link_names)
    model.pipe_columns = PIPE_COLUMNS
    model.input_specs = {
        "inflow": dict(description="lateral inflow at each manhole", unit="m3/s", over="nodes"),
    }
    model.input_specs.update(parts["specs"])
    if closure.has_wet_losses:
        model.input_specs.update(
            {
                EVAP_DRIVER: dict(
                    description="potential evaporation rate (SWMM's Evap.rate; "
                    "simulate_dynamic_wave sets it each step from the "
                    "file's climate)",
                    unit="m/s",
                    over="scalar",
                ),
                HYDCON_DRIVER: dict(
                    description="monthly conductivity adjustment (SWMM's "
                    "Adjust.hydconFactor) of conduit seepage and "
                    "storage exfiltration",
                    unit="-",
                    over="scalar",
                ),
            }
        )
        if closure.storage_losses is not None:
            model.input_specs[STORAGE_DRIVER] = dict(
                description="evaporation plus exfiltration lost from each storage unit over the "
                "step (DynamicWaveHydraulics.storage_loss)",
                unit="m3/s",
                over="junctions",
            )
    if quality or air:
        model.manhole_idx = junction_idx
    if quality:
        if "out_pipe" in parts:
            model.out_pipe = parts["out_pipe"]
    if "outfall_stage" in drivers:
        model.input_specs["outfall_stage"] = dict(
            description="stage elevation of each outfall (TIDAL and TIMESERIES outfalls "
            "read it; simulate_dynamic_wave sets it each step from the tide "
            "curve or the outfall_stage functions)",
            unit="m",
            over=list(closure.outfall_names),
        )
    model.driver_template = _clone_drivers(drivers)
    model.inflow_schedule = net.inflows
    return model, state, drivers


#: The per-pipe reporting columns of `report.pipe_table` for a dynamic-wave model (all the
#: ones the closure publishes, as on the kinematic path).
PIPE_COLUMNS = ("q", "h", "v", "R_h", "d_m", "T", "A_air", "D_h", "V_wet", "V_air")

#: The quality layer's iteration tolerance (kg/m3), judged alongside the heads.
#: Its concentrations follow the flows of the pass, so it binds only where the heads have
#: converged and the concentrations they carry have not. It is ABSOLUTE: 1e-12 kg/m3 is
#: 1e-9 mg/L, about 1e-11 relative at typical BOD (0.1-0.3 kg/m3) but only ~1e-3 relative
#: for a species at 1 ug/L (1e-9 kg/m3); scale such a species' units up to resolve it.
QUALITY_ITERATE_TOL = 1e-12


def _quality_parts(
    net: SewerNetwork,
    graph: Network,
    closure: DynamicWaveHydraulics,
    species: tuple[str, ...],
    scheme: str,
) -> dict:
    """The quality pieces of a dynamic-wave model: the layer, the lateral-load
    closure, the reactions, their drivers and input specs.

    ``"water_quality"`` is a `TransportLayer` over the junctions (the outfalls its boundary)
    on every edge kind of the head layer, so its flows are the solved ``"water.q"``
    (`Model.flow_layer_of`), upwind by their sign; an orifice, weir or outlet carries water
    between junctions with no volume of its own (SWMM gives a non-conduit link its upstream
    node's quality, qualrout.c:282-288). The closure writes its capacity, each junction's
    transport control volume (`DynamicWaveHydraulics`, "Quality"), and `OverflowLoss` takes
    a flooded junction's overflow out of it. Each species ``s`` gets the lateral load
    ``inflow * <s>_in`` (`LateralLoads`, driver ``"<s>_in"``, kg/m3). ``"bod"`` decays and
    ``"sulfide"`` is generated (`SulfideGeneration`); any other species is conservative.
    Sulfide needs ``"bod"`` and each junction's unique outgoing conduit (its hydraulic radius,
    speed and mean depth), and is refused by name at the junctions with none or several (a
    loop, an adverse conduit, a junction drained by a regulator)."""
    if not species or len(set(species)) != len(species):
        raise ValueError(f"build_model: species must be distinct names, got {species!r}")
    if "sulfide" in species and "bod" not in species:
        raise ValueError(
            f"build_model: species 'sulfide' needs 'bod' (Pomeroy-Parkhurst generation reads "
            f"the BOD), got {species!r}"
        )
    junctions = list(closure.junction_names)
    k = len(species)
    closure.quality_species = k
    closure.quality_scheme = scheme
    layer = TransportLayer(
        graph,
        "water_quality",
        capacity=torch.ones(len(junctions), dtype=F64),
        flow_kind=closure.edge_kinds,
        boundary=list(closure.outfall_names),
        n_species=k,
        scheme=scheme,
        quantity="concentration",
        unit="kg/m3",
        species_names=species,
        source_unit="kg/s",
        capacity_unit="m3",
        flow_unit="m3/s",
    )
    ordered = [graph.nodes[i] for i in layer.interior_idx.tolist()]
    if ordered != junctions:
        raise ValueError(
            f"build_model: the water_quality layer's active interior came out as {ordered}, "
            f"not the junction order {junctions}; the capacity is written in junction order"
        )
    n_out = len(closure.outfall_names)
    drivers: Drivers = {
        "water_quality.x_boundary": torch.zeros((n_out,) if k == 1 else (n_out, k), dtype=F64),
        **{f"{name}_in": torch.zeros(graph.n, dtype=F64) for name in species},
    }
    specs = {
        f"{name}_in": dict(
            description=f"{name} concentration of the lateral inflow", unit="kg/m3", over="nodes"
        )
        for name in species
    }
    parts: dict = {
        "layer": layer,
        "reactions": [("water_quality", OverflowLoss(k))],
        "drivers": drivers,
        "specs": specs,
        "loads": LateralLoads(
            graph.n, columns={i: f"{name}_in" for i, name in enumerate(species)}, n_species=k
        ),
    }
    if "bod" not in species:
        return parts
    sulfide = (
        layout.species_columns(species, ["sulfide"], where="build_model")[0]
        if "sulfide" in species
        else None
    )
    out_pipe = None
    if sulfide is not None:
        outgoing: dict[str, list[int]] = {name: [] for name in junctions}
        for i, pipe in enumerate(net.pipes):
            if pipe.u in outgoing:
                outgoing[pipe.u].append(i)
        bad = [name for name in junctions if len(outgoing[name]) != 1]
        if bad:
            raise ValueError(
                f"build_model: sulfide generation reads each junction's outgoing conduit, "
                f"and junction(s) {bad} have none or several (a loop, an adverse conduit or "
                f"a regulator); build quality without 'sulfide', e.g. species=('bod',)"
            )
        out_pipe = torch.tensor([outgoing[name][0] for name in junctions], dtype=torch.long)
        drivers["sewer.q_slope"] = torch.tensor(
            [net.pipes[i].slope for i in out_pipe.tolist()], dtype=F64
        )
        specs["sewer.q_slope"] = dict(
            description="slope of each junction's outgoing conduit",
            unit="m/m",
            over=junctions,
            ordering="junction order",
        )
        parts["out_pipe"] = out_pipe
    drivers["T_water"] = torch.tensor(18.0, dtype=F64)
    specs["T_water"] = dict(description="wastewater temperature", unit="degC")
    parts["reactions"].insert(
        0,
        (
            "water_quality",
            SulfideGeneration(
                bod=layout.species_columns(species, ["bod"], where="build_model")[0],
                sulfide=sulfide,
                out_pipe=out_pipe,
                manhole_idx=closure.junction_idx,
                n_nodes=graph.n,
                n_species=k,
            ),
        ),
    )
    return parts


def _air_parts(
    graph: Network, closure: DynamicWaveHydraulics, scheme: str, fans: tuple, *, sulfide: bool
) -> dict:
    """The air pieces of a dynamic-wave model, as the kinematic builder's: the
    drivers (``"air.phi_boundary"``, the temperatures ``"T_head"`` and ``"T_amb"`` (K) and,
    with `sulfide`, the pH ``"pH"`` and the ``"air_quality.x_boundary"`` of H2S), their input
    specs and, with `sulfide`, the ``"air_quality"`` layer. The air layer carries H2S only, so
    it is built where the water carries sulfide (`H2STransfer` couples them)."""
    drivers: Drivers = {
        "air.phi_boundary": torch.zeros(1, dtype=F64),
        "T_head": torch.tensor(293.15, dtype=F64),
        "T_amb": torch.tensor(283.15, dtype=F64),
    }
    specs = {
        "T_head": dict(description="headspace air temperature", unit="K"),
        "T_amb": dict(description="ambient air temperature", unit="K"),
    }
    parts: dict = {"drivers": drivers, "specs": specs}
    if not sulfide:
        return parts
    junctions = list(closure.junction_names)
    kinds = ("headspace", "leak", "fan") if fans else ("headspace", "leak")
    boundary = ["ambient"] + list(closure.outfall_names)
    interior, _ = active_interior(graph, kinds, boundary)
    layer = TransportLayer(
        graph,
        "air_quality",
        capacity=torch.ones(interior.numel(), dtype=F64),
        flow_kind=kinds,
        boundary=boundary,
        n_species=1,
        scheme=scheme,
        quantity="concentration",
        unit="kg/m3",
        species_names=("h2s",),
        source_unit="kg/s",
        capacity_unit="m3",
        flow_unit="m3/s",
    )
    ordered = [graph.nodes[i] for i in layer.interior_idx.tolist()]
    if ordered != junctions:
        raise ValueError(
            f"build_model: the air_quality layer's active interior came out as {ordered}, "
            f"not the junction order {junctions}; H2STransfer reads 'air_quality.x' as a "
            f"per-junction array"
        )
    drivers["air_quality.x_boundary"] = torch.zeros(len(boundary), dtype=F64)
    drivers["pH"] = torch.tensor(7.0, dtype=F64)
    specs["pH"] = dict(description="wastewater pH", unit="-")
    parts["layer"] = layer
    return parts


def air_state(model: Model) -> State:
    """The air layer's initial state: zero pressures and flows (the quiescent headspace)."""
    layer = model.kirchhoff["air"]
    return {
        "air.phi": torch.zeros(model.net.n, dtype=F64),
        "air.q": torch.zeros(len(layer.cols), dtype=F64),
    }


def quality_state(model: Model, state: State, drivers: Drivers) -> State:
    """The transport layers' initial state at the hydraulic `state`: clean water and clean
    air (``"<layer>.x"`` zero, SWMM's default initial concentration) and the capacities at
    `state` (`Model.initial_capacities`), which the amount form of the first step needs."""
    out = {}
    for name, layer in model.transport.items():
        shape = (layer.n_i,) if layer.n_species == 1 else (layer.n_i, layer.n_species)
        out[f"{name}.x"] = torch.zeros(shape, dtype=F64)
    out.update(model.initial_capacities(dict(state, **out), drivers))
    return out


def solve_atol(model: Model, dt: float | None = None) -> float:
    """The head solve's default absolute tolerance (m3/s) for steps of `dt` s (default: the
    routing step): `SOLVE_ATOL`, raised to 4x the round-off floor of a junction on its stiff
    bed where that is larger. There the Jacobian slope is ``(2/dt)(A_s + K_BED A_bed)``,
    S ~ (2/dt) K_BED A_bed, and Newton cannot move the head by less than half an ulp,
    ``<= eps |H| / 2``, so the residual cannot go below about ``S eps |H| / 2`` -- 6e-10 m3/s
    on a 12 m invert at SWMM's default 12.566 ft2 floor and a 5 s step, giving an atol of
    2.5e-9 m3/s. A wet junction's head is then solved to within ``atol dt / (2 A_s)`` m, at
    most 5e-9 m in that case."""
    dt = model.routing_step if dt is None else float(dt)
    storage = next(st for st in model.layers["water"].storage if isinstance(st, JunctionStorage))
    slope = 2.0 * storage.bed_area * (1.0 + K_BED) / dt
    height = float(storage.bed.abs().max())
    floor = slope * torch.finfo(F64).eps * height / 2.0
    return max(SOLVE_ATOL, _BED_FLOOR_MARGIN * floor)


def routing_step_size(
    hyd: DynamicWaveHydraulics, before: Mapping | None, after: Mapping, previous_dt: float | None
) -> float:
    """SWMM's next routing step (s): `dynwave.c::dynwave_getRoutingStep` (dynwave.c:195-220).

    `after` is the state at the end of the step just taken (``previous_dt`` s) and `before`
    the state at its start; ``before=None`` asks for the very first step of the run. With
    ``options.variable_step == 0`` (or a routing step under MINTIMESTEP) the step is the
    fixed ``options.routing_step``; otherwise the first step is ``min_route_step``, and the
    others the smallest of

    - the routing step;
    - each conduit's Courant step ``V / |q| * Fr / (1 + Fr) * variable_step``
      (`getLinkStep`, dynwave.c:836-878), skipped where ``|q|`` or the mid-depth area is
      within FUDGE or ``Fr <= 0.01`` -- a dry, still or full closed conduit never limits
      the step. Flow and volume are one barrel's, and a lengthened conduit's step is
      scaled by its modified length over its own, ``modLength / length``;
    - each junction's depth-change step ``0.25 (crown - invert) / (|dy|/dt)``
      (`getNodeStep`, dynwave.c:881-921), skipped at outfalls, dry junctions, junctions
      within FUDGE of their crown or above it, and where ``|dy|/dt`` is within FUDGE;

    floored at `min_route_step` (dynwave.c:828) and truncated to a millisecond
    (dynwave.c:218). The Froude number, flow, volume and mid-depth area are those of the
    converged state `after` -- SWMM's last trial of the step, equal to it at its
    convergence; ``|dy|`` is ``|y_after - y_before|`` with the depths in `before` and
    `after` (``sewer.junction_depth``), SWMM's ``Xnode.dYdT`` (dynwave.c:758).
    Not differentiable (the step is a switch of the state). Single network only (the
    state's tensors are 1-D).
    """
    opts = hyd.options
    fixed = opts.routing_step
    if opts.variable_step == 0.0 or fixed < MIN_TIME_STEP:  # dynwave.c:204-205
        return fixed
    if before is None:  # dynwave.c:209-212
        step = opts.min_route_step
    else:
        step = _variable_step(hyd, before, after, float(previous_dt), fixed)
    return math.floor(1000.0 * step) / 1000.0  # dynwave.c:218


def _variable_step(
    hyd: DynamicWaveHydraulics, before: Mapping, after: Mapping, dt: float, max_step: float
) -> float:
    """`dynwave.c::getVariableStep` (dynwave.c:799-833), `max_step` s, `dt` the last step."""
    with torch.no_grad():
        terms = hyd._terms(after, dt)
        barrels = hyd.geo.barrels
        q = after[f"{hyd.layer}.q"][..., : hyd.n_pipes].abs() / QCF / barrels  # dynwave.c:852
        fr = terms.froude
        live = (q > FUDGE) & (terms.mid_area > FUDGE) & (fr > 0.01)  # dynwave.c:853-856
        residence = (
            terms.volume / barrels / torch.where(live, q, torch.ones_like(q))
        )  # dynwave.c:859
        residence = residence * hyd.geo.mod_length / hyd.geo.length  # dynwave.c:865
        courant = residence * fr / (1.0 + fr) * hyd.options.variable_step  # dynwave.c:861-862
        t_link = torch.where(live, courant, torch.full_like(courant, max_step))
        t_min = min(max_step, float(t_link.min())) if t_link.numel() else max_step
        depth = after["sewer.junction_depth"] / LCF
        rate = (depth - before["sewer.junction_depth"] / LCF).abs() / dt  # dynwave.c:758
        crown = hyd.crown_ft
        allowed = 0.25 * crown  # dynwave.c:904
        live = (
            (depth > FUDGE) & (depth + FUDGE < crown) & (allowed >= FUDGE) & (rate >= FUDGE)
        )  # dynwave.c:897-910
        t_node = allowed / torch.where(live, rate, torch.ones_like(rate))  # dynwave.c:913
        t_node = torch.where(live, t_node, torch.full_like(t_node, t_min))
        if t_node.numel():
            t_min = min(t_min, float(t_node.min()))
    return max(t_min, hyd.options.min_route_step)  # dynwave.c:828


def simulate_dynamic_wave(
    model: Model,
    state: State,
    drivers: Drivers,
    *,
    steps: int | None = None,
    duration: float | None = None,
    dt: float | None = None,
    inflow: Tensor | Callable[[float], Tensor] | None = None,
    outfall_stage: Mapping | None = None,
    record: tuple[str, ...] = ("water.phi", "water.q"),
    diagnostics: list | None = None,
    **solve_kwargs,
) -> tuple[State, dict[str, Tensor]]:
    """Run the dynamic wave from `state` for `steps` steps, or for `duration` s.

    Exactly one of `steps` and `duration` is required. Under a variable step one call is one
    run: the first step is the minimum step and `t` starts at 0, so a continuation call
    restarts as a new SWMM run would (the step rule needs the previous step's start state).
    The step is `dt` s (default: the model's routing step) when
    ``options.variable_step == 0``; under ``variable_step > 0``
    each step is SWMM's variable step (`routing_step_size`: the first is the minimum step)
    and `dt` is refused, since it would be a second step rule. `duration` (s) is SWMM's
    run length: steps are taken until the elapsed time (kept in milliseconds, as SWMM does,
    `swmm5.c:530-545`) reaches it, and the last step is cut to the time that remains (at
    least 1 ms), so the run ends exactly at `duration` whatever the step rule.

    `inflow` (m3/s, full-node) overrides ``drivers["inflow"]``; without it a model built from
    a SWMM file with time series, patterns or dry-weather flow (``model.inflow_schedule``,
    `noodl.apps.sewer.inflows`) uses that schedule, and any other model the constant
    ``drivers["inflow"]``. ``(n,)`` is one constant
    inflow; ``(B, n)`` a batch of B constant inflows -- a 2-D inflow is ALWAYS a batch,
    never a series; ``(steps, B, n)`` the inflow of each step for a batch of B (one
    network's series is ``(steps, 1, n)``; needs `steps`); or a callable ``inflow(t)``
    returning ``(n,)`` or ``(B, n)`` for the step that starts at `t` s (a float). SWMM
    takes a step's lateral inflow from its time series at the START of the step
    (`routing.c:223, 368`: the date is read before the routing clock advances; the inflow
    enters the trapezoid with the step's end state, and the previous step's final net
    inflow is its start), so ``inflow(t)`` is called once per step, with the step's start
    time. (SWMM's own clock reads 1 ms late, ``getDateTime`` adds 1 ms: `swmm5.c:1551`, so
    a [TIMESERIES] is sampled at ``t + 0.001`` s; a function standing in for one must add
    that, as the verification test does.) A callable with a true ``step_aware`` attribute
    (the runoff driver of a file with subcatchments, `noodl.apps.sewer.runoff`) is called
    ``inflow(t, step)``, with the step's length in s as well, because SWMM takes the runoff
    steps a routing step needs up to its end time (`execRouting`, swmm5.c:546). A batched
    inflow expands an unbatched `state` to the batch (a batch cannot be combined with a
    variable step: each member would need its own). After every
    step the carried keys are re-evaluated at the returned state. `record` may also name
    ``"sewer.overflow"`` (m3/s per junction, SWMM's flooding loss over each step:
    `DynamicWaveHydraulics.overflow`), which is not a state key, and the closure's
    reporting keys (``"sewer.storage_volume"``, ``"sewer.V_wet"``, ``"sewer.h"``, ...), from
    its query at each step's end state.
    `outfall_stage` ``{outfall name: stage (m) or a function of t (s) returning it}`` gives
    the TIMESERIES outfalls their stage elevation (default: the model's own, the
    `build_model` argument, which its names override one by one); a TIDAL outfall reads its
    tide curve (`tidal_stage`). Both become the driver ``"outfall_stage"`` (m, per outfall) of
    each step, and share the
    FIXED outfall's stage rule. SWMM sets the outfall depth with the routing clock already
    advanced (`routing.c:301-302`; node.c:1449, 1456), so the stage is that at the END of
    the step: a function is called once per step with the step's end time in s -- not the
    start time `inflow` gets, and with no 1 ms offset (`NewRoutingTime`, not `getDateTime`).
    It works under fixed and variable steps alike.
    With pumps or control rules (``hyd.controlled``) every step starts as SWMM's does
    (`linkcontrol.LinkControl`): the pumps' startup and shutoff depths, the rules (at the
    RULE_STEP, which also shortens the routing steps to end at each rule time) and the
    orifice opening rate move the links' settings, carried as ``"sewer.setting"``,
    ``"sewer.target_setting"`` and ``"sewer.time_last_set"`` (recordable like any state
    key; ``record=("water.q", "sewer.setting")`` reports each link's flow and setting).
    Settings are discrete, not differentiable.
    `diagnostics`, when a list, receives each step's `Model.step` diagnostics.
    `solve_kwargs` reach the head solve (Newton); `atol` defaults to `solve_atol` for each
    step's length (m3/s: `SOLVE_ATOL`, or the bed's round-off floor where larger) and
    `rtol` to 0, because Newton's own default (sqrt(eps), 1.5e-8 m3/s) would stop a
    warm-started pass before it moves and leave the junction balance off by that much.
    Returns the final state and the recorded `record` keys stacked over steps (leading
    dimension: the steps), plus ``"t"`` (s, the END time of each step), ``"dt"`` (s, each
    step's length) and ``"converged"`` (bool per step, every batch instance's passes
    converged): under the file's own MAX_TRIALS (`iterate_tolerances`) a step that uses
    them up is taken, as SWMM takes it, and is False here; ``(~out["converged"]).sum()``
    is SWMM's count of non-converging steps.
    """
    hyd = model.dynamic_wave
    if (steps is None) == (duration is None):
        raise ValueError(
            "simulate_dynamic_wave: give exactly one of steps and duration "
            f"(got steps={steps!r}, duration={duration!r})"
        )
    if duration is not None and not duration > 0:
        raise ValueError(f"simulate_dynamic_wave: duration must be > 0 s, got {duration!r}")
    variable = hyd.options.variable_step > 0
    if variable and dt is not None:
        raise ValueError(
            f"simulate_dynamic_wave: dt={dt!r} s given, but options.variable_step = "
            f"{hyd.options.variable_step} chooses every step (SWMM's variable routing step); "
            f"set variable_step to 0 for a fixed dt"
        )
    fixed_dt = model.routing_step if dt is None else float(dt)
    staged = bool(hyd.outfall_staged.any())
    stage_functions = hyd.check_outfall_stage(
        {**model.outfall_stage, **({} if outfall_stage is None else outfall_stage)}
    )
    atol_given = "atol" in solve_kwargs
    solve_kwargs.setdefault("rtol", 0.0)
    n = model.net.n
    series = None
    schedule = getattr(model, "inflow_schedule", None)
    if inflow is None and schedule is not None:  # the file's [INFLOWS] and [DWF]
        inflow = schedule.driver(list(model.net.nodes))
    if callable(inflow):
        step_inflow = inflow
    elif inflow is None:
        step_inflow = None
    else:
        series = torch.as_tensor(inflow, dtype=F64)
        if series.dim() not in (1, 2, 3) or series.shape[-1] != n:
            raise ValueError(
                f"simulate_dynamic_wave: inflow must be (n,), (B, n) or (steps, B, n) with "
                f"n = {n} nodes, got shape {tuple(series.shape)}"
            )
        if series.dim() == 3:
            if steps is None:
                raise ValueError(
                    "simulate_dynamic_wave: an inflow series (steps, B, n) "
                    "needs steps=, not duration="
                )
            if series.shape[0] < steps:
                raise ValueError(
                    f"simulate_dynamic_wave: inflow has {series.shape[0]} steps, {steps} asked"
                )
        step_inflow = None

    step_aware = bool(getattr(step_inflow, "step_aware", False))
    clock = None
    if hyd.has_wet_losses:  # the evaporation and seepage losses read the file's climate
        shared = getattr(step_inflow, "model", None)
        clock = ClimateClock(hyd.climate, shared if isinstance(shared, RunoffModel) else None)
        hyd.reset_losses()

    def inflow_at(k: int, t: float, step: float | None = None) -> Tensor | None:
        if series is not None:
            return series[k] if series.dim() == 3 else series
        if step_inflow is None:
            return None
        value = torch.as_tensor(step_inflow(t, step) if step_aware else step_inflow(t), dtype=F64)
        if value.dim() not in (1, 2) or value.shape[-1] != n:
            raise ValueError(
                f"simulate_dynamic_wave: inflow(t={t}) must return (n,) or (B, n) with "
                f"n = {n} nodes, got shape {tuple(value.shape)}"
            )
        return value

    first_step = None
    if step_aware:  # a runoff driver needs the step's length: the first step's
        first_step = routing_step_size(hyd, None, state, None) if variable else fixed_dt
        if duration is not None and 1000.0 * first_step > 1000.0 * duration:
            first_step = max(float(duration), 1.0 / 1000.0)
    first = inflow_at(0, 0.0, first_step)  # step 0's inflow, reused in the loop; it also
    #                                         sets the batch
    batch: tuple[int, ...] = ()
    if first is not None and first.dim() > 1:
        batch = tuple(first.shape[:-1])
    if variable and batch:
        raise ValueError(
            "simulate_dynamic_wave: a batched inflow cannot be combined with "
            "options.variable_step > 0 (one step for every member)"
        )
    state = dict(state)
    if batch:
        # an unbatched key is 1-D, but a multi-species concentration (junctions, species)
        unbatched = {
            f"{name}.x": 2 for name, layer in model.transport.items() if layer.n_species > 1
        }
        state = {
            k: (v.expand(batch + v.shape).clone() if v.dim() == unbatched.get(k, 1) else v)
            for k, v in state.items()
        }
    rows: dict[str, list[Tensor]] = {key: [] for key in record}
    ends: list[float] = []
    lengths: list[float] = []
    converged: list[Tensor] = []
    now_ms = 0.0  # swmm5.c: NewRoutingTime, ms
    end_ms = None if duration is None else 1000.0 * float(duration)
    previous: tuple[State, float] | None = None
    control = LinkControl(hyd) if hyd.controlled else None
    lateral = None
    k = 0
    while (k < steps) if steps is not None else (now_ms < end_ms):
        if variable:
            step = routing_step_size(
                hyd,
                None if previous is None else previous[0],
                state,
                None if previous is None else previous[1],
            )
        else:
            step = fixed_dt
        if control is not None:  # routing.c:189-195
            step = control.rule_step_limit(now_ms, step)
        next_ms = now_ms + 1000.0 * step  # swmm5.c:530
        if end_ms is not None and next_ms > end_ms:  # swmm5.c:531-536
            step = max((end_ms - now_ms) / 1000.0, 1.0 / 1000.0)
            next_ms = end_ms
        t = now_ms / 1000.0
        if inflow is not None:
            drivers = dict(drivers, inflow=first if k == 0 else inflow_at(k, t, step))
        if staged:  # node.c:1449, 1456: the step's END
            drivers = dict(
                drivers, outfall_stage=hyd.outfall_stage(next_ms / 1000.0, stage_functions)
            )
        kwargs = dict(solve_kwargs)
        if not atol_given:
            kwargs["atol"] = solve_atol(model, step)
        diag: dict = {}
        if control is not None:  # the pump limits and rules, on the step-start state
            state = control.apply(state, now_ms, step, lateral)
        before = state
        if clock is not None:  # routing.c:363-365
            climate = clock.at(now_ms, next_ms)
            drivers = dict(
                drivers,
                **{
                    EVAP_DRIVER: torch.tensor(climate.evap * LCF, dtype=F64),
                    HYDCON_DRIVER: torch.tensor(climate.hydcon, dtype=F64),
                },
            )
            lost = hyd.storage_loss(state, step, climate)
            if lost is not None:
                drivers[STORAGE_DRIVER] = lost
        try:
            state = model.step(state, drivers, step, t=t, diagnostics=diag, **kwargs)
        except RuntimeError as err:
            raise RuntimeError(f"dynamic wave step at t={t} s: {err}") from err
        # resync, as modelica/run.py does, with the step's drop-end hold
        state.update(hyd.carried(state, drivers, dt=step, start=before))
        previous = (before, step)
        lateral = drivers["inflow"]
        if control is not None:
            hyd.check_pump_inlets(state)
        now_ms = next_ms
        k += 1
        ends.append(now_ms / 1000.0)
        lengths.append(step)
        converged.append(torch.as_tensor(diag["converged"]).all())
        if diagnostics is not None:
            diagnostics.append(diag)
        report = None
        for key in record:
            if key == "sewer.overflow":
                rows[key].append(hyd.overflow(before, state, drivers, dt=step))
            elif key in state:
                rows[key].append(state[key])
            else:
                if report is None:
                    report = hyd(state, drivers)
                if key not in report:
                    raise KeyError(
                        f"simulate_dynamic_wave: record names {key!r}, which is "
                        f"neither a state key nor a closure reporting key"
                    )
                rows[key].append(report[key])
    out = {key: torch.stack(v) for key, v in rows.items()}
    out["t"] = torch.tensor(ends, dtype=F64)
    out["dt"] = torch.tensor(lengths, dtype=F64)
    out["converged"] = torch.stack(converged)
    return state, out
