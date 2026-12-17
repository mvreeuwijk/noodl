"""SWMM 5.2.4 dynamic-wave routing for the sewer application.

`DynamicWaveOptions` holds the `[OPTIONS]` that change the physics. The model is a
`KirchhoffLayer` ``"water"`` (quantity ``"head"``, m) whose unknowns are the junction
heads: every conduit is a `DynamicWaveConduit`, q = c0 + k (H1 - H2) with the coefficients of
SWMM's momentum update (`dynwave_terms.conduit_terms`) frozen for one pass, and every junction
carries a `JunctionStorage`, SWMM's trapezoidal continuity
``A_s (y - y_start) = 0.5 dt (N_start + N)``. Orifices, weirs and outlets are edges of their
own kinds, `StructureLink`, their flow SWMM's (`structures`) linearised about the previous
pass. `DynamicWaveHydraulics` (a closure) refreshes
the coefficients, surface areas and outfall heads from the previous pass, and
``Model(coupling="iterate")`` repeats the pass until the heads stop changing: the fixed point
is SWMM's own converged trial.

This module must not import `network.py` at module level: `network.py` imports
`DynamicWaveOptions` and `build_dynamic_wave_model` from here.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar

import torch

from noodl._broadcast import broadcast_shapes
from noodl.apps.sewer import geometry as geom
from noodl.apps.sewer._dynwave_laws import (
    _AREA_SI as _AREA_SI,
)
from noodl.apps.sewer._dynwave_laws import (
    _BED_FLOOR_MARGIN as _BED_FLOOR_MARGIN,
)
from noodl.apps.sewer._dynwave_laws import (
    _JUNCTION_SCHEME as _JUNCTION_SCHEME,
)
from noodl.apps.sewer._dynwave_laws import (
    _OUTFALL_CODES as _OUTFALL_CODES,
)
from noodl.apps.sewer._dynwave_laws import (
    _STAGED_KINDS as _STAGED_KINDS,
)
from noodl.apps.sewer._dynwave_laws import (
    _VELOCITY_MIN_DEPTH as _VELOCITY_MIN_DEPTH,
)
from noodl.apps.sewer._dynwave_laws import (
    _WEIR_SHAPES as _WEIR_SHAPES,
)
from noodl.apps.sewer._dynwave_laws import (
    _WEIR_TYPES as _WEIR_TYPES,
)
from noodl.apps.sewer._dynwave_laws import (
    AIR_DEPTH_RATIO_MAX as AIR_DEPTH_RATIO_MAX,
)
from noodl.apps.sewer._dynwave_laws import (
    CONTROL_KEYS as CONTROL_KEYS,
)
from noodl.apps.sewer._dynwave_laws import (
    DEFAULT_HEAD_TOLERANCE as DEFAULT_HEAD_TOLERANCE,
)
from noodl.apps.sewer._dynwave_laws import (
    DEFAULT_MAX_TRIALS as DEFAULT_MAX_TRIALS,
)
from noodl.apps.sewer._dynwave_laws import (
    DEFAULT_MIN_SURFACE_AREA_FT2 as DEFAULT_MIN_SURFACE_AREA_FT2,
)
from noodl.apps.sewer._dynwave_laws import (
    DENSE_SOLVE_MAX_JUNCTIONS as DENSE_SOLVE_MAX_JUNCTIONS,
)
from noodl.apps.sewer._dynwave_laws import (
    F64 as F64,
)
from noodl.apps.sewer._dynwave_laws import (
    FLOW_TOL_FLOOR as FLOW_TOL_FLOOR,
)
from noodl.apps.sewer._dynwave_laws import (
    FUDGE_FLOW as FUDGE_FLOW,
)
from noodl.apps.sewer._dynwave_laws import (
    HEAD_SOLVE_NEWTON as HEAD_SOLVE_NEWTON,
)
from noodl.apps.sewer._dynwave_laws import (
    K_ANCHOR as K_ANCHOR,
)
from noodl.apps.sewer._dynwave_laws import (
    K_BED as K_BED,
)
from noodl.apps.sewer._dynwave_laws import (
    K_HOLD as K_HOLD,
)
from noodl.apps.sewer._dynwave_laws import (
    K_HOLD_STORAGE as K_HOLD_STORAGE,
)
from noodl.apps.sewer._dynwave_laws import (
    K_SWITCH as K_SWITCH,
)
from noodl.apps.sewer._dynwave_laws import (
    MIN_TIME_STEP as MIN_TIME_STEP,
)
from noodl.apps.sewer._dynwave_laws import (
    MSEC_PER_DAY as MSEC_PER_DAY,
)
from noodl.apps.sewer._dynwave_laws import (
    SHAFT_AREA_DEFAULT as SHAFT_AREA_DEFAULT,
)
from noodl.apps.sewer._dynwave_laws import (
    SOLVE_ATOL as SOLVE_ATOL,
)
from noodl.apps.sewer._dynwave_laws import (
    STRUCTURE_KINDS as STRUCTURE_KINDS,
)
from noodl.apps.sewer._dynwave_laws import (
    Drivers as Drivers,
)
from noodl.apps.sewer._dynwave_laws import (
    DynamicWaveConduit as DynamicWaveConduit,
)
from noodl.apps.sewer._dynwave_laws import (
    DynamicWaveOptions as DynamicWaveOptions,
)
from noodl.apps.sewer._dynwave_laws import (
    JunctionStorage as JunctionStorage,
)
from noodl.apps.sewer._dynwave_laws import (
    OverflowLoss as OverflowLoss,
)
from noodl.apps.sewer._dynwave_laws import (
    State as State,
)
from noodl.apps.sewer._dynwave_laws import (
    StructureLink as StructureLink,
)
from noodl.apps.sewer._dynwave_laws import (
    Tensor as Tensor,
)
from noodl.apps.sewer._dynwave_laws import (
    _build_structures as _build_structures,
)
from noodl.apps.sewer._dynwave_laws import (
    _junction_step as _junction_step,
)
from noodl.apps.sewer._dynwave_laws import (
    _Structures as _Structures,
)
from noodl.apps.sewer._dynwave_laws import (
    _table_interpolate as _table_interpolate,
)
from noodl.apps.sewer._dynwave_laws import (
    tidal_stage as tidal_stage,
)
from noodl.apps.sewer._dynwave_run import (
    PIPE_COLUMNS as PIPE_COLUMNS,
)
from noodl.apps.sewer._dynwave_run import (
    QUALITY_ITERATE_TOL as QUALITY_ITERATE_TOL,
)
from noodl.apps.sewer._dynwave_run import (
    _air_parts as _air_parts,
)
from noodl.apps.sewer._dynwave_run import (
    _quality_parts as _quality_parts,
)
from noodl.apps.sewer._dynwave_run import (
    _variable_step as _variable_step,
)
from noodl.apps.sewer._dynwave_run import (
    air_state as air_state,
)
from noodl.apps.sewer._dynwave_run import (
    build_dynamic_wave_model as build_dynamic_wave_model,
)
from noodl.apps.sewer._dynwave_run import (
    control_start as control_start,
)
from noodl.apps.sewer._dynwave_run import (
    iterate_tolerances as iterate_tolerances,
)
from noodl.apps.sewer._dynwave_run import (
    quality_state as quality_state,
)
from noodl.apps.sewer._dynwave_run import (
    routing_step_size as routing_step_size,
)
from noodl.apps.sewer._dynwave_run import (
    simulate_dynamic_wave as simulate_dynamic_wave,
)
from noodl.apps.sewer._dynwave_run import (
    solve_atol as solve_atol,
)
from noodl.apps.sewer.dynwave_terms import (
    FUDGE,
    ConduitGeometry,
    ConduitTerms,
    LossInputs,
    conduit_terms,
    lengthening_factor,
)
from noodl.apps.sewer.hydraulics import CAPACITY_FLOOR, air_density_nodes
from noodl.apps.sewer.losses import (
    EVAP_DRIVER,
    HYDCON_DRIVER,
    STORAGE_DRIVER,
    StorageLosses,
    seepage_depth_limit,
)
from noodl.apps.sewer.pumps import (
    IDEAL_PUMP,
    TYPE3_PUMP,
    TYPE5_PUMP,
    PumpStation,
    mod_pump_flow,
    pump_curve_flow,
)
from noodl.apps.sewer.runoff import evaporation_can_be_positive
from noodl.apps.sewer.storage import StorageCurves
from noodl.apps.sewer.structures import (
    DN_CRITICAL,
    UP_CRITICAL,
    StructureFlow,
    orifice_flow,
    outlet_dqdh,
    outlet_flow,
    weir_flow,
)
from noodl.apps.sewer.xsect_tables import (
    LCF,
    QCF,
    critical_depth,
    normal_depth_ft,
)
from noodl.contracts import StepContext
from noodl.topology import Network

if TYPE_CHECKING:
    from noodl.apps.sewer.network import SewerNetwork

for _public in (
    DynamicWaveOptions,
    tidal_stage,
    DynamicWaveConduit,
    StructureLink,
    JunctionStorage,
    OverflowLoss,
    control_start,
    iterate_tolerances,
    build_dynamic_wave_model,
    air_state,
    quality_state,
    solve_atol,
    routing_step_size,
    simulate_dynamic_wave,
):
    _public.__module__ = __name__
del _public


class DynamicWaveHydraulics:
    """The dynamic-wave closure: the conduit coefficients, junction surface areas and
    outfall heads of one pass, from the previous pass's heads and flows.

    Reads the fed ``"water.phi"`` (m, full-node) and ``"water.q"`` (m3/s, per link: the
    pipes, then the regulators), the
    full-node driver ``"inflow"`` (m3/s, lateral inflow, zero at outfalls) and its own
    carried state, pinned by `Model` to the step start: ``"sewer.junction_depth"`` (m),
    ``"sewer.pipe_flow"`` (m3/s), ``"sewer.mid_area"`` (SWMM's stored mid-depth area, SI
    area m2, `_AREA_SI`) and ``"sewer.net_inflow"`` (m3/s, per junction). With a
    `StepContext` it writes ``"water.sources"``, ``"water.phi_boundary"`` (outfall heads, m),
    the `DynamicWaveConduit` drivers and the `JunctionStorage` drivers, and the
    reporting key ``"sewer.overflow"`` (below); always the carried keys and the reporting
    keys ``"sewer.q"`` (m3/s), ``"sewer.h"`` (link depth, m), ``"sewer.v"`` (m/s),
    ``"sewer.V_wet"`` (m3), ``"sewer.junction_depth"`` (m) and ``"sewer.surcharged"``
    (per junction, 0/1).

    EXTRAN surcharge: `crown_depth` is each junction's highest attached conduit
    top (`dynwave.c:137-153`). The closure writes the drivers ``"water.surcharged"`` (0/1,
    from the fed heads: `JunctionStorage.surcharged`), ``"water.surcharge_slope"`` (m2/s)
    and ``"water.head_last"`` (the fed junction heads, m); a surcharged junction holds
    instantaneous continuity, net inflow 0 (see `JunctionStorage` for the tie rule at the
    crown). ``"sewer.surcharged"`` reports SWMM's own test, depth above the crown
    (`dynwave.c:688`): a junction held on the band at its crown (the tie rule) reports 1
    although it is not holding dQ = 0 -- the solve's own flag is the driver
    ``"water.surcharged"``. Under SLOT no junction is ever surcharged (`dynwave.c:677`).

    Flooding (no ponding): `flood_depth` is SWMM's y_max, the full depth
    `full_depth` (MaxDepth extended to the crown, `link.c:440-463`) plus the junction's
    SurDepth (`Manhole.surcharge_depth`). The closure writes ``"water.net_inflow_last"``
    (the fed net inflow, m3/s), ``"water.flood_excess"`` (m3/s, `JunctionStorage`) and the
    lagged flag ``"water.flooded"`` (0/1, the excess positive); a flooded junction is held
    at y_max. ``"sewer.overflow"`` (m3/s per junction, >= 0) is SWMM's flooding loss,
    ``0.5 (N_start + N)`` at a flooded junction (`dynwave.c:673-674, 783-791`), 0 below
    SWMM's FUDGE flow (1e-4 cfs) and elsewhere. It is lost from the system and is not part
    of the carried ``"sewer.net_inflow"``, which, like SWMM's ``oldNetInflow``
    (`node.c:303`), is the conduit and lateral net inflow alone.

    The drop-end area switch (the tie rule; docs: "Drop-end area switch"). A conduit end
    with an offset gives its junction no surface area while UP_/DN_CRITICAL or dry, and a
    quarter of the conduit above that LOWER threshold (FUDGE, or min(yN, yC) where the flow
    leaves the conduit there); downstream, fasnh takes it back to 0 at max(yN, yC), the
    UPPER threshold, above which it is a quarter again (dwflow.c:357-411, 472-499;
    `conduit_terms` reports each end's threshold nearest its depth). A junction FILLING
    through such a jump can have no fixed point (lower area: the storage equation lands
    above the threshold; upper area: below it), and SWMM's trials do not converge there.
    Per junction the closure takes the attached drop end whose threshold head H* is nearest
    the fed head and, where H* is above the step-start head (the jump in the withdrawal is
    then upward), writes H* and the storage area just below and just above it; the
    junction's storage then switches within the pass (`JunctionStorage`). Where the fed net
    inflow lies inside the jump at H*, at the fraction theta of it, the junction is HELD on
    the threshold: that end is classified as SWMM classifies it AT the threshold (the upper
    side, its tests being strict), and at a lower threshold the conduit's other end gets
    ``(2 - theta)`` quarters of the conduit, sliding between the critical side's half and
    the upper side's quarter (`conduit_terms`' ``hold1/2``), so that its class does not
    chatter through the other end's area either. Only the nearest threshold of each
    junction is switched within the pass.

    Orifices, weirs and outlets (`net.orifices`, `.weirs`, `.outlets`): each
    kind present is a `StructureLink` edge kind whose ``"water.q"`` columns follow the
    pipes' (`link_names`, `edge_kinds`). The closure writes, per kind, SWMM's regulator flow
    at the fed heads ``"water.<kind>.flow_offset"`` (m3/s), its slope
    ``"water.<kind>.slope"`` (m2/s: SWMM's ``dqdh``, an outlet's a central difference),
    the fed head difference ``"water.<kind>.dp_fed"`` (m) and the flap-gate flags; an
    orifice's end areas join its junctions' storage areas (`_structure_terms`,
    dynwave.c:503-524), the regulators raise crowns and full depths (dynwave.c:137-153,
    link.c:425-463), an outfall on a regulator takes yN = yC = 0 (link.c:753-765), and every
    link's flow enters the junction net inflows.

    Tidal and time-varying outfalls (design C5): a TIDAL or TIMESERIES outfall follows the
    FIXED outfall's stage rule with the stage of the full-outfall driver ``"outfall_stage"``
    (m, one per outfall; only the TIDAL and TIMESERIES entries are read), the stage of the
    END of the step (`outfall_stage` builds it; `simulate_dynamic_wave` sets it each step).
    The initial heads use its value at t = 0.

    Quality (docs: "Quality on the dynamic wave"): with `quality_layer` set, the
    closure carries one more key, ``"sewer.quality_volume"`` (m3, per junction): the water
    the junction's transport control volume holds. It starts at half the summed wetted
    volume of the attached conduits plus a storage unit's own volume (`quality_capacity`)
    and then follows the junction's own continuity on the flows the transport sees,
    ``V_end = V_start + dt (N - overflow)`` with N the net inflow of the pass
    (``"sewer.net_inflow"``: lateral inflow and every link's flow) and the overflow SWMM's
    flooding loss (``"sewer.overflow"``), floored at `CAPACITY_FLOOR`. The driver
    ``"<quality_layer>.capacity"`` is V_end, so the amount form of the transport step,
    ``V_end x_end - V_start x_start = dt F``, holds the water balance exactly: a uniform
    inflow concentration stays uniform while the junctions fill and drain. (The geometric
    half-volumes do not: a conduit filling from its upstream end gives SWMM's surface area,
    and its water, to the upstream junction, dwflow.c:357-411, while the halves split it;
    on the tree's filling a uniform load of 1 came out between 0 and 5.) The driver
    ``"<quality_layer>.overflow_loss"`` (per junction, 0..1) is the fraction
    ``dt overflow / V_start`` of the step-start contents that floods out (`OverflowLoss`).
    A withdrawal (a negative lateral inflow) is the transport step's own outflow, the
    driver ``"<quality_layer>.removal"`` (`_quality_volume`), at the end-of-step
    concentration and without a cap.
    The closure also writes the reporting keys ``"sewer.R_h"`` (hydraulic radius, m) and
    ``"sewer.d_m"`` (hydraulic mean depth A/T, m; 0 for a conduit flowing full) of one
    barrel at the link depth, on the exact circle (as the kinematic path does at SWMM's
    depth), which sulfide generation reads. It never writes the quality layer's flows:
    those are the head layer's ``"water.q"``.

    Air (docs: "Headspace air on the dynamic wave"): the closure always writes the
    headspace reporting keys of each conduit at its link depth y (`Link.newDepth =
    min(y_mid, y_full)`, one barrel's, capped at `AIR_DEPTH_RATIO_MAX` of the diameter D):
    ``"sewer.A_air"`` (m2, the TOTAL over the barrels, ``barrels (pi D2/4 - A(y))``),
    ``"sewer.D_h"`` (m, one barrel's air hydraulic diameter), ``"sewer.T"`` (m, the total free-
    surface width over the barrels, so that ``T / A_air``, which the drag reads, is one
    barrel's) and ``"sewer.V_air"`` (m3, total, ``A_air L``). They are the exact circle
    (`geometry.air_geometry`) at the link depth, on any `net.geometry`, as the kinematic path
    evaluates the circle at SWMM's depth with ``geometry="tabulated"``: the tabulated section
    is the water side's, the air has no SWMM reference. With `air` (the headspace layer
    ``"air"`` built on the conduits, `air.add_air_edges`) it also writes ``"rho_air_nodes"``
    (kg/m3, from the drivers ``"T_head"``, ``"T_amb"``) and
    ``"air_quality.capacity"`` (m3, per junction): the headspace volume of the junction's
    outgoing conduit plus the air of its shaft above the water, ``A_s (full depth - junction
    depth)`` for a junction (A_s `Manhole.surface_area` or `SHAFT_AREA_DEFAULT`) and the
    storage curve's volume between the water and the full depth for a storage unit; the shaft
    term needs `ground` on every manhole, as on the kinematic path.

    The arithmetic is SWMM's own, in feet (docs: "Units"); `layer` names the head layer.
    """

    integrates = True
    state_keys = ("sewer.junction_depth", "sewer.pipe_flow", "sewer.mid_area", "sewer.net_inflow")
    output_units: ClassVar[dict[str, str]] = {
        "sewer.junction_depth": "m",
        "sewer.pipe_flow": "m3/s",
        "sewer.mid_area": "m2",
        "sewer.net_inflow": "m3/s",
        "sewer.quality_volume": "m3",
    }

    def __init__(
        self,
        graph: Network,
        net: SewerNetwork,
        *,
        layer: str = "water",
        quality_layer: str | None = None,
        air: bool = False,
        air_quality_layer: str = "air_quality",
    ) -> None:
        self.net = graph
        self.layer = layer
        self.quality_layer = quality_layer
        # the quality layer's species count and time scheme (`_quality_parts` sets them):
        # the withdrawal's removal rate is written in its layout and for its scheme
        self.quality_species = 1
        self.quality_scheme = "backward_euler"
        self.air = air
        self.air_quality_layer = air_quality_layer
        if quality_layer is not None:
            self.state_keys = (*type(self).state_keys, "sewer.quality_volume")
        self.options = net.dynamic_wave
        self.notes: dict[str, str] = {}
        nodes = list(graph.nodes)
        self.pipe_names = [p.name for p in net.pipes]
        self.junction_names = [m.name for m in net.manholes]
        self.outfall_names = [o.name for o in net.outfalls]
        self.key_labels = {
            "sewer.junction_depth": list(self.junction_names),
            "sewer.pipe_flow": list(self.pipe_names),
            "sewer.mid_area": list(self.pipe_names),
            "sewer.net_inflow": list(self.junction_names),
            "sewer.quality_volume": list(self.junction_names),
        }
        # the headspace air's node ``"ambient"`` carries no invert (it is on no conduit)
        self.node_invert = torch.tensor(
            [float(graph.graph.nodes[n].get("invert", 0.0)) for n in nodes], dtype=F64
        )
        self.junction_idx = torch.tensor(
            [nodes.index(n) for n in self.junction_names], dtype=torch.long
        )
        self.outfall_idx = torch.tensor(
            [nodes.index(n) for n in self.outfall_names], dtype=torch.long
        )
        is_outfall = torch.zeros(len(nodes), dtype=torch.bool)
        is_outfall[self.outfall_idx] = True
        self.is_outfall = is_outfall
        self.u = torch.tensor([nodes.index(p.u) for p in net.pipes], dtype=torch.long)
        self.v = torch.tensor([nodes.index(p.v) for p in net.pipes], dtype=torch.long)
        self.diameter = torch.tensor([p.diameter for p in net.pipes], dtype=F64)
        self.roughness = torch.tensor([p.n for p in net.pipes], dtype=F64)
        self.slope = torch.tensor([p.slope for p in net.pipes], dtype=F64)
        self.length = torch.tensor([p.length for p in net.pipes], dtype=F64)
        #: per pipe: its `Xsect` (None for the circle of `diameter`); ``self.sections`` is None
        #: when every pipe is a plain circle (the tabulated circle's own path)
        sections = [p.xsect for p in net.pipes]
        self.sections = sections if any(x is not None for x in sections) else None
        #: per pipe: whether its section is the circle (exact reporting geometry applies)
        self.is_circle = torch.tensor(
            [x is None or x.kind == "CIRCULAR" for x in sections], dtype=torch.bool
        )
        # a FILLED_CIRCULAR's offsets rise by its fill (link.c:1069-1074)
        fill = torch.tensor(
            [
                x.params()["y_bot"] * LCF if x is not None and x.kind == "FILLED_CIRCULAR" else 0.0
                for x in sections
            ],
            dtype=F64,
        )
        self.offset1 = torch.tensor([p.inlet_offset for p in net.pipes], dtype=F64) + fill
        self.offset2 = torch.tensor([p.outlet_offset for p in net.pipes], dtype=F64) + fill
        #: per pipe: SWMM's entry, exit and average loss coefficients (None: none set)
        losses = tuple(
            torch.tensor([getattr(p, f"loss_{k}") for p in net.pipes], dtype=F64)
            for k in ("inlet", "outlet", "average")
        )
        self.losses = losses if any(bool((c != 0).any()) for c in losses) else None
        self._init_wet_losses(net)
        self.transect_factor = torch.tensor(
            [p.transect_length_factor for p in net.pipes], dtype=F64
        )
        #: per pipe: its culvert code (0 for none)
        self.culverts = torch.tensor([p.culvert for p in net.pipes], dtype=torch.long)
        self.barrels = torch.tensor([float(p.barrels) for p in net.pipes], dtype=F64)
        #: per-pipe flow limit (m3/s, total over the barrels: SWMM limits one barrel's flow
        #: to MaxFlow, dwflow.c:270-273; +inf for none)
        self.max_flow = self.barrels * torch.tensor(
            [torch.inf if p.max_flow is None else p.max_flow for p in net.pipes], dtype=F64
        )
        #: per-pipe InitFlow (m3/s, total, positive from u to v)
        self.initial_flow = torch.tensor([p.initial_flow for p in net.pipes], dtype=F64)
        # link_setFlapGate (link.c:658-667): a conduit's own gate closes on flow against its
        # direction (``q * direction < 0``); an outfall's gate closes on flow that would
        # enter the conduit at the outfall's end.
        outfall_gated = {o.name for o in net.outfalls if o.flap_gate}
        own = [p.flap_gate for p in net.pipes]
        rev = [p.flap_gate_reversed for p in net.pipes]
        self.flap_block_reverse = torch.tensor(
            [
                (g and not r) or p.v in outfall_gated
                for p, g, r in zip(net.pipes, own, rev, strict=True)
            ],
            dtype=torch.bool,
        )
        self.flap_block_forward = torch.tensor(
            [
                (g and r) or p.u in outfall_gated
                for p, g, r in zip(net.pipes, own, rev, strict=True)
            ],
            dtype=torch.bool,
        )
        if not net.pipes:
            raise ValueError(
                "DynamicWaveHydraulics: the network has no conduit; dynamic-wave "
                "routing needs at least one"
            )
        self._rebuild_geometry()
        #: the number of pipes: the first columns of ``"water.q"``
        self.n_pipes = len(net.pipes)
        # The flow regulators, one `_Structures` per kind present, their columns after the
        # pipes' in STRUCTURE_KINDS order (the layer's element order).
        route = (
            self.options.routing_step
            if self.options.lengthening_routing_step is None
            else self.options.lengthening_routing_step
        )  # link.c:1721, 2149
        self.structures: dict[str, _Structures] = {
            kind: _build_structures(
                kind, net.structures[kind], nodes, self.node_invert, outfall_gated, route
            )
            for kind in STRUCTURE_KINDS
            if net.structures[kind]
        }
        # the link settings (regulators and pumps) are one vector in this order
        first = 0
        for kind, st in list(self.structures.items()):
            self.structures[kind] = replace(st, first=first)
            first += len(st.names)
        #: the number of regulators and pumps: the length of ``"sewer.setting"``
        self.n_settings = first
        #: the name of each regulator and pump, in ``"sewer.setting"`` order
        self.setting_names = [name for st in self.structures.values() for name in st.names]
        #: whether the network has pumps or control rules: then the closure carries each
        #: regulator's and pump's setting (``"sewer.setting"`` ...; `LinkControl` changes it)
        self.controlled = bool(net.pumps) or net.controls is not None
        self.controls = net.controls
        if self.controlled:
            self.state_keys = (*self.state_keys, *CONTROL_KEYS)
            self.key_labels.update(
                {
                    "sewer.setting": list(self.setting_names),
                    "sewer.target_setting": list(self.setting_names),
                    "sewer.time_last_set": list(self.setting_names),
                }
            )
        #: the edge kinds of the ``"water"`` layer, in column order
        self.edge_kinds = ("pipe", *self.structures)
        #: every ``"water.q"`` column's link name: the pipes, then the regulators by kind
        self.link_names = list(self.pipe_names) + [
            name for s in self.structures.values() for name in s.names
        ]
        self.edge_u = torch.cat([self.u, *(s.u for s in self.structures.values())])
        self.edge_v = torch.cat([self.v, *(s.v for s in self.structures.values())])

        # Each outfall's own link and the end it sits at (link.c:740-751: node2 first): a
        # conduit, or a regulator, whose outfall depth SWMM sets from yNorm = yCrit = 0
        # (link.c:753-765: only a conduit computes them).
        pipe_of, at_v, via, reg_offset, link_of = [], [], [], [], []
        for name in self.outfall_names:
            ends = [(i, p.v == name) for i, p in enumerate(net.pipes) if name in (p.u, p.v)]
            regs = [
                (s, j)
                for s in self.structures.values()
                for j in range(len(s.names))
                if name in (nodes[int(s.u[j])], nodes[int(s.v[j])])
            ]
            if len(ends) + len(regs) != 1:
                raise ValueError(
                    f"DynamicWaveHydraulics: outfall {name!r} is attached to "
                    f"{len(ends) + len(regs)} links; dynamic-wave routing takes exactly one"
                )
            if regs:
                s, j = regs[0]
                if {nodes[int(s.u[j])], nodes[int(s.v[j])]} <= set(self.outfall_names):
                    raise ValueError(
                        f"DynamicWaveHydraulics: {s.kind} {s.names[j]!r} joins two outfalls; "
                        f"SWMM sets the depth of only one of them"
                    )
                downstream = nodes[int(s.v[j])] == name
                pipe_of.append(0)  # a placeholder, masked by `via`
                link_of.append(self.link_names.index(s.names[j]))
                at_v.append(downstream)
                via.append(True)
                reg_offset.append(float(s.offset2[j] if downstream else s.offset1[j]))
                continue
            i, downstream = ends[0]
            pipe = net.pipes[i]
            if pipe.u in self.outfall_names and pipe.v in self.outfall_names:
                raise ValueError(
                    f"DynamicWaveHydraulics: conduit {pipe.name!r} joins two outfalls "
                    f"({pipe.u!r}, {pipe.v!r}); SWMM sets the depth of only one of them"
                )
            pipe_of.append(i)
            link_of.append(i)
            at_v.append(downstream)
            via.append(False)
            reg_offset.append(0.0)
        # per outfall: its conduit's pipe index, internal only (0, a placeholder masked by
        # `outfall_on_structure`, for an outfall on a regulator)
        self._outfall_pipe = torch.tensor(pipe_of, dtype=torch.long)
        #: per outfall: its link's column in ``"water.q"`` (a conduit's, or a regulator's
        #: after the pipes'), positive away from the link's first node
        self.outfall_link = torch.tensor(link_of, dtype=torch.long)
        at_v_t = torch.tensor(at_v, dtype=torch.bool)
        #: per outfall: whether it is its link's downstream (second) node
        self.outfall_at_v = at_v_t
        #: per outfall: whether its link is a regulator (its depth then has yN = yC = 0)
        self.outfall_on_structure = torch.tensor(via, dtype=torch.bool)
        self.outfall_offset_ft = torch.where(
            self.outfall_on_structure,
            torch.tensor(reg_offset, dtype=F64),
            torch.where(at_v_t, self.offset2[self._outfall_pipe], self.offset1[self._outfall_pipe])
            / LCF,
        )
        self.outfall_kind = torch.tensor(
            [_OUTFALL_CODES[o.kind] for o in net.outfalls], dtype=torch.long
        )
        self.outfall_stage_ft = torch.tensor(
            [(o.stage if o.stage is not None else o.invert) / LCF for o in net.outfalls], dtype=F64
        )
        #: per outfall: whether its stage is the ``"outfall_stage"`` driver's (TIDAL and
        #: TIMESERIES)
        self.outfall_staged = torch.tensor(
            [o.kind in _STAGED_KINDS for o in net.outfalls], dtype=torch.bool
        )
        self._outfalls = tuple(net.outfalls)
        self.min_area_ft2 = (
            DEFAULT_MIN_SURFACE_AREA_FT2
            if self.options.min_surface_area is None
            else self.options.min_surface_area / LCF**2
        )  # dynwave.c:186-187
        # Each junction's crown: the highest conduit top over the conduit ends it carries,
        # crownElev - invertElev (dynwave.c:137-153); 0 for a junction with none.
        geo = self.geo
        crown = torch.zeros(len(nodes), dtype=F64)
        crown = crown.scatter_reduce(0, self.u, (geo.offset1 + geo.y_full).detach(), "amax")
        crown = crown.scatter_reduce(0, self.v, (geo.offset2 + geo.y_full).detach(), "amax")
        # the full-depth extension (link.c:440-463): both ends of a conduit, node 1 only of
        # a regulator other than a bottom orifice
        reach = crown.clone()
        for s in self.structures.values():
            crown = crown.scatter_reduce(0, s.u, s.offset1 + s.y_full, "amax")  # dynwave.c:148
            crown = crown.scatter_reduce(0, s.v, s.offset2 + s.y_full, "amax")  # dynwave.c:152
            top = torch.where(s.extends, s.offset1 + s.y_full, torch.zeros_like(s.y_full))
            reach = reach.scatter_reduce(0, s.u, top, "amax")  # link.c:452
        self.crown_ft = crown[self.junction_idx]
        #: per-junction crown depth (m), in junction order
        self.crown_depth = self.crown_ft * LCF
        # The full depth: MaxDepth, extended to every attached conduit's top and to the
        # crown of a regulator leaving it (link.c:440-463) -- at a storage unit only when it
        # has a SurDepth (link.c:450, 458).
        max_depth = torch.tensor(
            [0.0 if m.ground is None else m.ground - m.invert for m in net.manholes], dtype=F64
        )
        sur_depth = torch.tensor([m.surcharge_depth for m in net.manholes], dtype=F64)
        #: per junction: a SWMM storage unit (`Manhole.storage`)
        self.is_storage = torch.tensor(
            [m.storage is not None for m in net.manholes], dtype=torch.bool
        )
        node_storage = torch.zeros(len(nodes), dtype=torch.bool)
        node_storage[self.junction_idx] = self.is_storage
        #: per node: a storage unit (a regulator's end area is zeroed there, dynwave.c:520)
        self.node_storage = node_storage
        extend = ~self.is_storage | (sur_depth > 0.0)  # link.c:450
        #: per-junction full depth (m): MaxDepth extended to the crown
        self.full_depth = torch.where(
            extend, torch.maximum(max_depth, reach[self.junction_idx] * LCF), max_depth
        )
        #: per-junction flood depth y_max (m): the full depth plus SurDepth, above which
        #: the junction floods (no ponding, dynwave.c:746-748)
        self.flood_depth = self.full_depth + sur_depth
        #: per-junction EXTRAN surcharge depth (m): the crown of a junction, the full depth
        #: of a storage unit (dynwave.c:683-690); `surchargeable` is False where SWMM never
        #: surcharges (a storage unit without SurDepth, a junction with no crown)
        self.surcharge_at = torch.where(self.is_storage, self.full_depth, self.crown_depth)
        self.surchargeable = torch.where(self.is_storage, sur_depth > 0.0, self.crown_depth > 0.0)
        #: the storage units' area and volume curves (`storage.StorageCurves`), per junction
        self.storage_curves = (
            StorageCurves(
                [m.storage for m in net.manholes], self.full_depth, names=self.junction_names
            )
            if bool(self.is_storage.any())
            else None
        )
        if self._storage_inputs is not None:
            self.storage_losses = StorageLosses(
                self._storage_inputs,
                self.storage_curves,
                us_units=self.climate is not None and self.climate.us_units,
            )
        if air:
            outgoing = {p.u: i for i, p in enumerate(net.pipes)}
            #: per junction: its outgoing conduit's position among the pipes (air.py has
            #: refused every other topology)
            self.out_pipe = torch.tensor(
                [outgoing[n] for n in self.junction_names], dtype=torch.long
            )
            has_ground = all(m.ground is not None for m in net.manholes)
            #: per junction: the shaft's plan area (m2), 0 where no shaft air is counted
            self.shaft_area = (
                torch.tensor(
                    [
                        SHAFT_AREA_DEFAULT if m.surface_area is None else m.surface_area
                        for m in net.manholes
                    ],
                    dtype=F64,
                )
                if has_ground
                else None
            )
        #: per-junction InitDepth (m)
        self.initial_junction_depth = torch.tensor(
            [m.initial_depth for m in net.manholes], dtype=F64
        )
        too_deep = self.initial_junction_depth > self.flood_depth  # node.c:216
        if bool(too_deep.any()):
            bad = [self.junction_names[i] for i in too_deep.nonzero().flatten().tolist()]
            raise ValueError(
                f"DynamicWaveHydraulics: junction(s) {bad} start deeper (initial_depth) than "
                f"their full depth plus surcharge depth (SWMM: initial depth exceeds max. "
                f"depth)"
            )
        jinv = self.node_invert[self.junction_idx]
        # Ponding (ALLOW_PONDING, a junction with a positive Aponded; dynwave.c:661): such a
        # junction's flood depth is its full depth, SurDepth plays no part (dynwave.c:748), and
        # it surcharges only between its crown and its full depth (dynwave.c:679-680, 690).
        pond_ft2 = torch.tensor([m.ponded_area for m in net.manholes], dtype=F64) / LCF**2
        #: per junction: whether it ponds (`DynamicWaveOptions.allow_ponding`, a positive
        #: `Manhole.ponded_area`)
        self.can_pond = (pond_ft2 > 0.0) & ~self.is_storage & self.options.allow_ponding
        self.pond_area_ft2 = torch.where(self.can_pond, pond_ft2, torch.zeros_like(pond_ft2))
        top = jinv + torch.where(self.can_pond, self.full_depth + FUDGE * LCF, self.flood_depth)
        if bool(self.can_pond.any()) and (quality_layer is not None or air):
            raise ValueError(
                "DynamicWaveHydraulics: ponding (allow_ponding with a ponded area) is not "
                "modelled together with water quality or air; the ponded water would have to "
                "stay in the junction's transport volume"
            )
        pond_head = torch.where(
            self.can_pond, jinv + self.full_depth, torch.full_like(jinv, torch.inf)
        )
        #: the junctions' `JunctionStorage` (the head layer's storage; `junction_residual`)
        self.storage = JunctionStorage(
            self.junction_idx,
            jinv,
            bed_area=self.min_area_ft2 * _AREA_SI,
            crown=jinv + self.surcharge_at if self.options.surcharge_method == "extran" else None,
            top=top,
            surchargeable=self.surchargeable
            & ~(self.can_pond & ~(self.full_depth > self.crown_depth)),
            pond_head=pond_head,
        )
        if self.controlled:
            self._init_controls(net)

    def _init_wet_losses(self, net: SewerNetwork) -> None:
        """The evaporation and seepage of the conduits and the evaporation and exfiltration of
        the storage units (`losses.py`): which conduits lose water, which storage units do,
        and the climate source. Sets `pipe_losses`, `storage_losses` (``None`` when there
        are none) and `climate`; a network with neither is untouched by any of it."""
        source = net.climate_source
        self.climate = source
        self.pipe_losses = False
        self.storage_losses: StorageLosses | None = None
        seep = torch.tensor([p.seepage for p in net.pipes], dtype=F64)
        evaporates = torch.tensor(
            [
                source is not None
                and evaporation_can_be_positive(source)
                and p.xsect is not None
                and p.xsect.open
                for p in net.pipes
            ],
            dtype=torch.bool,
        )
        self._seep_rate = seep / LCF if bool((seep > 0.0).any()) else None  # ft/s
        self._loss_evap = evaporates if bool(evaporates.any()) else None
        self.pipe_losses = self._seep_rate is not None or self._loss_evap is not None
        if self.pipe_losses:
            self.state_keys = (*self.state_keys, "sewer.pipe_depth")
            self.key_labels["sewer.pipe_depth"] = list(self.pipe_names)
        if any(m.exfiltration is not None for m in net.manholes) or (
            source is not None and any(m.evaporation_factor != 0.0 for m in net.manholes)
        ):
            self._storage_inputs = list(net.manholes)
        else:
            self._storage_inputs = None
        #: whether the closure needs the climate drivers (`losses.EVAP_DRIVER` ...)
        self.has_wet_losses = self.pipe_losses or self._storage_inputs is not None

    def _init_controls(self, net: SewerNetwork) -> None:
        """The data of the link settings and pumps: the initial settings, each orifice's
        opening rate, the pumps' startup and shutoff depths and the node facts a pump's flow
        reads (`pumps.PumpStation`, the junctions' wet-well volumes)."""
        n_nodes = self.node_invert.shape[0]
        jpos = torch.full((n_nodes,), -1, dtype=torch.long)
        jpos[self.junction_idx] = torch.arange(self.junction_idx.shape[0])
        #: per node: its position among the junctions (-1 for an outfall)
        self.junction_pos = jpos
        nodes = list(self.net.nodes)
        #: node name -> index over all nodes; link name -> its ``"water.q"`` column; link name
        #: -> SWMM's link kind (``"conduit"``, ``"orifice"``, ...); regulator or pump name ->
        #: its position in ``"sewer.setting"``; per column, SWMM's ``Link.direction`` (-1 for
        #: a conduit the reader reversed): what the control rules read link flows through
        self.node_index = {name: i for i, name in enumerate(nodes)}
        self.link_column = {name: i for i, name in enumerate(self.link_names)}
        self.link_direction = [-1.0 if p.flap_gate_reversed else 1.0 for p in net.pipes] + [1.0] * (
            len(self.link_names) - len(net.pipes)
        )
        self.link_kind = {p.name: "conduit" for p in net.pipes}
        for kind, st in self.structures.items():
            self.link_kind.update(dict.fromkeys(st.names, kind))
        self.setting_index = {name: i for i, name in enumerate(self.setting_names)}
        initial = torch.ones(self.n_settings, dtype=F64)
        for kind, st in self.structures.items():
            if kind == "pump":
                on = torch.tensor([p.initial_on for p in net.pumps], dtype=F64)
                initial[st.first : st.first + len(st.names)] = on  # link.c:1542
        #: the settings a run starts with (pumps at their Status, the rest fully open)
        self.initial_setting = initial
        orifices = self.structures.get("orifice")
        #: per orifice: its opening rate (s per unit of setting; 0: instantaneous), SWMM's
        #: ``orate`` (CloseTime in hours, link.c:369)
        self.orifice_rate = (
            torch.tensor([o.close_time * 3600.0 for o in net.orifices], dtype=F64)
            if orifices is not None
            else torch.zeros(0, dtype=F64)
        )
        pumps = self.structures.get("pump")
        #: the junctions (positions) an ideal pump draws from
        self.ideal_inlet = torch.zeros(0, dtype=torch.long)
        if pumps is None:
            return
        n_pipes, n_edges = self.n_pipes, self.edge_u.shape[0]
        column = torch.arange(n_edges)
        order = torch.zeros(n_edges, dtype=torch.long)
        for st in self.structures.values():
            lo = n_pipes + st.first
            # SWMM's link index: the file's order, the column order where it gives none
            order[lo : lo + len(st.names)] = (
                st.order * (n_edges + 1) + column[lo : lo + len(st.names)]
            )
        pump_cols = n_pipes + pumps.first + torch.arange(len(pumps.names))
        orifice_cols = (
            n_pipes + orifices.first + torch.arange(len(orifices.names))
            if orifices is not None
            else torch.zeros(0, dtype=torch.long)
        )
        self.pump_station = PumpStation(
            pumps.u, pump_cols, self.edge_u, self.edge_v, n_pipes, order, orifice_cols
        )
        #: per pump: the inlet node's position among the junctions
        self.pump_inlet = jpos[pumps.u]
        #: per pump: the inlet node is a storage unit
        self.pump_storage = self.is_storage[self.pump_inlet]
        # A PUMP1's x values are a wet-well volume: a plain junction inlet is given that
        # volume at its full depth, linear in the depth (link.c:1521-1527, node.c:251, 376)
        wells = torch.zeros(self.junction_idx.shape[0], dtype=F64)
        for p, j in zip(net.pumps, self.pump_inlet.tolist(), strict=True):
            if p.kind == "type1" and not bool(self.is_storage[j]):
                wells[j] = max(float(wells[j]), float(p.curve[0][-1]) / QCF)
        #: per junction: the full volume (ft3) a PUMP1 gives a non-storage inlet, else 0
        self.well_volume_ft3 = wells
        full = wells[self.pump_inlet]
        if self.storage_curves is not None:
            stored = self.storage_curves.volume(self.full_depth)[self.pump_inlet] / LCF**3
            full = torch.where(self.pump_storage, stored, full)
        #: per pump: its inlet node's full volume (ft3; node.c:251)
        self.pump_full_volume_ft3 = full
        ideal = [i for i, p in enumerate(net.pumps) if p.kind == "ideal"]
        self.ideal_inlet = self.pump_inlet[ideal]
        #: per pump: the startup and shutoff depths of its inlet (ft; 0: none)
        self.pump_on_ft = torch.tensor([p.startup_depth for p in net.pumps], dtype=F64) / LCF
        self.pump_off_ft = torch.tensor([p.shutoff_depth for p in net.pumps], dtype=F64) / LCF

    def check_pump_inlets(self, state: Mapping) -> None:
        """Refuse, BY NAME, an ideal pump whose inlet junction floods. SWMM's ideal pump takes
        the node's inflow PLUS its overflow (`pump_getInflow`, link.c:1572-1573), a coupling
        of the flooding loss to the pump this implementation does not model (the pump takes
        the inflow alone), so the run stops rather than report a different flood."""
        if self.ideal_inlet.numel() == 0:
            return
        depth = state["sewer.junction_depth"][..., self.ideal_inlet]
        if bool((depth >= self.flood_depth[self.ideal_inlet] - 1e-9).any()):
            bad = sorted(
                {
                    self.junction_names[int(j)]
                    for j in self.ideal_inlet[
                        (depth >= self.flood_depth[self.ideal_inlet] - 1e-9)
                        .reshape(-1, self.ideal_inlet.numel())
                        .any(0)
                    ]
                }
            )
            raise RuntimeError(
                f"DynamicWaveHydraulics: the inlet junction(s) {bad} of an ideal pump flood; "
                f"SWMM's ideal pump also pumps the node's overflow, which is not modelled"
            )

    def _node_volume_ft3(self, heads: Tensor) -> Tensor:
        """Each junction's volume (ft3) at full-node `heads` (m), SWMM's ``Node.newVolume``: a
        storage unit's curve, a plain junction's linear share of its PUMP1 wet-well volume
        (`node_getVolume`, node.c:362-379), else 0."""
        depth_m = torch.clamp(
            heads[..., self.junction_idx] - self.node_invert[self.junction_idx], min=0.0
        )
        safe = torch.where(self.full_depth > 0.0, self.full_depth, torch.ones_like(depth_m))
        well = torch.where(
            depth_m >= self.flood_depth, self.well_volume_ft3, self.well_volume_ft3 * depth_m / safe
        )  # dynwave.c:783
        well = torch.where(self.full_depth > 0.0, well, torch.zeros_like(well))
        if self.storage_curves is None:
            return well
        return torch.where(self.is_storage, self._storage_volume(heads) / LCF**3, well)

    # ------------------------------------------------------------------ geometry
    def _rebuild_geometry(self) -> None:
        opts = self.options
        factor = None
        if opts.lengthening_step > 0.0:  # link.c:1105-1108
            route = (
                opts.routing_step
                if opts.lengthening_routing_step is None
                else opts.lengthening_routing_step
            )
            step = min(route, opts.lengthening_step)  # link.c:1248
            factor = lengthening_factor(
                self.diameter,
                self.roughness,
                self.slope,
                self.length,
                step,
                sections=self.sections,
                force_main_equation=opts.force_main_equation,
            )
        self.geo = ConduitGeometry.from_si(
            self.diameter,
            self.roughness,
            self.slope,
            self.length,
            self.node_invert[self.u],
            self.node_invert[self.v],
            self.offset1,
            self.offset2,
            self.is_outfall[self.u],
            self.is_outfall[self.v],
            barrels=self.barrels,
            length_factor=factor,
            sections=self.sections,
            force_main_equation=opts.force_main_equation,
            losses=self.losses,
            transect_factor=self.transect_factor,
            culverts=self.culverts,
        )
        if self.pipe_losses:  # link.c:1359-1378, `losses.py`
            fields: dict = {}
            if self._loss_evap is not None:
                fields["loss_evap"] = self._loss_evap
            if self._seep_rate is not None:
                geo = self.geo
                kinds = [] if geo.xsect is None else geo.xsect.kinds
                rect = torch.tensor([k == "RECT_CLOSED" for k in kinds], dtype=torch.bool)
                fields.update(
                    seep_rate=self._seep_rate,
                    seep_depth=seepage_depth_limit(geo),
                    seep_rect=rect if bool(rect.any()) else None,
                )
            self.geo = replace(self.geo, **fields)

    def set_roughness(self, i: int, value) -> None:
        """Set Manning's n (s m^(-1/3)) of pipe `i` to `value`, which may be a tensor that
        requires grad; the geometry is rebuilt so the gradient reaches it. The other pipes'
        n are detached, so only the latest call's `value` carries a gradient."""
        value = torch.as_tensor(value, dtype=F64).reshape(1)
        self.roughness = torch.cat(
            [self.roughness[:i].detach(), value, self.roughness[i + 1 :].detach()]
        )
        self._rebuild_geometry()

    # ------------------------------------------------------------------- helpers
    def _inflow(self, drivers: Mapping) -> Tensor:
        try:
            inflow = drivers["inflow"]
        except KeyError as exc:
            raise KeyError(
                "DynamicWaveHydraulics: driver 'inflow' (m3/s, full-node lateral "
                "inflow) is required"
            ) from exc
        if not bool(torch.isfinite(inflow).all()):
            bad = ~torch.isfinite(inflow).reshape(-1, inflow.shape[-1]).all(0)
            names = [self.net.nodes[i] for i in bad.nonzero().flatten().tolist()]
            raise ValueError(f"DynamicWaveHydraulics: non-finite inflow at {names}")
        at_outfalls = inflow[..., self.outfall_idx]
        if bool((at_outfalls != 0).any()):
            bad = (at_outfalls != 0).reshape(-1, len(self.outfall_names)).any(0)
            names = [self.outfall_names[i] for i in bad.nonzero().flatten().tolist()]
            raise ValueError(
                f"DynamicWaveHydraulics: inflow at outfall(s) {names} must be 0; an outfall "
                f"head is set by its conduit, not by a node balance"
            )
        return inflow

    def _loss_inputs(self, state: Mapping, drivers: Mapping | None) -> LossInputs | None:
        """What the conduits' evaporation and seepage read (`conduit_terms`): the climate
        drivers (`losses.EVAP_DRIVER`, `HYDCON_DRIVER`) and the carried link depths; ``None``
        for a network without conduit losses or a query given no drivers."""
        if not self.pipe_losses or drivers is None:
            return None
        for key in (EVAP_DRIVER, HYDCON_DRIVER):
            if key not in drivers:
                raise KeyError(
                    f"DynamicWaveHydraulics: driver {key!r} is required: the network has "
                    f"conduits that evaporate or seep (`simulate_dynamic_wave` sets it each "
                    f"step from the file's climate)"
                )
        evap = torch.as_tensor(drivers[EVAP_DRIVER], dtype=F64) / LCF
        hydcon = torch.as_tensor(drivers[HYDCON_DRIVER], dtype=F64)
        return LossInputs(evap, hydcon, state["sewer.pipe_depth"] / LCF)

    def _storage_loss(self, drivers: Mapping | None) -> Tensor | None:
        """The storage units' loss (m3/s) at every node from the driver
        `losses.STORAGE_DRIVER` (one per junction); ``None`` for a network without."""
        if self.storage_losses is None or drivers is None:
            return None
        if STORAGE_DRIVER not in drivers:
            raise KeyError(
                f"DynamicWaveHydraulics: driver {STORAGE_DRIVER!r} (m3/s per junction) is "
                f"required: the network has storage units that evaporate or exfiltrate "
                f"(`simulate_dynamic_wave` sets it each step; see `storage_loss`)"
            )
        loss = torch.as_tensor(drivers[STORAGE_DRIVER], dtype=F64)
        full = torch.zeros(loss.shape[:-1] + self.node_invert.shape, dtype=F64)
        return full.index_copy(-1, self.junction_idx, loss)

    def _conduit_loss_nodes(
        self, terms: ConduitTerms, *, seepage_only: bool = False
    ) -> Tensor | None:
        """The rate (m3/s) the conduits' evaporation and seepage take from every node
        (`dynwave.c::updateNodeFlows`, dynwave.c:555-572): the conduit's rate times its
        barrels, half from each end, or all from the end that is not an outfall; ``None``
        where the conduits lose nothing. With `seepage_only` the seepage part alone, the
        water that takes its dissolved mass with it (`_quality_volume`)."""
        if terms.loss_rate is None:
            return None
        rate = (terms.seep_loss_rate if seepage_only else terms.loss_rate) * QCF
        u_out, v_out = self.is_outfall[self.u], self.is_outfall[self.v]
        half = torch.where(u_out | v_out, 1.0, 0.5)
        at_u = torch.where(u_out, 0.0, half)
        at_v = torch.where(v_out, 0.0, half)
        full = torch.zeros(rate.shape[:-1] + self.node_invert.shape, dtype=F64)
        return full.index_add(-1, self.u, rate * at_u).index_add(-1, self.v, rate * at_v)

    def reset_losses(self) -> None:
        """Return the storage units' Green-Ampt exfiltration states to the start of a run
        (`simulate_dynamic_wave` does at its start; a continuation call restarts them)."""
        if self.storage_losses is not None:
            self.storage_losses.reset()

    def storage_loss(self, state: Mapping, dt: float, climate) -> Tensor | None:
        """The loss rate (m3/s, one per junction) of the storage units that evaporate or
        exfiltrate over a routing step of `dt` s that starts at `state` (``None``: the network
        has none), for the driver `losses.STORAGE_DRIVER`. `climate` is a `losses.ClimateValues`.
        SWMM computes it once per routing step from the step-start depth and volume
        (routing.c:363-365, `StorageLosses.rates`); the rate carries gradients through that
        depth. A unit with a positive IMDmax advances its Green-Ampt state by this call, so call
        it once per step, in order (`simulate_dynamic_wave` does)."""
        if self.storage_losses is None:
            return None
        depth_ft = state["sewer.junction_depth"] / LCF
        return self.storage_losses.rates(depth_ft, dt, climate) * QCF

    def _terms(
        self,
        state: Mapping,
        dt: float,
        hold: tuple[Tensor, Tensor] | None = None,
        flow_depths: tuple[Tensor, Tensor] | None = None,
        drivers: Mapping | None = None,
    ) -> ConduitTerms:
        heads = state[f"{self.layer}.phi"]
        q = state[f"{self.layer}.q"][..., : self.n_pipes]
        # SWMM's node depth is never negative (dynwave.c:743); the stiff bed lets a dry
        # junction's head sit a hair below its invert.
        depth_ft = torch.clamp(heads - self.node_invert, min=0.0) / LCF
        return conduit_terms(
            self.geo,
            depth_ft[..., self.u],
            depth_ft[..., self.v],
            q / QCF,
            state["sewer.pipe_flow"] / QCF,
            state["sewer.mid_area"] / _AREA_SI,
            dt,
            damping=self.options.inertial_damping,
            normal_flow_limited=self.options.normal_flow_limited,
            surcharge_method=self.options.surcharge_method,
            hold1=None if hold is None else hold[0],
            hold2=None if hold is None else hold[1],
            flow_depths=flow_depths,
            loss=self._loss_inputs(state, drivers),
        )

    def _depth_constants(self) -> tuple[Tensor, ...]:
        """The section constants of `_flow_depths`' joint evaluation: every pipe's, then
        each outfall pipe's again, ``(y_full, a_full, s_full, beta, critical_flows)``; cached
        on the geometry (rebuilt with it)."""
        cached = getattr(self, "_depth_cache", None)
        if cached is not None and cached[0] is self.geo:
            return cached[1]
        geo, op = self.geo, self._outfall_pipe
        if geo.xsect is None:
            consts = tuple(
                torch.cat([x, x[op]])
                for x in (geo.y_full, geo.a_full, geo.s_full, geo.beta, geo.critical_flows)
            )
        else:
            # Only a conduit with an offset reads its yN, yC for the flow class (zr > 0,
            # dwflow.c:327-411), and an outfall conduit's are the outfall head's. So the
            # sections of those conduits, then of each outfall pipe again (its bumped flow),
            # and their betas.
            wanted = (self.offset1 > 0.0) | (self.offset2 > 0.0)
            wanted[op] = True
            need = wanted.nonzero().flatten()
            pick = torch.cat([need, op])
            consts = (geo.xsect.take(pick), geo.beta[pick], need)
        self._depth_cache = (geo, consts)
        return consts

    def _flow_depths(self, q: Tensor) -> dict[str, Tensor]:
        """SWMM's normal and critical depths (ft, one barrel's, `normal_depth_ft`,
        `critical_depth`) for one pass, in one evaluation: ``"normal"``/``"critical"`` at
        each pipe's fed flow `q` (m3/s, total; what `conduit_terms` classifies on, and the
        outfall depth's yN/yC, link.c:759-764), ``"normal_bumped"``/``"critical_bumped"``
        at each outfall pipe's flow bumped by ``"step"`` (m3/s; `_switch_slope`'s forward
        difference)."""
        n, op = self.n_pipes, self._outfall_pipe
        q_abs = q.abs()
        step = 1e-6 * torch.clamp(q_abs[..., op], min=1e-3)
        per_barrel = (q / QCF / self.geo.barrels).abs()  # dwflow.c:102
        bumped = ((q_abs[..., op] + step) / QCF / self.barrels[op]).abs()  # link.c:759
        flows = torch.cat([per_barrel, bumped], -1)
        if self.geo.xsect is None:
            y_full, a_full, s_full, beta, stations = self._depth_constants()
            y_norm = normal_depth_ft(flows, y_full, a_full, s_full, beta)
            y_crit = critical_depth(flows, y_full, a_full, stations)
        else:
            xsect, beta, need = self._depth_constants()
            pick = torch.cat([need, torch.arange(n, n + op.shape[0])])
            f_pick = flows[..., pick]
            y_norm = torch.zeros_like(flows).index_copy(-1, pick, xsect.normal_depth(f_pick, beta))
            y_crit = torch.zeros_like(flows).index_copy(-1, pick, xsect.critical_depth(f_pick))
        return {
            "normal": y_norm[..., :n],
            "critical": y_crit[..., :n],
            "normal_bumped": y_norm[..., n:],
            "critical_bumped": y_crit[..., n:],
            "step": step,
        }

    def _junction_depth_ft(self, heads: Tensor) -> Tensor:
        """The junction depths (ft, >= 0) at full-node `heads` (m), SWMM's (dynwave.c:743)."""
        jidx = self.junction_idx
        return torch.clamp(heads[..., jidx] - self.node_invert[jidx], min=0.0) / LCF

    def _storage_area_ft2(self, heads: Tensor) -> Tensor:
        """Each junction's own storage area (ft2; 0 at a plain junction) at `heads` (m):
        `node_getSurfArea` (node.c:383-396), the curve in m and m2 (node.c:997-1017)."""
        depth_ft = self._junction_depth_ft(heads)
        if self.storage_curves is None:
            return torch.zeros_like(depth_ft)
        return self.storage_curves.area(depth_ft * LCF) / LCF**2  # node.c:1017

    def _storage_volume(self, heads: Tensor) -> Tensor:
        """Each junction's stored volume (m3; 0 at a plain junction, as SWMM's junction
        volume, node.c:362-379) at `heads` (m): `node_getVolume`, capped at the full volume
        at or above the full depth (node.c:943-945)."""
        depth_ft = self._junction_depth_ft(heads)
        if self.storage_curves is None:
            return torch.zeros_like(depth_ft)
        return self.storage_curves.volume(depth_ft * LCF)

    def _drop_switch(
        self,
        state: Mapping,
        terms: ConduitTerms,
        net_inflow: Tensor,
        dt: float,
        storage_ft2: Tensor,
    ) -> dict[str, Tensor]:
        """The drop-end area switch at each junction (`JunctionStorage`, the tie rule), from
        the fed state and one pass's `terms`. Per junction: the threshold head ``"head"`` H*
        (m) of the attached drop end whose threshold is nearest the fed head; the storage
        areas just ``"below"`` and just ``"above"`` it (m2, SWMM's area floor applied);
        ``"applies"``, the threshold lies above the step-start head (the jump in the
        withdrawal is then upward), a storage unit's own area `storage_ft2` (ft2) being on
        both sides; ``"held"``, the fed net inflow `net_inflow` (m3/s) lies
        inside that jump at H*, the junction being on the threshold. Per pipe end:
        ``"hold1"``/``"hold2"``, at the chosen end of a held junction the fraction theta of
        the jump at which the net inflow lies (0 at its bottom, 1 at its top), -1 elsewhere
        (`conduit_terms`)."""
        geo = self.geo
        nodes = torch.cat([self.u, self.v])
        n = self.node_invert.shape[-1]
        heads = state[f"{self.layer}.phi"]
        z = torch.cat([geo.invert1 + geo.offset1, geo.invert2 + geo.offset2])
        depth = torch.cat([terms.drop_depth1, terms.drop_depth2], -1)
        finite = torch.isfinite(depth) & ~self.is_outfall[nodes]
        jidx = self.junction_idx
        if not bool(finite.any()):
            # no drop end has a threshold: no junction switches (the general path's values)
            batch = depth.shape[:-1]
            surf = torch.zeros(batch + (n,), dtype=F64)
            surf = surf.index_add(-1, self.u, terms.surface_area1)
            surf = surf.index_add(-1, self.v, terms.surface_area2)[..., jidx] + storage_ft2
            area = torch.clamp(surf, min=self.min_area_ft2) * _AREA_SI
            start = (self.node_invert[jidx] + state["sewer.junction_depth"]).expand(area.shape)
            no = torch.zeros(area.shape, dtype=torch.bool)
            hold = torch.full(depth.shape, -1.0, dtype=F64)
            p = self.u.shape[-1]
            return {
                "head": start,
                "below": area,
                "above": area,
                "applies": no,
                "held": no,
                "hold1": hold[..., :p],
                "hold2": hold[..., p:],
            }
        head_thr = torch.where(
            finite,
            (z + torch.where(finite, depth, torch.zeros_like(depth))) * LCF,
            torch.zeros_like(depth),
        )
        batch = head_thr.shape[:-1]
        index = nodes.expand(batch + nodes.shape)
        inf = torch.full(batch + (n,), torch.inf, dtype=F64)
        dist = torch.where(
            finite, (heads[..., nodes] - head_thr).abs(), torch.full_like(head_thr, torch.inf)
        )
        nearest = inf.scatter_reduce(-1, index, dist, "amin")
        chosen = finite & (dist == nearest[..., nodes])
        # an exact distance tie (two ends with one threshold head) takes the lowest end index
        order = torch.arange(nodes.shape[-1]).expand(index.shape)
        ranked = torch.where(chosen, order, torch.full_like(order, nodes.shape[-1]))
        first = torch.full(batch + (n,), nodes.shape[-1], dtype=torch.long)
        first = first.scatter_reduce(-1, index, ranked, "amin")
        chosen = chosen & (order == first[..., nodes])

        def pick(values: Tensor, empty: float) -> Tensor:
            base = torch.full(batch + (n,), empty, dtype=F64)
            masked = torch.where(chosen, values, torch.full_like(values, empty))
            return base.scatter_reduce(-1, index, masked, "amax")

        jidx = self.junction_idx
        h_star = pick(head_thr, -torch.inf)[..., jidx]
        jump = pick(torch.cat([terms.drop_area1, terms.drop_area2], -1), 0.0)[..., jidx]
        own = pick(torch.cat([terms.surface_area1, terms.surface_area2], -1), 0.0)[..., jidx]
        above = (
            pick(torch.cat([terms.drop_above1, terms.drop_above2], -1).to(F64), 0.0)[..., jidx]
            > 0.5
        )
        surf = torch.zeros(batch + (n,), dtype=F64)
        surf = surf.index_add(-1, self.u, terms.surface_area1)
        surf = surf.index_add(-1, self.v, terms.surface_area2)[..., jidx] + storage_ft2
        rest = surf - own
        lo = torch.clamp(torch.where(above, rest, surf), min=self.min_area_ft2) * _AREA_SI
        hi = torch.clamp(torch.where(above, surf, rest + jump), min=self.min_area_ft2) * _AREA_SI
        has = torch.isfinite(h_star)
        head_start = self.node_invert[jidx] + state["sewer.junction_depth"]
        safe_star = torch.where(has, h_star, head_start)
        applies = has & (safe_star > head_start) & (hi > lo)
        rate2 = 2.0 / dt
        st_lo = rate2 * lo * (safe_star - head_start) - state["sewer.net_inflow"]
        st_hi = rate2 * hi * (safe_star - head_start) - state["sewer.net_inflow"]
        held = applies & (st_lo < net_inflow) & (net_inflow < st_hi)
        gap = torch.where(held, st_hi - st_lo, torch.ones_like(st_hi))
        theta = torch.where(held, (net_inflow - st_lo) / gap, torch.full_like(gap, -1.0))
        theta_node = torch.full(batch + (n,), -1.0, dtype=F64)
        theta_node[..., jidx] = theta
        hold = torch.where(chosen, theta_node[..., nodes], torch.full_like(head_thr, -1.0))
        p = self.u.shape[-1]
        return {
            "head": safe_star,
            "below": lo,
            "above": hi,
            "applies": applies,
            "held": held,
            "hold1": hold[..., :p],
            "hold2": hold[..., p:],
        }

    def _structure_terms(
        self,
        heads: Tensor,
        state: Mapping | None = None,
        inflow: Tensor | None = None,
        dt: float | None = None,
        terms: ConduitTerms | None = None,
        storage_ft2: Tensor | None = None,
    ) -> tuple[dict, Tensor]:
        """The regulators and pumps at full-node `heads` (m): per kind ``(StructureFlow,
        slope)`` (ft units: SWMM's flow and its ``dqdh``, an outlet's a central difference,
        `structures.outlet_dqdh`), and every node's regulator surface area (ft2):
        `findNonConduitSurfArea` (dynwave.c:503-524), an orifice's ``surfArea / 2`` at each
        end (weirs, outlets and pumps none), zeroed at an UP_CRITICAL first end, a DN_CRITICAL
        second end and at a storage unit.

        With link settings (`state` carries ``"sewer.setting"``) each device is at its
        setting, a closed orifice keeping the end areas it last had
        (``"sewer.orifice_hold"``: SWMM's ``Orifice.surfArea`` and flow class are not touched
        while ``link_getInflow`` returns 0, link.c:550). A pump (`pumps.pump_curve_flow`)
        also reads the step start in `state`, the lateral `inflow` (m3/s), the step `dt`, the
        pass's conduit `terms` and the junctions' own `storage_ft2`: its limit by the water
        at its inlet (`pumps.mod_pump_flow`) and an ideal pump's flow are those of the
        inlet's partial sums in the trial (`pumps.PumpStation`)."""
        inv = self.node_invert
        h_ft = (inv + torch.clamp(heads - inv, min=0.0)) / LCF  # dynwave.c:743
        z_ft = inv / LCF
        area = torch.zeros(heads.shape[:-1] + inv.shape[-1:], dtype=F64)
        found: dict = {}
        setting = None if state is None else state.get("sewer.setting")
        ends = None
        for kind, s in self.structures.items():
            h1, h2 = h_ft[..., s.u], h_ft[..., s.v]
            z1, z2 = z_ft[s.u], z_ft[s.v]
            crest = z1 + s.offset1  # link.c:1865
            gates = (s.block_forward, s.block_reverse)
            k = None if setting is None else setting[..., s.first : s.first + len(s.names)]
            if kind == "orifice":
                params = s.params if k is None else s.params.at_setting(k)
                flow = orifice_flow(params, h1, h2, z1, z2, crest, *gates)
                slope = flow.dqdh
                half = flow.surf_area / 2.0  # dynwave.c:511
                end1 = torch.where(
                    (flow.flow_class == UP_CRITICAL) | self.node_storage[s.u],
                    torch.zeros_like(half),
                    half,
                )  # dynwave.c:518-520
                end2 = torch.where(
                    (flow.flow_class == DN_CRITICAL) | self.node_storage[s.v],
                    torch.zeros_like(half),
                    half,
                )  # dynwave.c:521-523
                if k is not None:
                    hold = state["sewer.orifice_hold"] / _AREA_SI
                    n = len(s.names)
                    shut = k <= 0.0
                    end1 = torch.where(shut, hold[..., :n], end1)
                    end2 = torch.where(shut, hold[..., n:], end2)
                area = area.index_add(-1, s.u, end1).index_add(-1, s.v, end2)
                ends = (end1, end2)
            elif kind == "weir":
                params = s.params if k is None else s.params.at_setting(k)
                flow = weir_flow(params, h1, h2, z1, z2, crest, *gates)
                slope = flow.dqdh
            elif kind == "outlet":
                flow = outlet_flow(s.params, h1, h2, z1, z2, crest, *gates, setting=k)
                slope = outlet_dqdh(s.params, h1, h2, z1, z2, crest, *gates, setting=k)
            else:
                flow, slope = self._pump_flow(
                    s, k, heads, h1, h2, state, inflow, dt, terms, storage_ft2, ends
                )
            found[kind] = (flow, slope)
        return found, area

    def _pump_flow(
        self,
        s: _Structures,
        k: Tensor,
        heads: Tensor,
        h1: Tensor,
        h2: Tensor,
        state: Mapping,
        inflow: Tensor,
        dt: float,
        terms: ConduitTerms,
        storage_ft2: Tensor,
        ends: tuple | None,
    ):
        """The pumps' `StructureFlow` and slope (cfs, cfs/ft) at `heads`, the pumps' settings
        `k`, the previous pass's flows in `state` and the conduit `terms` of the pass:
        ``pump_getInflow`` then ``getModPumpFlow`` (`pumps`), the node sums those of the
        inlet before the pump's own turn in the trial (`pumps.PumpStation`)."""
        ps, st = s.params, self.pump_station
        q_all = state[f"{self.layer}.q"] / QCF
        in_p, out_p = st.inflow_outflow(q_all, inflow / QCF)
        n_nodes = self.node_invert.shape[0]
        conduit_area = torch.zeros(heads.shape[:-1] + (n_nodes,), dtype=F64)
        conduit_area = conduit_area.index_add(-1, self.u, terms.surface_area1).index_add(
            -1, self.v, terms.surface_area2
        )  # dynwave.c:545-546
        own = storage_ft2[..., self.pump_inlet]
        first, second = (None, None) if ends is None else ends
        surf = st.surface_area(own, conduit_area[..., s.u], first, second)
        jinv = self.node_invert[self.junction_idx]
        depth_ft = torch.clamp(heads[..., self.junction_idx] - jinv, min=0.0) / LCF
        volume_ft3 = self._node_volume_ft3(heads)
        start_depth = state["sewer.junction_depth"]
        start_heads = jinv + start_depth
        q_curve, dqdh = pump_curve_flow(
            ps, k, depth_ft[..., self.pump_inlet], volume_ft3[..., self.pump_inlet], h1, h2
        )
        q = torch.where(ps.kind == IDEAL_PUMP, in_p * k, q_curve)  # link.c:1572
        q = mod_pump_flow(
            ps.kind,
            q,
            self.pump_storage,
            self.pump_full_volume_ft3,
            in_p,
            out_p,
            state["sewer.net_inflow"][..., self.pump_inlet] / QCF,
            start_depth[..., self.pump_inlet] / LCF,
            self._node_volume_ft3(start_heads)[..., self.pump_inlet],
            surf,
            dt,
        )
        q = torch.where(k == 0.0, torch.zeros_like(q), q)  # link.c:550
        by_head = (ps.kind == TYPE3_PUMP) | (ps.kind == TYPE5_PUMP)
        slope = torch.where(
            by_head & (k != 0.0), torch.clamp(dqdh, min=0.0), torch.zeros_like(dqdh)
        )
        zero = torch.zeros_like(q)
        return StructureFlow(q, slope, zero.long(), zero, zero), slope

    def orifice_end_areas(self, state: Mapping) -> tuple[Tensor, Tensor]:
        """The end areas (ft2) the orifices give their first and second nodes at `state`'s
        heads and settings, as `_structure_terms` sums them (zero at a UP_ or DN_CRITICAL
        end and at a storage unit): the values a closing orifice keeps."""
        s = self.structures["orifice"]
        inv = self.node_invert
        heads = state[f"{self.layer}.phi"]
        h_ft = (inv + torch.clamp(heads - inv, min=0.0)) / LCF
        z_ft = inv / LCF
        k = state["sewer.setting"][..., s.first : s.first + len(s.names)]
        z1, z2 = z_ft[s.u], z_ft[s.v]
        flow = orifice_flow(
            s.params.at_setting(k),
            h_ft[..., s.u],
            h_ft[..., s.v],
            z1,
            z2,
            z1 + s.offset1,
            s.block_forward,
            s.block_reverse,
        )
        half = flow.surf_area / 2.0
        end1 = torch.where(
            (flow.flow_class == UP_CRITICAL) | self.node_storage[s.u], torch.zeros_like(half), half
        )
        end2 = torch.where(
            (flow.flow_class == DN_CRITICAL) | self.node_storage[s.v], torch.zeros_like(half), half
        )
        return end1, end2

    def _surcharged(self, heads: Tensor) -> Tensor:
        """EXTRAN's surcharge test on the junction heads `heads` (m, full-node): depth above
        a positive crown (`dynwave.c:690`), at a storage unit with a SurDepth depth above its
        full depth (`dynwave.c:683-687`), as a bool per junction."""
        depth_ft = self._junction_depth_ft(heads)
        if self.options.surcharge_method != "extran":
            return torch.zeros_like(depth_ft, dtype=torch.bool)
        at_ft = torch.where(self.is_storage, self.full_depth / LCF, self.crown_ft)
        return self.surchargeable & (depth_ft > at_ft)

    def _carried(
        self,
        state: Mapping,
        terms: ConduitTerms,
        inflow: Tensor,
        storage_loss: Tensor | None = None,
    ) -> State:
        heads = state[f"{self.layer}.phi"]
        q = state[f"{self.layer}.q"]
        jidx = self.junction_idx
        n = self.node_invert.shape[-1]
        batch = broadcast_shapes(q.shape[:-1], inflow.shape[:-1])
        through = torch.zeros(batch + (n,), dtype=F64)
        q_b = q.expand(batch + q.shape[-1:])
        # every link's flow, conduits and regulators (dynwave.c:528-541, 382-412)
        through = through.index_add(-1, self.edge_v, q_b).index_add(-1, self.edge_u, -q_b)
        net_inflow = inflow + through  # dynwave.c:528-541
        conduit_loss = self._conduit_loss_nodes(terms)
        if conduit_loss is not None:  # dynwave.c:555-572
            net_inflow = net_inflow - conduit_loss
        if storage_loss is not None:  # dynwave.c:320
            net_inflow = net_inflow - storage_loss
        carried = {
            "sewer.junction_depth": torch.clamp(heads[..., jidx] - self.node_invert[jidx], min=0.0),
            "sewer.pipe_flow": q[..., : self.n_pipes],
            "sewer.mid_area": terms.mid_area * _AREA_SI,
            "sewer.net_inflow": net_inflow[..., jidx],
        }
        if self.pipe_losses:  # the next step's Link.oldDepth
            carried["sewer.pipe_depth"] = terms.depth * LCF
        if self.controlled:  # the link settings only change between steps
            for key in CONTROL_KEYS:
                carried[key] = state[key]
        return carried

    def outfall_stage(self, t: float, series: Mapping | None = None) -> Tensor:
        """Every outfall's stage elevation (m, shape ``(n_outfalls,)``) `t` s into the run:
        a TIDAL one's from its curve (`tidal_stage`), a TIMESERIES one's from `series[name]`
        (a stage in m, or a function of `t` returning one), a FIXED one's its own stage, the
        others' their invert (unused). This is the ``"outfall_stage"`` driver of a step
        whose END is at `t` (SWMM sets the outfall depth with the routing clock already
        advanced: `routing.c:301-302` before `routeFlow`, node.c:1449, 1456)."""
        series = {} if series is None else series
        stage = []
        for o in self._outfalls:
            if o.kind == "tidal":
                value = tidal_stage(o.tide, t)
            elif o.kind == "timeseries":
                source = series[o.name]
                value = float(source(t) if callable(source) else source)
                if not math.isfinite(value):
                    raise ValueError(
                        f"DynamicWaveHydraulics: outfall_stage of timeseries outfall "
                        f"{o.name!r} is {value!r} at t={t} s; it must be finite (m elevation)"
                    )
            else:
                value = o.stage if o.stage is not None else o.invert
            stage.append(value)
        return torch.tensor(stage, dtype=F64)

    def check_outfall_stage(self, series: Mapping | None) -> dict:
        """`series` as `outfall_stage` takes it: ``{timeseries outfall name: stage in m or
        function of t}``, covering every TIMESERIES outfall and nothing else (a tidal
        outfall reads its curve, the others their own stage). Returns it as a dict."""
        series = {} if series is None else dict(series)
        wanted = {o.name for o in self._outfalls if o.kind == "timeseries"}
        kinds = {o.name: o.kind for o in self._outfalls}
        for name in series:
            if name not in wanted:
                what = (
                    "is not an outfall"
                    if name not in kinds
                    else f"is a {kinds[name]} outfall, whose stage is "
                    + ("its tide curve's" if kinds[name] == "tidal" else "not time-varying")
                )
                raise ValueError(
                    f"DynamicWaveHydraulics: outfall_stage names {name!r}, which {what}; it "
                    f"takes the timeseries outfalls {sorted(wanted)}"
                )
        missing = sorted(wanted - set(series))
        if missing:
            raise ValueError(
                f"DynamicWaveHydraulics: timeseries outfall(s) {missing} need an "
                f"outfall_stage (m elevation, or a function of t in s) each"
            )
        return series

    def _stage_ft(self, drivers: Mapping | None) -> Tensor:
        """Each outfall's stage (ft): its own stage, a TIDAL or TIMESERIES outfall's the
        ``"outfall_stage"`` driver's (m, ``(..., n_outfalls)``)."""
        if not bool(self.outfall_staged.any()):
            return self.outfall_stage_ft
        if drivers is None or "outfall_stage" not in drivers:
            raise KeyError(
                f"DynamicWaveHydraulics: driver 'outfall_stage' (m elevation, one per "
                f"outfall) is required by outfall(s) "
                f"{[o.name for o in self._outfalls if o.kind in _STAGED_KINDS]}; "
                f"simulate_dynamic_wave and build_model set it"
            )
        given = torch.as_tensor(drivers["outfall_stage"], dtype=F64)
        if given.shape[-1] != len(self._outfalls):
            raise ValueError(
                f"DynamicWaveHydraulics: outfall_stage must have one value per outfall "
                f"({len(self._outfalls)}), got shape {tuple(given.shape)}"
            )
        if not bool(torch.isfinite(given[..., self.outfall_staged]).all()):
            bad = [
                o.name
                for o, k in zip(self._outfalls, self.outfall_staged.tolist(), strict=True)
                if k
            ]
            raise ValueError(f"DynamicWaveHydraulics: non-finite outfall_stage at {bad}")
        return torch.where(self.outfall_staged, given / LCF, self.outfall_stage_ft)

    def _outfall_heads(
        self,
        q: Tensor | None,
        stage_ft: Tensor | None = None,
        depths: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        """`link.c::link_setOutfallDepth` + `node.c::outfall_setOutletDepth` (link.c:728-766,
        node.c:1413-1492), from each outfall conduit's flow `q` (m3/s, the pipes' columns)
        and the outfalls' stages `stage_ft` (ft, `_stage_ft`; default the static ones):
        heads (m). `depths` is ``(yN, yC)`` (ft, per outfall) of those flows when the caller
        has them (`_flow_depths`; `q` is then not read). An outfall on a regulator takes
        yN = yC = 0. FIXED, TIDAL and TIMESERIES outfalls share the stage rule
        (node.c:1469-1490); they differ only in the stage."""
        op = self._outfall_pipe
        geo = self.geo
        if depths is None:
            if geo.xsect is None:
                q_ft = (q[..., op] / QCF / self.barrels[op]).abs()  # link.c:759
                yf, af = geo.y_full[op], geo.a_full[op]
                depths = (
                    normal_depth_ft(q_ft, yf, af, geo.s_full[op], geo.beta[op]),
                    critical_depth(q_ft, yf, af, geo.critical_flows[op]),
                )
            else:
                q_ft = (q[..., : self.n_pipes] / QCF / self.barrels).abs()
                depths = (geo.normal_depth(q_ft)[..., op], geo.critical_depth(q_ft)[..., op])
        y_norm, y_crit = depths
        # a regulator's outfall: yNorm = yCrit = 0 (link.c:753-765)
        reg = self.outfall_on_structure
        y_norm = torch.where(reg, torch.zeros_like(y_norm), y_norm)
        y_crit = torch.where(reg, torch.zeros_like(y_crit), y_crit)
        z = self.outfall_offset_ft
        zero = torch.zeros_like(y_norm)
        free = torch.where(z > 0.0, zero, torch.minimum(y_norm, y_crit))  # node.c:1431
        normal = torch.where(z > 0.0, zero, y_norm)  # node.c:1436
        invert = self.node_invert[self.outfall_idx] / LCF
        stage = self.outfall_stage_ft if stage_ft is None else stage_ft
        yc = torch.minimum(y_crit, y_norm)  # node.c:1469
        fixed = torch.where(
            yc + z + invert < stage,
            (stage - invert).expand_as(yc),  # node.c:1473
            torch.where(
                z > 0.0,
                torch.where(
                    stage < invert + z, torch.clamp(stage - invert, min=0.0).expand_as(yc), z + yc
                ),  # node.c:1481-1485
                yc,
            ),
        )  # node.c:1490
        kind = self.outfall_kind
        depth = torch.where(
            kind == 0, free, torch.where(kind == 1, normal, fixed)
        )  # kinds >= 2 are staged
        return self.node_invert[self.outfall_idx] + depth * LCF

    def _wall_cap(self, terms: ConduitTerms, area_ft2: Tensor, surf: Tensor, dt: float) -> Tensor:
        """``S_max`` (m2/s, per pipe): `K_SWITCH` times the smaller end junction's grounding
        (storage slope ``2 A_s/dt`` plus its conduits' conveyance), the cap on a wall's slope
        (`_switch_slope`) and on the culvert cap's."""
        k_si = terms.conveyance * (QCF / LCF)
        ground = torch.zeros_like(surf).index_add(-1, self.u, k_si).index_add(-1, self.v, k_si)
        ground = ground.index_add(-1, self.junction_idx, 2.0 / dt * area_ft2 * _AREA_SI)
        ground = torch.where(self.is_outfall, torch.full_like(ground, torch.inf), ground)
        return K_SWITCH * torch.minimum(ground[..., self.u], ground[..., self.v])

    def _switch_slope(
        self,
        terms: ConduitTerms,
        area_ft2: Tensor,
        surf: Tensor,
        dt: float,
        stage_ft: Tensor,
        depths: Mapping,
    ) -> tuple[Tensor, Tensor]:
        """``(S, heads)``: the outfall heads at the fed flows (m, `_outfall_heads`, from the
        pass's `_flow_depths` `depths`, in one call with the bumped flows below) and the
        slope switch's wall slope S (m2/s, per pipe; `DynamicWaveConduit`): the
        linearised switching surface ``1/(c + 1/S_max)``. ``c`` (m per m3/s) is how far the
        lagged outfall depth at the conduit's downstream end moves per unit of its flow
        (`_outfall_heads`, a forward difference; 0 for other conduits): on the surface
        ``y1 = y2(q)`` the pass then sees the outfall depth follow the flow, as it does at
        the fixed point. An outfall at the conduit's UPSTREAM end gets no such term (there
        the surface would fall with the flow), so that conduit's S is ``S_max``: its
        switch stays exact at the fixed point but may take more passes to settle. ``S_max``
        is `K_SWITCH` times the smaller end junction's grounding (storage slope ``2 A_s/dt``
        plus its conduits' conveyance)."""
        s_max = self._wall_cap(terms, area_ft2, surf, dt)
        op = self._outfall_pipe
        step = depths["step"]
        # the heads at the fed and the bumped flows, in one evaluation
        heads = self._outfall_heads(
            None,
            stage_ft,
            (
                torch.stack([depths["normal"][..., op], depths["normal_bumped"]]),
                torch.stack([depths["critical"][..., op], depths["critical_bumped"]]),
            ),
        )
        rise = (heads[1] - heads[0]) / step
        rise = torch.where(
            self.outfall_at_v & ~self.outfall_on_structure,
            torch.clamp(rise, min=0.0),
            torch.zeros_like(rise),
        )
        compliance = torch.zeros_like(s_max).index_add(
            -1, op, rise.expand(s_max.shape[:-1] + rise.shape[-1:])
        )
        return 1.0 / (compliance + 1.0 / s_max), heads[0]

    # ------------------------------------------------------------------ protocol
    def __call__(
        self, state: Mapping, drivers: Mapping, ctx: StepContext | None = None
    ) -> dict[str, Tensor]:
        """One pass's drivers (see the class docstring); a query (no `ctx`, or
        ``ctx.dt is None``) returns the carried and reporting keys only."""
        dt = None if ctx is None else ctx.dt
        inflow = self._inflow(drivers)
        storage_loss = self._storage_loss(drivers)
        heads = state[f"{self.layer}.phi"]
        drop = None
        regulators: dict = {}
        if dt is None:
            terms = self._terms(state, self.options.routing_step, drivers=drivers)
            out = self._carried(state, terms, inflow, storage_loss)
        else:
            terms, out, drop, regulators, storage_ft2, depths = self._pass_terms(
                state, inflow, dt, drivers, storage_loss
            )
        q_all = state[f"{self.layer}.q"]
        q = q_all[..., : self.n_pipes]
        depth_ft = terms.depth
        a_link = self.geo.area(depth_ft)
        moving = (depth_ft > _VELOCITY_MIN_DEPTH) & (a_link > FUDGE)  # link.c:834-840
        v_ft = (q / QCF / self.barrels) / torch.where(moving, a_link, torch.ones_like(a_link))
        out.update(
            {
                "sewer.q": q,
                "sewer.h": depth_ft * LCF,
                "sewer.v": torch.where(moving, v_ft, torch.zeros_like(v_ft)) * LCF,
                "sewer.V_wet": terms.volume * QCF,
                "sewer.surcharged": self._surcharged(heads).to(F64),
                "sewer.storage_volume": self._storage_volume(heads),
                **self._hydraulic_radius_depth(depth_ft),
            }
        )
        out.update(self._headspace(depth_ft * LCF, heads, drivers))
        if self.quality_layer is not None and dt is None:
            # a query: the transport control volumes at the state's own time
            volume = state["sewer.quality_volume"]
            out.update({"sewer.quality_volume": volume, f"{self.quality_layer}.capacity": volume})
        if dt is None:
            return out
        jidx = self.junction_idx
        n = self.node_invert.shape[-1]
        sources = inflow  # the lateral inflow less the conduits' and storage losses
        for loss in (self._conduit_loss_nodes(terms), storage_loss):
            if loss is not None:
                sources = sources - loss
        surf = torch.zeros(terms.surface_area1.shape[:-1] + (n,), dtype=F64)
        surf = surf.index_add(-1, self.u, terms.surface_area1)  # dynwave.c:582-583
        surf = surf.index_add(-1, self.v, terms.surface_area2)
        # the storage unit's own area plus its conduit ends' (not zeroed at a storage node,
        # dwflow.c:546-547; only a regulator's are, dynwave.c:520-523) and its regulators'
        # ends' (in `storage_ft2`, `_pass_terms`), then the floor
        area_ft2 = torch.clamp(
            surf[..., jidx] + storage_ft2, min=self.min_area_ft2
        )  # dynwave.c:670
        # conveyance the pass lags into c0 (other end pinned), per junction (dynwave.c:578)
        lagged = torch.zeros_like(surf).index_add(-1, self.u, terms.lagged_conveyance1)
        lagged = lagged.index_add(-1, self.v, terms.lagged_conveyance2)[..., jidx]
        anchor = lagged * (QCF / LCF) + K_ANCHOR * 2.0 / dt * area_ft2 * _AREA_SI
        switch = terms.slope_switch
        stage_ft = self._stage_ft(drivers)
        switch_slope, outfall_heads = self._switch_slope(
            terms, area_ft2, surf, dt, stage_ft, depths
        )
        # the drop switch's wall slope: K_SWITCH times the junction's grounding above it
        k_si = terms.conveyance * (QCF / LCF)
        sum_k = torch.zeros_like(surf).index_add(-1, self.u, k_si).index_add(-1, self.v, k_si)
        drop_slope = K_SWITCH * (2.0 / dt * drop["above"] + sum_k[..., jidx])
        drop_head = torch.where(
            drop["applies"], drop["head"], torch.full_like(drop["head"], torch.inf)
        )
        if self.storage.ponds:  # the ponding junctions' second line
            raw_ft2 = surf[..., jidx] + storage_ft2
            pond_area = (
                torch.where(
                    self.can_pond,
                    torch.clamp(raw_ft2 + self.pond_area_ft2, min=self.min_area_ft2),
                    area_ft2,
                )
                * _AREA_SI
            )  # dynwave.c:309-312
            out_pond = {
                "water.pond_area": pond_area,
                "water.pond_switch_slope": K_SWITCH * (2.0 / dt * pond_area + sum_k[..., jidx]),
            }
        else:
            out_pond = {}
        out.update(
            {
                f"{self.layer}.sources": sources,
                f"{self.layer}.phi_boundary": outfall_heads,
                "water.flow_offset": terms.flow_offset * QCF,
                "water.conveyance": terms.conveyance * (QCF / LCF),
                "water.normal_flow": torch.where(
                    switch, terms.switch_normal_flow, terms.normal_flow
                )
                * QCF,
                "water.limited": (terms.limited & ~switch).to(F64),
                "water.slope_switch": switch.to(F64),
                "water.switch_drop": terms.switch_drop * LCF,
                "water.switch_slope": torch.where(
                    switch, switch_slope, torch.zeros_like(switch_slope)
                ),
                "water.flow_last": q,
                "water.dry_flow_cap": FUDGE_FLOW * self.barrels,
                "water.dry_upstream": terms.dry_upstream.to(F64),
                "water.dry_downstream": terms.dry_downstream.to(F64),
                "water.storage_area": area_ft2 * _AREA_SI,
                # not the layer's step-start phi: the carried depth is clamped at 0 (`yNew < 0 ->
                # 0`, dynwave.c:743), so below its invert a junction restarts from the invert
                "water.head_start": self.node_invert[jidx] + state["sewer.junction_depth"],
                "water.net_inflow_start": state["sewer.net_inflow"],
                "water.surcharge_slope": anchor,
                "water.head_last": state[f"{self.layer}.phi"][..., jidx],
                "water.net_inflow_last": out["sewer.net_inflow"],
                "water.area_switch_head": drop_head,
                "water.area_below": drop["below"],
                "water.area_above": drop["above"],
                "water.area_switch_slope": drop_slope,
                **out_pond,
            }
        )
        if self.storage.ponds:
            out["water.ponded"] = self.storage.ponded(out)
        if terms.cap_flow is not None:  # the culverts' inlet control (`culvert.py`)
            cap_slope = terms.cap_slope * (QCF / LCF)
            out.update(
                {
                    "water.cap_flow": terms.cap_flow * QCF,
                    "water.cap_drop": terms.cap_drop * LCF,
                    "water.cap_slope": torch.minimum(
                        cap_slope, self._wall_cap(terms, area_ft2, surf, dt)
                    ),
                }
            )
        # the conduit limits a network has at all (`DynamicWaveConduit`: absent is none)
        if bool(torch.isfinite(self.max_flow).any()):
            out["water.max_flow"] = self.max_flow
        if bool(self.flap_block_reverse.any()):
            out["water.flap_block_reverse"] = self.flap_block_reverse.to(F64)
        if bool(self.flap_block_forward.any()):
            out["water.flap_block_forward"] = self.flap_block_forward.to(F64)
        for kind, (flow, slope) in regulators.items():
            s = self.structures[kind]
            out.update(
                {
                    f"water.{kind}.flow_offset": flow.flow * QCF,
                    f"water.{kind}.slope": slope * (QCF / LCF),
                    f"water.{kind}.dp_fed": heads[..., s.u] - heads[..., s.v],
                    f"water.{kind}.flap_block_reverse": s.block_reverse.to(F64),
                    f"water.{kind}.flap_block_forward": s.block_forward.to(F64),
                }
            )
        # the pass constants of the junction withdrawal, evaluated once (`JunctionStorage`)
        law_ctx = _junction_step(dt)
        out["water.hold_stiffness"] = self.storage._stiff(out, law_ctx)
        if self.storage.extran:
            out["water.crown_withdrawal"] = self.storage.crown_withdrawal(out, law_ctx)
        out["water.surcharged"] = self.storage.surcharged(out, law_ctx)
        out["water.top_withdrawal"] = self.storage.top_withdrawal(out, law_ctx)
        out["water.flood_wall_slope"] = self.storage._wall_slope(out, law_ctx)
        excess = self.storage.flood_excess(out, law_ctx)
        flooded = excess > 0.0
        # SWMM's overflow is the step's trapezoid net inflow dV/dt, zeroed below FUDGE
        # (dynwave.c:673-674, 783-791); it never enters the next step's oldNetInflow
        # (node.c:303 takes inflow - outflow, which exclude it).
        overflow = 0.5 * (state["sewer.net_inflow"] + out["sewer.net_inflow"])
        overflow = torch.where(
            flooded & (overflow >= FUDGE_FLOW), overflow, torch.zeros_like(overflow)
        )
        if self.storage.ponds:
            # a ponding junction floods whenever it ends above its full depth, and the
            # volume it gains then is its flooding (getFloodedDepth, dynwave.c:787-792: the
            # ponded volume rises by dV and falls back without a negative overflow)
            ponded = out["water.ponded"] > 0.5
            trapezoid = 0.5 * (state["sewer.net_inflow"] + out["sewer.net_inflow"])
            pond_overflow = torch.where(
                ponded & (trapezoid >= FUDGE_FLOW), trapezoid, torch.zeros_like(trapezoid)
            )
            flooded = torch.where(self.can_pond, ponded, flooded)
            overflow = torch.where(self.can_pond, pond_overflow, overflow)
        out.update(
            {
                "water.flood_excess": excess,
                "water.flooded": flooded.to(F64),
                "sewer.overflow": overflow,
            }
        )
        if self.quality_layer is not None:
            # `where`, not `clamp`: the derivative stays on the withdrawal side at zero inflow
            lateral = inflow[..., self.junction_idx]
            withdrawal = torch.where(lateral < 0, -lateral, 0.0 * lateral)
            # a conduit's seepage leaves at the junction's concentration too (SWMM's
            # qualrout.c); its evaporation takes water only, so it stays out of `withdrawal`
            seepage = self._conduit_loss_nodes(terms, seepage_only=True)
            if seepage is not None:
                withdrawal = withdrawal + seepage[..., self.junction_idx]
            out.update(
                self._quality_volume(state, out["sewer.net_inflow"], overflow, dt, withdrawal)
            )
        return out

    def _hydraulic_radius_depth(self, depth_ft: Tensor) -> dict[str, Tensor]:
        """``"sewer.R_h"`` (hydraulic radius, m) and ``"sewer.d_m"`` (hydraulic mean depth
        A/T, m, 0 for a conduit flowing full) at the link depths `depth_ft`: the exact
        circle's for a circular pipe, SWMM's section tables' (`XsectSet`) otherwise."""
        out = {
            "sewer.R_h": geom.hydraulic_radius(depth_ft * LCF, self.diameter),
            "sewer.d_m": geom.hydraulic_mean_depth(depth_ft * LCF, self.diameter),
        }
        if self.geo.xsect is None:
            return out
        xs, geo = self.geo.xsect, self.geo
        dead = (depth_ft <= FUDGE) | (~geo.is_open & (geo.y_full - depth_ft <= FUDGE))
        y = torch.where(dead, 0.5 * geo.y_full, depth_ft)
        area, width = xs.area_width(y)
        radius = torch.where(depth_ft >= geo.y_full, geo.r_full, xs.radius(y))
        d_m = (
            torch.where(
                dead,
                torch.zeros_like(y),
                area / torch.where(width > 0.0, width, torch.ones_like(width)),
            )
            * LCF
        )
        circle = self.is_circle
        return {
            "sewer.R_h": torch.where(circle, out["sewer.R_h"], radius * LCF),
            "sewer.d_m": torch.where(circle, out["sewer.d_m"], d_m),
        }

    def _headspace(self, depth: Tensor, heads: Tensor, drivers: Mapping) -> dict[str, Tensor]:
        """The headspace keys at the link depths `depth` (m, one barrel's, per pipe) and the
        full-node `heads` (m): the class docstring's "Air". Every key is finite at a full
        conduit (the depth is capped at `AIR_DEPTH_RATIO_MAX` of the diameter) and the
        derivatives are safe at both ends of the circle (`geometry.air_geometry`)."""
        capped = torch.minimum(depth, AIR_DEPTH_RATIO_MAX * self.diameter)
        a_air, _p_air, d_h = geom.air_geometry(capped, self.diameter)
        top = geom.top_width(capped, self.diameter)
        if self.geo.xsect is not None:
            # the section tables' headspace: the free area aFull - A(y), the free-surface
            # width W(y) and the air perimeter P - A/R + W (P = aFull/rFull the full wetted
            # perimeter), over the non-circular pipes
            geo = self.geo
            y = capped / LCF
            area, width = geo.xsect.area_width(y)
            radius = geo.xsect.radius(y)
            free = (geo.a_full - area) * LCF**2
            wetted = area / torch.where(radius > 0.0, radius, torch.ones_like(radius))
            p_air = (geo.a_full / geo.r_full - wetted + width) * LCF
            d_gen = 4.0 * free / torch.where(p_air > 0.0, p_air, torch.ones_like(p_air))
            circle = self.is_circle
            a_air = torch.where(circle, a_air, free)
            d_h = torch.where(circle, d_h, d_gen)
            top = torch.where(circle, top, width * LCF)
        a_total = self.barrels * a_air
        volume = a_total * self.length
        out = {
            "sewer.A_air": a_total,
            "sewer.D_h": d_h,
            "sewer.T": self.barrels * top,
            "sewer.V_air": volume,
        }
        if not self.air:
            return out
        out["rho_air_nodes"] = air_density_nodes(
            drivers, self.junction_idx, self.node_invert.shape[-1], name="DynamicWaveHydraulics"
        )
        capacity = volume.index_select(-1, self.out_pipe) + self._shaft_air(heads)
        out[f"{self.air_quality_layer}.capacity"] = capacity
        return out

    def _shaft_air(self, heads: Tensor) -> Tensor:
        """The air of each junction above its water (m3): ``A_s (full depth - depth)`` for
        a junction, the storage curve's volume between the depth and the full depth for a
        storage unit; 0 without `ground` on every manhole (as the kinematic path)."""
        zero = torch.zeros_like(self._junction_depth_ft(heads))
        if self.shaft_area is None:
            return zero
        depth = self._junction_depth_ft(heads) * LCF
        plain = self.shaft_area * torch.clamp(self.full_depth - depth, min=0.0)
        if self.storage_curves is None:
            return plain
        stored = torch.clamp(
            self.storage_curves.full_volume - self.storage_curves.volume(depth), min=0.0
        )
        return torch.where(self.is_storage, stored, plain)

    def _quality_volume(
        self,
        state: Mapping,
        net_inflow: Tensor,
        overflow: Tensor,
        dt: float,
        withdrawal: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """The transport control volumes at the end of the step and the flooded fraction
        (class docstring, "Quality"): ``V_end = max(V_start + dt (N - overflow),
        CAPACITY_FLOOR)`` from the pinned step-start ``"sewer.quality_volume"``, and
        ``dt overflow / V_start`` capped at 1. The cap binds only where one step's overflow
        exceeds the junction's whole step-start contents: all of them leave, and the excess
        overflow is taken from the step's inflow without its mass, so the water balance (and
        a uniform concentration) holds there only to that excess.

        `withdrawal` (m3/s, >= 0, per junction: a negative lateral inflow) is already in
        `net_inflow`. It is an outflow of the transport step itself, at the junction's own
        concentration, not a source at the external one: the driver
        ``"<quality_layer>.removal"`` (1/s) is the rate whose amount loss over the step is
        ``dt withdrawal x``, i.e. ``withdrawal / V_end`` for the implicit scheme
        (``V_end x_end`` removed at the new level) and ``2 withdrawal / (V_start + V_end)``
        for the trapezoidal one (half the step at each level). It has no cap: water that
        enters during the step and is withdrawn again takes its mass with it, so a uniform
        concentration stays uniform however many control volumes the step withdraws. (The
        rate is one per step; `Model` substeps of the quality layer would interpolate the
        capacity under it and so would not keep this exactly.)

        A conduit's seepage (also in `net_inflow`) is part of `withdrawal`: it takes its mass,
        ``dt seep x``, so the concentration does not rise. Evaporation is not: its water leaves
        `net_inflow` and the volume alone, and the mass stays behind."""
        start = state["sewer.quality_volume"]
        end = torch.clamp(start + dt * (net_inflow - overflow), min=CAPACITY_FLOOR)
        lost = torch.clamp(dt * overflow / start, max=1.0)
        out = {
            "sewer.quality_volume": end,
            f"{self.quality_layer}.capacity": end,
            f"{self.quality_layer}.overflow_loss": lost,
        }
        if withdrawal is not None:
            held = 0.5 * (start + end) if self.quality_scheme == "trapezoidal" else end
            rate = withdrawal / held
            if self.quality_species > 1:
                rate = rate.unsqueeze(-1).expand(*rate.shape, self.quality_species)
            out[f"{self.quality_layer}.removal"] = rate
        return out

    def quality_capacity(self, wetted: Tensor, stored: Tensor) -> Tensor:
        """The geometric quality capacity (m3, per junction) from the conduits'
        wetted volumes `wetted` (m3, totals over barrels) and the junctions' own stored
        volumes `stored` (m3, 0 but at a storage unit): half of every attached conduit's
        volume plus its own, floored at `CAPACITY_FLOOR` so a dry junction keeps a
        well-posed transport row. Half of an outfall conduit's volume belongs to no
        junction. It is the initial ``"sewer.quality_volume"`` (`initial_state`)."""
        half = 0.5 * wetted
        batch = half.shape[:-1]
        nodes = torch.zeros(batch + self.node_invert.shape, dtype=F64)
        nodes = nodes.index_add(-1, self.u, half).index_add(-1, self.v, half)
        return torch.clamp(nodes[..., self.junction_idx] + stored, min=CAPACITY_FLOOR)

    def carried(
        self,
        state: Mapping,
        drivers: Mapping,
        *,
        dt: float | None = None,
        start: Mapping | None = None,
    ) -> State:
        """The four carried keys evaluated AT `state` (``water.phi``, ``water.q``), for
        re-synchronising after a step of `dt` s (default: the routing step): the pass's own
        copy is its input's, which equals its output only to the iteration tolerance.

        With `start` (the step-start state) the conduit terms are a pass's, the drop-end
        area switch's hold included: the hold is decided against the step-start depths and
        net inflows, as within the step, so that the carried ``"sewer.mid_area"`` is the
        held class's at a junction held on its threshold. Without it, the terms take no
        hold."""
        dt = self.options.routing_step if dt is None else dt
        inflow = self._inflow(drivers)
        storage_loss = self._storage_loss(drivers)
        if start is None:
            return self._carried(
                state, self._terms(state, dt, drivers=drivers), inflow, storage_loss
            )
        pinned = dict(state, **{k: start[k] for k in self.state_keys})
        terms = self._pass_terms(pinned, inflow, dt, drivers, storage_loss)[0]
        return self._carried(state, terms, inflow, storage_loss)

    def _pass_terms(
        self,
        state: Mapping,
        inflow: Tensor,
        dt: float,
        drivers: Mapping | None = None,
        storage_loss: Tensor | None = None,
    ) -> tuple[ConduitTerms, State, dict, dict, Tensor, dict]:
        """One pass's conduit terms at `state` (its carried keys the step start's), with
        the drop-end area switch's hold: ``(terms, carried, drop, regulators,
        storage_ft2, depths)``, `drop` from `_drop_switch`, the regulators from
        `_structure_terms`, each junction's own storage area (ft2, its regulators' ends
        included) and the pass's `_flow_depths`."""
        depths = self._flow_depths(state[f"{self.layer}.q"][..., : self.n_pipes])
        flow_depths = (depths["normal"], depths["critical"])
        terms = self._terms(state, dt, flow_depths=flow_depths, drivers=drivers)
        out = self._carried(state, terms, inflow, storage_loss)
        heads = state[f"{self.layer}.phi"]
        # a storage unit's own area at the previous pass's depth (dynwave.c:315)
        storage_ft2 = self._storage_area_ft2(heads)
        regulators: dict = {}
        if self.structures:
            # the regulators at the previous pass's heads (dynwave.c:423-454): their flows,
            # slopes and end areas, which join the storage units' own (dynwave.c:503-524)
            regulators, reg_ft2 = self._structure_terms(
                heads, state, inflow, dt, terms, storage_ft2
            )
            storage_ft2 = storage_ft2 + reg_ft2[..., self.junction_idx]
        # the drop-end area switch (JunctionStorage): a junction held on its threshold
        # has its chosen drop end classified on the upper side, SWMM's class AT it. The
        # hold set is decided once per pass, from the first evaluation's areas and the
        # fed net inflow (which does not depend on the class), and fixed for the pass:
        # the re-evaluation only supplies the held class's areas, so re-deciding on it
        # would let the class it sets feed back into its own decision within one pass.
        drop = self._drop_switch(state, terms, out["sewer.net_inflow"], dt, storage_ft2)
        if bool(drop["held"].any()):
            terms = self._terms(state, dt, (drop["hold1"], drop["hold2"]), flow_depths, drivers)
            out = self._carried(state, terms, inflow, storage_loss)
            drop = self._drop_switch(state, terms, out["sewer.net_inflow"], dt, storage_ft2)
        return terms, out, drop, regulators, storage_ft2, depths

    def _initial_stage_ft(self, drivers: Mapping | None) -> Tensor:
        """The outfalls' stages (ft) at t = 0 for the initial heads: the driver's if it is
        given, else the tide curves' at t = 0 (a TIMESERIES outfall has no stage without
        its driver)."""
        if drivers is not None and "outfall_stage" in drivers:
            return self._stage_ft(drivers)
        if any(o.kind == "timeseries" for o in self._outfalls):
            raise KeyError(
                "DynamicWaveHydraulics: the initial state needs the "
                "'outfall_stage' driver for a timeseries outfall"
            )
        return self._stage_ft({"outfall_stage": self.outfall_stage(0.0)})

    def initial_state(self, drivers: Mapping | None = None) -> State:
        """SWMM's initial state (flowrout.c:75-102, 336-507), cold and dry unless the network
        sets InitDepth (`Manhole.initial_depth`) or InitFlow (`Pipe.initial_flow`).

        - Each conduit with an InitFlow ``q0`` (a total, positive from `u` to `v`) starts at
          the normal depth of one barrel's ``q0 / barrels``, capped at the depth of ``qMax``
          (`link.c::link_getYnorm`, link.c:783-804; `conduit_initState`, link.c:1312).
        - A junction with no InitDepth starts at the mean over its attached conduits of that
          depth plus the conduit's FIRST-end offset (zero for a conduit without InitFlow,
          which still counts in the mean): `initNodeDepths`, flowrout.c:337-385 (the first
          offset is used at both ends there, as in SWMM). A junction with an InitDepth keeps
          it, and so does a storage unit, whose InitDepth of 0 is not averaged either
          (flowrout.c:375).
        - Outfalls start at the depth `link_setOutfallDepth` gives from the conduit's initial
          flow (a FIXED outfall at its stage, a TIDAL or TIMESERIES one at its stage at
          t = 0, the others at their invert at zero flow; flowrout.c:383).
        - A conduit with no InitFlow starts at the mean of its end-node depths above its
          offsets, clamped to [0, yFull] and at least FUDGE (`initLinkDepths`,
          flowrout.c:389-420); the area at that depth is its stored area (`initLinks`,
          flowrout.c:497).
        - A junction's net inflow is that of the initial flows through it (`initNodes`,
          flowrout.c:458-466 and node.c:303): 0 with no InitFlow. SWMM zeroes the lateral
          inflow before routing starts (node.c:264, flowrout.c:437), so the first step's
          ``oldNetInflow`` has no lateral part (routing.c:236-242).

        `drivers`, when given, has its ``"inflow"`` validated and supplies the
        ``"outfall_stage"`` at t = 0."""
        if drivers is not None:
            self._inflow(drivers)
        geo = self.geo
        q0 = self.initial_flow.clone()
        # link.c:783-804 / 1311: normal depth of one barrel's initial flow (0 where none)
        y_link = geo.normal_depth(q0.abs() / QCF / self.barrels)
        # flowrout.c:353-363: depth + the first offset, at both ends, where depth > FUDGE
        y_end = torch.where(y_link > FUDGE, y_link + geo.offset1, torch.zeros_like(y_link))
        total = torch.zeros(self.node_invert.shape, dtype=F64)
        count = torch.zeros_like(total)
        total = total.index_add(0, self.u, y_end).index_add(0, self.v, y_end)
        # every link counts, a regulator with depth 0 (link.c:518, flowrout.c:353-363)
        count = count.index_add(0, self.edge_u, torch.ones(self.edge_u.shape, dtype=F64))
        count = count.index_add(0, self.edge_v, torch.ones(self.edge_v.shape, dtype=F64))
        jidx = self.junction_idx
        given = self.initial_junction_depth / LCF
        average = torch.where(
            count[jidx] > 0.0, total[jidx] / count[jidx].clamp(min=1.0), torch.zeros_like(given)
        )  # flowrout.c:378
        # a storage unit keeps its own InitDepth, 0 included (flowrout.c:375-376)
        depth_j = torch.where((given > 0.0) | self.is_storage, given, average)
        phi = self.node_invert.clone()
        phi[jidx] = self.node_invert[jidx] + depth_j * LCF
        phi[self.outfall_idx] = self._outfall_heads(
            q0, self._initial_stage_ft(drivers)
        )  # flowrout.c:383
        depth_ft = (phi - self.node_invert) / LCF
        y1 = torch.clamp(depth_ft[self.u] - geo.offset1, min=0.0)
        y2 = torch.clamp(depth_ft[self.v] - geo.offset2, min=0.0)
        y_mean = torch.clamp(
            0.5 * (torch.minimum(y1, geo.y_full) + torch.minimum(y2, geo.y_full)), min=FUDGE
        )  # :402-416
        y = torch.where(q0 == 0.0, y_mean, y_link)  # flowrout.c:407, :418
        through = torch.zeros_like(total).index_add(0, self.v, q0).index_add(0, self.u, -q0)
        n_reg = self.edge_u.shape[0] - self.n_pipes
        state = {
            f"{self.layer}.phi": phi,
            f"{self.layer}.q": torch.cat([q0, torch.zeros(n_reg, dtype=F64)]),  # link.c:518
            "sewer.junction_depth": depth_j * LCF,
            "sewer.pipe_flow": q0.clone(),
            "sewer.mid_area": geo.area(y) * _AREA_SI,  # :497
            "sewer.net_inflow": through[jidx],  # flowrout.c:458
            # the flow into each junction's storage at the step start: an output of every
            # step, which `JunctionStorage` does not read (its step start is SWMM's own)
            f"{self.layer}.storage_flow": torch.zeros(jidx.shape[-1], dtype=F64),
        }
        if self.pipe_losses:  # Link.newDepth (flowrout.c:389-420)
            state["sewer.pipe_depth"] = y * LCF
        if self.controlled:
            start = control_start(self.controls) if self.controls is not None else 0.0
            state.update(
                {
                    "sewer.setting": self.initial_setting.clone(),  # link.c:1542-1543
                    "sewer.target_setting": self.initial_setting.clone(),
                    "sewer.time_last_set": torch.full((self.n_settings,), start, dtype=F64),
                    "sewer.orifice_hold": torch.zeros(2 * self.orifice_rate.shape[0], dtype=F64),
                }
            )
        if self.quality_layer is not None:
            # the half-volumes at the initial depths: the conduit volumes SWMM starts
            # from (as "sewer.V_wet" at this state) and a storage unit's own
            terms = self._terms(state, self.options.routing_step)
            state["sewer.quality_volume"] = self.quality_capacity(
                terms.volume * QCF, self._storage_volume(phi)
            )
        return state

    def overflow(
        self, before: Mapping, after: Mapping, drivers: Mapping, *, dt: float | None = None
    ) -> Tensor:
        """SWMM's junction overflow (m3/s, >= 0) over the step from `before` to `after`
        (``dt`` s, default the routing step): ``0.5 (N_before + N_after)`` at each junction
        flooded at `after` (its lagged flood excess positive), 0 below SWMM's FUDGE flow
        and elsewhere (`dynwave.c:783-791`); the pass's ``"sewer.overflow"`` fed `after`."""
        dt = self.options.routing_step if dt is None else float(dt)
        drv = self(after | {k: before[k] for k in self.state_keys}, drivers, StepContext(dt=dt))
        return drv["sewer.overflow"]

    def junction_residual(
        self, before: Mapping, after: Mapping, drivers: Mapping, *, dt: float | None = None
    ) -> Tensor:
        """``0.5 dt (w(H_after) - N_after)`` per junction (m3): the `JunctionStorage`
        withdrawal w (m3/s) against the net inflow N_after (m3/s), both at `after`, with
        the drivers of a pass fed `after` from the step start `before`; ``dt`` (s) defaults
        to the routing step. For a free-surface junction that is ``A_s (y_after -
        y_before) - 0.5 dt (N_before + N_after)``, for an EXTRAN-surcharged one
        ``-0.5 dt N_after``; at a flooded junction w is the flow over its top, so the
        residual is its balance with that outflow (the overflow), ``0.5 dt S (H_after -
        H_top)``. Zero to the iteration tolerance wherever the junction is wet."""
        dt = self.options.routing_step if dt is None else float(dt)
        drv = self(after | {k: before[k] for k in self.state_keys}, drivers, StepContext(dt=dt))
        now = self.carried(after, drivers, dt=dt)
        heads = after[f"{self.layer}.phi"][..., self.junction_idx]
        withdrawal = self.storage.rate(heads, heads, None, _junction_step(dt), drv)
        return 0.5 * dt * (withdrawal - now["sewer.net_inflow"])
