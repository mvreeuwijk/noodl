"""Turn a `ComponentGraph` into a noodl `Model`, its initial `State` and its `Drivers`.

Every number comes from the evaluated JSON (`schema.ModelicaDoc`); this
module never evaluates a Modelica expression. A parameter the export omits takes the MBL
declaration's own default (cited where used); a parameter MBL declares without a default is
required and its absence is refused. All refusals are gathered and raised as ONE
`ModelicaImportError` naming each instance and its class, as `graph.build` does.

What each MBL construct becomes
-------------------------------
* **Nodes.** One network node per zone (`MixingVolume`, `DelayFirstOrder`) and per boundary
  (`Boundary_pT`, `Outside`, `Outside_Cp`, `Outside_CpLowRise`, `Outside_CpData`), in the
  document's component order, zones first, then the junctions where one-way elements in
  series meet (`graph.ComponentGraph.junctions`; "Flow elements in series" below). The
  junctions inside a fused column chain do not appear: each chain is one edge
  (`graph.FlowPath`).
* **Air layer** ("air", `KirchhoffLayer`, quantity pressure, Pa). Potentials are GAUGE
  pressures relative to `names.p_ref` (see "Gauge reference" below). One edge kind per MBL
  instance, so that each element keeps its own `dp_turbulent`, form and head:
  `"airpath:<name>"` for a one-way element (edge from its `port_a` side to its `port_b`
  side), `"door_ab:<name>"` and `"door_ba:<name>"` for `DoorOpen`/`DoorOperable`
  (`noodl.elements.door`) and for a discretised door (`DoorPortStream`: the door's
  two port streams `mAB_flow`/`-mBA_flow`, its `nCom` compartments and their
  `DoorCompartmentHead` evaluated inside the element, so that the streams carry the door's
  enthalpy, moisture and trace substances as MBL's ports do), and
  `"zonal_ab:<name>"`/`"zonal_ba:<name>"` for a zonal flow. A fused column chain
  adds a `_ColumnHead` head term to its path (a `densitySelection = actual` column reads the
  driver `"air.forward"`, "Flow elements in series" below). The air-layer boundary is every
  boundary node plus,
  for each group of zones joined by pressure-dependent edges with no boundary among them, the
  group's zone wired straight to a boundary (at that boundary's pressure) or else its first
  zone at its own `p_start` (see "Closed zone groups" below).
* **Thermal layer** ("thermal", `TransportLayer`, K) over every edge kind (a run of
  elements in series as one edge, below), boundaries =
  boundary nodes plus the zones pinned by a `FixedTemperature` -> `ThermalConductor`
  (`G >= 1e6` W/K) construction. Omitted when no zone is left unpinned.
* **Species layer** ("species", `TransportLayer`, kg/kg) with one species per
  `extraPropertiesNames` entry and, when the model needs it (see "Moisture"), water vapour
  `X_w` as the LAST species. Boundaries = boundary nodes. Omitted when it has no species.
* **Closure** (`_ZoneStateClosure`) writing the full-node drivers `"T"` (K), `"p_abs"` (Pa) and,
  when moisture is carried, `"X_w"`; otherwise `"X_w"` is a constant driver at the medium
  default (0 for SimpleAir).

Flow elements in series
-----------------------
One-way elements in series (`graph.SeriesChain`: `Examples/ChimneyShaftNoVolume.mo`'s two
orifices in one shaft) meet at junctions that hold no mass. A junction is an interior node of
the air layer, where the elements' flows balance, and no node of the transport layers: every
element, column and junction of the run passes the stream on unchanged (`MediumColumn.mo`,
`PartialOneWayFlowElement`), so the run advects as ONE edge from one end to the other, the
edge kind `"series:<element>"` named after its first element in name order, carrying that
element's flow. The transport layers therefore take their flows from the closure
(`"thermal.q"`, `"species.q"`: the columns of `"air.q"` of their edges), and a step with
the exact scheme needs no storage-free node. The closure writes each junction's `"T"`,
`"X_w"` and mass fractions as those of the run's upwind end, which is the stream passing
through it. A column's `fromTop` or `fromBottom` density is that of the run's end on that
side of it (`inStream`, the stream arriving from there, whatever the flow's direction).

`densitySelection = actual` (`MediumColumn.mo`: the density of `actualStream(port_a...)`,
the stream entering the column) is the density of the upwind end of the run: its `src` end
while the path's flow is forward, its `tgt` end while it is reverse. The closure writes
`"air.forward"` (one entry per edge of `"air.q"`, 1.0 where the last solved flow is
`>= 0`) from the state's flows; the head therefore jumps where the flow reverses, by
`h g (rho_up - rho_down)`, and `run.simulate` puts a step boundary there (a flow's sign is a
switch; a reversal within the locator's margin of a step's end is moved to that end, one within
it of the start to the start, `run._advance_located`).

The closure takes these flows from the state it is given. Under `Model.step` (`simulate`'s
`"backward_euler"` scheme) that is the previous coupling pass's `"air.q"`: the transport flows, the
junctions' upwind ends and `"air.forward"` lag one pass behind the airflow and converge with
the coupling iteration (to its `iterate_tol`), and the initial state carries the airflow at
the start, so that the first pass has flows to read. `run._Midpoint` gives it the latest
solved flows instead.

The columns' heads are the air layer's `EdgeHeads` terms. The zone-state closure computes them
itself, after it has written `"T"`, `"X_w"` and `"air.forward"` (which they read), and writes
the total as `"air.edge_head"`; every layer that `run` solves directly (the step-start,
t = StartTime and held layers) has the main layer's edges in the same order and reads the same
driver (refused at assembly otherwise).

Movers
------
A `FlowControlled_dp` (`graph.FlowPath` of a mover) is the edge kind `"airpath:<name>"` with the
implicit law `_MoverHead`, `(phi_a - phi_b) + dp = 0` (MBL: `port_b.p - port_a.p = dp`), `dp`
its `constantHead` or the signal driving `dp_in` (a driver `"<name>.dp_in"`). The air layer
then holds an implicit law, and the mover's flow is an unknown of its solve; every MBL feature
the law does not reproduce (`use_riseTime`, `addPowerToMedium`, a dynamic `energyDynamics`,
`prescribeSystemPressure`, `inputType = Stages`) is refused by name. With volume mass storage
the mover's flow stays algebraic (solved in every step); at t = StartTime it is the
index-reduced flow that keeps the rise held (`run`, "Movers with volume mass storage"). A
mover passes the stream on unchanged, so its flow joins the transport flows.

Volume mass storage
-------------------
By default (`build(..., mass_storage=None)`) every volume whose `massDynamics` is not
`SteadyState` stores mass compressibly, as in MBL, and the quasi-steady rules below
("Capacities", "Closed zone groups") are replaced by the `storage` module's: the zone pressure
is an air-layer unknown held by a backward-Euler node storage (`ZoneStorage`), the thermal and
species capacities are the zone's actual mass per step, the thermal layer is in the storage-rate
form (`TransportLayer(dilution=...)`), water is always carried for a moist-air medium (MBL's `Xi`
moves with the stored mass), closed zone groups need no pressure reference, and the coupling
passes are plain successive substitution. `mass_storage=False` keeps the quasi-steady airflow
described below throughout.

Capacities (MBL v13 sources)
----------------------------
`ConservationEquation.mo:245-266`: a volume's fluid mass is `m = V rho_start` under
`massDynamics = SteadyState` and `m = V medium.d` (the ACTUAL density) otherwise, with
`U = m u + CSen (T - reference_T)` and `CSen = (mSenFac - 1) rho_default cp_default V`
(`:124-125`); `mC = m C` (`:266`); `der(U) = Hb_flow + Q_flow` (`:303`). For
`Buildings.Media.Air`, `u = h - pStp/dStp` (`Air.mo:782-788`), so `du/dT = cp`, and the
density is pressure-only (`Air.mo:210-215`). noodl's airflow is quasi-steady (no mass
storage), so the mass is held fixed, at its value at the INITIAL QUASI-STEADY pressure
(`_Builder._equilibrium_capacities`: one airflow solve at the start state): MBL's volumes
start at `p_start` but relax to the airflow's pressures within the first output interval,
and from then on `m = V d(p)` at those pressures, not at `p_start` (volTop of
`Validation/ThreeRoomsContam.mo`: 35 Pa below `p_start`, a mass 3.5e-4 smaller, which a
`p_start` mass puts straight into its trace-substance concentrations). Heat capacity
`m cp + CSen`, species capacity `m`, with `m = V Medium.density(p, T_start, X_start)`
(`V rho_start` for `SteadyState`) and `cp = Medium.specificHeatCapacityCp` at `X_default`
(`ConservationEquation.mo:131-132` uses it for `CSen`). For the two ideal-gas media MBL's
`U = m u` with a temperature-dependent `m` has no quasi-steady counterpart; the constant-
pressure capacity `m cp` above is what a fixed-mass open zone at constant pressure has. The
heat carrier on the edges is the same `cp`, so the balance is conservative.

When water vapour is carried, MBL's `cp` depends on it. With `h = cp_air (1 - X)(T - T_ref)
+ X (cp_ste (T - T_ref) + h_fg)` (`Air.mo:116-124`), `der(U) = sum m_in h_in - m_out h`
(`ConservationEquation.mo:303`) and the water balance `m dX/dt = sum m_in (X_in - X)`, the
latent and cross terms cancel exactly and MBL's zone temperature obeys
`m cp(X) dT/dt = sum m_in cp(X_in) (T_in - T)`: only the RATIO of the upstream stream's `cp`
to the zone's own enters. The thermal layer keeps one carrier and capacity `cp` (at
`X_default`), and the closure adds the difference as a heat source,
`c0 sum_in |q| (cp(X_up)/cp(X_i) - 1) (T_up - T_i)` (`_ZoneStateClosure.cp_correction`), which
makes the layer's balance MBL's exactly. Without it the ratio is off by up to
`0.84 |X_in - X|` (`(cp_ste - cp_air)/cp`; 4.2e-3 for the 0.015/0.01 rooms of
`Examples/ZonalFlow.mo`, where it put rooB's temperature 1e-2 K off MBL's). A stream injected
by a source is carried at `cp(X_default)` (exact for `TraceSubstancesFlowSource`, which
injects at `X_default`, into a zone at `X_default`).

Moisture
--------
For a medium with moisture, water vapour is carried as a species only when the model needs
it: a volume's `X_start[1]` or a boundary's `X[1]` differs from `X_default[1]`, or a
`MassFlowSource_T` injects air of another composition. Otherwise `"X_w"` is the constant
`X_default[1]` everywhere, which is exactly MBL's value throughout such a model. A model with
no volume carries none: the boundaries' composition then reaches no node.

Weather and wind
----------------
An `Outside` boundary's pressure, temperature and water mass fraction come from its weather
bus (`outside.py`): from the `ReaderTMY3` its `weaBus` is wired to (`graph.ComponentGraph.
weather`; `weather.reader_outputs` on the driver grid), or else from the signals driving
`"<boundary>.weaBus.<output>"`. `Outside` reads `pAtm`, `TDryBul` and, for a medium with water,
`relHum` (`X = X_pTphi(p, T, relHum)`); `Outside_Cp` adds `winSpe` and its `Cp` or `Cp_in`;
`Outside_CpLowRise` and `Outside_CpData` add `winDir` and their pressure-coefficient law
(`outside.low_rise_pressure_coefficient`, `outside.PressureCoefficientProfile`). Every one of
these is a boundary DRIVER, a point value at each grid time like any boundary signal. A missing
weather-bus input is refused by name. The table's knots and the points where a limiter cuts a
file output are step boundaries of the driver grid (`driver_grid`) but not signal events: the
outputs are once continuously differentiable there (Akima), so the run neither regrades nor
restarts its storage rate; a repeating file's year wrap is a jump (`grid_events`).
`ModelicaNames.weather` holds the reader outputs and every wind boundary's `pWin` on the output
grid; `weather_columns` evaluates them for a document with no flow element.

Gauge reference
---------------
`p_ref` is the first boundary node's pressure at the first grid time (a boundary wired
straight to a zone counts; with no boundary, the first zone's `p_start`, and `p_default`
if there is none). Flows depend on pressure DIFFERENCES only, so the reference changes no
result, but the airflow is solved to `run.AIR_ATOL = 1e-13` kg/s, and the round-off of
`phi_i - phi_j` is `eps |phi|`: with `p_default` as reference a network at 1e5 Pa
(`Examples/ReverseBuoyancy.mo` sets `volOut.p = 100000`) carries `|phi| = 1325` Pa, i.e.
3e-13 Pa of noise in every `dp`, which a door's stiff laminar branch turns into a residual
floor above the tolerance.

`p_abs`
-------
`"p_abs" = p_ref + phi`: at air-layer boundary nodes from `"air.phi_boundary"` (exact),
at interior nodes from the state's last solved `"air.phi"` (seeded with `p_start - p_ref`
in the initial state). With `coupling="iterate"` (used whenever a transport layer exists)
each pass reads the previous pass's `"air.phi"`, so within a step the interior pressure
converges with the temperatures and mass fractions; the iteration tests the transport
states (`THERMAL_ITERATE_TOL`, `SPECIES_ITERATE_TOL`), not `phi` itself. A model with no
transport layer (every zone pinned, no species) runs ping-pong: there the interior `p_abs`
lags one step behind the solved pressure. It enters only the discretised-door and zonal
densities, whose sensitivity to it is ~1e-5 relative per pascal-order change.

Closed zone groups
------------------
MBL's `ZonalFlow` example has two rooms joined only by prescribed flows and no boundary: the
airflow alone leaves their pressure undetermined, and the Kirchhoff layer would be singular.
MBL fixes it through mass storage (`der(m) = sum(ports.m_flow)`): with balanced flows the
mass, hence for `Buildings.Media.Air` the pressure, stays at `p_start`. The reader therefore
makes the largest zone (the first on a tie) of every group of zones joined by
pressure-dependent edges (paths and doors, not zonal flows) and holding no boundary node a
pressure boundary of the air layer (`names.air_references` lists them), at the level that
gives the group its start mass: MBL's storage conserves the group's mass while its volumes
relax from `p_start` to the airflow's pressure differences, so the reference's pressure is
set once, at the initial state, such that `sum V rho(p, T_start, X_start)` over the group
equals `sum V rho(p_start, T_start, X_start)` (`_Builder._closed_group_levels`). The largest
zone is the one whose pressure that storage moves least (`Examples/NaturalVentilation.mo`:
a 1e10 m3 `volOut` next to a 125 m3 room). This is exact for balanced prescribed flows.
An unbalanced one would accumulate heat and species without bound in the
reference zone (an air boundary but a transport interior node), so a closed group holding
a source, or joined by a `ZonalFlow_m_flow` whose two directions are not the same flow, is
refused by name.

A boundary wired straight to a zone (`graph.ComponentGraph.attached`;
`Validation/OpenDoorBuoyancyDynamic.mo` connects `bou.ports[1]` to `bouA.ports[3]`) fixes
that volume's pressure: the zone becomes its group's pressure reference, at the boundary's
pressure (constant or driven by `p_in`) instead of `p_start`, and stays a transport interior
node. The boundary may have no other connected port (`graph.build` refuses one that has).
In MBL the boundary then exchanges the air the whole group stores or releases: `der(m)` of
the other volumes AND of the attached volume itself. noodl's quasi-steady group stores none,
so the exchange is zero and the boundary's temperature and composition never enter. With a
constant boundary pressure and a pressure-only density (`Buildings.Media.Air`,
`Air.mo:210-215`) the attached volume's own mass is constant and the only neglected
exchange is the other volumes' storage (the quasi-steady approximation);
with a time-varying `p_in`, or a medium whose density depends on temperature (`SimpleAir`,
`PerfectGas`), the attached volume's own storage is neglected too, and with it the
boundary's state carried by that inflow. That holds only if the group is otherwise closed, so
the same refusals apply (a source, an unbalanced `ZonalFlow_m_flow`), and an attached
boundary whose group also reaches a boundary node or another attached boundary is refused by
name.

Sources
-------
`TraceSubstancesFlowSource` (`TraceSubstancesFlowSource.mo`, equation section): it injects
`m_flow_in` kg/s of fluid (`sum(ports.m_flow) = -m_flow_in`) at `h_default`, `X_default` and
`C = 1` for the named substance (0 for the others). This becomes an air-layer mass source,
a thermal source `cp m T_default`, a species source `m` for the substance and, when moisture
is carried, `m X_default[1]` of water. `MassFlowSource_T` injects `m_flow` at `T`, `X`, `C`
likewise. A negative `m_flow` draws air out of the zone (`Examples/ChimneyShaftWithVolume.mo`
extracts 0.05 kg/s for ten minutes): by Modelica's stream semantics the air entering the
source is the volume's own (`inStream` of its port), so it leaves at the zone's temperature,
water and trace-substance fractions. That part of the flow (its step mean, `<= 0`) is the
driver `"extraction.sources"` (full node, kg/s), besides its share of `"air.sources"`, and
the closure (`_ZoneStateClosure`) turns it into the zone's state-dependent sources `cp e T`
and `e x`: the outflow carries away what the zone holds, and no more (with mass storage the
`storage` terms of the stored-mass change cancel them, as MBL's balances have no outflow
term). A `TraceSubstancesFlowSource` with a negative flow is refused.

`PrescribedHeatFlow` into a volume's `heatPort` (MSL `PrescribedHeatFlow.mo:15`:
`port.Q_flow = -Q_flow (1 + alpha (port.T - T_ref))`; the volume adds `heatPort.Q_flow` to
`der(U)`, `PartialMixingVolume.mo:185-189`, `ConservationEquation.mo:303`) becomes a thermal
source `Q_flow` W at that zone, read from the signal driving its `Q_flow` input. Only
`alpha = 0` (the MSL default) is supported: a temperature-dependent heat flow is refused. Into
a pinned zone it has no effect, as in MBL, where the stiff conductor carries it away. One driven
by a feedback loop is not a driver ("Feedback control" below).

Every source driver (air, heat and species) is the MEAN of the source over each step, not its
value at the step's end time (`_Signals.mean`, `signals.interval_means`): row `k >= 1` of the
series is the mean over `(times[k-1], times[k])`, row 0 the value at `times[0]`, where
`times` is the DRIVER grid (`driver_grid`): the output grid, optionally split into substeps,
plus the event times of the signals whose output jumps (a `Step`'s start, a `Pulse`'s
edges, a table's knots). The transport step from `times[k-1]` to `times[k]` holds its
drivers constant, so this makes the amount injected per step exact, and with the events on
the grid the source is also constant within each step: `Examples/CO2TransportStep.mo` injects
its CO2 in a 3.6 s pulse that falls between two 172.8 s output times, and is stepped as its
own 3.6 s step. Boundary values, openings and prescribed flows stay point values at the step's
end time. `run.simulate` steps over every driver-grid time between the times it reports.

Feedback control
----------------
A `TemperatureSensor` wired into a signal block closes a loop (`feedback`): the blocks its
reading reaches, and every `LimPID`, are not evaluated over the grid but become a continuous
`ControlNetwork`. `LimPID` is read as a P controller (`LimitedPID`, MSL 4.1.0
`Blocks/Continuous.mo`); the integral and derivative parts, feed-forward and the
steady-state and initial-output initialisations are refused by name. The open-loop signals
feeding the network (a set point) are point values on the driver grid in
`"controls.input"`. A closed-loop signal may drive only a `PrescribedHeatFlow` into an
unpinned zone, from that zone's own temperature: the heat flow is affine in that temperature
on each piece of the limiters, and `feedback.FeedbackHeat` (the last closure) puts it into
the zone's energy balance as a source and a removal rate, so that the transport step treats
it implicitly. `ModelicaNames.controls` names each block's output column of
`run.simulate`'s `"controls.outputs"`.
"""

from __future__ import annotations

from collections import ChainMap
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field

import torch

from noodl._broadcast import broadcast_shapes
from noodl.apps.building_physics.modelica import (
    expand,
    feedback,
    outside,
    schema,
    storage,
    weather,
)
from noodl.apps.building_physics.modelica.graph import ComponentGraph, FlowPath, TwoWayEdge
from noodl.apps.building_physics.modelica.graph import _raise as _refuse
from noodl.apps.building_physics.modelica.graph import build as build_graph
from noodl.apps.building_physics.modelica.schema import (
    Component,
    ModelicaDoc,
    ModelicaImportError,
)
from noodl.elements import (
    AirMedium,
    DoorPortStream,
    OpenDoor,
    OperableDoor,
    SplineFlowTable,
    discretized_door,
    discretized_operable_door,
    effective_leakage_area,
    medium,
    power_law_coefficient,
    power_law_from_point,
    power_law_from_points,
    regularized_orifice,
)
from noodl.elements.base import ConstitutiveLaw, ImplicitLaw, memo
from noodl.elements.fixed import FixedFlow
from noodl.elements.media import _moist_air_buoyancy_density
from noodl.heads import EdgeHeads
from noodl.layers.kirchhoff import KirchhoffLayer
from noodl.layers.transport import TransportLayer, active_interior
from noodl.model import Drivers, Model, State
from noodl.modelica import signals, timeline
from noodl.modelica.inputs import SignalResolver
from noodl.topology import Network

Tensor = torch.Tensor
F64 = torch.float64

G_N = 9.80665  # MSL Modelica/Constants.mo:38
G_PIN_MIN = 1e6  # W/K: a conductor at least this large pins the zone's temperature
# Absolute `coupling="iterate"` tolerances: 1e-8 K is ~3e-11 of
# the temperature, and 1e-12 kg/kg the same order relative to a water mass fraction of 0.01;
# the airflow is solved to 1e-13 kg/s by `run.simulate`, so both are reachable.
THERMAL_ITERATE_TOL = 1e-8  # K
SPECIES_ITERATE_TOL = 1e-12  # kg/kg
ITERATE_MAX = 50

_FREE_ENERGY = ("FixedInitial", "DynamicFreeInitial")


@dataclass(frozen=True)
class ModelicaNames:
    """How MBL instance names map onto the noodl model.

    `edges[name]` lists `(column, sign)` pairs into the air layer's flow vector `"air.q"`
    whose signed sum is the flow from the element's `port_a` (one-way) or side-A (two-way)
    side to its other side: `port_a.m_flow` of a one-way element, `mAB_flow - mBA_flow` of a
    door (plain or discretised) or zonal flow. For the doors and the zonal flows the two
    port flows are listed too: `edges["<name>.port_a1"]` is `port_a1.m_flow` and
    `edges["<name>.port_a2"]` is `port_a2.m_flow`. An in-line flow sensor
    (`graph.InlineSensor`) is listed under its own name as its `port_a.m_flow`, i.e. the flow
    of the element port it is wired to; a sensor with no single element port is left out.
    `nodes[name]` is the node position of
    a zone or boundary. `kinds[name]`
    are the instance's air-layer edge kinds. `times` is the experiment output grid (the
    driver grid `"series:time"` holds it and may be finer: `driver_grid`).
    `air_references` lists the zones made air-layer pressure references (module docstring,
    "Closed zone groups"); `attached` maps a boundary wired straight to a zone to that zone.
    `p_ref` is the gauge reference of `"air.phi"` (module docstring, "Gauge reference").
    Every zone is named by its Modelica path: the volume inside a `MediumColumnDynamic` `sha`
    is `"sha.vol"` (`expand`).
    `weather` maps `"<reader>.weaBus.<output>"` (K, Pa, 1, m/s, rad) and `"<boundary>.pWin"`
    (Pa) to their values on the output grid `times` (module docstring, "Weather and wind").
    `controls` maps each feedback block (`LimPID` and the Math blocks it drives, module
    docstring, "Feedback control") to its position in the feedback network's outputs: the
    column of `run.simulate`'s `"controls.outputs"` holding its output `y`.
    `junctions` names the nodes where one-way elements in series meet (module docstring,
    "Flow elements in series"); each is in `nodes` too.
    """

    edges: dict[str, tuple[tuple[int, int], ...]]
    nodes: dict[str, int]
    kinds: dict[str, tuple[str, ...]]
    times: Tensor
    air_references: tuple[str, ...]
    p_ref: float  # Pa; `"air.phi"` is `p - p_ref` (module docstring, "Gauge reference")
    attached: dict[str, str] = field(default_factory=dict)  # boundary -> zone it is wired to
    storage: tuple[str, ...] = ()  # zones with volume mass storage (storage.py)
    weather: dict[str, Tensor] = field(default_factory=dict)
    controls: dict[str, int] = field(default_factory=dict)
    junctions: tuple[str, ...] = ()


# --------------------------------------------------------------------------- helpers
def _short(value, default: str) -> str:
    return str(value if value is not None else default).rsplit(".", 1)[-1]


def _t(value) -> Tensor:
    return torch.as_tensor(value, dtype=F64)


def experiment_times(doc: ModelicaDoc) -> Tensor:
    """The output grid of `doc` (`noodl.modelica.timeline.experiment_times`)."""
    return timeline.experiment_times(doc.experiment)


# Signal events (`signals.events`): the times where a signal's output jumps and where it
# kinks (a Ramp's corners, a linearly interpolated table's knots) are added to the driver
# grid, so that no step straddles one (`driver_grid`), and `run.simulate` restarts its
# step sequence at each (`grid_events`). A Sine's quarter periods are smooth and are left
# alone.


def _weather_events(doc: ModelicaDoc, lo: float, hi: float) -> tuple[set[float], set[float]]:
    """`weather.reader_events` of every ReaderTMY3 of the document: `(jumps, breaks)`. A reader
    whose file cannot be read adds none here; it is refused by name when it is evaluated."""
    jumps: set[float] = set()
    breaks: set[float] = set()
    for comp in doc.components:
        if comp.cls not in schema.WEATHER_READERS:
            continue
        try:
            j, b = weather.reader_events(comp, doc, lo, hi)
        except ModelicaImportError:
            continue
        jumps |= j
        breaks |= b
    return jumps, breaks


def _events(doc: ModelicaDoc, lo: float, hi: float) -> tuple[set[float], set[float], set[float]]:
    """`(jumps, kinks, breaks)` in `(lo, hi)`: the signals' jumps and a weather file's year
    wraps, the signals' kinks, and the weather breaks (`weather.reader_events`), which are step
    boundaries but not events (module docstring, "Weather and wind")."""
    jumps, kinks = timeline.signal_events(doc.signals, lo, hi)
    year_wraps, breaks = _weather_events(doc, lo, hi)
    jumps |= year_wraps
    return jumps, kinks - jumps, breaks


def driver_grid(doc: ModelicaDoc, substeps: int = 1) -> Tensor:
    """The time grid the drivers are evaluated on and `run.simulate` steps over
    (`noodl.modelica.timeline.driver_grid`): the output grid plus every event time strictly
    inside the run (`signals.events`: where a signal's output jumps, a `Step`'s start, a
    `Pulse`'s edges, or kinks, a `Ramp`'s corners, a table's knots), plus the weather breaks
    (`weather.reader_events`: the table's knots and limiter crossings), which are step
    boundaries but not events, with each interval split into `substeps` equal steps. With the
    source drivers step means (module docstring, "Sources"), a step then never straddles an
    event: the drivers are smooth within every step (`Examples/CO2TransportStep.mo`'s 3.6 s
    pulse starts and ends on step boundaries instead of being spread over a 172.8 s step)."""
    return timeline.driver_grid(doc.experiment, lambda lo, hi: _events(doc, lo, hi), substeps)


def grid_events(doc: ModelicaDoc, grid: Tensor) -> tuple[Tensor, Tensor]:
    """`(jumps, kinks)`: the times of `grid` (a `driver_grid`) at which a signal's output
    jumps, and those at which it only kinks (`signals.events`), each event moved to the
    grid time it was merged into. A repeating weather file's year wrap is a jump; its knots
    and limiter crossings are neither (module docstring, "Weather and wind")."""
    return timeline.grid_events(grid, lambda lo, hi: _events(doc, lo, hi))


def _rows(grid: Tensor, times: Tensor) -> Tensor:
    """The position of each of `times` on `grid` (`driver_grid` holds every output time),
    by the sorted-grid search of `timeline._nearest` (O(n) memory, not all pairs)."""
    return timeline._nearest(grid, times)[0]


def _component_kinds(doc: ModelicaDoc) -> dict[str, str]:
    """`"observer"` or `"component"` per instance, for `_Signals.check_unused`."""
    return {
        c.name: "observer" if (c.role == "observer" or c.cls in schema.OBSERVERS) else "component"
        for c in doc.components
    }


def _injected(m) -> Tensor:
    """The injecting (positive) part of a source's mass flow (module docstring, "Sources")."""
    return _t(m).clamp(min=0.0)


def _stack(values: list[Tensor], n_t: int) -> tuple[Tensor, bool]:
    """Stack scalars (`()`) and series (`(n_t,)`) along a new LAST axis: a series
    `(n_t, len(values))` if any entry is one (flag True), else `(len(values),)`."""
    if not values:
        return torch.zeros(0, dtype=F64), False
    if any(v.ndim for v in values):
        return torch.stack([v.expand(n_t) for v in values], dim=-1), True
    return torch.stack(values), False


def _stack_nested(rows: list[list[Tensor]], K: int, n_t: int) -> tuple[Tensor, bool]:
    """`rows[i][k]` (scalar or series) -> `(n, K)`, or `(n_t, n, K)` if any is a series."""
    if not rows:
        return torch.zeros(0, K, dtype=F64), False
    if any(v.ndim for r in rows for v in r):
        return torch.stack(
            [torch.stack([v.expand(n_t) for v in r], dim=-1) for r in rows], dim=-2
        ), True
    return torch.stack([torch.stack(r) for r in rows]), False


class _Signals(SignalResolver):
    """The document's signals keyed by the input they drive, evaluated on the time grid
    (`noodl.modelica.inputs.SignalResolver`).

    A constant signal stays a 0-d constant driver (`get`, `require`, `mean`, `point`). The
    closed-loop blocks (`closed`, `feedback.closed_loop`) are left to the feedback network,
    and an input of an observer the reader ignores is never refused as unread.
    """

    def __init__(
        self, doc: ModelicaDoc, times: Tensor, kind_of: Mapping[str, str], errors: list[str]
    ) -> None:
        super().__init__(doc.signals, times, errors)
        self.times = times
        self.kind_of = kind_of

    def get(self, target: str) -> Tensor | None:
        return _constant(self.series(target))

    def require(self, comp: Component, port: str) -> Tensor | None:
        return _constant(super().require(comp, port))

    def mean(self, fn, *terms) -> Tensor:
        """`fn(*values)` averaged over every step (`signals.interval_means`): entry `k >= 1`
        is its mean over `(times[k-1], times[k])`, entry 0 its value at `times[0]`. Each
        term is a constant (float or 0-d tensor) or the name of a driven input (evaluated
        at the quadrature nodes). All-constant terms give the 0-d constant `fn(*terms)`.

        Used for the quantities a step INTEGRATES, the mass, heat and species sources:
        `run.simulate` advances from `times[k-1]` to `times[k]` with the drivers of
        `times[k]`, so a point value would hold the end value over the whole step and miss
        an event inside it (`Examples/CO2TransportStep.mo`: a 3.6 s pulse between two
        172.8 s output times would inject nothing). The mean makes the injected amount
        per step exact."""
        driven = [x for x in terms if isinstance(x, str)]
        if not driven:
            return torch.as_tensor(fn(*terms), dtype=F64)
        breaks: set[float] = set()
        for x in driven:
            breaks |= self.breaks(x)

        def values(t: Tensor) -> Tensor:
            return fn(
                *(
                    self.values_at(x, t) if isinstance(x, str) else torch.as_tensor(x, dtype=F64)
                    for x in terms
                )
            )

        return _constant(signals.interval_means(values, self.times, breaks))

    def point(self, fn, *terms) -> Tensor:
        """`fn(*values)` at every grid time (the left limit at an event, `signals`
        module docstring), with the terms of `mean`; a constant stays 0-d."""
        values = [
            self.get(x) if isinstance(x, str) else torch.as_tensor(x, dtype=F64) for x in terms
        ]
        y = torch.as_tensor(fn(*values), dtype=F64)
        return _constant(y) if y.ndim else y

    def check_unused(self, instances: Collection[str] | None = None) -> None:
        """Refuse every signal driving an input nothing read; only the inputs of `instances`
        when given. An observer's inputs feed a block the reader ignores."""
        super().check_unused(instances, ignore=lambda inst, s: self.kind_of.get(inst) == "observer")


def _constant(y: Tensor | None) -> Tensor | None:
    """A series that holds one value throughout as that 0-d value; otherwise a copy."""
    if y is None:
        return None
    if bool((y == y[0]).all()):
        return y[0].clone()
    return y.clone()


# -------------------------------------------------------------------------- heads
class _ColumnHead:
    """Hydrostatic head of a fused column chain (see the graph.py docstring):
    `sum(sign h rho g_n)` with `rho = density_pTX(p_default, T, X_w)` of the node each
    column's `densitySelection` names (`MediumColumn.mo`, equation section: `fromTop` reads
    `inStream(port_a...)`, the state beyond the column's top port, `fromBottom` the one beyond
    its bottom port, `actual` `actualStream(port_a...)`, the stream entering the column;
    every medium through `Psychrometrics.Functions.density_pTX` with `X_w = 0` when the medium
    has no moisture). Shape `(..., 1)`.

    `nodes` are the columns' nodes while the path's flow (column `edge` of `"air.q"`) is
    forward, `nodes_reverse` while it is reverse, read from the driver `"air.forward"`
    (module docstring, "Flow elements in series"); they differ only for `actual`. Without
    `nodes_reverse` the head does not depend on the flow's direction."""

    def __init__(
        self,
        kind: str,
        coeff: Tensor,
        nodes: Tensor,
        nodes_reverse: Tensor | None = None,
        edge: int | None = None,
    ) -> None:
        self.kind = kind
        self.coeff = coeff.detach()
        self.nodes = nodes
        self.nodes_reverse = nodes_reverse
        self.edge = edge  # set once the air layer's edge order is known

    def __call__(self, drivers: Mapping[str, Tensor]) -> Tensor:
        def head() -> Tensor:
            nodes = self.nodes
            if self.nodes_reverse is not None:
                forward = drivers["air.forward"][..., self.edge : self.edge + 1] > 0.5
                nodes = torch.where(forward, self.nodes, self.nodes_reverse)
            T, X = drivers["T"], drivers["X_w"]
            batch = broadcast_shapes(T.shape[:-1], X.shape[:-1], nodes.shape[:-1])
            idx = nodes.expand(batch + nodes.shape[-1:])
            T = T.expand(batch + T.shape[-1:]).gather(-1, idx)
            X = X.expand(batch + X.shape[-1:]).gather(-1, idx)
            rho = _moist_air_buoyancy_density(T, X)
            return (self.coeff * rho).sum(-1, keepdim=True)

        key = (drivers.get("T"), drivers.get("X_w"), drivers.get("air.forward"))
        return memo(self, "head", key, head)


def _check_same_edges(layer: KirchhoffLayer, air: KirchhoffLayer, what: str) -> None:
    """Raise `ValueError` unless `layer` has `air`'s edge kinds and edge count.

    The step-start, t = StartTime and held layers read the `"air.edge_head"` the zone-state
    closure wrote for the main air layer, one value per edge in its order; a layer with other
    edges would add each head to the wrong column.
    """
    if tuple(layer.kinds) != tuple(air.kinds) or len(layer.cols) != len(air.cols):
        raise ValueError(
            f"modelica: {what} has edge kinds {list(layer.kinds)} ({len(layer.cols)} edges), "
            f"the air layer {list(air.kinds)} ({len(air.cols)} edges); they must agree to "
            f'read the same "air.edge_head"'
        )


# ------------------------------------------------------------------------ laws
class _ZonalFlowEdge(ConstitutiveLaw):
    """One direction of a `ZonalFlow_ACS`/`ZonalFlow_m_flow`: a prescribed
    flow, independent of `dp` (`dp_independent`), oriented side A -> side B.

    `ZonalFlow_m_flow.mo:10-11`: `port_a1.m_flow = mAB_flow`, `port_a2.m_flow = mBA_flow`.
    `ZonalFlow_ACS.mo:38-42`: `V_flow = V ACS`, `m_flow = V_flow rho` with `rho = rho_default`
    if `useDefaultProperties` else `(Medium.density(sta_a1_inflow) +
    Medium.density(sta_a2_inflow))/2`, both ports carrying `m_flow`. `sta_a1_inflow` is at
    `port_a1.p` with `port_b1.h_outflow = inStream(port_a1.h_outflow)` (`ZonalFlow.mo`), i.e.
    side A's pressure and state; `sta_a2_inflow` side B's. The `"ab"` edge carries
    `port_a1.m_flow`, the `"ba"` edge `-port_a2.m_flow` (flow from B to A is negative here).

    This is `noodl.elements.fixed.FixedFlow`'s law with the flow read from drivers each call
    rather than held as a fixed parameter: the input signal, and for the ACS form the port
    densities, may change during a simulation.
    """

    dp_independent = True

    def __init__(
        self,
        *,
        kind: str,
        direction: str,
        src: int,
        tgt: int,
        medium: AirMedium,
        key: str,
        V: float | None = None,
        use_default: bool = True,
    ) -> None:
        super().__init__(kind)
        self.direction = direction
        self.src, self.tgt = int(src), int(tgt)
        self.medium = medium
        self.key = key
        self.V = None if V is None else float(V)
        self.use_default = bool(use_default)

    def _value(self, drivers) -> Tensor:
        u = torch.as_tensor(drivers[self.key])
        if self.V is None:  # ZonalFlow_m_flow
            m = u
        else:
            if self.use_default:
                rho = self.medium.rho_default
            else:
                p, T, X = drivers["p_abs"], drivers["T"], drivers["X_w"]
                i, j = self.src, self.tgt
                rho = 0.5 * (
                    self.medium.density(p[..., i], T[..., i], X[..., i])
                    + self.medium.density(p[..., j], T[..., j], X[..., j])
                )
            m = self.V * u * rho
        m = m.unsqueeze(-1) if m.ndim else m.reshape(1)
        return m if self.direction == "ab" else -m

    def flow(self, dp: Tensor, drivers=None) -> Tensor:
        return self._value(drivers) + torch.zeros_like(dp)

    def dflow(self, dp: Tensor, drivers=None) -> Tensor:
        return torch.zeros_like(self.flow(dp, drivers))

    def linear_init(self, drivers=None) -> tuple[Tensor, Tensor]:
        v = self._value(drivers)
        return v, torch.zeros_like(v)


class _MoverHead(ImplicitLaw):
    """A `Buildings.Fluid.Movers.FlowControlled_dp` with its pressure rise prescribed: the
    relation `dp_mover = port_b.p - port_a.p` (`FlowControlled_dp.mo`: `dp_internal = dp_in`
    for `inputType = Continuous`, `constantHead` for `Constant`), the mass flow an unknown of
    the layer (`m_flow` follows from the rest of the network, the mover's own flow
    characteristic is not used). The edge runs from `port_a` to `port_b`, so the layer's
    `dp = phi[a] - phi[b]` is `-dp_mover` and the residual is `dp + dp_mover`; linear in
    `(dp, q)` given the driver. `key` names the driver that holds `dp_in` (Pa), or `None`
    when the rise is the constant `head`.
    """

    linear = True

    def __init__(self, *, kind: str, head: float | None = None, key: str | None = None) -> None:
        super().__init__(kind)
        self.head, self.key = head, key

    def residual(self, dp, q, drivers, ctx):
        if self.key is None:
            return dp + self.head
        u = torch.as_tensor(drivers[self.key])
        return dp + (u.unsqueeze(-1) if u.ndim else u.reshape(1))


class _HeldMover(FixedFlow):
    """A mover in a layer that holds both of its ends at given pressures (the t = StartTime
    and step-start layers of volume mass storage, `init_layer`, `state0_layer`): its rise
    relation has no unknown there, and its flow is not that layer's to fix (`run`, "Movers
    with volume mass storage"), so the edge carries a placeholder zero flow, which `run`
    replaces."""

    def __init__(self, kind: str) -> None:
        super().__init__(0.0, kind=kind)


def _hold_movers(net: Network, laws: list, held: Collection[str]) -> list:
    """`laws` with every mover whose two ends are both in `held` (node names) a
    `_HeldMover`: a layer with those nodes as boundaries would otherwise be singular."""
    names = set(held)
    out = []
    for law in laws:
        if isinstance(law, _MoverHead):
            src, tgt = net.endpoints(law.kind)
            ends = {net.nodes[int(i)] for i in (*src.tolist(), *tgt.tolist())}
            if ends <= names:
                law = _HeldMover(law.kind)
        out.append(law)
    return out


def _mover(
    comp: Component, kind: str, sig: _Signals, inputs: dict[str, Tensor], errors: list[str]
) -> ConstitutiveLaw | None:
    """The law of a `FlowControlled_dp` (`_MoverHead`); every MBL feature the law does not
    reproduce is refused by name, each against its MBL default (`FlowControlled_dp.mo`,
    `PartialFlowMachine.mo`)."""
    p = comp.parameters
    bad = len(errors)

    def refuse(why: str) -> None:
        errors.append(f"{comp.name} ({comp.cls}): {why}")

    if p.get("use_riseTime", True) is not False:  # default true: a 30 s rate limiter on dp
        refuse(
            "use_riseTime must be false (MBL's default, true, passes the pressure rise "
            "through a rate limiter)"
        )
    if p.get("addPowerToMedium", True) is not False:  # default true: heat added to the air
        refuse(
            "addPowerToMedium must be false (MBL's default, true, heats the air by the fan power)"
        )
    dyn = _short(p.get("energyDynamics"), "DynamicFreeInitial")
    if dyn != "SteadyState":
        refuse(
            f"energyDynamics = {dyn} is not supported (the mover then holds a mixing "
            f"volume; only SteadyState)"
        )
    if p.get("prescribeSystemPressure", False) is not False:
        refuse("prescribeSystemPressure = true is not supported")
    mode = _short(p.get("inputType"), "Continuous")
    head, key = None, None
    if mode == "Constant":
        head = p.get("constantHead", p.get("dp_nominal"))
        if head is None:
            refuse("inputType = Constant needs constantHead (or dp_nominal); neither exported")
        else:
            head = float(head)
    elif mode == "Continuous":
        dp_in = sig.require(comp, "dp_in")
        if dp_in is not None:
            key = f"{comp.name}.dp_in"
            inputs[key] = dp_in
    else:
        refuse(f"inputType = {mode} is not supported (Constant and Continuous are)")
    if len(errors) > bad or (head is None and key is None):
        return None
    return _MoverHead(kind=kind, head=head, key=key)


# ------------------------------------------------------------------------- closure
EXTRACTION = "extraction.sources"  # kg/s, <= 0, full node: air a source draws out of a zone
FORWARD = "air.forward"  # 1.0 where an edge's last solved flow is >= 0, else 0.0


@dataclass(frozen=True)
class _Series:
    """Flow elements in series as the closure sees them (module docstring, "Flow elements in
    series"). `flow_cols`: the `"air.q"` column of each flow edge of the transport layers
    `layers`, in their `flow_kinds` order (a run's edge: its first element's column).
    `junctions`: the junction nodes; `col`, `src`, `tgt`: the `"air.q"` column of each one's
    run and the run's two ends (the upwind end is `src` while that flow is `>= 0`)."""

    flow_cols: Tensor
    layers: tuple[str, ...]
    junctions: Tensor
    col: Tensor
    src: Tensor
    tgt: Tensor

    def fill(self, values: Tensor, q: Tensor | None) -> Tensor:
        """`values` `(..., n, K)` with each junction's row set to its run's upwind end's at
        the flows `q` (`src` without flows)."""
        up = self.src if q is None else torch.where(q[..., self.col] >= 0, self.src, self.tgt)
        batch = broadcast_shapes(values.shape[:-2], up.shape[:-1])
        full = values.expand(batch + values.shape[-2:])
        idx = (
            up.expand(batch + up.shape[-1:])
            .unsqueeze(-1)
            .expand(batch + up.shape[-1:] + values.shape[-1:])
        )
        out = full.clone()
        out[..., self.junctions, :] = full.gather(-2, idx)  # from the unmodified values
        return out


class _ZoneStateClosure:
    """Writes the full-node drivers `"T"`, `"p_abs"` (and `"X_w"` when moisture is carried)
    from the transport states, the boundary drivers and the last solved `"air.phi"` (module
    docstring, "p_abs"), the air layer's head `"air.edge_head"` (`edge_heads`, after the
    drivers its terms read), and the sources of air drawn out of a zone at its own state
    (`EXTRACTION`, module docstring, "Sources"). With elements in series (`series`) it fills
    each junction with its run's upwind end and writes the transport layers' flows
    `"<layer>.q"`; with an `actual` column (`forward_edges`, the number of air edges) it
    writes `FORWARD`, both from the state's `"air.q"` (module docstring, "Flow elements in
    series")."""

    def __init__(
        self,
        *,
        medium: AirMedium,
        p_ref: float,
        T0: Tensor,
        phi0: Tensor,
        X0: Tensor,
        air_interior: Tensor,
        air_bound: Tensor,
        th_interior: Tensor | None,
        th_bound: Tensor,
        sp_interior: Tensor | None,
        sp_bound: Tensor | None,
        water: int | None,
        n_species: int,
        heat_edges: tuple[Tensor, Tensor] | None = None,
        series: _Series | None = None,
        forward_edges: int | None = None,
        heads: tuple[_ColumnHead, ...] = (),
        jump_edges: tuple[int, ...] = (),
        edge_heads: EdgeHeads | None = None,
        state0_layer=None,
    ) -> None:
        self.medium = medium
        self.p_ref = float(p_ref)
        self.T0, self.phi0, self.X0 = T0, phi0, X0
        self.air_interior, self.air_bound = air_interior, air_bound
        self.th_interior, self.th_bound = th_interior, th_bound
        self.sp_interior, self.sp_bound = sp_interior, sp_bound
        self.water = water
        self.n_species = n_species
        # Moist-air heat carrier (module docstring, "Capacities"): the (src, tgt) node of
        # every air-layer edge in `"air.q"` order, set only when water vapour is carried
        # into a thermal layer by a medium whose cp depends on it.
        self.heat_edges = heat_edges
        self.series = series
        self.forward_edges = forward_edges
        # The heads of `actual` columns (reading FORWARD), and the air layer of the algebraic
        # pressures at a step's start when flows reverse there (`run._Midpoint`): with volume
        # mass storage the storing zones are its boundary; None for the whole air layer.
        self.heads = heads
        # The edges whose flow's sign the heads read: each head's path and the other
        # elements of its run in series, which carry the same flow.
        self.jump_edges = jump_edges
        self.state0_layer = state0_layer
        # The air layer's head terms, written as `"air.edge_head"` after "T", "X_w" and FORWARD.
        self.edge_heads = edge_heads
        self.c0 = medium.specific_heat_cp(medium.X_default[0] if medium.has_moisture else 0.0)
        self.cp_dry = medium.specific_heat_cp(0.0)
        self.cp_slope = medium.specific_heat_cp(1.0) - self.cp_dry

    @staticmethod
    def _scatter(base: Tensor, parts: list[tuple[Tensor, Tensor]]) -> Tensor:
        shapes = [v.shape[:-1] for v, _ in parts]
        batch = broadcast_shapes(*shapes) if shapes else torch.Size()
        out = base.to(F64).expand(batch + base.shape).clone()
        for value, idx in parts:
            if idx.numel():
                out[..., idx] = value.expand(batch + (idx.numel(),))
        return out

    def temperatures(self, state, drivers) -> Tensor:
        parts = [(drivers["thermal.x_boundary"], self.th_bound)]
        if self.th_interior is not None:
            parts.append((state["thermal.x"], self.th_interior))
        T = self._scatter(self.T0, parts)
        if self.series is not None:
            T = self.series.fill(T.unsqueeze(-1), state.get("air.q")).squeeze(-1)
        return T

    def species(self, state, drivers) -> Tensor | None:
        """Full-node species mass fractions `(..., n, K)` (water last when carried)."""
        if self.sp_interior is None:
            return None
        x_i, x_b = state["species.x"], drivers["species.x_boundary"]
        batch = broadcast_shapes(x_i.shape[:-2], x_b.shape[:-2])
        n = self.T0.numel()
        out = torch.zeros(batch + (n, self.n_species), dtype=F64)
        if self.water is not None:
            out[..., :, self.water] = self.X0
        out[..., self.sp_interior, :] = x_i.expand(
            batch + (self.sp_interior.numel(), self.n_species)
        )
        out[..., self.sp_bound, :] = x_b.expand(batch + (self.sp_bound.numel(), self.n_species))
        if self.series is not None:
            out = self.series.fill(out, state.get("air.q"))
        return out

    def pressures(self, state, drivers) -> Tensor:
        parts = [(drivers["air.phi_boundary"], self.air_bound)]
        phi = state.get("air.phi")
        if phi is not None and self.air_interior.numel():
            parts.append((phi[..., self.air_interior], self.air_interior))
        return self.p_ref + self._scatter(self.phi0, parts)

    def cp_correction(self, q: Tensor, T: Tensor, X: Tensor) -> Tensor:
        """Full-node heat source (W) that turns the thermal layer's one-`cp` balance into
        MBL's moist-air one (module docstring, "Capacities"): at thermal-interior node `i`,
        `c0 sum_in |q| (cp(X_up)/cp(X_i) - 1) (T_up - T_i)` over the edges flowing into `i`,
        with `c0` the layer's carrier and capacity `cp` (at `X_default`). With it,
        `m c0 dT_i/dt = (c0/cp(X_i)) sum_in |q| cp(X_up) (T_up - T_i)`, which is
        `m cp(X_i) dT_i/dt = sum_in m_in cp(X_in) (T_in - T_i)`."""
        src, tgt = self.heat_edges
        up = torch.where(q >= 0, src, tgt)
        dn = torch.where(q >= 0, tgt, src)
        cp = self.cp_dry + self.cp_slope * X
        T_up, T_dn = T.gather(-1, up), T.gather(-1, dn)
        cp_up, cp_dn = cp.gather(-1, up), cp.gather(-1, dn)
        w = self.c0 * q.abs() * (cp_up / cp_dn - 1.0) * (T_up - T_dn)
        out = torch.zeros(q.shape[:-1] + T.shape[-1:], dtype=F64)
        out = out.scatter_add(-1, dn.expand(w.shape), w)
        keep = torch.zeros(T.shape[-1], dtype=torch.bool)
        keep[self.th_interior] = True
        return torch.where(keep, out, torch.zeros_like(out))

    @staticmethod
    def _add(out: dict, drivers, key: str, src: Tensor) -> None:
        base = out.get(key, drivers.get(key))
        out[key] = src if base is None else base + src

    def __call__(self, state, drivers):
        T = self.temperatures(state, drivers)
        out = {"T": T, "p_abs": self.pressures(state, drivers)}
        q = state.get("air.q")
        if self.forward_edges is not None:
            out[FORWARD] = (
                torch.ones(self.forward_edges, dtype=F64) if q is None else (q >= 0).to(F64)
            )
        if self.series is not None:
            flows = (
                torch.zeros(self.series.flow_cols.numel(), dtype=F64)
                if q is None
                else q[..., self.series.flow_cols]
            )
            for name in self.series.layers:
                out[f"{name}.q"] = flows
        if self.water is not None:
            out["X_w"] = self.species(state, drivers)[..., self.water]
            q = state.get("air.q")
            if self.heat_edges is not None and q is not None:
                self._add(out, drivers, "thermal.sources", self.cp_correction(q, T, out["X_w"]))
        e = drivers.get(EXTRACTION)
        if e is not None:
            # Air drawn out at the zone's own state (module docstring, "Sources").
            if self.th_interior is not None:
                keep = torch.zeros(T.shape[-1], dtype=torch.bool)
                keep[self.th_interior] = True
                src = torch.where(keep, self.c0 * e * T, torch.zeros_like(T))
                self._add(out, drivers, "thermal.sources", src)
            if self.sp_interior is not None:
                x = self.species(state, drivers)
                keep = torch.zeros(x.shape[-2], dtype=torch.bool)
                keep[self.sp_interior] = True
                src = torch.where(keep.unsqueeze(-1), e.unsqueeze(-1) * x, torch.zeros_like(x))
                self._add(out, drivers, "species.sources", src)
        if self.edge_heads is not None:
            # The terms read "T", "X_w" and FORWARD as just written above.
            out.update(self.edge_heads(state, ChainMap(out, drivers)))
        return out


# --------------------------------------------------------------------------- build
@dataclass
class _Zone:
    comp: Component
    V: float
    T_start: float
    p_start: float
    X_w: float
    C: list[float]
    rho_start: float
    heat_capacity: float
    csen: float = 0.0  # ConservationEquation.mo:124-125, J/K
    # LumpedVolumeDeclarations.mo:18 (massDynamics = energyDynamics by default);
    # PartialMixingVolume.mo:6 (initialize_p = not singleState: true for the three media).
    mass_dynamics: str = "DynamicFreeInitial"
    initialize_p: bool = True
    steady_mass: bool = False  # massDynamics = SteadyState: m = V rho_start
    pinned: float | None = None


def _param(comp: Component, key: str, errors: list[str], default=None, *, required=False):
    if key in comp.parameters:
        return comp.parameters[key]
    if required:
        errors.append(
            f"{comp.name} ({comp.cls}): parameter {key!r} is required and was not exported"
        )
        return None
    return default


def _one_way(
    comp: Component, kind: str, med: AirMedium, errors: list[str]
) -> ConstitutiveLaw | None:
    cls = comp.cls.rsplit(".", 1)[-1]
    p = comp.parameters
    if p.get("useDefaultProperties", True) is False:
        errors.append(
            f"{comp.name} ({comp.cls}): useDefaultProperties = false is not "
            f"supported (the MBL laws are transcribed for the default density)"
        )
        return None
    dpt = float(p.get("dp_turbulent", 0.1))  # PartialOneWayFlowElement.mo:14
    rho = med.rho_default

    def req(key):
        return _param(comp, key, errors, required=True)

    try:
        if cls == "Orifice":
            A = req("A")
            if A is None:
                return None
            return regularized_orifice(
                A, p.get("CD", 0.65), p.get("m", 0.5), dpt, rho_default=rho, kind=kind
            )
        if cls == "EffectiveAirLeakageArea":
            L = req("L")
            if L is None:
                return None
            return effective_leakage_area(
                L,
                p.get("dpRat", 4.0),
                p.get("CDRat", 1.0),
                p.get("m", 0.65),
                dpt,
                rho_default=rho,
                kind=kind,
            )
        if cls == "Point_m_flow":
            dp, mf = req("dpMea_nominal"), req("mMea_flow_nominal")
            if dp is None or mf is None:
                return None
            return power_law_from_point(dp, mf, p.get("m", 0.5), dpt, rho_default=rho, kind=kind)
        if cls == "Points_m_flow":
            dp, mf = req("dpMea_nominal"), req("mMea_flow_nominal")
            if dp is None or mf is None:
                return None
            return power_law_from_points(dp, mf, dpt, rho_default=rho, kind=kind)
        if cls == "Coefficient_V_flow":
            C, m = req("C"), req("m")
            if C is None or m is None:
                return None
            return power_law_coefficient(C, m, "volume", dpt, rho_default=rho, kind=kind)
        if cls == "Coefficient_m_flow":
            k = req("k")
            if k is None:
                return None
            return power_law_coefficient(
                k, p.get("m", 0.5), "mass", dpt, rho_default=rho, kind=kind
            )
        if cls == "Table_V_flow":
            dp, vf = req("dpMea_nominal"), req("VMea_flow_nominal")
            if dp is None or vf is None:
                return None
            return SplineFlowTable(dp, vf, form="volume", rho_default=rho, kind=kind)
        if cls == "Table_m_flow":
            dp, mf = req("dpMea_nominal"), req("mMea_flow_nominal")
            if dp is None or mf is None:
                return None
            return SplineFlowTable(dp, mf, form="mass", kind=kind)
    except (ValueError, TypeError) as exc:
        errors.append(f"{comp.name} ({comp.cls}): {exc}")
        return None
    errors.append(f"{comp.name} ({comp.cls}): one-way flow element not converted")
    return None


def _zone(comp: Component, med: AirMedium, errors: list[str]) -> _Zone | None:
    p = comp.parameters
    cls = comp.cls.rsplit(".", 1)[-1]
    if cls == "DelayFirstOrder":
        # DelayFirstOrder.mo:4-6,8,11-12: V = m_flow_nominal*tau/rho_default, mSenFac = 1.
        mfn = _param(comp, "m_flow_nominal", errors, required=True)
        if mfn is None:
            return None
        V = float(mfn) * float(p.get("tau", 60.0)) / med.rho_default
        mSenFac = 1.0
    else:
        Vp = _param(comp, "V", errors, required=True)
        if Vp is None:
            return None
        V = float(Vp)
        mSenFac = float(p.get("mSenFac", 1.0))  # PartialMixingVolume / LumpedVolumeDecl.
    if not V > 0.0:
        errors.append(f"{comp.name} ({comp.cls}): volume must be positive, got {V!r}")
        return None
    # LumpedVolumeDeclarations.mo:29-39: start values default to the medium defaults.
    T_start = float(p.get("T_start", med.T_default))
    p_start = float(p.get("p_start", med.p_default))
    X_start = p.get("X_start", list(med.X_default))
    X_w = float(X_start[0]) if med.has_moisture and X_start else 0.0
    C = [float(c) for c in p.get("C_start", [])]
    rho_start = float(med.density(_t(p_start), T_start, X_w))
    cp = med.specific_heat_cp(med.X_default[0] if med.has_moisture else 0.0)
    # ConservationEquation.mo:124-125: CSen = (mSenFac - 1)*rho_default*cp_default*V.
    csen = (mSenFac - 1.0) * med.rho_default * cp * V
    heat = rho_start * V * cp + csen
    energy = p.get("energyDynamics")
    mass_dyn = _short(p.get("massDynamics", energy), "DynamicFreeInitial")
    return _Zone(
        comp=comp,
        V=V,
        T_start=T_start,
        p_start=p_start,
        X_w=X_w,
        C=C,
        rho_start=rho_start,
        heat_capacity=heat,
        csen=csen,
        mass_dynamics=mass_dyn,
        initialize_p=bool(p.get("initialize_p", True)),
        steady_mass=mass_dyn == "SteadyState",
    )


# Weather-bus inputs of each Outside class (Outside.mo:7-8, Outside_Cp.mo:39-42,
# Outside_CpLowRise.mo:47-51, Outside_CpData.mo:85-89); `relHum` too for a medium with water
# (BaseClasses/Outside.mo:25-26, 51).
_OUTSIDE_INPUTS = {
    "Outside": ("pAtm", "TDryBul"),
    "Outside_Cp": ("pAtm", "TDryBul", "winSpe"),
    "Outside_CpLowRise": ("pAtm", "TDryBul", "winSpe", "winDir"),
    "Outside_CpData": ("pAtm", "TDryBul", "winSpe", "winDir"),
}


class _Weather:
    """The weather the model's Outside boundaries read and the outside air they impose
    (module docstring, "Weather and wind"). Errors go to the shared list, named."""

    def __init__(
        self,
        doc: ModelicaDoc,
        links: Mapping[str, Component],
        sig: _Signals,
        med: AirMedium,
        errors: list[str],
    ) -> None:
        self.doc, self.links, self.sig, self.med = doc, dict(links), sig, med
        self.errors = errors
        self.by_name = {c.name: c for c in doc.components}
        self.readers = [c for c in doc.components if c.cls in schema.WEATHER_READERS]
        self.outputs: dict[str, dict[str, Tensor]] = {}
        self.air: dict[str, outside.OutsideAir] = {}
        self._failed: set[str] = set()

    def inputs(self, comp: Component) -> tuple[str, ...]:
        names = _OUTSIDE_INPUTS[_short(comp.cls, "")]
        return names + (("relHum",) if self.med.has_moisture else ())

    def _reader(self, reader: Component) -> dict[str, Tensor] | None:
        """The outputs of `reader` that a linked boundary reads or that need no signal (an
        `Input` source with a signal driving it counts), evaluated once."""
        if reader.name in self.outputs or reader.name in self._failed:
            return self.outputs.get(reader.name)
        need = {
            q
            for bnd, r in self.links.items()
            if r.name == reader.name
            for q in self.inputs(self.by_name[bnd])
        }
        need |= {
            q
            for q in schema.WEATHER_BUS_OUTPUTS
            if weather.source(reader, q) != "Input" or f"{reader.name}.{q}_in" in self.sig.by_target
        }
        try:
            out = weather.reader_outputs(
                reader,
                self.doc,
                self.sig.times,
                lambda port: self.sig.get(f"{reader.name}.{port}"),
                tuple(q for q in schema.WEATHER_BUS_OUTPUTS if q in need),
            )
        except ModelicaImportError as exc:
            self.errors.append(str(exc).removeprefix("modelica: "))
            self._failed.add(reader.name)
            return None
        self.outputs[reader.name] = out
        return out

    def evaluate_readers(self) -> None:
        for reader in self.readers:
            self._reader(reader)

    def _bus(self, comp: Component) -> dict[str, Tensor] | None:
        need = self.inputs(comp)
        reader = self.links.get(comp.name)
        if reader is not None:
            out = self._reader(reader)
            return None if out is None else {q: out[q] for q in need}
        found: dict[str, Tensor] = {}
        missing: list[str] = []
        for q in need:
            v = self.sig.get(f"{comp.name}.weaBus.{q}")
            if v is None:
                missing.append(f"weaBus.{q}")
            else:
                found[q] = v.expand(self.sig.times.shape)
        if missing:
            self.errors.append(
                f"{comp.name} ({comp.cls}): {', '.join(missing)} come from no ReaderTMY3 wired "
                f"to its weaBus and from no supported signal (its weather data is missing)"
            )
            return None
        return found

    def outside_air(self, comp: Component) -> outside.OutsideAir | None:
        if comp.name in self.air:
            return self.air[comp.name]
        bus = self._bus(comp)
        if bus is None:
            return None
        cls, par = _short(comp.cls, ""), comp.parameters
        p_atm, T, phi = bus["pAtm"], bus["TDryBul"], bus.get("relHum")
        try:
            if cls == "Outside":
                air = outside.outside_air(p_atm, T, phi, self.med)
            elif cls == "Outside_Cp":
                if par.get("use_Cp_in"):
                    cp = self.sig.require(comp, "Cp_in")
                    if cp is None:
                        return None
                else:
                    cp = _t(float(par.get("Cp", 0.6)))  # Outside_Cp.mo:9
                air = outside.wind_exposed_air(
                    p_atm,
                    T,
                    phi,
                    self.med,
                    pressure_coefficient=cp,
                    wind_speed=bus["winSpe"],
                    density_at_boundary=False,
                )
            else:
                # Every required parameter is looked up before refusing, so that all the
                # missing ones are named together.
                keys = ("azi", "s") if cls == "Outside_CpLowRise" else ("azi", "incAngSurNor", "Cp")
                req = {k: _param(comp, k, self.errors, required=True) for k in keys}
                if any(v is None for v in req.values()):
                    return None
                incidence = outside.incidence_angle(bus["winDir"], float(req["azi"]))
                if cls == "Outside_CpLowRise":
                    cp = outside.low_rise_pressure_coefficient(
                        incidence, float(par.get("Cp0", 0.6)), float(req["s"])
                    )  # Outside_CpLowRise.mo:6
                    modifier = 1.0
                else:  # Outside_CpData
                    cp = outside.PressureCoefficientProfile(req["incAngSurNor"], req["Cp"])(
                        incidence
                    )
                    modifier = float(par.get("Cs", 1.0))  # Outside_CpData.mo:16-19
                air = outside.wind_exposed_air(
                    p_atm,
                    T,
                    phi,
                    self.med,
                    pressure_coefficient=cp,
                    wind_speed=bus["winSpe"],
                    density_at_boundary=True,
                    speed_modifier=modifier,
                )
        except ValueError as exc:
            self.errors.append(f"{comp.name} ({comp.cls}): {exc}")
            return None
        self.air[comp.name] = air
        return air

    def columns(self, rows: Tensor) -> dict[str, Tensor]:
        """`ModelicaNames.weather` at the driver-grid positions `rows`."""
        n_t = self.sig.times.shape
        out: dict[str, Tensor] = {}
        for reader, values in self.outputs.items():
            for q, v in values.items():
                out[f"{reader}.weaBus.{q}"] = v.expand(n_t)[rows].clone()
        for name, air in self.air.items():
            if air.wind_pressure is not None:
                out[f"{name}.pWin"] = air.wind_pressure.expand(n_t)[rows].clone()
        return out


# The one-sided differences of `_Builder.boundary_rates` step 1e-4 of the grid step on that
# side: well inside it (an event is a grid time, so no stencil reaches one), and far above the
# round-off of the times (a 2.6e6 s run's times are exact to 5e-10 s).
RATE_STEP_FRACTION = 1e-4


RATE_PREFIX = "modelica."


def boundary_rate_key(key: str, side: str) -> str:
    """The driver holding the rate of change of the boundary value `key` (`"<layer>.x_boundary"`)
    on `side` (`"left"`: from the step ending at the grid time, `"right"`: from the step
    starting there): `"modelica.<layer>.x_boundary_rate_<side>"`. Outside the layers' own
    key namespace, so `Model.check` does not take it for a layer key."""
    return f"{RATE_PREFIX}{key}_rate_{side}"


def is_boundary_rate_key(key: str) -> bool:
    return key.startswith(RATE_PREFIX) and "_rate_" in key


def _boundary_values(
    comp: Component,
    med: AirMedium,
    sig: _Signals,
    weather: _Weather,
    species_names: list[str],
    errors: list[str],
) -> dict | None:
    p = comp.parameters
    out: dict = {}
    if p.get("use_X_in") or p.get("use_Xi_in"):
        errors.append(
            f"{comp.name} ({comp.cls}): composition inputs (use_X_in, use_Xi_in) are not supported"
        )
    if comp.cls in schema.OUTSIDE_FAMILY:
        # BaseClasses/Outside.mo: pressure, temperature and humidity from the weather bus
        # (module docstring, "Weather and wind").
        air = weather.outside_air(comp)
        if air is None:
            return None
        pv, Tv, Xw = air.p, air.T, air.X_w
    else:
        # Boundary_pT.mo:6-16: p = p_default, T = T_default unless the inputs are used.
        pv = (
            sig.require(comp, "p_in") if p.get("use_p_in") else _t(float(p.get("p", med.p_default)))
        )
        Tv = (
            sig.require(comp, "T_in") if p.get("use_T_in") else _t(float(p.get("T", med.T_default)))
        )
        X = p.get("X", list(med.X_default))  # PartialSource_Xi_C.mo:15-18
        Xw = _t(float(X[0]) if med.has_moisture and X else 0.0)
    out["p"], out["T"], out["X_w"] = pv, Tv, Xw
    C = []
    for k in range(len(species_names)):
        if p.get("use_C_in"):
            C.append(sig.require(comp, f"C_in[{k + 1}]"))
        else:  # PartialSource_Xi_C.mo:19-22: C = fill(0, nC)
            values = p.get("C", [0.0] * len(species_names))
            C.append(_t(float(values[k]) if k < len(values) else 0.0))
    out["C"] = C
    if any(v is None for v in (pv, Tv, *C)):
        return None
    return out


class _Builder:
    def __init__(
        self,
        graph: ComponentGraph,
        doc: ModelicaDoc,
        substeps: int = 1,
        mass_storage: bool | None = None,
    ) -> None:
        self.graph, self.doc = graph, doc
        self.mass_storage = mass_storage
        self.errors: list[str] = []
        try:
            self.med = medium(str(doc.medium.get("class")))
        except KeyError as exc:
            raise ModelicaImportError(f"modelica: {exc.args[0]}") from None
        self.species_names = [str(s) for s in doc.medium.get("extraPropertiesNames", [])]
        self.out_times = experiment_times(doc)
        self.times = driver_grid(doc, substeps)  # the drivers' grid (`driver_grid`)
        self.n_t = int(self.times.numel())
        self.sig = _Signals(doc, self.times, _component_kinds(doc), self.errors)
        self.by_name = {c.name: c for c in doc.components}
        self.weather = _Weather(doc, dict(graph.weather), self.sig, self.med, self.errors)
        # Law inputs fed by signals (door `y`, zonal `ACS`/`mAB_flow`/`mBA_flow`), keyed
        # by their driver name "<instance>.<input>"; scalars or series over the grid.
        self._inputs: dict[str, Tensor] = {}
        # MediumColumn name -> (the flow element whose path holds it, its sign there).
        self._columns: dict[str, tuple[str, int]] = {}
        # A one-way element in series -> the zone/boundary its src and tgt sides reach.
        self._ends: dict[str, tuple[str, str]] = {}
        # ZonalFlow_m_flow instances: (component, mAB_flow, mBA_flow, side A, side B).
        self._zonal_pairs: list[tuple[Component, Tensor, Tensor, int, int]] = []

    # ------------------------------------------------------------- boundaries
    def boundary(self, comp: Component) -> dict | None:
        return _boundary_values(
            comp, self.med, self.sig, self.weather, self.species_names, self.errors
        )

    def boundary_rates(self, names: list[str]) -> dict[str, dict[str, tuple]] | None:
        """The time derivatives of boundaries `names`' values on the grid, one-sided:
        `{name: {"T": (left, right), "X_w": (left, right), "C": [(left, right), ...]}}`, each
        a series `(n_t,)`; `None` when every boundary value is constant in time. `left` is the
        derivative at each grid time from the step that ends there, `right` from the step that
        starts there (they differ at a kink: a ramp's corner, a limiter starting to cut). Each
        is the derivative at the grid time of the quadratic through the values at three
        points on that side, `t -+ d`, `t -+ 2 d`, `t -+ 3 d`, with `d` RATE_STEP_FRACTION of
        the grid step there, weighted by the offsets the times realise (`run._Midpoint`'s
        boundary profile). The first time has no step ending at it and the last none starting
        there: their missing side mirrors the other, so no stencil leaves the run (a weather
        file that does not repeat need not cover any time before the start). The values at
        all the stencil times are evaluated together, and any refusal there is raised."""
        g = self.times
        n = int(g.numel())
        if n < 2:
            return None
        h = g[1:] - g[:-1]
        d_right = torch.cat([h, -h[-1:]]) * RATE_STEP_FRACTION  # last: mirrored
        d_left = -torch.cat([-h[:1], h]) * RATE_STEP_FRACTION  # first: mirrored
        sides = {"left": d_left, "right": d_right}
        stencil = [(side, o) for side in sides for o in (1, 2, 3)]
        times = torch.cat([g + o * sides[side] for side, o in stencil])
        errors: list[str] = []
        sig = _Signals(self.doc, times, _component_kinds(self.doc), errors)
        weather = _Weather(self.doc, dict(self.graph.weather), sig, self.med, errors)
        values = {
            nm: _boundary_values(
                self.by_name[nm], self.med, sig, weather, self.species_names, errors
            )
            for nm in names
        }
        _refuse([f"the boundary rates' stencil times: {e}" for e in errors])
        if any(v is None for v in values.values()):
            return None
        offsets = {k: times[i * n : (i + 1) * n] - g for i, k in enumerate(stencil)}

        def weights(side: str) -> list[Tensor]:
            # d/dt at 0 of the quadratic through (e_i, v_i): L_i'(0) = -(e_j + e_k) /
            # ((e_i - e_j) (e_i - e_k)).
            e = [offsets[side, o] for o in (1, 2, 3)]
            return [
                -(e[j] + e[k]) / ((e[i] - e[j]) * (e[i] - e[k]))
                for i, j, k in ((0, 1, 2), (1, 0, 2), (2, 0, 1))
            ]

        w = {side: weights(side) for side in sides}

        def rate(side: str, value: Tensor) -> Tensor:
            v = torch.as_tensor(value, dtype=F64)
            if v.ndim == 0:  # constant
                return torch.zeros(n, dtype=F64)
            at = [
                v[stencil.index((side, o)) * n : (stencil.index((side, o)) + 1) * n]
                for o in (1, 2, 3)
            ]
            # The weights sum to zero: differences from the first value keep a constant's
            # rate exactly zero.
            return sum(wi * (vi - at[0]) for wi, vi in zip(w[side], at, strict=True))

        def both(value: Tensor) -> tuple[Tensor, Tensor]:
            return rate("left", value), rate("right", value)

        out: dict[str, dict[str, tuple]] = {}
        varying = False
        for nm in names:
            b = values[nm]
            entry: dict[str, object] = {
                "T": both(b["T"]),
                "X_w": both(b["X_w"]),
                "C": [both(c) for c in b["C"]],
            }
            varying |= any(bool((v != 0).any()) for key in ("T", "X_w") for v in entry[key])
            varying |= any(bool((v != 0).any()) for lr in entry["C"] for v in lr)
            out[nm] = entry
        return out if varying else None

    # ------------------------------------------------------------- build
    def build(self) -> tuple[Model, State, Drivers, ModelicaNames]:
        g, med, errors = self.graph, self.med, self.errors
        # Feedback control (module docstring): the closed-loop blocks are not evaluated
        # over the grid; the heat flows they drive enter through the feedback network.
        self.sig.closed = feedback.closed_loop(self.doc, g)
        zones: dict[str, _Zone] = {}
        for name in g.zones:
            z = _zone(self.by_name[name], med, errors)
            if z is not None:
                zones[name] = z
        bounds: dict[str, dict] = {}
        for name in g.boundaries:
            b = self.boundary(self.by_name[name])
            if b is not None:
                bounds[name] = b
        attached_p: dict[str, Tensor] = {}  # zone -> the attached boundary's pressure
        for zone, bcomp in g.attached:
            b = self.boundary(bcomp)
            if b is not None:
                attached_p[zone] = b["p"]
        self.weather.evaluate_readers()

        # Pinned temperatures.
        for pin in g.pins:
            G = _param(pin.conductor, "G", errors, required=True)
            T = _param(pin.source, "T", errors, required=True)
            if G is None or T is None:
                continue
            if float(G) < G_PIN_MIN:
                errors.append(
                    f"{pin.conductor.name} ({pin.conductor.cls}): G = {float(G)!r} W/K is "
                    f"below {G_PIN_MIN:g} W/K; only a fixed temperature through a stiff "
                    f"conductor (G >= {G_PIN_MIN:g}) is supported"
                )
                continue
            z = zones.get(pin.zone)
            if z is not None:
                if z.pinned is not None:
                    errors.append(f"{pin.zone}: pinned by more than one fixed temperature")
                z.pinned = float(T)
        for name, z in zones.items():
            dyn = _short(z.comp.parameters.get("energyDynamics"), "DynamicFreeInitial")
            if dyn not in _FREE_ENERGY and z.pinned is None:
                errors.append(
                    f"{name} ({z.comp.cls}): energyDynamics = {dyn} is not supported (the "
                    f"zone temperature starts at T_start: FixedInitial or DynamicFreeInitial)"
                )
        # Volume mass storage (module docstring): every zone whose massDynamics is not
        # SteadyState, unless the caller asked for the quasi-steady airflow.
        storage_zones = (
            {nm for nm, z in zones.items() if z.mass_dynamics != "SteadyState"}
            if self.mass_storage is not False
            else set()
        )
        if self.mass_storage is True and not storage_zones:
            errors.append(
                "mass_storage=True: no volume has a dynamic mass balance "
                "(massDynamics is SteadyState everywhere)"
            )
        use_storage = bool(storage_zones)

        node_names = list(g.zones) + list(g.boundaries) + list(g.junctions)
        index = {n: i for i, n in enumerate(node_names)}
        net = Network(dtype=F64)
        for n in node_names:
            if n in zones:
                z = zones[n]
                net.add_node(n, volume=z.V, T0=z.T_start, z_ref=0.0)
            else:
                net.add_node(n, volume=0.0, T0=med.T_default, z_ref=0.0)
        # Each path's ends as its columns see them: across a junction, the run's end on
        # that side (module docstring, "Flow elements in series").
        for chain in g.series:
            for path, sign in zip(chain.paths, chain.signs, strict=True):
                ends = (chain.src, chain.tgt) if sign > 0 else (chain.tgt, chain.src)
                self._ends[path.element.name] = ends

        laws: list[ConstitutiveLaw] = []
        heads: list = []
        kinds: dict[str, tuple[str, ...]] = {}
        edge_dirs: dict[str, list[tuple[str, int, int]]] = {}  # name -> (kind, j, sign)
        extra_ports: dict[str, tuple[str, int, int]] = {}
        pressure_edges: list[tuple[int, int]] = []

        for path in g.paths:
            self._path(path, net, index, laws, heads, kinds, edge_dirs, pressure_edges)
        # Each run of elements in series is one edge of the transport layers (module
        # docstring, "Flow elements in series").
        in_series: set[str] = set()
        series_kinds: dict[str, str] = {}  # "series:<first>" -> the first element's kind
        for chain in g.series:
            first = min(p.element.name for p in chain.paths)
            in_series.update(f"airpath:{p.element.name}" for p in chain.paths)
            series_kinds[f"series:{first}"] = f"airpath:{first}"
            net.add_edge(chain.src, chain.tgt, kind=f"series:{first}")
        for door in g.doors:
            self._door(door, net, index, laws, heads, kinds, edge_dirs, extra_ports, pressure_edges)
        for zf in g.zonal:
            self._zonal(zf, net, index, laws, kinds, edge_dirs, extra_ports)

        # Moisture (module docstring).
        # With no volume no node carries water: the boundaries' composition reaches none.
        carry_water = (
            med.has_moisture
            and bool(zones)
            and (
                use_storage  # MBL's Xi changes by X dm/m in a storing volume (storage.py)
                or any(abs(z.X_w - med.X_default[0]) > 0.0 for z in zones.values())
                or any(
                    bool((torch.as_tensor(b["X_w"]) != med.X_default[0]).any())
                    for b in bounds.values()
                )
                or any(
                    c.cls.endswith("MassFlowSource_T")
                    and float(c.parameters.get("X", list(med.X_default))[0]) != med.X_default[0]
                    for c, _ in g.sources
                )
            )
        )
        K = len(self.species_names) + (1 if carry_water else 0)
        water = len(self.species_names) if carry_water else None

        sources = self._sources(zones, index, water, K)
        self.sig.check_unused()

        n = net.n
        # Closed zone groups -> air-layer pressure references (module docstring).
        parent = list(range(n))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for a, b in pressure_edges:
            parent[find(a)] = find(b)
        has_boundary = {find(index[b]) for b in g.boundaries}
        # A group holding a storing zone is grounded by that storage (storage.py).
        stored_roots = {find(index[z]) for z in storage_zones}
        references: list[str] = []
        seen_roots: set[int] = set()
        for zone, bcomp in g.attached:  # module docstring, "Closed zone groups"
            r = find(index[zone])
            if r in has_boundary or r in seen_roots:
                errors.append(
                    f"{bcomp.name} ({bcomp.cls}): wired straight to {zone}, whose zone group "
                    f"also reaches another boundary; not supported (the boundary would "
                    f"exchange air with the zone)"
                )
            seen_roots.add(r)
            references.append(zone)
        # Each remaining closed group's reference is its LARGEST zone (the first on a tie):
        # the one whose pressure MBL's mass storage moves least (module docstring).
        largest: dict[int, str] = {}
        for name in g.zones:
            r = find(index[name])
            if r in has_boundary or r in seen_roots or r in stored_roots or name not in zones:
                continue
            if r not in largest or zones[name].V > zones[largest[r]].V:
                largest[r] = name
        references.extend(largest.values())
        # A closed group can only hold balanced exchanges: its
        # reference zone is a pressure boundary of the air layer but an interior node of the
        # transport layers, so any net inflow would accumulate heat and species there
        # without bound. Refuse every source in such a group, and every ZonalFlow_m_flow
        # touching one whose two directions are not the same flow.
        closed = {find(index[r]) for r in references} - stored_roots
        for comp, node in g.sources:
            if node in index and find(index[node]) in closed:
                errors.append(
                    f"{comp.name} ({comp.cls}): feeds {node}, whose zone group has no "
                    f"boundary node, so the injected mass could only be stored by "
                    f"compressing the volumes, which the quasi-steady airflow "
                    f"(mass_storage=False, or massDynamics = SteadyState) does not model; "
                    f"not supported"
                )
        for comp, mab, mba, iA, iB in self._zonal_pairs:
            if find(iA) not in closed and find(iB) not in closed:
                continue
            if not (mab.shape == mba.shape and torch.equal(mab, mba)):
                errors.append(
                    f"{comp.name} ({comp.cls}): mAB_flow and mBA_flow are not balanced (not "
                    f"the same flow) and a zone group it joins has no boundary, so the net "
                    f"flow would accumulate there; not supported"
                )

        # The feedback network (module docstring, "Feedback control"); its sensors read the
        # zone temperatures through the closure built below.
        zone_closure: list[_ZoneStateClosure] = []
        fb = feedback.feedback_network(
            self.doc,
            g,
            zone_index={z: index[z] for z in g.zones},
            zone_temperature=lambda s, d: zone_closure[0].temperatures(s, d),
            pinned={nm for nm, z in zones.items() if z.pinned is not None},
            errors=errors,
        )

        _refuse(errors)
        if not laws:
            raise ModelicaImportError("modelica: the model has no flow element")
        air_boundary = list(g.boundaries) + references

        # Gauge reference (module docstring): the first boundary's pressure at t0.
        p_firsts = [bounds[b]["p"] for b in g.boundaries] + [
            attached_p[r] for r in references if r in attached_p
        ]
        if p_firsts:
            p_ref = float(p_firsts[0].reshape(-1)[0])
        elif references:
            p_ref = zones[references[0]].p_start
        else:
            p_ref = zones[g.zones[0]].p_start if g.zones else med.p_default

        air = KirchhoffLayer(
            net,
            "air",
            laws,
            boundary=air_boundary,
            quantity="pressure",
            unit="Pa",
            flow_unit="kg/s",
        )
        th_store = storage.thermo(med) if use_storage else None
        storage_air: list[int] = []
        if use_storage:
            interior = set(air.interior.tolist())
            storage_air = [index[z] for z in g.zones if z in storage_zones and index[z] in interior]
            if storage_air:
                vols = torch.tensor([zones[node_names[i]].V for i in storage_air], dtype=F64)
                # Backward Euler in `Model.step`; `run._Midpoint` writes its own BDF2
                # coefficients as drivers (`storage.ZoneStorage`).
                air = KirchhoffLayer(
                    net,
                    "air",
                    laws,
                    boundary=air_boundary,
                    storage=[storage.ZoneStorage(storage_air, vols, p_ref, th_store)],
                    scheme="backward_euler",
                    quantity="pressure",
                    unit="Pa",
                    flow_unit="kg/s",
                )
        # The head terms, added up once per pass by the zone-state closure after it has
        # written the drivers they read ("T", "X_w", FORWARD). The layers rebuilt below (the
        # step-start, t = StartTime and held layers) have this layer's edges in this order, so
        # they read the same "air.edge_head" (`_check_same_edges`).
        edge_heads = EdgeHeads(air, heads) if heads else None
        layers: dict = {"air": air}
        flow_kinds = tuple(k for k in air.kinds if k not in in_series) + tuple(series_kinds)
        for d in heads:
            if isinstance(d, _ColumnHead) and d.nodes_reverse is not None:
                d.edge = air.kind_slice(d.kind).start
        n_edges = sum(
            air.kind_slice(k).stop - air.kind_slice(k).start for k in dict.fromkeys(air.kinds)
        )

        pinned = [nm for nm, z in zones.items() if z.pinned is not None]
        th_boundary = list(g.boundaries) + pinned
        th_interior, _ = active_interior(net, flow_kinds, th_boundary)
        cp = med.specific_heat_cp(med.X_default[0] if med.has_moisture else 0.0)
        # Zone fluid masses at t = StartTime: `V k p0` of a storing zone (storage.py; p0 its
        # start pressure, or its attached boundary's), `V rho_start` otherwise.
        m0: dict[str, float] = {}
        for nm, z in zones.items():
            if nm in storage_zones:
                p0 = float(attached_p[nm].reshape(-1)[0]) if nm in attached_p else z.p_start
                k0 = th_store.k(_t(z.T_start), _t(z.X_w))
                m0[nm] = float(z.V * k0 * p0)
            else:
                m0[nm] = z.rho_start * z.V
        lam_T = (
            storage.thermal_dilution(
                th_store, med.T_default, med.X_default[0] if med.has_moisture else 0.0
            )
            if use_storage
            else None
        )
        if th_interior.numel():
            if use_storage:
                cap = torch.tensor(
                    [
                        m0[node_names[i]]
                        * float(
                            th_store.u_T(
                                _t(zones[node_names[i]].T_start), _t(zones[node_names[i]].X_w)
                            )
                        )
                        + zones[node_names[i]].csen
                        for i in th_interior.tolist()
                    ],
                    dtype=F64,
                )
            else:
                cap = torch.tensor(
                    [zones[node_names[i]].heat_capacity for i in th_interior.tolist()], dtype=F64
                )
            layers["thermal"] = TransportLayer(
                net,
                "thermal",
                capacity=cap,
                flow_kind=flow_kinds,
                boundary=th_boundary,
                carrier=float(cp),
                scheme="exact",
                quantity="temperature",
                unit="K",
                dilution=lam_T,
                source_unit="W",
                capacity_unit="J/K",
                flow_unit="kg/s",
            )
        sp_boundary = list(g.boundaries)
        sp_interior = None
        if K:
            sp_int, _ = active_interior(net, flow_kinds, sp_boundary)
            if sp_int.numel():
                sp_interior = sp_int
                cap = torch.tensor([m0[node_names[i]] for i in sp_int.tolist()], dtype=F64)
                # storage.py: a trace substance's amount is `m C` (dilution 1); MBL's water
                # balance integrates the fraction itself (dilution 0).
                sp_dilution = (
                    torch.tensor([0.0 if k == water else 1.0 for k in range(K)], dtype=F64)
                    if use_storage
                    else None
                )
                layers["species"] = TransportLayer(
                    net,
                    "species",
                    capacity=cap,
                    flow_kind=flow_kinds,
                    boundary=sp_boundary,
                    n_species=K,
                    scheme="exact",
                    quantity="mass_fraction",
                    unit="kg/kg",
                    dilution=sp_dilution,
                    source_unit="kg/s",
                    capacity_unit="kg",
                    flow_unit="kg/s",
                )

        # ---------------------------------------------------------- drivers
        const: dict[str, Tensor] = {}
        series: dict[str, Tensor] = {}

        def put(key: str, packed: tuple[Tensor, bool]) -> None:
            value, is_series = packed
            if is_series:
                series[key] = value
                const[key] = value[0]
            else:
                const[key] = value

        phi_b = [bounds[b]["p"] - p_ref for b in g.boundaries]
        phi_b += [
            attached_p[r] - p_ref if r in attached_p else _t(zones[r].p_start - p_ref)
            for r in references
        ]
        put("air.phi_boundary", _stack(phi_b, self.n_t))
        Tb = [bounds[b]["T"] for b in g.boundaries] + [_t(zones[z].pinned) for z in pinned]
        put("thermal.x_boundary", _stack(Tb, self.n_t))
        if "species" in layers:
            rows = [
                [bounds[b]["X_w"] if k == water else bounds[b]["C"][k] for k in range(K)]
                for b in g.boundaries
            ]
            put("species.x_boundary", _stack_nested(rows, K, self.n_t))
        rates = (
            self.boundary_rates(list(g.boundaries)) if len(bounds) == len(g.boundaries) else None
        )
        if rates is not None:
            zero = torch.zeros(self.n_t, dtype=F64)
            for i, side in enumerate(("left", "right")):
                put(
                    boundary_rate_key("thermal.x_boundary", side),
                    _stack(
                        [rates[b]["T"][i] for b in g.boundaries] + [zero for _ in pinned], self.n_t
                    ),
                )
                if "species" in layers:
                    rows = [
                        [
                            rates[b]["X_w"][i] if k == water else rates[b]["C"][k][i]
                            for k in range(K)
                        ]
                        for b in g.boundaries
                    ]
                    put(
                        boundary_rate_key("species.x_boundary", side),
                        _stack_nested(rows, K, self.n_t),
                    )
        for key, value in self._inputs.items():
            put(key, (value, bool(value.ndim)))
        if fb is not None and fb.inputs:
            # The open-loop signals feeding the feedback network: point values, like a
            # boundary value.
            put(
                feedback.INPUT_KEY,
                _stack([self.sig.point(lambda v: v, target) for target in fb.inputs], self.n_t),
            )
        X_const = med.X_default[0] if med.has_moisture else 0.0
        if water is None:
            const["X_w"] = torch.full((n,), X_const, dtype=F64)
        actual_heads = tuple(
            d for d in heads if isinstance(d, _ColumnHead) and d.nodes_reverse is not None
        )
        if actual_heads:
            # Rewritten by the closure from the solved flows (module docstring, "Flow
            # elements in series").
            const[FORWARD] = torch.ones(n_edges, dtype=F64)

        s_air, s_th, s_sp, s_air_point, s_out = sources
        air_idx = set(air.interior.tolist())
        vals = [s_air[i] if i in air_idx else _t(0.0) for i in range(n)]
        if any(bool((v != 0).any()) for v in vals):
            put("air.sources", _stack(vals, self.n_t))
            # The same sources' point values at the grid times (`_Signals.point`): the
            # storage rate `run._Midpoint` forms at a step's end balances these.
            put(
                "air.sources_point",
                _stack([s_air_point[i] if i in air_idx else _t(0.0) for i in range(n)], self.n_t),
            )
        if any(bool((v != 0).any()) for v in s_out):
            put(EXTRACTION, _stack(s_out, self.n_t))
        if "thermal" in layers:
            th_idx = set(layers["thermal"].interior_idx.tolist())
            vals = [s_th[i] if i in th_idx else _t(0.0) for i in range(n)]
            if any(bool((v != 0).any()) for v in vals):
                put("thermal.sources", _stack(vals, self.n_t))
        if "species" in layers:
            sp_idx = set(layers["species"].interior_idx.tolist())
            rows = [[s_sp[i][k] if i in sp_idx else _t(0.0) for k in range(K)] for i in range(n)]
            if any(bool((v != 0).any()) for r in rows for v in r):
                put("species.sources", _stack_nested(rows, K, self.n_t))

        attached_store = [(z, b) for z, b in g.attached if z in storage_zones]
        if attached_store:
            # storage.StorageClosure: the state of a boundary wired straight to a storing
            # zone, carried by the air that zone draws from it.
            vals = [_t(0.0)] * n
            rows = [[_t(0.0)] * K for _ in range(n)]
            for z, bcomp in attached_store:
                b = self.boundary(bcomp)
                vals[index[z]] = b["T"]
                rows[index[z]] = [b["X_w"] if k == water else b["C"][k] for k in range(K)]
            put("storage.T_attached", _stack(vals, self.n_t))
            if K:
                put("storage.x_attached", _stack_nested(rows, K, self.n_t))

        drivers: Drivers = dict(const)
        for key, value in series.items():
            drivers[f"series:{key}"] = value
        drivers["series:time"] = self.times.clone()
        # The grid's signal events (`grid_events`), where `run.simulate` restarts its steps.
        drivers["series:jumps"], drivers["series:kinks"] = grid_events(self.doc, self.times)
        # The base grid (`driver_grid` at one substep), whose steps `run.simulate` splits
        # alike at every substep count.
        drivers["series:base"] = driver_grid(self.doc, 1)

        # ---------------------------------------------------------- closure + model
        T0 = torch.tensor(
            [zones[nm].T_start if nm in zones else med.T_default for nm in node_names], dtype=F64
        )
        phi0 = torch.tensor(
            [zones[nm].p_start - p_ref if nm in zones else 0.0 for nm in node_names], dtype=F64
        )
        X0 = torch.tensor(
            [zones[nm].X_w if nm in zones else X_const for nm in node_names], dtype=F64
        )
        closure = _ZoneStateClosure(
            medium=med,
            p_ref=p_ref,
            T0=T0,
            phi0=phi0,
            X0=X0,
            air_interior=air.interior,
            air_bound=air.bound,
            th_interior=layers["thermal"].interior_idx if "thermal" in layers else None,
            th_bound=net.boundary_index(th_boundary),
            sp_interior=sp_interior,
            sp_bound=net.boundary_index(sp_boundary) if sp_interior is not None else None,
            water=water,
            n_species=K,
            # With storage, StorageClosure writes MBL's exact moist-air heat carrier itself.
            heat_edges=self._heat_edges(air, net)
            if (
                water is not None
                and "thermal" in layers
                and not use_storage
                and med.specific_heat_cp(1.0) != med.specific_heat_cp(0.0)
            )
            else None,
            series=self._series(
                g,
                air,
                index,
                flow_kinds,
                series_kinds,
                [nm for nm in ("thermal", "species") if nm in layers],
            ),
            forward_edges=n_edges if actual_heads else None,
            heads=actual_heads,
            jump_edges=self._jump_edges(actual_heads, g, air),
            edge_heads=edge_heads,
            state0_layer=self._state0_layer(net, laws, heads, air_boundary, storage_air, air)
            if actual_heads and use_storage
            else None,
        )
        zone_closure.append(closure)
        closures: list = [closure]
        store = None
        if use_storage:
            if not ("thermal" in layers or "species" in layers):
                raise ModelicaImportError(
                    "modelica: volume mass storage needs a thermal or species layer to "
                    "iterate the step with (every zone is pinned and no species is carried); "
                    "read the model with mass_storage=False"
                )
            store = self._storage_closure(
                closure,
                th_store,
                p_ref,
                zones,
                node_names,
                index,
                storage_zones,
                storage_air,
                air,
                air_boundary,
                laws,
                heads,
                layers,
                sp_interior,
                sp_dilution if "species" in layers else None,
                m0,
                net,
                lam_T,
            )
            closures.append(store)
        if fb is not None:
            # Always, so that `simulate` records every block named in `names.controls`
            # (with no heat flow the closure writes nothing).
            closures.append(
                feedback.FeedbackHeat(
                    fb,
                    zone_index=index,
                    zone_temperature=closure.temperatures,
                    layer=layers.get("thermal"),
                )
            )
        tol = {}
        if "thermal" in layers:
            tol["thermal"] = THERMAL_ITERATE_TOL
        if "species" in layers:
            tol["species"] = SPECIES_ITERATE_TOL
        if tol:
            # storage.py, "Coupling": with volume mass storage the passes are successive
            # substitution (no relaxation), which the coupling gain there makes contract.
            model = Model(
                net,
                layers,
                closures=closures,
                coupling="iterate",
                iterate_tol=tol,
                iterate_max=ITERATE_MAX,
                iterate_relaxation=1.0 if use_storage else 0.5,
            )
        else:
            model = Model(net, layers, closures=closures)

        # ---------------------------------------------------------- initial state
        phi_init = phi0.clone()
        phi_init[air.bound] = const["air.phi_boundary"]
        state: State = {"air.phi": phi_init}
        if "thermal" in layers:
            state["thermal.x"] = T0[layers["thermal"].interior_idx].clone()
        if "species" in layers:
            rows = []
            for i in layers["species"].interior_idx.tolist():
                z = zones[node_names[i]]
                row = [z.C[k] if k < len(z.C) else 0.0 for k in range(len(self.species_names))]
                if water is not None:
                    row.append(z.X_w)
                rows.append(row)
            state["species.x"] = torch.tensor(rows, dtype=F64).reshape(-1, K)
        if store is not None:
            # Volume mass storage: every zone starts at p_start and stores what the airflow
            # does not balance (storage.py), so neither quasi-steady emulation below applies.
            state["air.storage"] = store.carried(p_ref + phi_init, T0, X0)
            if "thermal" in layers:
                state["thermal.capacity"] = layers["thermal"].capacity.clone()
            if "species" in layers:
                state["species.capacity"] = layers["species"].capacity.clone()
        else:
            n_b = len(g.boundaries)
            closed_groups = {
                n_b + j: [z for z in zones if find(index[z]) == find(index[r])]
                for j, r in enumerate(references)
                if r not in attached_p
            }
            self._closed_group_levels(
                closed_groups, zones, index, air, closure, state, const, drivers, med
            )
            self._equilibrium_capacities(zones, node_names, layers, air, closure, state, const, med)
        if g.series:
            # The closure reads the flows of the state it is given (module docstring, "Flow
            # elements in series"): seeded with the airflow at the initial state (with
            # storage, every storing zone at its start pressure), solved twice so that an
            # `actual` column's density follows the flow's direction (`run` checks that it
            # settles).
            layer = air if store is None else store.init_layer
            for _ in range(2):
                drv = dict(const)
                drv.update(closure(state, drv))
                phi_b = (
                    drv["air.phi_boundary"] if store is None else state["air.phi"][..., layer.bound]
                )
                with torch.no_grad():
                    _, state["air.q"] = layer.solve(
                        phi_b,
                        drv,
                        drv.get("air.sources"),
                        phi0=None,
                        atol=1e-13,
                        rtol=1e-12,
                        differentiable=False,
                    )

        # ---------------------------------------------------------- names
        edges: dict[str, tuple[tuple[int, int], ...]] = {}
        for name, entries in edge_dirs.items():
            edges[name] = tuple((air.kind_slice(k).start + j, s) for k, j, s in entries)
        for key, (k, j, s) in extra_ports.items():
            edges[key] = ((air.kind_slice(k).start + j, s),)
        for sensor in g.sensors:
            entries = self._port_flow(sensor.port, edges)
            if entries is not None:
                edges[sensor.component.name] = tuple((c, sensor.sign * s) for c, s in entries)
        path = expand.modelica_path
        names = ModelicaNames(
            edges=edges,
            nodes={path(n): i for n, i in index.items()},
            kinds=kinds,
            times=self.out_times.clone(),
            air_references=tuple(path(z) for z in references),
            attached={b.name: path(z) for z, b in g.attached},
            p_ref=p_ref,
            storage=tuple(path(z) for z in g.zones if z in storage_zones),
            weather=self.weather.columns(_rows(self.times, self.out_times)),
            controls=dict(fb.blocks) if fb is not None else {},
            junctions=tuple(path(j) for j in g.junctions),
        )
        return model, state, drivers, names

    def _storage_closure(
        self,
        mbl,
        th,
        p_ref,
        zones,
        node_names,
        index,
        storage_zones,
        storage_air,
        air,
        air_boundary,
        laws,
        heads,
        layers,
        sp_interior,
        sp_dilution,
        m0,
        net,
        lam_T,
    ) -> storage.StorageClosure:
        is_zone = [nm in zones for nm in node_names]
        V = torch.tensor(
            [zones[nm].V if z else 0.0 for nm, z in zip(node_names, is_zone, strict=True)],
            dtype=F64,
        )
        stores = torch.tensor([nm in storage_zones for nm in node_names], dtype=torch.bool)
        m_fixed = torch.tensor(
            [
                m0[nm] if z and nm not in storage_zones else 0.0
                for nm, z in zip(node_names, is_zone, strict=True)
            ],
            dtype=F64,
        )
        csen = torch.tensor(
            [zones[nm].csen if z else 0.0 for nm, z in zip(node_names, is_zone, strict=True)],
            dtype=F64,
        )
        attached = [index[z] for z, _ in self.graph.attached if z in storage_zones]
        # storage.py, "Initial state": a zone held at p_start at t = StartTime unless its
        # initial equation is der(p) = 0.
        free = [
            i
            for i in storage_air
            if zones[node_names[i]].mass_dynamics == "SteadyStateInitial"
            and zones[node_names[i]].initialize_p
        ]
        init_layer = None
        # A junction between elements in series holds no mass: its pressure is solved at
        # t = StartTime too.
        if free or self.graph.junctions:
            fixed = [node_names[i] for i in storage_air if i not in free]
            held = list(air_boundary) + fixed
            init_layer = KirchhoffLayer(
                net,
                "air",
                _hold_movers(net, laws, held),
                boundary=held,
                quantity="pressure",
                unit="Pa",
                flow_unit="kg/s",
            )
            _check_same_edges(init_layer, air, "the t = StartTime layer")
        return storage.StorageClosure(
            mbl=mbl,
            th=th,
            p_ref=p_ref,
            volumes=V,
            storage=stores,
            m_fixed=m_fixed,
            air_nodes=torch.tensor(storage_air, dtype=torch.long),
            attached=torch.tensor(attached, dtype=torch.long),
            air_src=air._src,
            air_tgt=air._tgt,
            csen=csen,
            th_interior=layers["thermal"].interior_idx if "thermal" in layers else None,
            sp_interior=sp_interior,
            sp_dilution=sp_dilution,
            lam_T=lam_T,
            water=mbl.water,
            init_layer=init_layer,
        )

    @staticmethod
    def _closed_group_levels(
        groups, zones, index, air, closure, state, const, drivers, med
    ) -> None:
        """Set each closed zone group's pressure level by its mass (module docstring,
        "Closed zone groups"): the reference zone's pressure is shifted so that the group's
        air mass at the initial quasi-steady pressures, `sum V rho(p, T_start, X_start)`,
        equals its start mass `sum V rho(p_start, T_start, X_start)`, as MBL's mass storage
        conserves it while the volumes relax. The flows depend on pressure differences only;
        the level decides which zones' pressures move from `p_start` (`Examples/
        NaturalVentilation.mo`: the 1e10 m3 `volOut` stays at `p_start`, the room moves)."""
        if not groups:
            return
        pb = const["air.phi_boundary"]
        series = drivers.get("series:air.phi_boundary")
        for _ in range(4):
            drv = dict(const)
            drv.update(closure(state, drv))
            with torch.no_grad():
                phi, _ = air.solve(
                    drv["air.phi_boundary"],
                    drv,
                    drv.get("air.sources"),
                    phi0=None,
                    atol=1e-13,
                    rtol=1e-12,
                    differentiable=False,
                )
            p = closure.pressures({"air.phi": phi}, drv)
            worst = 0.0
            for col, members in groups.items():
                f = dm = 0.0
                for z in members:
                    zn, i = zones[z], index[z]
                    rho = float(med.density(p[i], zn.T_start, zn.X_w))
                    f += zn.V * (rho - zn.rho_start)
                    dm += zn.V * (float(med.density(p[i] + 1.0, zn.T_start, zn.X_w)) - rho)
                delta = -f / dm
                worst = max(worst, abs(delta))
                if series is not None:
                    series[:, col] = series[:, col] + delta
                if series is None or pb.data_ptr() != series[0].data_ptr():
                    pb[col] = pb[col] + delta
            state["air.phi"][air.bound] = pb
            if worst < 1e-9:
                return

    @staticmethod
    def _equilibrium_capacities(zones, node_names, layers, air, closure, state, const, med) -> None:
        """Hold each zone's mass at its value at the INITIAL QUASI-STEADY pressure (module
        docstring, "Capacities"): the airflow is solved once at the start state and the
        transport layers' capacities are re-evaluated at those pressures."""
        if not any(k in layers for k in ("thermal", "species")):
            return
        if all(z.steady_mass for z in zones.values()):
            return
        drv = dict(const)
        drv.update(closure(state, drv))
        with torch.no_grad():
            phi, _ = air.solve(
                drv["air.phi_boundary"],
                drv,
                drv.get("air.sources"),
                phi0=None,
                atol=1e-13,
                rtol=1e-12,
                differentiable=False,
            )
        p = closure.pressures({"air.phi": phi}, drv)
        cp = med.specific_heat_cp(med.X_default[0] if med.has_moisture else 0.0)

        def mass(i: int) -> float:
            z = zones[node_names[i]]
            rho = z.rho_start if z.steady_mass else float(med.density(p[i], z.T_start, z.X_w))
            return rho * z.V

        if "thermal" in layers:
            idx = layers["thermal"].interior_idx.tolist()
            layers["thermal"].capacity = torch.tensor(
                [mass(i) * cp + zones[node_names[i]].csen for i in idx], dtype=F64
            )
        if "species" in layers:
            idx = layers["species"].interior_idx.tolist()
            layers["species"].capacity = torch.tensor([mass(i) for i in idx], dtype=F64)

    @staticmethod
    def _series(
        g: ComponentGraph,
        air: KirchhoffLayer,
        index: dict[str, int],
        flow_kinds: tuple[str, ...],
        series_kinds: dict[str, str],
        layers: list[str],
    ) -> _Series | None:
        """The closure's view of the elements in series (`_Series`), or None without."""
        if not g.series:
            return None
        cols: list[int] = []
        for k in flow_kinds:
            sl = air.kind_slice(series_kinds.get(k, k))
            cols.extend(range(sl.start, sl.stop) if k not in series_kinds else [sl.start])
        junctions, col, src, tgt = [], [], [], []
        for chain in g.series:
            first = min(p.element.name for p in chain.paths)
            for j in chain.junctions:
                junctions.append(index[j])
                col.append(air.kind_slice(f"airpath:{first}").start)
                src.append(index[chain.src])
                tgt.append(index[chain.tgt])

        def long(v: list[int]) -> Tensor:
            return torch.tensor(v, dtype=torch.long)

        return _Series(
            flow_cols=long(cols),
            layers=tuple(layers),
            junctions=long(junctions),
            col=long(col),
            src=long(src),
            tgt=long(tgt),
        )

    @staticmethod
    def _jump_edges(heads, g: ComponentGraph, air: KirchhoffLayer) -> tuple[int, ...]:
        """The `"air.q"` columns of the heads' paths and of the elements in series with them."""
        kinds = {h.kind for h in heads}
        for chain in g.series:
            members = {f"airpath:{p.element.name}" for p in chain.paths}
            if members & kinds:
                kinds |= members
        return tuple(sorted(air.kind_slice(k).start for k in kinds))

    @staticmethod
    def _state0_layer(net, laws, heads, air_boundary, storage_air, air) -> KirchhoffLayer | None:
        """The air layer with every storing zone a boundary: its interior is the pressures that
        are algebraic at a step's start (junctions, zones without storage), or None."""
        if not set(air.interior.tolist()) - set(storage_air):
            return None
        fixed = list(air_boundary) + [net.nodes[i] for i in storage_air]
        layer = KirchhoffLayer(
            net,
            "air",
            _hold_movers(net, laws, fixed),
            boundary=fixed,
            quantity="pressure",
            unit="Pa",
            flow_unit="kg/s",
        )
        _check_same_edges(layer, air, "the step-start layer")
        return layer

    @staticmethod
    def _heat_edges(air: KirchhoffLayer, net: Network) -> tuple[Tensor, Tensor]:
        """`(src, tgt)` node positions of every air-layer edge, in `"air.q"` column order."""
        src = torch.empty(
            sum(air.kind_slice(k).stop - air.kind_slice(k).start for k in dict.fromkeys(air.kinds)),
            dtype=torch.long,
        )
        tgt = torch.empty_like(src)
        for k in dict.fromkeys(air.kinds):
            sl = air.kind_slice(k)
            src[sl], tgt[sl] = net.endpoints(k)
        return src, tgt

    # ------------------------------------------------------------- edges
    def _port_flow(self, ref: str | None, edges) -> tuple[tuple[int, int], ...] | None:
        """`m_flow` INTO port `ref` (`"<instance>.<port>"`) as `(column, sign)` entries of
        `"air.q"`, or `None` when it is not a signed sum of edge flows."""
        if ref is None:
            return None
        inst, port = ref.split(".", 1)

        def neg(entries):
            return tuple((c, -s) for c, s in entries)

        if port in ("port_a", "port_b") and inst in edges and inst not in self._columns:
            return edges[inst] if port == "port_a" else neg(edges[inst])
        if inst in self._columns:  # a column on the path of element `owner`
            owner, sign = self._columns[inst]
            if owner not in edges:
                return None
            # sign +1: the column's port_a faces the path's src, so the path flow enters it.
            into_a = edges[owner] if sign > 0 else neg(edges[owner])
            return into_a if port == "port_a" else neg(into_a)
        a1, a2 = f"{inst}.port_a1", f"{inst}.port_a2"
        if a1 in edges and a2 in edges:  # DoorOpen/DoorOperable and zonal flows
            # PartialFourPortInterface: port_b1.m_flow = -port_a1.m_flow, likewise 2.
            return {
                "port_a1": edges[a1],
                "port_b1": neg(edges[a1]),
                "port_a2": edges[a2],
                "port_b2": neg(edges[a2]),
            }.get(port)
        return None

    def _path(
        self, path: FlowPath, net, index, laws, heads, kinds, edge_dirs, pressure_edges
    ) -> None:
        comp = path.element
        kind = f"airpath:{comp.name}"
        if comp.cls in schema.MOVERS:
            el = _mover(comp, kind, self.sig, self._inputs, self.errors)
        else:
            el = _one_way(comp, kind, self.med, self.errors)
        coeff, nodes, nodes_reverse = [], [], []
        # The stream arriving from each side: across a junction, the run's end there.
        src, tgt = self._ends.get(comp.name, (path.src, path.tgt))
        for col, sign in path.columns:
            h = float(col.parameters.get("h", 3.0))  # MediumColumn.mo:10
            sel = _short(col.parameters.get("densitySelection"), "")
            # sign = +1: the column's port_a (top) faces the path's src side.
            top, bottom = (src, tgt) if sign > 0 else (tgt, src)
            if sel == "fromTop":
                node = node_reverse = top
            elif sel == "fromBottom":
                node = node_reverse = bottom
            elif sel == "actual":
                # The stream entering the column: the upwind end (module docstring, "Flow
                # elements in series").
                node, node_reverse = src, tgt
            else:
                self.errors.append(
                    f"{col.name} ({col.cls}): densitySelection = {sel or 'unset'} is not "
                    f"supported (fromTop, fromBottom and actual are)"
                )
                continue
            coeff.append(sign * h * G_N)
            nodes.append(index[node])
            nodes_reverse.append(index[node_reverse])
            self._columns[col.name] = (comp.name, sign)
        if el is None:
            return
        net.add_edge(path.src, path.tgt, kind=kind)
        laws.append(el)
        if coeff:
            reverse = (
                None if nodes_reverse == nodes else torch.tensor(nodes_reverse, dtype=torch.long)
            )
            heads.append(
                _ColumnHead(kind, _t(coeff), torch.tensor(nodes, dtype=torch.long), reverse)
            )
        kinds[comp.name] = (kind,)
        edge_dirs[comp.name] = [(kind, 0, 1)]
        pressure_edges.append((index[path.src], index[path.tgt]))

    def _door(
        self,
        door: TwoWayEdge,
        net,
        index,
        laws,
        heads,
        kinds,
        edge_dirs,
        extra_ports,
        pressure_edges,
    ) -> None:
        comp, med = door.component, self.med
        cls = comp.cls.rsplit(".", 1)[-1]
        p = comp.parameters
        iA, iB = index[door.side_a], index[door.side_b]
        common = dict(
            wOpe=p.get("wOpe", 0.9),
            hOpe=p.get("hOpe", 2.1),
            dp_turbulent=float(p.get("dp_turbulent", 0.01)),
        )
        if cls in ("DoorOpen", "DoorOperable"):
            kab, kba = f"door_ab:{comp.name}", f"door_ba:{comp.name}"
            if cls == "DoorOpen":
                law = dict(common, CD=p.get("CD", 0.65), m=p.get("m", 0.5))
                ctor = OpenDoor
            else:
                LClo = _param(comp, "LClo", self.errors, required=True)
                y = self.sig.require(comp, "y")
                if LClo is None or y is None:
                    return
                self._inputs[f"{comp.name}.y"] = y
                law = dict(
                    common,
                    LClo=LClo,
                    CDOpe=p.get("CDOpe", 0.65),
                    mOpe=p.get("mOpe", 0.5),
                    mClo=p.get("mClo", 0.65),
                    dpCloRat=p.get("dpCloRat", 4.0),
                    CDCloRat=p.get("CDCloRat", 1.0),
                    y_key=f"{comp.name}.y",
                )
                ctor = OperableDoor
            try:
                built = [
                    ctor(direction=direction, src=[iA], tgt=[iB], medium=med, kind=kind, **law)
                    for kind, direction in ((kab, "ab"), (kba, "ba"))
                ]
            except ValueError as exc:
                self.errors.append(f"{comp.name} ({comp.cls}): {exc}")
                return
            for kind, el in zip((kab, kba), built, strict=True):
                net.add_edge(door.side_a, door.side_b, kind=kind)
                laws.append(el)
            kinds[comp.name] = (kab, kba)
            edge_dirs[comp.name] = [(kab, 0, 1), (kba, 0, 1)]
            extra_ports[f"{comp.name}.port_a1"] = (kab, 0, 1)
            extra_ports[f"{comp.name}.port_a2"] = (kba, 0, -1)
        else:
            kind = f"door_c:{comp.name}"  # the compartment law's own kind (no edges)
            geo = dict(
                nCom=int(p.get("nCom", 10)),
                wOpe=float(common["wOpe"]),
                hOpe=float(common["hOpe"]),
                hA=float(p.get("hA", 2.7 / 2)),
                hB=float(p.get("hB", 2.7 / 2)),
                dp_turbulent=common["dp_turbulent"],
                vZer=float(p.get("vZer", 0.001)),
            )
            try:
                if cls == "DoorDiscretizedOpen":
                    el, head = discretized_door(
                        src=iA, tgt=iB, medium=med, kind=kind, CD=p.get("CD", 0.65), **geo
                    )
                else:
                    LClo = _param(comp, "LClo", self.errors, required=True)
                    y = self.sig.require(comp, "y")
                    if LClo is None or y is None:
                        return
                    self._inputs[f"{comp.name}.y"] = y
                    el, head = discretized_operable_door(
                        src=iA,
                        tgt=iB,
                        medium=med,
                        kind=kind,
                        y_key=f"{comp.name}.y",
                        LClo=float(LClo),
                        CDOpe=p.get("CDOpe", 0.65),
                        CDClo=p.get("CDClo", 0.65),
                        CDCloRat=p.get("CDCloRat", 1.0),
                        dpCloRat=p.get("dpCloRat", 4.0),
                        mOpe=p.get("mOpe", 0.5),
                        mClo=p.get("mClo", 0.65),
                        **geo,
                    )
            except ValueError as exc:
                self.errors.append(f"{comp.name} ({comp.cls}): {exc}")
                return
            # The door's two port streams as two edges (`DoorPortStream`: MBL carries
            # the door's enthalpy, moisture and trace substances on them, each upwinded on
            # its own sign), the compartment law and heads inside.
            kab, kba = f"door_ab:{comp.name}", f"door_ba:{comp.name}"
            for k, direction in ((kab, "ab"), (kba, "ba")):
                net.add_edge(door.side_a, door.side_b, kind=k)
                laws.append(DoorPortStream(el, head, direction, k))
            kinds[comp.name] = (kab, kba)
            edge_dirs[comp.name] = [(kab, 0, 1), (kba, 0, 1)]
            extra_ports[f"{comp.name}.port_a1"] = (kab, 0, 1)
            extra_ports[f"{comp.name}.port_a2"] = (kba, 0, -1)
        pressure_edges.append((iA, iB))

    def _zonal(self, zf: TwoWayEdge, net, index, laws, kinds, edge_dirs, extra_ports) -> None:
        comp, med = zf.component, self.med
        cls = comp.cls.rsplit(".", 1)[-1]
        iA, iB = index[zf.side_a], index[zf.side_b]
        kab, kba = f"zonal_ab:{comp.name}", f"zonal_ba:{comp.name}"
        if cls == "ZonalFlow_ACS":
            V = _param(comp, "V", self.errors, required=True)
            acs = self.sig.require(comp, "ACS")
            if V is None or acs is None:
                return
            self._inputs[f"{comp.name}.ACS"] = acs
            # ZonalFlow_ACS.mo:4: useDefaultProperties = false by default.
            use_default = bool(comp.parameters.get("useDefaultProperties", False))
            specs = [(kab, "ab", f"{comp.name}.ACS"), (kba, "ba", f"{comp.name}.ACS")]
        else:
            mab = self.sig.require(comp, "mAB_flow")
            mba = self.sig.require(comp, "mBA_flow")
            if mab is None or mba is None:
                return
            self._inputs[f"{comp.name}.mAB_flow"] = mab
            self._inputs[f"{comp.name}.mBA_flow"] = mba
            self._zonal_pairs.append((comp, mab, mba, iA, iB))
            V, use_default = None, True
            specs = [(kab, "ab", f"{comp.name}.mAB_flow"), (kba, "ba", f"{comp.name}.mBA_flow")]
        for kind, direction, key in specs:
            net.add_edge(zf.side_a, zf.side_b, kind=kind)
            laws.append(
                _ZonalFlowEdge(
                    kind=kind,
                    direction=direction,
                    src=iA,
                    tgt=iB,
                    medium=med,
                    key=key,
                    V=V,
                    use_default=use_default,
                )
            )
        kinds[comp.name] = (kab, kba)
        edge_dirs[comp.name] = [(kab, 0, 1), (kba, 0, 1)]
        extra_ports[f"{comp.name}.port_a1"] = (kab, 0, 1)
        extra_ports[f"{comp.name}.port_a2"] = (kba, 0, -1)

    # ------------------------------------------------------------- sources
    def _sources(self, zones, index, water, K):
        med, n = self.med, len(index)
        zero = _t(0.0)
        s_air = [zero] * n
        s_air_point = [zero] * n
        s_th = [zero] * n
        s_sp = [[zero] * K for _ in range(n)]
        s_out = [zero] * n  # air drawn out of each zone (`EXTRACTION`)
        cp = med.specific_heat_cp(med.X_default[0] if med.has_moisture else 0.0)
        for comp, node in self.graph.sources:
            p = comp.parameters
            cls = comp.cls.rsplit(".", 1)[-1]
            if node not in zones:
                self.errors.append(
                    f"{comp.name} ({comp.cls}): attached to boundary {node}; a "
                    f"source must feed a volume"
                )
                continue
            if p.get("use_m_flow_in"):
                m = self.sig.require(comp, "m_flow_in")
                m_term = f"{comp.name}.m_flow_in"
            else:
                m = _t(float(p.get("m_flow", 0.0)))
                m_term = float(m)
            if m is None:
                continue
            if cls == "TraceSubstancesFlowSource" and bool((m < 0).any()):
                self.errors.append(
                    f"{comp.name} ({comp.cls}): a negative (extracting) mass flow is not supported"
                )
                continue
            if cls == "TraceSubstancesFlowSource":
                T_in = T_term = float(med.T_default)  # h_default
                X_in = med.X_default[0] if med.has_moisture else 0.0
                # TraceSubstancesFlowSource.mo:31-37: isEqual(..., caseSensitive=false);
                # :49: assert(sum(C_in_internal) > 1E-4) -- the substance must exist.
                name = str(p.get("substanceName", "CO2"))
                C_in = [1.0 if s.lower() == name.lower() else 0.0 for s in self.species_names]
                if not any(c > 0.0 for c in C_in):
                    self.errors.append(
                        f"{comp.name} ({comp.cls}): trace substance {name!r} is not among the "
                        f"medium's extraPropertiesNames {self.species_names}"
                    )
                    continue
            else:  # MassFlowSource_T
                bad = [k for k in ("use_X_in", "use_Xi_in") if p.get(k)]
                if bad:
                    self.errors.append(
                        f"{comp.name} ({comp.cls}): composition inputs ({', '.join(bad)}) are "
                        f"not supported"
                    )
                    continue
                T_in = (
                    self.sig.require(comp, "T_in")
                    if p.get("use_T_in")
                    else _t(float(p.get("T", med.T_default)))
                )
                T_term = f"{comp.name}.T_in" if p.get("use_T_in") else float(T_in)
                X = p.get("X", list(med.X_default))
                X_in = float(X[0]) if med.has_moisture and X else 0.0
                C_par = p.get("C", [0.0] * len(self.species_names))
                C_in = []
                for k in range(len(self.species_names)):
                    if p.get("use_C_in"):
                        c = self.sig.require(comp, f"C_in[{k + 1}]")
                        C_in.append(None if c is None else f"{comp.name}.C_in[{k + 1}]")
                    else:
                        C_in.append(float(C_par[k]) if k < len(C_par) else 0.0)
                if T_in is None or any(c is None for c in C_in):
                    continue
            # Step means, not point values (`_Signals.mean`): the amount injected over each
            # step is exact whatever the signal does inside it. The injected part carries the
            # source's state, the drawn part the zone's (module docstring, "Sources").
            mean = self.sig.mean
            i = index[node]
            s_air[i] = s_air[i] + mean(lambda m: m, m_term)
            s_air_point[i] = s_air_point[i] + self.sig.point(lambda m: m, m_term)
            s_th[i] = s_th[i] + mean(lambda m, T: cp * _injected(m) * T, m_term, T_term)
            for k, c in enumerate(C_in):
                s_sp[i][k] = s_sp[i][k] + mean(lambda m, c: _injected(m) * c, m_term, c)
            if water is not None:
                s_sp[i][water] = s_sp[i][water] + mean(lambda m, x=X_in: _injected(m) * x, m_term)
            s_out[i] = s_out[i] + mean(lambda m: _t(m).clamp(max=0.0), m_term)
        for comp, node in self.graph.heat_sources:
            alpha = float(comp.parameters.get("alpha", 0.0))  # PrescribedHeatFlow.mo:5
            if alpha != 0.0:
                self.errors.append(
                    f"{comp.name} ({comp.cls}): alpha = {alpha!r} (a "
                    f"temperature-dependent heat flow) is not supported"
                )
                continue
            driver = self.sig.by_target.get(f"{comp.name}.Q_flow")
            if driver is not None and driver.name in self.sig.closed:
                continue  # in the zone's heat balance through the feedback network
            Q = self.sig.require(comp, "Q_flow")
            if Q is None or node not in zones:
                continue
            i = index[node]
            s_th[i] = s_th[i] + self.sig.mean(lambda q: q, f"{comp.name}.Q_flow")
        return s_air, s_th, s_sp, s_air_point, s_out


def build(
    graph: ComponentGraph,
    doc: ModelicaDoc,
    *,
    substeps: int = 1,
    mass_storage: bool | None = None,
) -> tuple[Model, State, Drivers, ModelicaNames]:
    """Assemble the noodl `Model`, initial `State`, `Drivers` and `ModelicaNames`.

    `mass_storage` (module docstring, "Volume mass storage"): `None` (the default) models
    the compressible mass storage of every volume whose `massDynamics` is not
    `SteadyState`, as MBL does; `False` is the quasi-steady airflow throughout; `True`
    also refuses a model in which no volume stores mass.

    Drivers that a signal makes time-varying are stored twice: at their first-time value
    under their own key (so `model.step(state, drivers, dt)` runs as is), and as the full
    series over the driver grid (`driver_grid(doc, substeps)`: the output grid
    `names.times`, each interval split into `substeps` steps, plus the signals' event
    times) under `"series:<key>"` (plus `"series:time"`, the grid itself), which
    `run.simulate`/`run.step_drivers` slice per step. See the module docstring for the
    conversion rules and `ModelicaNames` for the name mapping.
    """
    return _Builder(graph, doc, substeps, mass_storage).build()


def weather_columns(doc: ModelicaDoc, times) -> dict[str, Tensor]:
    """The weather the document's Outside boundaries read and their wind pressure at `times`
    (s), keyed like MBL's result variables: `"<reader>.weaBus.<output>"` (`TDryBul` K, `pAtm`
    Pa, `relHum` 1, `winSpe` m/s, `winDir` rad) and `"<boundary>.pWin"` (Pa) for an
    `Outside_Cp`, `Outside_CpLowRise` or `Outside_CpData`. Needs no flow element (MBL's
    `Fluid.Sources` examples have none, and `read_modelica` refuses them). Raises
    `ModelicaImportError` naming every instance it cannot evaluate, and every signal driving
    an input of a reader or an Outside boundary that is not read (as `read_modelica` does)."""
    doc = expand.expand(doc)
    g = build_graph(doc)
    times = torch.as_tensor(times, dtype=F64)
    errors: list[str] = []
    try:
        med = medium(str(doc.medium.get("class")))
    except KeyError as exc:
        raise ModelicaImportError(f"modelica: {exc.args[0]}") from None
    w = _Weather(
        doc, dict(g.weather), _Signals(doc, times, _component_kinds(doc), errors), med, errors
    )
    for name in (*g.boundaries, *(b.name for _, b in g.attached)):
        if w.by_name[name].cls in schema.OUTSIDE_FAMILY:
            w.outside_air(w.by_name[name])
    w.evaluate_readers()
    w.sig.check_unused(
        {
            *(r.name for r in w.readers),
            *(c.name for c in doc.components if c.cls in schema.OUTSIDE_FAMILY),
        }
    )
    _refuse(errors)
    return w.columns(torch.arange(times.numel()))
