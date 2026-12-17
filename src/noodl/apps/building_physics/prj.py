"""CONTAM 3.4 project (.prj) reader -- the documented subset of TN 1887r1 Appendix A.

What is read: run control (ambient conditions, g, the steady simulation's day and time, the
transient run's dates, time step and day type, the weather and ambient-concentration file
names, the density options), the contaminants list and the species records, kinetic
reactions and the zones that carry them, levels, day and week schedules, wind pressure
profiles, airflow elements (power-law family, quadratic family, doorways, dampers,
constant-flow fans, fan curves and cubic splines), zones and their temperature schedules,
initial zone concentrations, filter elements (constant-efficiency, particle and super
filters) and the filters on airflow paths, airflow paths with their schedules (flow
multipliers) and constant wind pressures, source/sink elements and source/sinks of the
constant, cutoff, decaying and burst types, duct networks (`prj_hvac`): duct elements,
junctions and terminals, their initial concentrations, and segments, and simple air-handling
systems (`prj_hvac`, `air_handling`), and control nodes (`prj_controls`): when a record
references one, the nodes an actuator (a zone's, path's, source's, segment's, terminal's or
AHS path's control reference) or a named report node needs become a sampled
`ControlNetwork`, first among the model's closures, and a control reference acts on what a
schedule on the same record acts on. An air handler's plenums (its zones flagged 10) are
zero-gauge nodes of the airflow solve (`Project.flow_balanced`) and storage-free species
nodes when their volume is 0 (`Project.storage_free`); its supply and return points carry
their design flows, scaled by their schedules; the recirculation path carries the
outdoor-air fraction schedule and the minimum outdoor-air flow, as ContamX reads them; the
flows are `AirHandlerFlows` closures (`Project.closures`). Everything else is skipped to its
-999 terminator. Refused by name (ValueError): a control node of an unsupported type that an
actuator or a named report node depends on, a control on a plain duct junction, on a
triggered source or on an AHS outdoor-air or exhaust path, a non-trace species, a gaseous
(loading-dependent) or UVGI filter element (referenced or not), a CFD or 1-D zone, a zone
held at constant pressure (other than an air handler's plenum), an unsupported element type,
a constant wind pressure on an interior path, duct leakage, a value file on a junction or
segment, a schedule or a control on a Darcy-Colebrook duct segment, a duct network with
densZP = 1 or dodMdt = 1, an air handler with densZP = 1, and the AHS paths ContamX
mis-assigns or whose fields it ignores (see `prj_hvac`). A schedule number that no week
schedule carries raises KeyError naming the zone, path, junction or segment.

Control nodes that nothing uses are not built: NIST's own sample projects carry dozens of
sensor and report nodes (and integrations, which this reader does not build) that no zone and
no path points at, and those projects must load.

Conventions: mass flow; orifice/leak/crack turbulence coefficient
`turb` is C_d A sqrt(2) so C = mult turb sqrt(rho); fcn/test/conn/stair/shaft C = mult turb;
qcn C = mult rho turb; laminar `lam` gives F = lam (rho/mu) dp, so the laminar/turbulent
crossing is dp_t = (C_mass mu / (lam rho))^(1/(1-n)). One element KIND per CONTAM element
(`pl_<nr>`, `qf_<nr>`, `door_<nr>`, `bd_<nr>`, `fan_<nr>`), so every element keeps its own
transition and the transport layers advect over all of them.

ONE DOCUMENTED EXCEPTION to that crossing rule: the DOORWAY kinds (`dor_door`, `dor_pl2`) do
NOT derive `dp_transition` from their record's `lam`. Each doorway becomes two half-area
openings built directly from `ht`/`wd`/`cd`, and that branch never reaches the derivation
above, so both openings take `PowerLaw`'s generic 1e-3 Pa default. What the formula WOULD
give, for the two records this repository carries (`tests/data/contam/doorway_damper_fan.prj`,
at mult = 1, n = 0.5): 2.7e-4 Pa for the `dor_pl2` record and 2.0e-8 Pa for the `dor_door`
one -- both BELOW the default, so on both the regularised laminar blend is entered earlier
(at a larger |dp|) than ContamX would enter it. The error this can cause is bounded twice
over: it is confined to |dp| < 1e-3 Pa, where the two laws differ by a fraction of the flow
that a 1e-3 Pa pressure difference drives at all; and NO doorway flow is compared against ContamX
anywhere (the three-zone and one-zone stack parity projects carry no doorway at all, and the
one parity test that loads `doorway_damper_fan.prj` compares path 5, its fan, alone). Deriving
it properly would move test numbers and is not done here.

The `rho` in those coefficients is the density of the air ENTERING the path, not a fixed
reference: ContamX re-evaluates it per path and per flow direction. Every power-law kind is
therefore built as an `UpstreamDensityPowerLaw`, whose `C` is the coefficient at RHO_0 (as
above) and which multiplies it by `(rho_upstream / RHO_0)**m` at solve time, m being 0, 1/2
or 1 for the three CONTAM families. Freezing it at RHO_0 instead costs about 0.086% per
kelvin of zone-to-ambient temperature difference -- 1.7% in mass flow on a 20 K stack. The
quadratic, damper and fan families keep their reference-density coefficients (they are not
part of the ContamX comparison); `dp_t` above likewise stays at RHO_0.

Dtype: `torch.get_default_dtype()` is float32 in this repository, and a CONTAM
parity comparison is a float64 exercise. The `Network`, every element parameter and every
tensor `Project` carries are built with an EXPLICIT float64 dtype -- never by letting a
Python float fall through to the default.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import Tensor

from noodl.apps.building_physics._prj_closures import (
    PrescribedTemperatureDensity as PrescribedTemperatureDensity,
)
from noodl.apps.building_physics._prj_closures import (
    ZoneAirMassChange as ZoneAirMassChange,
)
from noodl.apps.building_physics._prj_closures import (
    ZonePressureDensity as ZonePressureDensity,
)
from noodl.apps.building_physics._prj_parse import (
    _CONTAMINANT_MODES as _CONTAMINANT_MODES,
)
from noodl.apps.building_physics._prj_parse import (
    _DAMPER as _DAMPER,
)
from noodl.apps.building_physics._prj_parse import (
    _DAYS_IN_MONTH as _DAYS_IN_MONTH,
)
from noodl.apps.building_physics._prj_parse import (
    _DOOR as _DOOR,
)
from noodl.apps.building_physics._prj_parse import (
    _FAN_CONST as _FAN_CONST,
)
from noodl.apps.building_physics._prj_parse import (
    _INTEGRATION as _INTEGRATION,
)
from noodl.apps.building_physics._prj_parse import (
    _MONTHS as _MONTHS,
)
from noodl.apps.building_physics._prj_parse import (
    _OUTSIDE_BUILDING_VOLUME as _OUTSIDE_BUILDING_VOLUME,
)
from noodl.apps.building_physics._prj_parse import (
    _PATH_FIELDS as _PATH_FIELDS,
)
from noodl.apps.building_physics._prj_parse import (
    _POWERLAW as _POWERLAW,
)
from noodl.apps.building_physics._prj_parse import (
    _POWERLAW_MASS as _POWERLAW_MASS,
)
from noodl.apps.building_physics._prj_parse import (
    _POWERLAW_SQRT_RHO as _POWERLAW_SQRT_RHO,
)
from noodl.apps.building_physics._prj_parse import (
    _POWERLAW_VOLUME as _POWERLAW_VOLUME,
)
from noodl.apps.building_physics._prj_parse import (
    _PROFILE_CURVES as _PROFILE_CURVES,
)
from noodl.apps.building_physics._prj_parse import (
    _QUADRATIC as _QUADRATIC,
)
from noodl.apps.building_physics._prj_parse import (
    _REFUSED_FILTERS as _REFUSED_FILTERS,
)
from noodl.apps.building_physics._prj_parse import (
    _REFUSED_SOURCES as _REFUSED_SOURCES,
)
from noodl.apps.building_physics._prj_parse import (
    _SHAPES as _SHAPES,
)
from noodl.apps.building_physics._prj_parse import (
    _SOURCE_TYPES as _SOURCE_TYPES,
)
from noodl.apps.building_physics._prj_parse import (
    _SPLINE as _SPLINE,
)
from noodl.apps.building_physics._prj_parse import (
    _SPLINE_FORMS as _SPLINE_FORMS,
)
from noodl.apps.building_physics._prj_parse import (
    _STEADY_LABEL as _STEADY_LABEL,
)
from noodl.apps.building_physics._prj_parse import (
    _TRIGGERED_SOURCES as _TRIGGERED_SOURCES,
)
from noodl.apps.building_physics._prj_parse import (
    _UVGI_VALUES as _UVGI_VALUES,
)
from noodl.apps.building_physics._prj_parse import (
    _VARIABLE_CONTAMINANTS as _VARIABLE_CONTAMINANTS,
)
from noodl.apps.building_physics._prj_parse import (
    _VARIABLE_PRESSURE as _VARIABLE_PRESSURE,
)
from noodl.apps.building_physics._prj_parse import (
    _ZONE_FIELDS as _ZONE_FIELDS,
)
from noodl.apps.building_physics._prj_parse import (
    F64 as F64,
)
from noodl.apps.building_physics._prj_parse import (
    MU_0 as MU_0,
)
from noodl.apps.building_physics._prj_parse import (
    UVGI_FLOW_TOL as UVGI_FLOW_TOL,
)
from noodl.apps.building_physics._prj_parse import (
    UVGI_PRESSURE_TOL as UVGI_PRESSURE_TOL,
)
from noodl.apps.building_physics._prj_parse import (
    ContamCompatibilityWarning as ContamCompatibilityWarning,
)
from noodl.apps.building_physics._prj_parse import (
    PrjElement as PrjElement,
)
from noodl.apps.building_physics._prj_parse import (
    PrjExposure as PrjExposure,
)
from noodl.apps.building_physics._prj_parse import (
    PrjPath as PrjPath,
)
from noodl.apps.building_physics._prj_parse import (
    PrjSegment as PrjSegment,
)
from noodl.apps.building_physics._prj_parse import (
    PrjSource as PrjSource,
)
from noodl.apps.building_physics._prj_parse import (
    PrjTerminal as PrjTerminal,
)
from noodl.apps.building_physics._prj_parse import (
    Project as Project,
)
from noodl.apps.building_physics._prj_parse import (
    RunControl as RunControl,
)
from noodl.apps.building_physics._prj_parse import (
    _check_edge_order as _check_edge_order,
)
from noodl.apps.building_physics._prj_parse import (
    _clock as _clock,
)
from noodl.apps.building_physics._prj_parse import (
    _code as _code,
)
from noodl.apps.building_physics._prj_parse import (
    _date as _date,
)
from noodl.apps.building_physics._prj_parse import (
    _filter_object as _filter_object,
)
from noodl.apps.building_physics._prj_parse import (
    _is_number as _is_number,
)
from noodl.apps.building_physics._prj_parse import (
    _kind_of as _kind_of,
)
from noodl.apps.building_physics._prj_parse import (
    _laminar_transition as _laminar_transition,
)
from noodl.apps.building_physics._prj_parse import (
    _Lines as _Lines,
)
from noodl.apps.building_physics._prj_parse import (
    _read_ambient_block as _read_ambient_block,
)
from noodl.apps.building_physics._prj_parse import (
    _read_contaminants as _read_contaminants,
)
from noodl.apps.building_physics._prj_parse import (
    _read_day_schedules as _read_day_schedules,
)
from noodl.apps.building_physics._prj_parse import (
    _read_density_options as _read_density_options,
)
from noodl.apps.building_physics._prj_parse import (
    _read_exposures as _read_exposures,
)
from noodl.apps.building_physics._prj_parse import (
    _read_filter_elements as _read_filter_elements,
)
from noodl.apps.building_physics._prj_parse import (
    _read_filters as _read_filters,
)
from noodl.apps.building_physics._prj_parse import (
    _read_flow_elements as _read_flow_elements,
)
from noodl.apps.building_physics._prj_parse import (
    _read_initial_concentrations as _read_initial_concentrations,
)
from noodl.apps.building_physics._prj_parse import (
    _read_levels as _read_levels,
)
from noodl.apps.building_physics._prj_parse import (
    _read_occupancy_schedules as _read_occupancy_schedules,
)
from noodl.apps.building_physics._prj_parse import (
    _read_paths as _read_paths,
)
from noodl.apps.building_physics._prj_parse import (
    _read_profiles as _read_profiles,
)
from noodl.apps.building_physics._prj_parse import (
    _read_reactions as _read_reactions,
)
from noodl.apps.building_physics._prj_parse import (
    _read_run_control as _read_run_control,
)
from noodl.apps.building_physics._prj_parse import (
    _read_source_elements as _read_source_elements,
)
from noodl.apps.building_physics._prj_parse import (
    _read_sources as _read_sources,
)
from noodl.apps.building_physics._prj_parse import (
    _read_species as _read_species,
)
from noodl.apps.building_physics._prj_parse import (
    _read_week_schedules as _read_week_schedules,
)
from noodl.apps.building_physics._prj_parse import (
    _read_zones as _read_zones,
)
from noodl.apps.building_physics._prj_parse import (
    _section_header as _section_header,
)
from noodl.apps.building_physics._prj_parse import (
    _simulated_species as _simulated_species,
)
from noodl.apps.building_physics._prj_parse import (
    _warn_ignored_decay as _warn_ignored_decay,
)
from noodl.apps.building_physics._prj_parse import (
    _warn_reverse_uvgi as _warn_reverse_uvgi,
)
from noodl.apps.building_physics._prj_parse import (
    fan_curve_element as fan_curve_element,
)
from noodl.apps.building_physics._prj_parse import (
    spline_element as spline_element,
)
from noodl.apps.building_physics.air_handling import (
    EXHAUST,
    OUTDOOR_AIR,
    RECIRCULATION,
    RETURN,
    SUPPLY,
    AirHandlerFlows,
    air_handler_from_edges,
)
from noodl.apps.building_physics.controls import (
    PRESSURE_DIFFERENCE,
    ControlNetwork,
    DriverReading,
    StateReading,
    node_mass_fraction,
    node_pressure,
    node_temperature,
)
from noodl.apps.building_physics.filters import (
    FilterTransmission,
    filter_transmission,
)
from noodl.apps.building_physics.inputs import Input, apply_inputs, bind_inputs
from noodl.apps.building_physics.occupants import (
    Occupancy,
    OccupancyDay,
    Occupant,
    OccupantGeneration,
    _occupant_nodes,
    occupant_inputs,
)
from noodl.apps.building_physics.prj_controls import (
    INPUT_KEY,
    Actuation,
    PrjControlNode,
    control_network,
    plan_controls,
    read_control_nodes,
)
from noodl.apps.building_physics.prj_hvac import (
    AirHandlerRecord,
    BuildContext,
    assign_air_handler_roles,
    build_ducts,
    read_air_handlers,
    read_duct_elements,
    read_duct_segments,
    read_junctions,
)
from noodl.apps.building_physics.schedules import DaySchedule, WeekSchedule
from noodl.apps.building_physics.species import KineticReaction, Species, reaction_kinetics
from noodl.apps.building_physics.thermal import (
    R_AIR,
    RHO_0,
    check_flow_balanced,
    check_head_order,
    species_layer,
)
from noodl.elements import (
    Damper,
    FixedFlow,
    Quadratic,
    Scaled,
    UpstreamDensityPowerLaw,
)
from noodl.heads import DriverHead, EdgeHeads, Stack, Wind, WindProfile
from noodl.layers.kirchhoff import KirchhoffLayer
from noodl.layers.transport import UndefinedSteadyState, active_interior
from noodl.model import Model
from noodl.refs import _clone_drivers
from noodl.topology import Network

for _public in (
    ContamCompatibilityWarning,
    PrescribedTemperatureDensity,
    PrjElement,
    PrjExposure,
    PrjPath,
    PrjSegment,
    PrjSource,
    PrjTerminal,
    Project,
    RunControl,
    ZoneAirMassChange,
    ZonePressureDensity,
    fan_curve_element,
    spline_element,
):
    _public.__module__ = __name__
del _public


def read_prj(path) -> Project:
    """A CONTAM `.prj` project as a `Project`: zones, airflow paths and their elements,
    species and sources; `project_to_model` turns it into a model."""
    source_path = Path(path).resolve()
    text = source_path.read_text()
    lines = _Lines(text)
    header = lines.raw().split()
    if not header or header[0] != "ContamW":
        raise ValueError(f"prj: not a ContamW project file (first line {header!r})")
    lines.raw()  # the project's own file name line
    ambient_conditions, g, dens_zp, run_control = _read_run_control(lines)

    species: list[str] = []
    contaminants: list[int] = []
    species_rows: list[tuple[int, bool, Species]] = []
    species_records: list[Species] = []
    reactions: dict[int, KineticReaction] = {}
    zone_reactions: dict[int, int] = {}
    day_schedules: dict[int, DaySchedule] = {}
    schedules: dict[int, WeekSchedule] = {}
    levels: dict[int, float] = {}
    profiles: dict[int, WindProfile] = {}
    elements: dict[int, PrjElement] = {}
    source_elements: dict[int, tuple[str, str, list[float]]] = {}
    filter_elements: dict[int, tuple[str, str, list]] = {}
    filters: dict[int, int] = {}
    # nr, name, relHt, vol, T0, level, week schedule, control node, flags
    zones: list[tuple[int, str, float, float, float, int, int, int, int]] = []
    x0_rows: dict[int, list[float]] = {}
    paths: list[PrjPath] = []
    sources: list[PrjSource] = []
    schedule_units: dict[int, int] = {}
    duct_elements: dict = {}
    junctions: list = []
    junction_x0_rows: dict[int, list[float]] = {}
    segments: list = []
    handlers: list[AirHandlerRecord] = []
    control_nodes: dict[int, PrjControlNode] = {}
    occupancy: dict[int, list[tuple[float, int]]] = {}
    exposures: list[PrjExposure] = []

    while lines.i < len(lines.lines):
        line = lines.lines[lines.i].strip()
        if line.startswith("*"):
            break
        if not line:
            lines.i += 1
            continue
        count, name = _section_header(lines)
        if name == "contaminants":
            contaminants = _read_contaminants(lines, count)
        elif name == "species":
            # Resolved at once: the source/sinks section later in the file looks its species
            # names up in `species`. The contaminants section always precedes this one.
            _read_species(lines, count, species_rows)
            species_records = _simulated_species(species_rows, contaminants)
            _warn_ignored_decay(species_records)
            species[:] = [s.name for s in species_records]
        elif name == "kinetic reactions":
            _read_reactions(lines, count, reactions)
        elif name == "day-schedules":
            _read_day_schedules(lines, count, day_schedules)
        elif name == "week-schedules":
            _read_week_schedules(lines, count, day_schedules, schedules, schedule_units)
        elif name == "levels plus icon data":
            _read_levels(lines, count, levels)
        elif name == "wind pressure profiles":
            _read_profiles(lines, count, profiles)
        elif name == "source/sink elements":
            _read_source_elements(lines, count, source_elements)
        elif name == "filter elements":
            _read_filter_elements(lines, count, filter_elements)
        elif name == "filters":
            _read_filters(lines, count, filters)
        elif name == "flow elements":
            _read_flow_elements(lines, count, elements)
        elif name == "zones":
            _read_zones(lines, count, zones, zone_reactions)
        elif name == "initial zone concentrations":
            _read_initial_concentrations(lines, count, x0_rows)
        elif name == "flow paths":
            _read_paths(lines, count, paths, levels)
        elif name == "source/sinks":
            _read_sources(lines, count, sources, source_elements, species)
        elif name == "duct elements":
            read_duct_elements(lines, count, duct_elements)
        elif name == "duct junctions":
            read_junctions(lines, count, junctions, levels)
        elif name == "initial junction concentrations":
            _read_initial_concentrations(
                lines, count, junction_x0_rows, what="initial junction concentrations"
            )
        elif name == "duct segments":
            read_duct_segments(lines, count, segments)
        elif name == "simple AHS":
            read_air_handlers(lines, count, handlers)
        elif name == "control nodes":
            control_nodes = read_control_nodes(lines, count)
        elif name == "occupancy schedules":
            _read_occupancy_schedules(lines, count, occupancy)
        elif name == "exposures":
            _read_exposures(lines, count, exposures)
        else:
            lines.skip_section()

    return _build(
        ambient_conditions=ambient_conditions,
        g=g,
        species=species,
        levels=levels,
        profiles=profiles,
        elements=elements,
        zones=zones,
        x0_rows=x0_rows,
        paths=paths,
        sources=sources,
        dens_zp=dens_zp,
        schedules=schedules,
        species_records=species_records,
        reactions=reactions,
        zone_reactions=zone_reactions,
        run_control=run_control,
        source_path=source_path,
        filter_elements=filter_elements,
        filters=filters,
        schedule_units=schedule_units,
        duct_elements=duct_elements,
        junctions=junctions,
        junction_x0_rows=junction_x0_rows,
        segments=segments,
        handlers=handlers,
        control_nodes=control_nodes,
        occupancy=occupancy,
        exposures=exposures,
    )


def _build(
    *,
    ambient_conditions,
    g,
    species,
    levels,
    profiles,
    elements,
    zones,
    x0_rows,
    paths,
    sources,
    dens_zp,
    schedules,
    species_records,
    reactions,
    zone_reactions,
    run_control,
    source_path,
    filter_elements,
    filters,
    schedule_units,
    duct_elements,
    junctions,
    junction_x0_rows,
    segments,
    handlers,
    control_nodes,
    occupancy=None,
    exposures=None,
) -> Project:
    """Turn the parsed records into a `Network`, elements, heads and a `Project`.

    Order: the zones, the path edges and their elements, the path filters, constant wind
    pressures and heads, the `Scaled` wrap of scheduled path kinds, then the duct network
    (junctions, segments, terminals, with their own elements, heads, filters and inputs).
    The air handlers' paths become one prescribed-flow kind per handler, built after the
    `Scaled` wrap (their closure applies the schedules). Only then are the element kinds and
    the flow layout read, so both cover the ducts and the air handlers.

    A record's control reference becomes an `Actuation` wherever its schedule becomes an
    `Input`, with the same driver key and positions (and the same side effects: a path kind
    wrapped in `Scaled`, a fan driven by its speed); where a schedule is refused, so is a
    control. The control plan and its schedule nodes' inputs follow the records, then the
    occupants (the exposure records, each with its occupancy schedules) and their inputs."""
    net = Network(dtype=F64)
    ambient = "ambient"
    net.add_node(ambient, z_ref=0.0, volume=0.0, T0=ambient_conditions["Ta"])
    zone_names: list[str] = []
    zone_nr_to_name: dict[int, str] = {}
    T_list, V_list = [], []
    zone_flags: dict[str, int] = {}
    plenums = {z for h in handlers for z in (h.return_zone, h.supply_zone)}
    if handlers and dens_zp:
        raise ValueError(
            "prj: densZP = 1 in a project with a simple air-handling system is "
            "unsupported (its plenums' densities at their absolute pressure are "
            "not modelled)"
        )
    for nr, zname, rel_ht, vol, T0, pl, _ps, _pc, flags in zones:
        zone_flags[zname] = flags
        if not flags & _VARIABLE_PRESSURE and nr not in plenums:
            raise ValueError(
                f"prj: zone {nr} ({zname!r}) has flags {flags}, without the "
                f"variable-pressure bit (1): ContamX holds such a zone at constant pressure "
                f"(unsupported; only an air handler's plenum zones may lack it)"
            )
        if species and not flags & _VARIABLE_CONTAMINANTS:
            raise ValueError(
                f"prj: zone {nr} ({zname!r}) has flags {flags}, without the "
                f"variable-contaminants bit (2): ContamX holds such a zone at its initial "
                f"concentrations and ignores its sources (unsupported)"
            )
        if pl not in levels:
            raise KeyError(f"prj: zone {nr} sits on level {pl}, which the file never defines")
        net.add_node(
            zname,
            z_ref=levels[pl] + rel_ht,
            volume=vol,
            T0=T0,
            heat_capacity=0.0,
            in_building_volume=float(not flags & _OUTSIDE_BUILDING_VOLUME),
        )
        zone_names.append(zname)
        zone_nr_to_name[nr] = zname
        T_list.append(T0)
        V_list.append(vol)

    by_zone: dict[str, KineticReaction] = {}
    for znr, k in zone_reactions.items():
        try:
            reaction = reactions[k]
        except KeyError as exc:
            raise KeyError(
                f"prj: zone {znr} references kinetic reaction {k}, which the "
                f"'kinetic reactions' section does not define"
            ) from exc
        try:
            reaction.matrix(species)
        except KeyError as exc:
            raise KeyError(f"prj: kinetic reaction {k} (zone {znr}): {exc.args[0]}") from exc
        by_zone[zone_nr_to_name[znr]] = reaction

    def node_of(z: int) -> str:
        if z == -1:
            return ambient
        try:
            return zone_nr_to_name[z]
        except KeyError as exc:
            raise KeyError(
                f"prj: a path references zone {z}, which the file never defines"
            ) from exc

    def week(nr: int, what: str) -> WeekSchedule:
        try:
            return schedules[nr]
        except KeyError as exc:
            raise KeyError(
                f"prj: {what} references schedule {nr}, which the "
                f"'week-schedules' section does not define"
            ) from exc

    inputs: list[Input] = []
    actuations: list[Actuation] = []
    for nr, zname, *_rest, ps, pc, _flags in zones:
        if ps:
            inputs.append(
                Input(
                    week(ps, f"zone {nr}"),
                    "T",
                    index=net.node_index(zname),
                    name=f"zone {nr} temperature schedule {ps}",
                )
            )
        if pc:
            actuations.append(Actuation(pc, "T", (net.node_index(zname),), f"zone {nr}"))

    ahs_roles = (
        assign_air_handler_roles(handlers, paths)
        if handlers or any(p.ahs_nr for p in paths)
        else {}
    )
    for p in paths:
        if p.nr not in ahs_roles:
            continue
        _, role = ahs_roles[p.nr]
        if p.element_nr:
            raise ValueError(
                f"prj: path {p.nr} is an AHS path but names flow element "
                f"{p.element_nr}; its flow is the air handler's (unsupported)"
            )
        if p.profile_nr or p.wPset:
            raise ValueError(
                f"prj: path {p.nr} is an AHS path with a wind pressure "
                f"(profile {p.profile_nr}, wPset {p.wPset}); its flow is the air "
                f"handler's (unsupported)"
            )
        if role in (OUTDOOR_AIR, EXHAUST) and (p.schedule_nr or p.design_flow):
            raise ValueError(
                f"prj: path {p.nr} (an AHS outdoor-air or exhaust path) has a schedule or a "
                f"flow; ContamX ignores both there (the outdoor-air fraction and minimum are "
                f"the recirculation path's), so they are refused"
            )
        if role in (OUTDOOR_AIR, EXHAUST) and p.control_nr:
            raise ValueError(
                f"prj: path {p.nr} (an AHS outdoor-air or exhaust path) references control "
                f"node {p.control_nr}; ContamX ignores a schedule there (the outdoor-air "
                f"fraction is the recirculation path's), so a control is refused too"
            )
        if role in (SUPPLY, RETURN) and p.mult != 1.0:
            raise ValueError(
                f"prj: path {p.nr} (an AHS supply or return point) has mult "
                f"{p.mult}; ContamX ignores it, so it is refused"
            )

    kind_of: dict[int, str] = {}
    for nr in sorted({p.element_nr for p in paths if p.nr not in ahs_roles}):
        try:
            el = elements[nr]
        except KeyError as exc:
            raise KeyError(
                f"prj: a path references flow element {nr}, which the 'flow elements' "
                f"section does not define"
            ) from exc
        kind_of[nr] = _kind_of(nr, el.dtype)

    for j, src in enumerate(sources):
        if src.schedule_nr:
            inputs.append(
                Input(
                    week(src.schedule_nr, f"source {src.nr}"),
                    "species.source_multiplier",
                    index=j,
                    name=f"source {src.nr} schedule {src.schedule_nr}",
                )
            )
        if src.control_nr:
            actuations.append(
                Actuation(src.control_nr, "species.source_multiplier", (j,), f"source {src.nr}")
            )

    built: list = []
    per_kind_C: dict[str, list[float]] = {}
    per_kind_n: dict[str, list[float]] = {}
    # Density exponent m of the upstream-density correction, per edge: 0 for the mass-flow
    # family, 1/2 for the sqrt(rho) family (orifice/leak/crack and both doorway openings),
    # 1 for the volumetric one. See `UpstreamDensityPowerLaw`.
    per_kind_m: dict[str, list[float]] = {}
    per_kind_dpt: dict[str, list[float]] = {}
    # The NETWORK edge column of every per-edge coefficient appended above, in append order,
    # so the ordering `endpoints(kind)` assumes can be ASSERTED rather than trusted below.
    per_kind_cols: dict[str, list[int]] = {}
    per_kind_quad: dict[str, list[tuple[float, float]]] = {}
    per_kind_fan: dict[str, list[PrjPath]] = {}
    per_kind_spline: dict[str, list[PrjPath]] = {}
    # A damper or constant-flow fan element on several paths is one element of its kind
    # with per-edge coefficients, built where its first path puts it in `built`
    # (kind -> position, one row of coefficients per edge).
    per_kind_slot: dict[str, tuple[int, list[tuple[float, ...]]]] = {}

    def slot(kind: str, row: tuple[float, ...]) -> None:
        if kind not in per_kind_slot:
            per_kind_slot[kind] = (len(built), [])
            built.append(None)
        per_kind_slot[kind][1].append(row)
        per_kind_cols.setdefault(kind, []).append(column - 1)

    path_edges: list[list[int]] = []  # per path, its NETWORK edge columns
    column = 0
    for p in paths:
        if p.nr in ahs_roles:
            ahs, role = ahs_roles[p.nr]
            attrs = dict(
                role=float(role), design_flow=p.design_flow if role in (SUPPLY, RETURN) else 0.0
            )
            if role == RECIRCULATION:
                attrs.update(min_outdoor_air=p.design_flow, outdoor_air_fraction=1.0)
            net.add_edge(
                node_of(p.from_zone), node_of(p.to_zone), kind=f"ahs_{ahs}", z_path=p.z, **attrs
            )
            path_edges.append([column])
            column += 1
            continue
        el = elements[p.element_nr]
        kind = kind_of[p.element_nr]
        d = el.dtype
        src, tgt = node_of(p.from_zone), node_of(p.to_zone)
        wind_attrs = {}
        if p.profile_nr:
            wind_attrs = {"Ch": p.Ch, "azimuth": p.azimuth, "profile": float(p.profile_nr)}
        cols: list[int] = []
        first = el.data[0]
        if d in _DOOR:
            # `ht wd cd` sit at fields 4, 5, 6 for BOTH doorway types; only field 3 differs
            # (dor_door's dTmin versus dor_pl2's half-separation dH). Verified for dor_door
            # against NIST's own record and its turb = cd A sqrt(2) identity; see the layout
            # block at the top of this module.
            ht, wd, cd = first[4], first[5], first[6]
            dh = (2.0 * ht / 9.0) if d == "dor_door" else first[3]
            area = wd * ht / 2.0
            for off in (-dh, dh):
                net.add_edge(src, tgt, kind=kind, z_path=p.z + off, area=area, Cd=cd, **wind_attrs)
                per_kind_C.setdefault(kind, []).append(p.mult * cd * area * math.sqrt(2.0 * RHO_0))
                per_kind_n.setdefault(kind, []).append(0.5)
                per_kind_m.setdefault(kind, []).append(0.5)
                per_kind_cols.setdefault(kind, []).append(column)
                cols.append(column)
                column += 1
            path_edges.append(cols)
            continue
        net.add_edge(src, tgt, kind=kind, z_path=p.z, **wind_attrs)
        cols.append(column)
        column += 1
        path_edges.append(cols)
        if d in _POWERLAW:
            lam, turb, expt = first[0], first[1], first[2]
            if d in _POWERLAW_SQRT_RHO:
                C, m = turb * math.sqrt(RHO_0), 0.5
            elif d in _POWERLAW_VOLUME:
                C, m = RHO_0 * turb, 1.0
            else:
                C, m = turb, 0.0
            per_kind_C.setdefault(kind, []).append(p.mult * C)
            per_kind_n.setdefault(kind, []).append(expt)
            per_kind_m.setdefault(kind, []).append(m)
            per_kind_cols.setdefault(kind, []).append(column - 1)
            dpt = _laminar_transition(C, lam, expt)
            per_kind_dpt.setdefault(kind, []).append(dpt)
        elif d in _QUADRATIC:
            a, b = first[0], first[1]
            if d == "qfr_qab":
                a, b = a / RHO_0, b / RHO_0**2
            per_kind_quad.setdefault(kind, []).append((a / p.mult, b / p.mult**2))
        elif d in _DAMPER:
            lam, Cp, xp, Cn, xn = first[:5]
            scale = RHO_0 if d == "plr_bdq" else 1.0
            slot(kind, (p.mult * scale * Cp, xp, p.mult * scale * Cn, xn))
        elif d in _FAN_CONST:
            flow = first[0] * (RHO_0 if d == "fan_cvf" else 1.0)
            slot(kind, (p.mult * flow,))
        elif d == "fan_fan":
            per_kind_fan.setdefault(kind, []).append(p)
            per_kind_cols.setdefault(kind, []).append(column - 1)
        elif d in _SPLINE:
            per_kind_spline.setdefault(kind, []).append(p)
            per_kind_cols.setdefault(kind, []).append(column - 1)

    for kind, (at, rows) in per_kind_slot.items():
        _check_edge_order(net, kind, per_kind_cols[kind])
        columns = torch.tensor(rows, dtype=F64).T
        built[at] = (
            FixedFlow(columns[0], kind=kind) if len(rows[0]) == 1 else Damper(*columns, kind=kind)
        )
    # Power-law kinds: one `UpstreamDensityPowerLaw` per kind with per-edge C, n, m and the
    # kind's (shared) transition. The transition is the element's own, so it is the same for
    # every edge of the kind; edges only differ by `mult`.
    #
    # C is still the coefficient at the REFERENCE density RHO_0; the element multiplies it
    # by (rho_upstream / RHO_0)**m at solve time, which is what ContamX does (TN 1887r1
    # section 3.2) and what the isothermal-only reference value gets wrong by about 0.086%
    # per kelvin of zone-to-ambient temperature difference. `dp_transition` deliberately
    # stays at reference conditions -- see the element's docstring.
    for kind, Cs in per_kind_C.items():
        ns = per_kind_n[kind]
        ms = per_kind_m[kind]
        dpt = per_kind_dpt.get(kind, [1e-3])[0]
        # `endpoints(kind)` returns (src, tgt) in `edge_index(kind)` order, which is also the
        # order `KirchhoffLayer` slices this element's dp block in. The per-edge C/n/m
        # lists above were appended in PATH order, and a doorway contributes TWO edges per
        # path -- so the two orders agree only because every edge of a kind is added to the
        # network at the moment its coefficient is appended. Assert it: a silent mismatch
        # would pair each edge with another edge's endpoints and give the correction the
        # wrong upstream node, with no exception anywhere.
        _check_edge_order(net, kind, per_kind_cols[kind])
        src, tgt = net.endpoints(kind)
        built.append(
            UpstreamDensityPowerLaw(
                torch.tensor(Cs, dtype=F64),
                torch.tensor(ns, dtype=F64),
                src=src,
                tgt=tgt,
                m=torch.tensor(ms, dtype=F64),
                rho_ref=RHO_0,
                dp_transition=dpt,
                kind=kind,
            )
        )
    # A fan curve's path schedule is its speed ratio, read from "fan_speed.<kind>".
    speed_kinds = {
        kind_of[p.element_nr]
        for p in paths
        if (p.schedule_nr or p.control_nr)
        and p.nr not in ahs_roles
        and elements[p.element_nr].dtype == "fan_fan"
    }
    for kind, members in per_kind_fan.items():
        # Per-edge mult in path order against the network's edge order, as for power laws.
        _check_edge_order(net, kind, per_kind_cols[kind])
        src, tgt = net.endpoints(kind)
        built.append(
            fan_curve_element(
                elements[members[0].element_nr].data,
                kind=kind,
                src=src,
                tgt=tgt,
                multiplier=[p.mult for p in members],
                speed_key=f"fan_speed.{kind}" if kind in speed_kinds else None,
            )
        )
    for kind, members in per_kind_spline.items():
        _check_edge_order(net, kind, per_kind_cols[kind])
        el = elements[members[0].element_nr]
        src, tgt = net.endpoints(kind)
        try:
            built.append(
                spline_element(
                    el.dtype,
                    el.data[1:],
                    kind=kind,
                    src=src,
                    tgt=tgt,
                    multiplier=[p.mult for p in members],
                )
            )
        except ValueError as exc:
            raise ValueError(f"prj: flow element {el.nr}: {exc}") from exc
    for kind, ab in per_kind_quad.items():
        built.append(
            Quadratic(
                torch.tensor([x[0] for x in ab], dtype=F64),
                torch.tensor([x[1] for x in ab], dtype=F64),
                kind=kind,
            )
        )

    def filter_of(nr: int, what: str):
        try:
            element = filters[nr]
        except KeyError as exc:
            raise KeyError(
                f"prj: {what} references filter {nr}, which the 'filters' section does not define"
            ) from exc
        return _filter_object(element, filter_elements, species)

    edge_filters: dict = {}
    for p, cols in zip(paths, path_edges, strict=True):
        if not p.filter_nr:
            continue
        flt = filter_of(p.filter_nr, f"path {p.nr}")
        if flt.depends_on_flow and len(cols) != 1:
            raise ValueError(
                f"prj: path {p.nr} carries the UVGI filter {flt.name!r} but is "
                f"modelled as {len(cols)} openings; a UVGI filter's dose depends "
                f"on the path's one flow (unsupported)"
            )
        for c in cols:
            edge_filters[net.edges[c]] = flt

    # A constant wind pressure (`wPset` on a path with no profile) acts on the path's ambient
    # side: +wPset on an edge from ambient, -wPset on one into it (dp = phi_src - phi_tgt +
    # head term). A positive value pushes air from ambient into the zone.
    wind_pressure: dict[str, list[float]] = {}
    for p, cols in zip(paths, path_edges, strict=True):
        if p.profile_nr == 0 and p.wPset != 0.0:
            if -1 not in (p.from_zone, p.to_zone):
                raise ValueError(
                    f"prj: path {p.nr} has a constant wind pressure {p.wPset} Pa "
                    f"but is not an envelope path (unsupported)"
                )
            kind = kind_of[p.element_nr]
            kind_cols = net.edge_index(kind).tolist()
            values = wind_pressure.setdefault(kind, [0.0] * len(kind_cols))
            for c in cols:
                values[kind_cols.index(c)] = p.wPset if p.from_zone == -1 else -p.wPset

    heads: list = []
    for el in built:
        if el.dp_independent:
            continue  # a fixed flow ignores dp; a head is moot
        heads.append(Stack.from_network(net, el.kind, g=g))
        # Profiles are keyed by CONTAM's own profile NUMBER, and the lookup is
        # deliberately strict -- an edge naming a number no profile carries raises inside
        # `Wind.from_network`, naming the edge and the number. That is why the term is
        # built whenever an edge names a profile, even when `profiles` is empty: a missing
        # profiles section must be loud, not a silently vanishing wind pressure.
        if bool((net.edge_attr("profile", el.kind, default=0.0) > 0).any()):
            heads.append(Wind.from_network(net, el.kind, ambient=ambient, profiles=profiles))
    for kind in wind_pressure:
        heads.append(DriverHead(kind, f"wind_pressure.{kind}"))

    # A path schedule multiplies the path's flow: its kind is wrapped in `Scaled`, which reads
    # one multiplier per edge of the kind from "flow_multiplier.<kind>", and the schedule
    # becomes an input on the path's own edges. Wrapping comes after the head terms above, which
    # read only `el.kind` and `el.dp_independent` (both of which `Scaled` keeps), and before
    # the duct build, the kinds and the layout below, which see the wrapped elements.
    # On a fan curve the schedule is the speed ratio instead ("fan_speed.<kind>", read by
    # the `AffinityFan` itself), so that kind is not wrapped.
    multiplier_edges: dict[str, int] = {}
    speed_edges: dict[str, int] = {}
    for p, cols in zip(paths, path_edges, strict=True):
        if not (p.schedule_nr or p.control_nr) or p.nr in ahs_roles:
            continue  # an air handler's schedules are its closure's inputs
        kind = kind_of[p.element_nr]
        kind_cols = net.edge_index(kind).tolist()
        index = [kind_cols.index(c) for c in cols]
        if elements[p.element_nr].dtype == "fan_fan":
            speed_edges[kind] = len(kind_cols)
            key, what = f"fan_speed.{kind}", "fan speed schedule"
        else:
            multiplier_edges[kind] = len(kind_cols)
            key, what = f"flow_multiplier.{kind}", "schedule"
        if p.schedule_nr:
            inputs.append(
                Input(
                    week(p.schedule_nr, f"path {p.nr}"),
                    key,
                    index=index,
                    name=f"path {p.nr} {what} {p.schedule_nr}",
                )
            )
        if p.control_nr:
            actuations.append(Actuation(p.control_nr, key, tuple(index), f"path {p.nr}"))
    built = [
        Scaled(el, f"flow_multiplier.{el.kind}") if el.kind in multiplier_edges else el
        for el in built
    ]
    wind_pressure_tensors = {k: torch.tensor(v, dtype=F64) for k, v in wind_pressure.items()}

    # Each air handler is one `PrescribedFlow` kind whose `AirHandlerFlows` closure applies
    # the supply and return points' schedules ("flow_multiplier.<kind>", per edge) and the
    # recirculation path's outdoor-air fraction ("outdoor_air_fraction.<kind>"). The kind is
    # not wrapped in `Scaled`, which would apply the multipliers a second time.
    air_handler_edges: dict[str, int] = {}
    ahs_closures: list = []
    flow_balanced: list[str] = []
    storage_free: list[str] = []
    zone_volume = {z[0]: z[3] for z in zones}
    for h in handlers:
        kind = f"ahs_{h.nr}"
        element, closure = air_handler_from_edges(net, kind)
        built.append(element)
        ahs_closures.append(closure)
        kind_cols = net.edge_index(kind).tolist()
        air_handler_edges[kind] = len(kind_cols)
        for z in (h.return_zone, h.supply_zone):
            flow_balanced.append(node_of(z))
            if zone_volume[z] == 0.0:
                if node_of(z) in by_zone:
                    raise ValueError(
                        f"prj: zone {z} ({node_of(z)!r}) is a zero-volume AHS "
                        f"plenum with a kinetic reaction; it holds no air to "
                        f"react (unsupported)"
                    )
                storage_free.append(node_of(z))
        for p, cols in zip(paths, path_edges, strict=True):
            if ahs_roles.get(p.nr, (None,))[0] != h.nr or not (p.schedule_nr or p.control_nr):
                continue
            if ahs_roles[p.nr][1] == RECIRCULATION:
                key, index = f"outdoor_air_fraction.{kind}", None
                name = f"AHS {h.nr} outdoor-air fraction schedule {p.schedule_nr}"
            else:
                key, index = f"flow_multiplier.{kind}", [kind_cols.index(c) for c in cols]
                name = f"path {p.nr} schedule {p.schedule_nr}"
            if p.schedule_nr:
                inputs.append(
                    Input(week(p.schedule_nr, f"path {p.nr}"), key, index=index, name=name)
                )
            if p.control_nr:
                actuations.append(
                    Actuation(
                        p.control_nr, key, None if index is None else tuple(index), f"path {p.nr}"
                    )
                )

    # The duct network adds its own kinds (already wrapped where scheduled), heads, filters
    # and inputs; the kinds and the layout below are read after it, so they cover the ducts.
    duct = None
    if junctions or segments:
        if dens_zp:
            raise ValueError(
                "prj: densZP = 1 in a project with a duct network is "
                "unsupported (junction densities at their absolute pressure "
                "are not modelled)"
            )
        if run_control.zone_mass_change:
            raise ValueError(
                "prj: dodMdt = 1 in a project with a duct network is "
                "unsupported (the junctions' air mass under it is not modelled)"
            )
        ctx = BuildContext(
            net=net,
            ambient=ambient,
            zone_name=node_of,
            week=week,
            schedule_units=schedule_units,
            filter_of=filter_of,
            g=g,
            profiles=profiles,
            inputs=inputs,
            edge_filters=edge_filters,
            built=built,
            heads=heads,
            constant_wind_pressure=wind_pressure_tensors,
            actuations=actuations,
        )
        duct = build_ducts(ctx, duct_elements, junctions, segments)
        multiplier_edges.update(duct.multiplier_edges)
        speed_edges.update(duct.speed_edges)

    # The control nodes the actuators and the named report nodes need; each schedule node
    # is an input on the network's input, at its slot.
    plan = plan_controls(control_nodes, actuations)
    if plan is not None:
        for nr, slot in plan.schedule_slots.items():
            node = control_nodes[nr]
            ps = int(node.data[0])
            inputs.append(
                Input(
                    week(ps, node.label), INPUT_KEY, index=slot, name=f"{node.label} schedule {ps}"
                )
            )

    occupants = _occupants(exposures or [], occupancy or {}, zone_nr_to_name, species, week)
    inputs.extend(occupant_inputs(occupants, net))

    kinds = [el.kind for el in built]

    # `KirchhoffLayer` concatenates `q` in element-KIND blocks, in
    # `built` order -- NOT in path order, which is the network's own edge order. The two
    # coincide only for a project with a single element kind, so translate here, once.
    layout: dict[int, int] = {}
    offset = 0
    for el in built:
        for i, col in enumerate(net.edge_index(el.kind).tolist()):
            layout[col] = offset + i
        offset += net.edge_index(el.kind).shape[0]
    for p, cols in zip(paths, path_edges, strict=True):
        p.edge_columns = [layout[c] for c in cols]
    terminals = [
        PrjTerminal(j_nr, z_nr, [layout[col]])
        for j_nr, z_nr, col in (duct.terminal_columns if duct else [])
    ]
    duct_segments = [
        PrjSegment(nr, [layout[col]]) for nr, col in (duct.segment_columns if duct else [])
    ]

    for section, rows, known in (
        ("initial zone concentrations", x0_rows, {z[0] for z in zones}),
        ("initial junction concentrations", junction_x0_rows, {j.nr for j in junctions}),
    ):
        unknown = sorted(set(rows) - known)
        if unknown:
            what = "zone" if section.endswith("zone concentrations") else "junction"
            raise KeyError(
                f"prj: the {section!r} section has rows for {what}(s) {unknown}, "
                f"which the file never defines"
            )
    K = max(1, len(species))
    x0 = torch.zeros(len(zone_names), K, dtype=F64)
    for i, (nr, *_rest) in enumerate(zones):
        if nr in x0_rows:
            row = x0_rows[nr]
            x0[i, : len(row)] = torch.tensor(row, dtype=F64)
    junction_x0 = torch.zeros(len(junctions), K, dtype=F64)
    for i, j in enumerate(junctions):
        if j.nr in junction_x0_rows:
            row = junction_x0_rows[j.nr]
            junction_x0[i, : len(row)] = torch.tensor(row, dtype=F64)

    return Project(
        net=net,
        laws=built,
        heads=heads,
        zones=zone_names,
        ambient=ambient,
        paths=paths,
        species=species,
        T_zone=torch.tensor(T_list, dtype=F64),
        zone_volumes=torch.tensor(V_list, dtype=F64),
        g=g,
        ambient_conditions=ambient_conditions,
        profiles=profiles,
        x0=x0,
        sources=sources,
        kinds=kinds,
        zone_nr_to_name=zone_nr_to_name,
        density_uses_zone_pressure=dens_zp,
        run_control=run_control,
        schedules=schedules,
        inputs=inputs,
        ambient_mass_fractions=torch.tensor(
            [s.default_mass_fraction for s in species_records], dtype=F64
        ),
        multiplier_edges=multiplier_edges,
        speed_edges=speed_edges,
        constant_wind_pressure=wind_pressure_tensors,
        zone_flags=zone_flags,
        source_path=source_path,
        species_records=species_records,
        zone_reactions=by_zone,
        edge_filters=edge_filters,
        junctions=duct.junction_names if duct else [],
        junction_x0=junction_x0,
        terminals=terminals,
        segments=duct_segments,
        schedule_units=schedule_units,
        terminal_openings=duct.terminal_openings if duct else 0,
        flow_balanced=flow_balanced,
        storage_free=storage_free,
        closures=ahs_closures,
        air_handler_edges=air_handler_edges,
        junction_nr_to_name=duct.junction_nr_to_name if duct else {},
        control_nodes=control_nodes,
        control_plan=plan,
        occupants=occupants,
    )


def _occupants(
    exposures: list[PrjExposure],
    occupancy: dict[int, list[tuple[float, int]]],
    zone_nr_to_name: dict[int, str],
    species: list[str],
    week,
) -> list[Occupant]:
    """Each exposure record as an `Occupant` named "occupant <nr>": its occupancy schedules
    (one per day type, zone numbers resolved to zone names, 0 out of the building) and,
    when it generates, its rates (kg/s per person) and week schedules. Refused by name: an
    occupancy schedule the file does not define, a zone it never defines, a schedule not
    running from 00:00:00 to 24:00:00, and a generated species the project does not
    simulate."""
    occupants: list[Occupant] = []
    for e in exposures:
        missing = sorted({j for j in e.day_schedules if j not in occupancy})
        if missing:
            raise KeyError(
                f"prj: exposure {e.nr} names occupancy schedule(s) {missing}, "
                f"which the 'occupancy schedules' section does not define"
            )
        order = sorted(set(e.day_schedules))
        days = []
        for j in order:
            zones: list[str | None] = []
            for _t, z in occupancy[j]:
                if z == 0:
                    zones.append(None)
                elif z in zone_nr_to_name:
                    zones.append(zone_nr_to_name[z])
                else:
                    raise KeyError(
                        f"prj: occupancy schedule {j} places an occupant in zone "
                        f"{z}, which the file never defines"
                    )
            try:
                days.append(
                    OccupancyDay(
                        [t for t, _z in occupancy[j]], zones, name=f"occupancy schedule {j}"
                    )
                )
            except ValueError as exc:
                raise ValueError(f"prj: occupancy schedule {j}: {exc}") from exc
        generation, schedules = {}, {}
        if e.generates:
            for sname, ps, rate in e.generation:
                if sname not in species:
                    raise KeyError(
                        f"prj: exposure {e.nr} generates species {sname!r}, which "
                        f"the project does not simulate"
                    )
                generation[sname] = rate
                if ps:
                    schedules[sname] = week(ps, f"exposure {e.nr}")
        name = f"occupant {e.nr}"
        occupants.append(
            Occupant(
                Occupancy(days, [order.index(j) + 1 for j in e.day_schedules], name=name),
                generation=generation,
                multiplier=e.multiplier,
                schedules=schedules or None,
                name=name,
                description=e.description,
            )
        )
    return occupants


def _initial_mass_fractions(project: Project) -> Tensor:
    """The species state's initial rows in the species layer's node order (the network's:
    the zones, then the junctions). Every zone and junction must be an active node of that
    layer; one that no flow edge reaches is refused by name rather than dropped."""
    net = project.net
    interior, _ = active_interior(net, tuple(project.kinds), [project.ambient])
    rows = {net.node_index(z): project.x0[i] for i, z in enumerate(project.zones)}
    for i, j in enumerate(project.junctions):
        rows[net.node_index(j)] = project.junction_x0[i]
    active = set(interior.tolist())
    inactive = [net.nodes[n] for n in sorted(rows) if n not in active]
    if inactive:
        raise ValueError(
            f"prj: {inactive} carry no airflow path, duct segment or terminal, "
            f"so they have no species state (unsupported)"
        )
    return torch.stack([rows[n] for n in interior.tolist()])


def project_to_model(
    project: Project,
    *,
    ambient: dict | None = None,
    species: bool = True,
    scheme: str = "backward_euler",
):
    """Air layer + species layer (no thermal layer: a .prj carries no thermal data), the
    initial state and the drivers for the project's ambient conditions (or `ambient`).

    Node densities are computed every step from `"T"` and `"P_ref"` by
    `PrescribedTemperatureDensity` (plus the zone-pressure term of `ZonePressureDensity` when
    the file sets `densZP`), and the species layer's capacity is each zone's air mass at THAT
    density, `rho_zone V` -- as ContamX holds it -- not at the reference RHO_0: 1.2041 is
    `Pb / (R T)` only at 293.15 K and 101325 Pa to five figures (2.2e-6 off even there, which
    alone put 6.5e-6 into the three-zone transient concentrations against ContamX), and about
    3.4 % off per 10 K away from it. The returned drivers carry the initial `"rho"` and
    `"rho_amb"` for code that reads them outside a step; every step recomputes them. The
    stack and wind pressures are the driver `"air.edge_head"`, written by the model's
    `EdgeHeads` closure on each pass, not by these drivers: a direct `layer.solve` on them has
    no head, so run the model's closures first (`Model.step`, `steady` and `simulate` do).
    The air layer is built with `fallback=("linear_guess",)`: an airflow solve that does
    not converge from its warm start is solved again from the linear initial guess.

    The drivers are at the run control's STEADY-SIMULATION instant (its day, time and day
    type): the project's schedules (`project.inputs`) are applied there, so a `steady()` on
    them is CONTAM's steady simulation. Each species' boundary value is its default ambient
    mass fraction; a scheduled kind gets `"flow_multiplier.<kind>"` (ones before the
    schedules apply) and a constant wind pressure `"wind_pressure.<kind>"`.

    A project with a control plan gets a new sampled `ControlNetwork` (`prj_controls`),
    first among the closures, its sensors read from this model's layers; it writes nothing
    until `simulate` evaluates it.

    A project with a UVGI filter on a path gets a `FilterTransmission` closure, last among the
    closures, writing the species layer's transmission from each airflow solve's flows, and
    the model iterates each step (`coupling="iterate"`, the airflow layer judged to
    `UVGI_FLOW_TOL` on the flows the closure read and `UVGI_PRESSURE_TOL` on its pressures)
    so the step's transmission is at the step's own flows, as ContamX computes it. Air
    crossing a UVGI filter against its path's direction gets ContamX's fixed dose of 1 J/m2
    (`UVGIFilter`), with one `ContamCompatibilityWarning` per filter.
    """
    amb = dict(project.ambient_conditions)
    if ambient:
        amb.update({k: v for k, v in ambient.items() if k in ("Ta", "Pb", "Ws", "Wd")})
    net = project.net
    T = net.node_attr("T0")
    T[net.node_index(project.ambient)] = amb["Ta"]
    rho = amb["Pb"] / (R_AIR * T)
    volumes = net.node_attr("volume", default=0.0)
    check_flow_balanced(net, project.laws, project.flow_balanced, where="prj")
    # The zones only: a duct junction's air-mass change is not part of the option, and an
    # air handler's plenum is not a node of the airflow solve.
    zones = set(project.zones) - set(project.flow_balanced)
    zone_nodes = [
        i for i, name in enumerate(net.nodes) if name in zones and volumes[i].item() > 0.0
    ]
    zone_mass_change = project.run_control is not None and project.run_control.zone_mass_change
    # The zone air-mass change source exists only when the project asks for it and there is a
    # zone to carry it (an empty node set has no air mass to change).
    storage = (
        [ZoneAirMassChange(zone_nodes, volumes[zone_nodes])]
        if zone_mass_change and zone_nodes
        else []
    )
    air = KirchhoffLayer(
        net,
        "air",
        project.laws,
        boundary=[project.ambient, *project.flow_balanced],
        quantity="pressure",
        unit="Pa",
        flow_unit="kg/s",
        storage=storage,
        scheme="backward_euler",
        fallback=("linear_guess",),
    )
    layers: dict = {"air": air}
    # UVGI filters: their transmission follows every airflow solve (`FilterTransmission`).
    flow_filters = [f for f in project.edge_filters.values() if f.depends_on_flow]
    no_contaminants = project.run_control is not None and project.run_control.contaminants == "none"
    if species and project.species and not no_contaminants:
        kinetics = None
        if project.zone_reactions:
            kinetics = reaction_kinetics(
                net,
                species=project.species,
                reactions=project.zone_reactions,
                ambient=project.ambient,
                flow_kinds=project.kinds,
            )
        transmission = None
        if project.edge_filters and not flow_filters:
            transmission = filter_transmission(
                net, project.kinds, project.species_records, project.edge_filters
            )
        x_initial = _initial_mass_fractions(project)
        # A duct junction without volume (its segments all of zero length, a fan's say) and a
        # zero-volume air-handler plenum hold no air: storage-free nodes, whose mass fraction
        # is the mix of what flows in.
        storage_free = [
            j for j in project.junctions if volumes[net.node_index(j)].item() == 0.0
        ] + project.storage_free
        layers["species"] = species_layer(
            net,
            ambient=project.ambient,
            flow_kinds=tuple(project.kinds),
            n_species=len(project.species),
            scheme=scheme,
            rho=rho,
            species_names=project.species,
            kinetics=kinetics,
            transmission=transmission,
            storage_free=storage_free,
        )
    cap_nodes = layers["species"].interior_idx if "species" in layers else None
    density = PrescribedTemperatureDensity(
        ambient_index=net.node_index(project.ambient), volumes=volumes, capacity_nodes=cap_nodes
    )
    closures: list = [density]
    if project.density_uses_zone_pressure or (zone_mass_change and cap_nodes is not None):
        # With `dodMdt` alone ContamX holds the contaminants' zone air MASS at the zone's
        # absolute pressure but the densities the flows see at Pb.
        closures.append(
            ZonePressureDensity(
                amb["Pb"],
                capacity_key="species.capacity" if cap_nodes is not None else None,
                capacity_nodes=cap_nodes,
                densities=project.density_uses_zone_pressure,
            )
        )
    if "species" in layers and project.sources:
        from noodl.apps.building_physics.sources import SpeciesSources, sources_from_project

        dt = project.run_control.time_step if project.run_control else 60.0
        closures.append(
            SpeciesSources(
                sources_from_project(project, dt=dt),
                species=[s.species for s in project.sources],
                layer=layers["species"],
                names=[f"source {s.nr}" for s in project.sources],
                heights=net.node_attr("z_ref"),
                g=project.g,
            )
        )
    if "species" in layers and any(o.generation for o in project.occupants):
        # Added to the species sources like `SpeciesSources`; the presence and schedule
        # multipliers it reads are among the project's inputs.
        closures.append(OccupantGeneration(project.occupants, layer=layers["species"]))
    if "species" in layers:
        # The occupants who only breathe: their exposure needs air where they are, refused
        # by name here rather than at the end of a run.
        for o in project.occupants:
            if not o.generation:
                _occupant_nodes(o, layers["species"], "project_to_model", "breathe")
    closures.extend(project.closures)
    # The head terms (stack, wind): after every closure that writes a driver they read.
    if project.heads:
        closures.append(EdgeHeads(air, project.heads))
    coupling: dict = {}
    if "species" in layers and flow_filters:
        # Last among the closures: it reads the densities and temperatures the others write.
        # Each pass of the iterated coupling is fed the previous pass's flows, so the step
        # converges on the transmission at its own flows.
        closures.append(
            FilterTransmission(
                net,
                project.kinds,
                project.species_records,
                project.edge_filters,
                airflow=air,
                on_reverse=_warn_reverse_uvgi,
            )
        )
        coupling = dict(
            coupling="iterate",
            iterate_tol={"air": UVGI_PRESSURE_TOL},
            iterate_flow_tol={"air": UVGI_FLOW_TOL},
        )
    drivers = {
        "air.phi_boundary": torch.zeros(1 + len(project.flow_balanced), dtype=F64),
        "T": T.clone(),
        "P_ref": torch.tensor(amb["Pb"], dtype=F64),
        # Initial values, for code that reads them outside a step (`noodl.couple`'s
        # mass-fraction conversions); every step recomputes them from "T" and "P_ref".
        "rho": rho,
        "rho_amb": rho[net.node_index(project.ambient)],
        "V_met": torch.tensor(amb["Ws"], dtype=F64),
        "theta_w": torch.tensor(amb["Wd"], dtype=F64),
        "time": torch.tensor(0.0, dtype=F64),
    }
    if "species" in layers and project.sources:
        drivers["species.source_multiplier"] = torch.ones(len(project.sources), dtype=F64)
    if project.control_plan is not None:
        # A new network for every model (one network serves one model), first among the
        # closures: what it writes ("T", multipliers) is what the others read. A model without
        # a species layer has no source multipliers to write, as for the source schedules.
        plan = project.control_plan
        actuations = [
            a for a in plan.actuations if "species" in layers or not a.key.startswith("species.")
        ]
        names = tuple(drivers)
        closures.insert(
            0,
            control_network(
                plan,
                project.control_nodes,
                actuations=actuations,
                reading=lambda node: _sensor_reading(project, layers, names, node),
            ),
        )
    for closure in closures:
        if isinstance(closure, ControlNetwork):
            closure.resolve(net, layers, tuple(drivers))
    check_head_order(closures)
    model = Model(net, layers, closures=closures, **coupling)
    state: dict = {}
    if "species" in layers:
        K = len(project.species)
        if project.ambient_mass_fractions is not None:
            drivers["species.x_boundary"] = project.ambient_mass_fractions.reshape(1, -1).clone()
        else:
            drivers["species.x_boundary"] = torch.zeros(1, K, dtype=F64)
        state["species.x"] = x_initial
    for closure in closures:
        if isinstance(closure, ControlNetwork):
            # Not evaluated yet: it writes nothing until `simulate` evaluates it, so the
            # capacities below are at the drivers as the schedules leave them.
            state.update(closure.initial_state())
            drivers.update(closure.initial_drivers())
    # The inputs the airflow elements and head terms read themselves, declared for
    # `model.refs.inputs` and `Model.check`.
    model.input_specs = {
        "V_met": dict(description="wind speed at the meteorological station", unit="m/s"),
        "theta_w": dict(
            description="wind direction, as CONTAM's weather file gives it", unit="deg"
        ),
    }
    for kind, n_e in project.multiplier_edges.items():
        drivers[f"flow_multiplier.{kind}"] = torch.ones(n_e, dtype=F64)
        model.input_specs[f"flow_multiplier.{kind}"] = dict(
            description="flow multiplier of each edge (a schedule or control)",
            unit="-",
            over=("edges", kind),
        )
    for kind, n_e in project.air_handler_edges.items():
        # Declared by the air handler's closure.
        drivers[f"flow_multiplier.{kind}"] = torch.ones(n_e, dtype=F64)
        drivers[f"outdoor_air_fraction.{kind}"] = torch.tensor(1.0, dtype=F64)
    for kind, n_e in project.speed_edges.items():
        drivers[f"fan_speed.{kind}"] = torch.ones(n_e, dtype=F64)
        model.input_specs[f"fan_speed.{kind}"] = dict(
            description="speed of each fan relative to its rated speed (a schedule or "
            "control); below the fan's off ratio it is stopped",
            unit="-",
            over=("edges", kind),
        )
    if project.terminal_openings:
        key = "terminal_opening.duct_terminal"
        drivers[key] = torch.ones(project.terminal_openings, dtype=F64)
        model.input_specs[key] = dict(
            description="opening of each duct terminal (1 open, 0 closed: its loss "
            "coefficient rises by (1 - S) / S)",
            unit="-",
            over=("edges", "duct_terminal"),
        )
    for kind, value in project.constant_wind_pressure.items():
        drivers[f"wind_pressure.{kind}"] = value.clone()
        model.input_specs[f"wind_pressure.{kind}"] = dict(
            description="constant wind pressure on each edge, on its ambient side",
            unit="Pa",
            over=("edges", kind),
        )
    if project.inputs and project.run_control is not None:
        drivers = apply_inputs(
            drivers,
            bind_inputs(model, project.inputs_for(model)),
            0.0,
            project.run_control.steady_calendar(),
        )
        rho_now = density(state, drivers)
        drivers["rho"], drivers["rho_amb"] = rho_now["rho"], rho_now["rho_amb"]
    state.update(model.initial_capacities(state, drivers))
    model.driver_template = _clone_drivers(drivers)
    return model, state, drivers


_SENSED_EDGES = {2: "path", 4: "duct segment", 6: "terminal"}


def _sensor_reading(project: Project, layers: dict, drivers: tuple[str, ...], node: PrjControlNode):
    """A sensor node's reading (fields `offset scale tau oldsig source type measure X Y relHt
    units species`). Type 1 zone, 3 junction: measure 0 mass fraction (kg/kg), 1 temperature
    (K), 4 gauge pressure (Pa); type 2 path, 4 duct segment, 6 terminal: measure 2 flow
    (kg/s), 3 pressure difference (Pa). Source -1 is the ambient."""
    d = node.data
    source, kind, measure, species = int(d[4]), int(d[5]), int(d[6]), d[11]
    where = f"prj: {node.label}"
    if kind in (1, 3):
        what = "zone" if kind == 1 else "junction"
        if source == -1:
            name = project.ambient
        elif kind == 1:
            name = project.zone_nr_to_name.get(source)
        else:
            name = project.junction_nr_to_name.get(source)
        if name is None:
            raise ValueError(f"{where} senses {what} {source}, which the project does not have")
        if measure == 0:
            if "species" not in layers or species not in project.species:
                raise ValueError(
                    f"{where} senses species {species!r}, which the model does not carry"
                )
            k = project.species.index(species)
            if name == project.ambient:
                return DriverReading("species.x_boundary", (0, k))
            reading = node_mass_fraction(name, species)
            try:
                reading.resolve(project.net, layers, drivers)
            except (KeyError, IndexError) as exc:
                raise ValueError(
                    f"{where} senses the mass fraction at {what} {source}: {exc.args[0]}"
                ) from exc
            return reading.resolved
        if measure in (1, 4):
            reading = node_temperature(name) if measure == 1 else node_pressure(name)
            reading.resolve(project.net, layers, drivers)
            return reading.resolved
        if measure == 5:
            raise ValueError(f"{where}: occupancy and exposure sensors are not supported")
        raise ValueError(f"{where}: a {what} sensor of measure {measure} is not supported")
    if kind in _SENSED_EDGES:
        what = _SENSED_EDGES[kind]
        try:
            column, sign = project.sensed_edge(kind, source)
        except ValueError as exc:
            raise ValueError(f"{where} senses {what} {source}: {exc}") from exc
        key = {2: "air.q", 3: PRESSURE_DIFFERENCE}.get(measure)
        if key is None:
            raise ValueError(f"{where}: a {what} sensor of measure {measure} is not supported")
        return StateReading(key, (column,), factor=sign)
    what = "an exposure" if kind == 5 else "unknown"
    raise ValueError(f"{where}: sensor type {kind} ({what}) is not supported")


def _pressure_coupling(model: Model, where: str) -> tuple[str | None, str]:
    """The potential a closure needs at the solve's own value, and the couplings that need
    it: `ZonePressureDensity` (its `key`) and every closure with `reads_solved_pressure`
    (its `pressure_key`, default "air.phi"). (None, "") when there is none. Closures that
    read different potentials are refused by name: one fixed point feeds back one key."""
    keys: dict[str, list[str]] = {}
    for c in model.closures:
        if isinstance(c, ZonePressureDensity):
            what = "the zone densities" if c.densities else "the contaminants' zone air mass"
            keys.setdefault(c.key, []).append(what)
        elif getattr(c, "reads_solved_pressure", False):
            key = getattr(c, "pressure_key", "air.phi")
            keys.setdefault(key, []).append(f"the pressure reader {type(c).__name__}")
    if not keys:
        return None, ""
    if len(keys) > 1:
        raise ValueError(
            f"{where}: the closures that need the solved pressure read different potentials: "
            + "; ".join(f"{', '.join(v)} read {k!r}" for k, v in keys.items())
            + "; one fixed point feeds back one potential"
        )
    ((key, couplings),) = keys.items()
    return key, " and ".join(couplings)


def _refuse_idle_air_handlers(model: Model, state, drivers) -> None:
    """A steady contaminant solve has no value for an air-handler plenum that nothing passes
    through (a transient run holds it at its last value): refuse it, naming the handler."""
    for closure in model.closures:
        if not isinstance(closure, AirHandlerFlows):
            continue
        flows = closure(state, drivers)[closure.flow_key]
        for role, what in ((SUPPLY, "supply"), (RETURN, "return")):
            total = (flows * (closure.roles == role).to(flows.dtype)).sum(-1)
            if bool((total.detach() == 0).any()):
                raise ValueError(
                    f"prj.steady: air handler {closure.name!r}: nothing passes through its "
                    f"{what} plenum at the steady instant, so a steady contaminant solve "
                    f"has no value for that plenum (unsupported)"
                )


def _model_steady(model: Model, state, drivers, **solve_kwargs):
    """`model.steady`, with the steady instant's weather added to a transport layer's
    refusal of an undefined steady state: at the steady instant a building whose zones sit
    at the ambient temperature with no wind and no fan has no airflow at all."""
    try:
        return model.steady(state, drivers, **solve_kwargs)
    except UndefinedSteadyState as exc:
        context = []
        T = drivers.get("T")
        # `.get`: a layer this model does not name (a refusal raised elsewhere) loses only
        # the temperatures from the message, never the refusal itself.
        layer = model.transport.get(exc.layer)
        if T is not None and layer is not None:
            T = torch.as_tensor(T).detach()
            ambient = T[..., layer.boundary_idx].flatten().unique().tolist()
            zones = T[..., layer.interior_idx]
            context.append(
                f"ambient temperature Ta = {_values(ambient)} K, zone "
                f"temperatures {zones.min().item():g} to {zones.max().item():g} K"
            )
        if drivers.get("V_met") is not None:
            ws = torch.as_tensor(drivers["V_met"]).detach().flatten().unique().tolist()
            context.append(f"wind speed Ws = {_values(ws)} m/s")
        if not context:
            raise
        raise UndefinedSteadyState(
            f"{exc}. prj.steady: at the steady instant the {', '.join(context)}",
            layer=exc.layer,
            nodes=exc.nodes,
        ) from exc


def _values(values: list[float]) -> str:
    return " ".join(f"{v:g}" for v in values)


def steady(
    model: Model, state, drivers, *, rtol: float = 1e-12, max_iter: int = 10, **solve_kwargs
):
    """`model.steady`, repeated to a fixed point when the model carries a
    `ZonePressureDensity` closure (a `.prj` with `densZP = 1`, or with `dodMdt = 1`, whose
    zone air mass alone carries the zone pressure) or a closure that reads the solved
    pressure (`reads_solved_pressure`, e.g. a pressure-driven source, on the potential its
    `pressure_key` names; closures reading different potentials are refused); one call
    otherwise.
    Such a reader does not feed back into the airflow, so without `ZonePressureDensity` one
    extra pass suffices.

    Each pass feeds the previous pass's `"air.phi"` back to the closure. The loop stops when
    no node pressure moves by more than `rtol * Pb` -- a relative change in density of
    `rtol` -- and raises if that has not happened within `max_iter` passes. The map
    contracts by about `g dz rho / Pb` per pass (~1e-4 for a storey-high opening), so two or
    three passes reach float64 precision. The loop is `Model.fixed_point`: the returned
    state is differentiated at its fixed point (implicit adjoint), not through the unrolled
    passes.

    A zone (or a group of zones) that no air leaves at the steady instant has no steady
    contaminant state: `UndefinedSteadyState`, naming it and giving the instant's ambient
    temperature, zone temperatures and wind speed.
    """
    if max_iter < 1:
        raise ValueError(f"prj.steady: max_iter must be at least 1, got {max_iter!r}")
    if "species" in model.transport:
        _refuse_idle_air_handlers(model, state, drivers)
    zp = [c for c in model.closures if isinstance(c, ZonePressureDensity)]
    key, cause = _pressure_coupling(model, "prj.steady")
    out = _model_steady(model, state, drivers, **solve_kwargs)
    if key is None:
        return out
    Pb = zp[0].Pb if zp else 101325.0
    return model.fixed_point(
        lambda z: _model_steady(model, {**state, key: z[key]}, drivers, **solve_kwargs),
        out,
        watch=[key],
        tol=rtol * Pb,
        max_passes=max_iter,
        where=f"prj.steady: the zone pressures fed back to {cause}",
    )
