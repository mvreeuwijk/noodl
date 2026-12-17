"""A documented SWMM 5 `.inp` subset.

READ: `[TITLE]`, `[OPTIONS]` (`FLOW_UNITS` CFS, GPM, MGD, CMS, LPS or MLD; see Units below),
`[JUNCTIONS]` (invert, MaxDepth, InitDepth, SurDepth, Aponded), under DYNWAVE `[DIVIDERS]` (a
divider is a plain junction there, `_divider`), `[OUTFALLS]` (FREE, NORMAL, FIXED, TIDAL and
TIMESERIES, with their flap gate), `[CONDUITS]` (with InitFlow and MaxFlow), `[XSECTIONS]`
(`CIRCULAR`, and under DYNWAVE every other SWMM shape but `DUMMY` and `STREET`, with `inp_xsect`;
barrels and the culvert code), `[TRANSECTS]` (DYNWAVE; the `IRREGULAR` sections), `[LOSSES]` (the
flap gate and, under DYNWAVE, the entry, exit and average loss coefficients and the seepage
rate),
`[INFLOWS]` (`FLOW` inflows from a time series, a baseline and a baseline pattern;
constant `CONCEN` pollutant baselines), `[TIMESERIES]` (inline and `FILE`), `[PATTERNS]`,
`[DWF]` (flow; see Inflows below), `[POLLUTANTS]`, and under
DYNWAVE `[STORAGE]` (FUNCTIONAL, TABULAR and the closed shapes CYLINDRICAL, CONICAL,
PARABOLIC (also spelled PARABOLOID), PYRAMIDAL, with SurDepth, the evaporation factor Fevap and the
exfiltration Ksat or suction head, Ksat and IMDmax) with the `[CURVES]` of type STORAGE that its
TABULAR units name, and
`[ORIFICES]`, `[WEIRS]` and `[OUTLETS]` (their `[XSECTIONS]` openings and RATING curves;
`_regulators`), `[PUMPS]` (curves of type PUMP1-PUMP5, `inp_controls.read_pumps`) and
`[CONTROLS]` (rule-based controls with their CONTROL curves and time series, `RULE_STEP`,
`inp_controls.read_controls`). The `[CURVES]` of type SHAPE give the `CUSTOM` sections their
width curves.
InitDepth,
InitFlow, MaxFlow, flap gates and barrels are dynamic-wave physics: under STEADY or KINWAVE
routing a non-zero or gated value is refused by name rather than skipped.
`FLOW_ROUTING` is STEADY, KINWAVE or DYNWAVE; DYNWAVE also reads `ROUTING_STEP`,
`INERTIAL_DAMPING`, `NORMAL_FLOW_LIMITED`, `SURCHARGE_METHOD`, `MIN_SURFAREA`,
`HEAD_TOLERANCE`, `MAX_TRIALS` and `MIN_SLOPE` into `DynamicWaveOptions`.
The network uses SWMM's own tabulated circular section
(``geometry="tabulated"``, `xsect_tables.py`; the other shapes `xsect_shapes.py`) unless
``geometry="analytic"`` is passed (circles only).
`[RAINGAGES]` is ignored when no `[SUBCATCHMENTS]` (or `[HYDROGRAPHS]`, `[RDII]`) uses a gage.
A file with `[SUBCATCHMENTS]`, `[HYDROGRAPHS]` or `[RDII]` also gets its hydrology --
`[RAINGAGES]`, `[SUBAREAS]`,
`[INFILTRATION]`, `[EVAPORATION]` and `[ADJUSTMENTS]`, read by `inp_hydrology.read_hydrology`
(SWMM's runoff, `runoff.py`) -- as `SewerNetwork.inflows`, a `runoff.RunoffInflows` that adds
the runoff of the subcatchments, and the RDII of the unit hydrographs (`rdii.py`, read by
`inp_rdii.read_rdii`: `[HYDROGRAPHS]`, `[RDII]`), to the lateral inflows below.
Lines before the first section header are `[TITLE]` text, as SWMM reads them (input.c:174);
a version-control merge-conflict marker anywhere is refused (`_check_conflict_markers`).
IGNORED because no conduit or node ever references them: `[EVAPORATION]` and `[ADJUSTMENTS]`
without `[SUBCATCHMENTS]` (read, by `inp_hydrology.read_climate`, only when a conduit seeps or is
open, or a storage unit has an evaporation factor or an exfiltration: the climate of the
conduit and storage losses, `losses.py`; under STEADY or KINWAVE a rate that can be positive
over an open conduit cannot arise: only DYNWAVE reads an open section), `[REPORT]`,
`[TAGS]`, `[MAP]`, `[COORDINATES]`.

REFUSED BY NAME, because skipping them would silently change the physics:
`[STORAGE]`, `[ORIFICES]`, `[WEIRS]`, `[OUTLETS]`, `[PUMPS]`, `[CONTROLS]` and `[DIVIDERS]` under
STEADY or KINWAVE, `[CURVES]` of any type but STORAGE, RATING, TIDAL, SHAPE, DIVERSION,
PUMP1-PUMP5 and CONTROL, `[LID_USAGE]`,
`IGNORE_ROUTING YES`, `FLOW_ROUTING NONE`, `SKIP_STEADY_STATE YES`, roadway weirs, weir
coefficient curves, `[FILES]` `USE HOTSTART`, `USE INFLOWS`, `USE RDII` and `USE RUNOFF`
(`SAVE` lines are harmless and ignored), and any other section carrying content. A conduit with a
positive seepage rate, a non-circular section, a culvert code, a
non-zero entry, exit or average loss coefficient or more than one barrel under STEADY or
KINWAVE.

Inflows (`inflows.py` has SWMM's rules): `[INFLOWS]` ``Node FLOW Series Type Mfactor Sfactor
Baseline Pattern`` is ``Sfactor * series(t) + Baseline * pattern(t)`` (SWMM ignores Mfactor
for a flow), `[DWF]` ``Node FLOW Average Pat1..Pat4`` the average times the monthly, daily and
hourly or weekend factors, on the calendar of `START_DATE` and `START_TIME`. A file with
a time series, a pattern or patterned dry-weather flow gets ``SewerNetwork.inflows`` (an
`InflowSchedule`; ``schedule.driver(list(model.net.nodes))`` is the ``inflow(t)`` of
`simulate_dynamic_wave`, which uses it when given no ``inflow``); each node's
`Manhole.inflow` is then its value at the start of the run. A pollutant inflow must be a
constant `CONCEN` (or `CONCENTRATION`) baseline with Mfactor 1; a pollutant with a time series
or pattern, a `MASS` inflow, a pollutant `[DWF]` line and a non-zero Cdwf with a `[DWF]`
flow are refused. A `[TIMESERIES]` no inflow or outfall names is not read. A `TIMESERIES`
outfall takes its stage from its series (`Outfall.stage_series`, m).

DYNWAVE reads `VARIABLE_STEP` (the Courant factor; absent means SWMM's default 0.75,
project.c:854) and `MINIMUM_STEP`, and clips `ROUTING_STEP` to `WET_STEP` (default 300 s)
as SWMM does (project.c:246-250) and `LENGTHENING_STEP` (conduit lengthening, with the file's own
ROUTING_STEP, as SWMM validates conduits before it lowers the step to WET_STEP). It
reads `ALLOW_PONDING` (YES or NO, as SWMM's keyword test) for every routing: YES makes a
junction or divider with a non-zero Aponded pond (`Manhole.ponded_area`), under DYNWAVE only;
with STEADY or KINWAVE and an Aponded it is refused by name, with the line. A TIDAL outfall
reads its `[CURVES]` TIDAL curve (`Outfall.tide`, hours and stage elevations). A TIMESERIES
outfall's series is read (values to m) as `Outfall.stage_series`, the default of the
`outfall_stage` argument of the model builder, held at its ends as SWMM does (node.c:1457);
a negative conduit offset is 0, as in SWMM (link.c:498-502, 1057-1067).

A conduit the reader reverses (adverse, below) has its `InitFlow` sign flipped and its flap
gate recorded as reversed (`Pipe.flap_gate_reversed`), as SWMM does (`conduit_reverse`,
link.c:1189-1190 and `Link.direction`).

Slope. SWMM defines `S0 = dy / dx` with `dx = sqrt(L^2 - dy^2)` (Ref. Man. Vol. II
Eq. 2-1/2-2), so the reader uses the 3-D chord, not `dy / L`. A conduit is normalised
upstream to downstream from the two end elevations (node invert plus that end's offset),
and one with zero or adverse fall is refused by name. Under DYNWAVE the slope follows SWMM's
`conduit_getSlope`: the fall is floored at `MIN_DELTA_Z` = 0.001 ft (0.0003048 m), `MIN_SLOPE`
floors the slope, and a conduit is reversed only when it is adverse (`z1 < z2`), so a flat one
keeps the file's orientation. Offsets are kept on the pipe (`inlet_offset`, `outlet_offset`,
m above the end node's invert) and swap with the ends on a reversal.

Units. Everything is converted to SI (m, m3/s, s) at read time, with SWMM's own factors
(`unit_factors`: its constants, rounded as its units.c has them, e.g. 0.02832 m3/s per
cfs; `FLOW_UNITS` absent means SWMM's default, CFS). CFS, GPM and MGD are the US
system (lengths in ft), CMS, LPS and MLD the SI system (lengths in m); a length is converted by
the system (0.3048 m per ft), a flow by the flow unit, an area by the length squared.
Converted: the junction, storage and outfall elevations and depths, the fixed and the tidal
stage, conduit lengths, offsets and diameters (the lengths among a section's Geom1..Geom4,
`xsect_spec.LENGTH_FIELDS`, and a transect's stations and elevations), regulator openings
(Geom1, Geom2), the orifice,
weir and outlet crest heights, STORAGE curves (depth m, area m2), RATING curves (depth or head
m, flow m3/s), TIDAL curves (stage m), FUNCTIONAL storage (``A = a1 y^a2 + a0``: ``a1`` goes
with length^(2 - a2), ``a0`` with length^2), the CYLINDRICAL, CONICAL, PARABOLOID and PYRAMIDAL
lengths, initial and maximum conduit flows, constant `FLOW` baselines, `MIN_SURFAREA` (an area)
and `HEAD_TOLERANCE` (a length), the `[INFLOWS]` and `[DWF]` flows. A FUNCTIONAL outlet
``q = a h^b`` converts as ``a * flow / length^b``, and a weir's discharge coefficients
(``Q = Cd L h^1.5``, ``Cd2 h^2.5``) of a US
file from ft^0.5/s to the m^0.5/s of the SI system by SWMM's own ``M3perFT3 / ft^2.5`` (the
SI system, whatever its flow unit, takes them as they are). Not converted:
Manning n, slopes, side slopes, orifice discharge coefficients, end contractions, `MIN_SLOPE`
(percent), times and concentrations.
"""

from __future__ import annotations

import dataclasses
import datetime
import math
from pathlib import Path

from noodl.apps.inpfile import as_float, read_sections, require_fields
from noodl.apps.sewer.dynwave import DynamicWaveOptions
from noodl.apps.sewer.inflows import (
    DryWeatherInflow,
    ExternalInflow,
    InflowSchedule,
    TimePattern,
    TimeSeries,
    parse_clock,
    parse_date,
    patterns_from_lines,
    read_series_file,
    series_from_entries,
    start_datetime,
    timeseries_entries,
    tokens,
)
from noodl.apps.sewer.inp_controls import read_controls, read_pumps
from noodl.apps.sewer.inp_hydrology import HYDROLOGY_SECTIONS, read_climate, read_hydrology
from noodl.apps.sewer.inp_xsect import read_transects, read_xsect
from noodl.apps.sewer.network import (
    Exfiltration,
    Manhole,
    Orifice,
    Outfall,
    Outlet,
    Pipe,
    SewerNetwork,
    Weir,
)
from noodl.apps.sewer.runoff import UCF_RAINDEPTH, UCF_RAINFALL, RunoffInflows
from noodl.apps.sewer.storage import validate_storage_curve
from noodl.apps.sewer.structures import M3_PER_FT3
from noodl.apps.sewer.xsect_spec import Xsect
from noodl.apps.sewer.xsect_tables import LCF, QCF

#: link.c `MIN_DELTA_Z`: the smallest fall SWMM uses for a conduit slope, 0.001 ft in m.
MIN_DELTA_Z = 0.001 * 0.3048
#: SWMM's default `WET_STEP`, s (project.c:864).
DEFAULT_WET_STEP = 300.0
_DYNWAVE_KEYS = (
    "ROUTING_STEP",
    "WET_STEP",
    "VARIABLE_STEP",
    "MINIMUM_STEP",
    "LENGTHENING_STEP",
    "MIN_SURFAREA",
    "HEAD_TOLERANCE",
    "MAX_TRIALS",
    "MIN_SLOPE",
    "INERTIAL_DAMPING",
    "NORMAL_FLOW_LIMITED",
    "SURCHARGE_METHOD",
    "FORCE_MAIN_EQUATION",
)
_DAMPING = {"NO": "none", "NONE": "none", "PARTIAL": "partial", "FULL": "full"}
_NORMAL_FLOW = {
    "NO": "none",
    "NONE": "none",
    "NEITHER": "none",
    "SLOPE": "slope",
    "FROUDE": "froude",
    "BOTH": "both",
}


#: SWMM 5.2.4's own constants (units.c, read from the engine): user flow units per cfs (`Qcf`)
#: by `FLOW_UNITS` keyword. They are SWMM's rounded values, not the exact ones: its CMS is
#: 0.02832 m3 per cfs (exact: 0.028316847), so an exact LPS or MLD conversion would disagree
#: with SWMM by 1e-4. noodl's SI flow is SWMM's CMS (`xsect_tables.QCF`), so a flow in
#: `FLOW_UNITS` converts by ``QCF / Qcf``, which is 1 for CMS.
_QCF_PER_CFS = {
    "CFS": 1.0,
    "GPM": 448.831,
    "MGD": 0.64632,
    "CMS": 0.02832,
    "LPS": 28.317,
    "MLD": 2.4466,
}
#: The US system (CFS, GPM, MGD) measures lengths in ft (`LCF` m), the SI system (CMS, LPS,
#: MLD) in m.
_US_UNITS = ("CFS", "GPM", "MGD")
#: `FLOW_UNITS` keyword -> (m per length unit, m3/s per flow unit).
_FLOW_UNITS = {
    name: (LCF if name in _US_UNITS else 1.0, QCF / per_cfs)
    for name, per_cfs in _QCF_PER_CFS.items()
}


def unit_factors(flow_units: str) -> tuple[float, float]:
    """`(length, flow)` for the SWMM `FLOW_UNITS` keyword `flow_units`: the metres per length
    unit (0.3048 for the US system CFS, GPM and MGD, 1 for CMS, LPS and MLD) and the m3/s per
    flow unit, SWMM's own conversion. An area converts with ``length**2``. Raises
    ValueError for an unknown keyword."""
    try:
        return _FLOW_UNITS[flow_units.upper()]
    except KeyError:
        raise ValueError(
            f"FLOW_UNITS must be one of {sorted(_FLOW_UNITS)}, got {flow_units!r}"
        ) from None


def _seconds(line, path) -> float:
    """An `[OPTIONS]` time in seconds: plain seconds, or `HH:MM:SS` / `HH:MM` (SWMM accepts
    both)."""
    text = line.fields[1]
    if ":" not in text:
        return as_float(line, 1, line.fields[0], path)
    try:
        parts = [float(x) for x in text.split(":")]
    except ValueError:
        parts = []
    if len(parts) not in (2, 3):
        raise ValueError(f"{path}: line {line.number}: bad time {text!r} for {line.fields[0]}")
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60.0 + part
    return seconds * 60.0 if len(parts) == 2 else seconds


_IGNORED = {
    "TITLE",
    "EVAPORATION",
    "REPORT",
    "TAGS",
    "MAP",
    "COORDINATES",
    "VERTICES",
    "POLYGONS",
    "SYMBOLS",
    "LABELS",
    "BACKDROP",
    "PROFILES",
    "END",
}
_READ = {
    "OPTIONS",
    "JUNCTIONS",
    "OUTFALLS",
    "CONDUITS",
    "XSECTIONS",
    "LOSSES",
    "INFLOWS",
    "POLLUTANTS",
    "STORAGE",
    "CURVES",
    "ORIFICES",
    "WEIRS",
    "OUTLETS",
    "TIMESERIES",
    "PATTERNS",
    "DWF",
    "FILES",
    "TRANSECTS",
    "DIVIDERS",
    "PUMPS",
    "CONTROLS",
}
#: `[FILES]` ``USE`` kinds that change the physics (a hot-start state, interface inflows, RDII
#: or runoff flows): refused. ``USE RAINFALL`` only feeds ``FILE`` rain gages, which are refused.
_REFUSED_FILES = {
    "HOTSTART": "the initial state",
    "INFLOWS": "interface inflows",
    "RDII": "RDII flows",
    "RUNOFF": "runoff flows",
}
#: SWMM's default start of the simulation clock (project.c)
DEFAULT_START = start_datetime(datetime.date(2004, 1, 1), 0.0)
#: The regulator sections, read under DYNWAVE only.
_REGULATORS = ("ORIFICES", "WEIRS", "OUTLETS")
#: SWMM's [WEIRS] types (keywords.c:157 `WeirTypeWords`) -> `Weir.kind`; ROADWAY is refused.
_WEIR_KINDS = {
    "TRANSVERSE": "transverse",
    "SIDEFLOW": "sideflow",
    "V-NOTCH": "v_notch",
    "TRAPEZOIDAL": "trapezoidal",
}
#: The opening shape each weir kind takes (link.c:2111-2133).
_WEIR_XSECT = {
    "transverse": "RECT_OPEN",
    "sideflow": "RECT_OPEN",
    "v_notch": "TRIANGULAR",
    "trapezoidal": "TRAPEZOIDAL",
}
#: SWMM's [STORAGE] shape keywords (keywords.c:108 `RelationWords`)
_STORAGE_SHAPES = (
    "TABULAR",
    "FUNCTIONAL",
    "CYLINDRICAL",
    "CONICAL",
    "PARABOLIC",
    "PARABOLOID",
    "PYRAMIDAL",
)
#: The curve types the reader keeps: the pump curves (`pumps.py`) and the CONTROL curves of
#: rule actions (`controls.py`) join the storage, rating, tidal and shape curves.
_READ_CURVES = (
    "STORAGE",
    "RATING",
    "TIDAL",
    "SHAPE",
    "DIVERSION",
    "PUMP1",
    "PUMP2",
    "PUMP3",
    "PUMP4",
    "PUMP5",
    "CONTROL",
)
#: SWMM's curve types (keywords.c `CurveTypeWords`)
_CURVE_TYPES = (
    "STORAGE",
    "DIVERSION",
    "TIDAL",
    "RATING",
    "CONTROL",
    "SHAPE",
    "WEIR",
    "PUMP1",
    "PUMP2",
    "PUMP3",
    "PUMP4",
    "PUMP5",
)


def read_swmm_inp(
    path, *, geometry: str = "tabulated"
) -> tuple[SewerNetwork, dict[str, dict[str, float]], dict[str, dict]]:
    """`(network, {node: {pollutant: kg/m3}}, {pollutant: {...}})` for `path`.

    `geometry` defaults to ``"tabulated"``: a network read from a SWMM file is read to reproduce
    SWMM, so its conduits use SWMM 5.2's own tabulated circular section
    (`noodl.apps.sewer.xsect_tables`). Pass ``geometry="analytic"`` for the exact circle.

    Alias: ``geometry="swmm"`` for ``"tabulated"`` (SWMM).
    """
    path = Path(path)
    sections = read_sections(path, leading="TITLE")  # input.c:174: the pass starts in TITLE
    _check_conflict_markers(sections, path)
    hydro = bool(
        sections.get("SUBCATCHMENTS") or sections.get("HYDROGRAPHS") or sections.get("RDII")
    )
    for name, lines in sections.items():
        if name in _READ or name in _IGNORED or not lines:
            continue
        if name == "RAINGAGES" and not hydro:
            continue  # a gage feeds subcatchments (and RDII, refused as its own section)
        if hydro and name in HYDROLOGY_SECTIONS:
            continue  # read (or refused by name) by `read_hydrology`
        if name == "ADJUSTMENTS" and not hydro:
            continue  # read by `read_climate` under DYNWAVE, refused below otherwise
        raise ValueError(
            f"{path}: section [{name}] (line {lines[0].number}) is not part of the "
            f"documented subset and carries content; this reader models gravity conduits, "
            f"junctions, outfalls, regulators, storage and lateral inflows only"
        )

    routing = "KINWAVE"
    offsets = "DEPTH"
    flow_units = "CFS"  # SWMM's default (project.c)
    ponding = None  # the ALLOW_PONDING line, if YES
    rule_step = 0.0  # RULE_STEP: 0 evaluates the rules every routing step
    raw: dict[str, object] = {}
    opts: dict[str, tuple] = {}
    for line in sections.get("OPTIONS", []):
        key = line.fields[0].upper()
        if key in _DYNWAVE_KEYS:
            raw[key] = line  # parsed below, and only under DYNWAVE
        if key == "FLOW_UNITS":
            require_fields(line, 2, "FLOW_UNITS", path)
            flow_units = line.fields[1].upper()
            if flow_units not in _FLOW_UNITS:
                raise ValueError(
                    f"{path}: line {line.number}: FLOW_UNITS must be one of "
                    f"{sorted(_FLOW_UNITS)}, got {line.fields[1]!r}"
                )
        elif key == "ALLOW_PONDING":
            require_fields(line, 2, "ALLOW_PONDING", path)
            word = line.fields[1].upper()
            if word not in ("NO", "YES"):  # project.c:612, NoYesWords
                raise ValueError(
                    f"{path}: line {line.number}: ALLOW_PONDING must be YES or NO, got "
                    f"{line.fields[1]!r}"
                )
            ponding = line if word == "YES" else None
        elif key in _SKIPPING_OPTIONS:
            require_fields(line, 2, key, path)
            word = line.fields[1].upper()
            if word not in ("NO", "YES"):  # project.c:612, NoYesWords
                raise ValueError(
                    f"{path}: line {line.number}: {key} must be YES or NO, got {line.fields[1]!r}"
                )
            if word == "YES":
                raise ValueError(
                    f"{path}: line {line.number}: {key} YES {_SKIPPING_OPTIONS[key]}; set it to NO"
                )
        elif key == "FLOW_ROUTING":
            require_fields(line, 2, "FLOW_ROUTING", path)
            routing = line.fields[1].upper()
            if routing == "NONE":  # project.c:487
                raise ValueError(
                    f"{path}: line {line.number}: FLOW_ROUTING NONE skips flow routing "
                    f"altogether (SWMM's IgnoreRouting), which is not modelled"
                )
        elif key == "RULE_STEP":
            require_fields(line, 2, "RULE_STEP", path)
            rule_step = _seconds(line, path)
        elif key == "LINK_OFFSETS":
            require_fields(line, 2, "LINK_OFFSETS", path)
            offsets = line.fields[1].upper()
            if offsets not in ("DEPTH", "ELEVATION"):
                raise ValueError(
                    f"{path}: line {line.number}: LINK_OFFSETS must be DEPTH or ELEVATION"
                )

    dynamic = routing == "DYNWAVE"
    if not dynamic and not hydro and sections.get("ADJUSTMENTS"):
        raise ValueError(
            f"{path}: section [ADJUSTMENTS] (line {sections['ADJUSTMENTS'][0].number}) is not "
            f"part of the documented subset and carries content; this reader models gravity "
            f"conduits, junctions, outfalls, regulators, storage and lateral inflows only "
            f"(its evaporation and conductivity adjustments are read under dynamic-wave "
            f"routing, for the conduit and storage losses)"
        )
    lf, qf = unit_factors(flow_units)  # m per length unit, m3/s per flow unit
    start = _start_datetime(sections.get("OPTIONS", []), path)
    _check_files(sections.get("FILES", []), path)
    dynamic_wave = DynamicWaveOptions()
    min_slope = 0.0
    if dynamic:
        for key, line in raw.items():
            require_fields(line, 2, key, path)
            if key in ("ROUTING_STEP", "WET_STEP", "MINIMUM_STEP", "LENGTHENING_STEP"):
                opts[key] = (line, _seconds(line, path))
            elif key in (
                "VARIABLE_STEP",
                "MIN_SURFAREA",
                "HEAD_TOLERANCE",
                "MAX_TRIALS",
                "MIN_SLOPE",
            ):
                opts[key] = (line, as_float(line, 1, key, path))
            else:
                opts[key] = (line, line.fields[1].upper())
        for key, scale in (("HEAD_TOLERANCE", lf), ("MIN_SURFAREA", lf * lf)):
            if key in opts:
                opts[key] = (opts[key][0], opts[key][1] * scale)
        dynamic_wave = dataclasses.replace(
            _dynamic_wave_options(opts, path), allow_ponding=ponding is not None
        )
        min_slope = opts["MIN_SLOPE"][1] / 100.0 if "MIN_SLOPE" in opts else 0.0

    invert: dict[str, float] = {}
    manholes: list[Manhole] = []
    for line in sections.get("JUNCTIONS", []):
        require_fields(line, 2, "a junction", path)
        manhole = _junction(line, 2, path, lf)
        invert[manhole.name] = manhole.invert
        manholes.append(manhole)
    if sections.get("DIVIDERS"):
        if not dynamic:
            raise ValueError(
                f"{path}: section [DIVIDERS] (line {sections['DIVIDERS'][0].number}): flow "
                f"dividers are read under dynamic-wave routing only (FLOW_ROUTING DYNWAVE), "
                f"where SWMM routes them as plain junctions; under {routing} SWMM diverts "
                f"flow (node.c divider_getOutflow), which is not modelled"
            )
        link_ends = {
            line.fields[0]: line.fields[1:3]
            for key in _LINK_SECTIONS
            for line in sections.get(key, [])
            if len(line.fields) > 2
        }
        curve_names = {line.fields[0] for line in sections.get("CURVES", [])}
        for line in sections["DIVIDERS"]:
            manhole = _divider(line, link_ends, curve_names, path, lf)
            invert[manhole.name] = manhole.invert
            manholes.append(manhole)
    if ponding is not None and not dynamic:
        pond = next((m for m in manholes if m.ponded_area > 0.0), None)
        if pond is not None:
            raise ValueError(
                f"{path}: line {ponding.number}: ALLOW_PONDING YES with node {pond.name!r} "
                f"carrying a ponded area: under {routing} SWMM re-releases ponded water into "
                f"the next step's flow (flowrout.c:151-156), which is not modelled; ponding "
                f"is read under dynamic-wave routing only"
            )
    all_curves = _curves(sections.get("CURVES", []), path, lf, qf)
    tides = {name: pts for name, (kind, pts) in all_curves.items() if kind == "TIDAL"}
    curves = {name: pts for name, (kind, pts) in all_curves.items() if kind == "STORAGE"}
    ratings = {name: pts for name, (kind, pts) in all_curves.items() if kind == "RATING"}
    if sections.get("STORAGE") and not dynamic:
        raise ValueError(
            f"{path}: section [STORAGE] (line {sections['STORAGE'][0].number}): storage units "
            f"are read under dynamic-wave routing only (FLOW_ROUTING DYNWAVE); under "
            f"{routing} SWMM routes them by their volume, which is not modelled"
        )
    for line in sections.get("STORAGE", []):
        manhole = _storage_unit(line, curves, path, lf, flow_units in _US_UNITS)
        invert[manhole.name] = manhole.invert
        manholes.append(manhole)
    outfalls: list[Outfall] = []
    for line in sections.get("OUTFALLS", []):
        require_fields(line, 2, "an outfall", path)
        name = line.fields[0]
        elevation = as_float(line, 1, "the invert elevation", path) * lf
        invert[name] = elevation
        outfalls.append(_outfall(line, name, elevation, dynamic, tides, all_curves, path, lf))

    shapes: dict[str, float] = {}
    xsects: dict[str, Xsect | None] = {}
    barrel_count: dict[str, int] = {}
    gated: set[str] = set()
    losses: dict[str, tuple[float, float, float]] = {}
    seepage: dict[str, float] = {}
    culverts: dict[str, int] = {}
    conduit_names = {line.fields[0] for line in sections.get("CONDUITS", [])}
    for line in sections.get("LOSSES", []):
        require_fields(line, 4, "a loss entry", path)
        if line.fields[0] not in conduit_names:
            raise ValueError(
                f"{path}: line {line.number}: [LOSSES] names link {line.fields[0]!r}, "
                f"which is not a conduit in [CONDUITS]"
            )
        coefficients = []
        for i, what in (
            (1, "entry loss coefficient"),
            (2, "exit loss coefficient"),
            (3, "average loss coefficient"),
        ):
            value = as_float(line, i, f"the {what}", path)
            if value < 0.0:  # link.c:291-292
                raise ValueError(
                    f"{path}: line {line.number}: link {line.fields[0]!r} has a negative "
                    f"{what} {line.fields[i]}"
                )
            if value != 0.0 and not dynamic:
                raise ValueError(
                    f"{path}: line {line.number}: link {line.fields[0]!r} has a non-zero "
                    f"{what} {line.fields[i]}; local losses are modelled by dynamic-wave "
                    f"routing only (FLOW_ROUTING is {routing})"
                )
            coefficients.append(value)
        losses[line.fields[0]] = tuple(coefficients)
        if len(line.fields) > 5:
            rate = as_float(line, 5, "the seepage rate", path)
            if rate > 0.0 and not dynamic:  # a negative rate does nothing (link.c:1366)
                raise ValueError(
                    f"{path}: line {line.number}: link {line.fields[0]!r} has seepage rate "
                    f"{line.fields[5]}; conduit seepage is modelled by dynamic-wave routing "
                    f"only (FLOW_ROUTING is {routing})"
                )
            if rate > 0.0:  # in/hr or mm/hr to m/s, link.c:309
                seepage[line.fields[0]] = (
                    rate / UCF_RAINFALL[0 if flow_units in _US_UNITS else 1] * LCF
                )
        if len(line.fields) > 4:
            flap = line.fields[4].upper()
            if flap not in ("YES", "NO"):
                raise ValueError(
                    f"{path}: line {line.number}: link {line.fields[0]!r} flap gate must be "
                    f"YES or NO, got {line.fields[4]!r}"
                )
            if flap == "YES":
                gated.add(line.fields[0])
    regulator_names = {line.fields[0] for key in _REGULATORS for line in sections.get(key, [])}
    regulator_xsect: dict[str, object] = {}
    us = flow_units in _US_UNITS
    shape_curves = {name: pts for name, (kind, pts) in all_curves.items() if kind == "SHAPE"}
    transects = read_transects(sections.get("TRANSECTS", []), path, us=us) if dynamic else {}
    if sections.get("TRANSECTS") and not dynamic:
        raise ValueError(
            f"{path}: section [TRANSECTS] (line {sections['TRANSECTS'][0].number}): irregular "
            f"cross sections are modelled by dynamic-wave routing only (FLOW_ROUTING is "
            f"{routing})"
        )
    for line in sections.get("XSECTIONS", []):
        require_fields(line, 3, "a cross-section", path)
        if line.fields[0] in regulator_names:
            regulator_xsect[line.fields[0]] = line
            continue
        if line.fields[1].upper() != "CIRCULAR":
            if not dynamic:
                raise ValueError(
                    f"{path}: line {line.number}: link {line.fields[0]!r} has the "
                    f"{line.fields[1]!r} cross-section; only dynamic-wave routing models a "
                    f"shape other than CIRCULAR (FLOW_ROUTING is {routing})"
                )
            x = read_xsect(
                line,
                path,
                lf=lf,
                us=us,
                transects=transects,
                shape_curves=shape_curves,
                force_main_darcy=dynamic_wave.force_main_equation == "D-W",
            )
            xsects[line.fields[0]] = x
            shapes[line.fields[0]] = x.height
        else:
            shapes[line.fields[0]] = as_float(line, 2, "the diameter", path) * lf
            xsects[line.fields[0]] = None
        barrels = (
            as_float(line, 6, "the barrels", path)
            if (len(line.fields) > 6 and line.fields[1].upper() != "IRREGULAR")
            else 1.0
        )
        if barrels != int(barrels) or not 1 <= barrels <= 127:  # link.c:250-256
            raise ValueError(
                f"{path}: line {line.number}: link {line.fields[0]!r} has {line.fields[6]} "
                f"barrels; SWMM takes a whole number from 1 to 127"
            )
        if barrels != 1.0 and not dynamic:
            raise ValueError(
                f"{path}: line {line.number}: link {line.fields[0]!r} has {line.fields[6]} "
                f"barrels; only dynamic-wave routing models more than one"
            )
        barrel_count[line.fields[0]] = int(barrels)
        culvert = 0
        if len(line.fields) > 7 and line.fields[1].upper() != "IRREGULAR":
            code = as_float(line, 7, "the culvert code", path)
            if code < 0.0 or code != int(code):  # link.c:260-263
                raise ValueError(
                    f"{path}: line {line.number}: link {line.fields[0]!r} has the culvert "
                    f"code {line.fields[7]}; SWMM takes a whole number from 0"
                )
            if code and not dynamic:
                raise ValueError(
                    f"{path}: line {line.number}: link {line.fields[0]!r} has culvert code "
                    f"{line.fields[7]}; inlet control is modelled by dynamic-wave routing "
                    f"only (FLOW_ROUTING is {routing})"
                )
            culvert = int(code)
        culverts[line.fields[0]] = culvert

    pipes: list[Pipe] = []
    for line in sections.get("CONDUITS", []):
        require_fields(line, 5, "a conduit", path)
        name, node1, node2 = line.fields[0], line.fields[1], line.fields[2]
        length = as_float(line, 3, "the length", path) * lf
        roughness = as_float(line, 4, "the Manning n", path)  # not converted
        in_offset = (
            as_float(line, 5, "the inlet offset", path) * lf if len(line.fields) > 5 else 0.0
        )
        out_offset = (
            as_float(line, 6, "the outlet offset", path) * lf if len(line.fields) > 6 else 0.0
        )
        init_flow = (
            as_float(line, 7, "the initial flow", path) * qf if len(line.fields) > 7 else 0.0
        )
        max_flow = as_float(line, 8, "the maximum flow", path) * qf if len(line.fields) > 8 else 0.0
        if max_flow < 0.0:
            max_flow = 0.0  # dwflow.c:270 only acts on a positive limit
        for end in (node1, node2):
            if end not in invert:
                raise ValueError(
                    f"{path}: line {line.number}: conduit {name!r} names node {end!r}, "
                    f"which is in neither [JUNCTIONS] nor [OUTFALLS]"
                )
        if offsets != "DEPTH":
            # `Pipe` offsets are heights above the end node's invert in either mode.
            in_offset, out_offset = in_offset - invert[node1], out_offset - invert[node2]
        # A negative offset height is 0 (a warning in SWMM): link.c:498-502 `link_getOffsetHeight`
        # for LINK_OFFSETS ELEVATION, link.c:1057-1067 `conduit_validate` for DEPTH; the
        # slope below is taken from the clamped end elevations (link.c:1269).
        in_offset, out_offset = max(in_offset, 0.0), max(out_offset, 0.0)
        z1, z2 = invert[node1] + in_offset, invert[node2] + out_offset
        if name not in shapes:
            raise ValueError(
                f"{path}: line {line.number}: conduit {name!r} has no [XSECTIONS] entry"
            )
        xsect = xsects.get(name)
        factor = 1.0
        if xsect is not None and xsect.kind == "IRREGULAR":
            # link.c:1018-1022, 1098-1102, 1207-1212: the transect's main-channel n replaces
            # the conduit's, times sqrt(Lfactor); the length SWMM uses is the file's over it
            factor = xsect.transect.length_factor
            roughness = xsect.transect.n_channel * math.sqrt(factor)
            length = length / factor
        if dynamic:
            # link.c `conduit_getSlope`: floored fall, chord slope, MIN_SLOPE floor; reverse
            # only an adverse conduit (z1 < z2), so a flat one keeps the file's orientation.
            delta = max(abs(z1 - z2), MIN_DELTA_Z)
            slope = delta / length if delta >= length else delta / math.sqrt(length**2 - delta**2)
            slope = max(slope, min_slope)
            reverse = z1 < z2
            if reverse:
                node1, node2 = node2, node1
                in_offset, out_offset = out_offset, in_offset
            c_in, c_out, c_avg = losses.get(name, (0.0, 0.0, 0.0))
            if reverse:
                c_in, c_out = c_out, c_in  # link.c:1180-1183
            pipes.append(
                Pipe(
                    name,
                    node1,
                    node2,
                    length,
                    shapes[name],
                    roughness,
                    slope,
                    inlet_offset=in_offset,
                    outlet_offset=out_offset,
                    barrels=barrel_count[name],
                    max_flow=max_flow or None,
                    initial_flow=-init_flow if reverse else init_flow,  # link.c:1190
                    flap_gate=name in gated,
                    flap_gate_reversed=reverse,
                    xsect=xsect,
                    loss_inlet=c_in,
                    loss_outlet=c_out,
                    loss_average=c_avg,
                    transect_length_factor=factor,
                    culvert=culverts.get(name, 0),
                    seepage=seepage.get(name, 0.0),
                )
            )
            continue
        upstream, downstream, high, low = (
            (node1, node2, z1, z2) if z1 > z2 else (node2, node1, z2, z1)
        )
        if z1 <= z2:
            in_offset, out_offset = out_offset, in_offset
        fall = high - low
        if fall <= 0:
            raise ValueError(
                f"{path}: line {line.number}: conduit {name!r} has zero or adverse fall "
                f"({z1} -> {z2}); a gravity sewer pipe must fall"
            )
        if fall >= length:
            raise ValueError(
                f"{path}: line {line.number}: conduit {name!r} falls {fall} m over a "
                f"length of {length} m; the 3-D chord is undefined"
            )
        slope = fall / (length**2 - fall**2) ** 0.5
        pipes.append(
            Pipe(
                name,
                upstream,
                downstream,
                length,
                shapes[name],
                roughness,
                slope,
                inlet_offset=in_offset,
                outlet_offset=out_offset,
                barrels=barrel_count[name],
                max_flow=max_flow or None,
                initial_flow=init_flow if z1 > z2 else -init_flow,
                flap_gate=name in gated,
            )
        )

    regulators = _regulators(
        sections, regulator_xsect, ratings, invert, dynamic, offsets, routing, path, lf, qf
    )
    pumps = read_pumps(
        sections.get("PUMPS", []),
        curves=all_curves,
        nodes=set(invert),
        dynamic=dynamic,
        routing=routing,
        path=path,
        lf=lf,
    )
    link_kinds = {p.name: "conduit" for p in pipes}
    for kind, devices in (
        ("orifice", regulators["ORIFICES"]),
        ("weir", regulators["WEIRS"]),
        ("outlet", regulators["OUTLETS"]),
        ("pump", pumps),
    ):
        link_kinds.update({d.name: kind for d in devices})
    series_rows = _tseries(sections, path)
    read_series = _series_reader(sections, start, path, series_rows=series_rows)
    outfalls = [_with_stage_series(o, series_rows, start, lf, path) for o in outfalls]

    def control_series(name):
        try:
            return read_series(name)
        except KeyError:
            raise ValueError(f"time series {name!r} is not in [TIMESERIES]") from None

    controls = read_controls(
        sections.get("CONTROLS", []),
        links=link_kinds,
        nodes=set(invert),
        curves=all_curves,
        series=control_series,
        rule_step=rule_step,
        start=start,
        dynamic=dynamic,
        routing=routing,
        path=path,
        lf=lf,
        qf=qf,
    )

    pollutants: dict[str, dict] = {}
    cdwf: list[str] = []  # pollutants with a dry-weather concentration
    for line in sections.get("POLLUTANTS", []):
        require_fields(line, 6, "a pollutant", path)
        units = line.fields[1].upper()
        if units not in ("MG/L", "UG/L"):
            raise ValueError(
                f"{path}: line {line.number}: pollutant units must be MG/L or UG/L, got {units!r}"
            )
        # Cinit (field 10) is the concentration of the water a run starts with; the model
        # starts clean, so a nonzero one is refused. The other skipped fields only feed what
        # the reader refuses anyway: Crain (rain), Cgw (groundwater), Crdii ([RDII]), SnowOnly,
        # CoPollutant/CoFraction (runoff washoff) and Cdwf ([DWF]).
        if len(line.fields) > 10 and as_float(line, 10, "the initial concentration", path) != 0.0:
            raise ValueError(
                f"{path}: line {line.number}: pollutant {line.fields[0]!r} has a nonzero "
                f"Cinit; the model starts with clean water, set it to 0"
            )
        if len(line.fields) > 9 and as_float(line, 9, "Cdwf", path) != 0.0:
            cdwf.append(line.fields[0])
        pollutants[line.fields[0]] = {
            "units": units,
            "scale": 1e-3 if units == "MG/L" else 1e-6,
            "decay": as_float(line, 5, "the decay coefficient", path) / 86400.0,
        }

    inflow, loads, schedule, full_schedule = _lateral_inflows(
        sections,
        {m.name for m in manholes},
        pollutants,
        cdwf,
        start,
        qf,
        path,
        frozenset(o.name for o in outfalls),
        read_series=read_series,
    )

    manholes = [dataclasses.replace(m, inflow=inflow[m.name]) for m in manholes]
    if hydro:
        schedule, dynamic_wave = _hydrology(
            sections,
            path,
            start,
            manholes,
            outfalls,
            flow_units in _US_UNITS,
            pollutants,
            full_schedule,
            dynamic_wave,
            dynamic,
            read_series=read_series,
        )
    climate = None
    if dynamic and not hydro:
        climate = _climate(
            sections, path, start, flow_units in _US_UNITS, manholes, pipes, read_series=read_series
        )
    network = SewerNetwork(
        manholes=tuple(manholes),
        pipes=tuple(pipes),
        outfalls=tuple(outfalls),
        routing=routing,
        geometry=geometry,
        dynamic_wave=dynamic_wave,
        orifices=regulators["ORIFICES"],
        weirs=regulators["WEIRS"],
        outlets=regulators["OUTLETS"],
        inflows=schedule,
        pumps=pumps,
        controls=controls,
        climate=climate,
    )
    network.validate()
    return network, loads, pollutants


def _hydrology(
    sections,
    path,
    start,
    manholes,
    outfalls,
    us: bool,
    pollutants: dict,
    schedule,
    dynamic_wave: DynamicWaveOptions,
    dynamic: bool,
    *,
    read_series,
):
    """`(inflows, dynamic_wave)`: the file's hydrology (`inp_hydrology.read_hydrology`) combined
    with the inflow `schedule` into `RunoffInflows`, and under DYNWAVE the routing step lowered
    to the effective WET_STEP (SWMM lowers it after `gage_validate` has lowered WET_STEP to the
    smallest rain interval, project.c:238-250)."""
    options = {
        line.fields[0].upper(): (line, line.fields[1].upper() if len(line.fields) > 1 else "")
        for line in sections.get("OPTIONS", [])
    }
    rain = any(
        len(line.fields) > 2 and _is_nonzero(line.fields[2])
        for line in sections.get("POLLUTANTS", [])
    )
    junctions = {m.name for m in manholes}
    hydrology = read_hydrology(
        sections,
        path,
        options,
        start,
        nodes=junctions,
        outfalls={o.name for o in outfalls},
        us=us,
        read_series=read_series,
        has_pollutants=bool(pollutants),
        pollutant_rain=rain,
    )
    if schedule is not None and not (schedule.external or schedule.dry_weather):
        schedule = None
    rdii_nodes = hydrology.rdii.nodes if hydrology.rdii is not None else ()
    inflows = RunoffInflows(
        hydrology,
        schedule,
        nodes=[n for n in hydrology.outlet_nodes() if n in junctions],
        rdii_nodes=[n for n in rdii_nodes if n in junctions],
    )
    if dynamic:
        dynamic_wave = dataclasses.replace(
            dynamic_wave, routing_step=min(dynamic_wave.routing_step, hydrology.wet_step)
        )
    return inflows, dynamic_wave


def _climate(sections, path, start, us: bool, manholes, pipes, *, read_series):
    """The `runoff.Hydrology` (no gages or subcatchments) that holds the evaporation and
    adjustments of a DYNWAVE file with no `[SUBCATCHMENTS]`, or ``None`` when nothing reads
    them: only a conduit that seeps or is open, and a storage unit with an evaporation factor
    or an exfiltration, lose water to the climate (`losses.py`). `[EVAPORATION]` is read, and
    refused where SWMM would take the rate from temperature or a climate file, only then;
    `[ADJUSTMENTS]` is always read."""
    needed = any(p.seepage > 0.0 or (p.xsect is not None and p.xsect.open) for p in pipes) or any(
        m.evaporation_factor != 0.0 or m.exfiltration is not None for m in manholes
    )
    options = {
        line.fields[0].upper(): (line, line.fields[1].upper() if len(line.fields) > 1 else "")
        for line in sections.get("OPTIONS", [])
    }
    climate = read_climate(
        sections, path, options, start, us=us, read_series=read_series, evaporation=needed
    )
    return climate if needed else None


def _is_nonzero(text: str) -> bool:
    try:
        return float(text) != 0.0
    except ValueError:
        return False


#: `[OPTIONS]` keys whose YES changes what SWMM routes (project.c:617-623, routing.c:386-392,
#: swmm5.c:375): the reason is the refusal's. Their NO is SWMM's default and changes nothing.
_SKIPPING_OPTIONS = {
    "IGNORE_ROUTING": "skips flow routing altogether (SWMM does not route at all)",
    "SKIP_STEADY_STATE": (
        "freezes the routed state in any step whose flows are within "
        "SYS_FLOW_TOL and LAT_FLOW_TOL of the last (routing.c:386-392), "
        "so it stops a transient early"
    ),
}
#: The sections whose first three fields are ``Name Node1 Node2`` (SWMM's links).
_LINK_SECTIONS = ("CONDUITS", "ORIFICES", "WEIRS", "OUTLETS", "PUMPS")
#: SWMM's `DividerTypeWords` (keywords.c:50) and the number of type-specific fields each takes
#: after the type (node.c:1157-1194); the optional MaxDepth, InitDepth, SurDepth and Aponded
#: follow them.
_DIVIDER_FIELDS = {"CUTOFF": 1, "TABULAR": 1, "WEIR": 3, "OVERFLOW": 0}


def _junction(line, first: int, path, lf: float) -> Manhole:
    """A junction (`[JUNCTIONS]`, or a divider read as one) from `line`: ``Name Invert`` and
    from field `first` MaxDepth, InitDepth, SurDepth and Aponded (node.c:620-640,
    1196-1208). An absent MaxDepth leaves the ground to the attached conduits."""
    name = line.fields[0]
    elevation = as_float(line, 1, "the invert elevation", path) * lf

    def given(k: int, what: str, default):
        i = first + k
        return as_float(line, i, what, path) if len(line.fields) > i else default

    depth = given(0, "the maximum depth", None)
    initial = given(1, "the initial depth", 0.0) * lf
    surcharge = given(2, "the surcharge depth", 0.0) * lf
    if initial < 0.0:
        raise ValueError(
            f"{path}: line {line.number}: junction {name!r} has a negative initial depth "
            f"{line.fields[first + 1]}"
        )
    if surcharge < 0.0:
        raise ValueError(
            f"{path}: line {line.number}: junction {name!r} has a negative surcharge depth "
            f"{line.fields[first + 2]} (SWMM's SurDepth must be >= 0)"
        )
    ponded = given(3, "the ponded area", 0.0) * lf * lf
    if ponded < 0.0:
        raise ValueError(
            f"{path}: line {line.number}: junction {name!r} has a negative ponded area "
            f"{line.fields[first + 3]}"
        )
    return Manhole(
        name,
        elevation,
        ground=None if depth is None else elevation + depth * lf,
        surcharge_depth=surcharge,
        initial_depth=initial,
        ponded_area=ponded,
    )


def _divider(line, link_ends: dict, curve_names: set, path, lf: float) -> Manhole:
    """A `[DIVIDERS]` line as a junction, which is all a flow divider is under dynamic-wave
    routing. SWMM's diversion (`divider_getOutflow`) is reached only through `link_getInflow`'s
    default case (link.c:543-558) and `conduit_getInflow` (link.c:1327), which dynamic-wave
    routing never calls for a conduit (dynwave.c:440 calls it for non-conduit links, whose own
    inflow functions do not use the node's), and the tree-layout check (`validateTreeLayout`,
    flowrout.c:216) is for STEADY and KINWAVE only. What `node_validate` -> `divider_validate`
    (node.c:1216-1247) checks regardless of routing is refused here as SWMM does: a missing or
    unattached diverted link, and a WEIR divider with non-positive ``dhMax`` or ``cWeir`` or a
    ``qMin`` above ``cWeir dhMax^1.5``. The fields after the type-specific ones are MaxDepth,
    InitDepth, SurDepth and Aponded (node.c:1196-1208), as for a junction."""
    require_fields(line, 4, "a divider", path)
    name, link, kind = line.fields[0], line.fields[2], line.fields[3].upper()
    if kind not in _DIVIDER_FIELDS:
        raise ValueError(
            f"{path}: line {line.number}: divider {name!r} has the type "
            f"{line.fields[3]!r}; SWMM takes one of {sorted(_DIVIDER_FIELDS)}"
        )
    if link not in link_ends or name not in link_ends[link]:
        why = (
            "names no diverted link"
            if link == "*"
            else f"names link {link!r}, which is not a link"
            if link not in link_ends
            else f"names link {link!r}, which is not attached to it"
        )
        raise ValueError(
            f"{path}: line {line.number}: divider {name!r} {why} "
            f"(SWMM's ERR_DIVIDER_LINK, node.c:1227)"
        )
    n = 4 + _DIVIDER_FIELDS[kind]
    require_fields(line, n, f"a {kind} divider", path)
    if kind == "TABULAR" and line.fields[4] not in curve_names:
        raise ValueError(
            f"{path}: line {line.number}: divider {name!r} names the diversion "
            f"curve {line.fields[4]!r}, which is not in [CURVES]"
        )
    values = (
        []
        if kind == "TABULAR"
        else [as_float(line, i, "a divider parameter", path) for i in range(4, n)]
    )
    if kind == "WEIR":
        q_min, dh_max, c_weir = values
        if dh_max <= 0.0 or c_weir <= 0.0 or q_min > c_weir * dh_max**1.5:
            raise ValueError(
                f"{path}: line {line.number}: weir divider {name!r} needs a positive dhMax "
                f"and cWeir and a qMin not above cWeir * dhMax^1.5 (SWMM's ERR_WEIR_DIVIDER, "
                f"node.c:1236-1244)"
            )
    return _junction(line, n, path, lf)


def _check_conflict_markers(sections, path) -> None:
    """Refuse a version-control merge-conflict marker (``<<<<<<<``, ``=======``,
    ``>>>>>>>``). SWMM would take one before the first section as title text, but a file
    carrying them holds both sides of a merge, so its sections are duplicated: whichever
    SWMM does with it, the model it builds is not the one the author meant."""
    for lines in sections.values():
        for line in lines:
            word = line.fields[0]
            if len(word) >= 7 and word[:7] in ("<<<<<<<", "=======", ">>>>>>>"):
                raise ValueError(
                    f"{path}: line {line.number}: version-control merge-conflict marker "
                    f"{word[:7]!r}; the file holds both sides of an unresolved merge"
                )


def _curves(
    lines, path, lf: float = 1.0, qf: float = 1.0
) -> dict[str, tuple[str, tuple[tuple, tuple]]]:
    """`[CURVES]`: ``{name: (type, (xs, ys))}`` of the STORAGE, RATING, TIDAL, SHAPE and
    DIVERSION curves (the last is only a divider's diversion table, unused under DYNWAVE),
    each curve's points in file order over any number of lines, its type on its first line
    (`table.c:67-108`), in SI: `lf` m per length unit and `qf` m3/s per flow unit convert a
    STORAGE curve (depth, area), a RATING curve (depth or head, flow), a TIDAL curve (hours,
    stage) and a DIVERSION curve (flow, flow). A curve of another type is refused (no object
    that uses one is read), as are an
    unpaired value and x values that do not strictly increase (`table.c:313`)."""
    points: dict[str, list[tuple[float, float]]] = {}
    kinds: dict[str, str] = {}
    for line in lines:
        name = line.fields[0]
        start = 1
        if name not in points:
            kind = line.fields[1].upper() if len(line.fields) > 1 else ""
            if kind not in _CURVE_TYPES:
                raise ValueError(
                    f"{path}: line {line.number}: curve {name!r} needs its type (one of "
                    f"{_CURVE_TYPES}) on its first line"
                )
            if kind not in _READ_CURVES:
                raise ValueError(
                    f"{path}: line {line.number}: curve {name!r} is of type {kind}; only "
                    f"{', '.join(_READ_CURVES)} curves are read (no object that uses "
                    f"another type is modelled)"
                )
            points[name] = []
            kinds[name] = kind
            start = 2
        if (len(line.fields) - start) % 2:
            raise ValueError(
                f"{path}: line {line.number}: curve {name!r} has an unpaired "
                f"value; give depth-area pairs"
            )
        for i in range(start, len(line.fields), 2):
            x = as_float(line, i, "a curve x value", path)
            y = as_float(line, i + 1, "a curve y value", path)
            if points[name] and x <= points[name][-1][0]:
                raise ValueError(
                    f"{path}: line {line.number}: curve {name!r} x values (depths, heads) "
                    f"must be strictly increasing (SWMM's ERR_CURVE_SEQUENCE), got {x} "
                    f"after {points[name][-1][0]}"
                )
            points[name].append((x, y))
    # a PUMP1 curve's x values are a volume: SWMM's UCF(VOLUME) is 1 (ft3) or QCF (m3)
    vf = QCF if lf != 1.0 else 1.0
    scales = {
        "STORAGE": (lf, lf * lf),
        "RATING": (lf, qf),
        "TIDAL": (1.0, lf),
        "SHAPE": (1.0, 1.0),
        "DIVERSION": (qf, qf),
        "PUMP1": (vf, qf),
        "PUMP2": (lf, qf),
        "PUMP3": (lf, qf),
        "PUMP4": (lf, qf),
        "PUMP5": (lf, qf),
        "CONTROL": (1.0, 1.0),
    }
    return {
        name: (
            kinds[name],
            (
                tuple(p[0] * scales[kinds[name]][0] for p in pts),
                tuple(p[1] * scales[kinds[name]][1] for p in pts),
            ),
        )
        for name, pts in points.items()
    }


def _yes_no(line, i: int, what: str, path) -> bool:
    """A YES/NO field (SWMM's `NoYesWords`)."""
    word = line.fields[i].upper()
    if word not in ("YES", "NO"):
        raise ValueError(
            f"{path}: line {line.number}: {what} must be YES or NO, got {line.fields[i]!r}"
        )
    return word == "YES"


def _given(line, i: int) -> bool:
    """Field `i` is present and not SWMM's ``*`` (keep the default)."""
    return len(line.fields) > i and line.fields[i] != "*"


def _opening(line, name: str, shapes: tuple[str, ...], path, lf: float) -> tuple[str, list[float]]:
    """A regulator's `[XSECTIONS]` line: its shape (one of `shapes`, SWMM's
    ERR_REGULATOR_SHAPE otherwise) and Geom1..Geom4 (absent values 0): Geom1 and Geom2 in m
    (`lf` m per length unit), Geom3 and Geom4 the side slopes, unitless."""
    if line is None:
        raise ValueError(f"{path}: regulator {name!r} has no [XSECTIONS] entry (its opening)")
    shape = line.fields[1].upper()
    if shape not in shapes:
        raise ValueError(
            f"{path}: line {line.number}: regulator {name!r} has opening shape "
            f"{line.fields[1]!r}; it takes {' or '.join(shapes)} "
            f"(SWMM's ERR_REGULATOR_SHAPE)"
        )
    geoms = [
        as_float(line, i, f"Geom{i - 1}", path) if len(line.fields) > i else 0.0
        for i in (2, 3, 4, 5)
    ]
    geoms[0] *= lf
    geoms[1] *= lf
    return shape, geoms


def _regulators(
    sections,
    xsect: dict,
    ratings: dict,
    invert: dict,
    dynamic: bool,
    offsets: str,
    routing: str,
    path,
    lf: float = 1.0,
    qf: float = 1.0,
) -> dict[str, tuple]:
    """`[ORIFICES]`, `[WEIRS]` and `[OUTLETS]` (link.c:1641-1692, 2010-2099, 2524-2604), read
    under DYNWAVE only, with their `[XSECTIONS]` openings and the RATING curves of tabular
    outlets. Refused by name, with the line: a roadway weir, a weir coefficient curve, an
    [XSECTIONS] entry for an outlet, a negative orifice or weir crest height, unknown nodes
    and keywords, and LINK_OFFSETS ELEVATION (SWMM then sets each end's offset from its own
    node, which is not read). `lf` is the metres per length unit and `qf` the m3/s per flow
    unit of the file."""
    found: dict[str, list] = {key: [] for key in _REGULATORS}
    for key in _REGULATORS:
        lines = sections.get(key, [])
        if not lines:
            continue
        if not dynamic:
            raise ValueError(
                f"{path}: section [{key}] (line {lines[0].number}): flow regulators are read "
                f"under dynamic-wave routing only (FLOW_ROUTING DYNWAVE), not {routing}"
            )
        if offsets != "DEPTH":
            raise ValueError(
                f"{path}: section [{key}] (line {lines[0].number}): regulators are read with "
                f"LINK_OFFSETS DEPTH only"
            )
        for line in lines:
            require_fields(line, 6, f"a {key[:-1].lower()} entry", path)
            name, u, v = line.fields[0], line.fields[1], line.fields[2]
            where = f"{path}: line {line.number}: {key[:-1].lower()} {name!r}"
            for end in (u, v):
                if end not in invert:
                    raise ValueError(
                        f"{where} names node {end!r}, which is not a junction, "
                        f"storage unit or outfall"
                    )
            found[key].append(
                _REGULATOR_READERS[key](line, name, u, v, where, xsect, ratings, path, lf, qf)
            )
    stray = sorted(
        set(xsect)
        - {line.fields[0] for key in ("ORIFICES", "WEIRS") for line in sections.get(key, [])}
    )
    if stray:
        line = xsect[stray[0]]
        raise ValueError(
            f"{path}: line {line.number}: outlet {stray[0]!r} has an [XSECTIONS] "
            f"entry; an outlet has no opening (SWMM's DUMMY section)"
        )
    return {key: tuple(devices) for key, devices in found.items()}


def _orifice(line, name, u, v, where, xsect, ratings, path, lf, qf) -> Orifice:
    """``Name N1 N2 SIDE|BOTTOM CrestHt Cd [Gated] [CloseTime]`` (link.c:1641-1692); the
    opening is CIRCULAR or RECT_CLOSED. CloseTime only shapes control actions, which are
    not read, so it is accepted and has no effect."""
    orientation = line.fields[3].upper()
    if orientation not in ("SIDE", "BOTTOM"):
        raise ValueError(f"{where}: type must be SIDE or BOTTOM, got {line.fields[3]!r}")
    crest = as_float(line, 4, "the crest height", path) * lf
    if crest < 0.0:
        raise ValueError(
            f"{where}: negative crest height {crest} m (SWMM raises it to 0 at "
            f"the inlet only; not modelled)"
        )
    cd = as_float(line, 5, "the discharge coefficient", path)
    if cd < 0.0:  # link.c:1675
        raise ValueError(f"{where}: negative discharge coefficient {cd}")
    gated = _yes_no(line, 6, "the flap gate", path) if len(line.fields) > 6 else False
    close_time = as_float(line, 7, "the close time", path) if len(line.fields) > 7 else 0.0
    if close_time < 0.0:
        raise ValueError(f"{where}: negative close time {line.fields[7]}")  # link.c:1688
    shape, geoms = _opening(xsect.get(name), name, ("CIRCULAR", "RECT_CLOSED"), path, lf)
    return Orifice(
        name,
        u,
        v,
        orientation.lower(),
        "circular" if shape == "CIRCULAR" else "rectangular",
        geoms[0],
        crest,
        cd,
        width=None if shape == "CIRCULAR" else geoms[1],
        flap_gate=gated,
        close_time=close_time,
        order=line.number,
    )


def _weir(line, name, u, v, where, xsect, ratings, path, lf, qf) -> Weir:
    """``Name N1 N2 Type CrestHt Cd [Gated] [EndCon] [Cd2] [CanSurcharge] [RoadWidth
    RoadSurf] [CdCurve]`` (link.c:2010-2099; ``*`` keeps a default). ROADWAY weirs and a
    coefficient curve are refused by name; the opening is RECT_OPEN, TRIANGULAR or
    TRAPEZOIDAL by type (link.c:2111-2133)."""
    if line.fields[3].upper() == "ROADWAY":
        raise ValueError(f"{where}: ROADWAY weirs are not modelled")
    kind = _WEIR_KINDS.get(line.fields[3].upper())
    if kind is None:
        raise ValueError(
            f"{where}: type must be one of {sorted(_WEIR_KINDS)}, got {line.fields[3]!r}"
        )
    crest = as_float(line, 4, "the crest height", path) * lf
    if crest < 0.0:
        raise ValueError(
            f"{where}: negative crest height {crest} m (SWMM raises it to 0 at "
            f"the inlet only; not modelled)"
        )
    cd = as_float(line, 5, "the discharge coefficient", path)
    gated = _yes_no(line, 6, "the flap gate", path) if _given(line, 6) else False
    end_con = as_float(line, 7, "the end contractions", path) if _given(line, 7) else 0.0
    cd2 = as_float(line, 8, "the end discharge coefficient", path) if _given(line, 8) else 0.0
    if lf != 1.0:  # a US file: Cd in ft^0.5/s -> m^0.5/s as SWMM's SI path does
        cd *= M3_PER_FT3 / lf**2.5  # (link.c:2409-2413: m3/s over M3perFT3, lengths in m)
        cd2 *= M3_PER_FT3 / lf**2.5
    surcharge = _yes_no(line, 9, "CanSurcharge", path) if _given(line, 9) else True
    for what, value in (
        ("discharge coefficient", cd),
        ("end contractions", end_con),
        ("end discharge coefficient", cd2),
    ):
        if value < 0.0:  # link.c:2040-2062
            raise ValueError(f"{where}: negative {what} {value}")
    if _given(line, 12):
        raise ValueError(
            f"{where}: names the coefficient curve {line.fields[12]!r}; weir "
            f"coefficient curves are not modelled"
        )
    shape, geoms = _opening(xsect.get(name), name, (_WEIR_XSECT[kind],), path, lf)
    return Weir(
        name,
        u,
        v,
        kind,
        geoms[0],
        geoms[1],
        crest,
        cd,
        side_slopes=(geoms[2], geoms[3]) if shape == "TRAPEZOIDAL" else (0.0, 0.0),
        end_contractions=end_con,
        end_discharge_coefficient=cd2,
        can_surcharge=surcharge,
        flap_gate=gated,
        order=line.number,
    )


def _outlet(line, name, u, v, where, xsect, ratings, path, lf, qf) -> Outlet:
    """``Name N1 N2 Offset TABULAR/DEPTH|TABULAR/HEAD Curve [Gated]`` or ``... FUNCTIONAL/DEPTH
    |FUNCTIONAL/HEAD C1 C2 [Gated]`` (link.c:2524-2604): a negative offset is 0 (link.c:2556),
    the curve a RATING curve of [CURVES]."""
    crest = max(as_float(line, 3, "the crest height", path), 0.0) * lf  # link.c:2556
    relation, _, qualifier = line.fields[4].upper().partition("/")
    if relation not in ("TABULAR", "FUNCTIONAL") or qualifier not in ("", "DEPTH", "HEAD"):
        raise ValueError(
            f"{where}: type must be TABULAR/DEPTH, TABULAR/HEAD, "
            f"FUNCTIONAL/DEPTH or FUNCTIONAL/HEAD, got {line.fields[4]!r}"
        )
    if relation == "FUNCTIONAL":
        require_fields(line, 7, "a functional outlet", path)
        exponent = as_float(line, 6, "the exponent", path)
        # q = a h^b in the file's flow and length units
        rating: tuple = (
            "functional",
            as_float(line, 5, "the coefficient", path) * qf / lf**exponent,
            exponent,
        )
        n = 7
    else:
        label = line.fields[5]
        if label not in ratings:
            raise ValueError(
                f"{where}: names curve {label!r}, which is not a RATING curve in [CURVES]"
            )
        rating = ("tabular", *ratings[label])
        n = 6
    gated = _yes_no(line, n, "the flap gate", path) if len(line.fields) > n else False
    return Outlet(
        name,
        u,
        v,
        crest,
        rating,
        head_difference=qualifier == "HEAD",
        flap_gate=gated,
        order=line.number,
    )


_REGULATOR_READERS = {"ORIFICES": _orifice, "WEIRS": _weir, "OUTLETS": _outlet}


def _storage_unit(line, curves: dict, path, lf: float = 1.0, us: bool = True) -> Manhole:
    """A `[STORAGE]` line, ``Name Elev MaxDepth InitDepth Shape ... [SurDepth [Fevap
    [exfiltration]]]`` (node.c:654-809): TABULAR names a curve, the other shapes take three
    values (FUNCTIONAL a1 a2 a0; CYLINDRICAL L W -; CONICAL L W Z; PARABOLOID L W H;
    PYRAMIDAL L W Z); Fevap is the evaporation factor and the exfiltration Ksat or suction
    head, Ksat and IMDmax (`network.Exfiltration`; a PARABOLOID with one is refused by name).
    `lf` is the metres per length unit of the file (`curves` are already in SI) and `us`
    whether the file's units are US."""
    require_fields(line, 6, "a storage unit", path)
    name = line.fields[0]
    where = f"{path}: line {line.number}: storage unit {name!r}"
    elevation = as_float(line, 1, "the invert elevation", path) * lf
    max_depth = as_float(line, 2, "the maximum depth", path) * lf
    initial = as_float(line, 3, "the initial depth", path) * lf
    for what, value in (("maximum", max_depth), ("initial", initial)):
        if value < 0.0:
            raise ValueError(f"{where} has a negative {what} depth {value} m")
    shape = line.fields[4].upper()
    if shape not in _STORAGE_SHAPES:
        raise ValueError(
            f"{where} has shape {line.fields[4]!r}; SWMM's shapes are {_STORAGE_SHAPES}"
        )
    if shape == "PARABOLIC":  # SWMM 5.2.4's keyword; PARABOLOID is a SWMM input synonym
        shape = "PARABOLOID"
    if shape == "TABULAR":
        label = line.fields[5]
        if label not in curves:
            raise ValueError(
                f"{where} names curve {label!r}, which is not a STORAGE curve in [CURVES]"
            )
        curve: tuple = ("tabular", *curves[label])
        n = 6
    else:
        if len(line.fields) < 8:  # node.c:710
            raise ValueError(f"{where}: {shape} needs three values after it")
        a, b, c = (as_float(line, i, f"a {shape} value", path) for i in (5, 6, 7))
        if shape == "CYLINDRICAL" and c < 0.0:  # node.c:734
            raise ValueError(f"{where}: CYLINDRICAL third value must be >= 0, got {c}")
        curve = {  # lengths scale by lf, the slope Z of CONICAL and PYRAMIDAL does not;
            # FUNCTIONAL is A = a1 y^a2 + a0 with y and A in the file's units
            "FUNCTIONAL": ("functional", a * lf ** (2.0 - b), b, c * lf * lf),
            "CYLINDRICAL": ("cylindrical", a * lf, b * lf),
            "CONICAL": ("conical", a * lf, b * lf, c),
            "PYRAMIDAL": ("pyramidal", a * lf, b * lf, c),
            "PARABOLOID": ("paraboloid", a * lf, b * lf, c * lf),
        }[shape]
        n = 8
    surcharge = as_float(line, n, "the surcharge depth", path) * lf if len(line.fields) > n else 0.0
    if surcharge < 0.0:
        raise ValueError(f"{where} has a negative surcharge depth {surcharge} m")
    fevap = (
        as_float(line, n + 1, "the evaporation factor", path) if len(line.fields) > n + 1 else 0.0
    )  # node.c:794-798
    exfiltration = None
    extra = len(line.fields) - (n + 2)
    if extra > 0:
        # exfil.c:48-66: one value is Ksat, else suction head, Ksat, IMDmax; Ksat 0 means
        # no exfiltration object at all
        if extra == 2 or extra > 3:
            raise ValueError(
                f"{where} has {extra} exfiltration values; SWMM takes Ksat "
                f"alone or suction head, Ksat and IMDmax"
            )
        at = n + 2 if extra == 1 else n + 3
        ksat = as_float(line, at, "the exfiltration Ksat", path)
        suction, deficit = (
            (0.0, 0.0)
            if extra == 1
            else (
                as_float(line, n + 2, "the exfiltration suction head", path),
                as_float(line, n + 4, "the exfiltration IMDmax", path),
            )
        )
        if ksat != 0.0:
            if suction < 0.0 or ksat < 0.0 or not 0.0 <= deficit <= 1.0:  # infil.c:580
                raise ValueError(
                    f"{where}: exfiltration needs a suction head >= 0, a Ksat > 0 "
                    f"and an IMDmax from 0 to 1 (SWMM's grnampt_setParams)"
                )
            if shape == "PARABOLOID":
                raise ValueError(
                    f"{where} is a PARABOLOID with an exfiltration; SWMM 5.2.4's "
                    f"exfil_initState has no case for that shape and leaves its bottom and "
                    f"bank areas unset (exfil.c:92-137), so there is nothing to reproduce"
                )
            rain = 0 if us else 1  # in/hr, mm/hr -> m/s; in, mm -> m
            exfiltration = Exfiltration(
                conductivity=ksat / UCF_RAINFALL[rain] * LCF,
                suction=suction / UCF_RAINDEPTH[rain] * LCF,
                initial_deficit=deficit,
                us_units=us,
            )
    try:
        validate_storage_curve(name, curve)
    except ValueError as err:
        raise ValueError(f"{path}: line {line.number}: {err}") from err
    return Manhole(
        name,
        elevation,
        ground=elevation + max_depth,
        surcharge_depth=surcharge,
        initial_depth=initial,
        storage=curve,
        evaporation_factor=fevap,
        exfiltration=exfiltration,
    )


def _dynamic_wave_options(opts: dict, path) -> DynamicWaveOptions:
    """The DYNWAVE `[OPTIONS]`, with their refusals (each names its line)."""

    def refuse(key: str, why: str) -> None:
        line = opts[key][0]
        raise ValueError(f"{path}: line {line.number}: {key} {line.fields[1]} {why}")

    if "VARIABLE_STEP" in opts and not 0.0 <= opts["VARIABLE_STEP"][1] <= 2.0:
        refuse("VARIABLE_STEP", "-- the Courant factor must be between 0 and 2")
    if "MINIMUM_STEP" in opts and opts["MINIMUM_STEP"][1] < 0.0:
        refuse("MINIMUM_STEP", "-- must not be negative")
    if "LENGTHENING_STEP" in opts and opts["LENGTHENING_STEP"][1] < 0.0:
        refuse("LENGTHENING_STEP", "-- must not be negative")
    kwargs: dict[str, object] = {}
    # SWMM lowers the routing step to the wet step when larger (project.c:246-250)
    routing_step = (
        opts["ROUTING_STEP"][1] if "ROUTING_STEP" in opts else (DynamicWaveOptions().routing_step)
    )
    kwargs["routing_step"] = min(
        routing_step, opts["WET_STEP"][1] if "WET_STEP" in opts else DEFAULT_WET_STEP
    )
    # conduits are validated (and lengthened) with the file's ROUTING_STEP, before SWMM
    # lowers it to WET_STEP (project.c:238-250)
    kwargs["lengthening_routing_step"] = routing_step
    if "LENGTHENING_STEP" in opts:
        kwargs["lengthening_step"] = opts["LENGTHENING_STEP"][1]
    for key, table, field_name in (
        ("INERTIAL_DAMPING", _DAMPING, "inertial_damping"),
        ("NORMAL_FLOW_LIMITED", _NORMAL_FLOW, "normal_flow_limited"),
        ("SURCHARGE_METHOD", {"EXTRAN": "extran", "SLOT": "slot"}, "surcharge_method"),
    ):
        if key in opts:
            if opts[key][1] not in table:
                refuse(key, f"-- must be one of {sorted(table)}")
            kwargs[field_name] = table[opts[key][1]]
    # an absent VARIABLE_STEP is SWMM's 0.75 (project.c:854), not the dataclass's 0
    kwargs["variable_step"] = opts["VARIABLE_STEP"][1] if "VARIABLE_STEP" in opts else 0.75
    if "MINIMUM_STEP" in opts:
        kwargs["minimum_step"] = opts["MINIMUM_STEP"][1]
    if "FORCE_MAIN_EQUATION" in opts:
        if opts["FORCE_MAIN_EQUATION"][1] not in ("H-W", "D-W"):
            refuse("FORCE_MAIN_EQUATION", "-- must be H-W or D-W")
        kwargs["force_main_equation"] = opts["FORCE_MAIN_EQUATION"][1]
    for key, field_name in (
        ("MIN_SURFAREA", "min_surface_area"),
        ("HEAD_TOLERANCE", "head_tolerance"),
    ):
        if key in opts and opts[key][1] != 0.0:
            kwargs[field_name] = opts[key][1]
    if "MAX_TRIALS" in opts and opts["MAX_TRIALS"][1] != 0.0:
        kwargs["max_trials"] = int(opts["MAX_TRIALS"][1])
    options = DynamicWaveOptions(**kwargs)
    options.validate()
    return options


def _outfall(
    line,
    name: str,
    elevation: float,
    dynamic: bool,
    tides: dict,
    all_curves: dict,
    path,
    lf: float = 1.0,
) -> Outfall:
    """An `[OUTFALLS]` line (`elevation` and `tides` in m, `lf` m per length unit): type
    (field 2, default FREE), the type's data (field 3: a FIXED stage, a TIDAL curve name or a
    TIMESERIES name; node.c:1333-1380) and the gate flag, which follows the type data."""
    kind = line.fields[2].upper() if len(line.fields) > 2 else "FREE"
    if kind not in ("FREE", "NORMAL", "FIXED", "TIDAL", "TIMESERIES"):
        if dynamic:
            raise ValueError(
                f"{path}: line {line.number}: outfall {name!r} is of type {kind}; only FREE, "
                f"NORMAL, FIXED, TIDAL and TIMESERIES outfalls are modelled"
            )
        return Outfall(name, elevation)
    stage = tide = series = None
    gated_at = 3
    if kind == "FIXED":
        if len(line.fields) < 4:
            raise ValueError(f"{path}: line {line.number}: FIXED outfall {name!r} needs a stage")
        stage = as_float(line, 3, "the fixed stage", path) * lf
        gated_at = 4
    elif kind in ("TIDAL", "TIMESERIES") and dynamic:
        what = "a tide curve" if kind == "TIDAL" else "a time series"
        if len(line.fields) < 4:
            raise ValueError(
                f"{path}: line {line.number}: {kind} outfall {name!r} needs {what} name"
            )
        label = line.fields[3]
        gated_at = 4
        if kind == "TIDAL":
            if label not in tides:
                found = all_curves[label][0] if label in all_curves else None
                raise ValueError(
                    f"{path}: line {line.number}: TIDAL outfall {name!r} names curve "
                    f"{label!r}, which "
                    + (
                        f"is of type {found}, not TIDAL"
                        if found
                        else "has no [CURVES] entry of type TIDAL"
                    )
                )
            tide = tuple(zip(*tides[label], strict=True))
        else:
            series = label
    elif kind in ("TIDAL", "TIMESERIES"):
        return Outfall(name, elevation)
    flap = len(line.fields) > gated_at and line.fields[gated_at].upper() == "YES"
    return Outfall(
        name, elevation, kind=kind.lower(), stage=stage, flap_gate=flap, tide=tide, series=series
    )


def _with_stage_series(outfall: Outfall, series_rows, start, lf: float, path) -> Outfall:
    """A TIMESERIES outfall with its `[TIMESERIES]` stage series read (values converted to m
    with `lf`), which is the default `outfall_stage` of the model; any other outfall as is."""
    if outfall.kind != "timeseries":
        return outfall
    if outfall.series not in series_rows:
        raise ValueError(
            f"{path}: TIMESERIES outfall {outfall.name!r} names series "
            f"{outfall.series!r}, which has no [TIMESERIES] entry"
        )
    read = _read_series(outfall.series, series_rows[outfall.series], start, path)
    stage = TimeSeries(read.name, read.times, tuple(v * lf for v in read.values))
    return dataclasses.replace(outfall, stage_series=stage)


def _start_datetime(lines, path):
    """The simulation clock's start from `[OPTIONS]` `START_DATE` (``M/D/Y``, default
    SWMM's 01/01/2004) and `START_TIME` (``H:M[:S]``, default 0), which dates and
    time-of-day patterns of the inflows refer to."""
    date, seconds = DEFAULT_START.date(), 0.0
    for line in lines:
        key = line.fields[0].upper()
        if key not in ("START_DATE", "START_TIME"):
            continue
        require_fields(line, 2, key, path)
        if key == "START_DATE":
            try:
                parsed = parse_date(line.fields[1])
            except ValueError as err:
                raise ValueError(f"{path}: line {line.number}: START_DATE: {err}") from None
            if parsed is None:
                raise ValueError(
                    f"{path}: line {line.number}: START_DATE must be a date, got {line.fields[1]!r}"
                )
            date = parsed
        else:
            parsed = parse_clock(line.fields[1])
            if parsed is None or parsed >= 86400.0:
                raise ValueError(
                    f"{path}: line {line.number}: START_TIME must be a time of "
                    f"day (H:M[:S]), got {line.fields[1]!r}"
                )
            seconds = parsed
    return start_datetime(date, seconds)


def _check_files(lines, path) -> None:
    """`[FILES]`: ``SAVE`` lines only write a file and are ignored; a ``USE`` of a hot start,
    interface inflows, RDII or runoff changes the physics and is refused by name."""
    for line in lines:
        toks = tokens(line.raw)
        if len(toks) >= 2 and toks[0].upper() == "USE" and toks[1].upper() in _REFUSED_FILES:
            raise ValueError(
                f"{path}: line {line.number}: [FILES] USE {toks[1].upper()} supplies "
                f"{_REFUSED_FILES[toks[1].upper()]} from a file, which is not modelled"
            )


def _tseries(sections, path) -> dict[str, list[tuple[int, list[str]]]]:
    """The `[TIMESERIES]` lines by series name: `(line number, fields after the name)`."""
    out: dict[str, list[tuple[int, list[str]]]] = {}
    for line in sections.get("TIMESERIES", []):
        toks = tokens(line.raw)
        if not toks:
            continue
        if len(toks) < 3:
            raise ValueError(
                f"{path}: line {line.number} of [TIMESERIES]: a series line "
                f"needs a name and a time and value, or FILE and a path"
            )
        out.setdefault(toks[0], []).append((line.number, toks[1:]))
    return out


def _read_series(name, rows, start, path) -> TimeSeries:
    """The series `name` from its `[TIMESERIES]` `rows` (inline entries, or ``FILE path``
    resolved against the `.inp`'s folder)."""
    if rows[0][1][0].upper() == "FILE":
        if len(rows) > 1:
            raise ValueError(
                f"{path}: line {rows[1][0]}: time series {name!r} reads a file and has more lines"
            )
        number, toks = rows[0]
        file = Path(path).parent / toks[1]
        return read_series_file(name, file, path, start)
    entries: list = []
    last = None
    for number, toks in rows:
        if toks[0].upper() == "FILE":
            raise ValueError(
                f"{path}: line {number}: time series {name!r} mixes a file and entries"
            )
        found, last = timeseries_entries(toks, number, path, last)
        entries += found
    try:
        return series_from_entries(name, entries, start)
    except ValueError as err:
        raise ValueError(f"{path}: line {rows[0][0]}: {err}") from None


def _series_reader(sections, start, path, *, series_rows=None):
    """A cached `name -> TimeSeries` reader over `[TIMESERIES]` (raises `KeyError` when
    absent)."""
    rows = _tseries(sections, path) if series_rows is None else series_rows
    cache: dict[str, TimeSeries] = {}

    def read_series(name: str) -> TimeSeries:
        if name not in rows:
            raise KeyError(name)
        if name not in cache:
            cache[name] = _read_series(name, rows[name], start, path)
        return cache[name]

    return read_series


def _lateral_inflows(
    sections,
    junctions: set,
    pollutants: dict,
    cdwf: list,
    start,
    qf: float,
    path,
    outfalls: frozenset = frozenset(),
    *,
    read_series=None,
):
    """`(inflow, loads, schedule, full)` from `[INFLOWS]`, `[DWF]`, `[PATTERNS]` and
    `[TIMESERIES]`: `inflow` the m3/s of each junction at the start of the run, `loads` the
    constant pollutant concentrations (kg/m3), `schedule` the `InflowSchedule` when any flow
    varies in time (a series, a pattern, patterned dry-weather flow), else ``None``, and
    `full` the schedule of every external and dry-weather flow, constant ones too (the runoff
    driver replaces the model's constant inflow, so it carries them). `qf` is
    the m3/s per flow unit of the file. SWMM's rules are in `inflows.py`; what it does not
    take is refused by name, with the line. A flow into an outfall (`outfalls`) is checked and
    dropped: dynamic-wave routing skips an outfall's depth update (`findNodeDepths`,
    dynwave.c:623) and the outfall's boundary depth is set by its link alone
    (`link_setOutfallDepth`), so a lateral inflow reaches no link; it is in no junction's
    `inflow`."""
    patterns = patterns_from_lines(
        [
            (line.number, tokens(line.raw))
            for line in sections.get("PATTERNS", [])
            if tokens(line.raw)
        ],
        path,
    )
    if read_series is None:
        read_series = _series_reader(sections, start, path)

    def pattern(line, label: str) -> TimePattern:
        if label not in patterns:
            raise ValueError(
                f"{path}: line {line.number}: names the pattern {label!r}, "
                f"which has no [PATTERNS] entry"
            )
        return patterns[label]

    external: dict[str, ExternalInflow] = {}
    loads: dict[str, dict[str, float]] = {}
    for line in sections.get("INFLOWS", []):
        toks = tokens(line.raw)
        if len(toks) < 3:
            raise ValueError(
                f"{path}: line {line.number} of [INFLOWS]: an inflow needs a "
                f'node, a constituent and a time series ("" for none)'
            )
        node, constituent, label = toks[0], toks[1], toks[2]
        has_series = label not in ("", "*")

        def number(i: int, what: str, default: float, line=line, toks=toks) -> float:
            if len(toks) <= i or toks[i] in ("", "*"):
                return default
            try:
                return float(toks[i])
            except ValueError:
                raise ValueError(
                    f"{path}: line {line.number} of [INFLOWS]: {what} must be "
                    f"a number, got {toks[i]!r}"
                ) from None

        mfactor, sfactor, baseline = (
            number(4, "Mfactor", 1.0),
            number(5, "Sfactor", 1.0),
            number(6, "the baseline", 0.0),
        )
        label_pattern = toks[7] if len(toks) > 7 and toks[7] not in ("", "*") else None
        if constituent.upper() == "FLOW":
            if node not in junctions and node not in outfalls:
                raise ValueError(
                    f"{path}: line {line.number}: inflow at {node!r}, which is not a junction"
                )
            ts = None
            if has_series:
                try:
                    ts = read_series(label)
                except KeyError:
                    raise ValueError(
                        f"{path}: line {line.number}: inflow at {node!r} names the time "
                        f"series {label!r}, which has no [TIMESERIES] entry"
                    ) from None
            made = ExternalInflow(
                node,
                ts,
                sfactor * qf,
                baseline * qf,
                pattern(line, label_pattern) if label_pattern else None,
            )
            if node in junctions:
                external[node] = made
            continue
        if constituent not in pollutants:
            raise ValueError(
                f"{path}: line {line.number}: inflow names pollutant "
                f"{constituent!r}, which has no [POLLUTANTS] entry"
            )
        kind = toks[3].upper() if len(toks) > 3 else "CONCEN"
        if kind not in ("CONCEN", "CONCENTRATION"):
            raise ValueError(
                f"{path}: line {line.number}: a pollutant inflow must be of type CONCEN, got "
                f"{kind!r} (mass inflows are not modelled)"
            )
        if has_series or label_pattern:
            raise ValueError(
                f"{path}: line {line.number}: the inflow of pollutant {constituent!r} at "
                f"{node!r} has a time series or a pattern; only constant concentrations are "
                f"modelled"
            )
        if mfactor != 1.0:
            raise ValueError(
                f"{path}: line {line.number}: the inflow of pollutant {constituent!r} at "
                f"{node!r} has Mfactor {toks[4]}; only 1 is modelled"
            )
        loads.setdefault(node, {})[constituent] = baseline * pollutants[constituent]["scale"]

    dry: dict[str, DryWeatherInflow] = {}
    for line in sections.get("DWF", []):
        toks = tokens(line.raw)
        if len(toks) < 3:
            raise ValueError(
                f"{path}: line {line.number} of [DWF]: a dry-weather flow needs "
                f"a node, FLOW and an average value"
            )
        node, constituent = toks[0], toks[1]
        if constituent.upper() != "FLOW":
            raise ValueError(
                f"{path}: line {line.number}: [DWF] of {constituent!r} at {node!r}: only "
                f"the dry-weather FLOW is modelled, not a pollutant concentration"
            )
        if node not in junctions and node not in outfalls:
            raise ValueError(
                f"{path}: line {line.number}: dry-weather flow at {node!r}, which is not a junction"
            )
        try:
            average = float(toks[2]) * qf
        except ValueError:
            raise ValueError(
                f"{path}: line {line.number} of [DWF]: the average flow must be "
                f"a number, got {toks[2]!r}"
            ) from None
        by_kind: dict[str, TimePattern] = {}
        for label in toks[3:7]:  # SWMM reads four pattern fields (inflow.c)
            if label:
                found = pattern(line, label)
                by_kind[found.kind] = found  # one per kind: the last wins
        if node in junctions:
            dry[node] = DryWeatherInflow(node, average, tuple(by_kind.values()))
    if dry and cdwf:
        raise ValueError(
            f"{path}: section [DWF] with pollutant {cdwf[0]!r}, whose Cdwf (the "
            f"dry-weather concentration) is not 0; the dry-weather pollutant "
            f"load is not modelled"
        )

    schedule = InflowSchedule(start, tuple(external.values()), tuple(dry.values()))
    varying = any(e.series is not None or e.pattern is not None for e in external.values()) or any(
        d.patterns for d in dry.values()
    )
    initial = schedule.flows(0.0)
    inflow = {name: initial.get(name, 0.0) for name in junctions}
    return inflow, loads, schedule if varying else None, schedule
