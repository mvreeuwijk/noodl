"""CONTAM `.prj` record dataclasses and section parsers.

Private submodule of `noodl.apps.building_physics.prj`; public symbols are re-exported there.
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import Tensor

from noodl.apps.building_physics.filters import (
    ConstantEfficiencyFilter,
    FilterSeries,
    ParticleFilter,
    UVGIFilter,
)
from noodl.apps.building_physics.inputs import Input
from noodl.apps.building_physics.prj_controls import ControlPlan, PrjControlNode
from noodl.apps.building_physics.schedules import Calendar, DaySchedule, WeekSchedule
from noodl.apps.building_physics.species import KineticReaction, Species
from noodl.apps.building_physics.thermal import RHO_0
from noodl.apps.building_physics.wth import _DAYS_BEFORE_MONTH
from noodl.elements import (
    AffinityFan,
    CubicSplineFlow,
    FanCurve,
    UpstreamDensityPowerLaw,
)
from noodl.heads import WindProfile
from noodl.topology import Network

F64 = torch.float64
MU_0 = 1.81625e-5

# --------------------------------------------------------------------------------------
# RECORD LAYOUTS. Every field position this reader depends on lives here and nowhere else;
# all of it is verified against NIST's `contamxpy` 0.0.9 sample projects unless a comment
# says otherwise.
#
#   header line 1   `ContamW <version> <flag>`, then the project's own file name.
#   run control     labelled comment lines each followed by one or more data lines, to -999.
#                   `! Ta Pb Ws Wd rh day u..` heads SEVERAL data lines, one per simulation
#                   case, each labelled by its OWN trailing comment; the ambient state is
#                   the one labelled `steady simulation`, and its field 5 (`daytyp`) is the
#                   steady simulation's day type. The lines `<name> ! weather file` and
#                   `<name> ! contaminant file` name the weather and ambient-concentration
#                   files, `null` meaning none. `!sim_af` heads one line whose field 0 is 1
#                   for a transient airflow. `!sim_mf` heads four lines: field 0 of the first
#                   is the contaminant mode (0 none, 1 steady, 2 transient, 3 cyclic), and the
#                   line labelled `! (trace)` carries the integration weight `gamma` at field 6
#                   (1 = implicit Euler). `!mf_solver` field 0 is the integration method
#                   (0 trapezoid, 1 short time step, 2 CVODE). `!dens grav` heads `rho g`.
#                   `!tsdens relax tsmaxi cnvgSS densZP stackD dodMdt` heads the density
#                   options; `densZP` (field 4), `stackD` (field 5) and `dodMdt` (field 6) are
#                   read, see `_read_density_options`. `!date_st` heads
#                   `date_st time_st date_0 time_0 date_1 time_1 t_step t_list t_scrn`: the
#                   steady simulation's date and time, the transient run's start and end, its
#                   time step and output step; dates are `MmmDD` (`Jan01`), times `hh:mm:ss`.
#   section header  `N ! <name>:`; the section's N records then run to a `-999` line.
#                   `! contaminants:` is the exception: N index lines and NO terminator.
#   contaminants    `N ! contaminants:` then the N species NUMBERS that are simulated, in the
#                   order ContamX reports them (one line, no -999).
#   species         `# s t molwt mdiam edens decay Dm CCdef Cp Kuv u[5] name`, then a
#                   description line: `s` 1 simulated / 0 not, `t` 1 non-trace / 0 trace;
#                   `CCdef` (field 8) is the default ambient mass fraction (kg/kg); `decay`
#                   is ContamW-only data that ContamX does not apply (measured).
#   kinetic reaction `nr nkrd name`, a description line, then `nkrd` lines
#                   `product reactant coefficient` (1/s); dx_product/dt += coefficient
#                   x_reactant (measured).
#   filter element  `nr type area depth dens u_A u_D name`, a description line (may be
#                   blank), then by type: `cef` a line `nspcs`, then `nspcs` lines
#                   `species efficiency`; `pf0` a line `npts u_size`, then `npts` lines
#                   `diameter(m) efficiency`; `spf` a line `nsub`, then the `nsub` element
#                   numbers in flow order. ContamX's type table is `cef pf0 gf0 uv1 spf`;
#                   `gf0` (gaseous, loading-dependent) and `uv1` (UVGI, layout undocumented)
#                   are refused when read.
#   filter          `nr element nsub`, then per sub-element a line `load nsload` and `nsload`
#                   species-loading lines (measured: for two sub-elements ContamX refuses the
#                   lines `0`, `0` and loads `0 0`, `0 0`; the split layout is refused). Loadings
#                   matter only to gaseous filters and are skipped.
#   day schedule    `# npts shap utyp ucnv name`, a description line (may be blank), then
#                   `npts` rows `hh:mm:ss value` from 00:00:00 to 24:00:00. `shap` 0 is
#                   rectangular, 1 trapezoidal; values are SI (K for a temperature schedule),
#                   `ucnv` is the display unit only.
#   week schedule   `# utyp ucnv name`, a description line, then one line of 12 day-schedule
#                   NUMBERS, one per day type (`j1 .. j12`).
#   levels          `# refHt delHt ni u name`, then `ni` icon lines (comments interleaved).
#   wind profile    `# npts type name`, one description line (may be blank), `npts` rows
#                   `angle cp`; the last angle is 360 and repeats the Cp at 0.
#   flow element    `# icon dtype name`, ONE description line (often blank -- it must be
#                   CONSUMED, not skipped), then the data line(s).
#     plr_orfc      `lam turb expt area dia coef Re u_A u_D`
#     plr_leak3     `lam turb expt coef pres area1 area2 area3 u u u u`
#     fan_cmf       `Flow u_F`
#     fan_fan       line 1 `lam turb expt rdens fdf sop off`, line 2 `a0 a1 a2 a3 npts
#                   Sarea u`, then `npts` measured-point lines (unused). The
#                   cubic P(F) (Pa, F in kg/s) is rated at density `rdens` and holds up to
#                   flow `fdf`; below speed ratio `off` the fan is the shut-off power law
#                   `lam turb expt`. A path schedule on it is the speed ratio and the path
#                   `mult` is fans in parallel (both measured against ContamX 3.4.1.7).
#     csf_*         `npts u_x u_y`, then `npts` rows `x y` (fsp: dp Pa, kg/s; qsp: dp, m3/s;
#                   psf: kg/s, dp; psq: m3/s, dp); fitted as `noodl.elements.curve` says.
#     dor_door      10 fields: `lam turb expt dTmin ht wd cd u u u`. VERIFIED against
#                   `reg_solverContTrace-mz-MH-trans-3day.prj` lines 704-706, the one NIST
#                   sample that carries a doorway:
#                       18 27 dor_door IntDoor-open
#                       open interior door
#                        0.148966 2.54558 0.5 0.01 2 0.9 1 0 0 0
#                   Reading that as ht = 2, wd = 0.9, cd = 1 reproduces the record's OWN
#                   turbulent coefficient through CONTAM's identity turb = cd A sqrt(2):
#                   1 * (2 * 0.9) * sqrt(2) = 2.545584, against the file's 2.54558 -- six
#                   significant figures, so fields 4, 5 and 6 are pinned by NIST's numbers.
#     dor_pl2       `lam turb expt dH    ht wd cd u u`
#                   -- the two doorway types differ ONLY in field 3 (a minimum temperature
#                   difference versus the half-separation of the two openings); `ht wd cd`
#                   sit at 4, 5, 6 in both, which is why the code below has ONE assignment
#                   for them. The `dor_pl2` half is documented from TN 1887r1
#                   Appendix A only: no NIST sample carries a dor_pl2, so only `dor_door`
#                   is file-verified.
#     plr_bdq/bdf   `lam Cp xp Cn xn ...`
#   zone            19 fields: `# f s# c# k# l# relHt Vol T0 P0 name clr uH uT uP uV axs
#                   cdvf cfd`. `clr` is not in ContamW's own header comment but IS written.
#                   `k#` (field 4) is the zone's kinetic reaction number, 0 for none.
#                   `s#` is a week schedule of the zone's temperature (K). `f` is a bit set;
#                   value 1 is the variable-pressure bit: without it ContamX holds the zone at
#                   constant pressure (measured on ContamX 3.4.1.7: flags 0 and 2 give no flow
#                   through the zone, 1 and 3 the same flows). Value 16 leaves the zone out
#                   of the building volume (measured on ContamX 3.4.1.7: flags 19 leave it
#                   out; 1, 2, 7, 11, 35 and 67 do not); the other bits are not read.
#   path            30 fields: `# f n# m# e# f# w# a# s# c# l# X Y relHt mult wPset wPmod
#                   wazm Fahs Xmax Xmin icn dir clr u[4] cdvf cfd`. `f` (field 1) is a bit
#                   set whose values 8, 16, 32 and 64 mark the paths of a simple air-handling
#                   system, `a#` (field 7) its number and `Fahs` (field 18) its design flow
#                   (`prj_hvac` lists their meaning). `f#` (field 5) is the
#                   path's filter number, 0 for none; the filter acts on the air crossing the
#                   path in either direction (measured). Same story: the header
#                   comment omits `clr` (always -1 in every sample), so the trailing
#                   `cdvf cfd` sit at 28 and 29, not at 27 and 28. A nonzero cdvf or cfd
#                   appends a name / four data fields, which is why the field COUNT is
#                   checked. `n# == -1` is ambient; `wPmod` is Ch; `w#` is the 1-based wind
#                   pressure profile NUMBER. `s#` is a week schedule multiplying the path's
#                   flow. With `w# == 0`, a nonzero `wPset` is a constant wind pressure (Pa)
#                   on the path's ambient side: positive pushes air from ambient into the zone
#                   (measured on ContamX 3.4.1.7: wPset +5 / -5 Pa on the three-zone sample's
#                   ambient -> zone path 1 gives +0.1812 / -0.1654 kg/s through it).
#   source/sink element `nr species type name`, a description line (may be blank), then
#                   the data line(s) by type (TN 1887r1 Appendix A section 9):
#     ccf           `G R u_G u_R` (kg/s; kg/s per unit mass fraction)
#     cut           `G x_cut u_G u_C` (kg/s; kg/kg)
#     eds           `G0 k u_G u_k` (kg/s; 1/s, the decay rate)
#     brs           `M u_M` (kg)
#     prs           `G x u_G` (kg/(s Pa^x); -)
#     dvs           `v_d A u_V u_A` (m/s; m2)
#     drs           `k_d u_k` (1/s)
#     plm           `a b t_p u_a u_tp` (kg/s; -; s); ContamX raises the time to the power
#                   in HOURS (measured)
#     pkm           `a b t_p u_a u_tp` (kg/s; -; s)
#     sup           `n`, then a line of the n sub-element numbers
#     bls, dvr      one data line each; refused when referenced
#   source/sink     `# z# e# s# c# mult CC0 (X,Y,H)min (X,Y,H)max clr u[1] cdvf cfd`.
#   occupancy schedule `# npts u_XYZ name`, a description line (may be blank), then `npts`
#                   lines `hh:mm:ss zone X Y relHt`; zone 0 is out of the building. X, Y and
#                   relHt only place an occupant in a 1-D zone and are ignored. The last time
#                   must be 24:00:00: without it ContamX 3.4.1.7 stops during the run.
#   exposure        `# gen ncg cgmlt` and one more integer: ContamX 3.4.1.7 refuses the
#                   record without the fifth field (TN 1887 lists four), whose value has no
#                   effect. Then a description line, a line of 12 occupancy-schedule numbers
#                   (one per day type) and `ncg` lines `species ps cgmax u_cg vf_type
#                   [vf_node]`: `ps` a week schedule (0 none), `cgmax` in kg/s per person,
#                   multiplied by `cgmlt` persons. With `gen` 0 nothing is generated.
# --------------------------------------------------------------------------------------

_ZONE_FIELDS = 19
_PATH_FIELDS = 30
_STEADY_LABEL = "steady simulation"

_POWERLAW_SQRT_RHO = {"plr_orfc", "plr_leak1", "plr_leak2", "plr_leak3", "plr_crack"}
_POWERLAW_MASS = {"plr_fcn", "plr_test1", "plr_test2", "plr_conn", "plr_stair", "plr_shaft"}
_POWERLAW_VOLUME = {"plr_qcn"}
_POWERLAW = _POWERLAW_SQRT_RHO | _POWERLAW_MASS | _POWERLAW_VOLUME
_QUADRATIC = {"qfr_qab", "qfr_fab", "qfr_crack", "qfr_test2"}
_DOOR = {"dor_door", "dor_pl2"}
_DAMPER = {"plr_bdq", "plr_bdf"}
_FAN_CONST = {"fan_cmf", "fan_cvf"}
_SOURCE_TYPES = {"ccf", "cut", "eds", "brs", "prs", "dvs", "drs", "plm", "pkm"}
_REFUSED_SOURCES = {
    "bls": "a boundary-layer diffusion sink, which needs the adsorbent's own storage state",
    "dvr": "deposition with resuspension, which needs the surface loading as state",
    "sup": "a super source/sink element (several elements as one)",
}
# A schedule TRIGGERS these (once, at its first nonzero value); it is not a multiplier.
_TRIGGERED_SOURCES = {"eds", "brs", "plm", "pkm"}
_DAYS_IN_MONTH = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_CONTAMINANT_MODES = {0: "none", 1: "steady", 2: "transient", 3: "cyclic"}
_INTEGRATION = {0: "trapezoid", 1: "short_time_step", 2: "cvode"}
_SHAPES = {0: "rectangular", 1: "trapezoidal"}
_VARIABLE_PRESSURE = 1  # the zone-flags bit of a zone whose pressure is solved
_VARIABLE_CONTAMINANTS = 2  # ... and of a zone whose concentrations are solved
_OUTSIDE_BUILDING_VOLUME = 16  # ... and of a zone left out of the building volume


@dataclass
class PrjElement:
    nr: int
    dtype: str
    name: str
    data: list[list[float]]  # data lines, tokens as floats


@dataclass
class PrjPath:
    nr: int
    from_zone: int  # -1 = ambient
    to_zone: int
    element_nr: int
    z: float
    mult: float
    wPset: float
    Ch: float
    azimuth: float
    profile_nr: int
    edge_columns: list[int] = field(default_factory=list)  # columns of q for this path
    schedule_nr: int = 0  # week schedule multiplying the flow; 0 = none
    filter_nr: int = 0  # filter on the path (either flow direction); 0 = none
    flags: int = 0  # the path's flag bits (8..64: an air handler's paths)
    ahs_nr: int = 0  # the AHS of a supply or return point; 0 = none
    design_flow: float = 0.0  # an AHS path's design flow (kg/s)
    control_nr: int = 0  # control node acting as its schedule would; 0 = none


@dataclass
class PrjTerminal:
    junction_nr: int
    zone_nr: int  # the zone the terminal opens into; -1 = ambient
    edge_columns: list[int]  # its column of q


@dataclass
class PrjSegment:
    nr: int
    edge_columns: list[int]  # its column of q


@dataclass
class PrjSource:
    nr: int
    zone_nr: int
    element_nr: int
    source_type: str  # ccf | cut | eds | brs | prs | dvs | drs | plm | pkm
    params: list[float]
    mult: float
    species: int = 0  # 0-based index of the source element's species
    schedule_nr: int = 0  # week schedule multiplying the rate; 0 = none
    control_nr: int = 0  # control node acting as its schedule would; 0 = none


@dataclass(frozen=True)
class RunControl:
    """A project's run control: what to simulate and when.

    Airflow transient or steady; contaminants none/steady/transient/cyclic; the integration
    method and its weight (1 = implicit Euler); the steady simulation's day of the year and
    time of day (s); the transient run's start and end day of the year and time of day (s);
    time step and output step (s); the steady weather's day type (1-12); the weather and
    ambient-concentration file names (None when the project names none); whether a zone's
    air-mass change enters its airflow balance (CONTAM's dodMdt option).
    """

    transient_airflow: bool
    contaminants: str
    integration: str
    integration_weight: float
    steady_day: int
    steady_time: float
    start_day: int
    start_time: float
    end_day: int
    end_time: float
    time_step: float
    output_step: float
    day_type: int
    weather_file: str | None
    ambient_file: str | None
    zone_mass_change: bool

    @property
    def duration(self) -> float:
        """Length of the transient run (s)."""
        return (self.end_day - self.start_day) * 86400.0 + self.end_time - self.start_time

    def steady_calendar(self) -> Calendar:
        """The calendar of the steady simulation: its day, time and day type."""
        return Calendar(
            start_day=self.steady_day,
            start_time=self.steady_time % 86400.0,
            start_day_type=self.day_type,
        )


def _clock(hms: str) -> float:
    h, m, s = (int(v) for v in hms.split(":"))
    return 3600.0 * h + 60.0 * m + s


def _code(table: dict[int, str], token: str, what: str) -> str:
    try:
        return table[int(token)]
    except ValueError as exc:
        raise ValueError(f"prj: {what} {token!r} is not an integer code") from exc
    except KeyError as exc:
        raise ValueError(f"prj: {what} {token} is not one of {sorted(table)}") from exc


def _date(token: str) -> int:
    try:
        month = _MONTHS.index(token[:3]) + 1
        day = int(token[3:])
    except ValueError as exc:
        raise ValueError(f"prj: {token!r} is not a CONTAM date (MmmDD)") from exc
    if not 1 <= day <= _DAYS_IN_MONTH[month - 1]:
        raise ValueError(
            f"prj: {token!r} is not a CONTAM date: {_MONTHS[month - 1]} has days "
            f"1-{_DAYS_IN_MONTH[month - 1]}"
        )
    return _DAYS_BEFORE_MONTH[month - 1] + day


@dataclass
class Project:
    """A CONTAM project as read by `read_prj`: the network, its airflow laws and
    head terms, zones and their temperatures and volumes, species, initial mass fractions,
    sources and ambient conditions, the run control, and the schedules as `inputs`.
    `project_to_model` builds the model from it."""

    net: Network
    laws: list
    heads: list
    zones: list[str]
    ambient: str
    paths: list[PrjPath]
    species: list[str]
    T_zone: torch.Tensor
    zone_volumes: torch.Tensor
    g: float
    ambient_conditions: dict[str, float]
    profiles: dict[int, WindProfile]
    x0: torch.Tensor  # (n_zones, K)
    sources: list[PrjSource]
    kinds: list[str]
    # CONTAM numbers zones; it does not promise they are 1..N in file order, and
    # `sources_from_project` resolves a source's `z#` through this map rather than
    # assuming `zones[nr - 1]`.
    zone_nr_to_name: dict[int, str]
    # The file's `densZP` run-control flag (see `_read_density_options`).
    density_uses_zone_pressure: bool = False
    run_control: RunControl | None = None
    # Week schedules by CONTAM number, and the zone and path schedules as inputs: zone
    # temperatures on "T", path flow multipliers on "flow_multiplier.<kind>", fan-curve
    # speed ratios on "fan_speed.<kind>".
    schedules: dict[int, WeekSchedule] = field(default_factory=dict)
    inputs: list[Input] = field(default_factory=list)
    # Each species' default ambient mass fraction (K,), kg/kg.
    ambient_mass_fractions: Tensor | None = None
    # Law kinds wrapped in `Scaled` (a scheduled path among their edges): kind -> edges.
    multiplier_edges: dict[str, int] = field(default_factory=dict)
    # Fan-curve kinds with a speed schedule ("fan_speed.<kind>"): kind -> edges.
    speed_edges: dict[str, int] = field(default_factory=dict)
    # Constant wind pressure per edge of a kind (Pa, on the ambient side), kind -> (n_edges,).
    constant_wind_pressure: dict[str, Tensor] = field(default_factory=dict)
    # Each zone's flag bits as the file gives them, by zone name.
    zone_flags: dict[str, int] = field(default_factory=dict)
    source_path: Path | None = None
    # The simulated species' records, in the order of `species`.
    species_records: list[Species] = field(default_factory=list)
    # Each zone's kinetic reaction, by zone name.
    zone_reactions: dict[str, KineticReaction] = field(default_factory=dict)
    # The filter on each filtered edge, by the edge's `(source, target, key)`.
    edge_filters: dict = field(default_factory=dict)
    # Duct junction nodes in junction-number order (their species rows follow the zones'),
    # their initial mass fractions (n_junctions, K), the terminals and segments with their
    # columns of q, each week schedule's ContamW unit type, and the number of terminals
    # (one opening each, on "terminal_opening.duct_terminal") when one is scheduled.
    junctions: list[str] = field(default_factory=list)
    junction_x0: torch.Tensor | None = None
    terminals: list[PrjTerminal] = field(default_factory=list)
    segments: list[PrjSegment] = field(default_factory=list)
    schedule_units: dict[int, int] = field(default_factory=dict)
    terminal_openings: int = 0
    # Simple air-handling systems: their plenums (zero gauge pressure in the airflow solve),
    # the zero-volume ones (no air held), their `AirHandlerFlows` closures, and each one's
    # kind with its number of edges ("flow_multiplier.<kind>", "outdoor_air_fraction.<kind>").
    flow_balanced: list[str] = field(default_factory=list)
    storage_free: list[str] = field(default_factory=list)
    closures: list = field(default_factory=list)
    air_handler_edges: dict[str, int] = field(default_factory=dict)
    # Duct junction node names by CONTAM junction number.
    junction_nr_to_name: dict[int, str] = field(default_factory=dict)
    # The control nodes as read (by number), and the plan of the ones the model builds
    # (None: no actuator and no named report node); `project_to_model` builds a new
    # `ControlNetwork` from the plan for every model.
    control_nodes: dict[int, PrjControlNode] = field(default_factory=dict)
    control_plan: ControlPlan | None = None
    # The occupants (CONTAM's exposures), in exposure-number order: "occupant <nr>".
    occupants: list = field(default_factory=list)

    @property
    def building_zones(self) -> list[str]:
        """The nodes of the building's conditioned space, as ContamX counts it for its
        building air change rate (measured): every zone without the "outside the building
        volume" flag (air handlers' plenums included), in zone order, then every duct
        junction."""
        inside = [z for z in self.zones if not self.zone_flags.get(z, 0) & _OUTSIDE_BUILDING_VOLUME]
        return inside + list(self.junctions)

    def inputs_for(self, model) -> list[Input]:
        """The project's inputs that `model` can take: a model without a species layer (a run
        control that simulates no contaminants) has no source multipliers to write and no
        occupants' generation (their presence and schedule multipliers) to spread."""
        if "species" in model.transport:
            return list(self.inputs)
        occupant_keys = {k for o in self.occupants for k in (o.presence_key, o.multiplier_key)}
        return [
            i
            for i in self.inputs
            if not i.key.startswith("species.") and i.key not in occupant_keys
        ]

    def path_flows(self, q: torch.Tensor) -> torch.Tensor:
        """Net mass flow per path in path-number order (a doorway sums its two edges).

        `q` is the air layer's flow vector, which `KirchhoffLayer` lays out in element-
        KIND blocks, in `self.laws` order -- NOT in path order. Each path's
        `edge_columns` already carries that translation.
        """
        cols = [torch.as_tensor(p.edge_columns, dtype=torch.long) for p in self.paths]
        return torch.stack([q[..., c].sum(-1) for c in cols], dim=-1)

    def terminal_flows(self, q: torch.Tensor) -> torch.Tensor:
        """Flow out of each duct terminal into its zone (kg/s), in junction-number order
        (ContamX's `getDuctTerminalFlow` order and sign)."""
        cols = torch.tensor([t.edge_columns[0] for t in self.terminals], dtype=torch.long)
        return q[..., cols]

    def segment_flows(self, q: torch.Tensor) -> torch.Tensor:
        """Flow along each duct segment, from its first junction to its second (kg/s), in
        segment-number order."""
        cols = torch.tensor([s.edge_columns[0] for s in self.segments], dtype=torch.long)
        return q[..., cols]

    def zone_mass_fractions(self, x: torch.Tensor) -> torch.Tensor:
        """The zones' rows of a species state (the junctions' rows follow them)."""
        return x[..., : len(self.zones), :]

    def sensed_edge(self, kind: int, nr: int) -> tuple[int, float]:
        """The `"air.q"` column and sign of what a sensor of `kind` (2 path, 4 duct segment,
        6 terminal) `nr` measures, as `path_flows`, `segment_flows` and `terminal_flows`
        read them; refuses a two-way path (two edges)."""
        if kind == 2:
            path = next((p for p in self.paths if p.nr == nr), None)
            if path is None:
                raise ValueError(f"prj: no path {nr}")
            if len(path.edge_columns) != 1:
                raise ValueError(f"prj: path {nr} is a two-way opening (two edges)")
            return int(path.edge_columns[0]), 1.0
        if kind == 4:
            seg = next((s for s in self.segments if s.nr == nr), None)
            if seg is None:
                raise ValueError(f"prj: no duct segment {nr}")
            return int(seg.edge_columns[0]), 1.0
        term = next((t for t in self.terminals if t.junction_nr == nr), None)
        if term is None:
            raise ValueError(f"prj: no terminal at junction {nr}")
        return int(term.edge_columns[0]), 1.0

    def control_outputs(self, history: Tensor) -> Tensor:
        """The named report nodes' values (ContamX's API outputs, in node order) from a
        history of the network's outputs `(..., n_blocks)`."""
        if self.control_plan is None:
            raise ValueError(
                "prj: the project has no control plan (no actuator and no named report node)"
            )
        positions = [pos for _, pos in self.control_plan.outputs]
        return history[..., positions]


class _Lines:
    """Cursor over the file's lines with the two ways CONTAM records are laid out."""

    def __init__(self, text: str) -> None:
        self.lines = [ln.rstrip("\r\n") for ln in text.splitlines()]
        self.i = 0

    def raw(self) -> str:
        if self.i >= len(self.lines):
            raise ValueError("prj: file ended in the middle of a record (no '* end project')")
        line = self.lines[self.i]
        self.i += 1
        return line

    def record(self) -> list[str]:
        """Next non-comment, non-blank line, split on whitespace, trailing `!` comment cut."""
        while True:
            line = self.raw()
            body = line.split("!", 1)[0].strip()
            if body:
                return body.split()

    def skip_section(self) -> None:
        while self.raw().strip() != "-999":
            pass

    def expect_end(self, where: str) -> None:
        tok = self.record()
        if tok != ["-999"]:
            raise ValueError(f"prj: expected -999 after {where}, found {tok}")


def _is_number(token: str) -> bool:
    try:
        float(token)
    except ValueError:
        return False
    return True


def _section_header(lines: _Lines) -> tuple[int, str]:
    line = lines.raw()
    while not line.strip():
        line = lines.raw()
    count, sep, name = line.partition("!")
    if not sep or not count.split():
        raise ValueError(f"prj: expected a 'N ! <section>:' header, found {line.strip()!r}")
    return int(count.split()[0]), name.strip().rstrip(":").strip()


def _read_ambient_block(lines: _Lines) -> tuple[dict[str, float], int] | None:
    """Consume the data lines under one `! Ta Pb Ws Wd` header; return the steady one and
    its day type.

    CONTAM writes one such line per simulation case (steady, wind pressure test, ...), each
    labelled by its own trailing comment. Only the `steady simulation` line is the project's
    ambient state -- taking the first or the last of them is wrong.
    """
    found: tuple[dict[str, float], int] | None = None
    while lines.i < len(lines.lines):
        body, _, comment = lines.lines[lines.i].partition("!")
        tok = body.split()
        if len(tok) < 4 or not all(_is_number(t) for t in tok[:4]):
            break  # a comment line, or the next block
        lines.i += 1
        if _STEADY_LABEL in comment:
            if len(tok) < 6:
                raise ValueError(
                    f"prj: the {_STEADY_LABEL!r} line has no day type (field 5): "
                    f"{lines.lines[lines.i - 1].strip()!r}"
                )
            found = (
                {
                    "Ta": float(tok[0]),
                    "Pb": float(tok[1]),
                    "Ws": float(tok[2]),
                    "Wd": float(tok[3]),
                },
                int(tok[5]),
            )
    return found


def _read_density_options(line: str) -> tuple[bool, bool]:
    """`densZP` and `dodMdt` from the `!tsdens relax tsmaxi cnvgSS densZP stackD dodMdt`
    data line.

    `densZP = 1` makes ContamX evaluate each zone's air density at the zone's ABSOLUTE
    pressure, `Pb + P_zone`, instead of at the barometric pressure `Pb` alone. The
    correction is tiny in the density itself (|P_zone| / Pb, ~6e-6 for a 20 K stack over
    1.5 m) but a stack flow is driven by a density DIFFERENCE, which amplifies it by
    rho / |delta rho| (~14 at 20 K): ignoring it left a flat 4.1-4.4e-5 relative gap to
    ContamX over the whole +-20 K sweep of `test_OneZoneWthCtmStack-UseApi.prj`, the one
    fixture that sets it. `project_to_model` honours it (see `ZonePressureDensity`).

    `stackD = 1` asks ContamX for a variable-density stack-pressure calculation (density
    varying with height rather than one value per zone); noodl physics' `Stack` holds one density
    per node, so a project asking for it is REFUSED rather than silently simulated with
    uniform densities. `tsdens`, `relax`, `tsmaxi` and `cnvgSS` govern ContamX's own
    iteration. `dodMdt = 1` puts each zone's air-mass change dM/dt into its airflow balance,
    which matters when a zone temperature changes (a schedule); it is returned for the run
    control, and `simulate`'s `air_mass_change` implements it.
    """
    tok = line.split()
    if len(tok) < 7:
        raise ValueError(
            f"prj: the '!tsdens ... densZP stackD dodMdt' data line has {len(tok)} fields, "
            f"expected at least 7: {line.strip()!r}"
        )
    dens_zp, stack_d = int(tok[4]), int(tok[5])
    if stack_d != 0:
        raise ValueError(
            f"prj: stackD = {stack_d} asks for a variable-density stack calculation "
            f"(density varying with height); noodl physics holds one density per node, so "
            f"this is unsupported"
        )
    return dens_zp != 0, int(tok[6]) != 0


def _read_run_control(lines: _Lines) -> tuple[dict[str, float], float, bool, RunControl]:
    ambient: dict[str, float] | None = None
    day_type: int | None = None
    g: float | None = None
    dens_zp = False
    fields: dict = {}
    files: dict[str, str | None] = {}
    while True:
        line = lines.raw()
        stripped = line.strip()
        if stripped == "-999":
            break
        body, _, comment = line.partition("!")
        if not stripped.startswith("!") and (
            "weather file" in comment or "contaminant file" in comment
        ):
            name = body.strip()
            files["weather" if "weather file" in comment else "ambient"] = (
                None if name.lower() == "null" else name
            )
            continue
        if not stripped.startswith("!"):
            continue
        if stripped[1:].split()[:1] == ["Ta"]:
            block = _read_ambient_block(lines)
            if block is not None:
                ambient, day_type = block
        elif stripped.startswith("!tsdens"):
            dens_zp, fields["zone_mass_change"] = _read_density_options(lines.raw())
        elif stripped.startswith("!dens"):
            g = float(lines.raw().split()[1])
        elif stripped.startswith("!sim_af"):
            mode = int(lines.raw().split()[0])
            if mode not in (0, 1):
                raise ValueError(
                    f"prj: the run control's airflow mode is {mode} (duct balancing, a "
                    f"building airflow test or a pressurization test), which is unsupported"
                )
            fields["transient_airflow"] = mode == 1
        elif stripped.startswith("!sim_mf"):
            fields["contaminants"] = _code(
                _CONTAMINANT_MODES,
                lines.raw().split()[0],
                "the contaminant simulation mode (sim_mf)",
            )
            for _ in range(3):
                row = lines.raw()
                if "(trace)" in row:
                    fields["integration_weight"] = float(row.split()[6])
        elif stripped.startswith("!mf_solver"):
            fields["integration"] = _code(
                _INTEGRATION,
                lines.raw().split()[0],
                "the contaminant integration method (mf_solver)",
            )
        elif stripped.startswith("!date_st"):
            d = lines.raw().split()
            fields.update(
                steady_day=_date(d[0]),
                steady_time=_clock(d[1]),
                start_day=_date(d[2]),
                start_time=_clock(d[3]),
                end_day=_date(d[4]),
                end_time=_clock(d[5]),
                time_step=_clock(d[6]),
                output_step=_clock(d[7]),
            )
    if ambient is None:
        raise ValueError(
            "prj: the run-control section has no 'Ta Pb Ws Wd' data line labelled "
            f"{_STEADY_LABEL!r}; that line IS the project's ambient state, and the other "
            "cases (a wind pressure test, say) are not interchangeable with it"
        )
    if g is None:
        raise ValueError("prj: the run-control section lacks the '!dens grav' line")
    fields["day_type"] = day_type
    for key in ("weather", "ambient"):
        if key in files:
            fields[f"{key}_file"] = files[key]
    for f in dataclasses.fields(RunControl):
        if f.name not in fields:
            raise ValueError(f"prj: the run-control section lacks {f.name}")
    return ambient, g, dens_zp, RunControl(**fields)


def _read_contaminants(lines: _Lines, count: int) -> list[int]:
    """The `N ! contaminants:` section: N species NUMBERS, then no terminator.

    The indices are whitespace-separated and CONTAM writes them all on ONE line (`   1 2 3`),
    so this counts TOKENS, not lines. A per-line loop happens to work for a single-species
    project and then eats the `N ! species:` header of every other one -- verified on
    `reg_solverContTrace-mz-MH-trans-3day.prj` (2 contaminants, `   1 2`) and
    `test_OneFloorWpcAddMf.prj` (3, `   1 2 3`). The section has no -999 of its own: the
    species section follows it directly.
    """
    numbers: list[int] = []
    while len(numbers) < count:
        numbers += [int(v) for v in lines.record()]
    if len(numbers) != count:
        raise ValueError(
            f"prj: the 'contaminants' section promises {count} species indices but its "
            f"lines carry {len(numbers)}"
        )
    return numbers


class ContamCompatibilityWarning(UserWarning):
    """The reader follows ContamX where ContamX ignores data the file carries.

    Filter it with `warnings.filterwarnings("ignore", category=ContamCompatibilityWarning)`.
    """


def _warn_reverse_uvgi(flt) -> None:
    """One warning per UVGI filter the air crosses against its path's direction."""
    warnings.warn(
        f"UVGI filter {flt.name!r}: air crosses it against its path's direction, where "
        f"ContamX applies a fixed UV dose of 1 J/m2 (efficiency 1 - exp(-k) for a species of "
        f"UV susceptibility k), not the Penn State model; noodl physics follows ContamX",
        ContamCompatibilityWarning,
        stacklevel=2,
    )


#: A step of a model with a UVGI filter has converged when the flows its `FilterTransmission`
#: read are the flows the pass produced: the airflow layer's flow fixed-point residual
#: (kg/s), and its pressures (Pa), between passes. The airflow does not depend on the
#: contaminants, so the second pass, fed the first pass's flows, returns them unchanged (its
#: Newton solve starts converged) and the step stops there; a residual of 1e-12 kg/s moves a
#: UVGI pass fraction by X 1e-12 / F, far below ContamX's float32 inputs for any flow above
#: 1e-6 kg/s.
UVGI_FLOW_TOL = 1e-12
UVGI_PRESSURE_TOL = 1e-9


def _warn_ignored_decay(species: list[Species]) -> None:
    """One warning per simulated species whose record carries a nonzero decay constant."""
    for sp in species:
        if sp.decay != 0.0:
            warnings.warn(
                f"prj: species {sp.name!r} has a decay constant of {sp.decay:g} 1/s. ContamX "
                f"ignores a species' decay, so noodl does too. To model the decay, add a "
                f"DepositionRateSink(node, rate) in each zone, or a KineticReaction with a "
                f"negative coefficient of the species on itself.",
                ContamCompatibilityWarning,
                stacklevel=3,
            )


def _read_species(lines: _Lines, count: int, out: list[tuple[int, bool, Species]]) -> None:
    """`(number, simulated, Species)` per record; the name is the last field."""
    for _ in range(count):
        tok = lines.record()
        description = lines.raw().strip()  # the species' description line
        out.append(
            (
                int(tok[0]),
                tok[1] == "1",
                Species(
                    tok[-1],
                    molar_mass=float(tok[3]),
                    mean_diameter=float(tok[4]),
                    effective_density=float(tok[5]),
                    decay=float(tok[6]),
                    diffusivity=float(tok[7]),
                    default_mass_fraction=float(tok[8]),
                    non_trace=tok[2] == "1",
                    uv_susceptibility=float(tok[10]),
                    description=description,
                ),
            )
        )
    lines.expect_end("species")


def _simulated_species(
    rows: list[tuple[int, bool, Species]], contaminants: list[int]
) -> list[Species]:
    """The simulated species in file order, which must be the contaminants list."""
    simulated = [nr for nr, sim, _ in rows if sim]
    if contaminants != simulated:
        raise ValueError(
            f"prj: the 'contaminants' section lists species {contaminants} but the species "
            f"section marks {simulated} as simulated; a contaminant list that differs from "
            f"the simulated species in file order is unsupported"
        )
    out = []
    for nr, sim, sp in rows:
        if sim and sp.non_trace:
            raise ValueError(
                f"prj: species {nr} ({sp.name!r}) is non-trace: it changes the air density, "
                f"which noodl physics does not model (unsupported)"
            )
        if sim:
            out.append(sp)
    return out


def _read_reactions(lines: _Lines, count: int, out: dict[int, KineticReaction]) -> None:
    """`nr nkrd name`, a description line, then `nkrd` lines `product reactant k`; a pair
    given twice is refused."""
    for _ in range(count):
        tok = lines.record()
        nr, n_pairs = int(tok[0]), int(tok[1])
        name = tok[2] if len(tok) > 2 else ""
        lines.raw()  # description (may be blank)
        coefficients: dict[tuple[str, str], float] = {}
        for _ in range(n_pairs):
            product, reactant, coef = lines.record()[:3]
            pair = (product, reactant)
            if pair in coefficients:
                raise ValueError(
                    f"prj: kinetic reaction {nr} ({name!r}) gives the pair (product "
                    f"{product!r}, reactant {reactant!r}) twice; a repeated pair is "
                    f"unsupported"
                )
            coefficients[pair] = float(coef)
        out[nr] = KineticReaction(coefficients, name=name)
    lines.expect_end("kinetic reactions")


_REFUSED_FILTERS = {
    "gf0": "a gaseous filter whose efficiency depends on its loading",
}
# A `uv1` element's data: 14 values, which ContamX reads as one stream whatever the line
# breaks (measured): S_design u_design F_design k_design age_flag C0 C1 C2 C3 C4 K0 K1 u_u u_F
# (the last two the display units).
_UVGI_VALUES = 14


def _read_filter_elements(lines: _Lines, count: int, out: dict[int, tuple[str, str, list]]) -> None:
    for _ in range(count):
        tok = lines.record()
        nr, ftype = int(tok[0]), tok[1]
        name = tok[7] if len(tok) > 7 else ""
        lines.raw()  # description (may be blank)
        if ftype in ("cef", "pf0"):
            rows = [lines.record() for _ in range(int(lines.record()[0]))]
            data = (
                [(r[0], float(r[1])) for r in rows]
                if ftype == "cef"
                else [(float(r[0]), float(r[1])) for r in rows]
            )
            out[nr] = (ftype, name, data)
        elif ftype == "uv1":
            values: list[str] = []
            while len(values) < _UVGI_VALUES:
                values += lines.record()
            if len(values) != _UVGI_VALUES:
                raise ValueError(
                    f"prj: UVGI filter element {nr} ({name!r}) needs "
                    f"{_UVGI_VALUES} values, got {len(values)} before the next "
                    f"line"
                )
            for i in (4, 12, 13):
                if not values[i].lstrip("+-").isdigit():
                    raise ValueError(
                        f"prj: UVGI filter element {nr} ({name!r}): value "
                        f"{i + 1} must be an integer (ContamX refuses "
                        f"{values[i]!r})"
                    )
            out[nr] = (ftype, name, values)
        elif ftype == "spf":
            n = int(lines.record()[0])
            subs: list[int] = []
            while len(subs) < n:
                subs += [int(v) for v in lines.record()]
            out[nr] = (ftype, name, subs)
        else:
            why = _REFUSED_FILTERS.get(ftype, "an unknown filter type")
            raise ValueError(
                f"prj: filter element {nr} ({name!r}) has type {ftype!r}, {why} (unsupported)"
            )
    lines.expect_end("filter elements")


def _read_filters(lines: _Lines, count: int, out: dict[int, int]) -> None:
    """Filter number -> filter element number; initial loadings are skipped."""
    for _ in range(count):
        tok = lines.record()
        nr, element, n_sub = int(tok[0]), int(tok[1]), int(tok[2])
        for _ in range(n_sub):
            row = lines.record()  # `load nsload`
            if len(row) < 2:
                raise ValueError(
                    f"prj: filter {nr} needs the pair `load nsload` on one line "
                    f"for each sub-element, got {' '.join(row)!r} (ContamX "
                    f"refuses the split layout)"
                )
            n_loads = int(row[1])
            for _ in range(n_loads):
                lines.record()
        out[nr] = element
    lines.expect_end("filters")


def _filter_object(
    nr: int,
    elements: dict[int, tuple[str, str, list]],
    species: list[str],
    chain: tuple[int, ...] = (),
):
    """Filter element `nr` as a filter object (a super filter's stages recursively)."""
    try:
        ftype, name, data = elements[nr]
    except KeyError as exc:
        raise KeyError(
            f"prj: filter element {nr} is not defined in the 'filter elements' section"
        ) from exc
    if ftype == "cef":
        unknown = sorted(s for s, _ in data if s not in species)
        if unknown:
            raise KeyError(
                f"prj: filter element {nr} ({name!r}) names species {unknown}, "
                f"which the project does not simulate"
            )
        return ConstantEfficiencyFilter(dict(data), name=name)
    if ftype == "pf0":
        try:
            return ParticleFilter([d for d, _ in data], [e for _, e in data], name=name)
        except ValueError as exc:
            raise ValueError(f"prj: filter element {nr}: {exc}") from exc
    if ftype == "uv1":
        v = [float(x) for x in data]
        age = int(data[4])
        if age not in (0, 1):
            raise ValueError(
                f"prj: UVGI filter element {nr} ({name!r}): the age-model flag "
                f"must be 0 or 1, got {age}"
            )
        try:
            return UVGIFilter(
                design_survival=v[0],
                design_velocity=v[1],
                design_mass_flow=v[2],
                design_rate_constant=v[3],
                output_coefficients=v[5:10],
                age_coefficients=v[10:12] if age else None,
                name=name,
            )
        except ValueError as exc:
            raise ValueError(f"prj: filter element {nr}: {exc}") from exc
    if nr in chain:
        raise ValueError(f"prj: filter element {nr} ({name!r}) contains itself")
    return FilterSeries(
        [_filter_object(k, elements, species, (*chain, nr)) for k in data], name=name
    )


def _read_day_schedules(lines: _Lines, count: int, out: dict[int, DaySchedule]) -> None:
    for _ in range(count):
        tok = lines.record()
        nr, npts, shape = int(tok[0]), int(tok[1]), int(tok[2])
        if shape not in _SHAPES:
            raise ValueError(f"prj: day schedule {nr} has shape {shape}; 0 or 1 expected")
        lines.raw()  # description (may be blank)
        pts = [lines.record() for _ in range(npts)]
        out[nr] = DaySchedule(
            [_clock(p[0]) for p in pts],
            [float(p[1]) for p in pts],
            shape=_SHAPES[shape],
            name=tok[5] if len(tok) > 5 else "",
        )
    lines.expect_end("day-schedules")


def _read_week_schedules(
    lines: _Lines,
    count: int,
    days: dict[int, DaySchedule],
    out: dict[int, WeekSchedule],
    units: dict[int, int],
) -> None:
    """Week schedules by number, and each one's ContamW unit type into `units`."""
    order = sorted(days)
    for _ in range(count):
        tok = lines.record()
        nr = int(tok[0])
        units[nr] = int(tok[1])
        lines.raw()  # description (may be blank)
        js = [int(v) for v in lines.record()]
        missing = sorted({j for j in js if j not in days})
        if missing:
            raise KeyError(
                f"prj: week schedule {nr} names day schedule(s) {missing}, which "
                f"the 'day-schedules' section does not define"
            )
        out[nr] = WeekSchedule(
            [days[k] for k in order],
            [order.index(j) + 1 for j in js],
            name=tok[3] if len(tok) > 3 else "",
        )
    lines.expect_end("week-schedules")


@dataclass
class PrjExposure:
    """An exposure record: one occupant (or `multiplier` people) as the file gives it."""

    nr: int
    generates: bool
    multiplier: float
    description: str
    day_schedules: list[int]  # occupancy schedule per day type 1-12
    generation: list[tuple[str, int, float]]  # (species, week schedule, kg/s per person)


def _read_occupancy_schedules(
    lines: _Lines, count: int, out: dict[int, list[tuple[float, int]]]
) -> None:
    """Occupancy schedules by number: (time of day in s, zone number; 0 out) per point.
    A number given twice and a point line that is not `hh:mm:ss zone ...` are refused by
    name."""
    for _ in range(count):
        tok = lines.record()
        nr, npts = int(tok[0]), int(tok[1])
        if nr in out:
            raise ValueError(f"prj: occupancy schedule {nr} is defined twice")
        lines.raw()  # description (may be blank)
        points = []
        for _ in range(npts):
            pt = lines.record()
            try:
                points.append((_clock(pt[0]), int(pt[1])))
            except (IndexError, ValueError) as exc:
                raise ValueError(
                    f"prj: occupancy schedule {nr}: point line "
                    f"{' '.join(pt)!r} is not 'hh:mm:ss zone X Y relHt'"
                ) from exc
        out[nr] = points
    lines.expect_end("occupancy schedules")


def _read_exposures(lines: _Lines, count: int, out: list[PrjExposure]) -> None:
    """Exposure records in file order, numbered 1, 2, ... in that order (TN 1887); a record
    out of that order, a malformed generation line and a generation read from a value file
    are refused by name."""
    for _ in range(count):
        tok = lines.record()
        if len(tok) < 5:
            raise ValueError(
                f"prj: exposure record {' '.join(tok)!r} has {len(tok)} fields; "
                f"ContamX reads five fields (nr gen ncg cgmlt and one more) and "
                f"refuses this record"
            )
        nr, gen, ncg, mult = int(tok[0]), int(tok[1]), int(tok[2]), float(tok[3])
        if nr != len(out) + 1:
            raise ValueError(
                f"prj: exposure {nr} is not numbered in order: exposures are "
                f"numbered 1, 2, ... in file order (expected {len(out) + 1})"
            )
        description = lines.raw().strip()
        days = [int(v) for v in lines.record()]
        if len(days) != 12:
            raise ValueError(
                f"prj: exposure {nr} lists {len(days)} occupancy schedules; "
                f"12 (one per day type) expected"
            )
        generation = []
        for _ in range(ncg):
            g = lines.record()
            try:
                vf = int(g[4]) if len(g) > 4 else 0
                record = (g[0], int(g[1]), float(g[2]))
            except (IndexError, ValueError) as exc:
                raise ValueError(
                    f"prj: exposure {nr}: generation line {' '.join(g)!r} is not "
                    f"'species ps cgmax u_cg vf_type'"
                ) from exc
            if vf:
                raise ValueError(
                    f"prj: exposure {nr}'s generation of {g[0]!r} reads a value "
                    f"file (vf_type {vf}); value files are unsupported"
                )
            generation.append(record)
        out.append(PrjExposure(nr, gen != 0, mult, description, days, generation))
    lines.expect_end("exposures")


def _read_initial_concentrations(
    lines: _Lines,
    count: int,
    x0_rows: dict[int, list[float]],
    *,
    what: str = "initial zone concentrations",
) -> None:
    """One row per zone (or junction), `Z# x1 .. xK`; the section's count is VALUES, not
    rows.

    Every other section's header count is a record count, but this one's is zones times
    species: `test_OneFloorWpcAddMf.prj:171` heads TWO zone rows with `6` (2 zones, 3
    species). So read rows to the terminator and use the count as the integrity check it
    is.
    """
    values = 0
    while True:
        tok = lines.record()
        if tok == ["-999"]:
            break
        x0_rows[int(tok[0])] = [float(v) for v in tok[1:]]
        values += len(tok) - 1
    if values != count:
        raise ValueError(
            f"prj: the {what!r} section promises {count} values (rows x species) but its "
            f"rows carry {values}"
        )


def _read_levels(lines: _Lines, count: int, levels: dict[int, float]) -> None:
    for _ in range(count):
        tok = lines.record()
        nr, refht, ni = int(tok[0]), float(tok[1]), int(tok[3])
        levels[nr] = refht
        skipped = 0
        while skipped < ni:  # icon lines, with comments interleaved
            if lines.raw().split("!", 1)[0].strip():
                skipped += 1
    lines.expect_end("levels")


_PROFILE_CURVES = {1: "linear", 2: "spline"}


def _read_profiles(lines: _Lines, count: int, profiles: dict[int, WindProfile]) -> None:
    for _ in range(count):
        tok = lines.record()
        nr, npts, fit = int(tok[0]), int(tok[1]), int(tok[2])
        lines.raw()  # description (may be blank)
        pts = [lines.record() for _ in range(npts)]
        # `type`: 1 linear, 2 cubic spline, 3 trigonometric (Walker and Wilson's fit to the
        # 0/90/180/270 points).
        if fit == 3:
            raise ValueError(
                f"prj: wind pressure profile {nr} ({tok[3] if len(tok) > 3 else 'unnamed'}) "
                f"uses the trigonometric curve fit, which is unsupported; use the linear or "
                f"cubic-spline fit"
            )
        if fit not in _PROFILE_CURVES:
            raise ValueError(
                f"prj: wind pressure profile {nr} has curve-fit type {fit}; CONTAM defines "
                f"1 (linear), 2 (cubic spline) and 3 (trigonometric)"
            )
        profiles[nr] = WindProfile(
            [float(p[0]) for p in pts], [float(p[1]) for p in pts], curve=_PROFILE_CURVES[fit]
        )
    lines.expect_end("wind pressure profiles")


def _read_source_elements(
    lines: _Lines, count: int, source_elements: dict[int, tuple[str, str, list[float]]]
) -> None:
    for _ in range(count):
        tok = lines.record()
        nr, species_name, dtype = int(tok[0]), tok[1], tok[2]
        lines.raw()  # description (may be blank)
        data = [float(v) for v in lines.record()]
        if dtype == "sup":  # `n`, then n sub-element numbers
            subs: list[str] = []
            while len(subs) < int(data[0]):
                subs += lines.record()
        source_elements[nr] = (species_name, dtype, data)
    lines.expect_end("source/sink elements")


def _read_flow_elements(lines: _Lines, count: int, elements: dict[int, PrjElement]) -> None:
    for _ in range(count):
        tok = lines.record()
        nr, dtype, ename = int(tok[0]), tok[2], tok[3] if len(tok) > 3 else ""
        lines.raw()  # description (may be blank)
        data = [[float(v) for v in lines.record()]]
        if dtype == "fan_fan":
            # Cubic fan curve: field 4 of the second data line is the number of measured
            # points, each of which is a line of its own (TN 1887r1 Appendix A; verified
            # by loading `fan_curve_three_zone.prj` in ContamX 3.4.1.7).
            second = [float(v) for v in lines.record()]
            data.append(second)
            for _ in range(int(second[4])):
                data.append([float(v) for v in lines.record()])
        elif dtype.startswith("csf_"):
            for _ in range(int(data[0][0])):  # `npts u_x u_y`, then npts `x y` rows
                data.append([float(v) for v in lines.record()])
        elif dtype == "sup_afe":
            raise ValueError(
                f"prj: element {nr} has type 'sup_afe' (a super airflow element), which "
                f"ContamX 3.4.1.7 itself cannot simulate ('Invalid AFE type'); unsupported"
            )
        elements[nr] = PrjElement(nr, dtype, ename, data)
    lines.expect_end("flow elements")


def _read_zones(
    lines: _Lines, count: int, zones: list[tuple], zone_reactions: dict[int, int]
) -> None:
    for _ in range(count):
        tok = lines.record()
        nr = int(tok[0])
        if len(tok) != _ZONE_FIELDS:
            raise ValueError(
                f"prj: zone {nr} line has {len(tok)} fields, not the {_ZONE_FIELDS} of a "
                f"plain zone; zone names with spaces, and the extra fields a value file or "
                f"a CFD zone writes, are unsupported: {' '.join(tok)}"
            )
        flags, ps, pc, pk, pl = (int(v) for v in tok[1:6])
        if pk:
            zone_reactions[nr] = pk
        rel_ht, vol, T0 = float(tok[6]), float(tok[7]), float(tok[8])
        zname = tok[10]
        rest = tok[11:]
        axs, cdvf, cfd = int(rest[5]), int(rest[6]), int(rest[7])
        if axs:
            raise ValueError(f"prj: zone {nr} is a 1-D convection/diffusion zone (unsupported)")
        if cfd:
            raise ValueError(f"prj: zone {nr} is a CFD zone (unsupported)")
        if cdvf:
            raise ValueError(f"prj: zone {nr} reads a continuous values file (unsupported)")
        zones.append((nr, zname, rel_ht, vol, T0, pl, ps, pc, flags))
    lines.expect_end("zones")


def _read_paths(lines: _Lines, count: int, paths: list[PrjPath], levels: dict[int, float]) -> None:
    for _ in range(count):
        tok = lines.record()
        nr = int(tok[0])
        if len(tok) != _PATH_FIELDS:
            raise ValueError(
                f"prj: path {nr} line has {len(tok)} fields, not the {_PATH_FIELDS} of a "
                f"plain path; a continuous values file or a CFD path writes extra name and "
                f"data fields, and neither is supported: {' '.join(tok)}"
            )
        pzn, pzm, pe, pf, pw, pa, ps, pc, pld = (int(v) for v in tok[2:11])
        rel_ht, mult, wPset, wPmod, wazm, design_flow = (float(v) for v in tok[13:19])
        cdvf, cfd = int(float(tok[28])), int(float(tok[29]))
        if cdvf or cfd:
            raise ValueError(
                f"prj: path {nr} uses a values file (cdvf {cdvf}) or CFD (cfd {cfd}) (unsupported)"
            )
        if pld not in levels:
            raise KeyError(f"prj: path {nr} sits on level {pld}, which the file never defines")
        paths.append(
            PrjPath(
                nr,
                pzn,
                pzm,
                pe,
                levels[pld] + rel_ht,
                mult,
                wPset,
                wPmod,
                wazm,
                pw,
                schedule_nr=ps,
                filter_nr=pf,
                flags=int(tok[1]),
                ahs_nr=pa,
                design_flow=design_flow,
                control_nr=pc,
            )
        )
    lines.expect_end("flow paths")


def _read_sources(
    lines: _Lines,
    count: int,
    sources: list[PrjSource],
    source_elements: dict[int, tuple[str, str, list[float]]],
    species: list[str],
) -> None:
    for _ in range(count):
        tok = lines.record()
        nr, pz, pe, ps, pc = (int(v) for v in tok[:5])
        try:
            sname, dtype, params = source_elements[pe]
        except KeyError as exc:
            raise KeyError(
                f"prj: source {nr} references source/sink element {pe}, which the "
                f"'source/sink elements' section does not define"
            ) from exc
        stype = dtype.split("_")[-1] if "_" in dtype else dtype
        if stype in _REFUSED_SOURCES:
            raise ValueError(
                f"prj: source {nr} uses element {pe} of type {stype!r}, "
                f"{_REFUSED_SOURCES[stype]} (unsupported)"
            )
        if stype not in _SOURCE_TYPES:
            raise ValueError(f"prj: source {nr} uses element type {dtype!r} (unsupported)")
        if ps and stype in _TRIGGERED_SOURCES:
            raise ValueError(
                f"prj: source {nr} is a {stype} source on schedule {ps}; schedule-triggered "
                f"decaying, burst, power-law and peak sources are unsupported"
            )
        if pc and stype in _TRIGGERED_SOURCES:
            raise ValueError(
                f"prj: source {nr} references control node {pc}: a control on a "
                f"triggered source is not supported"
            )
        try:
            k = species.index(sname)
        except ValueError as exc:
            raise KeyError(
                f"prj: source {nr}'s element {pe} names species {sname!r}, which the project "
                f"does not simulate"
            ) from exc
        sources.append(PrjSource(nr, pz, pe, stype, params, float(tok[5]), k, ps, pc))
    lines.expect_end("source/sinks")


def _laminar_transition(C: float, lam: float, n: float) -> float:
    """dp_t (Pa) where CONTAM's laminar law F = lam (rho / mu) dp meets the power law
    F = C dp^n, at RHO_0 and MU_0; 1e-3 Pa when the element has no laminar coefficient."""
    if lam > 0 and n < 1:
        return (C * MU_0 / (lam * RHO_0)) ** (1.0 / (1.0 - n))
    return 1e-3


def _check_edge_order(net: Network, kind: str, cols_in_append_order: list[int]) -> None:
    """Refuse per-edge data appended in an order other than the network's edge order of
    `kind`, which `endpoints(kind)` and the flow layer's dp block follow: a mismatch would
    pair each edge with another edge's coefficients and upstream node, silently."""
    cols_in_network_order = net.edge_index(kind).tolist()
    if cols_in_append_order != cols_in_network_order:
        raise RuntimeError(
            f"prj: element kind {kind!r} built its per-edge coefficients in edge order "
            f"{cols_in_append_order} but the network orders that kind's edges "
            f"{cols_in_network_order}; the upstream-density endpoints would be misaligned"
        )


def fan_curve_element(
    data: list[list[float]], *, kind: str, src, tgt, multiplier, speed_key: str | None
) -> AffinityFan:
    """CONTAM's performance-curve fan by the fan laws. `data` holds the element's lines:
    `lam turb expt rdens fdf sop off`, then the cubic's four coefficients (Pa, in kg/s) and
    the measured points (unused). The shut-off orifice is the element's own power law, in
    the sqrt(rho) family with the upstream density."""
    lam, turb, expt, rdens, fdf, _sop, off = data[0][:7]
    curve = FanCurve(torch.tensor(data[1][:4], dtype=F64), torch.tensor(fdf, dtype=F64), kind=kind)
    C = turb * math.sqrt(RHO_0)
    shutoff = UpstreamDensityPowerLaw(
        torch.tensor(C, dtype=F64),
        torch.tensor(expt, dtype=F64),
        src=src,
        tgt=tgt,
        m=torch.tensor(0.5, dtype=F64),
        rho_ref=RHO_0,
        dp_transition=_laminar_transition(C, lam, expt),
        kind=kind,
    )
    return AffinityFan(
        curve,
        src=src,
        tgt=tgt,
        rho_ref=rdens,
        speed_key=speed_key,
        off=off,
        multiplier=torch.tensor(multiplier, dtype=F64),
        shutoff=shutoff,
        kind=kind,
    )


_SPLINE_FORMS = {
    "fsp": ("pressure", False),
    "qsp": ("pressure", True),
    "psf": ("flow", False),
    "psq": ("flow", True),
}
_SPLINE = {f"csf_{form}" for form in _SPLINE_FORMS}


def spline_element(
    dtype: str, points: list[list[float]], *, kind: str, src, tgt, multiplier
) -> CubicSplineFlow:
    """CONTAM's cubic-spline element (`csf_*`, or the duct `dct_fsp/qsp/psf/psq`) from its
    `x y` points: F(dp), Q(dp), dp(F) or dp(Q)."""
    independent, volume = _SPLINE_FORMS[dtype[-3:]]
    return CubicSplineFlow(
        torch.tensor([p[0] for p in points], dtype=F64),
        torch.tensor([p[1] for p in points], dtype=F64),
        independent=independent,
        volume=volume,
        multiplier=torch.tensor(multiplier, dtype=F64),
        src=src,
        tgt=tgt,
        kind=kind,
    )


def _kind_of(nr: int, dtype: str) -> str:
    """One element KIND per CONTAM element, so each keeps its own laminar transition."""
    if dtype in _POWERLAW:
        return f"pl_{nr}"
    if dtype in _QUADRATIC:
        return f"qf_{nr}"
    if dtype in _DOOR:
        return f"door_{nr}"
    if dtype in _DAMPER:
        return f"bd_{nr}"
    if dtype in _FAN_CONST or dtype == "fan_fan":
        return f"fan_{nr}"
    if dtype in _SPLINE:
        return f"sp_{nr}"
    raise ValueError(f"prj: element {nr} has unsupported type {dtype!r}")
