"""Dynamic-wave options, constitutive laws, junction storage, and overflow loss.

Private submodule of `noodl.apps.sewer.dynwave`; public symbols are re-exported there.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch

from noodl._broadcast import broadcast_shapes
from noodl.apps.sewer.dynwave_terms import (
    DAMPING,
    NORMAL_FLOW_LIMITED,
    SURCHARGE_METHODS,
)
from noodl.apps.sewer.pumps import PumpSet
from noodl.apps.sewer.structures import (
    CIRCULAR,
    RECT_CLOSED,
    RECT_OPEN,
    TINY,
    TRAPEZOIDAL,
    TRIANGULAR,
    Opening,
    OrificeSet,
    OutletSet,
    WeirSet,
)
from noodl.apps.sewer.xsect_tables import LCF, QCF
from noodl.elements.base import ConstitutiveLaw, LawContext, step_rate_factor
from noodl.layers.reaction import Reaction
from noodl.storage import NodeStorage

Tensor = torch.Tensor
F64 = torch.float64
State = dict[str, Tensor]
Drivers = dict[str, Tensor]

#: The carried keys of the link settings (regulators and pumps; `LinkControl`): each link's
#: setting (SWMM's ``Link.setting``: a pump's speed, a regulator's fraction open), its target
#: setting, the DateTime (days) it was last opened or closed and the end areas a closed orifice
#: keeps giving its junctions (m2, SI area; first ends, then second ends).
CONTROL_KEYS = ("sewer.setting", "sewer.target_setting", "sewer.time_last_set",
                "sewer.orifice_hold")

#: SWMM's dry-node flow cap (`dwflow.c:273-276`): 1e-4 cfs, in m3/s.
FUDGE_FLOW = 1.0e-4 * QCF
#: Bed stiffening factor of `JunctionStorage` (docs: "Bed stiffening and lagged pieces"): below
#: its invert a junction's storage slope gains ``(2 A_bed/dt) K_BED``, standing in for SWMM's
#: ``yNew < 0 -> 0``.
K_BED = 1.0e6
#: Stiffness factor of an EXTRAN junction's hold band at its crown (the tie rule in
#: `JunctionStorage`; docs: "Surcharge: SLOT and EXTRAN"): the band rises with ``(2 A_bed/dt)
#: K_HOLD``. It trades the band's width ``|w_c| dt / (2 A_bed K_HOLD)`` (0.6 mm at w_c = 0.26 m3/s,
#: SWMM's default surface area floor and a 5 s step) against the head solve's round-off floor on it,
#: ``(2 A_bed/dt) K_HOLD eps |H| / 2`` (3e-13 m3/s at 12 m), which must stay below the 1e-12 m3/s a
#: surcharged run's parity needs; the bed's K_BED would put that floor at 6e-10 m3/s.
K_HOLD = 1.0e3
#: The band is also at least `K_HOLD_STORAGE` times the junction's own storage slope
#: ``2 A_s/dt``, so that above the crown it always rises faster than the storage line it
#: starts from (a large A_s, e.g. a trunk junction or a large user MIN_SURFAREA, would
#: otherwise outgrow ``K_HOLD A_bed``). Its round-off floor then scales with A_s: 6e-12
#: m3/s at A_s = 1200 m2, 5 s and 12 m, above a 1e-12 m3/s head-solve atol there.
K_HOLD_STORAGE = 10.0
#: A surcharged junction's anchor slope floor (EXTRAN surcharge): ``K_ANCHOR (2 A_s/dt)`` (m2/s) is
#: added to the conduit conveyance its pass lags (`JunctionStorage`), so the junction's row
#: of the head solve stays nonsingular even where every attached conduit's dependence on its
#: head is lagged or limited. The anchor vanishes at the fixed point, so its size only
#: shapes the iteration: 1e-6 of the storage slope is far below any full conduit's k. Where
#: the floor ALONE grounds the junction (every attached conduit pinned at the far end with
#: no k left, dry or normal-flow limited) nothing bounds the pass's step but the floor:
#: ``dH = dQ / (K_ANCHOR 2 A_s/dt)``, a large jump. Such a pass is still a valid iterate (the
#: fixed point is unchanged), its height is capped by the flood wall at y_max, and if the
#: jumps do not settle the step is refused by name for non-convergence. The
#: common pinned case (an outflow conduit dropping to a DN_CRITICAL end) keeps its lagged k
#: in the anchor, so the step is a Newton step, not the floor's.
K_ANCHOR = 1.0e-6
#: Cap on the slope of the normal-flow slope switch's wall (`DynamicWaveConduit`), as a
#: multiple of the smaller end junction's grounding (its storage slope ``2 A_s/dt`` plus its
#: conduits' conveyance, m2/s). The wall's fixed points do not depend on its slope. A wall
#: steeper than the junction it acts on makes the conduit's flow an S-curve in the head (flat at
#: q_norm, the wall, the momentum line) that the damped Newton head solve cycles on (drain-down
#: evidence: docs/project/design/sewer.md#wall-slope-k_switch); at 1 x the slopes a Newton step
#: sees differ
#: by at most 2, which its 0.75 damping contracts, and a conduit between two junctions settles on
#: its switch by about half per pass. Its round-off floor, ``S eps |H| / 2``, is then that of the
#: junction's own storage slope. The drop-end area switch's wall (`JunctionStorage`) uses the same
#: factor on its own junction's grounding above the threshold, for the same reason.
K_SWITCH = 1.0
#: Newton's absolute residual tolerance for the head solve (m3/s): a junction balance error
#: of `SOLVE_ATOL` dt m3 at most, far below the head tolerance times any surface area. It is
#: raised to the bed's round-off floor where that is larger (`solve_atol`).
SOLVE_ATOL = 1.0e-12
#: `solve_atol`'s margin over the bed's round-off floor (see there).
_BED_FLOOR_MARGIN = 4.0
#: The head solve's Newton keywords (`KirchhoffLayer(newton_defaults=...)`; docs:
#: "Iteration and convergence"). Every law of the pass is non-decreasing in its own head
#: difference (conduits, regulators) or head (junction withdrawals), so the head solve's
#: residual is the gradient of a convex function, and ``line_search="convex"`` cuts a step
#: that overshoots its minimum back to it: the kinked laws (the stiff bed below an invert,
#: the normal-flow switch's S-curve, the hold band and flood wall, a regulator's lagged
#: slope) otherwise send the damped Newton into a 2-cycle it never leaves. ``step_floor``
#: ends a solve whose Newton step is within 16 ULPs of the heads: its residual is then at the
#: round-off of its own terms (a stiff wall or a large storage area at a high head can put
#: that above `solve_atol`).
HEAD_SOLVE_NEWTON = {"line_search": "convex", "step_floor": 16.0}
#: The head solve's inner linear solver is the dense LU (``linear_solver="direct"``) up to
#: this many junctions, and the layer's ``"auto"`` (SciPy's sparse LU) above it: on a small
#: network the dense factorisation costs a handful of tensor operations against SuperLU's
#: per-call conversion (measurements: docs/project/design/sewer.md#dense-versus-sparse-head-solve).
DENSE_SOLVE_MAX_JUNCTIONS = 128
#: SWMM's default HEAD_TOLERANCE, 0.005 ft (`dynwave.c:63`, ``DEFAULT_HEADTOL``), in m.
DEFAULT_HEAD_TOLERANCE = 0.005 * LCF
#: SWMM's default MAX_TRIALS (`dynwave.c:66`, ``DEFAULT_MAXTRIALS``).
DEFAULT_MAX_TRIALS = 8
#: The floor of the derived flow tolerance (m3/s, `iterate_tolerances`): the flow residual
#: the head solve resolves at its `SOLVE_ATOL` with margin, and the tolerance the parity
#: tests' 1e-13 m heads always ran with.
FLOW_TOL_FLOOR = 1.0e-10
#: SWMM's default junction surface-area floor (`dynwave.c:62`), ft2.
DEFAULT_MIN_SURFACE_AREA_FT2 = 12.566
#: SI area per SWMM ft2 (docs: "Units"): makes ``A_s dy = 0.5 dt N`` exact in m, m3/s.
_AREA_SI = QCF / LCF

#: The deepest fill (depth over diameter) the headspace geometry sees. A conduit flowing full
#: has no headspace (A_air = 0) and the headspace law's resistance is infinite there; the air
#: side reads the depth capped at this fraction of the diameter instead, so a full or
#: surcharged conduit keeps a finite, very small air area (about 6e-5 D**2) and a very large
#: resistance, with finite derivatives. It is nearly, not exactly, a closed path: the
#: interfacial drag does not depend on the headspace's area, so a small, nonzero flow of air
#: still moves through a capped full conduit (`DynamicWaveHydraulics`, "Air"; docs:
#: "Headspace air on the dynamic wave").
AIR_DEPTH_RATIO_MAX = 0.999

#: A manhole's shaft surface area (m2) when `Manhole.surface_area` is not set: SWMM's
#: MIN_SURFAREA of 12.566 ft2 (the 4 ft shaft), as the kinematic path's air capacity uses.
SHAFT_AREA_DEFAULT = 1.167
#: SWMM's link velocity is 0 at or below this link depth (`link.c:834`), ft.
_VELOCITY_MIN_DEPTH = 0.01
#: SWMM's shortest time step, MINTIMESTEP (`dynwave.c:60`), s.
MIN_TIME_STEP = 0.001
_OUTFALL_CODES = {"free": 0, "normal": 1, "fixed": 2, "tidal": 3, "timeseries": 4}
#: Outfall kinds whose stage varies in time: it is the ``"outfall_stage"`` driver's.
_STAGED_KINDS = ("tidal", "timeseries")
MSEC_PER_DAY = 86400.0 * 1000.0                                          # consts.h MSECperDAY


def tidal_stage(tide: tuple[tuple[float, float], ...], t: float) -> float:
    """A TIDAL outfall's stage elevation (m) `t` s into the run: the curve `tide` of ``(hour,
    stage)`` pairs
    is read at ``x = x_first + 24 frac(t / 1 day)`` (the elapsed time, not the clock time:
    the simulation's start is not added, so the tide begins at the curve's first hour and
    repeats every 24 h), by `table.c::table_lookup`: the first stage at or below the first
    hour, linear between entries, the last stage beyond the last hour (the curve is not
    wrapped, so one that stops short of 24 h holds its last stage)."""
    days = 1000.0 * t / MSEC_PER_DAY                                     # node.c:1449
    x = tide[0][0] + (days - math.floor(days)) * 24.0                    # node.c:1450
    x1, y1 = tide[0]
    if x <= x1:                                                          # table.c:420
        return y1
    for x2, y2 in tide[1:]:
        if x <= x2:                                                      # table.c:421
            return _table_interpolate(x, x1, y1, x2, y2)
        x1, y1 = x2, y2
    return y1                                                            # table.c:426


def _table_interpolate(x: float, x1: float, y1: float, x2: float, y2: float) -> float:
    """`table.c::table_interpolate` (table.c:51-63)."""
    dx = x2 - x1
    if abs(dx) < 1.0e-20:
        return (y1 + y2) / 2.0
    return y1 + (x - x1) * (y2 - y1) / dx
#: The flow regulators' edge kinds in the ``"water"`` layer, in the order their columns
#: follow the pipes' in ``"water.q"`` (only the kinds a network has are present).
STRUCTURE_KINDS = ("orifice", "weir", "outlet", "pump")
_WEIR_TYPES = {"transverse": 0, "sideflow": 1, "v_notch": 2, "trapezoidal": 3}
_WEIR_SHAPES = {"transverse": RECT_OPEN, "sideflow": RECT_OPEN, "v_notch": TRIANGULAR,
                "trapezoidal": TRAPEZOIDAL}


@dataclass(frozen=True)
class DynamicWaveOptions:
    """SWMM 5.2.4's dynamic-wave [OPTIONS] that change the physics, with SWMM's defaults.
    `head_tolerance` and `max_trials` are SWMM's own iteration
    controls, and the defaults of `build_dynamic_wave_model`'s (`iterate_tolerances`).

    `routing_step` is the fixed routing step (s); `inertial_damping` is ``"none"``,
    ``"partial"`` or ``"full"``; `normal_flow_limited` is ``"slope"``, ``"froude"``,
    ``"both"`` or ``"none"``; `surcharge_method` is ``"extran"`` (end depths capped at the
    crown, a junction above its crown holds continuity without storage) or ``"slot"``
    (Preissmann slot);
    `min_surface_area` is the junction surface-area floor (m2), ``None`` for SWMM's
    12.566 ft2; `head_tolerance` is SWMM's head convergence tolerance (the file's length
    unit, m for the CMS files read today; ``None`` for SWMM's 0.005 ft,
    `DEFAULT_HEAD_TOLERANCE`); `max_trials` is SWMM's trial limit (-, ``None`` for SWMM's 8,
    `DEFAULT_MAX_TRIALS`).

    `variable_step` is SWMM's VARIABLE_STEP, the Courant factor of the variable routing step
    (-, 0 to 2): 0 routes with the fixed `routing_step`, above 0 each step is the smallest
    of `routing_step`, the conduit Courant step and the junction depth-change step
    (`routing_step_size`; SWMM's own default is 0.75, this dataclass's is 0, so a fixed
    step is the default). `minimum_step` is SWMM's MINIMUM_STEP (s), the shortest variable
    step and the very first one.

    `lengthening_step` is SWMM's LENGTHENING_STEP (s, >= 0, 0 for none): a conduit shorter
    than the Courant length ``(sqrt(g yFull) + vFull) t`` is lengthened to it for the
    momentum terms, with ``t`` the smaller of `lengthening_step` and the routing step
    (`conduit_getLengthFactor`, link.c:1217-1254; the volume keeps the true length).
    SWMM takes the routing step before it is lowered to WET_STEP (`project.c:238-250`
    validates the conduits first), so `lengthening_routing_step` (s) is the ROUTING_STEP of
    the file where that differs from `routing_step`; ``None`` means `routing_step`.

    `force_main_equation` is SWMM's FORCE_MAIN_EQUATION, ``"H-W"`` (Hazen-Williams) or
    ``"D-W"`` (Darcy-Weisbach): the friction law of a full FORCE_MAIN conduit
    (`forcmain.c`; a partly full one uses the Manning n equivalent to it).

    `allow_ponding` is SWMM's ALLOW_PONDING: a junction that floods and has a positive
    `Manhole.ponded_area` keeps the water above its full depth, over that area, instead of
    losing it (`JunctionStorage`, "Ponding").
    """

    routing_step: float = 20.0
    inertial_damping: str = "partial"
    normal_flow_limited: str = "both"
    surcharge_method: str = "extran"
    min_surface_area: float | None = None
    head_tolerance: float | None = None
    max_trials: int | None = None
    variable_step: float = 0.0
    minimum_step: float = 0.5
    lengthening_step: float = 0.0
    lengthening_routing_step: float | None = None
    force_main_equation: str = "H-W"
    allow_ponding: bool = False

    @property
    def head_tol(self) -> float:
        """SWMM's ``HeadTol`` (m): `head_tolerance`, or SWMM's default 0.005 ft
        (`DEFAULT_HEAD_TOLERANCE`, dynwave.c:63) where the file sets none."""
        return DEFAULT_HEAD_TOLERANCE if self.head_tolerance is None else self.head_tolerance

    @property
    def trials(self) -> int:
        """SWMM's ``MaxTrials`` (-): `max_trials`, or SWMM's default 8
        (`DEFAULT_MAX_TRIALS`, dynwave.c:66) where the file sets none."""
        return DEFAULT_MAX_TRIALS if self.max_trials is None else int(self.max_trials)

    @property
    def min_route_step(self) -> float:
        """SWMM's `MinRouteStep` (s): `minimum_step` clipped to [MINTIMESTEP, routing_step]
        (`dynwave.c:184-185`)."""
        step = min(self.minimum_step, self.routing_step)                      # dynwave.c:184
        return max(step, MIN_TIME_STEP)                                       # dynwave.c:185

    def validate(self) -> None:
        """Refuse an unknown keyword or a non-positive step or area, BY NAME."""
        if not self.routing_step > 0:
            raise ValueError(
                f"DynamicWaveOptions: routing_step must be > 0 s, got {self.routing_step!r}"
            )
        for name, allowed in (
            ("inertial_damping", DAMPING),
            ("normal_flow_limited", NORMAL_FLOW_LIMITED),
            ("surcharge_method", SURCHARGE_METHODS),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(
                    f"DynamicWaveOptions: {name} must be one of {allowed}, got "
                    f"{getattr(self, name)!r}"
                )
        if not 0.0 <= self.variable_step <= 2.0:                              # project.c:698-703
            raise ValueError(
                f"DynamicWaveOptions: variable_step must be in [0, 2], got "
                f"{self.variable_step!r}")
        if not self.lengthening_step >= 0.0:
            raise ValueError(
                f"DynamicWaveOptions: lengthening_step must be >= 0 s, got "
                f"{self.lengthening_step!r}")
        if self.lengthening_routing_step is not None and not self.lengthening_routing_step > 0:
            raise ValueError(
                f"DynamicWaveOptions: lengthening_routing_step must be > 0 s or None, got "
                f"{self.lengthening_routing_step!r}")
        if not self.minimum_step >= 0.0:
            raise ValueError(
                f"DynamicWaveOptions: minimum_step must be >= 0 s, got {self.minimum_step!r}")
        if self.force_main_equation not in ("H-W", "D-W"):
            raise ValueError(
                f"DynamicWaveOptions: force_main_equation must be 'H-W' or 'D-W', got "
                f"{self.force_main_equation!r}")
        if self.min_surface_area is not None and not self.min_surface_area > 0:
            raise ValueError("DynamicWaveOptions: min_surface_area must be > 0 m2")
        if self.head_tolerance is not None and not self.head_tolerance > 0:
            raise ValueError(
                f"DynamicWaveOptions: head_tolerance must be > 0 or None, got "
                f"{self.head_tolerance!r}")
        if self.max_trials is not None and not self.max_trials >= 1:
            raise ValueError(
                f"DynamicWaveOptions: max_trials must be >= 1 or None, got {self.max_trials!r}")


class DynamicWaveConduit(ConstitutiveLaw):
    """SWMM's dynamic-wave conduit with its coefficients frozen for one pass.

    ``q = c0 + k dp`` (m3/s, dp = H1 - H2 in m), then ``min(q, q_norm)`` where SWMM's
    normal-flow check passed (`dwflow.c:255-258`), then the user flow limit, the flap gate and
    the dry-node caps in SWMM's order (below; `dwflow.c:270-281`): at most +`FUDGE_FLOW`
    out of a dry upstream node, at least -`FUDGE_FLOW` out of a dry downstream node (each
    times the conduit's barrels).

    The normal-flow slope switch (the tie rule). The check's flag is lagged (docs: "Bed
    stiffening and lagged pieces"): evaluated by the closure on the fed heads and flow. Where
    it is SWMM's slope test ``y1 < y2`` alone, with both end depths inside their clamps, the
    test is ``dp < dz`` (dz = z1 - z2, the conduit-end inverts), a switch on this element's
    own argument, and it is applied within the pass instead, as a continuous, non-decreasing
    curve::

        q = min(lin, max(q_norm, q_last + S (dp - dz)))

    with ``lin = c0 + k dp``, ``q_last`` the fed flow and ``S > 0`` a wall slope. At a
    fixed point (``q = q_last``) this is SWMM's unlimited flow ``lin`` where ``dp > dz``,
    its limited ``min(lin, q_norm)`` where ``dp < dz`` -- every SWMM fixed point is one of
    this curve, unchanged, whatever S -- or a point ON the switching surface ``dp = dz``
    (y1 = y2) with q between q_norm and lin, which is a fixed point here only. That last
    case is where SWMM has none: limited, the solution lies above the switch; unlimited,
    below it. A lagged flag then chatters forever, and SWMM's own trials alternate around
    the surface without converging (`tests/apps/sewer/test_dynwave.py::
    test_ramp_down_converges`). The surface is where SWMM's relaxed trials straddle; noodl
    puts the solution exactly on it, deterministically. The cost against SWMM is confined
    to those steps, where SWMM has no converged answer to compare with: its last trial
    lies within its own oscillation of the surface (~6e-4 m of J4's depth on the tree's
    drain-down). S only shapes the passes (`DynamicWaveHydraulics._switch_slope`).

    Reads the per-pipe drivers ``"water.flow_offset"`` c0 (m3/s), ``"water.conveyance"`` k
    (m2/s), ``"water.normal_flow"`` q_norm (m3/s, +inf where neither the limit nor the
    switch applies), the 0/1 flags ``"water.limited"`` (the lagged limit, where no switch
    applies), ``"water.slope_switch"``, ``"water.dry_upstream"``,
    ``"water.dry_downstream"``, and the switch's ``"water.switch_drop"`` dz (m),
    ``"water.switch_slope"`` S (m2/s) and ``"water.flow_last"`` q_last (m3/s), all written
    by `DynamicWaveHydraulics`.

    The element limits that follow the normal-flow limit, in SWMM's order (`dwflow.c:269-281`;
    SWMM's under-relaxation, :259-267, is not modelled): the user flow limit ``|q| <=``
    ``"water.max_flow"`` (m3/s, absent or +inf for none, the default; `dwflow.c:269-273`),
    the flap gate zeroing flow against it (`link.c::link_setFlapGate`:
    ``"water.flap_block_reverse"`` 1 zeroes
    ``q < 0``, ``"water.flap_block_forward"`` 1 zeroes ``q > 0``; `dwflow.c:276`), then the
    dry-node caps at ``"water.dry_flow_cap"`` (m3/s, `FUDGE_FLOW` times the barrels;
    `dwflow.c:280-281`). Each is a
    clamp of ``q`` against a constant, so the flow stays continuous and non-decreasing in ``dp``
    (the head solve's Newton step needs both) with ``dflow`` 0 wherever one acts.
    """

    def __init__(self, kind: str = "pipe") -> None:
        super().__init__(kind)

    def _parts(self, dp: Tensor, drivers: Mapping
               ) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        """The momentum line, the flow, the switch's wall (NaN where no wall acts) and the
        culvert cap's line (None without culverts)."""
        lin = drivers["water.flow_offset"] + drivers["water.conveyance"] * dp
        q_norm = drivers["water.normal_flow"]
        limited = drivers["water.limited"] > 0.5
        switch = drivers["water.slope_switch"] > 0.5
        wall = (drivers["water.flow_last"]
                + drivers["water.switch_slope"] * (dp - drivers["water.switch_drop"]))
        slid = torch.minimum(lin, torch.maximum(q_norm, wall))
        q = torch.where(limited, torch.minimum(lin, q_norm),
                        torch.where(switch, slid, lin))                    # dwflow.c:255-258
        inlet = None
        cap_flow = drivers.get("water.cap_flow")
        if cap_flow is not None:
            # inlet control (dwflow.c:250-252): the culvert's inlet flow at the upstream
            # head, linearised about the fed head difference with SWMM's dQ/dH
            line = cap_flow + drivers["water.cap_slope"] * (dp - drivers["water.cap_drop"])
            inlet = torch.where(torch.isfinite(cap_flow), line, torch.inf)
            q = torch.minimum(q, inlet)
        # each limit below is optional (absent: none), a clamp against a constant
        limit = drivers.get("water.max_flow")
        if limit is not None:
            q = torch.minimum(torch.maximum(q, -limit), limit)             # dwflow.c:269-273
        block_reverse = drivers.get("water.flap_block_reverse")
        if block_reverse is not None:
            q = torch.where(block_reverse > 0.5, torch.clamp(q, min=0.0), q)  # dwflow.c:276
        block_forward = drivers.get("water.flap_block_forward")
        if block_forward is not None:
            q = torch.where(block_forward > 0.5, torch.clamp(q, max=0.0), q)
        cap = drivers.get("water.dry_flow_cap", FUDGE_FLOW)
        up = drivers["water.dry_upstream"] > 0.5
        dn = drivers["water.dry_downstream"] > 0.5
        q = torch.where(up, torch.clamp(q, max=cap), q)                      # dwflow.c:280
        q = torch.where(dn, torch.clamp(q, min=-cap), q)                     # dwflow.c:281
        return lin, q, torch.where(switch & ~limited, wall, torch.nan), inlet

    def flow(self, dp: Tensor, drivers: Mapping | None = None) -> Tensor:
        """Conduit flow (m3/s, positive from the pipe's first node to its second)."""
        return self._parts(dp, drivers)[1]

    def dflow(self, dp: Tensor, drivers: Mapping | None = None) -> Tensor:
        """dq/d(dp) (m2/s): k where the flow is the momentum line, the wall slope S where it
        is on the switch's wall, else 0 (every other limit is a constant, so ``q == lin``
        and ``q == wall`` are exact tests)."""
        lin, q, wall, inlet = self._parts(dp, drivers)
        out = torch.where(q == lin, drivers["water.conveyance"],
                          torch.where(q == wall, drivers["water.switch_slope"], 0.0))
        if inlet is not None:
            out = torch.where((q == inlet) & (q != lin) & (q != wall),
                              drivers["water.cap_slope"], out)
        return out


class StructureLink(ConstitutiveLaw):
    """A flow regulator (orifice, weir or outlet) or pump with its flow linearised about the
    previous pass: ``q = c0 + g (dp - dp_fed)`` (m3/s, dp = H1 - H2 in m), then the flap
    gate's clamp (a pump's, which never flows backwards).

    ``c0`` is SWMM's own regulator flow at the previous pass's heads (`link.c`
    ``orifice_getInflow`` / ``weir_getInflow`` / ``outlet_getInflow`` / ``pump_getInflow``,
    `noodl.apps.sewer.structures`, `noodl.apps.sewer.pumps`), ``dp_fed`` that pass's head
    difference, so at a fixed point (dp = dp_fed) the flow is SWMM's exactly, whatever ``g``.
    ``g >= 0`` (m2/s) is SWMM's ``dqdh`` for orifices and weirs, a central difference in the
    upstream head for outlets, the slope of the curve in the head delivered for a PUMP3 or
    PUMP5 pump (none for the other pumps, whose flow does not depend on the head difference):
    it only makes each pass a Newton-like step in the device's heads. The flow is
    non-decreasing in dp (``g >= 0``, the clamps are constants), as the head solve needs.

    Reads the per-device drivers ``"water.<kind>.flow_offset"`` c0 (m3/s),
    ``"water.<kind>.slope"`` g (m2/s), ``"water.<kind>.dp_fed"`` (m) and the 0/1 flags
    ``"water.<kind>.flap_block_reverse"`` (its own flap gate, or a gated outfall at its
    second node: ``q >= 0``) and ``"water.<kind>.flap_block_forward"`` (a gated outfall at
    its first node: ``q <= 0``; `link.c::link_setFlapGate`), all written by
    `DynamicWaveHydraulics`. At a fixed point the clamps never act: SWMM's flow already
    respects the gate."""

    def __init__(self, kind: str) -> None:
        if kind not in STRUCTURE_KINDS:
            raise ValueError(f"StructureLink: kind must be one of {STRUCTURE_KINDS}, got "
                             f"{kind!r}")
        super().__init__(kind)
        self.prefix = f"water.{kind}."

    def _parts(self, dp: Tensor, drivers: Mapping) -> tuple[Tensor, Tensor]:
        p = self.prefix
        lin = drivers[p + "flow_offset"] + drivers[p + "slope"] * (dp - drivers[p + "dp_fed"])
        zero = torch.zeros_like(lin)
        inf = torch.full_like(lin, torch.inf)
        reverse = drivers.get(p + "flap_block_reverse", zero) > 0.5
        forward = drivers.get(p + "flap_block_forward", zero) > 0.5
        q = torch.minimum(torch.maximum(lin, torch.where(reverse, zero, -inf)),
                          torch.where(forward, zero, inf))                  # link.c:643-670
        return lin, q

    def flow(self, dp: Tensor, drivers: Mapping | None = None) -> Tensor:
        """Regulator flow (m3/s, positive from its first node to its second)."""
        return self._parts(dp, drivers)[1]

    def dflow(self, dp: Tensor, drivers: Mapping | None = None) -> Tensor:
        """dq/d(dp) (m2/s): g where the gate's clamp does not act, else 0."""
        lin, q = self._parts(dp, drivers)
        g = drivers[self.prefix + "slope"].expand_as(q)
        return torch.where(q == lin, g, torch.zeros_like(g))


@dataclass(frozen=True)
class _Structures:
    """One kind of flow regulator in the closure: ``names``; end node indices ``u``, ``v``;
    ``offset1`` (ft, the crest above node 1's invert after SWMM raises a crest below node
    2's invert to it, link.c:425-433) and ``offset2`` (ft, the crest height as given, which
    SWMM keeps at node 2, link.c:366-388); ``y_full`` (ft, the opening height; an outlet's
    is SWMM's DUMMY ``TINY``); ``params`` (`OrificeSet` / `WeirSet` / `OutletSet`);
    ``block_forward``/``block_reverse`` (bool, `structures._gate`); ``extends`` (bool: the
    device extends node 1's full depth to its crown, all but bottom orifices,
    link.c:448-455)."""

    kind: str
    names: list
    u: Tensor
    v: Tensor
    offset1: Tensor
    offset2: Tensor
    y_full: Tensor
    params: object
    block_forward: Tensor
    block_reverse: Tensor
    extends: Tensor
    order: Tensor | None = None
    first: int = 0


def _build_structures(kind: str, devices, nodes: list, invert: Tensor, gated_outfalls: set,
                      route_step: float) -> _Structures:
    """The closure's view of `devices` of one `kind` (`_Structures`); `route_step` (s) sets
    the orifice and weir equivalent lengths."""
    u = torch.tensor([nodes.index(s.u) for s in devices], dtype=torch.long)
    v = torch.tensor([nodes.index(s.v) for s in devices], dtype=torch.long)
    order = torch.tensor([s.order for s in devices], dtype=torch.long)
    if kind == "pump":
        # a pump has no crest, opening or flap gate and never flows backwards; link_validate
        # skips it (link.c:443-445)
        zero = torch.zeros(len(devices), dtype=F64)
        return _Structures(kind, [s.name for s in devices], u, v, zero, zero, zero,
                           PumpSet.build(devices),
                           torch.zeros(len(devices), dtype=torch.bool),
                           torch.ones(len(devices), dtype=torch.bool),
                           torch.zeros(len(devices), dtype=torch.bool), order)
    crest = torch.tensor([s.crest_height for s in devices], dtype=F64)
    inv1, inv2 = invert[u], invert[v]
    # link.c:425-433: under DW a crest below node 2's invert is raised to it (offset1 only)
    offset1 = torch.where(inv1 + crest < inv2, inv2 - inv1, crest) / LCF
    own_gate = torch.tensor([s.flap_gate for s in devices], dtype=torch.bool)
    block_reverse = own_gate | torch.tensor([s.v in gated_outfalls for s in devices],
                                            dtype=torch.bool)
    block_forward = torch.tensor([s.u in gated_outfalls for s in devices], dtype=torch.bool)
    extends = torch.ones(len(devices), dtype=torch.bool)
    if kind == "orifice":
        opening = Opening.from_si(
            [CIRCULAR if s.shape == "circular" else RECT_CLOSED for s in devices],
            [s.height for s in devices],
            [s.height if s.width is None else s.width for s in devices])
        bottom = torch.tensor([s.orientation == "bottom" for s in devices], dtype=torch.bool)
        params = OrificeSet.build(opening, bottom,
                                  [s.discharge_coefficient for s in devices], own_gate,
                                  route_step)
        extends = ~bottom                                                    # link.c:442-444
        y_full = opening.y_full
    elif kind == "weir":
        opening = Opening.from_si([_WEIR_SHAPES[s.kind] for s in devices],
                                  [s.height for s in devices], [s.width for s in devices],
                                  [tuple(s.side_slopes) for s in devices])
        params = WeirSet.build(opening, [_WEIR_TYPES[s.kind] for s in devices],
                               [s.discharge_coefficient for s in devices],
                               [s.end_discharge_coefficient for s in devices],
                               [s.end_contractions for s in devices],
                               [s.can_surcharge for s in devices], own_gate)
        y_full = opening.y_full
    else:
        params = OutletSet.build([s.rating for s in devices],
                                 [s.head_difference for s in devices], own_gate)
        y_full = torch.full((len(devices),), TINY, dtype=F64)                # xsect.c:233
    return _Structures(kind, [s.name for s in devices], u, v, offset1, crest / LCF, y_full,
                       params, block_forward, block_reverse, extends, order)


#: The head layer's time scheme: SWMM's trapezoidal junction continuity (`dynwave.c:694-711`).
_JUNCTION_SCHEME = "trapezoidal"


def _junction_step(dt: float) -> LawContext:
    """The `LawContext` of a dynamic-wave step of `dt` s, as the head layer gives it to
    `JunctionStorage.rate`: for the pass constants the closure evaluates once per pass."""
    return LawContext(mode="transient", dt=dt, scheme=_JUNCTION_SCHEME)


class JunctionStorage(NodeStorage):
    """SWMM's junction continuity as a node storage: trapezoidal storage over the step,
    with a stiff bed below the invert, or no storage at all where the junction is
    EXTRAN-surcharged, capped by flooding at the junction's top.

    The stored amount is ``A_s H`` (`amount`), with ``A_s`` the lagged surface area. The
    withdrawal over the step is not that amount's plain step rate: SWMM's junction rules (the
    bed, the EXTRAN band and surcharge anchor, the flood wall, ponding and the area switch)
    are ``max``/``min`` compositions over the storage line, so `rate` and `rate_slope` are
    overridden and keep each rule as written below. The layer supplies ``dt`` and the scheme
    (``ctx``; ``2/dt`` below is `step_rate_factor` under the trapezoidal scheme, SWMM's);
    the step-start head and net inflow are SWMM's own, read from the drivers below, so the
    `rate` arguments ``phi_start`` and ``previous`` (the layer's step-start potentials and
    ``"water.storage_flow"``) are not read: ``"water.storage_flow"`` is an output, the flow
    into storage at the end of each step. Only SWMM's trapezoidal scheme is defined: the
    closure evaluates the pass constants (band, crown and top withdrawals, flood wall and
    excess) at ``2/dt``, so `rate` and `rate_slope` refuse any other scheme by name.

    ``w(H) = (2 A_s/dt)(H - H_start) - N_start + (2 A_bed/dt) K_BED min(H - z_bed, 0)``
    (m3/s, positive out of the network), so that with the conduit flows and the lateral
    inflow the node balance reads ``A_s (H - H_start) = 0.5 dt (N_start + N)``
    (`dynwave.c:694-711`). The bed term stands in for SWMM's ``yNew < 0 -> 0``
    (`dynwave.c:743`); the slope is at least ``2 A_s/dt > 0``, so every junction grounds
    itself. The bed stiffness uses the fixed `bed_area` A_bed (m2; the model passes SWMM's
    surface-area floor, which no A_s is below), not A_s, so that the head solve's round-off
    floor on the bed is known before the step (`solve_atol`). Relative to the junction's own
    storage slope the bed is ``K_BED A_bed / A_s`` stiffer: 1e6 at the floor, but only ~1e3
    where A_s is a thousand times a tiny user MIN_SURFAREA.

    EXTRAN surcharge (`crown` given, the junction crown heads in m). Above its
    crown a junction stores nothing: SWMM's surcharged update ``y_new = y_last + corr
    dQ/denom`` (`dynwave.c:716-741`) is at its fixed point exactly when the net inflow dQ is
    0. With ``w_c`` the free storage withdrawal at the crown (``(2 A_s/dt)(H_crown - H_start)
    - N_start``, or the drop-end area switch's value there where one applies), ``stiff =
    (2/dt) max(K_HOLD A_bed, K_HOLD_STORAGE A_s)`` and the band ``b(H) = w_c + stiff (H -
    H_crown)``:

    - a SURCHARGED junction (driver ``"water.surcharged"`` 1, set by `surcharged` from the
      fed head ``H_last``: above the crown and ``b(H_last) > 0``, i.e. above the band where
      ``w_c < 0``) withdraws the anchor ``s (H - H_last)``, zero at the
      fixed point, with ``s`` the driver ``"water.surcharge_slope"`` (m2/s): the
      conveyance of the attached conduits that the pass lags into their c0 (a conduit whose
      other end is pinned), so that the pass is a Newton step in this junction's head, plus
      a floor `K_ANCHOR` (2 A_s/dt) that keeps the head solve nonsingular;
    - any other junction withdraws ``storage(H)`` at and below its crown and ``max(storage(H),
      b(H))`` above it (the band, which is steeper): continuous at the crown, a convex curve
      (one Newton-safe solution per pass). The band never acts below the crown.

    The fixed points are SWMM's: a free-surface solution below the crown; a surcharged one
    (net inflow 0) above it -- the flag is lagged on the fed head as SWMM's test
    ``y_last > y_crown`` (`dynwave.c:688`) is on the previous trial, and a surcharged
    solution below the crown drops it on the next pass, as SWMM's floor ``y_new < y_crown ->
    y_crown - FUDGE`` (`dynwave.c:735-736`) does. Where SWMM has NO fixed point (the storage
    equation ends above the crown, but at the crown the junction already loses water, so the
    surcharged solution lies below it) SWMM's trials alternate between its two branches and
    a flag lagged on the depth alone chatters forever. Here the band takes that case: the
    junction is held at its crown (within the band, ``|w_c|/stiff``, below a millimetre),
    releasing what the balance needs, ``w`` between ``w_c`` and 0 -- the deterministic tie
    rule. The band also moves a surcharged solution that lies within ``|w_c|/stiff`` above
    the crown onto the band; SWMM's surcharged depth lies ``N(crown)/sum(k)`` above it, so
    that needs a net inflow at the crown below ``|w_c| sum(k)/stiff``, a thin sliver.

    Flooding (`top` given, the junction heads at y_max = full depth + SurDepth,
    m). SWMM holds a junction whose update would end above y_max at y_max and lets the
    excess leave the system (`dynwave.c:743-795`, no ponding). With ``w`` the withdrawal
    above, ``S`` the wall slope (the band's ``stiff``, at least the anchor's ``s`` where
    surcharged) and the lagged excess ``E = max(N_last - w(top), 0)`` (`flood_excess`;
    driver ``"water.flood_excess"``, m3/s, from the fed net inflow N_last), every junction
    withdraws ``max(w(H), w(top) + E + S (H - top))``:

    - the wall caps the junction at the top within the pass (it rises when the head reaches
      y_max, no lag), and the max of two increasing lines stays convex (Newton-safe);
    - at a flooded fixed point the fed net inflow is the solved one, ``N_last = N``, so the
      balance ``w = N`` puts H EXACTLY at the top whatever S is, and the withdrawal ``N`` is
      the flow over the top; S only sets how fast the passes contract, by ``sum(k)/(S +
      sum(k))`` with ``sum(k)`` the junction's conduit conveyance. That is why S is the hold
      band's stiffness (a round-off floor of ~3e-13 m3/s at 12 m, inside a 1e-12 m3/s head
      solve) and not a 1e6 penalty, whose round-off floor would be ~6e-10 m3/s and whose
      offset ``N/S`` would leave the head ~1e-7 m above y_max;
    - E > 0 exactly where SWMM floods: SWMM's update ends above y_max iff the net inflow at
      the top exceeds what the non-flooded form would withdraw there (the storage form's
      ``0.5 dt (N_start + N) > A_s (y_max - y_start)``, the surcharged form's ``dQ > 0``).
      E falls to 0 when that excess would be negative, and the junction leaves the top on
      the next pass: there is no flag to chatter, only a lagged excess that contracts.
      Below the top the wall reaches down only by ``E/(S - slope)``, a transient within the
      passes.

    The drop-end area switch (the tie rule of `DynamicWaveHydraulics`; drivers
    ``"water.area_switch_head"`` H* (m, +inf where none applies), ``"water.area_below"`` and
    ``"water.area_above"`` (m2), ``"water.area_switch_slope"`` S (m2/s) and the fed net
    inflow ``"water.net_inflow_last"`` N_last, all optional). Where H* is finite the
    storage term is, within the pass, ``max(lo(H), min(hi(H), N_last + S (H - H*)))`` with
    lo/hi the storage lines with the area below/above the threshold: continuous and
    non-decreasing. At a fixed point (withdrawal = N = N_last) it is the lower-area storage
    below H* and the upper-area storage above it -- SWMM's own fixed points, unchanged --
    or the threshold itself, H = H*, with the withdrawal inside the jump: the solution where
    SWMM has none.

    Ponding (`pond_head` given, SWMM's ALLOW_PONDING with a positive Aponded). Such a junction
    does not flood: it keeps its depth above the full depth (`dynwave.c:661, 738-748, 753,
    766-795`) over the area ``A_p`` plus its conduits' (``"water.pond_area"``, m2; a trial's
    area is the ponded one when the previous trial's depth is above the full depth,
    `node_getPondedArea`, `dynwave.c:309-312`), so SWMM's update is one of two lines about the
    full head H* (``pond_head``): the unponded one below it (storage, the band, or the
    surcharged update ``wu``) and the ponded one above it (``wp``, storage over the larger
    area, no surcharge: `dynwave.c:679-680`). A surcharged update that ends above H* is cut at
    H* + FUDGE and the next trial is ponded (`dynwave.c:738-740`); a ponded update that ends
    below H* is raised to H* - FUDGE (`dynwave.c:708-710`) and the next is unponded. Where
    ``wu(H*) <= wp(H*)`` (the junction rises through H*) those trials alternate when the
    unponded update ends above H* and the ponded one below it, and the junction is held at H*,
    the drop-end area switch's tie rule (``"water.pond_switch_slope"`` the wall's slope);
    otherwise the line of the fed head's side (``"water.ponded"``, 0/1: the fed head above H*)
    is the one SWMM's trials settle on. `_pond_free` has the formula. A ponding junction has
    no flood wall, and `surchargeable` is False where its full depth is its crown (nothing is
    surcharged between).

    Reads the per-junction drivers ``"water.storage_area"`` A_s (m2, `_AREA_SI`),
    ``"water.head_start"`` (m) and ``"water.net_inflow_start"`` (m3/s); with `crown` also
    ``"water.surcharged"`` (0/1) and ``"water.surcharge_slope"`` (m2/s), and `surcharged`
    reads ``"water.head_last"`` (m); with `top` also ``"water.flood_excess"`` (m3/s), and
    `flood_excess` reads ``"water.net_inflow_last"`` (m3/s). The pass constants the closure
    evaluates once per pass (`crown_withdrawal`, `surcharged`, `top_withdrawal`,
    `flood_excess`) take the step's `LawContext` as `rate` does. `bed` holds the junction
    inverts (m); without `crown` (SLOT) no junction surcharges, without `top` none floods.
    `surchargeable`
    (bool per junction, default all) marks the junctions that can surcharge at all: a SWMM
    storage unit only with a SurDepth, and then above its full depth, which is its `crown`
    here (`dynwave.c:683-687`); a plain junction only with a positive crown depth
    (`dynwave.c:690`, ``yCrown > 0``; `DynamicWaveHydraulics` passes both rules). Where it is
    False the band and the flag never act.
    """

    def __init__(self, nodes: Tensor, bed: Tensor, bed_area: float,
                 crown: Tensor | None = None, top: Tensor | None = None,
                 surchargeable: Tensor | None = None,
                 pond_head: Tensor | None = None) -> None:
        super().__init__(nodes)
        self.register_buffer("bed", torch.as_tensor(bed, dtype=F64))
        self.bed_area = float(bed_area)
        self.extran = crown is not None
        if self.extran:
            self.register_buffer("crown", torch.as_tensor(crown, dtype=F64))
            mask = (torch.ones_like(self.crown, dtype=torch.bool) if surchargeable is None
                    else torch.as_tensor(surchargeable, dtype=torch.bool))
            self.register_buffer("surchargeable", mask)
        self.floods = top is not None
        if self.floods:
            self.register_buffer("top", torch.as_tensor(top, dtype=F64))
        #: whether any junction ponds; `pond_head` is H* per junction (+inf where none)
        self.ponds = pond_head is not None and bool(torch.isfinite(
            torch.as_tensor(pond_head, dtype=F64)).any())
        if self.ponds:
            self.register_buffer("pond_head", torch.as_tensor(pond_head, dtype=F64))

    @staticmethod
    def _check_scheme(ctx: LawContext) -> None:
        """Refuse a step that is not SWMM's trapezoidal one (`rate`, `rate_slope`)."""
        if ctx.scheme != _JUNCTION_SCHEME:
            raise ValueError(
                f"JunctionStorage: scheme={ctx.scheme!r}; the dynamic-wave junction storage "
                f"is SWMM's trapezoidal continuity (dynwave.c:694-711), whose pass constants "
                f"the closure evaluates at 2/dt: step the head layer with "
                f"scheme={_JUNCTION_SCHEME!r}"
            )

    def _storage(self, phi: Tensor, drivers: Mapping, ctx: LawContext,
                 slopes: bool = True) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """The free-surface storage withdrawal (m3/s) and slope (m2/s) at `phi`, and the band's
        stiffness (m2/s); without `slopes` the withdrawal alone (the other two `None`)."""
        rate2 = step_rate_factor(ctx)
        area = drivers["water.storage_area"]
        bed = rate2 * self.bed_area * K_BED
        dry = torch.clamp(phi - self.bed, max=0.0)
        rise = phi - drivers["water.head_start"]
        n_start = drivers["water.net_inflow_start"]
        storage = rate2 * area * rise - n_start                              # dynwave.c:694-711
        slope = (rate2 * area).expand_as(storage) if slopes else None
        if "water.area_switch_head" in drivers:
            storage, slope = self._area_switch(phi, rise, storage, slope, drivers, rate2,
                                               n_start)
        storage = storage + bed * dry
        if not slopes:
            return storage, None, None
        slope = slope + bed * (phi < self.bed).to(phi.dtype)
        return storage, slope, self._stiff(drivers, ctx)

    @staticmethod
    def _area_switch(phi: Tensor, rise: Tensor, storage: Tensor, slope: Tensor | None,
                     drivers: Mapping, rate2, n_start: Tensor
                     ) -> tuple[Tensor, Tensor | None]:
        """The drop-end area switch within the pass (class docstring): ``max(lo, min(hi,
        N_last + S (H - H*)))`` where a threshold applies (finite ``H*``), the lagged storage
        and slope elsewhere. `rate2` is the step's `step_rate_factor` and `n_start` SWMM's
        step-start net inflow; a `slope` of `None` stays `None` (the withdrawal alone)."""
        h_star = drivers["water.area_switch_head"]
        on = torch.isfinite(h_star)
        if not bool(on.any()):
            return storage, slope
        h_safe = torch.where(on, h_star, phi)
        lo = rate2 * drivers["water.area_below"] * rise - n_start
        hi = rate2 * drivers["water.area_above"] * rise - n_start
        s = drivers["water.area_switch_slope"]
        wall = drivers["water.net_inflow_last"] + s * (phi - h_safe)
        capped = torch.minimum(hi, wall)
        switched = torch.maximum(lo, capped)
        if slope is None:
            return torch.where(on, switched, storage), None
        slope_sw = torch.where(
            switched == lo, (rate2 * drivers["water.area_below"]).expand_as(lo),
            torch.where(capped == hi, (rate2 * drivers["water.area_above"]).expand_as(hi),
                        s.expand_as(wall)))
        return torch.where(on, switched, storage), torch.where(on, slope_sw, slope)

    def ponded(self, drivers: Mapping) -> Tensor:
        """The ponded state (0/1, float64, per junction): a ponding junction whose fed head
        ``drivers["water.head_last"]`` is above its full head (SWMM's ``isPonded``,
        `dynwave.c:662`); 0 elsewhere."""
        head_last = drivers["water.head_last"]
        if not self.ponds:
            return torch.zeros_like(head_last)
        return (head_last > self.pond_head).to(F64)

    def _pond_free(self, phi: Tensor, drivers: Mapping,
                   ctx: LawContext) -> tuple[Tensor, Tensor]:
        """The ponding junctions' withdrawal and slope at `phi` (class docstring, "Ponding"),
        the other junctions' `_unponded` one. ``wu`` is the withdrawal below the full head H*
        (storage, the hold band, or the surcharged anchor taken as SWMM's next trial would, from
        the fed head capped at H*), ``wp`` the line with the ponded area added. Where ``wu(H*)
        <= wp(H*)`` the junction rises through H*: ``max(wu, min(wp, N_last + S (H - H*)))``,
        the drop-end area switch with its hold at H* (SWMM's trials alternate about the full
        depth where the unponded update ends above it and the ponded one below it). Otherwise
        the previous trial's side decides (``"water.ponded"``): ``wp`` above, ``wu`` below."""
        base, base_slope = self._unponded(phi, drivers, ctx)
        on = torch.isfinite(self.pond_head)
        h_star = torch.where(on, self.pond_head, phi)
        rate2 = step_rate_factor(ctx)
        a_hi = drivers["water.pond_area"]
        head_start, n_start = drivers["water.head_start"], drivers["water.net_inflow_start"]
        # the surcharged form as the next trial would take it, also at a fed head above H*
        anchor_slope = drivers["water.surcharge_slope"]
        eligible = self._eligible(drivers, ctx)
        head_c = torch.minimum(drivers["water.head_last"], h_star)

        def unponded(x: Tensor, free: Tensor, free_slope: Tensor) -> tuple[Tensor, Tensor]:
            if not self.extran:
                return free, free_slope
            return (torch.where(eligible, anchor_slope * (x - head_c), free),
                    torch.where(eligible, anchor_slope.expand_as(free_slope), free_slope))

        def ponded_line(x: Tensor) -> Tensor:
            return rate2 * a_hi * (x - head_start) - n_start

        wu, wu_slope = unponded(phi, base, base_slope)
        wp = ponded_line(phi)
        wp_slope = (rate2 * a_hi).expand_as(wp)
        at_star, _ = self._unponded(h_star, drivers, ctx)
        at_star, _ = unponded(h_star, at_star, at_star)
        rises = at_star <= ponded_line(h_star)
        s_wall = drivers["water.pond_switch_slope"]
        wall = drivers["water.net_inflow_last"] + s_wall * (phi - h_star)
        capped = torch.minimum(wp, wall)
        tie = torch.maximum(wu, capped)
        tie_slope = torch.where(tie == wu, wu_slope,
                                torch.where(capped == wp, wp_slope, s_wall.expand_as(wall)))
        ponded = drivers["water.ponded"] > 0.5
        lag = torch.where(ponded, wp, wu)
        lag_slope = torch.where(ponded, wp_slope, wu_slope.expand_as(wp))
        chosen = torch.where(rises, tie, lag)
        chosen_slope = torch.where(rises, tie_slope, lag_slope)
        return torch.where(on, chosen, base), torch.where(on, chosen_slope, base_slope)

    def _stiff(self, drivers: Mapping, ctx: LawContext) -> Tensor:
        """The band's slope (m2/s, per junction): ``(2/dt) max(K_HOLD A_bed,
        K_HOLD_STORAGE A_s)``; the driver ``"water.hold_stiffness"`` where the closure has
        written it for the pass."""
        stiff = drivers.get("water.hold_stiffness")
        if stiff is not None:
            return stiff
        rate2 = step_rate_factor(ctx)
        return rate2 * torch.clamp(K_HOLD_STORAGE * drivers["water.storage_area"],
                                   min=K_HOLD * self.bed_area)

    def crown_withdrawal(self, drivers: Mapping, ctx: LawContext) -> Tensor:
        """``w_c`` (m3/s, per junction): the free storage withdrawal at the crown, the
        drop-end area switch included (so that the withdrawal is continuous there). It
        depends on the drivers only: the closure writes it once per pass as the driver
        ``"water.crown_withdrawal"``, which `rate` and `rate_slope` then read."""
        return self._storage(self.crown, drivers, ctx, slopes=False)[0]

    def _band(self, phi: Tensor, drivers: Mapping, ctx: LawContext) -> Tensor:
        """The band ``w_c + stiff (H - H_crown)`` (m3/s) at `phi` (m) (`crown_withdrawal`)."""
        w_c = drivers.get("water.crown_withdrawal")
        if w_c is None:
            w_c = self.crown_withdrawal(drivers, ctx)
        return w_c + self._stiff(drivers, ctx) * (phi - self.crown)

    def surcharged(self, drivers: Mapping, ctx: LawContext) -> Tensor:
        """The EXTRAN surcharge flag (0/1, float64) from the fed heads
        ``drivers["water.head_last"]`` (m): the band positive there (class docstring). With
        a `top` the fed head is taken at most at the top, as SWMM's previous-trial depth
        never exceeds y_max (`dynwave.c:751-754`): a junction whose top IS its crown
        (MaxDepth 0, SurDepth 0) never surcharges."""
        head_last = drivers["water.head_last"]
        if not self.extran:
            return torch.zeros_like(head_last)
        return (self._eligible(drivers, ctx) & ~(self.ponded(drivers) > 0.5)).to(F64)  # :679-691

    def _eligible(self, drivers: Mapping, ctx: LawContext) -> Tensor:
        """Where the fed head makes a junction surcharged but for ponding (bool): above the
        crown, surchargeable, and the band positive there (`surcharged`); a ponding junction's
        fed head counts at most at its full head, where SWMM's next trial would start."""
        head_last = drivers["water.head_last"]
        if not self.extran:
            return torch.zeros_like(head_last, dtype=torch.bool)
        if self.floods:
            head_last = torch.minimum(head_last, self.top)
        return ((head_last > self.crown) & self.surchargeable
                & (self._band(head_last, drivers, ctx) > 0.0))                # dynwave.c:683-691

    def _free(self, phi: Tensor, drivers: Mapping, ctx: LawContext,
              slopes: bool = True) -> tuple[Tensor, Tensor | None]:
        """The non-flooded withdrawal (m3/s) and its slope (m2/s) at `phi` (m): storage,
        the hold band above the crown, or the surcharged anchor (class docstring), and for a
        ponding junction `_pond_free`. Without `slopes` the slope may be `None` (`rate`
        reads the withdrawal alone; a ponding junction's slope is formed regardless)."""
        if self.ponds and "water.pond_area" in drivers:
            return self._pond_free(phi, drivers, ctx)
        return self._unponded(phi, drivers, ctx, slopes)

    def _unponded(self, phi: Tensor, drivers: Mapping, ctx: LawContext,
                  slopes: bool = True) -> tuple[Tensor, Tensor | None]:
        """`_free` without ponding: the withdrawal and slope of the junction below its full
        head (and of every junction that does not pond); without `slopes` the withdrawal
        alone (the slope `None`)."""
        storage, slope, stiff = self._storage(phi, drivers, ctx, slopes)
        if not self.extran:
            return storage, slope
        band = self._band(phi, drivers, ctx)
        above = (phi > self.crown) & self.surchargeable
        if self.ponds and "water.ponded" in drivers:
            above = above & (drivers["water.ponded"] < 0.5)             # dynwave.c:679-680
        free = torch.where(above, torch.maximum(storage, band), storage)
        surcharged = drivers["water.surcharged"] > 0.5
        anchor_slope = drivers["water.surcharge_slope"]
        anchor = anchor_slope * (phi - drivers["water.head_last"])
        free = torch.where(surcharged, anchor, free)                        # dynwave.c:716
        if not slopes:
            return free, None
        slope = torch.where(above & (band > storage), stiff.expand_as(band), slope)
        return free, torch.where(surcharged, anchor_slope.expand_as(slope), slope)

    def _wall_slope(self, drivers: Mapping, ctx: LawContext) -> Tensor:
        """The flood wall's slope (m2/s): the hold band's stiffness, and at least the
        anchor's slope where surcharged, so that above the top the wall always rises
        faster than the withdrawal it caps. The driver ``"water.flood_wall_slope"`` where the
        closure has written it for the pass."""
        given = drivers.get("water.flood_wall_slope")
        if given is not None:
            return given
        stiff = self._stiff(drivers, ctx)
        if not self.extran:
            return stiff
        return torch.where(drivers["water.surcharged"] > 0.5,
                           torch.maximum(stiff, drivers["water.surcharge_slope"]), stiff)

    def top_withdrawal(self, drivers: Mapping, ctx: LawContext) -> Tensor:
        """``w(top)`` (m3/s, per junction): the non-flooded withdrawal at the top (shaped as
        ``drivers["water.net_inflow_last"]``). It depends on the drivers only (the
        surcharge flag included): the closure writes it once per pass as the driver
        ``"water.top_withdrawal"``, which `flood_excess`, `rate` and `rate_slope` then
        read."""
        w_top = drivers.get("water.top_withdrawal")
        if w_top is None:
            top = self.top.expand(drivers["water.net_inflow_last"].shape)
            w_top = self._free(top, drivers, ctx, slopes=False)[0]
        return w_top

    def _wall_on(self, drivers: Mapping) -> Tensor | None:
        """Where the flood wall acts (bool per junction), ``None`` for everywhere: at the
        junctions that do not pond (a ponding junction's ``_pond_free`` is its own wall at the
        full head)."""
        if not self.ponds:
            return None
        return ~torch.isfinite(self.pond_head)

    def flood_excess(self, drivers: Mapping, ctx: LawContext) -> Tensor:
        """The lagged flood excess E (m3/s, >= 0): the fed net inflow
        ``drivers["water.net_inflow_last"]`` over the non-flooded withdrawal at the top,
        ``max(N_last - w(top), 0)``; > 0 exactly where SWMM's update would end above y_max
        (`dynwave.c:752`), i.e. where the junction floods."""
        excess = torch.clamp(
            drivers["water.net_inflow_last"] - self.top_withdrawal(drivers, ctx), min=0.0)
        on = self._wall_on(drivers)
        return excess if on is None else torch.where(on, excess, torch.zeros_like(excess))

    def _wall(self, phi: Tensor, drivers: Mapping, ctx: LawContext) -> Tensor:
        """The flood wall ``w(top) + E + S (H - top)`` (m3/s) at `phi` (m)."""
        w_top = drivers.get("water.top_withdrawal")
        if w_top is None:
            w_top, _ = self._free(self.top.expand(phi.shape), drivers, ctx, slopes=False)
        return (w_top + drivers["water.flood_excess"]
                + self._wall_slope(drivers, ctx) * (phi - self.top))

    def amount(self, phi_nodes: Tensor, drivers: Mapping | None = None) -> Tensor:
        """The water stored at each junction (m3, up to a constant): ``A_s H``, with ``A_s``
        the pass's lagged surface area ``"water.storage_area"``."""
        return drivers["water.storage_area"] * phi_nodes

    def rate(self, phi_nodes: Tensor, phi_start: Tensor, previous: Tensor | None,
             ctx: LawContext, drivers: Mapping | None = None) -> Tensor:
        """Withdrawal (m3/s) at junction heads `phi_nodes` (m) over the step `ctx`: the
        junction rules of the class docstring. `phi_start` and `previous` are not read (the
        step start is SWMM's, from ``"water.head_start"`` and ``"water.net_inflow_start"``)."""
        self._check_scheme(ctx)
        free, _ = self._free(phi_nodes, drivers, ctx, slopes=False)
        if not self.floods:
            return free
        walled = torch.maximum(free, self._wall(phi_nodes, drivers, ctx))       # dynwave.c:752
        on = self._wall_on(drivers)
        return walled if on is None else torch.where(on, walled, free)

    def rate_slope(self, phi_nodes: Tensor, phi_start: Tensor, previous: Tensor | None,
                   ctx: LawContext, drivers: Mapping | None = None) -> Tensor:
        """d(withdrawal)/dH (m2/s), analytic and strictly positive: the derivative of
        `rate`."""
        self._check_scheme(ctx)
        free, slope = self._free(phi_nodes, drivers, ctx)
        if self.floods:
            wall = self._wall(phi_nodes, drivers, ctx)
            wall_slope = self._wall_slope(drivers, ctx).expand_as(wall)
            hold = wall >= free
            on = self._wall_on(drivers)
            if on is not None:
                hold = hold & on
            slope = torch.where(hold, wall_slope, slope)
        return slope.expand(broadcast_shapes(slope.shape, phi_nodes.shape))



class OverflowLoss(Reaction):
    """The contents a flooded junction loses with its overflow (a dynamic-wave quality
    reaction).

    Applied to the quality layer `layer` before the transport step: ``x <- x (1 - f)`` with
    ``f`` the driver ``"<layer>.overflow_loss"`` (per junction, 0..1,
    `DynamicWaveHydraulics`: the overflow over the step, ``dt overflow``, over the
    step-start volume). The transport control volume loses the same water
    (``"sewer.quality_volume"``), so the overflow leaves at the junction's concentration and
    a uniform concentration stays uniform. It is 0 wherever nothing floods. `n_species` is
    the layer's: above 1 its state is (junctions, species)."""

    def __init__(self, n_species: int, layer: str = "water_quality") -> None:
        self.n_species = int(n_species)
        self.layer = layer

    def apply(self, x: Tensor, dt: float | None, drivers: Mapping | None = None) -> Tensor:
        if dt is None:
            return x
        lost = (drivers or {}).get(f"{self.layer}.overflow_loss")
        if lost is None:
            return x
        keep = 1.0 - torch.as_tensor(lost, dtype=F64)
        return x * (keep.unsqueeze(-1) if self.n_species > 1 else keep)

