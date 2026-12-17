"""Assemble a `Netlist` into a noodl circuit model: laws, drivers, step grid, start state, names.

`build(netlist, doc)` returns `(model, state, drivers, names)`: a `Model` with a
`KirchhoffLayer` named `"electrical"` (real, or phasor for a model with MBL AC parts) and,
when a device has a heat port, a heat layer named `"thermal"` (a `TransportLayer`) coupled to
it (below), the start state, the drivers on the step grid and a `CircuitNames` that maps the
document's compared columns to noodl quantities.

Network and laws
----------------
The `Network` holds the electrical nodes (`Netlist.node_names`, node 0 `"0"` the only
boundary) and then the thermal nodes (`Netlist.thermal_names`; no edge of the electrical layer
touches them), so a node's position in `phi` is its netlist number (electrical) or the number
of electrical nodes plus its thermal number. Every device kind is one law instance carrying
per-edge parameters in device order (a two-port device adds its two edges consecutively); the
kinds come in the order `voltage_source`, `resistor`, `diode`, `capacitor`, `inductor`,
`transformer`, `ideal_transformer`, `impedance`, `load`, `impedance_transformer`,
`power_converter` (empty ones omitted), which is also the order of the layer's flows `q`.

A capacitor with one pin on node 0 (the ground) is not an edge: it is a `LinearStorage` at its
other pin, `v0` as its initial potential (`-v0` when the ground is pin `p`), and its current
is the layer's `"electrical.storage_flow"` entry (`CircuitNames.storage`), so it takes no
place in the flows `q`. A capacitor between two other nodes, and every capacitor of a phasor
model, is a `capacitor` edge.

- MSL `Basic.Resistor` / `VariableResistor`: `Resistance(R, alpha, T_ref)` reading the
  per-edge temperature `"electrical.resistor.T"` (the device's `T` without a heat port) and,
  when a variable resistor exists, the scale `"electrical.resistor.scale"` (its input `R`;
  1 for a fixed resistor, whose resistance is `R`).
- MSL `Semiconductors.Diode`: `JunctionDiode(Ids, Vt, Maxexp, R, N, TNOM, XTI, EG)`, reading
  `"electrical.diode.T"` with `useTemperatureDependency`.
- MSL `Capacitor`, `Inductor`, `Transformer`, `IdealTransformer`: `Capacitance`,
  `Inductance`, `MutualInductance`, `TransformerRatio`, from the device parameters.
- MSL voltage sources: `PrescribedVoltage(1.0)` with one `Signal` waveform per source reading
  the series `"electrical.voltage_source.value"` (below); MBL `DC.Sources.ConstantVoltage`
  (edge `c1 -> 0`, value `V`) joins the same kind.
- MBL `DC.Loads.Resistor`, `DC.Lines.TwoPortResistance`: `Impedance(R)`; `TwoPortRCLine`:
  `Impedance(R/2)` on `p1 -> mid` and `n1 -> mid`, and with `use_C` a `Capacitance(C)` on
  `mid -> c2` starting at the recorded `Vc`.
- MBL AC impedances, `Impedance(R, L, C)` at the layer's frequency: `Loads.Impedance` (an
  inductive one `(R, L)`, a capacitive one `(R, C)`, `C > 0`; a balanced three-phase one in
  triangle, `star = false`, `R/3`, `L/3`, `3 C`), `Lines.TwoPortResistance` `(R)`,
  `TwoPortInductance` `(0, L)`, `TwoPortRL` `(R, L)`, the one-phase `Line` `(R/3, L/3)`, and
  `TwoPortRLC` / the balanced three-phase `Line` as a T: `(R/2, L/2)` on `p -> mid` and on
  `n -> mid`, and with `C > 0` the shunt `(0, C)` on `mid -> 0`.
- MBL loads, `ConstantPowerLoad(P, Q, V_nominal, linearized)` with the ABSORBED power
  `P = -P_mbl`, `Q = -P_mbl tan(acos(pf))` (`Inductive`; 0 for `Resistive` and the DC
  `Conductor`, `direct_current=True`). Load modes (`Interfaces/Load.mo`):
  `FixedZ_steady_state` `P_mbl = P_nominal`; `VariableZ_y_input` `P_nominal` scaled by
  `1e-10 + (1 - 1e-10) y`; `VariableZ_P_input` `P_mbl = 1` scaled by the input `Pow`; the
  scales are the series `"electrical.load.scale"`. The power factor enters as MBL's
  `smoothMin(pf, 0.99999, 2.5e-6)`: `pf` itself below the band, 0.99999 above it, refused
  inside it.
- MBL `ACACTransformer`: `ImpedanceTransformer(VHigh/VLow, Zp e^{j atan(XoverR)})`,
  `Zp = VHigh^2 Zperc / VABase`, edges `n -> 0`, `p -> 0`; `ACDCConverter`:
  `PowerConverter(conversionFactor, eta)`, edges `ac -> 0`, `p1 -> p2`.

Heat ports
----------
A model in which a resistor or diode has an enabled heat port gets a heat layer `"thermal"`,
a conduction-only `TransportLayer` (`flow_kind=()`, `quantity="temperature"`, K; sources in
W, capacity in J/K) on the thermal nodes. Each `ThermalConductor` is a conduction edge of
kind `conductor` (`port_a -> port_b`, conductance `G`); each `HeatCapacitor` adds its `C` to
the capacity of its node (`T0`, the recorded start temperature, is that node's start value);
the fixed temperatures (`HeatTransfer.Sources.FixedTemperature`,
`Celsius.FixedTemperature`) are the boundary nodes, `"thermal.x_boundary"` holding their
temperatures in K in thermal-node order. A thermal node with no heat capacitor (a heat port
between conductors) holds no heat: it is `storage_free`, and the layer folds it into its
neighbours, so its temperature is the algebraic balance of its heat. There is no reference
node: temperatures are absolute. A thermal node that is not a fixed temperature and that no
conductor reaches (a heat capacitor directly on a heat port with nothing else) is refused.

The `JouleHeating` closure writes each heated device's `LossPower = v i` into the layer's
sources `"thermal.sources"` (W, full node order) and its heat-port temperature into its slot
of `"electrical.resistor.T"` / `"electrical.diode.T"` (devices without a heat port keep their
parameter `T`); the layers are coupled by `coupling="iterate"` with Anderson mixing on the
circuit, to `1e-10` V and K on the potentials and temperatures and `1e-10` A on the circuit's
flows. The heat layer is re-solved from the step start on every pass, so its temperatures are
a function of the circuit's state alone, and the Anderson mixing mixes them with the
circuit's potentials and currents and judges their fixed-point residual too (a relaxed heat
state would carry a memory of earlier passes into the map the mixing sees, and the iteration
would stop with the device temperatures up to 1e-6 K away from the heat layer's). The
closure carries the sources as state, so a trapezoidal step integrates the heat as
`dt/2 (P_start + P_end)`, as the circuit's capacitors and inductors integrate their currents; the
runner steps the heat layer with the circuit's rule (`run.simulate_circuit`). The thermal
start state: each heat capacitor's node at its `T0`, every other interior node at the mean of
the fixed and the heat capacitors' temperatures; the sources start at zero and the
temperature drivers at the start temperatures of the heat ports.

Sources, signal inputs and the step grid
----------------------------------------
Every MSL voltage source becomes the equivalent `Modelica.Blocks.Sources` block
(`ConstantVoltage` -> `Constant(k=V)`, `StepVoltage` -> `Step(height=V)`, `SineVoltage` ->
`Sine(amplitude=V, f, phase)`, `RampVoltage` -> `Ramp(height=V, duration)`, `PulseVoltage`
-> `Pulse(amplitude=V, width, period)`, each with its `offset` and `startTime`), evaluated by
the building reader's `signals.evaluate` on the step grid (the left limit at an event). The
variable-frequency sources integrate their frequency exactly, `phi = 2 pi sum(mean f dt)`
over the step grid (`signals.interval_means`, `phi = 0` at the start) and give
`offset + V sin(phi)` (`cos` for the cosine class). `SignalVoltage` follows its input `v`.
Signal inputs (`VariableResistor.R`, the loads' `y` and `Pow`, the sources' `f`, `V`, `v`)
come from the document's signals, `Modelica.Blocks.Math` chains included; an enabled input
nothing drives, and a signal driving an input the reader does not read, are refused.

The step grid is the output grid plus every jump and kink of those signals and of the source
blocks (`noodl.modelica.timeline.driver_grid`), each interval split into `substeps` steps, so the
grid at `2 r` substeps is the grid at `r` halved. A step starting at a jump (and the first
step) is backward Euler: `CircuitNames.restarts`.

Phasors
-------
A phasor model holds the MBL convention: a terminal's `v = {v[1], v[2]}` is the complex node
potential `v[1] + j v[2]` (and the same for `i`), a root-mean-square phasor in the frame
rotating with the source angle `2 pi f t` (`PhaseSystems.OnePhase.phaseVoltages`:
`v = {V cos(phi), V sin(phi)}`). The reader writes each AC source as `PrescribedVoltage` with
the complex amplitude `V e^{j phiSou}` and a `Constant` waveform, so the layer's potentials
ARE MBL's phasors (no `Sine` waveform, whose phasor is noodl's peak-amplitude convention, is
used), and the power laws, which assume root-mean-square phasors (`S = dp conj(q)`), hold.

Start state
-----------
A model with storage starts from the reference's recorded start values: `"electrical.phi"`
from the capacitor voltages, propagated breadth-first over the capacitor edges from node 0
(`phi[v] = phi[u] - v0` along `u -> v`, whether the capacitor is an edge or a storage; a group
of capacitors not reaching node 0 is rooted at 0 V on its first node; a capacitor closing a
loop is not read), every other node 0; `"electrical.storage_flow"` (one entry per capacitor to
ground) zero; and `"electrical.q"` zero except on inductor and transformer edges (their
recorded currents). The
first step is backward Euler, so it reads only the capacitor voltages and the inductor
currents. A model without storage starts its Newton solve from a flat guess: every
electrical node but node 0 at the largest source magnitude at the start time (complex in a
phasor model), all flows zero.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

import torch

from noodl.apps.electrical.converters import ImpedanceTransformer, PowerConverter
from noodl.apps.electrical.laws import (
    Capacitance,
    Inductance,
    JunctionDiode,
    MutualInductance,
    PrescribedVoltage,
    Resistance,
    TransformerRatio,
)
from noodl.apps.electrical.loads import ConstantPowerLoad, Impedance
from noodl.apps.electrical.modelica.netlist import Device, Netlist, _finite, raise_problems
from noodl.apps.electrical.modelica.schema import FLAG_DEFAULTS, CircuitDoc, Signal
from noodl.apps.electrical.thermal import HeatedEdge, JouleHeating
from noodl.apps.electrical.waveforms import Constant
from noodl.apps.electrical.waveforms import Signal as SignalWaveform
from noodl.layers.kirchhoff import KirchhoffLayer
from noodl.layers.transport import TransportLayer
from noodl.model import Model
from noodl.modelica import signals, timeline
from noodl.modelica.inputs import EVALUATION_ERRORS, SignalResolver, evaluation_problem
from noodl.modelica.schema import flag
from noodl.modelica.timeline import SERIES as _SERIES
from noodl.storage import LinearStorage
from noodl.topology import Network

Tensor = torch.Tensor
F64 = torch.float64
C128 = torch.complex128
State = dict[str, Tensor]
Drivers = dict[str, Tensor]

__all__ = ["CircuitNames", "Column", "build"]

LAYER = "electrical"
SOURCE_KEY = "electrical.voltage_source.value"
RESISTOR_T = "electrical.resistor.T"
RESISTOR_SCALE = "electrical.resistor.scale"
DIODE_T = "electrical.diode.T"
LOAD_SCALE = "electrical.load.scale"
THERMAL = "thermal"
CONDUCTOR = "conductor"
_THERMAL_ROLES = ("thermal_conductor", "heat_capacitor", "fixed_temperature")
# The coupled iteration's tolerances: potentials in V, temperatures in K, flows in A.
_ITERATE_TOL = {LAYER: 1e-10, THERMAL: 1e-10}
_ITERATE_FLOW_TOL = {LAYER: 1e-10}
_ITERATE_MAX = 100
_KINDS = (
    "voltage_source",
    "resistor",
    "diode",
    "capacitor",
    "inductor",
    "transformer",
    "ideal_transformer",
    "impedance",
    "load",
    "impedance_transformer",
    "power_converter",
)
_BLOCKS = "Modelica.Blocks.Sources."
_MSL_SOURCES = "Modelica.Electrical.Analog.Sources."
_VARIABLE_FREQUENCY = (
    "SineVoltageVariableFrequencyAndAmplitude",
    "CosineVoltageVariableFrequencyAndAmplitude",
)
# MSL voltage source -> (equivalent Blocks.Sources block, {block parameter: source parameter}).
_EQUIVALENT = {
    "ConstantVoltage": ("Constant", {"k": "V"}),
    "StepVoltage": ("Step", {"height": "V", "offset": "offset", "startTime": "startTime"}),
    "SineVoltage": (
        "Sine",
        {
            "amplitude": "V",
            "f": "f",
            "phase": "phase",
            "offset": "offset",
            "startTime": "startTime",
        },
    ),
    "RampVoltage": (
        "Ramp",
        {"height": "V", "duration": "duration", "offset": "offset", "startTime": "startTime"},
    ),
    "PulseVoltage": (
        "Pulse",
        {
            "amplitude": "V",
            "width": "width",
            "period": "period",
            "nperiod": "nperiod",
            "offset": "offset",
            "startTime": "startTime",
        },
    ),
}
_PF_LIMIT, _PF_BAND = 0.99999, 2.5e-6  # MBL InductiveLoad: smoothMin(pf, 0.99999, 2.5e-6)
_LOAD_EPS = 1e-10  # MBL Interfaces/Load.mo: load = eps + (1 - eps) y
_MODE = "Buildings.Electrical.Types.Load."
_TERMINAL = re.compile(
    r"^(?P<inst>[^.]+)\.(?P<term>terminal(?:_n|_p)?)\."
    r"(?P<var>[vi])\[(?P<k>[12])\]$"
)


# ------------------------------------------------------------------------------ names
@dataclass(frozen=True)
class Column:
    """A compared value: `part(offset + sum(c * history[key][..., i] for i, c in terms))`,
    with `part` `"real"` or `"imag"` (of a phasor; the real part of a real value is itself).
    `offset` is a constant part: a fixed temperature, which no state holds."""

    key: str
    terms: tuple[tuple[int, float], ...]
    part: str = "real"
    offset: float = 0.0


@dataclass(frozen=True, eq=False)
class CircuitNames:
    """What the reader built, by name.

    `times` is the output grid (s), `grid` the step grid; `restarts` holds the indices `k`
    whose step `grid[k] -> grid[k+1]` is backward Euler (0 and every signal jump). `dynamic`
    is true when something stores state (a capacitor, an inductor, a heat capacitor),
    `phasor` for a phasor model. `nodes` maps an electrical node name to its position in
    `"electrical.phi"` (the network's node order), `thermal_nodes` a thermal node name to its
    position in the heat layer's state `"thermal.x"` (fixed temperatures, which are boundary
    nodes, are not in it); `devices` maps a device to `(kind, positions of its edges in the
    layer's q)` (the kind of its first edge: a `TwoPortRCLine` with `use_C` lists its two
    `impedance` edges, then its `capacitor` edge; a capacitor to ground has no edge: its
    entry is in `storage`); `storage` maps a capacitor to ground to its position in
    `"electrical.storage_flow"`; `sources` maps a voltage source to its
    position among the sources, the column of `"series:electrical.voltage_source.value"` in
    a real model; `columns` maps every compared column to its `Column`.
    """

    model: str
    times: Tensor
    grid: Tensor
    restarts: frozenset[int]
    dynamic: bool
    phasor: bool
    nodes: dict[str, int]
    thermal_nodes: dict[str, int]
    devices: dict[str, tuple[str, tuple[int, ...]]]
    sources: dict[str, int]
    columns: dict[str, Column]
    storage: dict[str, int] = field(default_factory=dict)

    def value(self, history: Mapping[str, Tensor], column: str) -> Tensor:
        """The column's value from `history` (entries `(T, ..., n)`, stacked over time):
        `(T, ...)`, float64."""
        if column not in self.columns:
            raise KeyError(f"no compared column {column!r}")
        col = self.columns[column]
        x = history[col.key]
        total = sum((c * x[..., i] for i, c in col.terms), torch.full_like(x[..., 0], col.offset))
        if total.is_complex():
            return total.imag if col.part == "imag" else total.real
        return torch.zeros_like(total) if col.part == "imag" else total


# ------------------------------------------------------------------------------ helpers
def _shown(value) -> str:
    """`repr(value)`, shortened for the message (a huge integer has a very long one)."""
    try:
        text = repr(value)
    except ValueError:  # an integer beyond Python's digit limit for str()
        return "a very large integer"
    return text if len(text) <= 40 else f"{text[:20]}...({len(text)} characters)"


def _number(device: Device, key: str, problems: list[str], default: float | None = None) -> float:
    """A finite numeric parameter of `device` (`default` when given and absent); a missing,
    non-numeric or non-finite one is a problem (0.0 stands in for it)."""
    value = device.parameters.get(key, default)
    number = _finite(value)
    if number is None:
        problems.append(
            f"{device.name} ({device.cls}): parameter {key} must be a finite "
            f"number, found {_shown(value)}"
        )
        return 0.0
    return number


def _positive(device: Device, key: str, problems: list[str]) -> float | None:
    """A numeric parameter that must be finite and > 0; `None` (with a problem)
    otherwise."""
    value = device.parameters.get(key)
    number = _finite(value)
    if number is None or not number > 0:
        problems.append(
            f"{device.name} ({device.cls}): parameter {key} must be a finite "
            f"number > 0, found {_shown(value)}"
        )
        return None
    return number


def _flag(device: Device, key: str, problems: list[str]) -> bool:
    """A Boolean parameter of `device`, its Modelica default when not exported."""
    return flag(
        device.parameters,
        key,
        default=FLAG_DEFAULTS.get(key, False),
        problems=problems,
        where=f"{device.name} ({device.cls})",
    )


def _initial(device: Device, key: str, problems: list[str]) -> float:
    if key not in device.initial:
        problems.append(f"{device.name} ({device.cls}): the start value of {key} was not exported")
        return 0.0
    return float(device.initial[key])


def _short(device: Device) -> str:
    return device.cls.rsplit(".", 1)[-1]


@dataclass
class _Edge:
    device: str
    u: int
    v: int
    values: dict


# ------------------------------------------------------------------------------ builder
class _Builder:
    def __init__(self, netlist: Netlist, doc: CircuitDoc, substeps: int) -> None:
        self.nl = netlist
        self.doc = doc
        self.problems: list[str] = []
        self.edges: dict[str, list[_Edge]] = {k: [] for k in _KINDS}
        self.added: list[tuple[str, _Edge]] = []  # (kind, edge) in the order added
        self.grounded: list[_Edge] = []  # capacitors to ground: storage entries
        self.capacitors: list[_Edge] = []  # every capacitor, in the order added
        self.source_blocks: list[Signal] = []

        # the step grid: output times plus every event of the signals and source blocks
        for device in netlist.devices:
            if device.role == "voltage_source" and _short(device) in _EQUIVALENT:
                block = self._equivalent(device)
                if block is not None:
                    self.source_blocks.append(block)
        timed = (*netlist.signals, *self.source_blocks)

        def events(lo: float, hi: float) -> tuple[set[float], set[float], set[float]]:
            return (*timeline.signal_events(timed, lo, hi), set())

        self.times = timeline.experiment_times(doc.experiment)
        self.grid = timeline.driver_grid(doc.experiment, events, substeps)
        jumps, _ = timeline.grid_events(self.grid, events)
        self.restarts = frozenset(
            {0} | {int(k) for k in torch.nonzero(torch.isin(self.grid, jumps)).flatten()}
        )
        self.inputs = SignalResolver(netlist.signals, self.grid, self.problems)
        self.n_grid = self.grid.numel()

    # ---------------------------------------------------------------- sources
    def _equivalent(self, device: Device) -> Signal | None:
        block, mapping = _EQUIVALENT[_short(device)]
        parameters = {}
        for key, src in mapping.items():
            if src in device.parameters:
                parameters[key] = device.parameters[src]
        if "V" not in device.parameters:
            self.problems.append(
                f"{device.name} ({device.cls}): parameter V must be a number, found None"
            )
            return None
        return Signal(
            name=device.name,
            cls=_BLOCKS + block,
            parameters=parameters,
            drives=(f"{device.name}.v",),
        )

    def _source_series(self, device: Device) -> Tensor | None:
        """An MSL source's value at every grid time."""
        short = _short(device)
        if short in _EQUIVALENT:
            block = next((b for b in self.source_blocks if b.name == device.name), None)
            if block is None:
                return None
            try:
                return signals.evaluate(block, self.grid, t_start=float(self.grid[0]))
            except EVALUATION_ERRORS as exc:
                self.problems.append(evaluation_problem(block, exc))
                return None
        if short == "SignalVoltage":
            return self.inputs.require(device, "v")
        if short in _VARIABLE_FREQUENCY:
            return self._variable_frequency(device, cosine=short.startswith("Cosine"))
        self.problems.append(
            f"{device.name} ({device.cls}): voltage source is not supported"
        )  # pragma: no cover - every role class is handled
        return None

    def _variable_frequency(self, device: Device, *, cosine: bool) -> Tensor | None:
        """`offset + V sin(phi)` (`cos`), `phi = 2 pi` times the exact integral of `f`."""
        p = self.problems
        offset = _number(device, "offset", p)
        dt = self.grid[1:] - self.grid[:-1]
        if _flag(device, "useConstantFrequency", p):
            means = torch.full_like(dt, _number(device, "constantFrequency", p))
        else:
            if self.inputs.require(device, "f") is None:
                return None
            target = f"{device.name}.f"
            means = signals.interval_means(
                lambda t: self.inputs.values_at(target, t), self.grid, self.inputs.breaks(target)
            )[1:]
        phi = 2.0 * math.pi * torch.cat([torch.zeros(1, dtype=F64), torch.cumsum(means * dt, 0)])
        if _flag(device, "useConstantAmplitude", p):
            amplitude = _number(device, "constantAmplitude", p)
        else:
            amplitude = self.inputs.require(device, "V")
            if amplitude is None:
                return None
        return offset + amplitude * (torch.cos(phi) if cosine else torch.sin(phi))

    # ---------------------------------------------------------------- devices
    def add(self, kind: str, device: Device, u: int, v: int, **values) -> None:
        edge = _Edge(device.name, u, v, values)
        self.edges[kind].append(edge)
        self.added.append((kind, edge))

    def add_capacitor(self, d: Device, u: int, v: int, **values) -> None:
        """A capacitor `u -> v`: a storage entry at the other pin when exactly one pin is
        the ground (node 0) of a time-domain model, else a `capacitor` edge."""
        if not self.nl.phasor and (u == 0) != (v == 0):
            # initial potential of the node: v0 (ground is pin n), -v0 (ground is pin p)
            edge = _Edge(
                d.name,
                u,
                v,
                {**values, "node": v if u == 0 else u, "sign": -1.0 if u == 0 else 1.0},
            )
            self.grounded.append(edge)
            self.capacitors.append(edge)
            return
        self.add("capacitor", d, u, v, **values)
        self.capacitors.append(self.added[-1][1])

    def device(self, d: Device) -> None:
        p, n, role = self.problems, d.nodes, d.role
        if role == "voltage_source":
            series = self._source_series(d) if not self.nl.phasor else None
            self.add("voltage_source", d, n["p"], n["n"], series=series, amplitude=0.0)
        elif role == "dc_source":
            V = _number(d, "V", p)
            self.add(
                "voltage_source",
                d,
                n["c1"],
                0,
                series=torch.full((self.n_grid,), V, dtype=F64),
                amplitude=complex(V),
            )
        elif role == "ac_source":
            V, phase = _number(d, "V", p), _number(d, "phiSou", p, 0.0)
            self.add(
                "voltage_source",
                d,
                n["a"],
                0,
                series=None,
                amplitude=V * complex(math.cos(phase), math.sin(phase)),
            )
        elif role == "resistor":
            self._resistor(d)
        elif role == "diode":
            values = {
                k: _number(d, k, p)
                for k in ("Ids", "Vt", "Maxexp", "R", "N", "TNOM", "XTI", "EG", "T")
            }
            values["dependent"] = _flag(d, "useTemperatureDependency", p)
            self.add("diode", d, n["p"], n["n"], **values)
        elif role == "capacitor":
            self.add_capacitor(d, n["p"], n["n"], C=_number(d, "C", p), v0=_initial(d, "v", p))
        elif role == "inductor":
            self.add("inductor", d, n["p"], n["n"], L=_number(d, "L", p), i0=_initial(d, "i", p))
        elif role == "mutual_inductance":
            values = {k: _number(d, k, p) for k in ("L1", "L2", "M")}
            i1, i2 = _initial(d, "i1", p), _initial(d, "i2", p)
            self.add("transformer", d, n["p1"], n["n1"], i0=i1, **values)
            self.add("transformer", d, n["p2"], n["n2"], i0=i2, **values)
        elif role == "ideal_transformer":
            ratio = _number(d, "n", p)
            self.add("ideal_transformer", d, n["p1"], n["n1"], n=ratio)
            self.add("ideal_transformer", d, n["p2"], n["n2"], n=ratio)
        elif role in ("dc_resistor", "dc_line"):
            u, v = (n["c1"], n["c2"]) if role == "dc_resistor" else (n["p1"], n["n1"])
            self.add("impedance", d, u, v, R=_number(d, "R", p), L=0.0, C=math.inf)
        elif role == "dc_rc_line":
            half = _number(d, "R", p) / 2.0
            self.add("impedance", d, n["p1"], n["mid"], R=half, L=0.0, C=math.inf)
            self.add("impedance", d, n["n1"], n["mid"], R=half, L=0.0, C=math.inf)
            if _flag(d, "use_C", p):
                self.add_capacitor(
                    d, n["mid"], n["c2"], C=_number(d, "C", p), v0=_initial(d, "Vc", p)
                )
        elif role == "ac_impedance":
            self._ac_impedance(d)
        elif role == "ac_line":
            self._ac_line(d)
        elif role in ("dc_load", "ac_load"):
            self._load(d)
        elif role == "ac_transformer":
            v_high, v_low, base = (_positive(d, k, p) for k in ("VHigh", "VLow", "VABase"))
            zperc, x_over_r = _number(d, "Zperc", p), _number(d, "XoverR", p)
            if None in (v_high, v_low, base):
                return  # reported: no arithmetic on a missing or non-positive rating
            zp = v_high**2 * zperc / base
            angle = math.atan(x_over_r)
            z = zp * complex(math.cos(angle), math.sin(angle))
            ratio = v_high / v_low
            self.add("impedance_transformer", d, n["n"], 0, n=ratio, Z=z)
            self.add("impedance_transformer", d, n["p"], 0, n=ratio, Z=z)
        elif role == "ac_dc_converter":
            k, eta = _number(d, "conversionFactor", p), _number(d, "eta", p)
            self.add("power_converter", d, n["ac"], 0, k=k, eta=eta)
            self.add("power_converter", d, n["p1"], n["p2"], k=k, eta=eta)
        # thermal roles: the thermal network is assembled separately

    def _resistor(self, d: Device) -> None:
        p = self.problems
        values = {k: _number(d, k, p) for k in ("alpha", "T_ref")}
        values["T"] = _number(d, "T", p)
        if _short(d) == "VariableResistor":
            values.update(R=1.0, scale=self.inputs.require(d, "R"))
        else:
            values.update(R=_number(d, "R", p), scale=None)
        self.add("resistor", d, d.nodes["p"], d.nodes["n"], **values)

    def _ac_impedance(self, d: Device) -> None:
        p = self.problems
        for key in ("use_R_in", "use_L_in", "use_C_in"):
            if d.parameters.get(key) is True:
                p.append(
                    f"{d.name} ({d.cls}): {key} = true: impedances following a signal "
                    f"are not supported"
                )
        R = _number(d, "R", p)
        if _flag(d, "inductive", p):
            L, C = _number(d, "L", p), math.inf
        else:
            L, C = 0.0, _number(d, "C", p)
            if not C > 0.0:
                p.append(f"{d.name} ({d.cls}): a capacitive impedance needs C > 0, found C = {C!r}")
                C = math.inf
        if d.parameters.get("star", True) is False:
            R, L, C = R / 3.0, L / 3.0, C * 3.0
        self.add("impedance", d, d.nodes["a"], 0, R=R, L=L, C=C)

    def _ac_line(self, d: Device) -> None:
        p, n, short = self.problems, d.nodes, _short(d)
        if short == "TwoPortInductance":
            R, L = 0.0, _number(d, "L", p)
        elif short == "TwoPortResistance":
            R, L = _number(d, "R", p), 0.0
        else:
            R, L = _number(d, "R", p), _number(d, "L", p)
        if "mid" not in n:
            if short == "Line":  # one-phase Line: TwoPortRL(R/3, L/3)
                R, L = R / 3.0, L / 3.0
            self.add("impedance", d, n["p"], n["n"], R=R, L=L, C=math.inf)
            return
        C = _number(d, "C", p)
        self.add("impedance", d, n["p"], n["mid"], R=R / 2.0, L=L / 2.0, C=math.inf)
        self.add("impedance", d, n["n"], n["mid"], R=R / 2.0, L=L / 2.0, C=math.inf)
        if C > 0.0:
            self.add("impedance", d, n["mid"], 0, R=0.0, L=0.0, C=C)

    def _load(self, d: Device) -> None:
        p = self.problems
        mode = str(d.parameters.get("mode", ""))
        P_nominal = _number(d, "P_nominal", p)
        if mode == _MODE + "FixedZ_steady_state":
            P, scale = P_nominal, torch.ones(self.n_grid, dtype=F64)
        elif mode == _MODE + "VariableZ_y_input":
            y = self.inputs.require(d, "y")
            P, scale = P_nominal, None if y is None else _LOAD_EPS + (1.0 - _LOAD_EPS) * y
        elif mode == _MODE + "VariableZ_P_input":
            P, scale = 1.0, self.inputs.require(d, "Pow")
        else:
            p.append(f"{d.name} ({d.cls}): load mode {mode!r} is not supported")
            return
        tangent = 0.0
        if _short(d) == "Inductive":
            if d.parameters.get("use_pf_in") is not False:
                p.append(
                    f"{d.name} ({d.cls}): use_pf_in = {d.parameters.get('use_pf_in')!r}: "
                    f"a power factor input is not supported"
                )
            pf = _number(d, "pf", p)
            if not 0.0 < pf <= 1.0:
                p.append(f"{d.name} ({d.cls}): pf = {pf!r}: a power factor must lie in (0, 1]")
            elif abs(pf - _PF_LIMIT) < _PF_BAND:
                p.append(
                    f"{d.name} ({d.cls}): pf = {pf!r} lies in the band of MBL's "
                    f"smoothMin(pf, {_PF_LIMIT}, {_PF_BAND}), where its blend is not "
                    f"transcribed"
                )
            else:
                tangent = math.tan(math.acos(min(pf, _PF_LIMIT)))
        a = d.nodes["a"] if d.role == "ac_load" else d.nodes["c1"]
        b = 0 if d.role == "ac_load" else d.nodes["c2"]
        self.add(
            "load",
            d,
            a,
            b,
            P=-P,
            Q=-P * tangent,
            V_nominal=_number(d, "V_nominal", p),
            linearized=_flag(d, "linearized", p),
            direct_current=d.role == "dc_load",
            scale=scale,
        )

    # ---------------------------------------------------------------- laws
    def _same(self, kind: str, key: str, what: str):
        values = {e.values[key] for e in self.edges[kind]}
        if len(values) > 1:
            names = ", ".join(sorted({e.device for e in self.edges[kind]}))
            self.problems.append(f"{names}: {what} cannot be mixed in one model")
        return next(iter(values))

    def _series_driver(self, drivers: Drivers, key: str, columns: list[Tensor | None]) -> None:
        drivers[_SERIES + key] = torch.stack(
            [torch.ones(self.n_grid, dtype=F64) if c is None else c for c in columns], dim=-1
        )

    def storage(self) -> list:
        """The `LinearStorage` carrying every capacitor to ground, in the order added."""
        if not self.grounded:
            return []
        return [
            LinearStorage(
                [e.values["node"] for e in self.grounded],
                torch.tensor([e.values["C"] for e in self.grounded], dtype=F64),
                initial=torch.tensor(
                    [e.values["sign"] * e.values["v0"] for e in self.grounded], dtype=F64
                ),
            )
        ]

    def laws(self, drivers: Drivers) -> list:
        laws = []
        for kind in _KINDS:
            edges = self.edges[kind]
            if not edges:
                continue

            def col(key, edges=edges):
                return torch.tensor([e.values[key] for e in edges], dtype=F64)

            if kind == "voltage_source":
                if self.nl.phasor:
                    amplitude = torch.tensor([e.values["amplitude"] for e in edges], dtype=C128)
                    laws.append(PrescribedVoltage(amplitude, waveforms=Constant()))
                else:
                    self._series_driver(drivers, SOURCE_KEY, [e.values["series"] for e in edges])
                    laws.append(
                        PrescribedVoltage(
                            1.0,
                            waveforms=[SignalWaveform(SOURCE_KEY, i) for i in range(len(edges))],
                        )
                    )
            elif kind == "resistor":
                variable = any(e.values["scale"] is not None for e in edges)
                if variable:
                    self._series_driver(drivers, RESISTOR_SCALE, [e.values["scale"] for e in edges])
                drivers[RESISTOR_T] = col("T")
                laws.append(
                    Resistance(
                        col("R"),
                        alpha=col("alpha"),
                        T_ref=col("T_ref"),
                        temperature=RESISTOR_T,
                        scale=RESISTOR_SCALE if variable else None,
                    )
                )
            elif kind == "diode":
                dependent = self._same(
                    kind, "dependent", "diodes with and without useTemperatureDependency"
                )
                if dependent:
                    drivers[DIODE_T] = col("T")
                laws.append(
                    JunctionDiode(
                        col("Ids"),
                        col("Vt"),
                        col("Maxexp"),
                        col("R"),
                        temperature=DIODE_T if dependent else None,
                        N=col("N"),
                        TNOM=col("TNOM"),
                        XTI=col("XTI"),
                        EG=col("EG"),
                    )
                )
            elif kind == "capacitor":
                laws.append(Capacitance(col("C"), v0=col("v0")))
            elif kind == "inductor":
                laws.append(Inductance(col("L"), i0=col("i0")))
            elif kind == "transformer":
                laws.append(
                    MutualInductance(
                        col("L1")[::2], col("L2")[::2], col("M")[::2], i0=col("i0").reshape(-1, 2)
                    )
                )
            elif kind == "ideal_transformer":
                laws.append(TransformerRatio(col("n")[::2]))
            elif kind == "impedance":
                laws.append(Impedance(col("R"), L=col("L"), C=col("C")))
            elif kind == "load":
                linearized = self._same(kind, "linearized", "linearized and nonlinear loads")
                direct = self._same(kind, "direct_current", "direct- and alternating-current loads")
                variable = any(
                    e.values["scale"] is None or bool((e.values["scale"] != 1.0).any())
                    for e in edges
                )
                if variable:
                    self._series_driver(drivers, LOAD_SCALE, [e.values["scale"] for e in edges])
                laws.append(
                    ConstantPowerLoad(
                        col("P"),
                        col("Q") if not direct else 0.0,
                        V_nominal=col("V_nominal"),
                        linearized=linearized,
                        direct_current=direct,
                        scale=LOAD_SCALE if variable else None,
                    )
                )
            elif kind == "impedance_transformer":
                z = torch.tensor([e.values["Z"] for e in edges[::2]], dtype=C128)
                laws.append(ImpedanceTransformer(col("n")[::2], z))
            else:
                laws.append(PowerConverter(col("k")[::2], col("eta")[::2]))
        return laws

    # ---------------------------------------------------------------- start state
    def start(self, dynamic: bool, n_nodes: int, drivers: Drivers) -> State:
        n_e = len(self.nl.node_names)
        flows = [e for kind in _KINDS for e in self.edges[kind]]
        dtype = C128 if self.nl.phasor else F64
        q = torch.zeros(len(flows), dtype=dtype)
        phi = torch.zeros(n_nodes, dtype=dtype)
        if dynamic:
            k = 0
            for kind in _KINDS:
                for e in self.edges[kind]:
                    if kind in ("inductor", "transformer"):
                        q[k] = e.values["i0"]
                    k += 1
            phi[:n_e] = self._capacitor_potentials(n_e)
        else:
            if self.nl.phasor:
                ref = max(
                    (abs(e.values["amplitude"]) for e in self.edges["voltage_source"]), default=0.0
                )
            else:
                values = drivers.get(_SERIES + SOURCE_KEY)
                ref = 0.0 if values is None else float(values[0].abs().max())
            phi[1:n_e] = ref
        state = {f"{LAYER}.phi": phi, f"{LAYER}.q": q}
        if self.grounded:
            state[f"{LAYER}.storage_flow"] = torch.zeros(len(self.grounded), dtype=F64)
        return state

    def _capacitor_potentials(self, n_e: int) -> Tensor:
        adjacent: dict[int, list[tuple[int, float]]] = {}
        for e in self.capacitors:
            adjacent.setdefault(e.u, []).append((e.v, -e.values["v0"]))
            adjacent.setdefault(e.v, []).append((e.u, e.values["v0"]))
        phi = torch.zeros(n_e, dtype=F64)
        seen: set[int] = set()
        for root in [0, *sorted(adjacent)]:
            if root in seen:
                continue
            seen.add(root)
            queue = [root]
            while queue:
                u = queue.pop(0)
                for v, step in adjacent.get(u, ()):
                    if v not in seen:
                        seen.add(v)
                        phi[v] = phi[u] + step
                        queue.append(v)
        return phi

    # ---------------------------------------------------------------- columns
    def positions(self) -> dict[str, tuple[str, tuple[int, ...]]]:
        """Device -> (kind of its first edge, positions of its edges in `q`), the edges in
        the order the device added them."""
        index = {id(e): k for k, e in enumerate(e for kind in _KINDS for e in self.edges[kind])}
        out: dict[str, tuple[str, list[int]]] = {}
        for kind, e in self.added:
            out.setdefault(e.device, (kind, []))[1].append(index[id(e)])
        return {name: (kind, tuple(edges)) for name, (kind, edges) in out.items()}

    def column(
        self, name: str, devices: dict[str, Device], positions, temperatures: dict[int, int | float]
    ) -> Column | None:
        """The `Column` of compared variable `name`, or `None` when it maps to nothing.
        `temperatures` maps a thermal node to its position in `"thermal.x"` (an `int`) or
        to its fixed temperature (a `float`)."""
        nl = self.nl
        q, phi = f"{LAYER}.q", f"{LAYER}.phi"
        match = _TERMINAL.match(name)
        if match:
            inst, term, var, k = match["inst"], match["term"], match["var"], int(match["k"])
            d = devices.get(inst)
            if d is None:
                return None
            if var == "v":
                if f"{inst}.{term}[{k}]" in nl.node_of:  # DC: one node per conductor
                    return Column(phi, ((nl.node_of[f"{inst}.{term}[{k}]"], 1.0),))
                if f"{inst}.{term}" in nl.node_of:  # AC: one complex node
                    return Column(
                        phi, ((nl.node_of[f"{inst}.{term}"], 1.0),), "real" if k == 1 else "imag"
                    )
                return None
            ac = f"{inst}.{term}" in nl.node_of
            if k == 2 and not ac:
                return None
            found = _terminal_current(d, term)
            if found is None or d.name not in positions:
                return None
            edge, sign = found
            return Column(q, ((positions[d.name][1][edge], sign),), "imag" if k == 2 else "real")
        inst, _, var = name.partition(".")
        d = devices.get(inst)
        if d is None:
            return None
        edges = positions.get(inst, ("", ()))[1]
        for entry, e in enumerate(self.grounded):
            if d.role == "capacitor" and e.device == inst and var == "i":
                # the current entering pin p
                return Column(f"{LAYER}.storage_flow", ((entry, e.values["sign"]),))
        two_pin = d.role in ("resistor", "capacitor", "inductor", "diode", "voltage_source")
        two_port = d.role in ("mutual_inductance", "ideal_transformer")
        if var == "i" and two_pin:
            return Column(q, ((edges[0], 1.0),))
        if var in ("i1", "i2") and two_port:
            return Column(q, ((edges[int(var[1]) - 1], 1.0),))
        if var == "v" and two_pin:
            return Column(phi, ((d.nodes["p"], 1.0), (d.nodes["n"], -1.0)))
        if var == "Vc" and d.role == "dc_rc_line":
            return Column(phi, ((d.nodes["mid"], 1.0), (d.nodes["c2"], -1.0)))
        if var == "T_heatPort" and d.heat_node is not None:
            return _temperature_column(temperatures.get(d.heat_node))
        if var == "T" and d.role == "heat_capacitor":
            return _temperature_column(temperatures.get(d.nodes["port"]))
        return None


def _temperature_column(at: int | float | None) -> Column | None:
    """A thermal node's temperature column: its entry of `"thermal.x"`, or a constant at a
    fixed temperature."""
    if at is None:
        return None
    if isinstance(at, int):
        return Column(f"{THERMAL}.x", ((at, 1.0),))
    return Column(f"{THERMAL}.x", (), offset=at)


# Terminal -> (edge of the device, sign of its flow) for MBL terminal currents: a terminal's
# `i` is the current INTO the device there, so `+q` on an edge leaving that terminal's node,
# `-q` on an edge entering it.
_TERMINAL_CURRENTS = {
    ("dc_source", "terminal"): (0, 1.0),
    ("dc_resistor", "terminal"): (0, 1.0),
    ("dc_load", "terminal"): (0, 1.0),
    ("dc_line", "terminal_n"): (0, 1.0),
    ("dc_line", "terminal_p"): (0, -1.0),
    ("dc_rc_line", "terminal_n"): (0, 1.0),
    ("dc_rc_line", "terminal_p"): (1, 1.0),
    ("ac_source", "terminal"): (0, 1.0),
    ("ac_impedance", "terminal"): (0, 1.0),
    ("ac_load", "terminal"): (0, 1.0),
    ("ac_transformer", "terminal_n"): (0, 1.0),
    ("ac_transformer", "terminal_p"): (1, 1.0),
    ("ac_dc_converter", "terminal_n"): (0, 1.0),
    ("ac_dc_converter", "terminal_p"): (1, 1.0),
}


def _terminal_current(d: Device, term: str) -> tuple[int, float] | None:
    if d.role == "ac_line":
        if term == "terminal_n":
            return 0, 1.0
        if term == "terminal_p":
            return (1, 1.0) if "mid" in d.nodes else (0, -1.0)
        return None
    return _TERMINAL_CURRENTS.get((d.role, term))


# ------------------------------------------------------------------------------ thermal
@dataclass(frozen=True)
class _HeatNetwork:
    """The thermal network read from the netlist, on thermal node numbers: the conductors
    `(port_a, port_b, G)`, the heat capacitors' total capacity and start temperature per
    node, the fixed temperatures, and `interior`, the thermal nodes the heat layer solves
    for, in thermal-node order (its state order)."""

    conductors: tuple[tuple[int, int, float], ...]
    capacity: dict[int, float]
    start: dict[int, float]
    fixed: dict[int, float]
    interior: tuple[int, ...]

    def temperatures(self) -> dict[int, int | float]:
        """Thermal node -> position in `"thermal.x"`, or its fixed temperature."""
        out: dict[int, int | float] = {k: float(t) for k, t in self.fixed.items()}
        out.update({k: i for i, k in enumerate(self.interior)})
        return out


def _heat_network(netlist: Netlist, problems: list[str]) -> _HeatNetwork:
    """The netlist's thermal network (`_HeatNetwork`); a thermal node no conductor reaches
    and no fixed temperature holds is a problem, named."""
    conductors, capacity, start = [], {}, {}
    for d in netlist.devices:
        if d.role == "thermal_conductor":
            conductors.append((d.nodes["port_a"], d.nodes["port_b"], _number(d, "G", problems)))
        elif d.role == "heat_capacitor":
            port = d.nodes["port"]
            capacity[port] = capacity.get(port, 0.0) + _number(d, "C", problems)
            start.setdefault(port, _initial(d, "T", problems))
    fixed = dict(netlist.fixed_temperatures)
    reached = {k for u, v, _ in conductors for k in (u, v)}
    unreached = [
        netlist.thermal_names[k]
        for k in range(len(netlist.thermal_names))
        if k not in reached and k not in fixed
    ]
    if unreached:
        problems.append(
            f"the thermal nodes {', '.join(unreached)} are reached by no "
            f"ThermalConductor and hold no fixed temperature; noodl's heat layer "
            f"conducts heat only along conductors (put a ThermalConductor between "
            f"the heat port and its heat capacitor)"
        )
    interior = tuple(
        k for k in range(len(netlist.thermal_names)) if k in reached and k not in fixed
    )
    return _HeatNetwork(tuple(conductors), capacity, start, fixed, interior)


def _thermal(
    b: _Builder,
    net: Network,
    heated: list[Device],
    heat: _HeatNetwork,
    n_e: int,
    names: list[str],
    drivers: Drivers,
    positions: dict,
) -> tuple[TransportLayer, JouleHeating, State]:
    """The heat layer, the coupling closure and the thermal start state; writes the thermal
    drivers (fixed temperatures, heat-port temperatures) into `drivers`."""
    fixed = sorted(heat.fixed)
    capacity = [heat.capacity.get(k, 0.0) for k in heat.interior]
    layer = TransportLayer(
        net,
        THERMAL,
        flow_kind=(),
        boundary=[names[n_e + k] for k in fixed],
        capacity=torch.tensor(capacity, dtype=F64),
        conduction_kind=CONDUCTOR,
        conductance=torch.tensor([g for *_, g in heat.conductors], dtype=F64),
        storage_free=[
            names[n_e + k] for k, c in zip(heat.interior, capacity, strict=True) if c == 0.0
        ],
        scheme="trapezoidal",
        quantity="temperature",
        unit="K",
        source_unit="W",
        capacity_unit="J/K",
        conductance_unit="W/K",
        linear_solver="direct",
    )
    if layer.interior_idx.tolist() != [n_e + k for k in heat.interior]:
        raise RuntimeError(
            f"read_modelica_circuit: the heat layer's interior nodes "
            f"{[names[i] for i in layer.interior_idx.tolist()]} are not the thermal network's "
            f"solved nodes {[names[n_e + k] for k in heat.interior]} (an internal "
            f"inconsistency of the reader; please report it)"
        )

    # start temperatures: heat capacitors, the mean of those and the fixed ones elsewhere
    known = {**heat.start, **heat.fixed}
    mean = (
        sum(known.values()) / len(known)
        if known
        else sum(float(d.parameters.get("T", 0.0)) for d in heated) / len(heated)
    )
    x = torch.tensor([heat.start.get(k, mean) for k in heat.interior], dtype=F64)
    drivers[f"{THERMAL}.x_boundary"] = torch.tensor([heat.fixed[k] for k in fixed], dtype=F64)
    at = {
        **{k: float(heat.fixed[k]) for k in fixed},
        **{k: float(x[i]) for i, k in enumerate(heat.interior)},
    }

    keys = {"resistor": RESISTOR_T, "diode": DIODE_T}
    base = {key: drivers[key].clone() for key in keys.values() if key in drivers}
    edge_list = []
    for d in heated:
        slot = next(k for k, e in enumerate(b.edges[d.role]) if e.device == d.name)
        edge_list.append(
            HeatedEdge(
                edge=positions[d.name][1][0],
                p=d.nodes["p"],
                n=d.nodes["n"],
                heat_node=n_e + d.heat_node,
                temperature_key=keys[d.role],
                slot=slot,
            )
        )
    closure = JouleHeating(edge_list, layer, electrical=LAYER, base_temperatures=base)
    for d, h in zip(heated, edge_list, strict=True):  # the heat ports' start temperatures
        values = drivers[h.temperature_key].clone()
        values[h.slot] = at[d.heat_node]
        drivers[h.temperature_key] = values
    state = {f"{THERMAL}.x": x, closure.sources_key: torch.zeros(len(names), dtype=F64)}
    return layer, closure, state


def build(
    netlist: Netlist, doc: CircuitDoc, *, substeps: int = 1
) -> tuple[Model, State, Drivers, CircuitNames]:
    """Assemble `netlist` (from `doc`) into `(model, state, drivers, names)` (module
    docstring). Every problem found (a missing parameter, an undriven or unread input, an
    unsupported setting, a compared column that maps to nothing) is raised as ONE
    `ModelicaImportError` naming each."""
    b = _Builder(netlist, doc, substeps)
    for device in netlist.devices:
        b.device(device)
    b.inputs.check_unused()
    n_e = len(netlist.node_names)
    positions = b.positions()
    by_name = {d.name: d for d in netlist.devices}
    heated = [d for d in netlist.devices if d.heat_node is not None]
    heat = _heat_network(netlist, b.problems)
    temperatures = heat.temperatures()
    columns: dict[str, Column] = {}
    for column in doc.compared:
        if column.partition(".")[0] in netlist.omitted:
            continue  # an omitted component's column
        found = b.column(column, by_name, positions, temperatures)
        if found is None:
            b.problems.append(f"compared column {column!r} maps to no noodl quantity")
        else:
            columns[column] = found
    if not heated and any(d.role in _THERMAL_ROLES for d in netlist.devices):
        b.problems.append(
            "the thermal components heat no circuit device (no resistor or "
            "diode has an enabled heat port): a thermal network alone is not "
            "supported"
        )
    raise_problems(b.problems)

    net = Network(dtype=F64)
    names = [*netlist.node_names, *netlist.thermal_names]
    for name in names:
        net.add_node(name)
    for kind in _KINDS:
        for e in b.edges[kind]:
            net.add_edge(names[e.u], names[e.v], kind=kind)
    if heated:
        for u, v, _ in heat.conductors:
            net.add_edge(names[n_e + u], names[n_e + v], kind=CONDUCTOR)

    dtype = C128 if netlist.phasor else F64
    drivers: Drivers = {f"{LAYER}.phi_boundary": torch.zeros(1, dtype=dtype)}
    laws = b.laws(drivers)
    raise_problems(b.problems)
    layer = KirchhoffLayer(
        net,
        LAYER,
        laws,
        boundary=["0"],
        phasor=netlist.phasor,
        quantity="voltage",
        unit="V",
        flow_unit="A",
        storage=b.storage(),
    )
    if netlist.phasor:
        drivers[layer.frequency_key] = torch.tensor(netlist.frequency, dtype=F64)
    dynamic = layer.dynamic
    if heated:
        thermal, closure, thermal_state = _thermal(
            b, net, heated, heat, n_e, names, drivers, positions
        )
        dynamic = dynamic or bool(heat.capacity.keys() - heat.fixed.keys())
        model = Model(
            net,
            [layer, thermal],
            closures=[closure],
            coupling="iterate",
            iterate_tol=_ITERATE_TOL,
            iterate_flow_tol=_ITERATE_FLOW_TOL,
            iterate_acceleration="anderson",
            iterate_max=_ITERATE_MAX,
        )
    else:
        model = Model(net, [layer])
    # with only the thermal side dynamic the circuit has no capacitor or inductor, so its
    # start is zero potentials (no source warm start) and the first step's Newton solves it
    state = b.start(dynamic, len(names), drivers)
    if heated:
        state.update(thermal_state)
    sources = {e.device: i for i, e in enumerate(b.edges["voltage_source"])}
    circuit_names = CircuitNames(
        model=doc.model,
        times=b.times,
        grid=b.grid,
        restarts=b.restarts,
        dynamic=dynamic,
        phasor=netlist.phasor,
        nodes={name: k for k, name in enumerate(netlist.node_names)},
        thermal_nodes={netlist.thermal_names[k]: i for i, k in enumerate(heat.interior)},
        devices=positions,
        sources=sources,
        columns=columns,
        storage={e.device: k for k, e in enumerate(b.grounded)},
    )
    return model, state, drivers, circuit_names
