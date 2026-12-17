"""Electrical circuits: resistors, capacitors, inductors, sources, diodes, switches,
transformers, controlled sources, impedances, constant-power loads and power converters,
solved in a `KirchhoffLayer` (node voltages in V, branch currents in A, the currents of
sources and dynamic devices as unknowns), in DC, transient and phasor (AC) modes. A netlist
is a `Circuit` of devices (`Resistor`, `Capacitor`, `VoltageSource`, ...); `build_model`
turns it into a model, analysed by `operating_point`, `initial_state`, `transient`,
`ac_sweep` and `device_values`. Device laws follow the Modelica Standard
Library (`Modelica.Electrical.Analog`); impedances, constant-power loads and converters
follow the Modelica Buildings Library (`Buildings.Electrical`). `JouleHeating` couples a
circuit to a thermal network (Joule heat out, heat-port temperatures back).
"""

from noodl.apps.electrical.analysis import (
    ac_sweep,
    device_values,
    initial_drivers,
    initial_state,
    operating_point,
    transient,
)
from noodl.apps.electrical.circuit import (
    LAYER,
    Capacitor,
    Circuit,
    Conductor,
    ControlledSource,
    CurrentSource,
    Diode,
    IdealTransformer,
    Inductor,
    Resistor,
    Switch,
    Transformer,
    VoltageSource,
    build_model,
)
from noodl.apps.electrical.converters import ImpedanceTransformer, PowerConverter
from noodl.apps.electrical.laws import (
    Capacitance,
    DependentSource,
    Inductance,
    JunctionDiode,
    MutualInductance,
    PrescribedCurrent,
    PrescribedVoltage,
    Resistance,
    SwitchedConductance,
    TransformerRatio,
)
from noodl.apps.electrical.loads import ConstantPowerLoad, Impedance
from noodl.apps.electrical.modelica import read_modelica_circuit
from noodl.apps.electrical.thermal import HeatedEdge, JouleHeating
from noodl.apps.electrical.waveforms import Constant, Pulse, Ramp, Signal, Sine, Step

__all__ = [
    "LAYER",
    "Capacitance",
    "Capacitor",
    "Circuit",
    "Conductor",
    "Constant",
    "ConstantPowerLoad",
    "ControlledSource",
    "CurrentSource",
    "DependentSource",
    "Diode",
    "HeatedEdge",
    "IdealTransformer",
    "Impedance",
    "ImpedanceTransformer",
    "Inductance",
    "Inductor",
    "JouleHeating",
    "JunctionDiode",
    "MutualInductance",
    "PowerConverter",
    "PrescribedCurrent",
    "PrescribedVoltage",
    "Pulse",
    "Ramp",
    "Resistance",
    "Resistor",
    "Signal",
    "Sine",
    "Step",
    "Switch",
    "SwitchedConductance",
    "Transformer",
    "TransformerRatio",
    "VoltageSource",
    "ac_sweep",
    "build_model",
    "device_values",
    "initial_drivers",
    "initial_state",
    "operating_point",
    "read_modelica_circuit",
    "transient",
]
