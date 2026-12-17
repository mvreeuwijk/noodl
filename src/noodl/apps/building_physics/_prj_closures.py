"""Air density and zone air-mass-change closures for `noodl.apps.building_physics.prj`.

Private submodule of `noodl.apps.building_physics.prj`; public symbols are re-exported there.
"""

from __future__ import annotations

import torch
from torch import Tensor

from noodl.apps.building_physics.thermal import R_AIR
from noodl.storage import NodeStorage

F64 = torch.float64


class PrescribedTemperatureDensity:
    """Air density at every node from prescribed node temperatures, the CONTAM route's
    density closure: rho = P_ref / (R T) (ideal gas, TN 1887r1 section 3.18).

    Reads `"T"` (K, full node order: every zone's temperature and the ambient's) and
    `"P_ref"` (Pa, the barometric pressure; scalar or batched). Writes `"rho"` (full node
    order), `"rho_amb"` and, when the model has a species layer, `"<layer>.capacity"`: each
    zone's air mass rho V (kg) on that layer's interior, as ContamX holds it. A scheduled zone
    temperature therefore changes the zone's air mass, and the species step's amount form
    (`TransportLayer.step(capacity_prev=...)`) conserves the contaminant across that change.
    """

    inputs = ("T", "P_ref")

    def __init__(
        self,
        *,
        ambient_index: int,
        volumes: Tensor,
        capacity_nodes: Tensor | None,
        R: float = R_AIR,
        layer: str = "species",
    ) -> None:
        self.ambient_index = int(ambient_index)
        self.volumes = torch.as_tensor(volumes, dtype=F64)
        self.capacity_nodes = capacity_nodes
        self.R = float(R)
        self.capacity_key = f"{layer}.capacity"
        self.outputs = ("rho", "rho_amb") + (
            (self.capacity_key,) if capacity_nodes is not None else ()
        )
        self.output_units = {"rho": "kg/m3", "rho_amb": "kg/m3"}
        if capacity_nodes is not None:
            self.output_units[self.capacity_key] = "kg"

    @property
    def input_specs(self) -> dict[str, dict]:
        """The node temperatures and barometric pressure this closure reads."""
        return {
            "T": dict(
                description="air temperature at every node (zones and ambient)",
                unit="K",
                over="nodes",
            ),
            "P_ref": dict(
                description="barometric pressure (not corrected to sea level)", unit="Pa"
            ),
        }

    def __call__(self, state, drivers):
        T = drivers["T"]
        P = torch.as_tensor(drivers["P_ref"], dtype=T.dtype)
        rho = P.unsqueeze(-1) / (self.R * T)
        out = {"rho": rho, "rho_amb": rho[..., self.ambient_index]}
        if self.capacity_nodes is not None:
            out[self.capacity_key] = (rho * self.volumes)[..., self.capacity_nodes]
        return out


class ZonePressureDensity:
    """ContamX's `densZP = 1`: zone densities at the zone's absolute pressure.

    Writes `rho = rho_Pb * (1 + phi / P_ref)` over the full-node `drivers["rho"]`, which
    `PrescribedTemperatureDensity` evaluates at the barometric pressure alone
    (`P_ref / (R T)`), so the result is `(P_ref + phi) / (R T)`. `phi` is the air layer's
    gauge pressure at each node's reference height, read from `state["air.phi"]` -- the
    PREVIOUS solve's, because a closure runs before the solve it feeds. The ambient node is
    the zero-gauge boundary, so `rho_amb` is unchanged. With no `"air.phi"` in the state (the
    initial state `project_to_model` returns) the correction is zero. `P_ref` is read from the
    drivers when present (a weather file's pressure is then used), else `Pb` stands.

    The zone air mass (the species layer's capacity, when `capacity_key` is given) carries the
    same `(1 + phi / P_ref)` factor, as ContamX's zone mass does under `densZP`.
    `densities=False` applies the factor to that zone air mass ONLY and leaves `rho` at the
    barometric pressure: ContamX's zone mass under `dodMdt = 1` with `densZP = 0` (measured;
    `project_to_model` adds it for such a project).

    Consequently a single `model.steady` is one fixed-point pass; `steady` below repeats it
    to convergence. A transient `model.step` uses the pressures of the step before, a lag of
    one step on a term of relative size |P_zone| / Pb.
    """

    def __init__(
        self,
        Pb: float,
        *,
        layer: str = "air",
        capacity_key: str | None = None,
        capacity_nodes: Tensor | None = None,
        densities: bool = True,
    ) -> None:
        self.Pb = float(Pb)
        self.densities = bool(densities)
        self.key = f"{layer}.phi"
        self.capacity_key = capacity_key
        self.capacity_nodes = capacity_nodes
        self.outputs = (("rho",) if self.densities else ()) + (
            (self.capacity_key,) if self.capacity_key is not None else ()
        )
        self.inputs = (self.key, "P_ref") + self.outputs
        self.output_units: dict[str, str] = {}
        if self.densities:
            self.output_units["rho"] = "kg/m3"
        if self.capacity_key is not None:
            self.output_units[self.capacity_key] = "kg"

    def __call__(self, state, drivers):
        phi = state.get(self.key)
        if phi is None:
            return {}
        P = torch.as_tensor(drivers.get("P_ref", self.Pb), dtype=phi.dtype)
        factor = 1.0 + phi / P.unsqueeze(-1)
        out = {"rho": drivers["rho"] * factor} if self.densities else {}
        if self.capacity_key is not None:
            if self.capacity_key not in drivers:
                raise KeyError(
                    f"ZonePressureDensity: driver {self.capacity_key!r} (the zone air mass "
                    f"this closure rescales to the zone's absolute pressure) is missing; a "
                    f"density closure that writes it must run first"
                )
            out[self.capacity_key] = drivers[self.capacity_key] * factor[..., self.capacity_nodes]
        return out


class ZoneAirMassChange(NodeStorage):
    """The zone air mass as node storage on the airflow network (CONTAM's dodMdt option;
    `simulate` switches it on for a model that carries it, unless `air_mass_change=False`).
    Over a step the layer withdraws the air-mass change at the step's rate:

        w = ((P_ref + phi) V / (R T) - M_start) / dt,

    the air mass at the zone's ABSOLUTE pressure at the step's end, minus the mass at its
    start, over the step. ContamX takes the mass at the absolute pressure whether or not the
    densities the flows see include the zone pressure (measured: a zone depressurised by an
    exhaust switching on loses M dP_zone / (Pb dt) in that step). The withdrawal depends on
    the zone's own pressure with slope V / (R T dt), which the airflow solve's Jacobian
    carries, so the step converges at any length (the slope outgrows the envelope's
    conductance for short steps).

    The step length and scheme come from the layer (`project_to_model` sets
    `scheme="backward_euler"`, CONTAM's), and without a step the storage is absent. The
    amount is `mass`; `change` takes the start mass from `"<layer>.mass_start"` (kg, at this
    storage's nodes, in their order) instead of from `amount(phi_start)`, because CONTAM
    takes the start mass at the start temperature. Reads `"T"` and `"P_ref"`. Without
    `"<layer>.mass_start"` it withdraws nothing and adds nothing to the Jacobian: the steady
    and quasi-steady solves are unchanged. The withdrawal is a difference of masses of order
    M, so the solve cannot resolve it below about 1e-16 M / dt (kg/s).
    """

    linear = True

    def __init__(self, nodes, volumes: Tensor, *, layer: str = "air", R: float = R_AIR) -> None:
        super().__init__(nodes)
        self.register_buffer("V", torch.as_tensor(volumes, dtype=F64))
        self.R = float(R)
        self.mass_key = f"{layer}.mass_start"

    def amount(self, phi_nodes: Tensor, drivers) -> Tensor:
        """(P_ref + phi) V / (R T) at this storage's nodes (kg)."""
        P = torch.as_tensor(drivers["P_ref"], dtype=phi_nodes.dtype).unsqueeze(-1)
        return (P + phi_nodes) * self.V / (self.R * drivers["T"][..., self.nodes])

    def change(self, phi_nodes, phi_start, drivers=None):
        if drivers is None or self.mass_key not in drivers:
            return phi_nodes * 0.0
        return self.amount(phi_nodes, drivers) - drivers[self.mass_key]

    def capacity(self, phi_nodes, phi_start, drivers=None):
        if drivers is None or self.mass_key not in drivers:
            return torch.zeros_like(phi_nodes)
        slope = self.V / (self.R * drivers["T"][..., self.nodes])
        return slope.expand(torch.broadcast_shapes(slope.shape, phi_nodes.shape))
