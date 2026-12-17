"""Streets, junctions, and the builder that turns them into a `Model`.

The network is the ELIMINATED form: every street is a storage
node, every intersection has been eliminated into directed `route` edges between the
streets meeting there, and the atmosphere is the single boundary node that the `vent` and
`exchange` edges reach. There is no Kirchhoff layer and no junction node; the flows are
written by `StreetFlows` into the driver `"street.q"`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from noodl.apps.street_aq.canyon import Z0_B_DEFAULT, Z0_S_DEFAULT
from noodl.apps.street_aq.closures import resolve
from noodl.apps.street_aq.routing import StreetFlows, StreetGeometry
from noodl.layers.reaction import Reaction
from noodl.layers.transport import TransportLayer, active_interior
from noodl.layout import as_stacked
from noodl.model import Drivers, Model, State
from noodl.refs import _clone_drivers, state_from
from noodl.refs import initial_drivers as refs_initial_drivers
from noodl.topology import Network

if TYPE_CHECKING:
    from noodl.apps.street_aq.puff import PuffOptions

_DTYPE = torch.float64
"""EVERY tensor this application builds is float64: `torch.get_default_dtype()` is float32
in this repository, so no tensor here may be built without an explicit dtype."""


@dataclass(frozen=True)
class Street:
    """One street segment between junctions `u` and `v` (the azimuth points `u -> v`): its
    `length`, `width` and building `height` (m), the roughness length of its building walls
    `z0_b` (m, 0.15 by default) and `emission_scale`, a dimensionless factor applied to its
    emissions.

    `emission_scale` multiplies the street's `"street.sources"` driver INSIDE the model
    (`build_model`'s transport layer), so it holds on every route that supplies sources --
    `drivers_at`, `initial_drivers(values=...)`, a hand-built driver -- and the driver itself
    stays the unscaled inventory. `write_case` applies the same factor to the emissions it
    writes into a MUNICH or SIRANE deck, so a noodl run and its exported deck agree. It is
    looked up by street name, never by position, and applied exactly once on each route.
    """

    name: str
    u: str
    v: str
    length: float
    width: float
    height: float
    z0_b: float = Z0_B_DEFAULT
    emission_scale: float = 1.0


STREET_DIRECTIONS = ("planar", "midlatitude_bearing")
"""How `StreetNetwork` turns junction coordinates into street directions.

- `"planar"` (the default): `atan2(dy, dx)` on the planar `x`/`y` metres.
- `"midlatitude_bearing"`: from geographic `lon`/`lat` (degrees), on a locally flat Earth
  whose east-west distance is scaled by the cosine of the STREET'S OWN mid-latitude
  (`midlatitude_bearing`). This is MUNICH's street angle (`ComputeStreetAngle`,
  `StreetNetworkTransport.cxx:3088-3178`), which `read_case(format="munich")` uses. A
  single projection of the whole network to metres (the reader's `x`/`y`, at the
  network's mean latitude) tilts each street by up to about `1e-4` rad on a city-sized
  network, enough to move a junction's in/out switch past a wind sample.
"""

EARTH_RADIUS_M = 6371229.0
"""`StreetNetworkTransport.cxx:18`'s `earth_radius` -- the Earth radius MUNICH turns a
street's endpoint lon/lat into metres with."""


def midlatitude_bearing(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """The compass bearing (radians clockwise from north, in `[0, 2 pi]`) from point 1 to
    point 2, both lon/lat in degrees, on a locally flat Earth: east-west distance
    `R cos(lat_mid) dlon`, north-south `R dlat`, with `lat_mid = (lat1 + lat2) / 2`.

    Written operation for operation as MUNICH's `ComputeStreetAngle`
    (`StreetNetworkTransport.cxx:3123-3177`): `gamma = acos(|dx_m| / dl)` and one of four
    quadrant cases, with MUNICH's own tie-breaks (`dx = 0` counts as east, `dy = 0` as
    north for `dx >= 0` and south for `dx < 0`), so the angles agree to round-off. Plain
    floats: this is a geometry constant, not differentiable in the coordinates (`acos`'s
    slope is unbounded at east and west in any case).
    """
    pi = math.pi
    dx = lon2 - lon1
    x_distance = abs(EARTH_RADIUS_M * math.cos((lat1 + lat2) / 2.0 * pi / 180.0) * dx * pi / 180.0)
    dy = lat2 - lat1
    y_distance = abs(EARTH_RADIUS_M * dy * pi / 180.0)
    dl = math.sqrt(x_distance**2 + y_distance**2)
    if dl == 0.0:
        raise ValueError("midlatitude_bearing: the two points coincide; no direction")
    gamma = math.acos(abs(x_distance / dl))
    if dx >= 0.0 and dy >= 0.0:
        return pi / 2.0 - gamma
    if dx >= 0.0:
        return pi / 2.0 + gamma
    if dy <= 0.0:
        return pi * 1.5 - gamma
    return pi * 1.5 + gamma


@dataclass(frozen=True)
class StreetNetwork:
    """Streets plus the x/y coordinates (metres) of every junction they name.

    `street_direction` (one of `STREET_DIRECTIONS`) says how the street directions
    (`azimuth`) come from the coordinates: `"planar"` from `x`/`y`, or
    `"midlatitude_bearing"` from `lon`/`lat` (degrees, every junction), MUNICH's rule.
    `x`/`y` stay the metres everything else (lengths, plume geometry) uses.
    """

    streets: list[Street]
    x: dict[str, float]
    y: dict[str, float]
    street_direction: str = "planar"
    lon: dict[str, float] | None = None
    lat: dict[str, float] | None = None
    _azimuth: list[float] = field(default_factory=list, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.street_direction not in STREET_DIRECTIONS:
            raise ValueError(
                f"StreetNetwork: street_direction must be one of {STREET_DIRECTIONS}, "
                f"got {self.street_direction!r}"
            )
        geographic = self.street_direction == "midlatitude_bearing"
        if geographic and (self.lon is None or self.lat is None):
            raise ValueError(
                "StreetNetwork: street_direction='midlatitude_bearing' needs lon and lat "
                "(degrees) for every junction"
            )
        seen: set[str] = set()
        for street in self.streets:
            if street.name in seen:
                raise ValueError(f"StreetNetwork: duplicate street name {street.name!r}")
            seen.add(street.name)
            if street.u == street.v:
                raise ValueError(
                    f"StreetNetwork: street {street.name!r} has u and v are the same "
                    f"junction ({street.u!r}); a street with both ends at one junction has "
                    f"no direction there and cannot be routed"
                )
            missing = [n for n in (street.u, street.v) if n not in self.x or n not in self.y]
            if missing:
                raise KeyError(
                    f"StreetNetwork: street {street.name!r} names junction(s) {missing} "
                    f"with no x/y coordinate"
                )
            for attribute in ("length", "width", "height", "z0_b"):
                value = float(getattr(street, attribute))
                if not value > 0:
                    raise ValueError(
                        f"StreetNetwork: street {street.name!r} has {attribute} "
                        f"{value!r}; it must be strictly positive"
                    )
            if geographic:
                missing = [
                    n for n in (street.u, street.v) if n not in self.lon or n not in self.lat
                ]
                if missing:
                    raise KeyError(
                        f"StreetNetwork: street {street.name!r} names junction(s) "
                        f"{missing} with no lon/lat coordinate"
                    )
        if geographic:
            # Counter-clockwise from east, the convention `azimuth` keeps: pi/2 - bearing.
            azimuth = [
                0.5 * math.pi
                - midlatitude_bearing(self.lon[s.u], self.lat[s.u], self.lon[s.v], self.lat[s.v])
                for s in self.streets
            ]
        else:
            azimuth = [
                math.atan2(self.y[s.v] - self.y[s.u], self.x[s.v] - self.x[s.u])
                for s in self.streets
            ]
        object.__setattr__(self, "_azimuth", azimuth)

    @property
    def azimuth(self) -> list[float]:
        """Radians counter-clockwise from EAST, pointing `u -> v`, one per street."""
        return list(self._azimuth)

    @property
    def junctions(self) -> list[str]:
        """Junction names in first-appearance order -- the order `StreetFlows` indexes."""
        out: list[str] = []
        for street in self.streets:
            for node in (street.u, street.v):
                if node not in out:
                    out.append(node)
        return out

    def degree(self, node: str) -> int:
        """How many street ends meet at `node`. Degree one is a dead end."""
        return sum((s.u == node) + (s.v == node) for s in self.streets)


def street_geometry(net: StreetNetwork) -> StreetGeometry:
    """The plain-tensor view of `net` that `StreetFlows` consumes."""
    return StreetGeometry(
        names=[s.name for s in net.streets],
        u=[s.u for s in net.streets],
        v=[s.v for s in net.streets],
        length=torch.tensor([s.length for s in net.streets], dtype=_DTYPE),
        width=torch.tensor([s.width for s in net.streets], dtype=_DTYPE),
        height=torch.tensor([s.height for s in net.streets], dtype=_DTYPE),
        z0_b=torch.tensor([s.z0_b for s in net.streets], dtype=_DTYPE),
        azimuth=torch.tensor(net.azimuth, dtype=_DTYPE),
    )


def from_test_network() -> StreetNetwork:
    """A fixed four-junction, three-street test geometry.

    Coordinates, widths, heights and the 0.15 m roughness are fixed; the lengths are
    recomputed from the coordinates, so `r1` and `r2` come out at 316.227766 m and `r3`
    at 300 m.
    """
    x = {"n0": 0.0, "n1": 300.0, "n2": 600.0, "n3": 300.0}
    y = {"n0": 400.0, "n1": 300.0, "n2": 400.0, "n3": 0.0}
    spec = [
        ("r1", "n0", "n1", 20.0, 20.0),
        ("r2", "n1", "n2", 10.0, 20.0),
        ("r3", "n3", "n1", 20.0, 30.0),
    ]
    streets = [
        Street(name, a, b, math.hypot(x[b] - x[a], y[b] - y[a]), width, height)
        for name, a, b, width, height in spec
    ]
    return StreetNetwork(streets=streets, x=x, y=y)


def twelve_street_grid(
    *, L: float = 100.0, W: float = 20.0, H: float = 20.0
) -> tuple[StreetNetwork, list[str]]:
    """The 12-street network of Kim et al. 2022 Fig. 1, p. 7374.

    Four real junctions on a square of side `L` (`A` NW, `B` NE, `C` SW, `D` SE) and eight
    dead ends one spacing out along each stub, so all twelve segments have the same length.
    `L`, `W` and `H` are ARGUMENTS because the paper never published them: the absolute
    concentrations of Fig. 1 cannot be reproduced, only the ratios and the pattern.
    Returns the network and the street names `"1"` ... `"12"`, with `"11"` the emitter.

    Alias: `munich_idealised` (MUNICH).
    """
    coordinates = {
        "A": (0.0, L),
        "B": (L, L),
        "C": (0.0, 0.0),
        "D": (L, 0.0),
        "N1": (0.0, 2.0 * L),
        "N2": (L, 2.0 * L),
        "E3": (-L, L),
        "E5": (2.0 * L, L),
        "E8": (-L, 0.0),
        "E10": (2.0 * L, 0.0),
        "E11": (0.0, -L),
        "E12": (L, -L),
    }
    ends = [
        ("N1", "A"),
        ("N2", "B"),
        ("E3", "A"),
        ("A", "B"),
        ("B", "E5"),
        ("C", "A"),
        ("D", "B"),
        ("E8", "C"),
        ("C", "D"),
        ("D", "E10"),
        ("E11", "C"),
        ("D", "E12"),
    ]
    streets = [Street(str(i + 1), a, b, L, W, H) for i, (a, b) in enumerate(ends)]
    net = StreetNetwork(
        streets=streets,
        x={k: v[0] for k, v in coordinates.items()},
        y={k: v[1] for k, v in coordinates.items()},
    )
    return net, [s.name for s in streets]


munich_idealised = twelve_street_grid  # alias, the MUNICH name


class _ScaledSourcesTransport(TransportLayer):
    """A `TransportLayer` whose interior sources are multiplied by per-street factors.

    The factors are `Street.emission_scale`, matched to rows by street NAME (the layer's
    interior node names), and the one place they are applied: every path that consumes the
    `sources` driver (`rate`, `step`, `steady`) reads it through `_sources_interior`.
    """

    emission_scale: torch.Tensor | None = None

    def set_emission_scale(self, scales: Mapping[str, float]) -> None:
        names = [self.net.nodes[i] for i in self.interior_idx.tolist()]
        values = [float(scales[name]) for name in names]
        if all(v == 1.0 for v in values):
            self.emission_scale = None
        else:
            self.emission_scale = torch.tensor(values, dtype=_DTYPE)

    def _sources_interior(self, sources: torch.Tensor) -> torch.Tensor:
        rows = super()._sources_interior(sources)
        if self.emission_scale is None:
            return rows
        _, reduced = as_stacked(
            sources, self.net.n, self.n_species, name="sources", where="sources"
        )
        node_dim = rows.dim() - (1 if reduced else 2)
        shape = [1] * rows.dim()
        shape[node_dim] = self.n_i
        return rows * self.emission_scale.to(rows.dtype).reshape(shape)


def build_model(
    net: StreetNetwork,
    *,
    preset: str = "sirane",
    canyon_wind: str | None = None,
    roof_wind: str | None = None,
    roof_exchange: str | None = None,
    junction_routing: str | None = None,
    direction_averaging: str | None = None,
    direction_spread: str | None = None,
    stability: str | None = None,
    shape_constant: str | None = None,
    n_theta: int | None = None,
    sigma_theta: float | None = None,
    species: Sequence[str] = ("nox",),
    chemistry: Reaction | None = None,
    scheme: str = "backward_euler",
    kappa: float | None = None,
    canyon_wind_min: float | None = None,
    u_d_min: float | None = None,
    sigma_w_min: float | None = None,
    sigma_v_min: float | None = None,
    sigma_w_height: str | None = None,
    h_canopy: float | None = None,
    z0_s: float = Z0_S_DEFAULT,
    z_ref: float = 30.0,
    pblh_floor: bool = True,
    meteo: str = "uniform",
    background: str = "uniform",
    atmosphere: str = "atmosphere",
    layer_name: str = "street",
    puffs: PuffOptions | None = None,
) -> tuple[Model, State, Drivers]:
    """`(Model, initial state, driver template)` for one street network.

    The closures are preset `preset`'s (`"sirane"`, the default, or `"munich"`; see
    `noodl.apps.street_aq.closures.PRESETS`). Every closure keyword left at `None` takes the
    preset's value and any other value overrides it: `canyon_wind`, `roof_wind`,
    `roof_exchange`, `junction_routing`, `direction_averaging`, `direction_spread`,
    `stability`, `sigma_w_height`, `shape_constant`, `kappa`, the canopy height `h_canopy`
    and the floors `canyon_wind_min`, `u_d_min`, `sigma_w_min`, `sigma_v_min`.
    `StreetFlows` documents what each option computes.

    With the default `preset="sirane"`, `sigma_w` is floored at 0.30 m/s before the roof
    exchange velocity (`sigma_w_min=0.30`, SIRANE's default); pass `sigma_w_min=0.0` for no
    floor, or `preset="munich"` for MUNICH's settings, which have no turbulence floors.
    The same preset evaluates that `sigma_w` at one height for the whole network,
    `h_canopy` (20 m, SIRANE's `H_R`; `sigma_w_height="canopy_height"`); pass
    `sigma_w_height="street_height"` for each street's own height, MUNICH's choice.

    The graph: the boundary node(s) FIRST -- `atmosphere` alone with `background="uniform"`,
    or one node per street, `f"{atmosphere}:{street.name}"` in street order, with
    `background="per_street"` -- then one node per street in the network's own order --
    which makes the layer's active interior exactly the street order (checked below rather
    than assumed, because every index in this application depends on it). Then, for every
    junction, a directed `route` edge for each ordered pair of DISTINCT street ends meeting
    there; two `vent` edges per (street, end), one each way; two `exchange` edges per
    street, one each way. Every edge carries the attributes `StreetFlows` reads its indices
    from; only the atmosphere endpoint of the `vent` and `exchange` edges changes between
    the two modes.

    `pblh_floor=True` (the default) applies MUNICH's `pblh := max(H, PBLH)` guard with the
    network's tallest street, which keeps `sigma_w` positive. Pass `False` for the
    unguarded neutral form's behaviour -- and expect `exchange_velocity` to refuse the
    step if a street is taller than 1.25 times the boundary-layer height.

    `kappa=None` (the default) is the preset's von Karman constant; with any closure
    option given explicitly it is 0.41 whenever a choice written with that constant is
    selected (`canyon_wind="exponential_profile"`, `roof_exchange="aspect_ratio_scaled"` or
    `roof_wind="canopy_log_law"`) and 0.40 otherwise. An explicit float always wins.

    `meteo="uniform"` (the default) drives the whole network from one instance value per
    driver. `meteo="per_street"` gives every street its own wind and boundary layer (a
    trailing street axis on `U_ref`, `u_star`, `theta_w`, `h_abl`, `lmo`), with junction
    routing from the mean over the streets meeting there, or from an explicit
    `"<key>_junction"` driver -- see `StreetFlows` for the details.

    `background="uniform"` (the default) drives every street's `vent` and `exchange` inflow
    from the atmosphere with the same `"<layer>.x_boundary"` value. `background="per_street"`
    gives every street its own atmosphere node instead, so `"<layer>.x_boundary"` becomes
    `(n_streets,)` or `(n_streets, n_species)` in street order: this is MUNICH's rule
    (`ComputeInflowRateExtended`) that the atmosphere's contribution to a street is that
    street's OWN background, carried in by that street's own vent and exchange flows, never
    a network-wide value shared across streets.

    `puffs=PuffOptions(...)` adds the unsteady above-roof puff model
    (`noodl.apps.street_aq.puff.PuffClosure`, appended after the flow closure): it writes
    every street's `"<layer>.x_boundary"` as the caller's background plus the puffs of the
    roof and junction fluxes of the earlier steps, and carries the puffs in the state
    (the returned state and `initial_state` seed them). It needs `background="per_street"`,
    `scheme="backward_euler"`, one species and no chemistry, and refuses anything else by name.
    `None` (the default) builds the model without it.
    """
    if puffs is not None:
        wrong = [
            (background != "per_street", "background='per_street'", background),
            (scheme != "backward_euler", "scheme='backward_euler'", scheme),
            (len(tuple(species)) != 1, "one species", tuple(species)),
            (chemistry is not None, "chemistry=None", chemistry),
        ]
        for bad, needed, got in wrong:
            if bad:
                raise ValueError(
                    f"build_model: puffs= needs {needed}, got {got!r}; the puff mass "
                    f"account is written for one backward-Euler step of one species per "
                    f"street with its own background, without chemistry"
                )
    if meteo not in ("uniform", "per_street"):
        raise ValueError(f"build_model: meteo must be 'uniform' or 'per_street', got {meteo!r}")
    options = resolve(
        preset,
        dict(
            canyon_wind=canyon_wind,
            roof_wind=roof_wind,
            roof_exchange=roof_exchange,
            junction_routing=junction_routing,
            direction_averaging=direction_averaging,
            direction_spread=direction_spread,
            stability=stability,
            shape_constant=shape_constant,
            kappa=kappa,
            canyon_wind_min=canyon_wind_min,
            u_d_min=u_d_min,
            sigma_w_min=sigma_w_min,
            sigma_v_min=sigma_v_min,
            sigma_w_height=sigma_w_height,
            h_canopy=h_canopy,
        ),
        "build_model",
    )
    options.pop("chemistry")
    if background not in ("uniform", "per_street"):
        raise ValueError(
            f"build_model: background must be 'uniform' or 'per_street', got {background!r}"
        )
    per_street_bg = background == "per_street"
    names = [s.name for s in net.streets]
    atm_of = (lambda name: f"{atmosphere}:{name}") if per_street_bg else (lambda name: atmosphere)
    boundary = [atm_of(s.name) for s in net.streets] if per_street_bg else [atmosphere]
    clash = set(boundary) & set(names)
    if clash:
        raise ValueError(
            f"build_model: street name(s) {sorted(clash)} collide with the boundary node "
            f"name(s); rename the street or pass another `atmosphere`"
        )
    graph = Network(dtype=_DTYPE)
    for node in boundary:
        graph.add_node(node)
    for street in net.streets:
        graph.add_node(street.name, volume=street.length * street.width * street.height)
    junctions = net.junctions
    index = {name: j for j, name in enumerate(junctions)}
    # THE junction and slot enumeration. It is written onto the edges below and read back
    # from them by `StreetFlows`; nothing anywhere else re-derives it.
    slots: list[list[tuple[int, str]]] = [[] for _ in junctions]
    for i, street in enumerate(net.streets):
        slots[index[street.u]].append((i, "u"))
        slots[index[street.v]].append((i, "v"))
    for j, members in enumerate(slots):
        for a, (ia, _) in enumerate(members):
            for b, (ib, _) in enumerate(members):
                if a == b:
                    continue
                graph.add_edge(names[ia], names[ib], kind="route", junction=j, slot_a=a, slot_b=b)
    for j, members in enumerate(slots):
        for s, (i, end) in enumerate(members):
            atm = atm_of(names[i])
            graph.add_edge(
                names[i], atm, kind="vent", junction=j, slot=s, street=i, end=end, direction="out"
            )
            graph.add_edge(
                atm, names[i], kind="vent", junction=j, slot=s, street=i, end=end, direction="in"
            )
    for i, street in enumerate(net.streets):
        atm = atm_of(street.name)
        graph.add_edge(street.name, atm, kind="exchange", street=i, direction="out")
        graph.add_edge(atm, street.name, kind="exchange", street=i, direction="in")
    kinds = ("route", "vent", "exchange")
    interior, _inactive = active_interior(graph, kinds, boundary)
    ordered = [graph.nodes[i] for i in interior.tolist()]
    if ordered != names:
        raise ValueError(
            f"build_model: the layer's active interior came out as {ordered}, not "
            f"the street order {names}; every index in this application assumes they agree"
        )
    capacity = torch.tensor([s.length * s.width * s.height for s in net.streets], dtype=_DTYPE)
    n_species = len(tuple(species))
    layer = _ScaledSourcesTransport(
        graph,
        layer_name,
        capacity=capacity,
        flow_kind=kinds,
        boundary=boundary,
        n_species=n_species,
        scheme=scheme,
        quantity="concentration",
        unit="kg/m3",
        species_names=tuple(species),
        source_unit="kg/s",
        capacity_unit="m3",
        flow_unit="m3/s",
    )
    layer.set_emission_scale({s.name: s.emission_scale for s in net.streets})
    closure = StreetFlows(
        graph,
        layer,
        street_geometry(net),
        preset=preset,
        n_theta=n_theta,
        sigma_theta=sigma_theta,
        z0_s=z0_s,
        z_ref=z_ref,
        pblh_floor=pblh_floor,
        meteo=meteo,
        layer_name=layer_name,
        **options,
    )
    reactions = [(layer_name, chemistry)] if chemistry is not None else []
    closures = [closure]
    if puffs is not None:
        from noodl.apps.street_aq.puff import PuffClosure

        closures.append(PuffClosure(net, puffs, meteo=meteo, layer_name=layer_name))
    model = Model(graph, {layer_name: layer}, closures=closures, reactions=reactions)
    if puffs is not None:
        closures[-1].bind(model)
    n_streets = len(net.streets)
    state: State = {
        f"{layer_name}.x": torch.zeros(
            (n_streets,) if n_species == 1 else (n_streets, n_species), dtype=_DTYPE
        )
    }
    state.update(_puff_state(model))
    n_b = len(boundary)
    drivers: Drivers = {
        f"{layer_name}.x_boundary": torch.zeros(
            (n_b,) if n_species == 1 else (n_b, n_species), dtype=_DTYPE
        ),
        f"{layer_name}.sources": torch.zeros(
            (graph.n,) if n_species == 1 else (graph.n, n_species), dtype=_DTYPE
        ),
    }
    model.driver_template = _clone_drivers(drivers)
    return model, state, drivers


def initial_state(model: Model, *, values: Mapping | None = None) -> State:
    """Zero concentration everywhere, in each transport layer's own shape; then `values`
    by street and species name (see `noodl.refs.state_from`):
    `initial_state(model, values={"street": {"s1": {"nox": 1e-7}}})`."""
    state: State = {}
    for name, layer in model.transport.items():
        if layer.quantity != "concentration":
            raise ValueError(
                f"initial_state: transport layer {name!r} has quantity "
                f"{layer.quantity!r}, which the street application has no initial value "
                f"for (it knows 'concentration'); build it with build_model, or "
                f"set that layer's own state key {name + '.x'!r} yourself"
            )
        shape = (layer.n_i,) if layer.n_species == 1 else (layer.n_i, layer.n_species)
        state[f"{name}.x"] = torch.zeros(shape, dtype=_DTYPE)
    state.update(_puff_state(model))
    if values:
        state = state_from(model, values, base=state)
    return state


def _puff_state(model: Model) -> State:
    """The empty puff keys of every `PuffClosure` of `model` (none without one)."""
    from noodl.apps.street_aq.puff import PuffClosure

    state: State = {}
    for closure in model.closures:
        if isinstance(closure, PuffClosure):
            state.update(closure.initial_state())
    return state


def initial_drivers(model: Model, *, values: Mapping | None = None) -> Drivers:
    """`build_model`'s driver template (copied), then `values` by name (see
    `noodl.refs.drivers_from`), e.g. by street and species name:

        initial_drivers(model, values={"street.sources": {"s1": {"nox": 2e-3}}})

    The meteorology (`U_ref`, `theta_w`, ...) is the closures' own input and is given as
    plain tensors, as before."""
    return refs_initial_drivers(model, values=values)


def street_index(model: Model, *, layer_name: str = "street") -> dict[str, int]:
    """Street name -> its row of `"<layer>.x"`."""
    layer = model.transport[layer_name]
    return {model.net.nodes[i]: r for r, i in enumerate(layer.interior_idx.tolist())}
