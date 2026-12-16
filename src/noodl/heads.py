"""Heads: the additive potential terms (stack, wind, drag) written once per solve.

A head is a term added to an edge's potential difference: the buoyancy of a warm column of
air, the wind pressure on an opening, the drag a flow exerts on the air around it. It is a
function of the drivers only, never of the potential, so the Newton Jacobian stays exact and
symmetric, which is what the SPD certificate and the conjugate-gradient path rely on. Anything
a head needs that depends on the state, such as zone densities for a stack term, is computed
by a `Model` closure before the solve and written into the drivers (CONTAM does the same:
densities from barometric pressure and temperature before the iteration, TN 1887r1 section
3.18, eq. 8-9). `EdgeHeads` is a `Model` closure that adds up the head terms
of one potential layer and writes the total as the driver `"<layer>.edge_head"`, one value per
edge in the layer's edge order. The layer adds it to every edge's potential difference once,
so a buoyancy head is a driver, like wind speed, and it can carry a gradient to whatever
parameter its closure reads.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

import torch

from noodl._broadcast import broadcast_shapes

Tensor = torch.Tensor


@runtime_checkable
class HeadTerm(Protocol):
    """One additive head on the edges of one kind, computed from the drivers only.

    `kind` names the edge kind (one law of the layer); calling the term with the drivers
    returns one value per edge of that kind, `(..., b_kind)`, in the potential's unit. An
    optional `inputs` tuple lists the driver keys it reads. A term that holds tensors needs its
    own `to(device=None, dtype=None)` method for `Model.to` to move them (the terms defined here
    are moved without one).
    """

    kind: str

    def __call__(self, drivers: Mapping[str, Tensor]) -> Tensor: ...


def _check_term_signature(term, *, where: str) -> None:
    """Raise `TypeError` unless `term` is callable as `term(drivers)`.

    A loud guard against the older `(phi, drivers)` form, which would otherwise fail deep
    inside the closure with an unattributed `TypeError`.
    """
    try:
        sig = inspect.signature(term.__call__)
    except (TypeError, ValueError):  # builtins without a signature: nothing to check
        return
    positional = [
        p.name
        for p in sig.parameters.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) != 1:
        raise TypeError(
            f"{where}: head term {type(term).__name__} (kind {getattr(term, 'kind', '?')!r}) "
            f"must be callable as term(drivers) -- a head is a function of the drivers "
            f"mapping only; got parameters {positional}. A term that used to take "
            f"(phi, drivers) must drop phi."
        )


def _declared_inputs(term) -> tuple[str, ...] | None:
    """The driver keys `term` declares in its `inputs`, or None when it declares none."""
    try:
        return tuple(term.inputs)
    except AttributeError:
        return None


class EdgeHeads:
    """Adds up head terms (stack, wind, drag, a head read from a driver) on the edges of one
    potential layer and writes the total, in the layer's edge order, as the driver
    `"<layer>.edge_head"`; the layer adds it to every edge's potential difference.

    Terms are added in the order given, each into the columns of its own kind; an edge with
    no term gets exactly zero. A term is refused at construction if its kind is not one of
    the layer's kinds or if the law of that kind is dynamic (a capacitance or an inductance
    carries no head). The closure keeps the layer's name, kind slices and edge count, not the
    layer itself.
    """

    def __init__(self, layer, terms: Sequence[HeadTerm]) -> None:
        self.layer_name = layer.name
        self.slices = dict(layer._kind_slices)
        self.width = len(layer.cols)
        dynamic = {el.kind for el in layer._laws if el.dynamic}
        self.terms = list(terms)
        if not self.terms:
            raise ValueError(f"EdgeHeads for layer {self.layer_name!r}: no head terms were given")
        for term in self.terms:
            _check_term_signature(term, where=f"EdgeHeads for layer {self.layer_name!r}")
            if term.kind not in self.slices:
                raise ValueError(
                    f"head term kind {term.kind!r} is not one of this layer's law kinds "
                    f"{sorted(self.slices)} (layer {self.layer_name!r})"
                )
            if term.kind in dynamic:
                raise ValueError(
                    f"EdgeHeads for layer {self.layer_name!r}: kind {term.kind!r} has a "
                    f"dynamic law, which may not carry a head (its step-start values are "
                    f"the potential differences without one)"
                )
        self.outputs: tuple[str, ...] = (f"{self.layer_name}.edge_head",)
        keys = [_declared_inputs(t) for t in self.terms]
        self.inputs: tuple[str, ...] | None = (
            None
            if any(k is None for k in keys)
            else tuple(sorted({key for k in keys for key in k}))
        )

    def head(self, drivers: Mapping[str, Tensor]) -> Tensor:
        """The total head on every edge of the layer, `(..., b_layer)`: zeros, plus each
        term in its kind's columns. Refuses a term that returns the wrong width."""
        total = None
        for term in self.terms:
            start, end = self.slices[term.kind]
            value = term(drivers)
            if value.ndim > 0 and value.shape[-1] != end - start:
                raise ValueError(
                    f"head term kind {term.kind!r} returned width {value.shape[-1]} but "
                    f"the layer's {term.kind!r} block has {end - start} edges "
                    f"(layer {self.layer_name!r})"
                )
            if total is None:
                batch = value.shape[:-1] if value.ndim > 0 else ()
                total = value.new_zeros(batch + (self.width,))
            else:
                batch = broadcast_shapes(total.shape[:-1], value.shape[:-1])
                if batch != total.shape[:-1]:
                    total = total.expand(batch + (self.width,))
            block = total[..., start:end] + value
            total = torch.cat([total[..., :start], block, total[..., end:]], dim=-1)
        return total

    def __call__(self, state, drivers) -> dict[str, Tensor]:
        return {self.outputs[0]: self.head(drivers)}


class DriverHead:
    """A head read from a driver: the pre-computed, already batched value `drivers[key]`,
    one value per edge of `kind`."""

    def __init__(self, kind: str, key: str) -> None:
        self.kind = kind
        self.key = key

    @property
    def inputs(self) -> tuple[str, ...]:
        """The driver keys this term reads."""
        return (self.key,)

    def __call__(self, drivers: Mapping[str, Tensor]) -> Tensor:
        try:
            return drivers[self.key]
        except KeyError as exc:
            raise KeyError(f"driver {self.key!r} not found") from exc


class Stack:
    """Hydrostatic stack term (CONTAM TN 1887r1 eq. 17 with eq. 64-65 at the path elevation).

    For edge e from node i to node j at elevation z_path, with node reference heights z_ref
    and densities rho (a full-node driver, `drivers[rho_key]`, shape (..., n)):

        value_e = g * ( rho_i (z_ref_i - z_path_e) - rho_j (z_ref_j - z_path_e) )

    so that dp_e = phi_i - phi_j + value_e is the pressure difference AT the opening.
    Geometry is read once at construction and is not differentiable; rho is.
    """

    def __init__(
        self, kind: str, *, src, tgt, z_path, z_ref, rho_key: str = "rho", g: float = 9.80665
    ) -> None:
        self.kind = kind
        self.src = (
            src.to(torch.long)
            if isinstance(src, Tensor)
            else torch.as_tensor(src, dtype=torch.long)
        )
        device = self.src.device
        self.tgt = (
            tgt.to(torch.long)
            if isinstance(tgt, Tensor)
            else torch.as_tensor(tgt, dtype=torch.long, device=device)
        )
        self.z_path = (
            z_path if isinstance(z_path, Tensor) else torch.as_tensor(z_path, device=device)
        )
        self.z_ref = z_ref if isinstance(z_ref, Tensor) else torch.as_tensor(z_ref, device=device)
        if self.z_path.shape != self.src.shape:
            raise ValueError(
                f"Stack (kind {kind!r}): z_path has shape {tuple(self.z_path.shape)}, "
                f"expected {tuple(self.src.shape)} (one value per edge of the kind)"
            )
        self.rho_key = rho_key
        self.g = float(g)

    @classmethod
    def from_network(
        cls,
        net,
        kind: str,
        *,
        z_path: str = "z_path",
        z_ref: str = "z_ref",
        rho_key: str = "rho",
        g: float = 9.80665,
    ) -> Stack:
        """Build from the network: `z_path` is the edge attribute holding each opening's height
        (m) and `z_ref` the node attribute holding each node's reference height (m, 0 where
        absent); densities are read at run time from `drivers[rho_key]` (kg/m3, full node
        order).
        """
        src, tgt = net.endpoints(kind)
        return cls(
            kind,
            src=src,
            tgt=tgt,
            z_path=net.edge_attr(z_path, kind),
            z_ref=net.node_attr(z_ref, default=0.0),
            rho_key=rho_key,
            g=g,
        )

    def __call__(self, drivers: Mapping[str, torch.Tensor]) -> torch.Tensor:
        try:
            rho = drivers[self.rho_key]
        except KeyError as exc:
            raise KeyError(
                f"Stack head (kind {self.kind!r}): driver {self.rho_key!r} not found"
            ) from exc
        z_path = self.z_path.to(rho.dtype)
        z_ref = self.z_ref.to(rho.dtype)
        head_src = rho[..., self.src] * (z_ref[self.src] - z_path)
        head_tgt = rho[..., self.tgt] * (z_ref[self.tgt] - z_path)
        return self.g * (head_src - head_tgt)

    @property
    def inputs(self) -> tuple[str, ...]:
        """The driver keys this term reads."""
        return (self.rho_key,)


class DuctStack:
    """Hydrostatic term of a duct segment between two junctions: the air column at the
    density of the junctions' MEAN TEMPERATURE (as ContamX computes it), which at one
    pressure is the harmonic mean of the two node densities:

        value_e = g * rho_e * (z_src - z_tgt),   rho_e = 2 / (1 / rho_src + 1 / rho_tgt)

    so that dp_e = phi_src - phi_tgt + value_e, each potential being its junction's static
    pressure at its own reference height. `Stack` instead takes each side's own density up
    to an opening's height; for junctions at one temperature the two agree.
    """

    def __init__(
        self, kind: str, *, src, tgt, z_ref, rho_key: str = "rho", g: float = 9.80665
    ) -> None:
        self.kind = kind
        self.src = (
            src.to(torch.long)
            if isinstance(src, Tensor)
            else torch.as_tensor(src, dtype=torch.long)
        )
        device = self.src.device
        self.tgt = (
            tgt.to(torch.long)
            if isinstance(tgt, Tensor)
            else torch.as_tensor(tgt, dtype=torch.long, device=device)
        )
        self.z_ref = z_ref if isinstance(z_ref, Tensor) else torch.as_tensor(z_ref, device=device)
        if self.src.shape != self.tgt.shape:
            raise ValueError(
                f"DuctStack (kind {kind!r}): src has shape {tuple(self.src.shape)} but tgt "
                f"has shape {tuple(self.tgt.shape)}; both carry one node position per edge"
            )
        self.rho_key = rho_key
        self.g = float(g)

    @classmethod
    def from_network(
        cls, net, kind: str, *, z_ref: str = "z_ref", rho_key: str = "rho", g: float = 9.80665
    ) -> DuctStack:
        """Build from the network: node attribute `z_ref` (m, 0 where absent) is each
        junction's height; densities are read at run time from `drivers[rho_key]`."""
        src, tgt = net.endpoints(kind)
        return cls(
            kind, src=src, tgt=tgt, z_ref=net.node_attr(z_ref, default=0.0), rho_key=rho_key, g=g
        )

    def __call__(self, drivers: Mapping[str, torch.Tensor]) -> torch.Tensor:
        try:
            rho = drivers[self.rho_key]
        except KeyError as exc:
            raise KeyError(
                f"DuctStack head (kind {self.kind!r}): driver {self.rho_key!r} not found"
            ) from exc
        z = self.z_ref.to(rho.dtype)
        mean = 2.0 / (1.0 / rho[..., self.src] + 1.0 / rho[..., self.tgt])
        return self.g * mean * (z[self.src] - z[self.tgt])

    @property
    def inputs(self) -> tuple[str, ...]:
        """The driver keys this term reads."""
        return (self.rho_key,)


class WindProfile:
    """CONTAM wind pressure profile: Cp versus relative wind angle, periodic in the angle.

    `angles_deg` starts at 0, is strictly increasing and stays below 360; a trailing 360 row
    (as CONTAM writes) is accepted if its Cp equals the first. `curve` is CONTAM's curve fit:
    `"linear"` connects the points by straight lines, `"spline"` is the periodic cubic
    spline through them (equal slope and curvature at 0 and 360 degrees), which is what
    ContamX evaluates for a spline profile (measured against ContamX 3.4.1.7). Differentiable
    in theta (away from the knots, for `"linear"`), which is what a calibration of wind
    direction needs.
    """

    def __init__(self, angles_deg, cp, *, curve: str = "linear") -> None:
        if curve not in ("linear", "spline"):
            raise ValueError(f"WindProfile: curve must be 'linear' or 'spline', got {curve!r}")
        self.curve = curve
        ang = torch.as_tensor([float(a) for a in angles_deg], dtype=torch.float64)
        val = torch.as_tensor([float(c) for c in cp], dtype=torch.float64)
        if ang.numel() != val.numel() or ang.numel() < 1:
            raise ValueError("WindProfile: angles and cp must have the same nonzero length")
        if ang.numel() >= 2 and ang[-1].item() == 360.0:
            if abs(val[-1].item() - val[0].item()) > 1e-12:
                raise ValueError(
                    "WindProfile: the closing 360 row must repeat the Cp at 0 "
                    f"({val[0].item()} != {val[-1].item()})"
                )
            ang, val = ang[:-1], val[:-1]
        if ang[0].item() != 0.0:
            raise ValueError("WindProfile: angles must start at 0 degrees")
        if ang.numel() > 1 and not bool((ang[1:] > ang[:-1]).all()):
            raise ValueError("WindProfile: angles must be strictly increasing")
        if bool((ang >= 360.0).any()):
            raise ValueError("WindProfile: angles must be below 360 (the table is periodic)")
        self.angles = torch.cat([ang, ang.new_tensor([360.0])])
        self.cp = torch.cat([val, val[:1]])
        # Second derivatives at the knots (periodic: the last repeats the first).
        self.curvature = (
            _periodic_spline_curvature(self.angles, self.cp) if curve == "spline" else None
        )

    def __call__(self, theta_deg: torch.Tensor) -> torch.Tensor:
        t = (
            torch.remainder(theta_deg, 360.0)
            if isinstance(theta_deg, torch.Tensor)
            else torch.remainder(torch.as_tensor(theta_deg, device=self.angles.device), 360.0)
        )
        ang = self.angles.to(dtype=t.dtype, device=t.device)
        cp = self.cp.to(dtype=t.dtype, device=t.device)
        idx = (torch.searchsorted(ang, t.detach().contiguous(), right=True) - 1).clamp(
            0, ang.numel() - 2
        )
        a0, a1 = ang[idx], ang[idx + 1]
        c0, c1 = cp[idx], cp[idx + 1]
        if self.curvature is None:
            return c0 + (c1 - c0) * (t - a0) / (a1 - a0)
        m = self.curvature.to(dtype=t.dtype, device=t.device)
        m0, m1, h = m[idx], m[idx + 1], a1 - a0
        left, right = a1 - t, t - a0
        return (
            (m0 * left**3 + m1 * right**3) / (6.0 * h)
            + (c0 / h - m0 * h / 6.0) * left
            + (c1 / h - m1 * h / 6.0) * right
        )


def _periodic_spline_curvature(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Second derivatives at the knots `x` (`x[-1]` closes the period, `y[-1] == y[0]`) of the
    periodic cubic spline through `(x, y)`: the cyclic system
    h[i-1] M[i-1] + 2 (h[i-1] + h[i]) M[i] + h[i] M[i+1] = 6 (d[i] - d[i-1]), d the secant
    slopes, indices modulo the n distinct knots. Returned with the closing knot (n + 1)."""
    n = x.numel() - 1
    h = x[1:] - x[:-1]
    d = (y[1:] - y[:-1]) / h
    A = torch.zeros(n, n, dtype=x.dtype, device=x.device)
    for i in range(n):
        A[i, (i - 1) % n] += h[i - 1]
        A[i, i] += 2.0 * (h[i - 1] + h[i])
        A[i, (i + 1) % n] += h[i]
    m = torch.linalg.solve(A, 6.0 * (d - torch.roll(d, 1)))
    return torch.cat([m, m[:1]])


class Wind:
    """Wind pressure on envelope paths (CONTAM TN 1887r1 section 3.15). Drivers: `rho_amb` in
    kg/m3, `V_met` in m/s and `theta_w` in the unit the `azimuth` edge attribute uses
    (degrees for networks read from CONTAM):

        value_e = sign_e * envelope_e * 0.5 * rho_amb * V_met^2 * Ch_e * Cp_e(theta_w - az_e)

    sign_e is +1 when the edge's source is the ambient node and -1 when its target is, so the
    wind pressure always acts from the ambient side. Cp comes from a `WindProfile` (per-edge
    1-based `profile` index into `profiles`) or, for edges with no profile, the constant edge
    attribute `Cp`. Drivers `rho_amb`, `V_met`, `theta_w` are one value per batch instance.
    """

    def __init__(
        self,
        kind: str,
        *,
        sign,
        envelope,
        azimuth,
        ch,
        cp_const,
        profile_index,
        profiles=(),
        rho_key: str = "rho_amb",
        speed_key: str = "V_met",
        direction_key: str = "theta_w",
    ) -> None:
        self.kind = kind
        self.sign = sign if isinstance(sign, Tensor) else torch.as_tensor(sign)
        device = self.sign.device
        self.envelope = (
            envelope if isinstance(envelope, Tensor) else torch.as_tensor(envelope, device=device)
        )
        self.azimuth = (
            azimuth if isinstance(azimuth, Tensor) else torch.as_tensor(azimuth, device=device)
        )
        self.ch = ch if isinstance(ch, Tensor) else torch.as_tensor(ch, device=device)
        self.cp_const = (
            cp_const if isinstance(cp_const, Tensor) else torch.as_tensor(cp_const, device=device)
        )
        self.profile_index = (
            profile_index.to(torch.long)
            if isinstance(profile_index, Tensor)
            else torch.as_tensor(profile_index, dtype=torch.long, device=device)
        )
        self.profiles = list(profiles)
        b = self.sign.shape
        named = (
            ("envelope", self.envelope),
            ("azimuth", self.azimuth),
            ("ch", self.ch),
            ("cp_const", self.cp_const),
            ("profile_index", self.profile_index),
        )
        for name, t in named:
            if t.shape != b:
                raise ValueError(
                    f"Wind (kind {kind!r}): {name} has shape {tuple(t.shape)}, expected {tuple(b)}"
                )
        if self.profile_index.numel() and int(self.profile_index.max()) > len(self.profiles):
            raise ValueError(
                f"Wind (kind {kind!r}): an edge references profile "
                f"{int(self.profile_index.max())} but only {len(self.profiles)} were given"
            )
        # The valid range is 0 (the constant Cp, no profile) to len(self.profiles); a NEGATIVE
        # index matches no `profile_index == i` in `__call__`, where `i` runs from 1, so it
        # would silently fall through to `cp_const` instead of being refused.
        if self.profile_index.numel() and int(self.profile_index.min()) < 0:
            bad = int(self.profile_index.min())
            where = (self.profile_index == bad).nonzero().flatten().tolist()
            raise ValueError(
                f"Wind (kind {kind!r}): edges {where} reference profile {bad}; a profile "
                f"index must be 0 (the constant Cp) or 1..{len(self.profiles)}"
            )
        self.rho_key, self.speed_key, self.direction_key = rho_key, speed_key, direction_key

    @classmethod
    def from_network(
        cls,
        net,
        kind: str,
        *,
        ambient,
        profiles: Sequence[WindProfile] | Mapping[int, WindProfile] = (),
        profile: WindProfile | None = None,
        azimuth: str = "azimuth",
        cp: str = "Cp",
        ch: str = "Ch",
        ch_default: float = 1.0,
        profile_attr: str = "profile",
        rho_key: str = "rho_amb",
        speed_key: str = "V_met",
        direction_key: str = "theta_w",
    ) -> Wind:
        """Build from edge attributes.

        `profiles` is either a plain sequence -- numbered 1..N by position -- or a
        `Mapping[int, WindProfile]` keyed by CONTAM's own profile NUMBER. The
        CONTAM reader (`apps.building_physics.prj`) stores the file's profile number verbatim in
        each edge's `profile` attribute, and the two forms agree only when a project numbers its
        profiles contiguously from 1; a project numbering them, say, 2 and 5 needs the mapping form
        to resolve correctly. Numbers are remapped to dense positions once, here, so the hot path
        (`__call__`) stays a plain index lookup. `profile=` is shorthand: one profile for
        every envelope edge that carries no `profile` attribute at all. `profile = 0` is the
        only value that means "no profile, use the constant `Cp` attribute" -- it is a
        configured, non-silent choice, not a fallback. Every OTHER value an edge's `profile`
        attribute names must resolve in `profiles`, including when `profiles` is empty
        entirely: raises `KeyError` naming the edge and the number. A caller
        who sets `profile=k` on edges and forgets to pass `profiles` must get a loud error,
        not a silently vanishing wind pressure from the constant `Cp` attribute defaulting
        to zero.
        """
        amb = net.node_index(ambient)  # KeyError names the node
        src, tgt = net.endpoints(kind)
        is_src, is_tgt = src == amb, tgt == amb
        one = torch.ones(src.shape, dtype=net.dtype, device=net.device)
        envelope = (is_src | is_tgt).to(net.dtype)
        sign = torch.where(is_src, one, -one)

        numbers: dict[int, WindProfile] = (
            dict(profiles)
            if isinstance(profiles, Mapping)
            else {i + 1: p for i, p in enumerate(profiles)}
        )
        default_number = 0
        if profile is not None:
            default_number = max(numbers, default=0) + 1
            numbers[default_number] = profile

        raw = net.edge_attr(profile_attr, kind, default=float(default_number))
        position = {number: i + 1 for i, number in enumerate(sorted(numbers))}
        profiles_list = [numbers[number] for number in sorted(numbers)]

        cols = net.edge_index(kind).tolist()
        edges = net.edges
        profile_index = []
        for col, value in zip(cols, raw.tolist(), strict=True):
            number = round(value)
            if number == 0:
                profile_index.append(0)
            elif number in position:
                profile_index.append(position[number])
            else:
                raise KeyError(
                    f"Wind.from_network (kind {kind!r}): edge {edges[col]} references "
                    f"profile number {number}, which is not in profiles"
                )

        return cls(
            kind,
            sign=sign,
            envelope=envelope,
            azimuth=net.edge_attr(azimuth, kind, default=0.0),
            ch=net.edge_attr(ch, kind, default=ch_default),
            cp_const=net.edge_attr(cp, kind, default=0.0),
            profile_index=torch.tensor(profile_index, dtype=torch.long, device=net.device),
            profiles=profiles_list,
            rho_key=rho_key,
            speed_key=speed_key,
            direction_key=direction_key,
        )

    def _driver(self, drivers, key):
        try:
            v = drivers[key]
            return v if isinstance(v, torch.Tensor) else torch.as_tensor(v, device=self.sign.device)
        except KeyError as exc:
            raise KeyError(f"Wind head (kind {self.kind!r}): driver {key!r} not found") from exc

    def __call__(self, drivers: Mapping[str, torch.Tensor]) -> torch.Tensor:
        rho = self._driver(drivers, self.rho_key)[..., None]
        V = self._driver(drivers, self.speed_key)[..., None]
        dtype = V.dtype
        Cp = self.cp_const.to(dtype)
        if self.profiles:
            theta = self._driver(drivers, self.direction_key)[..., None]
            rel = theta - self.azimuth.to(dtype)
            for i, prof in enumerate(self.profiles, start=1):
                Cp = torch.where(self.profile_index == i, prof(rel), Cp)
        return (
            self.sign.to(dtype)
            * self.envelope.to(dtype)
            * 0.5
            * rho
            * V**2
            * self.ch.to(dtype)
            * Cp
        )

    @property
    def inputs(self) -> tuple[str, ...]:
        """The driver keys this term reads (the direction only with a Cp profile)."""
        keys = [self.rho_key, self.speed_key]
        if self.profiles:
            keys.append(self.direction_key)
        return tuple(keys)
