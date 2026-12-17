"""Intersection classification, routing, closure, direction averaging, and the closure
that turns the wind into every prescribed edge flow.

Every rule here is MUNICH's `ComputeIntersectionFlux`
(`include/models/StreetNetworkTransport.cxx:2851-3040`), `ComputeAlpha` (`:3620-3648`) and
`ComputeWindDirectionFluctuation` (`:3562-3616`), transcribed from the MUNICH source.
Nothing loops over junctions at
call time: the junction layout is padded to the greatest degree once, at construction, and
every step below is a batched tensor operation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from noodl.apps.street_aq.canyon import (
    Z0_S_DEFAULT,
    BoundaryLayer,
    boundary_layer,
    canyon_velocity,
    exchange_velocity,
    roof_wind,
)
from noodl.apps.street_aq.closures import normalise, resolve

Tensor = torch.Tensor
TWO_PI = 2.0 * math.pi

MAX_SIGMA_THETA = math.pi / 18.0
"""MUNICH's cap on the wind-direction fluctuation, 10 degrees (`:3566`; the comment cites
Ben Salem et al. 2015, "maximum fluctuation of +/-20 deg (2 sigma_theta)")."""

MAX_N_THETA = 10

MAX_SIGMA_THETA_EXACT = math.pi / 4.0
"""The largest direction spread `direction_averaging="exact_gaussian"` accepts (exclusive). The
exact average integrates over the whole real line of directions, not around the circle:
the Gaussian mass lying more than half a turn from the mean, which that ignores, is below
`erfc(4 / sqrt 2) = 6.3e-5` at `pi/4` and below `1e-15` at 20 degrees.

Alias: `MAX_SIGMA_THETA_SIRANE` (SIRANE)."""

MAX_SIGMA_THETA_SIRANE = MAX_SIGMA_THETA_EXACT  # alias, the SIRANE name

EXACT_GAUSSIAN_WINDOW = 8.0
"""Half-width of the `direction_averaging="exact_gaussian"` window, in units of `sigma_theta`:
switch angles farther than `8 sigma_theta` from the mean direction are dropped, because
the Gaussian mass beyond them, `Phi(-8) = 6.2e-16`, is below float64 resolution.

Alias: `SIRANE_WINDOW` (SIRANE)."""

SIRANE_WINDOW = EXACT_GAUSSIAN_WINDOW  # alias, the SIRANE name

_FLOW_KINDS = ("route", "vent", "exchange")
"""The edge kinds `StreetFlows` writes its concatenated `q` in, and the order
`build_model` must build the transport layer with. Checked at construction."""

_SAFE_RECIPROCAL = 1e-300
"""The smallest magnitude `_safe_reciprocal` divides by: `1 / 1e-300` is finite, and even a
junction's worth of such terms summed stays far below the float64 maximum."""


def _safe_reciprocal(x: Tensor) -> Tensor:
    """`1 / x` with `|x| < _SAFE_RECIPROCAL` replaced by `+-_SAFE_RECIPROCAL` keeping `x`'s
    sign (`+` at an exact zero): finite forward value and finite gradient everywhere. Equal
    to `1 / x` bit for bit wherever `|x| >= _SAFE_RECIPROCAL`."""
    small = x.abs() < _SAFE_RECIPROCAL
    signed = torch.where(
        x < 0, torch.full_like(x, -_SAFE_RECIPROCAL), torch.full_like(x, _SAFE_RECIPROCAL)
    )
    return 1.0 / torch.where(small, signed, x)


def _safe_atan2(s: Tensor, c: Tensor) -> Tensor:
    """`atan2(s, c)`, with the origin `(0, 0)` -- where the forward value is already 0 but
    the gradient is `0 / 0` -- replaced by the safe input `(0, 1)`: same forward value,
    zero gradient there instead of NaN."""
    origin = (s == 0) & (c == 0)
    return torch.atan2(
        torch.where(origin, torch.zeros_like(s), s), torch.where(origin, torch.ones_like(c), c)
    )


def sigma_theta_turbulence_intensity(sigma_v: Tensor, u_ref: Tensor) -> Tensor:
    """`sigma_theta = min(sigma_v / U, 10 deg)` (SRC `:3567`; Blackadar 1997, Soulhac 2009),
    the `direction_spread="turbulence_intensity"` spread.

    NOT a free parameter: a turbulence-intensity estimate capped at 10 degrees. For the
    neutral branch `sigma_v = 1.2 u*` exactly, so `sigma_theta` is independent of the wind
    speed whenever `u*` is proportional to it -- which is why the published idealised case
    has the same sample count at 5 and at 10 m/s.

    Alias: `sigma_theta_munich` (MUNICH).
    """
    return torch.clamp(sigma_v / u_ref, max=MAX_SIGMA_THETA)


sigma_theta_munich = sigma_theta_turbulence_intensity  # alias, the MUNICH name


def n_theta_rectangle_rule(sigma_theta: Tensor) -> Tensor:
    """The sample count of the `rectangle_rule` direction average:
    `ntheta = floor(sigma_theta in DEGREES)` (MUNICH, SRC `:3568`), as a long tensor,
    clamped to `[1, 10]`. MUNICH skips the averaging entirely at 1, i.e. below two
    degrees.

    Alias: `n_theta_munich` (MUNICH).
    """
    degrees = sigma_theta * 180.0 / math.pi
    return torch.clamp(torch.floor(degrees).long(), min=1, max=MAX_N_THETA)


n_theta_munich = n_theta_rectangle_rule  # alias, the MUNICH name


def direction_offsets(
    direction_averaging: str | None = None,
    sigma_theta: Tensor | None = None,
    *,
    n_theta: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Wind-direction samples and their weights, `(offsets (..., m), weights (..., m))`.

    `direction_averaging` is the closure option of that name (`closures.OPTIONS`) and
    `sigma_theta` the spread, radians; both are required.

    `"none"`: one sample at offset 0 with weight 1 -- no direction averaging at all.

    `"rectangle_rule"`: MUNICH's scheme, reproduced including its artefacts. Uniform
    (rectangle-rule) sampling on `[-2 sigma, +2 sigma]` with both endpoints at full weight,
    `step = 4 sigma/(n-1)`, `w_k = step N(theta_k; 0, sigma)`, and the weights are NOT
    normalised: they sum to 0.974953 at `n = 10` and to 0.431928 at `n = 2` (K22 Eq. B16;
    SRC `:3562-3616`). That scales every intersection flux, and reproducing it is the whole
    point -- "fixing" it puts a uniform few-percent bias between this model and MUNICH.
    `n` is per instance, `floor(sigma_theta in degrees)`; an instance needing fewer samples
    than the widest one in the batch gets exactly zero weight in its surplus slots, which
    is the same sum MUNICH computes for it.

    `"gauss_hermite"`: an `n_theta`-point Gauss-Hermite quadrature with NORMALISED weights.
    The junction routing is piecewise constant in the sample direction, so a fixed
    quadrature mis-weights its pieces; `"exact_gaussian"` (`exact_gaussian_direction_samples`,
    which needs the junction geometry and so is not a scheme of this function) is the
    exact average. Used in no parity test.
    """
    if direction_averaging is None or sigma_theta is None:
        raise TypeError("direction_offsets: direction_averaging and sigma_theta are both required")
    scheme = normalise("direction_averaging", direction_averaging, "direction_offsets")
    if scheme == "exact_gaussian":
        raise ValueError(
            "direction_offsets: direction_averaging='exact_gaussian' needs the junction "
            "geometry; use exact_gaussian_direction_samples"
        )
    sigma_theta = torch.as_tensor(sigma_theta, dtype=torch.float64)
    if scheme == "none":
        shape = sigma_theta.shape + (1,)
        return (torch.zeros(shape, dtype=torch.float64), torch.ones(shape, dtype=torch.float64))
    if scheme == "rectangle_rule":
        counts = n_theta_rectangle_rule(sigma_theta)
        m = int(counts.max())
        if m <= 1:
            shape = sigma_theta.shape + (1,)
            return (torch.zeros(shape, dtype=torch.float64), torch.ones(shape, dtype=torch.float64))
        k = torch.arange(m, dtype=torch.float64)
        n = counts.unsqueeze(-1).to(torch.float64)
        active = (k < n) & (n > 1)
        step = torch.where(n > 1, 4.0 * sigma_theta.unsqueeze(-1) / (n - 1.0), torch.ones_like(n))
        offsets = -2.0 * sigma_theta.unsqueeze(-1) + k * step
        sigma = sigma_theta.unsqueeze(-1)
        safe_sigma = torch.where(sigma > 0, sigma, torch.ones_like(sigma))
        weights = (
            step
            * torch.exp(-0.5 * (offsets / safe_sigma) ** 2)
            / (safe_sigma * math.sqrt(2.0 * math.pi))
        )
        single = (counts <= 1).unsqueeze(-1)
        first = (k == 0).expand_as(weights).to(weights.dtype)
        offsets = torch.where(active, offsets, torch.zeros_like(offsets))
        weights = torch.where(active, weights, torch.zeros_like(weights))
        offsets = torch.where(single, torch.zeros_like(offsets), offsets)
        weights = torch.where(single, first, weights)
        return offsets, weights
    if n_theta is None or n_theta < 1:
        raise ValueError(
            f"direction_offsets: direction_averaging='gauss_hermite' needs n_theta >= 1, "
            f"got {n_theta!r}"
        )
    nodes, raw = np.polynomial.hermite_e.hermegauss(int(n_theta))
    nodes_t = torch.as_tensor(nodes, dtype=torch.float64)
    weights_t = torch.as_tensor(raw, dtype=torch.float64) / math.sqrt(2.0 * math.pi)
    offsets = sigma_theta.unsqueeze(-1) * nodes_t
    return offsets, weights_t.expand(offsets.shape).clone()


def exact_gaussian_direction_samples(
    theta: Tensor, sigma_theta: Tensor, slot_angle: Tensor, slot_active: Tensor
) -> tuple[Tensor, Tensor]:
    """The EXACT Gaussian direction average of the junction routing, as samples and
    weights `(offsets (..., n_j, m), weights (..., n_j, m))` -- SIRANE's
    `P^_ij(phi0) = int f(phi - phi0) P_ij(phi) dphi` (Soulhac et al. 2011, Atmos.
    Environ. 45:7379, Eq. 7) with `f` the normal density of standard deviation
    `sigma_theta`.

    `theta` and `sigma_theta` are the mean direction and spread per junction,
    `(..., n_j)`; `slot_angle` and `slot_active` the junction layout, `(n_j, d)`.

    With the canyon velocities held at the mean direction (as `StreetFlows` holds them),
    the routing depends on the sample direction `phi` ONLY through the in/out
    classification `cos(phi - slot_angle) < 0` -- the ordering follows from the
    classification and the fixed slot angles -- so it is piecewise constant in `phi` and
    changes only at the switch angles `slot_angle +- pi/2`. Per junction, the switch angles
    within `EXACT_GAUSSIAN_WINDOW * sigma_theta` of the mean (taken on the branch nearest it) are
    sorted into interval boundaries `[-inf, s_1, ..., s_k, +inf]`; each interval gets ONE
    sample, at its midpoint (the infinite ends clipped to `+-min(8 sigma, pi)`, so a
    junction with no switch in reach gets one sample at the mean and no sample crosses a
    switch of the next turn), weighted by its Gaussian mass
    `Phi((b - phi0)/sigma) - Phi((a - phi0)/sigma)`. The weights sum to one and the result
    is exact for the piecewise-constant integrand -- to the dropped mass beyond the window
    (`EXACT_GAUSSIAN_WINDOW`) and beyond half a turn (`MAX_SIGMA_THETA_EXACT`) -- and
    differentiable in `sigma_theta` and `theta` through the weights; the sample directions
    themselves carry no gradient (they feed only the classification).

    Junctions with fewer switches in reach than the busiest one are padded with
    zero-weight samples, so every junction and instance shares one sample axis. A spread
    of zero gives the single sample at the mean. Raises `ValueError` for a spread that is
    negative, not finite, or at least `MAX_SIGMA_THETA_EXACT`.

    Alias: `sirane_direction_samples` (SIRANE).
    """
    theta = torch.as_tensor(theta, dtype=torch.float64)
    sigma = torch.as_tensor(sigma_theta, dtype=torch.float64)
    with torch.no_grad():
        bad = ~((sigma >= 0) & (sigma < MAX_SIGMA_THETA_EXACT))
        if bool(bad.any()):
            raise ValueError(
                f"exact_gaussian_direction_samples: direction_averaging='exact_gaussian' "
                f"needs "
                f"0 <= sigma_theta < pi/4 (the average runs over the real line of "
                f"directions, not around the circle), got {int(bad.sum())} value(s) "
                f"outside it, e.g. {float(sigma[bad].flatten()[0])!r}"
            )
        switch = torch.cat([slot_angle + 0.5 * math.pi, slot_angle - 0.5 * math.pi], -1)
        active = torch.cat([slot_active, slot_active], -1)  # (n_j, 2d)
        # Offset of every switch from the mean, on the branch nearest it: [-pi, pi).
        rel = torch.remainder(switch - theta.unsqueeze(-1) + math.pi, TWO_PI) - math.pi
        window = EXACT_GAUSSIAN_WINDOW * sigma.unsqueeze(-1)
        kept = active & (rel.abs() < window)
        rel, order = torch.sort(torch.where(kept, rel, torch.full_like(rel, math.inf)), dim=-1)
        kept = torch.gather(kept.expand(order.shape), -1, order)
        m = int(kept.sum(-1).max())
        rel, kept = rel[..., :m], kept[..., :m]
        rel = torch.where(kept, rel, torch.zeros_like(rel))
        # Samples are placed within +-min(8 sigma, pi): the routing is 2 pi-periodic and
        # the switches were reduced to [-pi, pi), so past +-pi an end interval's midpoint
        # could cross a WRAPPED switch (s + 2 pi) and give its whole mass the wrong in/out
        # pattern. Inside (-pi, pi) every switch in reach is among the kept ones.
        limit = torch.clamp(window, max=math.pi)
        clipped = torch.where(kept, rel, limit.expand(rel.shape))
        edges = torch.cat([-limit, clipped, limit], -1)
        offsets = 0.5 * (edges[..., 1:] + edges[..., :-1])  # (..., n_j, m+1)
    # `rel` is `s - theta + 2 pi k` with `k` fixed: its value from above, its derivative
    # `-1` in `theta`, so the weights carry the gradient in the mean direction. Padded
    # entries hold a finite 0 and a safe spread, so their unselected branch of the
    # `where` has a finite gradient (never `0 * inf`).
    shift = (theta.detach() - theta).unsqueeze(-1)
    safe = torch.where(sigma > 0, sigma, torch.ones_like(sigma)).unsqueeze(-1)
    z = torch.where(kept, (rel + shift) / safe, torch.full_like(rel, math.inf))
    cdf = torch.special.ndtr(z)
    zeros = torch.zeros(*cdf.shape[:-1], 1, dtype=torch.float64)
    cdf = torch.cat([zeros, cdf, zeros + 1.0], -1)
    weights = cdf[..., 1:] - cdf[..., :-1]
    return offsets, weights


sirane_direction_samples = exact_gaussian_direction_samples  # alias, the SIRANE name


def node_closure(flux: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """MUNICH's roof closure at an intersection, before any routing (SRC `:2980-3014`).

    `flux` is the signed volume flux per slot, `(..., d)`, positive INTO the junction and
    exactly zero on padding. With `P0 = sum(inflow) - sum(outflow)`:

    * `P0 > 0` (the node exports): `alpha0 = P0/sum(inflow)`; every INFLOW gives
      `alpha0 P_in` to the atmosphere and keeps `(1 - alpha0) P_in` for the streets.
    * `P0 < 0` (the node imports): `alpha0 = |P0|/sum(outflow)`; every OUTFLOW receives
      `alpha0 P_out` from the atmosphere and takes `(1 - alpha0) P_out` from the streets.

    The correction lands on ONE side only, never on both -- that asymmetry is MUNICH's, and
    it is what makes a degree-one junction (a dead end) a one-way exchange with the
    background rather than a wall. Returns
    `(p_in, p_out, to_atmosphere, from_atmosphere)`, all `(..., d)` and all `>= 0`.
    """
    p_in = torch.clamp(flux, min=0.0)
    p_out = torch.clamp(-flux, min=0.0)
    sum_in = p_in.sum(-1, keepdim=True)
    sum_out = p_out.sum(-1, keepdim=True)
    imbalance = sum_in - sum_out
    exports = imbalance > 0
    imports = imbalance < 0
    safe_in = torch.where(sum_in > 0, sum_in, torch.ones_like(sum_in))
    safe_out = torch.where(sum_out > 0, sum_out, torch.ones_like(sum_out))
    alpha_export = torch.where(
        exports & (sum_in > 0), imbalance / safe_in, torch.zeros_like(sum_in)
    )
    alpha_import = torch.where(
        imports & (sum_out > 0), -imbalance / safe_out, torch.zeros_like(sum_out)
    )
    to_atmosphere = alpha_export * p_in
    from_atmosphere = alpha_import * p_out
    return p_in - to_atmosphere, p_out - from_atmosphere, to_atmosphere, from_atmosphere


def routing_matrix(
    flux_in: Tensor,
    flux_out: Tensor,
    *,
    junction_routing: str | None = None,
) -> Tensor:
    """The street-to-street flux matrix `F[..., p, r]` from ORDERED, closed marginals.

    `junction_routing` (required) is the closure option of that name (`closures.OPTIONS`).

    `"perfect_mixing"`: `F = P_in outer (P_out / sum P_out)`.

    `"non_crossing_streamlines"`: the fill without crossing streamlines (Soulhac et al.
    2011). MUNICH's `ComputeAlpha` (`:3620-3648`)
    walks the inflows counter-clockwise and fills the outflows clockwise with
    `min(remaining_in, remaining_out)`. That greedy sweep IS the north-west-corner rule on
    the two ordered marginals, so it is written here in closed form -- with `A` and `B` the
    two cumulative sums,

        F[p, r] = max(0, min(A_p, B_r) - max(A_{p-1}, B_{r-1}))

    -- which is exact, batched, and piecewise linear in the marginals, so the gradient runs
    through the fluxes while the combinatorics live entirely in the ORDERING. Checked
    against a worked example traced through MUNICH's own code: inflows
    `[10, 4]` against outflows `[6, 8]` give `[[6, 4], [0, 4]]`, where perfect mixing would
    give `[[4.286, 5.714], [1.714, 2.286]]`.
    """
    if junction_routing is None:
        raise TypeError("routing_matrix: the keyword junction_routing is required")
    model = normalise("junction_routing", junction_routing, "routing_matrix")
    if model == "perfect_mixing":
        total = flux_out.sum(-1, keepdim=True)
        safe = torch.where(total > 0, total, torch.ones_like(total))
        share = torch.where(total > 0, flux_out / safe, torch.zeros_like(flux_out))
        return flux_in.unsqueeze(-1) * share.unsqueeze(-2)
    a = torch.cumsum(flux_in, dim=-1)
    b = torch.cumsum(flux_out, dim=-1)
    a_prev = a - flux_in
    b_prev = b - flux_out
    upper = torch.minimum(a.unsqueeze(-1), b.unsqueeze(-2))
    lower = torch.maximum(a_prev.unsqueeze(-1), b_prev.unsqueeze(-2))
    return torch.clamp(upper - lower, min=0.0)


def order_slots(angle: Tensor, active: Tensor, *, descending: bool) -> Tensor:
    """The slot order MUNICH walks, `(..., d)`, with inactive slots pushed to the end.

    Inflows are taken in DECREASING angle (counter-clockwise) and outflows in INCREASING
    angle (clockwise) -- SRC `:2907-2972`. Both lists are then rotated by one position when
    the leading gap exceeds pi, which is MUNICH's `while` loop: the cyclic gaps of a set of
    angles sum to 2 pi, so AT MOST ONE of them can exceed pi and a single rotation always
    settles it. Where the INACTIVE slots land does not matter -- their flux is zero, and a
    zero does not move a cumulative sum, so `routing_matrix` gives them zero rows and
    columns wherever they sit.
    """
    filler = -1e30 if descending else 1e30
    big = torch.where(active, angle, torch.full_like(angle, filler))
    order = torch.argsort(big, dim=-1, descending=descending)
    ordered_angle = torch.gather(angle, -1, order)
    ordered_active = torch.gather(active, -1, order)
    count = ordered_active.sum(-1, keepdim=True)
    d = angle.shape[-1]
    index = torch.arange(d, device=angle.device).expand_as(order)
    two_or_more = count >= 2
    if descending:
        second = torch.gather(ordered_angle, -1, torch.clamp(torch.ones_like(count), max=d - 1))
        gap = ordered_angle[..., :1] - second
        shifted = torch.where(index < count, (index + 1) % torch.clamp(count, min=1), index)
    else:
        last = torch.gather(ordered_angle, -1, torch.clamp(count - 1, min=0))
        prev = torch.gather(ordered_angle, -1, torch.clamp(count - 2, min=0))
        gap = last - prev
        shifted = torch.where(index < count, (index - 1) % torch.clamp(count, min=1), index)
    rotate = (gap > math.pi) & two_or_more
    return torch.gather(order, -1, torch.where(rotate, shifted, index))


@dataclass(frozen=True)
class StreetGeometry:
    """Everything `StreetFlows` needs about the streets, as plain tensors: `length`, `width`,
    `height` and building roughness `z0_b` (m), and `azimuth` (rad, counter-clockwise from
    east, pointing `u -> v`).

    Kept here rather than in `network.py` so that `routing` never imports `network`:
    `network` builds one of these from its `StreetNetwork` and hands it over.
    """

    names: list[str]
    u: list[str]
    v: list[str]
    length: Tensor
    width: Tensor
    height: Tensor
    z0_b: Tensor
    azimuth: Tensor


class StreetFlows:
    """The closure that turns the wind drivers into every prescribed edge flow.

    Writes `"<layer>.q"` (the concatenated `route`, `vent` and `exchange` flows, all
    non-negative, in the layer's own `flow_kinds` order) and `"<layer>.u_canyon"` (the
    SIGNED along-canyon velocity per street, for reporting). Reads `"U_ref"`, `"theta_w"`,
    `"h_abl"` and, when given, `"lmo"`, each shaped `(...,)`.

    The closure options (`noodl.apps.street_aq.closures.OPTIONS`) default to preset
    `preset` (`"sirane"` or `"munich"`, `closures.PRESETS`); any option given explicitly
    overrides the preset's value.

    `"u_star"`, when present, is the friction velocity itself and replaces the log law
    `u* = kappa U_ref / ln((z_ref - d)/z0)` (MUNICH takes it as an input on its
    `With_local_data` path). `U_ref` is then needed only for the turbulence-intensity
    spread `sigma_theta = sigma_v / U_ref` (`direction_spread="turbulence_intensity"`).

    `"lmo"`, the Obukhov length, selects the `stability="monin_obukhov"` branch; without
    it the turbulence is the neutral form, bit for bit `stability="neutral"`.

    `direction_spread="driver"`: the spread is the `"sigma_theta"` driver (radians) when
    present -- one value per instance, `(...,)`, or, under `meteo="per_street"`, one per
    junction, `(..., n_junctions)`, so a spread that varies hour by hour needs no rebuilt
    model -- else the constructor's `sigma_theta`, else zero. A zero spread routes at the
    mean direction, bit for bit `direction_averaging="none"`.
    `direction_spread="turbulence_intensity"`: `sigma_theta = min(sigma_v / U_ref, 10 deg)`
    from the junction meteorology; a `"sigma_theta"` driver is refused and the
    constructor's value ignored. `direction_averaging="none"` uses no spread at all.

    The routing is piecewise constant in the sample direction (the in/out classification
    and the ordering switch discretely), so under `"gauss_hermite"`, whose quadrature nodes
    merely move with the spread, `q` carries no gradient with respect to `sigma_theta`.
    `"exact_gaussian"` is the EXACT Gaussian average over those pieces
    (`exact_gaussian_direction_samples`: one sample per interval between switch angles, weighted
    by its Gaussian mass), and carries the gradient in `sigma_theta` and in the mean
    direction through the weights; it needs `0 <= sigma_theta < pi/4`.
    `"rectangle_rule"` samples `[-2 sigma, 2 sigma]` uniformly with UNNORMALISED weights
    (`direction_offsets`).

    `sigma_w_min` and `sigma_v_min` (m/s) are floors on the turbulence: `sigma_w` before
    the roof exchange velocity, `sigma_v` before the turbulence-intensity spread.
    `canyon_wind_min` and `u_d_min` floor the canyon wind and the exchange velocity.

    `sigma_w_height` is where the exchange's `sigma_w` is evaluated.
    `"canopy_height"` (the `sirane` preset) is one height above ground for the whole
    network, `h_canopy` (m, default 20 m): SIRANE's `u_d` is "only defined by the external
    flow condition" (Soulhac et al. 2011, Sec. 4.2.2, Eq. 5), with `sigma_w` "at roof
    level", which SIRANE v2.1 takes to be its canopy height `H_R`, not a street's own
    height. `"street_height"` (the `munich` preset, MUNICH's `ComputeSigmaW`) uses each
    street's own `H`.

    `meteo="per_street"` gives every one of those drivers a trailing STREET axis,
    `(..., n_streets)`: each street's canyon wind and roof exchange come from its own
    values. Junction routing then uses per-junction values `(..., n_junctions)`, in
    `StreetNetwork.junctions` order, read from `"<name>_junction"` drivers when given
    (MUNICH's `WindDirectionInter`, `WindSpeedInter`, `USTInter`, `PBLHInter`,
    `LMOInter`) and otherwise the mean over the streets meeting there -- circular for the
    direction, through the reciprocal for the Obukhov length (`junction_values`).

    Order of operations, which is MUNICH's (`ComputeIntersectionFlux`):
    the canyon velocities are computed ONCE from the MEAN wind direction and are NOT
    recomputed for the perturbed directions; only the in/out classification and the angular
    ordering change from sample to sample, and the weighted sum is taken over the resulting
    flux matrix. Reproducing that is what makes the direction averaging comparable with
    MUNICH at all.

    `kappa=None` (the default) is the preset's von Karman constant (0.40 for `"sirane"`,
    0.41 for `"munich"`). When any closure option is given explicitly it is instead 0.41
    whenever a choice written with that constant is selected
    (`canyon_wind="exponential_profile"`, `roof_exchange="aspect_ratio_scaled"` or
    `roof_wind="canopy_log_law"`) and 0.40 otherwise (`closures.infer_kappa`). An explicit
    float always wins.
    """

    def __init__(
        self,
        net,
        layer,
        geometry: StreetGeometry,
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
        layer_name: str = "street",
    ) -> None:
        if meteo not in ("uniform", "per_street"):
            raise ValueError(f"StreetFlows: meteo must be 'uniform' or 'per_street', got {meteo!r}")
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
            "StreetFlows",
        )
        options.pop("chemistry")
        if (
            options["direction_averaging"] == "exact_gaussian"
            and sigma_theta is not None
            and not 0.0 <= float(sigma_theta) < MAX_SIGMA_THETA_EXACT
        ):
            raise ValueError(
                f"StreetFlows: direction_averaging='exact_gaussian' needs "
                f"0 <= sigma_theta < pi/4 (the average runs over the real line of "
                f"directions, not around the circle), got sigma_theta={sigma_theta!r}"
            )
        for key in ("canyon_wind_min", "u_d_min", "sigma_w_min", "sigma_v_min"):
            if not (math.isfinite(options[key]) and options[key] >= 0.0):
                raise ValueError(
                    f"StreetFlows: {key} must be finite and >= 0, got {options[key]!r}"
                )
        if not (math.isfinite(options["h_canopy"]) and options["h_canopy"] > 0.0):
            raise ValueError(
                f"StreetFlows: h_canopy must be finite and > 0, got {options['h_canopy']!r}"
            )
        # `q` is written as one concatenated block, so the layer's own `flow_kinds` order
        # IS the slot layout this closure assumes; a layer built with the kinds in any
        # other order would take the route flows for vent flows with no error anywhere.
        # `layer=None` stays legal: the routing tests drive `_flows` without a Model.
        if layer is not None:
            kinds = tuple(layer.flow_kinds)
            if kinds != _FLOW_KINDS:
                raise ValueError(
                    f"StreetFlows: transport layer {getattr(layer, 'name', layer)!r} has "
                    f"flow_kinds {kinds}, and this closure writes its 'q' in the order "
                    f"{_FLOW_KINDS}; the two must agree exactly"
                )
        self.net = net
        self.layer = layer
        self.geometry = geometry
        self.preset = preset
        self.options = options
        self.canyon_wind = options["canyon_wind"]
        self.roof_wind = options["roof_wind"]
        self.roof_exchange = options["roof_exchange"]
        self.junction_routing = options["junction_routing"]
        self.direction_averaging = options["direction_averaging"]
        self.direction_spread = options["direction_spread"]
        self.stability = options["stability"]
        self.sigma_w_height = options["sigma_w_height"]
        self.h_canopy = options["h_canopy"]
        self.shape_constant = options["shape_constant"]
        self.n_theta = n_theta
        self.sigma_theta = sigma_theta
        self.kappa = options["kappa"]
        self.canyon_wind_min = options["canyon_wind_min"]
        self.u_d_min = options["u_d_min"]
        self.sigma_w_min = options["sigma_w_min"]
        self.sigma_v_min = options["sigma_v_min"]
        self.z0_s = float(z0_s)
        self.z_ref = float(z_ref)
        self.pblh_floor = bool(pblh_floor)
        self.meteo = meteo
        self.layer_name = layer_name
        self.outputs = (f"{layer_name}.q", f"{layer_name}.u_canyon")
        self.output_units = {f"{layer_name}.q": "m3/s", f"{layer_name}.u_canyon": "m/s"}
        self.h_mean = geometry.height.mean()
        # The canopy log-law origin, `d = 2 h_mean / 3` and `z0 = h_mean / 10` (as in
        # `boundary_layer`), for the `u_star` path, which needs no log law and so no
        # z_ref guard.
        self._d = 2.0 * self.h_mean / 3.0
        self._z0 = self.h_mean / 10.0
        self.w_mean = geometry.width.mean()
        self.h_max = float(geometry.height.max())
        self._geom_cache: tuple | None = None
        self._read_edges(net)

    def _read_edges(self, net) -> None:
        """The WHOLE slot layout and every index tensor, from the edges' own attributes.

        There is exactly one junction enumeration in this application and it lives in
        `build_model`, which writes it onto the edges. Nothing here re-derives it:
        two enumerations by different rules (`u + v` over all streets against `(u, v)` per
        street) would put the flows on the wrong edges and move the answer by 34 % with no
        error anywhere.
        """
        edges = net.edges
        vent_rows: list[tuple[int, int, int, int]] = []
        vent_flat: list[int] = []
        vent_is_out: list[bool] = []
        for col in net.edge_index("vent").tolist():
            a, b, key = edges[col]
            data = net.graph.edges[a, b, key]
            junction, slot = int(data["junction"]), int(data["slot"])
            sign = 1 if data["end"] == "u" else -1
            vent_rows.append((junction, slot, int(data["street"]), sign))
            vent_is_out.append(data["direction"] == "out")
        n_j = max(row[0] for row in vent_rows) + 1
        d = max(row[1] for row in vent_rows) + 1
        self.n_junctions, self.d_max = n_j, d
        slot_street = torch.zeros(n_j, d, dtype=torch.long)
        slot_sign = torch.zeros(n_j, d, dtype=torch.long)
        slot_active = torch.zeros(n_j, d, dtype=torch.bool)
        for junction, slot, street, sign in vent_rows:
            slot_street[junction, slot] = street
            slot_sign[junction, slot] = sign
            slot_active[junction, slot] = True
        # The angle points AWAY from the junction -- the street's own azimuth at its `u`
        # end and the reverse at its `v` end. That is the angle MUNICH's in/out test
        # compares against the wind (`ComputeIntersection`, `:1885-1895`).
        turn = torch.where(
            slot_sign > 0,
            torch.zeros(n_j, d, dtype=torch.float64),
            torch.full((n_j, d), math.pi, dtype=torch.float64),
        )
        angle = torch.remainder(self.geometry.azimuth[slot_street] + turn, TWO_PI)
        self.slot_street = slot_street
        self.slot_active = slot_active
        self.slot_angle = torch.where(slot_active, angle, torch.zeros_like(angle))
        # MUNICH sorts the in- and outflow lists on its OWN street angle, the compass
        # bearing (clockwise from north, [0, 2 pi); `ComputeStreetAngle`, `:3088-3178`),
        # and its one-gap rotation (`:2919-2930`, `:2955-2970`) only repairs a list whose
        # wrap-around gap sits at the end it checks. The circular order -- and with three
        # or more streets on one side of the wind, the routing -- therefore depends on
        # WHERE the linear sort cuts the circle: north for MUNICH. Sorting the
        # counter-clockwise-from-east `slot_angle` cuts at east instead and gives a
        # different (and non-circular) order whenever such a list straddles east.
        bearing = torch.remainder(0.5 * math.pi - angle, TWO_PI)
        self.slot_bearing = torch.where(slot_active, bearing, torch.zeros_like(bearing))
        for junction, slot, _street, _sign in vent_rows:
            vent_flat.append(junction * d + slot)
        self.vent_flat = torch.tensor(vent_flat, dtype=torch.long)
        self.vent_is_out = torch.tensor(vent_is_out, dtype=torch.bool)
        route_flat: list[int] = []
        for col in net.edge_index("route").tolist():
            a, b, key = edges[col]
            data = net.graph.edges[a, b, key]
            route_flat.append(
                int(data["junction"]) * d * d + int(data["slot_a"]) * d + int(data["slot_b"])
            )
        self.route_flat = torch.tensor(route_flat, dtype=torch.long)
        exchange_street: list[int] = []
        for col in net.edge_index("exchange").tolist():
            a, b, key = edges[col]
            exchange_street.append(int(net.graph.edges[a, b, key]["street"]))
        self.exchange_street = torch.tensor(exchange_street, dtype=torch.long)

    # ---------------------------------------------------------------- the drivers

    def _driver(self, drivers, key: str, *, required: bool = True) -> Tensor | None:
        value = drivers.get(key)
        if value is None:
            if required:
                raise KeyError(
                    f"StreetFlows: the driver {key!r} is missing; it is needed here "
                    f"(canyon_wind={self.canyon_wind!r}, "
                    f"direction_averaging={self.direction_averaging!r}, "
                    f"direction_spread={self.direction_spread!r}, meteo={self.meteo!r})"
                )
            return None
        return torch.as_tensor(value, dtype=torch.float64)

    def _on_streets(self, value: Tensor | None, key: str) -> Tensor | None:
        """A driver as a per-street tensor `(..., n_streets)`: an instance value gains a
        trailing street axis (`meteo="uniform"`), a per-street one is checked."""
        if value is None:
            return None
        n = len(self.geometry.names)
        if self.meteo == "uniform":
            return value.unsqueeze(-1)
        if value.dim() == 0 or value.shape[-1] != n:
            raise ValueError(
                f"StreetFlows: meteo='per_street' needs {key!r} with a trailing street "
                f"axis of length {n}, got shape {tuple(value.shape)}"
            )
        return value

    def _boundary_layer(
        self, u_ref: Tensor | None, u_star: Tensor | None, h_abl: Tensor
    ) -> BoundaryLayer:
        """The boundary layer at whatever shape its inputs have: from `u_star` when the
        driver gives it, else from the log law on `U_ref`.

        Only the log-law path checks that `z_ref` clears the canopy (`boundary_layer`'s
        guard): with `u_star` driven, `z_ref` sets no friction velocity, so a reference
        height inside the canopy (a SIRANE case's 10 m meteo mast over 14 m buildings) is
        no error there."""
        floor = self.h_max if self.pblh_floor else None
        if u_star is None:
            if u_ref is None:
                raise KeyError(
                    "StreetFlows: neither 'U_ref' nor 'u_star' is among the drivers; one "
                    "of them sets the friction velocity"
                )
            return boundary_layer(
                self.h_mean, u_ref, h_abl, z_ref=self.z_ref, kappa=self.kappa, pblh_floor=floor
            )
        if floor is not None:
            h_abl = torch.maximum(h_abl, torch.as_tensor(floor, dtype=torch.float64))
        return BoundaryLayer(
            u_star=u_star,
            h_abl=h_abl,
            z_ref=torch.as_tensor(self.z_ref, dtype=torch.float64),
            d=self._d,
            z0=self._z0,
            kappa=self.kappa,
        )

    def _stability(self, lmo: Tensor | None) -> str:
        """The turbulence form in force: `self.stability`, or `"neutral"` without `lmo`."""
        return "neutral" if lmo is None else self.stability

    def sigma_w_z(self) -> Tensor:
        """The height (m above ground) at which each street's exchange `sigma_w` is
        evaluated, `(n_streets,)`: `h_canopy` everywhere under
        `sigma_w_height="canopy_height"`, the street's own height under
        `"street_height"`."""
        if self.sigma_w_height == "canopy_height":
            return torch.full_like(self.geometry.height, self.h_canopy)
        return self.geometry.height

    def invalidate(self) -> None:
        """Clear cached static geometry factors (call after raw `.data` edits on geometry
        tensors, which bypass PyTorch's `_version` counter)."""
        self._geom_cache = None

    def _static_velocity_factors(self) -> tuple[Tensor | None, Tensor] | None:
        """Cached `(k_roof, k_canyon)` geometry multipliers for `velocities` when street
        geometry is non-differentiable: both `roof_wind` and unfloored `canyon_velocity` are
        strictly linear in `u_star` / `u_h * cos(phi)`, so solving the Bessel shape equation
        once per static geometry avoids repeating `solve_monotone` on every time step.

        Reassigning `self.geometry` (e.g. via `dataclasses.replace`) and tracked in-place
        edits on `width`, `height` or `z0_b` invalidate the cache automatically; raw `.data`
        edits do not bump `_version` and require calling `invalidate()`. Note that `h_mean`,
        `w_mean` and `h_max` are frozen at construction time."""
        g = self.geometry
        if g.width.requires_grad or g.height.requires_grad or g.z0_b.requires_grad:
            return None
        key = (
            g.width._version,
            g.height._version,
            g.z0_b._version,
            self.z0_s,
            self.canyon_wind,
            self.roof_wind,
            self.shape_constant,
            self.kappa,
        )
        if self._geom_cache is not None:
            cached_tensors, cached_key, cached_factors = self._geom_cache
            if (
                cached_tensors[0] is g.width
                and cached_tensors[1] is g.height
                and cached_tensors[2] is g.z0_b
                and cached_key == key
            ):
                return cached_factors
        with torch.no_grad():
            ones = torch.ones_like(g.width, dtype=torch.float64)
            zeros = torch.zeros_like(g.width, dtype=torch.float64)
            if self.canyon_wind == "bessel_profile":
                if self.roof_wind == "canopy_log_law":
                    k_roof = roof_wind(
                        ones,
                        g.height,
                        g.width,
                        roof_wind="canopy_log_law",
                        kappa=self.kappa,
                        h_mean=self.h_mean,
                        w_mean=self.w_mean,
                    )
                    k_canyon = canyon_velocity(
                        g.width,
                        g.height,
                        zeros,
                        canyon_wind="bessel_profile",
                        u_h=ones,
                        z0_b=g.z0_b,
                        kappa=self.kappa,
                        canyon_wind_min=0.0,
                        shape_constant=self.shape_constant,
                    )
                    factors = (k_roof, k_canyon)
                else:
                    k_canyon = canyon_velocity(
                        g.width,
                        g.height,
                        zeros,
                        canyon_wind="bessel_profile",
                        u_star=ones,
                        z0_b=g.z0_b,
                        kappa=self.kappa,
                        canyon_wind_min=0.0,
                        shape_constant=self.shape_constant,
                    )
                    factors = (None, k_canyon)
            else:
                k_roof = roof_wind(
                    ones,
                    g.height,
                    g.width,
                    roof_wind=self.roof_wind,
                    z0_s=self.z0_s,
                    kappa=self.kappa,
                    h_mean=self.h_mean,
                    w_mean=self.w_mean,
                    shape_constant=self.shape_constant,
                )
                k_canyon = canyon_velocity(
                    g.width,
                    g.height,
                    zeros,
                    u_h=ones,
                    canyon_wind="exponential_profile",
                    z0_s=self.z0_s,
                    canyon_wind_min=0.0,
                )
                factors = (k_roof, k_canyon)
        self._geom_cache = ((g.width, g.height, g.z0_b), key, factors)
        return factors

    def velocities(self, drivers) -> tuple[BoundaryLayer, Tensor, Tensor]:
        """`(per-street boundary layer, signed canyon velocity per street, exchange
        velocity)`, every tensor `(..., n_streets)`."""
        g = self.geometry
        u_ref = self._on_streets(self._driver(drivers, "U_ref", required=False), "U_ref")
        u_star = self._on_streets(self._driver(drivers, "u_star", required=False), "u_star")
        theta_w = self._on_streets(self._driver(drivers, "theta_w"), "theta_w")
        h_abl = self._on_streets(self._driver(drivers, "h_abl"), "h_abl")
        lmo = self._on_streets(self._driver(drivers, "lmo", required=False), "lmo")
        bl_s = self._boundary_layer(u_ref, u_star, h_abl)
        phi = theta_w - g.azimuth
        cached = self._static_velocity_factors()
        if cached is not None:
            k_roof, k_canyon = cached
            forcing = bl_s.u_star if k_roof is None else bl_s.u_star * k_roof
            signed = forcing * torch.cos(phi) * k_canyon
            if self.canyon_wind_min <= 0.0:
                u_street = signed
            else:
                sign = torch.where(signed >= 0, torch.ones_like(signed), -torch.ones_like(signed))
                u_street = sign * torch.clamp(signed.abs(), min=float(self.canyon_wind_min))
        elif self.canyon_wind == "bessel_profile":
            # The Bessel profile builds its own roof wind from u* -- the same one
            # `roof_wind="bessel_canyon_mean"` averages -- unless the roof wind is another
            # closure's, which it then starts from (MUNICH's Sirane street wind on its
            # Macdonald roof wind).
            roof = {"u_star": bl_s.u_star}
            if self.roof_wind == "canopy_log_law":
                roof = {
                    "u_h": roof_wind(
                        bl_s.u_star,
                        g.height,
                        g.width,
                        roof_wind="canopy_log_law",
                        kappa=self.kappa,
                        h_mean=self.h_mean,
                        w_mean=self.w_mean,
                    )
                }
            u_street = canyon_velocity(
                g.width,
                g.height,
                phi,
                canyon_wind="bessel_profile",
                **roof,
                z0_b=g.z0_b,
                kappa=self.kappa,
                canyon_wind_min=self.canyon_wind_min,
                shape_constant=self.shape_constant,
            )
        else:
            u_h = roof_wind(
                bl_s.u_star,
                g.height,
                g.width,
                roof_wind=self.roof_wind,
                z0_s=self.z0_s,
                kappa=self.kappa,
                h_mean=self.h_mean,
                w_mean=self.w_mean,
                shape_constant=self.shape_constant,
            )
            u_street = canyon_velocity(
                g.width,
                g.height,
                phi,
                u_h=u_h,
                canyon_wind="exponential_profile",
                z0_s=self.z0_s,
                canyon_wind_min=self.canyon_wind_min,
            )
        sigma_w = bl_s.sigma_w(self.sigma_w_z(), lmo=lmo, stability=self._stability(lmo))
        u_d = exchange_velocity(
            sigma_w,
            g.height,
            g.width,
            roof_exchange=self.roof_exchange,
            u_d_min=self.u_d_min,
            sigma_w_min=self.sigma_w_min,
        )
        return bl_s, u_street, u_d

    def junction_mean(self, values: Tensor) -> Tensor:
        """Per-street values `(..., n_streets)` -> the arithmetic mean over the streets
        meeting at each junction, `(..., n_junctions)` in `StreetNetwork.junctions` order:
        the street-to-junction reduction `junction_values` uses for every key but the
        direction and the Obukhov length."""
        return self._street_mean(values, "arithmetic")

    def _street_mean(self, values: Tensor, how: str) -> Tensor:
        """Per-street `(..., n_streets)` -> per-junction `(..., n_junctions)`, the mean over
        the streets meeting at each junction.

        Padded (inactive) slots index street 0, so every non-linear step masks them BEFORE
        it is applied (a `* active` afterwards would turn a non-finite street-0 value into
        `inf * 0 = NaN`). The three singular points -- `1/L` at `L = 0`, `1/mean(1/L)` where
        the reciprocals cancel, and `atan2` at the origin (exactly opposing directions) --
        go through safe inputs selected by `torch.where`, so neither the forward value nor
        the gradient is ever NaN; the forward value moves only where it would otherwise be
        infinite (to a finite magnitude of at least `1 / _SAFE_RECIPROCAL`, the same side of
        every stability threshold) or undefined."""
        per_slot = values[..., self.slot_street]  # (..., n_j, d)
        active = self.slot_active.to(values.dtype)
        count = active.sum(-1)
        if how == "circular":
            s = (torch.sin(per_slot) * active).sum(-1)
            c = (torch.cos(per_slot) * active).sum(-1)
            return torch.remainder(_safe_atan2(s, c), TWO_PI)
        if how == "reciprocal":
            reciprocal = torch.where(
                self.slot_active, _safe_reciprocal(per_slot), torch.zeros_like(per_slot)
            )
            return _safe_reciprocal(reciprocal.sum(-1) / count)
        return (per_slot * active).sum(-1) / count

    def junction_values(self, drivers) -> dict[str, Tensor | None]:
        """The meteorology each junction routes with, `(..., n_junctions)` per key:
        `theta_w`, `U_ref`, `u_star`, `h_abl`, `lmo` (`None` where not available).

        `meteo="uniform"`: the instance values, the same at every junction.
        `meteo="per_street"`: the `"<key>_junction"` driver when given, else the mean over
        the streets meeting at the junction (circular for `theta_w`, through `1/L` for
        `lmo`); `u_star` falls back to the streets' friction velocities, whether driven or
        from the log law."""
        n_j = self.n_junctions
        how = {"theta_w": "circular", "lmo": "reciprocal"}
        out: dict[str, Tensor | None] = {}
        for key in ("theta_w", "U_ref", "u_star", "h_abl", "lmo"):
            value = self._driver(drivers, key, required=False)
            if value is None:
                out[key] = None
                continue
            if self.meteo == "uniform":
                out[key] = value.unsqueeze(-1).expand(*value.shape, n_j)
                continue
            given = self._driver(drivers, f"{key}_junction", required=False)
            if given is not None:
                if given.dim() == 0 or given.shape[-1] != n_j:
                    raise ValueError(
                        f"StreetFlows: {key + '_junction'!r} needs a trailing junction "
                        f"axis of length {n_j}, got shape {tuple(given.shape)}"
                    )
                out[key] = given
            else:
                out[key] = self._street_mean(
                    self._on_streets(value, key), how.get(key, "arithmetic")
                )
        if self.meteo == "per_street":
            for key in ("theta_w", "U_ref", "u_star", "h_abl", "lmo"):
                if out[key] is None:
                    given = self._driver(drivers, f"{key}_junction", required=False)
                    if given is not None:
                        out[key] = given
        if out["u_star"] is None and self._spread_from_turbulence():
            if self.meteo == "uniform":
                if out["U_ref"] is None:
                    raise KeyError("StreetFlows: 'U_ref' is missing")
                out["u_star"] = self._boundary_layer(out["U_ref"], None, out["h_abl"]).u_star
            else:
                bl_s, _, _ = self.velocities(drivers)
                out["u_star"] = self._street_mean(bl_s.u_star, "arithmetic")
        return out

    def _spread_from_turbulence(self) -> bool:
        """Whether the routing needs the turbulence-intensity spread (and so `u*` and
        `U_ref` at every junction)."""
        return (
            self.direction_spread == "turbulence_intensity" and self.direction_averaging != "none"
        )

    def _samples(self, drivers) -> tuple[Tensor, Tensor, Tensor]:
        """`(junction direction (..., n_j), offsets (..., n_j, m), weights (..., n_j, m))`."""
        driven = self._driver(drivers, "sigma_theta", required=False)
        if driven is not None and self.direction_spread == "turbulence_intensity":
            raise ValueError(
                "StreetFlows: the driver 'sigma_theta' is not used with "
                "direction_spread='turbulence_intensity', which computes its own spread "
                "sigma_theta = min(sigma_v / U_ref, 10 deg); drop it, or use "
                "direction_spread='driver'"
            )
        j = self.junction_values(drivers)
        theta_j = j["theta_w"]
        if theta_j is None:
            raise KeyError("StreetFlows: the driver 'theta_w' is missing")
        if self._spread_from_turbulence():
            if j["U_ref"] is None:
                raise KeyError(
                    "StreetFlows: direction_spread='turbulence_intensity' needs the driver "
                    "'U_ref' (or 'U_ref_junction'): the spread is "
                    "sigma_theta = sigma_v / U_ref, even when 'u_star' is given"
                )
            h_abl_j = j["h_abl"]
            if self.pblh_floor:
                h_abl_j = torch.maximum(h_abl_j, torch.as_tensor(self.h_max, dtype=torch.float64))
            bl_j = BoundaryLayer(
                u_star=j["u_star"],
                h_abl=h_abl_j,
                z_ref=torch.as_tensor(self.z_ref, dtype=torch.float64),
                d=torch.zeros((), dtype=torch.float64),
                z0=torch.ones((), dtype=torch.float64),
                kappa=self.kappa,
            )
            sigma_v = bl_j.sigma_v(lmo=j["lmo"], stability=self._stability(j["lmo"]))
            if self.sigma_v_min > 0.0:
                sigma_v = torch.clamp(sigma_v, min=self.sigma_v_min)
            sigma = sigma_theta_turbulence_intensity(sigma_v, j["U_ref"])
        elif driven is not None:
            if self.meteo == "uniform":
                batch = tuple(theta_j.shape[:-1])
                if driven.dim() != 0 and tuple(driven.shape) != batch:
                    raise ValueError(
                        f"StreetFlows: meteo='uniform' needs 'sigma_theta' with one value "
                        f"per instance, shape {batch} (or a scalar), got shape "
                        f"{tuple(driven.shape)}; a per-junction spread needs "
                        f"meteo='per_street'"
                    )
                sigma = driven.unsqueeze(-1).expand_as(theta_j)
            elif driven.dim() == 0 or driven.shape[-1] != self.n_junctions:
                raise ValueError(
                    f"StreetFlows: meteo='per_street' needs 'sigma_theta' with a trailing "
                    f"junction axis of length {self.n_junctions}, got shape "
                    f"{tuple(driven.shape)}"
                )
            else:
                sigma = driven
        elif self.sigma_theta is not None and self.direction_spread == "driver":
            sigma = torch.full_like(theta_j, float(self.sigma_theta))
        else:
            # No spread anywhere: one sample at the mean direction, exactly as `"none"`.
            offsets, weights = direction_offsets("none", torch.zeros_like(theta_j))
            return theta_j, offsets, weights
        if self.direction_averaging == "exact_gaussian":
            offsets, weights = exact_gaussian_direction_samples(
                theta_j, sigma, self.slot_angle, self.slot_active
            )
        else:
            offsets, weights = direction_offsets(
                self.direction_averaging, sigma, n_theta=self.n_theta
            )
        return theta_j, offsets, weights

    @property
    def input_specs(self) -> dict[str, dict]:
        """The meteorology this closure reads, declared for `model.refs.inputs` and
        `Model.check`: one value per instance, or under `meteo="per_street"` one per street
        (street order) with optional per-junction overrides (junction order)."""
        streets = list(self.geometry.names)
        junctions: list[str] = []
        for u, v in zip(self.geometry.u, self.geometry.v, strict=True):
            for node in (u, v):
                if node not in junctions:
                    junctions.append(node)
        over = streets if self.meteo == "per_street" else None
        needs = (
            "required unless u_star is given, and always for "
            "direction_spread='turbulence_intensity'"
            if self._spread_from_turbulence()
            else "required unless u_star is given"
        )
        specs = {
            "U_ref": dict(
                description=f"wind speed at z_ref = {self.z_ref:g} m ({needs})",
                unit="m/s",
                over=over,
                required=False,
            ),
            "theta_w": dict(
                description="wind direction the wind blows TOWARD, counter-clockwise from east",
                unit="rad",
                over=over,
            ),
            "h_abl": dict(description="atmospheric boundary-layer depth", unit="m", over=over),
            "u_star": dict(
                description="friction velocity, replacing the log law from U_ref",
                unit="m/s",
                over=over,
                required=False,
            ),
            "lmo": dict(
                description="Obukhov length (stability='monin_obukhov'; neutral without it)",
                unit="m",
                over=over,
                required=False,
            ),
        }
        if self.meteo == "per_street":
            for key in ("theta_w", "U_ref", "u_star", "h_abl", "lmo"):
                specs[f"{key}_junction"] = dict(
                    description=f"{key} at each junction, overriding the mean of the "
                    f"streets meeting there",
                    unit=specs[key]["unit"],
                    over=junctions,
                    required=False,
                )
        if not self._spread_from_turbulence():
            specs["sigma_theta"] = dict(
                description="wind-direction spread (direction_spread='driver')",
                unit="rad",
                over=junctions if self.meteo == "per_street" else None,
                required=False,
            )
        return specs

    def __call__(self, state, drivers) -> dict[str, Tensor]:
        g = self.geometry
        _bl, u_street, u_d = self.velocities(drivers)
        theta_j, offsets, weights = self._samples(drivers)
        # Samples first, junctions second: (..., m, n_j).
        theta_k = (theta_j.unsqueeze(-1) + offsets).transpose(-1, -2)
        weights = weights.transpose(-1, -2)
        d, n_j = self.d_max, self.n_junctions
        with torch.no_grad():
            # `cos(theta - street angle) < 0` is MUNICH's `pi/2 < dangle < 3 pi/2` test
            # (`:2871-2882`), with the STRICT inequality that makes a street exactly
            # perpendicular to the wind an OUTFLOW.
            d_angle = theta_k[..., None] - self.slot_angle  # (..., m, n_j, d)
            is_in = (torch.cos(d_angle) < 0) & self.slot_active
            is_out = (~is_in) & self.slot_active
            # MUNICH's walk: inflows by DECREASING bearing, outflows by INCREASING
            # bearing (`:2907-2972`), on the bearing so the circle is cut where
            # MUNICH cuts it (see `_read_edges`).
            order_in = order_slots(self.slot_bearing.expand(is_in.shape), is_in, descending=True)
            order_out = order_slots(
                self.slot_bearing.expand(is_out.shape), is_out, descending=False
            )
        magnitude = (u_street * g.width * g.height).abs()
        mag = (magnitude[..., self.slot_street] * self.slot_active).unsqueeze(-3)
        flux = torch.where(is_in, mag, -mag)
        p_in, p_out, to_atm, from_atm = node_closure(flux)
        p_in_ord = torch.gather(p_in.expand(order_in.shape), -1, order_in)
        p_out_ord = torch.gather(p_out.expand(order_out.shape), -1, order_out)
        f_ord = routing_matrix(p_in_ord, p_out_ord, junction_routing=self.junction_routing)
        flat_idx = order_in.unsqueeze(-1) * d + order_out.unsqueeze(-2)
        flat_idx = flat_idx.expand(f_ord.shape).reshape(*f_ord.shape[:-2], d * d)
        f_slot = torch.zeros(*f_ord.shape[:-2], d * d, dtype=f_ord.dtype)
        f_slot = f_slot.scatter_add(-1, flat_idx, f_ord.reshape(*f_ord.shape[:-2], d * d))
        w = weights[..., None]  # (..., m, n_j, 1)
        f_slot = (f_slot * w).sum(-3).reshape(*f_slot.shape[:-3], n_j * d * d)
        to_atm = (to_atm * w).sum(-3).reshape(*to_atm.shape[:-3], n_j * d)
        from_atm = (from_atm * w).sum(-3).reshape(*from_atm.shape[:-3], n_j * d)
        q_route = f_slot.index_select(-1, self.route_flat)
        q_vent = torch.where(
            self.vent_is_out,
            to_atm.index_select(-1, self.vent_flat),
            from_atm.index_select(-1, self.vent_flat),
        )
        q_exchange = (u_d * g.width * g.length).index_select(-1, self.exchange_street)
        q = torch.cat([q_route, q_vent, q_exchange], dim=-1)
        if bool((q < 0).any()):
            bad = int((q < 0).sum())
            raise ValueError(
                f"StreetFlows: {bad} prescribed flows came out negative (minimum "
                f"{float(q.min())}); every route, vent and exchange flow carries its "
                f"direction in the topology, so all of them must be non-negative"
            )
        return {f"{self.layer_name}.q": q, f"{self.layer_name}.u_canyon": u_street}
