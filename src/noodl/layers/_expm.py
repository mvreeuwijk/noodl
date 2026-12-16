"""Scaled Taylor matrix-exponential action for `noodl.layers.transport`."""

from __future__ import annotations

import bisect
import functools
import math
from collections.abc import Sequence
from typing import NamedTuple

import torch

from noodl.operators.advection import AdvectionOperator

_TAYLOR_M_MAX = 55


class ExpmResult(NamedTuple):
    x: torch.Tensor
    integral: torch.Tensor | None   # int_0^dt x(tau) dtau, when requested
    substeps: int
    terms: int
    matvecs: int


def _taylor_remainder(theta: float, m: int) -> float:
    """sum_{k > m} theta^k / k!: the operator-norm error of the degree-m Taylor polynomial of
    exp(A) for any ||A|| <= theta. A forward bound, valid for every matrix of that norm."""
    if theta <= 0.0:
        return 0.0
    term = math.exp((m + 1) * math.log(theta) - math.lgamma(m + 2))
    total, k = 0.0, m + 1
    while term > 1e-300 and k < m + 2000:
        total += term
        k += 1
        term *= theta / k
    return total


def _forced_remainder(theta: float, m: int) -> float:
    """The largest of the four Taylor tails a degree-m step with FORCING leaves behind, all
    in units of their own leading term, for any ||hA|| <= theta:

        R_x   = sum_{k>m} theta^k / k!            e^{hA} x0 itself (`_taylor_remainder`)
        R_phi = sum_{k>m} theta^(k-1) / k!        the forcing polynomial sum_j h^j/j! A^(j-1) b0
        D_x   = sum_{k>m} k theta^(k-1) / k!      d/dA of the x0 polynomial  (= R_x at m-1)
        D_phi = sum_{k>m} (k-1) theta^(k-2) / k!  d/dA of the forcing polynomial

    Bounding R_x alone is not enough. The forcing polynomial is one power of A
    short of the exponential's, so its tail is one power of theta LARGER than R_x, and its
    A-derivative another power larger still: at theta -> 0, D_phi(theta, 1) -> 1/2, which
    is the failure case of an R_x-only bound -- one term keeps the forced VALUE exact at r = 0 and
    drops every coefficient sensitivity of the forcing. Bounding D_phi (which dominates the other
    three for theta <= m/(m+1) < 1, the crossover with D_x, and is dominated by D_x -- not R_x --
    near theta_max, e.g. at theta=14, m=5: D_x = 1.200e6 > R_x = 1.196e6) makes autograd
    through the polynomial an approximation of the exponential's derivative to the same
    tolerance as the value. `m = 1` is never admissible with forcing; `theta = 0` needs
    `m = 2`. The `m < 2` branch below is a SENTINEL, not itself "the largest of the four
    tails": `math.inf` for theta > 0 exists only to pin the forced table's m = 1 entry at
    0.0 during `_theta_table`'s bisection, since none of the four tails is even defined at
    m = 1 in a way that stays finite and useful (D_phi's first surviving term needs k >= 2,
    i.e. m >= 1, but R_phi and D_x at m = 1 already equal the m = 0 sums of a step with no
    forcing bound to speak of).
    """
    if m < 2:
        return 0.5 if theta <= 0.0 else math.inf
    if theta <= 0.0:
        return 0.0
    k = m + 1
    log_t = k * math.log(theta) - math.lgamma(k + 1)      # log(theta^k / k!)
    r_x = r_phi = d_x = d_phi = 0.0
    while k < m + 2000:
        t = math.exp(log_t)
        r_x += t
        r_phi += t / theta
        d_x += k * t / theta
        d_phi += (k - 1) * t / (theta * theta)
        if (k - 1) * t / (theta * theta) < 1e-300:
            break
        k += 1
        log_t += math.log(theta) - math.log(k)
    return max(r_x, r_phi, d_x, d_phi)


def _shifted_remainder(theta: float, m: int) -> float:
    """max(R_x, D_x): the state polynomial's own tail AND its A-derivative's tail, for any
    ||hA|| <= theta on the shifted (homogeneous, `b0` structurally zero) path.

        R_x = sum_{k>m} theta^k / k!        e^{hA} x0 itself (`_taylor_remainder`)
        D_x = sum_{k>m} k theta^(k-1) / k!  d/dA of the x0 polynomial

    Re-indexing `k' = k - 1` gives `D_x(theta, m) = sum_{k'>=m} (k'+1) theta^k' / (k'+1)! =
    sum_{k'>m-1} theta^k' / k'! = _taylor_remainder(theta, m - 1)` exactly -- the derivative
    tail is the VALUE tail one Taylor degree down. Since `_taylor_remainder` is monotone
    decreasing in its degree argument, `_taylor_remainder(theta, m - 1) >=
    _taylor_remainder(theta, m)` for every m >= 1, so the max is just the one-degree-down
    value tail; both are computed and maxed anyway so the identity above stays a checked
    invariant of this function's behaviour rather than an unenforced assumption.

    Bounding D_x, not just R_x, is required for the same reason `_forced_remainder` bounds
    D_phi: the schedule fixes (s, m) before any arithmetic on the state, so autograd
    through the fixed-degree recurrence differentiates that literal polynomial, and its
    coefficient sensitivities need their own tolerance guarantee near a zero SHIFTED
    operator, not just the polynomial's value. `m = 0` is not a valid Taylor degree, so this
    is only ever called with m >= 1; at m = 1, `_taylor_remainder(theta, 0) = e^theta - 1`,
    which vanishes only at theta = 0 -- every term carries a positive power of theta, so
    `_shifted_remainder(0.0, 1) == 0.0` exactly, which is what keeps a truly zero-norm
    shifted operator admissible at one term (though `_taylor_schedule` never actually
    consults this table at norm == 0.0; it special-cases that norm directly).
    """
    return max(_taylor_remainder(theta, m), _taylor_remainder(theta, m - 1))


@functools.cache
def _theta_table(tol: float, m_max: int, *, forcing: bool) -> tuple[float, ...]:
    """theta_m for m = 1..m_max: the largest ||A|| that m Taylor terms bring within tol, under
    `_forced_remainder` when `forcing` (the affine step, also bounding the forcing
    polynomial's own tail and its A-derivative) and `_shifted_remainder` otherwise (the
    homogeneous, shifted step, bounding the state polynomial's tail and its A-derivative).
    Monotone increasing in m; the forced table's m = 1 entry is 0.0 (one term is
    never admissible with forcing). `forcing` is keyword-only and has no default -- like
    `_taylor_schedule`'s -- so `functools.cache` cannot hold separate entries for the same
    (tol, m_max, forcing) table reached once positionally and once by keyword."""
    bound = _forced_remainder if forcing else _shifted_remainder
    table = []
    for m in range(1, m_max + 1):
        lo, hi = 0.0, 4.0 * m_max
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if bound(mid, m) <= tol:
                lo = mid
            else:
                hi = mid
        table.append(lo)
    return tuple(table)


def _theta_max(tol: float, m_max: int, *, forcing: bool) -> float:
    return _theta_table(tol, m_max, forcing=forcing)[-1]


def _taylor_schedule(
    norm: float, tol: float, m_max: int = _TAYLOR_M_MAX, *, forcing: bool
) -> tuple[int, int]:
    """(substeps s, terms m), s * m minimal over a window of s, with theta = norm / s <= theta_m.

    Independent of the state and the forcing by construction: the term count is fixed before
    a single matvec runs, so autograd through the recurrence is the derivative of the same
    polynomial that produced the value, and the schedule bounds that polynomial's distance
    from the exponential AND its derivative's, on BOTH paths: the affine step's forcing
    polynomial and its coefficient derivative (`_forced_remainder`), and the homogeneous
    step's state polynomial and its coefficient derivative (`_shifted_remainder`).
    `forcing` selects which of the two bounds applies; the term count is still fixed before
    any arithmetic on the state or the forcing. The window `s_min .. s_min + 15` is enough: m
    falls by at most a few terms per extra substep while s grows by one, so the product's
    minimum sits at or just above the smallest admissible s.
    """
    if not math.isfinite(norm) or norm < 0.0:
        raise ValueError(
            f"_taylor_schedule: operator norm bound must be finite and >= 0, got {norm!r}"
        )
    if norm == 0.0:
        return (1, 2) if forcing else (1, 1)
    table = _theta_table(tol, m_max, forcing=forcing)
    s_min = max(1, math.ceil(norm / table[-1]))
    best: tuple[int, int] | None = None
    for s in range(s_min, s_min + 16):
        theta = norm / s
        # `bisect_left` returns `len(table)` (== m_max) when theta lands a hair above
        # table[-1] -- e.g. norm == table[-1] * s_min exactly, where float rounding in the
        # ceil/divide above can leave theta infinitesimally over the largest tabulated
        # theta_{m_max}. Clamping to m_max keeps m a valid Taylor degree instead of m_max + 1.
        m = min(bisect.bisect_left(table, theta) + 1, m_max)  # smallest m with theta_m >= theta
        if best is None or s * m < best[0] * best[1]:
            best = (s, m)
    assert best is not None
    return best


def _expm_action(
    M: AdvectionOperator,
    x: torch.Tensor,
    b0: torch.Tensor,
    dt: float,
    *,
    tol: float = 1e-12,
    max_matvecs: int = 200_000,
    integrate: bool = False,
    shift: bool | None = None,
    where: str = "TransportLayer exact step",
    forcing_poly: Sequence[torch.Tensor] = (),
) -> ExpmResult:
    """expm(dt [[M, b0], [0, 0]]) [x; 1] by a scaled Taylor action whose work (s substeps of m
    terms) is fixed from ||dt M||_1 before any arithmetic on x or b0.

    The recurrence per substep of length h: u = M x + b0, x_next = x + sum_{j>=1} h^j/j!
    M^{j-1} u; and, when `integrate`, int_0^h x(tau) dtau = h x + sum_{j>=1} h^{j+1}/(j+1)!
    M^{j-1} u (the same terms, shifted coefficients). One (s, m) serves the whole batch: the
    bound is taken as the batch maximum, which is conservative for every instance. The
    schedule is `_taylor_schedule(norm, tol, forcing=not shift)`: `shift=True` is only ever
    reached when `b0` is structurally zero (this function's own rule, below), so `not shift`
    is exactly "forcing may be present" and selects the bound that also covers the forcing
    polynomial's coefficient derivative; `shift=True` selects the bound that covers
    the state polynomial's OWN coefficient derivative instead (`_shifted_remainder`),
    since forcing is structurally absent whenever the shift is taken but the state
    polynomial's tangent still needs its own tolerance guarantee near a zero shifted
    operator.

    Shift: when applied, M is replaced by M - mu I with mu the mean diagonal per instance and
    the result multiplied by e^{h mu}; this is exact and removes the common decay rate from
    the norm (a pure decay costs one term instead of thousands). It is valid ONLY when b0 is
    identically (structurally) zero: the convolution integral_0^h e^{mu(h-s)} e^{sA} ds b0
    (A = M - mu I) does not factor into a single e^{h mu} the way the x0 term does -- its
    exponent varies with s -- so shifting when b0 can ever be nonzero produces a wrong
    derivative even where the forward value looks exact. It is also never valid together with
    `integrate`, whose shifted form has no such simple recurrence (`shift=True` with
    `integrate=True` raises `ValueError`).

    `shift` (keyword-only, default `None`) picks who decides:
    - `None` (the default): inferred conservatively from `b0` itself -- off whenever
      `integrate` is set, whenever `b0.requires_grad` (b0 MIGHT become nonzero under
      autograd, even if its current value is 0), or whenever `b0`'s current value is
      nonzero. This default is always safe but can be needlessly conservative: a `b0`
      built as `boundary_forcing(xb) + sources / capacity` has `requires_grad=True`
      whenever `q` or `capacity` requires grad, even with `xb` and `sources` constant
      zero, because `boundary_forcing` and the capacity division differentiate through
      the OPERATOR's coefficients, not through `xb`/`sources` -- so the inferred
      default alone would silently pay full Taylor cost for what is structurally still an
      exact-shift-eligible pure decay whenever training makes `q`/`capacity` require grad.
    - `True` / `False`: the caller's own verdict, used as-is (still forced through the
      `integrate` check above). Pass `True` only when the caller can prove `b0` has no way
      of becoming nonzero -- e.g. `TransportLayer.step` computes this from `x_boundary` and
      `sources` directly (constant, all-zero, and not themselves grad-tracked), which is
      unaffected by whether `q`/`capacity` require grad.

    `forcing_poly` (keyword-only, default empty): the forcing's higher coefficients in time,
    so that the forcing is `b0 + c1 tau + c2 tau^2 + ...` over the step (`tau` in [0, dt],
    `forcing_poly = (c1, c2, ...)`): with `(c1,)` a first-order hold, `e^{dt M} x + dt
    phi1(dt M) b0 + dt^2 phi2(dt M) c1`, exact for a forcing linear in time. The Taylor terms
    of a substep starting at `t_k` are the derivatives of `x` there: `x' = M x + b(t_k)`, then
    `x^(j) = M x^(j-1) + b^(j-1)(t_k)`. Not combined with `integrate` or `shift`
    (`ValueError`).

    Raises `RuntimeError` naming `where`, the norm and the predicted s * m when that exceeds
    `max_matvecs`: the exact scheme is O(||dt M||) matvecs by nature; a stiff problem belongs
    to scheme='backward_euler'.
    """
    if shift and integrate:
        raise ValueError("_expm_action: shift=True is incompatible with integrate=True")
    poly = list(forcing_poly)
    if poly and (integrate or shift):
        raise ValueError("_expm_action: a forcing polynomial is incompatible with integrate=True "
                         "and shift=True")
    dtype = x.dtype
    if poly:
        shift = False
    if shift is None:
        shift = (not integrate) and (not b0.requires_grad) and (not bool(torch.any(b0 != 0)))
    with torch.no_grad():
        colsum = M.abs_column_sums().to(dtype)
        if shift:
            diag = M.diagonal().to(dtype)
            mu_ng = diag.mean(-1, keepdim=True)
            colsum = colsum - diag.abs() + (diag - mu_ng).abs()
        norm = float((colsum.amax(-1) * dt).max())
    # `shift=True` is only ever reached when `b0` is structurally zero (the function's own
    # rule above), so `not shift` is exactly "forcing may be present" and selects the bound
    # that also covers the forcing polynomial's coefficient derivative; when shifted,
    # it selects the bound covering the state polynomial's own coefficient derivative.
    s, m = _taylor_schedule(norm, tol, forcing=not shift)
    # A forcing polynomial of degree d enters the first d + 1 terms: keep them all, so that
    # it is integrated exactly however small the operator (a zero operator takes m = 1).
    m = max(m, len(poly) + 1)
    if s * m > max_matvecs:
        raise RuntimeError(
            f"{where}: the exponential action needs about {s * m} matvecs (||dt M||_1 = "
            f"{norm:.3e}: {s} substeps of {m} Taylor terms) against a budget of "
            f"{max_matvecs}; this is a stiff step -- use scheme='backward_euler' or "
            f"'trapezoidal', or raise max_matvecs deliberately"
        )
    h = dt / s
    mu = M.diagonal().to(dtype).mean(-1, keepdim=True) if shift else None
    scale = torch.exp(h * mu) if shift else None

    def apply(v: torch.Tensor) -> torch.Tensor:
        y = M.matvec(v)
        return y - mu * v if shift else y

    integral = torch.zeros_like(x) if integrate else None
    # b^(i)(t) of the forcing polynomial b0 + sum_j poly[j-1] t^j, i >= 1, at time t.
    def forcing_derivative(i: int, t: float):
        out = None
        for j in range(i, len(poly) + 1):
            c = math.perm(j, i) * t ** (j - i)
            piece = c * poly[j - 1]
            out = piece if out is None else out + piece
        return out

    for k in range(s):
        tk = k * h
        term = apply(x) + b0
        for j, c in enumerate(poly, start=1):
            term = term + tk ** j * c
        result = x + h * term
        piece = h * x + (0.5 * h * h) * term if integrate else None
        coef = h
        for j in range(2, m + 1):
            term = apply(term)
            if j - 1 <= len(poly):
                term = term + forcing_derivative(j - 1, tk)
            coef = coef * h / j
            result = result + coef * term
            if integrate:
                piece = piece + (coef * h / (j + 1)) * term
        x = result * scale if shift else result
        if integrate:
            integral = integral + piece
    return ExpmResult(x, integral, s, m, s * m)
