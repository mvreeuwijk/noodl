"""Colebrook duct element (CONTAM TN 1887r1 section 8.3.3, eq. 50-52).

    F = sqrt( 2 rho A^2 |dp| / (f L/D + sum_C) ),
    1/sqrt(f) = 1.14 - 2 log10(eps/D) - 2 log10( 1 + 9.3 / (Re (eps/D) sqrt(f)) ),
    Re = F D / (mu A).

CONTAM iterates g = f^(-1/2) with  g* = g - [g - a + c ln(1 + g b)] / [1 + c b / (1 + g b)],
a = 1.14 - c ln(eps/D), b = 9.3 / (Re eps/D), c = 2 log10(e), from g = a (fully rough), and
reports 2-3 iterations suffice. Here the update is UNROLLED `n_iter` times with `Re`
re-evaluated from the current `F` on every pass, so autograd differentiates through it;
`dflow` is the base class's autograd default (CONTAM itself uses a secant there).

Laminar regime (TN 1887r1 p. 270): below the transition Reynolds number `Re_t` (default 2000)
the law is the straight line through the origin that meets the turbulent curve at
F_t = mu Re_t A / D, i.e. F = F_t dp / dp_t. `torch.where` selects; the unselected turbulent
branch is fed `dp_t` instead of |dp| so it never sees dp = 0 (the PowerLaw idiom).

`rho` and `mu` are fixed at construction: a per-step
density correction from `drivers` would need the transition pressure `dp_t` recomputed on
every call, since `dp_t` depends on `rho`. The water application's Darcy-Weisbach path
(with `friction="colebrook"`; its default is EPANET's own law) builds it with
`rho = 1/(rho_w SG)` and `mu = nu`, so that it returns VOLUMETRIC flow.

Dtype: every quantity this element derives internally (`A` when not given explicitly, the
Colebrook constants `a`/`b`, and the transition values from `_transition()`) is built from
the already-registered `L`/`D`/`eps`/`sum_C` parameters (or, for `A`, cast with
`ConstitutiveLaw._dtype()`, which reports those parameters' dtype), never with
`torch.get_default_dtype()`. This matters because `ConstitutiveLaw._param` casts a plain Python
float with `torch.get_default_dtype()` (float32 in this repo): a caller who wants float64
precision passes float64 tensors for `L`/`D`/`eps`/`sum_C`, and every derived quantity then
naturally inherits that float64 dtype instead of silently downgrading to float32.
"""

from __future__ import annotations

import math

import torch

from noodl.elements.base import ConstitutiveLaw

Tensor = torch.Tensor
_C = 2.0 * math.log10(math.e)


class Duct(ConstitutiveLaw):
    """Colebrook duct: F(dp) with friction from the Colebrook equation, laminar below Re_t.
    Length `L`, diameter `D` and roughness `eps` (m); `sum_C` the dimensionless sum of dynamic
    loss coefficients; `A` (m2) defaults to the circular area; `rho` (kg/m3) and `mu` (Pa s);
    the flow is a mass flow in kg/s.

    KNOWN DISCONTINUITY at |dp| = dp_t, of size ~1e-6 to ~1e-4 RELATIVE at the default
    `n_iter=4`. `flow()` is not continuous there, and this is a property of the flow law
    itself, not a test tolerance:

    `_transition()` and `_turbulent()` are DIFFERENT RECURRENCES for the same Colebrook fixed
    point. `_transition()` iterates g at the FIXED `Re = Re_t` -- it knows the Reynolds number
    at the transition point by definition -- and inverts the result for dp_t, so its F_t is
    exactly `mu Re_t A / D`. `_turbulent()` cannot know Re in advance and re-evaluates it from
    the current F on every pass. Both converge to the same g as `n_iter -> inf`, but at a
    FINITE `n_iter` they stop at different iterates, so `_turbulent(dp_t) != F_t` and the
    laminar branch (which meets F_t exactly) and the turbulent branch disagree at the switch.

    Measured relative step `|_turbulent(dp_t) - F_t| / F_t` for the L=10, D=0.3, eps=1.5e-4,
    sum_C=2 duct of `tests/elements/test_duct.py`: 1.5e-2 at `n_iter=1`, 3.2e-4 at 2, 2.2e-5
    at 3, 1.6e-6 at 4 (the default), 8.2e-9 at 6, 4.3e-11 at 8 -- i.e. it inherits the fixed
    point's own convergence and is bounded by raising `n_iter`. Other geometries at the
    default sit in the same band (2.3e-4 for a short smooth L=5, D=0.1, eps=1e-4 duct).
    `tests/elements/test_duct.py::test_the_transition_step_is_bounded_and_shrinks_with_n_iter`
    pins both the size and the mechanism.

    Unifying the two recurrences is not done here: defining F_t as
    `_turbulent(dp_t)` would make the branches agree by construction but would give up
    `Re = Re_t` exactly at the transition, which is the physical definition of the transition
    point and is separately pinned; the alternative -- correcting dp_t to the root of
    `_turbulent(dp) = F_t` -- is new numerics on the flow path. Neither is urgent: the one
    verification case that uses `Duct`, the water application's Colebrook Darcy-Weisbach
    option, builds it at `n_iter=12`, where the step is far below its tolerance, and the
    `.prj` reader refuses duct networks outright.
    """

    def __init__(
        self,
        L,
        D,
        eps,
        sum_C=0.0,
        *,
        A=None,
        Re_t: float = 2000.0,
        rho: float = 1.2041,
        mu: float = 1.81625e-5,
        n_iter: int = 4,
        kind: str = "duct",
        learnable: bool = False,
    ) -> None:
        super().__init__(kind)
        for name, value in (("L", L), ("D", D), ("eps", eps)):
            if not bool((torch.as_tensor(value, dtype=torch.float64) > 0).all()):
                raise ValueError(f"Duct: {name} must be strictly positive, got {value!r}")
        if int(n_iter) < 1:
            raise ValueError(f"Duct: n_iter must be >= 1, got {n_iter!r}")
        if float(Re_t) <= 0 or float(rho) <= 0 or float(mu) <= 0:
            raise ValueError(
                f"Duct: Re_t, rho and mu must be positive; got {Re_t}, {rho}, {mu}"
            )
        self.L = self._param(L, learnable)
        self.D = self._param(D, learnable)
        self.eps = self._param(eps, learnable)
        self.sum_C = self._param(sum_C, learnable)
        if A is None:
            A = math.pi * torch.as_tensor(D, dtype=self._dtype(), device=self.D.device) ** 2 / 4.0
        self.A = self._param(A, False)
        self.Re_t = float(Re_t)
        self.rho = float(rho)
        self.mu = float(mu)
        self.n_iter = int(n_iter)

    # ----------------------------------------------------------------- friction
    def _a(self, rel: Tensor | None = None) -> Tensor:
        if rel is None:
            rel = self.eps / self.D
        return 1.14 - _C * torch.log(rel)

    def _update_g(
        self, g: Tensor, Re: Tensor, *, a: Tensor | None = None, rel: Tensor | None = None
    ) -> Tensor:
        if rel is None:
            rel = self.eps / self.D
        if a is None:
            a = self._a(rel)
        b = 9.3 / (Re * rel)
        gb = 1.0 + g * b
        return g - (g - a + _C * torch.log(gb)) / (1.0 + _C * b / gb)

    def _F_of_g(self, dp_abs: Tensor, g: Tensor) -> Tensor:
        f = 1.0 / g**2
        return torch.sqrt(
            2.0 * self.rho * self.A**2 * dp_abs / (f * self.L / self.D + self.sum_C)
        )

    def _turbulent(
        self, dp_abs: Tensor, *, a: Tensor | None = None, rel: Tensor | None = None
    ) -> Tensor:
        """|F| for |dp| >= dp_t: unrolled Colebrook fixed point, Re from the current F."""
        if rel is None:
            rel = self.eps / self.D
        if a is None:
            a = self._a(rel)
        g = a * torch.ones_like(dp_abs)
        for _ in range(self.n_iter):
            F = self._F_of_g(dp_abs, g)
            Re = F * self.D / (self.mu * self.A)
            g = self._update_g(g, Re, a=a, rel=rel)
        return self._F_of_g(dp_abs, g)

    def _transition(
        self, *, a: Tensor | None = None, rel: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """(F_t, dp_t): the turbulent flow and pressure drop at Re = Re_t."""
        if rel is None:
            rel = self.eps / self.D
        if a is None:
            a = self._a(rel)
        F_t = self.mu * self.Re_t * self.A / self.D
        g = a
        Re_t = torch.as_tensor(self.Re_t, dtype=g.dtype, device=g.device)
        for _ in range(self.n_iter):
            g = self._update_g(g, Re_t, a=a, rel=rel)
        f_t = 1.0 / g**2
        dp_t = F_t**2 * (f_t * self.L / self.D + self.sum_C) / (2.0 * self.rho * self.A**2)
        return F_t, dp_t

    # ------------------------------------------------------------------ ConstitutiveLaw
    def flow(self, dp: Tensor, drivers=None) -> Tensor:
        rel = self.eps / self.D
        a = self._a(rel)
        F_t, dp_t = self._transition(a=a, rel=rel)
        mask = dp.abs() < dp_t
        dp_safe = torch.where(mask, dp_t * torch.ones_like(dp), dp.abs())
        turbulent = torch.sign(dp) * self._turbulent(dp_safe, a=a, rel=rel)
        laminar = F_t * dp / dp_t
        return torch.where(mask, laminar, turbulent)

    def linear_init(self, drivers=None) -> tuple[Tensor, Tensor]:
        F_t, dp_t = self._transition()
        k = F_t / dp_t
        return torch.zeros_like(k), k
