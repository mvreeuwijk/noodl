"""Newton steps on the iterated coupling of `noodl.model.Model`.

`_NewtonCoupling` is what `Model._iterate` uses to form the next fed state under
``iterate_acceleration="newton"`` (from the second pass on) and ``"auto"`` (once the relaxed
passes are judged to diverge, `diverging`). Its unknowns are the states of the layers
named in `iterate_tol`: ``"<layer>.x"`` of a transport layer, ``"<layer>.phi"`` of a
Kirchhoff layer (and its ``"<layer>.q"`` when `iterate_flow_tol` names it). One pass is the
map ``z -> G(z)``, every other state key taken from the latest pass output, as the
relaxation takes them; the coupling's fixed point is ``G(z) = z``.

Why: relaxed successive substitution contracts only when the pass's Jacobian ``G_z`` has
its eigenvalues inside the circle the relaxation maps to the unit disc. Strongly coupled
layers -- a buoyancy-driven building whose openings between zones are large, so a
fraction of a kelvin redistributes the flow -- have eigenvalues far outside it (measured:
-40 per pass at an inner-to-outer opening ratio of 1, about -1e4 at 3), and no fixed
relaxation contracts without a step too small to be useful. Newton solves
``(I - G_z) dz = G(z) - z`` instead, which cancels the linear part of that feedback.

The Jacobian is dense, ``(*batch, N, N)`` with ``N`` the total size of the unknowns of one
instance, built row by row from ``N`` vector-Jacobian products through one pass on the
graph (instances do not couple, so one product per row serves the whole batch). That is the
right cost for the small interfaces of building and district models (tens to hundreds of
zone states); a large interface wants the relaxation or Anderson mixing instead.

Far from the fixed point a full Newton step is unreliable (it stalls, or jumps to another
fixed point), so the steps are globalised by pseudo-transient continuation (Kelley and
Keyes 1998): ``(1/dtau + I - G_z) dz = G(z) - z``, implicit Euler on the pseudo-dynamics
``dz/dtau = G(z) - z``. The first pseudo-time step `_DTAU0` = 1 reproduces the 0.5
relaxation for an uncoupled pass; it then grows by the factor the residual fell by
(switched evolution relaxation), so the steps become Newton's and converge quadratically.
Per instance, a step that more than doubles the largest residual (scaled by each layer's
tolerance), or whose trial pass has a potential solve stop short, is retried with a
quarter of the pseudo-time step. The pseudo-dynamics are stable where the eigenvalues of
``G_z`` have real part below 1 -- which includes the strongly negative ones that make the
relaxation diverge -- so the iteration is drawn to those fixed points and not to the
others a bare Newton iteration converges to just as readily. A model with several such
steady states should still be started near the one wanted.

Gradients are unaffected: the step chooses only the fed states, and `_iterate`
differentiates the fixed point it converged on with the same implicit adjoint
(`solvers.fixed_point.differentiate_fixed_point`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from noodl.model import Model, State

Tensor = torch.Tensor

#: Largest number of pseudo-time step reductions (by 4 each) before the shortest is taken.
_NEWTON_HALVINGS = 12
#: First pseudo-time step: with an uncoupled pass (`G_z = 0`) it is Hensen's 0.5 relaxation.
_DTAU0 = 1.0
#: Largest growth of the pseudo-time step per Newton step, and its floor/ceiling.
_DTAU_GROWTH = 100.0
_DTAU_MIN = 1e-12
_DTAU_MAX = 1e12
#: A step is accepted when its largest scaled residual is at most this multiple of the
#: current one: the pseudo-time flow need not reduce the residual monotonically, and the
#: next pseudo-time step shrinks by the factor it grew (switched evolution relaxation).
_NONMONOTONE = 2.0
#: ... but never above this multiple of the smallest residual this solve has reached, so a
#: run of accepted growths cannot carry the iterate away.
_RUNAWAY = 10.0
#: The relaxed passes are judged to diverge (``"auto"``) when the scaled change has grown on
#: this many consecutive passes.
_DIVERGING_PASSES = 3


def _contraction(changes: list[float], span: int = 20) -> float:
    """The measured factor by which the change shrinks per pass: the geometric mean ratio
    of the last `span` consecutive changes (NaN before two finite changes). Above 1 the
    passes are diverging; just below 1 they converge slowly."""
    finite = [c for c in changes if c == c and c != float("inf")]
    if len(finite) < 2:
        return float("nan")
    k = min(span, len(finite) - 1)
    first, last = finite[-1 - k], finite[-1]
    if first <= 0.0:
        return 0.0
    return (last / first) ** (1.0 / k)


def diverging(changes: list[float]) -> bool:
    """Whether the scaled change grew on each of the last `_DIVERGING_PASSES` passes."""
    tail = changes[-(_DIVERGING_PASSES + 1) :]
    return len(tail) == _DIVERGING_PASSES + 1 and all(
        b > a for a, b in zip(tail, tail[1:], strict=False)
    )


class _NewtonCoupling:
    """Newton steps on the states of the layers named in `iterate_tol` (module docstring).

    `run(fed)` is one primal pass, `(new, diag)`; `unsolved(diag)` the per-instance mask of a
    potential solve that stopped short (or None). `active` is True from the start under
    ``"newton"`` and from the switch on under ``"auto"``; `switched_at` is the pass after
    which ``"auto"`` switched, `steps` and `extra_passes` count the Newton steps and the
    passes they ran (the Jacobian pass and the line-search trials, outside the pass count).
    """

    def __init__(
        self,
        model: Model,
        run: Callable[[State], tuple[State, dict]],
        unsolved: Callable[[dict], Tensor | None],
        *,
        auto: bool,
        jac_run: Callable[[State], tuple[State, dict]] | None = None,
    ) -> None:
        self.run = run
        self.jac_run = run if jac_run is None else jac_run
        self.unsolved = unsolved
        self.active = not auto
        self.switched_at: int | None = None
        self.steps = 0
        self.extra_passes = 0
        self.dtau: Tensor | None = None
        self.merit: Tensor | None = None
        self.best_merit: Tensor | None = None
        self.keys: list[str] = []
        self.tol: dict[str, float] = {}
        for name, tol in model.iterate_tol.items():
            if name in model.transport:
                self.keys.append(f"{name}.x")
                self.tol[f"{name}.x"] = float(tol)
            else:
                self.keys.append(f"{name}.phi")
                self.tol[f"{name}.phi"] = float(tol)
                if name in model.iterate_flow_tol:
                    self.keys.append(f"{name}.q")
                    self.tol[f"{name}.q"] = float(model.iterate_flow_tol[name])

    def report(self) -> dict:
        """The diagnostics entry: whether Newton ran, when ``"auto"`` switched, the steps and
        the extra passes."""
        return {
            "active": self.active,
            "switched_at": self.switched_at,
            "steps": self.steps,
            "extra_passes": self.extra_passes,
        }

    # ------------------------------------------------------------------ flattening
    def _layout(
        self, like: Mapping[str, Tensor], batch: tuple[int, ...]
    ) -> tuple[tuple[int, ...], list[tuple[int, ...]]]:
        """The batch shape the unknowns are solved over and each key's per-instance shape.
        Falls back to one system over everything when a key does not carry `batch`."""
        nb = len(batch)
        if nb and all(tuple(like[k].shape[:nb]) == batch for k in self.keys):
            return batch, [tuple(like[k].shape[nb:]) for k in self.keys]
        return (), [tuple(like[k].shape) for k in self.keys]

    def _flatten(self, values: Mapping[str, Tensor], batch, shapes) -> Tensor:
        parts = []
        for k, shape in zip(self.keys, shapes, strict=True):
            v = torch.broadcast_to(values[k], (*batch, *shape))
            parts.append(v.reshape(*batch, -1))
        return torch.cat(parts, dim=-1)

    def _unflatten(self, flat: Tensor, batch, shapes) -> dict[str, Tensor]:
        out, i = {}, 0
        for k, shape in zip(self.keys, shapes, strict=True):
            n = 1
            for s in shape:
                n *= s
            out[k] = flat[..., i : i + n].reshape(*batch, *shape)
            i += n
        return out

    def _scale(self, batch, shapes, like: Tensor) -> Tensor:
        """Per unknown, 1/tolerance of its key: residuals in units of their tolerance."""
        parts = []
        for k, shape in zip(self.keys, shapes, strict=True):
            n = 1
            for s in shape:
                n *= s
            parts.append(torch.full((n,), 1.0 / self.tol[k], dtype=like.dtype, device=like.device))
        return torch.cat(parts)

    # ------------------------------------------------------------------ the step
    def _evaluate(self, base: State, z: Tensor, batch, shapes) -> tuple[Tensor, Tensor]:
        """`G(z)` (flattened) and the per-instance mask of a pass whose potential solves
        all converged, from one primal pass at `z`."""
        if not bool(torch.isfinite(z).all()):
            return z, torch.zeros(batch, dtype=torch.bool, device=z.device)
        fed = dict(base)
        fed.update(self._unflatten(z, batch, shapes))
        self.extra_passes += 1
        try:
            new, diag = self.run(fed)
        except (RuntimeError, ValueError):
            # A trial state the pass cannot take at all (a potential solve refusing it):
            # no decrease, for every instance -- the pass is not per instance here.
            return z, torch.zeros(batch, dtype=torch.bool, device=z.device)
        g = self._flatten(new, batch, shapes)
        failed = self.unsolved(diag)
        ok = (
            torch.ones(batch, dtype=torch.bool, device=z.device)
            if failed is None
            else ~torch.broadcast_to(failed, batch)
            if batch
            else ~failed.any()
        )
        return g, ok

    def _jacobian(self, base: State, z: Tensor, batch, shapes) -> tuple[Tensor, Tensor]:
        """`G(z)` and its Jacobian `dG/dz`, `(*batch, N, N)`, by `N` vector-Jacobian
        products through one pass on the graph."""
        with torch.enable_grad():
            zg = z.detach().clone().requires_grad_(True)
            fed = dict(base)
            fed.update(self._unflatten(zg, batch, shapes))
            new, diag = self.jac_run(fed)
            self.extra_passes += 1
            failed = self.unsolved(diag)
            if failed is not None and bool(failed.any()):
                raise RuntimeError("unconverged potential solve in Newton coupling Jacobian")
            g = self._flatten(new, batch, shapes)
            n = g.shape[-1]
            jac = torch.zeros((*batch, n, n), dtype=z.dtype, device=z.device)
            if g.requires_grad:
                for j in range(n):
                    (row,) = torch.autograd.grad(
                        g[..., j].sum(), zg, retain_graph=j < n - 1, allow_unused=True
                    )
                    if row is not None:
                        jac[..., j, :] = row
        return g.detach(), jac

    def step(
        self,
        base: State,
        start: Mapping[str, Tensor],
        batch: tuple[int, ...],
        converged: Tensor | None = None,
    ) -> State | None:
        """The fed state after one Newton step from `start` (the unknowns), every other key
        from `base`; None when the pass cannot be differentiated there (a potential solve
        that does not converge on the graph), and the caller relaxes instead. Instances
        marked True in `converged` (batch-shaped) are held at `start`."""
        batch, shapes = self._layout(base, batch)
        z = self._flatten(start, batch, shapes).detach()
        if converged is not None and tuple(converged.shape) == tuple(batch):
            done = converged.to(dtype=torch.bool, device=z.device)
        else:
            done = torch.zeros(batch, dtype=torch.bool, device=z.device)
        if bool(done.all()):
            fed = dict(base)
            fed.update(self._unflatten(z, batch, shapes))
            return fed
        try:
            g, jac = self._jacobian(base, z, batch, shapes)
        except (RuntimeError, ValueError):
            return None
        if not bool(torch.isfinite(g).all() and torch.isfinite(jac).all()):
            return None
        self.steps += 1
        scale = self._scale(batch, shapes, z)
        r = g - z
        merit = (r * scale).abs().amax(-1)
        # The pseudo-time step, per instance: `_DTAU0` on the first step, then switched
        # evolution relaxation -- grown by the factor the residual fell by (at most
        # `_DTAU_GROWTH` per step), so the iteration becomes Newton's as it converges.
        # Guard `merit == 0` and clamp to `[_DTAU_MIN, _DTAU_MAX]` so `1 / dtau` never
        # overflows to `inf` and poisons the linear solve with `NaN`.
        if self.dtau is None or tuple(self.dtau.shape) != tuple(batch):
            dtau = torch.full(batch, _DTAU0, dtype=z.dtype, device=z.device)
            self.best_merit = merit
        else:
            tiny = torch.finfo(merit.dtype).tiny
            growth = torch.where(
                merit <= 0.0,
                torch.full_like(merit, _DTAU_GROWTH),
                (self.merit / merit.clamp_min(tiny)).clamp(min=1e-6, max=_DTAU_GROWTH),
            )
            dtau = (self.dtau * growth).clamp(min=_DTAU_MIN, max=_DTAU_MAX)
            dtau = torch.where(done, self.dtau, dtau)
        eye = torch.eye(z.shape[-1], dtype=z.dtype, device=z.device)
        accepted = done.clone()
        z_new = z
        for _ in range(_NEWTON_HALVINGS):
            # (1/dtau + I - G_z) dz = G(z) - z: implicit Euler on dz/dtau = G(z) - z.
            a = (1.0 + 1.0 / dtau)[..., None, None] * eye - jac
            try:
                dz = torch.linalg.solve(a, r.unsqueeze(-1)).squeeze(-1)
            except RuntimeError:  # singular: the least-squares step
                try:
                    dz = torch.linalg.lstsq(a, r.unsqueeze(-1)).solution.squeeze(-1)
                except RuntimeError:
                    return None
            trial = z + dz
            # Already-accepted (and already-converged) instances stay at `z_new` during
            # trial passes so one instance's halving cannot disrupt another's solve.
            cand = torch.where(accepted.unsqueeze(-1), z_new, trial)
            g_t, ok = self._evaluate(base, cand, batch, shapes)
            m_t = ((g_t - cand) * scale).abs().amax(-1)
            valid = ok & torch.isfinite(m_t) & torch.isfinite(trial).all(-1)
            grows_ok = m_t.le(_NONMONOTONE * merit) & m_t.le(_RUNAWAY * self.best_merit)
            good = valid & (m_t.le(merit) | grows_ok) & ~accepted
            # Lock in accepted trials; for still-unaccepted instances keep the shortest
            # valid damped step without ever overwriting `z_new` with a failed/NaN trial.
            take = good | (~accepted & valid)
            z_new = torch.where(take.unsqueeze(-1), trial, z_new)
            accepted = accepted | good
            if bool(accepted.all()):
                break
            dtau = torch.where(accepted, dtau, (0.25 * dtau).clamp(min=_DTAU_MIN))
        # An instance with no decrease takes its shortest (most damped) valid step: a small
        # step along the pseudo-time flow, which leads to an attracting fixed point.
        if self.merit is not None and tuple(self.merit.shape) == tuple(batch):
            self.dtau = torch.where(done, self.dtau, dtau)
            self.merit = torch.where(done, self.merit, merit)
            self.best_merit = torch.where(
                done, self.best_merit, torch.minimum(self.best_merit, merit)
            )
        else:
            self.dtau, self.merit = dtau, merit
            self.best_merit = torch.minimum(self.best_merit, merit)
        fed = dict(base)
        fed.update(self._unflatten(z_new, batch, shapes))
        return fed
