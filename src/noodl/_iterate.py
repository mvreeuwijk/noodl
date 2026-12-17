"""Coupling iteration, fallback accounting, and non-convergence advice for `noodl.model`."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch

from noodl._fixed_point_loop import Verdict, detached
from noodl.solvers.anderson import _AndersonHistory
from noodl.solvers.newton_coupling import _contraction, _NewtonCoupling
from noodl.solvers.newton_coupling import diverging as _diverging

if TYPE_CHECKING:
    from noodl.model import Drivers, Model, State, Tensor


def _fallbacks(model: Model, diags) -> dict[str, int]:
    """Per Kirchhoff layer of `model` whose solve ran with a fallback ladder in the passes'
    diagnostics `diags`, how many of those solves converged on a rung of it
    (`KirchhoffLayer.solve`'s `fallback`). A layer without a ladder is left out."""
    out: dict[str, int] = {}
    for name in model.kirchhoff:
        for d in diags:
            layer = d.get(name, {})
            if "fallback" in layer:
                out[name] = out.get(name, 0) + (layer["fallback"] is not None)
    return out


def _add_fallbacks(total: dict[str, int], counts: Mapping[str, int]) -> None:
    for name, count in counts.items():
        total[name] = total.get(name, 0) + count


def _report_fallbacks(diagnostics: dict, counts: Mapping[str, int]) -> None:
    """`diagnostics["fallbacks"]`, only when some layer ran with a fallback ladder, so a
    model without one reports exactly what it did before ladders existed."""
    if counts:
        diagnostics["fallbacks"] = dict(counts)


def _coupling_advice(model: Model, problem: _ModelPasses) -> str:
    """The part of `_iterate`'s non-convergence message that says WHY: the measured
    contraction of the passes, and when they diverge what to use instead."""
    c = problem.contraction
    if c != c:  # fewer than two judged passes
        return ""
    text = f"; measured contraction per pass {c:.3g}"
    newton = problem.newton
    if newton is not None and newton.active:
        return text + (
            f" (Newton steps from pass {newton.switched_at})"
            if newton.switched_at is not None
            else " (Newton steps)"
        )
    finite = [x for x in problem.scaled_changes if x == x and x != float("inf")]
    # Stagnation: the passes last improved on their smallest change 10 or more passes ago
    # and are now well above it -- cycling or wandering, which a short-window contraction
    # below 1 can hide.
    best = min(range(len(finite)), key=finite.__getitem__) if finite else 0
    moved_away = bool(finite) and (len(finite) - 1 - best >= 10 and finite[-1] > 2.0 * finite[best])
    if moved_away:
        text += (
            f" (the last change is {finite[-1] / finite[best]:.3g} times the smallest, "
            f"reached {len(finite) - 1 - best} passes earlier)"
        )
    if c >= 1.0 or moved_away:
        text += (
            f" -- the passes DIVERGE or cycle rather than converge: the layers named in "
            f"iterate_tol are too strongly coupled for relaxed substitution at "
            f"iterate_relaxation={model.iterate_relaxation}, and more passes or looser "
            f"tolerances will not help. iterate_acceleration='newton' takes Newton steps on "
            f"the coupled state instead ('auto' switches to them once the passes diverge)"
        )
    elif c > 0.9:
        text += (
            " -- converging slowly: raise iterate_max, or use "
            "iterate_acceleration='auto' or 'newton'"
        )
    return text


class _ModelPasses:
    """`Model._iterate`'s side of `noodl._fixed_point_loop.PassProblem`.

    `z` is the fed state; a pass's output is `(new, diag)`. `judge` gives no verdict on
    pass 1 (it has no predecessor) and from pass 2 on applies the change, fixed-point
    residual, flow-tolerance and stall rules; `advance` relaxes (or Anderson-mixes) toward
    the pass's output. `produced`, `change` and `inner_failed` are read by `_iterate` after
    the loop.
    """

    def __init__(
        self,
        model: Model,
        state: State,
        drivers: Drivers,
        dt,
        pass_kwargs: dict,
        *,
        t,
        boundary_transfers,
        warm_start: bool,
        raises_on_limit: bool,
    ) -> None:
        self.model = model
        self.state = state
        self.drivers = drivers
        self.dt = dt
        self.pass_kwargs = pass_kwargs
        self.t = t
        self.boundary_transfers = boundary_transfers
        self.warm_start = warm_start
        self.raises_on_limit = raises_on_limit
        self.produced: list[str] = []
        self.change: dict[str, Tensor] = {}
        self.prev: State | None = None
        self.inner_failed: Tensor | None = None
        # per Kirchhoff layer, the passes whose potential solve took a fallback rung
        self.fallbacks: dict[str, int] = {}
        self.anderson = (
            _AndersonHistory(model, model.iterate_memory)
            if model.iterate_acceleration == "anderson"
            else None
        )
        self.newton = (
            _NewtonCoupling(
                model,
                self._primal_run,
                model._unsolved,
                auto=model.iterate_acceleration == "auto",
                jac_run=self._jac_run,
            )
            if model.iterate_acceleration in ("newton", "auto")
            else None
        )
        # Per judged pass, the largest change over the named layers in units of each
        # layer's tolerance (the measure `contraction` and the "auto" switch read), and
        # the pass with the smallest finite such change (where "auto" starts Newton from).
        self.scaled_changes: list[float] = []
        self.best: tuple[float, State, State] | None = None
        self.batch: tuple[int, ...] = ()

    def _primal_run(self, z: State) -> tuple[State, dict]:
        """One pass for the Newton step's own evaluations: `run` without touching
        `produced`, which belongs to the loop's passes."""
        new, diag, _ = self.model._pass(
            z,
            self.drivers,
            self.dt,
            self.pass_kwargs,
            step_from=self.state,
            t=self.t,
            boundary_transfers=self.boundary_transfers,
            warm_start=self.warm_start,
        )
        return new, diag

    def _jac_run(self, z: State) -> tuple[State, dict]:
        """One differentiable pass for Newton's Jacobian: overrides a caller's
        `differentiable=False` or `on_failure='return'` so the potential solves expose
        their derivatives to `_NewtonCoupling._jacobian` and refuse an unconverged solve."""
        kw = dict(self.pass_kwargs)
        kw["differentiable"] = True
        kw["on_failure"] = "raise"
        new, diag, _ = self.model._pass(
            z,
            self.drivers,
            self.dt,
            kw,
            step_from=self.state,
            t=self.t,
            boundary_transfers=self.boundary_transfers,
            warm_start=self.warm_start,
        )
        return new, diag

    @property
    def contraction(self) -> float:
        """The measured factor by which the scaled change shrinks per pass (above 1: the
        passes diverge)."""
        return _contraction(self.scaled_changes)

    def run(self, z: State) -> tuple[State, dict]:
        new, diag, _ = self.model._pass(
            z,
            self.drivers,
            self.dt,
            self.pass_kwargs,
            step_from=self.state,
            t=self.t,
            boundary_transfers=self.boundary_transfers,
            produced=self.produced,
            warm_start=self.warm_start,
        )
        return new, diag

    def depends_on_grad(self, out: tuple[State, dict]) -> bool:
        new, _ = out
        return any(new[k].requires_grad for k in self.produced)

    def detach(self, z: State, out: tuple[State, dict]) -> tuple[State, tuple[State, dict]]:
        new, diag = out
        return z, ({k: v.detach() for k, v in new.items()}, detached(diag))

    def judge(self, z: State, out: tuple[State, dict], *, needs_adjoint: bool) -> Verdict | None:
        model = self.model
        new, diag = out
        _add_fallbacks(self.fallbacks, _fallbacks(model, (diag,)))
        self.inner_failed = inner_failed = model._unsolved(diag)
        prev = self.prev
        if prev is None:
            return None
        change = self.change
        ok: Tensor | None = None
        # Under Newton the fed states are not the previous outputs, so two consecutive
        # outputs say nothing about a fixed point: judge the fixed-point residual alone.
        newton = self.newton is not None and self.newton.active
        for name, tol in model.iterate_tol.items():
            if name in model.transport:
                layer = model.transport[name]
                key = f"{name}.x"
                if newton:
                    d = (new[key] - z.get(key, prev[key])).abs()
                else:
                    d = (new[key] - prev[key]).abs()
                    if key in z:
                        # Fixed-point residual (output against fed state) too: consecutive
                        # outputs can agree while neither is a fixed point (e.g. an
                        # oscillating relaxation, small `iterate_relaxation`, or stalled
                        # Anderson mixing).
                        d = torch.maximum(d, (new[key] - z[key]).abs())
                d_s, _ = layer._to_stacked(d, layer.n_i, "x")
                change[name] = d_s.amax(-1)
            else:
                layer = model.kirchhoff[name]
                key = f"{name}.phi"
                if newton:
                    d = (new[key] - z.get(key, prev[key])).abs()
                else:
                    d = (new[key] - prev[key]).abs()
                    if key in z:
                        # Fixed-point residual (output against fed state) too: consecutive
                        # outputs can agree while neither is a fixed point (e.g. an
                        # oscillating relaxation, small `iterate_relaxation`, or stalled
                        # Anderson mixing).
                        d = torch.maximum(d, (new[key] - z[key]).abs())
                # Boundary entries too: a closure may write `phi_boundary`
                # from the previous pass (the sewer's outfall heads).
                nodes = torch.cat((layer.interior, layer.bound))
                change[name] = d[..., nodes].amax(-1)
                if name in model.iterate_flow_tol:
                    # The flows' own fixed-point residual: a head solve whose
                    # warm start already meets its residual tolerance returns
                    # the fed potential unchanged, so `phi` alone can stop
                    # while the flows the closures read are still moving.
                    key = f"{name}.q"
                    res = (new[key] - z.get(key, prev[key])).abs()
                    change[key] = res.amax(-1)
                    this_q = change[key] <= model.iterate_flow_tol[name]
                    ok = this_q if ok is None else (ok & this_q)
            this = change[name] <= tol
            ok = this if ok is None else (ok & this)
        stalled = None
        if inner_failed is not None:
            # a pass whose potential solve stopped short is not a fixed point
            stalled = ok & inner_failed
            ok = ok & ~inner_failed
        converged = ok
        scaled = max(
            [float((change[name] / tol).max()) for name, tol in model.iterate_tol.items()]
            + [
                float((change[f"{name}.q"] / tol).max())
                for name, tol in model.iterate_flow_tol.items()
            ]
        )
        if inner_failed is not None and bool(inner_failed.any()):
            scaled = float("inf")
        self.scaled_changes.append(scaled)
        self.batch = tuple(converged.shape)
        if (
            self.newton is not None
            and scaled != float("inf")
            and (self.best is None or scaled < self.best[0])
        ):
            self.best = (scaled, new, z)
        # Every instance not converged was fed a state within the tolerances of the
        # previous pass's and its potential solve failed again: the next pass would repeat
        # it. The step is going to raise anyway, so it raises now rather than after
        # `iterate_max` passes of `max_iter` iterations.
        stop_early = bool(
            stalled is not None
            and bool(stalled.any())
            and bool((converged | stalled).all())
            and (needs_adjoint or self.raises_on_limit)
        )
        return Verdict(converged=converged, change=change, stop_early=stop_early)

    def advance(self, z: State, out: tuple[State, dict], verdict: Verdict | None) -> State:
        model = self.model
        new, _ = out
        prev = self.prev
        newton = self.newton
        if newton is not None and verdict is not None:
            if not newton.active and (
                _diverging(self.scaled_changes)
                or self.scaled_changes[-1] == float("inf")
                or (len(self.scaled_changes) > 5 and self.contraction >= 1.0)
                or len(self.scaled_changes) + 1 >= model.iterate_max // 2
            ):
                # "auto": the relaxed passes diverge, stopped shrinking, or will not finish
                # within half the budget: Newton from here on, from the best pass so far.
                newton.active = True
                newton.switched_at = len(self.scaled_changes) + 1
                if self.best is not None:
                    _, base, best_z = self.best
                else:
                    base, best_z = (prev if prev is not None else new), z
                fed = newton.step(
                    base, {k: best_z.get(k, base[k]) for k in newton.keys}, self.batch
                )
            elif newton.active:
                fed = newton.step(
                    new,
                    {k: z.get(k, new[k]) for k in newton.keys},
                    self.batch,
                    converged=verdict.converged,
                )
            else:
                fed = None
            if fed is not None:
                self.prev = new
                return fed
        fed = dict(new)
        w = model.iterate_relaxation
        if prev is not None:
            for name in model.transport:
                if self.anderson is not None and name in self.anderson.mixed_transport:
                    continue  # Anderson-mixed below
                key = f"{name}.x"
                fed[key] = prev[key] + w * (new[key] - prev[key])
            if self.anderson is None:
                for name in model.kirchhoff:
                    if name in model.iterate_tol:
                        for key in (f"{name}.phi", f"{name}.q"):
                            fed[key] = prev[key] + w * (new[key] - prev[key])
        if self.anderson is not None:
            # The named Kirchhoff layers' `phi` and `q`, and the named conduction-only
            # transport layers' `x`, are Anderson-mixed instead (`_AndersonHistory`), from
            # pass 1 on; advective transport layers stay relaxed.
            fed.update(
                self.anderson.mix(z, new, w, verdict.converged if verdict is not None else None)
            )
        self.prev = new
        return fed
