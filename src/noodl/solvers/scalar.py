"""Batched scalar root finding for monotone branch laws (e.g. inverting a fan curve).

Why ``f(x, *params)`` rather than a one-argument ``f(x)``: an ``autograd.Function``'s
``backward`` only ever sees what ``forward`` saved on ``ctx``, never a closure's captured
cells, so any tensor ``f`` depends on besides ``x`` must be an explicit ``*params`` argument,
threaded through ``Function.apply``. ``FanCurve`` is written against this signature.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch.autograd.function import once_differentiable

Tensor = torch.Tensor


def _needs_autograd_boundary(params: tuple[Tensor, ...]) -> bool:
    """True when reverse-mode AD, forward-mode AD, or a functorch transform requires
    routing through `_SolveMonotone.apply` rather than the primal-only bypass."""
    grad_enabled = torch.is_grad_enabled()
    is_ft = getattr(torch._C._functorch, "is_functorch_wrapped_tensor", None)
    for p in params:
        if grad_enabled and p.requires_grad:
            return True
        if torch.autograd.forward_ad.unpack_dual(p).tangent is not None:
            return True
        if is_ft is not None and is_ft(p):
            return True
    return False


def solve_monotone(
    f: Callable[..., Tensor],
    lo: Tensor,
    hi: Tensor,
    *params: Tensor,
    tol: float = 1e-12,
    max_iter: int = 100,
    f_and_df: Callable[..., tuple[Tensor, Tensor]] | None = None,
) -> Tensor:
    """Batched root of f(x, *params), monotone in x, bracketed by [lo, hi].

    Safeguarded Newton: each iteration takes a Newton step from the current iterate using
    either the caller-supplied `f_and_df(x, *params) -> (f(x), df/dx(x))` (evaluated without
    autograd overhead) or the autograd derivative of `f` with respect to `x`; the step is
    accepted only if it lands strictly inside the current bracket, otherwise the iteration
    bisects. The bracket is updated every iteration from the sign of `f` at the current
    iterate, so it always contains the root. Differentiable in `params` by the
    implicit-function rule.
    """
    if not _needs_autograd_boundary(params):
        return _solve_monotone_primal(f, f_and_df, lo, hi, tol, max_iter, params)
    return _SolveMonotone.apply(f, f_and_df, lo, hi, tol, max_iter, *params)


def _solve_monotone_primal(f, f_and_df, lo, hi, tol, max_iter, params):
    with torch.no_grad():
        lo_c = lo.clone()
        hi_c = hi.clone()
        params_d = tuple(p.detach() for p in params)
        f_lo = f(lo_c, *params_d)
        f_hi = f(hi_c, *params_d)
        bad_sign = (torch.sign(f_lo) == torch.sign(f_hi)) & (f_lo != 0) & (f_hi != 0)
        if torch.any(bad_sign):
            bad = torch.nonzero(bad_sign).flatten().tolist()
            raise RuntimeError(
                f"solve_monotone: f(lo) and f(hi) have the same sign at batch "
                f"indices {bad}; no sign change is bracketed"
            )
        increasing = f_hi >= f_lo

        x = 0.5 * (lo_c + hi_c)
        # at_floor tracks, per batch element, whether the bracket has hit its dtype's
        # representable-value floor: no float strictly between lo_c and hi_c exists, so
        # bisecting further recomputes one of the two endpoints exactly and can never
        # narrow the bracket again. This is unavoidable well above tol=1e-12 in float32
        # (whose relative precision is ~1.2e-7) for any bracket of order-1 magnitude or
        # larger, which is the normal regime for e.g. FanCurve's flow/pressure values; it
        # is what "as converged as this dtype allows" means, and is treated as success
        # below rather than as non-convergence. Recomputed fresh each iteration below (not
        # just once) because it must reflect the *final* lo_c/hi_c when the loop exits,
        # whether by `break` or by exhausting max_iter.
        at_floor = torch.zeros_like(x, dtype=torch.bool)
        for _ in range(max_iter):
            if f_and_df is not None:
                fx, dfx = f_and_df(x, *params_d)
                fx = fx.detach()
                dfx = dfx.detach()
            else:
                x_leaf = x.detach().requires_grad_(True)
                with torch.enable_grad():
                    fx_g = f(x_leaf, *params_d)
                fx = fx_g.detach()
            above = torch.where(increasing, fx > 0, fx < 0)
            hi_c = torch.where(above, x, hi_c)
            lo_c = torch.where(above, lo_c, x)

            # Bracket width alone (once combined with at_floor below) is the sound
            # convergence test: the bracket always contains the root (by construction from
            # the sign test above), so a narrow-enough bracket guarantees x is within tol
            # of the root regardless of how f behaves near it. |f(x)| < tol is NOT a safe
            # alternative on its own: at a root of multiplicity > 1 (f'(root) == 0, e.g.
            # f(x) = x**3 - c at c = 0), f flattens out near the root, so |f(x)| can already
            # be tiny while x is still far from the root in absolute terms -- testing
            # |f| would give a spurious early exit (x ~ 1e-4 reported as converged at
            # tol 1e-12), so the test is on the bracket width.
            done = (hi_c - lo_c).abs() < tol

            mid = 0.5 * (lo_c + hi_c)
            at_floor = (mid == lo_c) | (mid == hi_c)
            if torch.all(done | at_floor):
                break

            if f_and_df is None:
                if fx_g.requires_grad:
                    with torch.enable_grad():
                        (dfx,) = torch.autograd.grad(fx_g.sum(), x_leaf)
                else:
                    dfx = torch.zeros_like(x)
            newton_x = torch.where(dfx != 0, x - fx / dfx, mid)
            inside = (newton_x > lo_c) & (newton_x < hi_c) & torch.isfinite(newton_x)
            x = torch.where(inside, newton_x, mid)

        # The loop above only ever narrows the bracket (or hits the dtype's floor), so if
        # it exhausts max_iter with some element neither within tol nor at_floor, that
        # element genuinely had budget left to make and did not use it: report it instead
        # of silently returning an under-converged x. Stays inside the enclosing
        # `no_grad` block (and this staticmethod runs with autograd tracking off
        # regardless, since it is a Function.forward), so it never touches the autograd
        # tape.
        final_width = (hi_c - lo_c).abs()
        unconverged = (final_width >= tol) & ~at_floor
        if torch.any(unconverged):
            bad = torch.nonzero(unconverged).flatten().tolist()
            widths = final_width[unconverged].tolist()
            raise RuntimeError(
                f"solve_monotone: failed to converge within max_iter={max_iter} "
                f"iterations at batch indices {bad} (bracket width(s) {widths}, "
                f"tol={tol})"
            )
    return x


class _SolveMonotone(torch.autograd.Function):
    @staticmethod
    def forward(ctx, f, f_and_df, lo, hi, tol, max_iter, *params):
        x = _solve_monotone_primal(f, f_and_df, lo, hi, tol, max_iter, params)
        ctx.save_for_backward(x, *params)
        ctx.f = f
        return x

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        x, *params = ctx.saved_tensors
        f = ctx.f

        params_req = tuple(p.detach().requires_grad_(p.requires_grad) for p in params)
        needs_grad = [p for p in params_req if p.requires_grad]
        if not needs_grad:
            return (None, None, None, None, None, None, *([None] * len(params)))

        x_req = x.detach().requires_grad_(True)
        with torch.enable_grad():
            fx = f(x_req, *params_req)
            (f_x,) = torch.autograd.grad(fx.sum(), x_req, retain_graph=True)
            weight = -grad_output / f_x
            grads = torch.autograd.grad(fx, needs_grad, grad_outputs=weight, allow_unused=True)
        it = iter(grads)
        param_grads = [next(it) if p.requires_grad else None for p in params_req]
        return (None, None, None, None, None, None, *param_grads)
