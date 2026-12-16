"""Implicit-adjoint linear solve and reachability helpers for `noodl.layers.transport`."""

from __future__ import annotations

import torch

from noodl.operators.base import SolveResult, SolverStatus
from noodl.solvers.implicit import TransposeOperator as _TransposeView
from noodl.solvers.implicit import refuse_second_order, residual_vjp
from noodl.solvers.select import solve as _solve_operator

# `_TransposeView` is `solvers.implicit.TransposeOperator`. Both `TransportLayer`'s operators
# (`AdvectionOperator`, and `ShiftedOperator` wrapping it, the implicit step's system) are
# `symmetric = False`, so `TransposeOperator.spd_certificate()` returns None for them.


def _reached_from(
    start: torch.Tensor, row: torch.Tensor, col: torch.Tensor, linked: torch.Tensor
) -> torch.Tensor:
    """`(B, m)` bool: per batch row, the indices reachable from `start` `(B, m)` along the
    edges `row[e] -> col[e]` that `linked[b, e]` keeps (`(B, nnz)`). One depth-first search
    per distinct `(start, linked)` pattern, on the host: O(m + nnz) each, whatever the depth
    of the graph, and a batch whose instances share a pattern searches it once."""
    m = start.shape[-1]
    key = torch.cat((start, linked), -1).to(torch.uint8).cpu()
    patterns, inverse = torch.unique(key, dim=0, return_inverse=True)
    rows, cols = row.cpu(), col.cpu()
    out = torch.zeros(patterns.shape[0], m, dtype=torch.bool)
    for p, pattern in enumerate(patterns.bool()):
        keep = pattern[m:]
        r, c = rows[keep], cols[keep]
        order = torch.argsort(r, stable=True)
        targets = c[order].tolist()
        bounds = torch.searchsorted(r[order], torch.arange(m + 1)).tolist()
        seen = pattern[:m].tolist()
        stack = pattern[:m].nonzero().flatten().tolist()
        while stack:
            i = stack.pop()
            for j in targets[bounds[i] : bounds[i + 1]]:
                if not seen[j]:
                    seen[j] = True
                    stack.append(j)
        out[p] = torch.tensor(seen, dtype=torch.bool)
    return out[inverse].to(start.device)


class _LinearSolve(torch.autograd.Function):
    """Differentiate a linear solve `A(params) x = rhs(params)` via the IMPLICIT ADJOINT,
    never by unrolling the forward solver's iteration: unrolling would differentiate the
    truncated iteration rather than the solution, and hold every iteration's graph.

    Forward: run `solvers.select.solve` under `no_grad`. Backward: solve the ADJOINT system
    `A(params)^T lam = grad_x` via `_TransposeView` (i.e. via `op.rmatvec`, never
    `op.matvec` -- the entire reason `rmatvec` is part of this contract), then obtain
    gradients wrt every parameter tensor by one more autograd pass through the residual
    `A(params) x - rhs(params)` evaluated at the converged `x`, weighted by `-lam`. This is
    `solvers/implicit.py`'s `_Implicit` structure, specialised to a LINEAR residual, so
    there is no fixed-point iteration to differentiate through: `A` already IS the
    residual's exact Jacobian everywhere, not just at convergence.

    Every differentiable input is passed EXPLICITLY as a `*params` tensor to `apply`, never
    captured by closure: `build_system` is a plain (non-tensor) Python callable, stored on
    `ctx` for its STRUCTURE only, and it is called AGAIN inside `backward` on the SAVED
    params (or fresh detached-and-`requires_grad_`-ed copies, for the residual pass) --
    never on tensors implicitly captured from the enclosing scope, which `backward` cannot
    see. This is `solvers/implicit.py`'s own module-docstring warning, almost verbatim,
    because it is the identical trap.

    The adjoint solve inside `backward` RAISES unconditionally on non-convergence --
    independent of whatever `on_failure` the forward call was given -- because a wrong
    gradient is worse than no gradient.

    `resolve_solver` is `None`, or a callable `batch_size -> dict`
    -- `TransportLayer._resolve_solver` bound to its layer -- called by `forward` ONCE, on
    the REAL `rhs` `build_system(*params)` already produced (never on a separate probe
    build: `build_system` runs the operator's own `boundary_forcing`, an embed/gather/
    `scatter_add_` over every edge, at the same cost order as a matvec, so a second call
    purely to learn a shape would double this layer's dominant per-solve cost). The resolved dict
    (still carrying `"method"`) is merged with `solver_kwargs` (whatever a direct caller of
    `_linear_solve` passes through verbatim, e.g. `rtol`/`max_iter` in
    `tests/layers/test_transport_sparse.py`'s own probes, which pass no `resolve_solver` at all) and
    stored UNMODIFIED on `ctx.solver_kwargs`, so `backward` -- which builds its own `op` again from
    the saved params exactly as it always has, but never re-resolves -- reads the SAME method a
    local copy, `.pop("method", "auto")`, with the same `"auto"` default a caller that resolves
    nothing at all keeps (every direct `_linear_solve` call in the test suite, unaffected). This is
    what makes a `sparse_direct` forward get a SuperLU adjoint too: the backward's transposed solve
    through `_TransposeView` runs the SAME resolved method.

    `diagnostics`, when a dict is passed, is filled by `forward` ONLY (never by
    `backward`, which has no result to report to a layer's public API) with `"linear"`:
    `{"backend", "iterations", "residual"}` from the forward solve's own `SolveResult` and
    `solve()`'s `backend_out` -- `iterations`/`residual` reduced with `.max()` over whatever
    batch shape this solve carries, since a per-instance breakdown has nowhere to go through
    a single dict entry. `iterations` is exact only when the resolved method is unpreconditioned;
    under a preconditioner it is `gmres`'s own cycle-granular count, an upper bound on the
    iteration at which the true residual actually met tolerance -- see `gmres`'s docstring for
    why. Threading a mutable dict OUT of a `torch.autograd.Function.forward` is fine: it is a
    plain (non-tensor) argument to `apply`, filled in place, never returned.
    """

    @staticmethod
    def forward(
        ctx, build_system, build_op, where, resolve_solver, solver_kwargs, diagnostics, *params
    ):
        with torch.no_grad():
            op, rhs = build_system(*params)
            resolved = (
                {}
                if resolve_solver is None
                else resolve_solver(rhs.shape[:-1].numel(), op=op, rhs=rhs)
            )
            full_kwargs = {**resolved, **solver_kwargs}
            kwargs = dict(full_kwargs)
            method = kwargs.pop("method", "auto")
            backend_out: dict = {}
            result = _solve_operator(
                op,
                rhs,
                method=method,
                on_failure="raise",
                where=where,
                backend_out=backend_out,
                **kwargs,
            )
        if diagnostics is not None:
            diagnostics["linear"] = {
                "backend": backend_out.get("backend"),
                "iterations": int(result.iterations.max()),
                "residual": float(result.residual.max()),
            }
        ctx.build_system = build_system
        ctx.build_op = build_op
        ctx.where = where
        ctx.solver_kwargs = full_kwargs
        ctx.save_for_backward(result.x, *params)
        return result.x

    @staticmethod
    def backward(ctx, grad_x):
        refuse_second_order(ctx.where, through="through this implicit linear adjoint ")
        saved = ctx.saved_tensors
        x, params = saved[0], list(saved[1:])

        def adjoint_vector():
            op = ctx.build_system(*params)[0] if ctx.build_op is None else ctx.build_op(*params)
            kwargs = dict(ctx.solver_kwargs)
            method = kwargs.pop("method", "auto")
            return _solve_operator(
                _TransposeView(op),
                grad_x,
                method=method,
                on_failure="raise",
                where=f"{ctx.where} backward (adjoint)",
                **kwargs,
            ).x

        def residual(p):
            op_p, rhs_p = ctx.build_system(*p)
            return op_p.matvec(x.detach()) - rhs_p

        return (None, None, None, None, None, None, *residual_vjp(params, residual, adjoint_vector))


def _linear_solve(
    build_system,
    where: str,
    *params,
    build_op=None,
    resolve_solver=None,
    diagnostics: dict | None = None,
    **solver_kwargs,
) -> torch.Tensor:
    return _LinearSolve.apply(
        build_system, build_op, where, resolve_solver, solver_kwargs, diagnostics, *params
    )


def _recovered_only(x: torch.Tensor) -> SolveResult:
    """The `SolveResult` of a folded layer whose every node is folded, under
    `on_failure="return"`: its state `x` (stacked) is the recovery alone, with no linear
    solve, so every instance has converged in zero iterations with zero residual."""
    batch = x.shape[:-1]
    return SolveResult(
        x=x,
        converged=torch.ones(batch, dtype=torch.bool, device=x.device),
        iterations=torch.zeros(batch, dtype=torch.int64, device=x.device),
        residual=torch.zeros(batch, dtype=x.dtype, device=x.device),
        status=torch.full(batch, int(SolverStatus.CONVERGED), dtype=torch.int64, device=x.device),
    )
