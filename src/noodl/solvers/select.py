"""method="auto" eligibility resolution and the raise/return failure boundary, on top of
solvers.iterative's pcg and gmres, plus the retained dense LU reference (`method="direct"`)
and the SciPy sparse LU reference (`method="sparse_direct"`).

solvers.iterative.pcg/gmres never raise; this is the one layer where a failed NUMERICAL solve
becomes an exception by default. `on_failure="return"` is the explicit, narrow, non-default
escape hatch for that numerical-failure case only (never applies to a backward pass -- the
implicit adjoint always raises unconditionally there, bypassing this function's on_failure
entirely). It does
NOT apply to an eligibility refusal: requesting `method="cg"` on an operator that cannot
certify SPD, or letting `method="auto"` see a batch where some but not all instances certify,
is a contract violation and raises regardless of `on_failure` -- there is no SolveResult to
return in that case, only a modelling error to report.

THE ELIGIBILITY TABLE for `method="auto"`. Read top to bottom; the first matching row wins:

  spd_certificate() mixed over the batch          -> RuntimeError (never split a batch)
  certified SPD, and sparse-direct is applicable  -> sparse_direct  (SciPy SuperLU per instance)
  certified SPD, otherwise                        -> pcg            (Jacobi-preconditioned CG)
  certificate None, or uniformly False            -> gmres          (no symmetry assumption)

"sparse-direct is applicable" is the conjunction `_auto_sparse_triplet` tests: the operator
declares the optional `assemble_sparse` member AND returns a sparse form from it, SciPy is
importable, the solve is grad-safe (not `is_grad_enabled()` with a grad-requiring input), AND
the flat batch size is at most `_SPARSE_DIRECT_MAX_BATCH` (see that constant: above it the
per-instance Python loop has lost to PCG's batched arithmetic). Every one of those is a
FALL-BACK to pcg when it fails, never a refusal: `auto` is a promise to choose a backend that
works.

WHY sparse-direct is the certified-SPD default: it was selected on evidence, per platform
(CPU + SciPy). On the reference composed model (1028 unknowns) PCG needs 168-180 iterations
per Newton step where the factorisation needs one, and sparse-direct is 1.1x to 4.6x faster
forward and 3.3x to 3.7x faster backward. The per-instance Python loop is its real cost (see
`_sparse_direct`), which is why the rule DOES carry an ensemble threshold
(`_SPARSE_DIRECT_MAX_BATCH`) and why a batched vendor backend stays admissible: it would
replace the loop, not the algorithm. Measurements and how to reproduce them:
see docs/project/design/solvers.md#sparse-direct-versus-pcg.
"""

from __future__ import annotations

import warnings

import torch

from noodl._broadcast import broadcast_shapes
from noodl.operators.base import SolveResult, SolverStatus
from noodl.solvers.iterative import _csc_batch_iter, gmres, pcg

Tensor = torch.Tensor

# The largest FLAT batch (product of the leading dims of `b`) for which `method="auto"` still
# routes a certified-SPD, sparse-capable operator to sparse-direct. Above it, `auto` uses PCG.
#
# Re-measured after adding shared-pattern CSC construction (`_csc_batch_iter`) and symmetric
# SPD ordering (`permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0`): on CPU the composed
# Kirchhoff benchmark (1028 unknowns) stays clearly ahead through B=128 (0.68x forward, 0.91x
# backward vs PCG) and ties on forward at B=256 (0.98x). See docs/project/design/solvers.md.
_SPARSE_DIRECT_MAX_BATCH = 128

# Transport layers solve non-symmetric advection systems (`spd=False`, no `MMD_AT_PLUS_A`
# ordering), where batched GMRES overtakes the per-instance SuperLU loop much earlier than
# PCG does on SPD Kirchhoff systems. Keeping transport's cap separate at 32 avoids regressing
# large-batch single-species transport solves while letting SPD Kirchhoff use 128.
_TRANSPORT_SPARSE_DIRECT_MAX_BATCH = 32

# Set once, the first time `auto` falls back to PCG for the ONE reason that is an environment
# fault rather than a modelling fact: a certified-SPD operator offered a sparse form, the
# batch was within the threshold, the solve was grad-safe, and SciPy -- the `noodl-physics[sparse]`
# extra -- was the only thing missing. Warning on EVERY such solve would be unusable noise on
# a machine that simply has not installed the extra, and PCG is a correct answer; warning
# never at all leaves a user silently on the slower path with `diagnostics["backend"]`
# as the only signal. Once per process is the compromise. It is module state rather than a
# `warnings`-module filter because `warnings.warn`'s own "once" registry is keyed on the
# message and can be reset out from under us by `catch_warnings`.
_WARNED_SPARSE_DIRECT_NEEDS_SCIPY = False

# The same once-per-process bookkeeping for the transport layer's own "auto" (see
# `transport_solver_kwargs`): its one environment-fault fall-back, SciPy absent.
_WARNED_AUTO_NEEDS_SCIPY = False


def scipy_importable() -> bool:
    """Whether ``scipy.sparse.linalg`` can be imported right now.

    This is the one SciPy probe every automatic backend choice in the package uses (the
    sparse LU needs it). It is lazy and per call, never cached: after the first import it is
    a ``sys.modules`` lookup costing microseconds, and a cached answer would be wrong for the
    one case it exists to detect, a process that can or cannot import SciPy.
    """
    try:
        import scipy.sparse.linalg  # noqa: F401
    except ImportError:
        return False
    return True


def _describe_uncertified(op, cert: Tensor, where: str) -> str:
    """Message fragment naming which instances fail to certify SPD, and why.

    Prefers `op.spd_diagnosis()` (present on GraphLaplacianOperator, absent elsewhere) to name
    the actual negative-slope edges or ungrounded interior nodes per failing instance; falls
    back to the generic "instances {bad} do not certify SPD" when the operator has no
    `spd_diagnosis` (e.g. the test-only `_FakeOperator`, or any future non-diagnosing operator).
    """
    bad = torch.nonzero(~cert.reshape(-1), as_tuple=False).flatten().tolist()
    diagnose = getattr(op, "spd_diagnosis", None)
    if diagnose is None:
        return f"instances {bad} do not certify SPD"
    lines = []
    for rec in diagnose():
        if rec["reason"] == "negative_slope":
            lines.append(f"instance {rec['instance']}: negative slope on edges {rec['edges']}")
        else:
            lines.append(f"instance {rec['instance']}: ungrounded interior nodes {rec['nodes']}")
    return "; ".join(lines) if lines else f"instances {bad} do not certify SPD"


def _direct(A: Tensor, b: Tensor) -> SolveResult:
    """LU solve of the assembled operator with PER-INSTANCE singularity status.

    torch.linalg.solve raises for the whole batch if any one instance is singular, which is
    a failure that cannot be attributed to an instance. lu_factor_ex reports singularity per
    instance through `info` instead, so no identity substitution is needed.

    `converged` HERE MAKES NO RESIDUAL CLAIM: it is `finite & ~singular`, so a factorisation
    that returns a finite answer is reported CONVERGED whatever its residual, and `residual`
    is informational rather than a gate (unlike `pcg`/`gmres`, where convergence IS a
    residual test). LU is backward stable, so the residual is genuinely ~0 wherever the
    factorisation succeeds; what the caller does not get is a forward-accuracy guarantee on
    an ill-conditioned system. `_sparse_direct` shares this contract, and since it is
    the default for small certified batches it is the SHIPPED failure signature: a badly-conditioned
    certified system that PCG would have reported as MAX_ITER or BREAKDOWN now returns a finite,
    backward-stable, forward-inaccurate answer marked CONVERGED, and Newton's own residual test will
    not catch it either.
    """
    dtype = torch.result_type(A, b)
    batch = broadcast_shapes(A.shape[:-2], b.shape[:-1])
    m = A.shape[-1]
    A_b = A.to(dtype=dtype).expand(*batch, m, m)
    b_b = b.to(dtype=dtype).expand(*batch, m)
    LU, pivots, info = torch.linalg.lu_factor_ex(A_b)
    singular = info != 0  # (...,) per instance; info>0 = zero pivot
    x = torch.linalg.lu_solve(LU, pivots, b_b.unsqueeze(-1)).squeeze(-1)
    x = torch.where(singular.unsqueeze(-1), torch.zeros_like(x), x)
    r = torch.einsum("...ij,...j->...i", A_b, x) - b_b
    b_norm = torch.linalg.vector_norm(b_b, dim=-1)
    residual = torch.linalg.vector_norm(r, dim=-1) / b_norm.clamp_min(torch.finfo(dtype).tiny)
    residual = torch.where(b_norm > 0, residual, torch.zeros_like(residual))
    finite = torch.isfinite(x).all(dim=-1)
    converged = finite & ~singular
    status = torch.where(
        converged,
        torch.full_like(info, int(SolverStatus.CONVERGED)),
        torch.full_like(info, int(SolverStatus.SINGULAR)),
    )
    return SolveResult(
        x=x,
        converged=converged,
        iterations=torch.ones(info.shape, dtype=torch.int64, device=info.device),
        residual=residual,
        status=status.to(torch.int64),
    )


def _sparse_triplet(op):
    """`op.assemble_sparse()` if the operator declares the optional member, else None."""
    assemble_sparse = getattr(op, "assemble_sparse", None)
    return assemble_sparse() if assemble_sparse is not None else None


def _auto_sparse_triplet(op, b: Tensor):
    """The COO triplet `method="auto"` should factorise for a CERTIFIED-SPD operator, or
    `None` to stay on PCG. Never raises: every "no" here is a fall-back, not a refusal.

    This is where the sparse-direct default lives. `auto` is a promise to pick a
    backend that works, so each of the five ways sparse-direct can be inapplicable makes it
    return None and leaves `solve` on the Krylov path it had before:

    1. the flat batch exceeds `_SPARSE_DIRECT_MAX_BATCH` -- a PERFORMANCE fall-back rather
       than a capability one (sparse-direct would answer correctly, just slower), justified
       at that constant. It is checked first because it is the cheapest of the
       five and, unlike the others, it is a property of this call rather than of the
       environment;
    2. the operator does not declare `assemble_sparse` (the member is OPTIONAL);
    3. the solve is not grad-safe -- grad mode is on AND some input requires grad -- so a
       non-differentiable backend would silently detach the answer. Both layer paths solve
       under `no_grad`, so this is the non-differentiable-`solve`-with-learnable-elements
       case and a handful of direct callers, not the implicit adjoint;
    4. the operator declares the member but has no sparse form to give (returns None);
    5. SciPy is not importable (it is an OPTIONAL extra, `noodl-physics[sparse]` -- an explicit
       `method="sparse_direct"` raises ImportError, but `auto` must not).

    ORDER MATTERS, and 5 is deliberately last even though it is the cheapest test after 1.
    Reaching it means every OTHER condition held, which is exactly the predicate the
    once-per-process warning needs: "this solve would have been factorised if the extra were
    installed". Testing SciPy earlier would make that indistinguishable from the fall-backs
    that are modelling facts, which must never warn -- telling someone to install SciPy for
    an operator that has no sparse form to give would be wrong advice. The price is that a
    SciPy-less installation assembles a COO triplet per solve and discards it; that is one
    O(edges) vectorised expression against a PCG solve of ~170 matvecs, so well under 1%.

    The SciPy import is repeated per solve rather than cached in a module global. After the
    first one it is a `sys.modules` lookup costing microseconds against a solve costing
    milliseconds, and a cached answer would be wrong for exactly the case the fall-back
    exists for (a process that can or cannot import scipy is not a property this module gets
    to memoise -- and it would make the behaviour untestable without process isolation).
    """
    global _WARNED_SPARSE_DIRECT_NEEDS_SCIPY

    if broadcast_shapes(op.shape[:-2], b.shape[:-1]).numel() > _SPARSE_DIRECT_MAX_BATCH:
        return None
    if getattr(op, "assemble_sparse", None) is None:
        return None
    grad_on = torch.is_grad_enabled()
    if grad_on and b.requires_grad:
        return None
    triplet = _sparse_triplet(op)
    if triplet is None:
        return None
    if grad_on and triplet[2].requires_grad:
        return None
    if not scipy_importable():
        if not _WARNED_SPARSE_DIRECT_NEEDS_SCIPY:
            _WARNED_SPARSE_DIRECT_NEEDS_SCIPY = True
            # `stacklevel=2` points at `solve`, the nearest frame that means anything: this
            # sits under `solve` under `newton` under a layer, so no fixed depth reaches the
            # user's own call site. The message is therefore self-contained, and
            # `diagnostics["backend"]` is the per-solve, non-noisy answer.
            warnings.warn(
                "noodl: method='auto' would have factorised this certified-SPD system "
                "with SciPy's sparse LU, but scipy could not be imported, so it fell back "
                "to preconditioned CG. The answer is correct; it is roughly 4.6x slower at "
                "small ensembles. Install the extra to get the documented default: "
                "pip install noodl-physics[sparse]. This warning is issued once per process; "
                "KirchhoffLayer.solve's diagnostics['backend'] reports the backend that "
                "actually ran on every solve.",
                RuntimeWarning,
                stacklevel=2,
            )
        return None
    return triplet


def transport_solver_kwargs(
    linear_solver: str,
    batch_size: int,
    *,
    op=None,
    rhs: Tensor | None = None,
    layer_name: str = "transport",
) -> dict:
    """The keywords ``solve`` should see for a transport layer's ``linear_solver``:
    ``method``, ``preconditioner`` and ``restart``.

    A transport layer resolves its choice PER SOLVE, for every linear solve it runs: the
    steady solve, the implicit and trapezoidal steps, their ``on_failure="return"``
    early-return paths, and (through the kwargs the differentiable solve saves) the backward
    adjoint too. This is a SEPARATE "auto" from ``solve``'s own certified-SPD policy above,
    scoped to the transport layer's advection operators (non-symmetric, so never CG).
    ``batch_size`` is ``rhs.shape[:-1].numel()``, the flat instance count this solve is about
    to run at; ``op`` and ``rhs``, when given, are the just-built operator and right-hand
    side and are used ONLY to decide whether ``"auto"`` may factorise under grad (hazard 2
    below); no solve reads them here.

    ``"auto"`` (docs/project/design/solvers.md#transport-solver-choice) resolves to
    ``method="sparse_direct"`` when ``batch_size <= _TRANSPORT_SPARSE_DIRECT_MAX_BATCH`` and
    to plain ``gmres`` above it.
    ``gmres_jacobi`` and ``gmres_ilu`` are never chosen by ``auto``: the benchmark found
    ``gmres_ilu`` the clear loser at every ensemble measured (its per-instance ILU
    factorisation, paid on both the forward and the backward pass, dominates) and the
    gmres-versus-gmres_jacobi ordering ambiguous. An explicit ``"gmres"`` resolves to plain
    gmres whatever the batch size.

    Two hazards ``"auto"`` handles before it can return ``sparse_direct``; both fall back to
    plain ``gmres`` and neither raises, since ``auto`` promises a backend that works:

    1. SciPy absent (the optional ``noodl-physics[sparse]`` extra): ``auto`` falls back and
       warns ONCE per process (``_WARNED_AUTO_NEEDS_SCIPY``), because a per-solve warning at
       this default's every-step call frequency would be unusable noise.
    2. A grad-requiring ``on_failure="return"`` solve. The differentiable forward resolves
       ``"auto"`` inside ``torch.no_grad()`` (and the backward reuses what the forward
       picked), so grad mode is off there and the hazard cannot fire on that path. The
       ``on_failure="return"`` early-return paths call this OUTSIDE any ``no_grad``: an
       explicit ``sparse_direct`` would raise there whenever grad mode is on and the rhs or
       the operator's sparse values require grad, an eligibility refusal that
       ``on_failure="return"`` would not catch. So in that case ``auto`` falls back to
       ``gmres`` silently (a routing fact about this solve, not an environment fault).

    ``"gmres_jacobi"`` and ``"gmres_ilu"`` resolve to ``method="gmres"`` with a real
    preconditioner (``"jacobi"``, or SciPy's incomplete LU of ``op.assemble_sparse()`` per
    instance); the backend is still ``"gmres"``. ``"sparse_direct"`` and ``"direct"`` pass
    straight through.
    """
    if linear_solver == "gmres_jacobi":
        return {"method": "gmres", "preconditioner": "jacobi", "restart": 30}
    if linear_solver == "gmres_ilu":
        return {"method": "gmres", "preconditioner": "ilu", "restart": 30}
    if linear_solver == "gmres":
        return {"method": "gmres", "preconditioner": None, "restart": 30}
    if linear_solver == "auto":
        if batch_size <= _TRANSPORT_SPARSE_DIRECT_MAX_BATCH and _transport_auto_sparse_direct_ok(
            op, rhs, layer_name
        ):
            return {"method": "sparse_direct", "preconditioner": None, "restart": 30}
        return {"method": "gmres", "preconditioner": None, "restart": 30}
    return {"method": linear_solver, "preconditioner": None, "restart": 30}


def _transport_auto_sparse_direct_ok(op, rhs: Tensor | None, layer_name: str) -> bool:
    """Whether a transport layer's ``"auto"`` may resolve to ``sparse_direct`` right now:
    the two hazards in `transport_solver_kwargs`, hazard 2 first (cheaper: no import, and
    usually a no-op because ``op``/``rhs`` are ``None`` or grad is disabled), hazard 1
    second. Within hazard 2, ``rhs.requires_grad`` is tested before ``assemble_sparse()``
    is called: a plain attribute read against a real sparse assembly.
    """
    global _WARNED_AUTO_NEEDS_SCIPY
    if op is not None and rhs is not None and torch.is_grad_enabled():
        if rhs.requires_grad:
            return False
        values_require_grad = False
        assemble_sparse = getattr(op, "assemble_sparse", None)
        if assemble_sparse is not None:
            triplet = assemble_sparse()
            values_require_grad = triplet is not None and bool(triplet[2].requires_grad)
        if values_require_grad:
            return False
    if not scipy_importable():
        if not _WARNED_AUTO_NEEDS_SCIPY:
            _WARNED_AUTO_NEEDS_SCIPY = True
            warnings.warn(
                f"noodl: TransportLayer '{layer_name}' linear_solver='auto' would have "
                f"factorised this solve with SciPy's sparse LU (batch size at or under "
                f"{_TRANSPORT_SPARSE_DIRECT_MAX_BATCH}), but scipy could not be imported, so it "
                f"fell back to plain gmres. The answer is correct; it is slower at small "
                f"batches (see benchmarks/transport_solver_bench.py). Install "
                f"the extra to get the documented default: pip install noodl-physics[sparse]. "
                f"This warning is issued once per process; diagnostics['linear']"
                f"['backend'] reports the backend that actually ran on every solve.",
                RuntimeWarning,
                # warn <- transport_solver_kwargs <- the layer's `_resolve_solver` <- its caller
                stacklevel=4,
            )
        return False
    return True


def _sparse_direct(op, b: Tensor, where: str, triplet=None, *, spd: bool = False) -> SolveResult:
    """SciPy sparse LU (SuperLU) of `op.assemble_sparse()`, PER INSTANCE, with per-instance
    singularity status -- the sparse-direct reference path.

    KNOWN LIMITATION, and the reason a vendor backend stays open (a vendor sparse-direct path
    stays admissible and would be selected on evidence, per platform): the
    factorisation is a PYTHON LOOP over the flat batch. SciPy's SuperLU bindings factor one
    matrix at a time and have no batched entry point, so an ensemble of `N` realisations
    costs `N` independent `splu` calls with `N` round trips through the interpreter. That is
    exactly the cost this backend was added to MEASURE; a cuDSS/MKL-style batched vendor
    backend would replace the loop rather than the algorithm, and nothing above this function
    would change.

    The batch is flattened once, not instance by instance: `row`/`col` are shared across the
    whole batch by the `SparseAssembling` contract, so only `values[i]` changes between
    iterations and the index arrays are converted to NumPy exactly once.

    SciPy is a DEV dependency of this project, so both imports are LAZY and inside this
    function: an installation without SciPy must be able to import `noodl.solvers` and use
    every other backend, and must get an `ImportError` naming scipy (not a bare
    `ModuleNotFoundError` from somewhere inside a solve) if it asks for this one.

    NOT DIFFERENTIABLE: the solve leaves torch entirely, so `x` carries no autograd history.
    Rather than return a silently detached tensor, this refuses when grad mode is on AND some
    input actually requires grad. Both layer paths reach it under `torch.no_grad`
    (`layers.transport._LinearSolve.forward` and `solvers.implicit._Implicit.forward`/
    `.backward`), so a differentiable `KirchhoffLayer.solve` configured with
    `linear_solver="sparse_direct"` is unaffected: its gradients come from the implicit
    adjoint, which never differentiates through the linear solver's own arithmetic.

    `converged` makes no residual claim here either -- `finite & ~singular`, with `residual`
    informational. See `_direct`, which states the contract and what it means now that this
    backend is the default for small certified batches.
    """
    try:
        import scipy.sparse
        import scipy.sparse.linalg
    except ImportError as exc:
        raise ImportError(
            f"{where}: method='sparse_direct' requires scipy (scipy.sparse and "
            f"scipy.sparse.linalg), which could not be imported: {exc}. Install scipy, or "
            f"use method='auto', 'cg', 'gmres' or 'direct'."
        ) from exc

    k_shared = 1
    if triplet is None:
        shared_fn = getattr(op, "assemble_sparse_shared", None)
        shared = shared_fn() if shared_fn is not None else None
        if shared is not None:
            row, col, values, k_shared = shared
        else:
            # Not pre-fetched by the "auto" branch, so this is an EXPLICIT method="sparse_direct":
            # an operator with no sparse form is a caller error here, not a reason to fall back.
            assemble_sparse = getattr(op, "assemble_sparse", None)
            triplet = _sparse_triplet(op)
            if triplet is None:
                reason = (
                    "returned None" if assemble_sparse is not None else "has no assemble_sparse"
                )
                raise ValueError(
                    f"{where}: method='sparse_direct' requires op.assemble_sparse() to return a "
                    f"(row, col, values) COO triplet, but this operator {reason}"
                )
            row, col, values = triplet
    else:
        row, col, values = triplet
    if torch.is_grad_enabled() and (b.requires_grad or values.requires_grad):
        raise RuntimeError(
            f"{where}: method='sparse_direct' is not differentiable (the factorisation and "
            f"solve happen in SciPy, outside autograd) but grad mode is enabled and an input "
            f"requires grad; refusing rather than returning a silently detached answer. Solve "
            f"under torch.no_grad(), or use method='auto', 'cg' or 'direct'."
        )

    out_dtype = torch.result_type(values, b)
    m = int(b.shape[-1])
    m_block = m // k_shared
    nnz = int(row.shape[-1])
    batch = broadcast_shapes(values.shape[:-1], b.shape[:-1])
    # The flat instance count is computed, never inferred with a -1: a system with zero
    # unknowns (every node of a network is a boundary node -- the CONTAM parallel-combination
    # fixtures are exactly that) has m = 0 AND nnz = 0, and `reshape(-1, 0)` is ambiguous
    # rather than empty.
    n_flat = int(batch.numel())
    values_flat = values.expand(*batch, nnz).reshape(n_flat, nnz)
    b_flat = b.expand(*batch, m).reshape(n_flat, m)

    # SuperLU has single- and double-precision kernels only; anything narrower is factorised
    # in float64 and cast back, which is strictly better than refusing (and than silently
    # truncating the factorisation to a dtype SciPy would have rejected outright).
    work_dtype = out_dtype if out_dtype in (torch.float32, torch.float64) else torch.float64
    row_np = row.detach().cpu().numpy()
    col_np = col.detach().cpu().numpy()
    values_np = values_flat.detach().cpu().to(work_dtype).numpy()
    b_np = b_flat.detach().cpu().to(work_dtype).numpy()
    x_np = b_np.copy()
    singular_flat = torch.zeros(n_flat, dtype=torch.bool)

    use_spd_ordering = spd and m_block >= 16

    def _factor_and_solve(A_i, rhs_i):
        try:
            if use_spd_ordering:
                # Certified SPD matrices need no partial pivoting and get ~2.2x less fill-in
                # under symmetric minimum-degree ordering (`MMD_AT_PLUS_A`). Skip for tiny
                # systems (`m_block < 16`) where fill-in is negligible and default ordering
                # has lower overhead. Fall back to default pivoting if SuperLU hits a
                # near-singular pivot before declaring singularity.
                try:
                    lu = scipy.sparse.linalg.splu(
                        A_i, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0
                    )
                except RuntimeError:
                    lu = scipy.sparse.linalg.splu(A_i)
            else:
                lu = scipy.sparse.linalg.splu(A_i)
        except RuntimeError:
            # SuperLU reports an exactly singular factor by raising, for THIS instance only;
            # its siblings are independent matrices and are still solved (per-instance
            # status, never a whole-batch abort).
            return None
        if k_shared > 1:
            return lu.solve(rhs_i.reshape(k_shared, m_block).T).T.reshape(m)
        return lu.solve(rhs_i)

    # `m == 0` is a system with no unknowns: already solved, and SuperLU has nothing to
    # factorise. The empty `x_np` below IS the unique solution, and the residual machinery
    # that follows reports it as converged with a zero residual, exactly as pcg did.
    for i, A_i in enumerate(_csc_batch_iter(row_np, col_np, values_np, m_block, scipy.sparse)):
        sol = _factor_and_solve(A_i, b_np[i])
        if sol is None:
            singular_flat[i] = True
            x_np[i] = 0.0
        else:
            x_np[i] = sol

    x = torch.from_numpy(x_np).to(device=b.device, dtype=out_dtype).reshape(*batch, m)
    singular = singular_flat.to(b.device).reshape(batch)
    # Residual through the operator's OWN action rather than a re-assembled matrix: same
    # definition as `_direct`'s (relative, zero for a zero right-hand side), one matvec
    # instead of an (..., m, m) einsum, and it cannot drift from the operator being solved.
    b_out = b.to(dtype=out_dtype).expand(*batch, m)
    r = op.matvec(x).to(dtype=out_dtype) - b_out
    b_norm = torch.linalg.vector_norm(b_out, dim=-1)
    residual = torch.linalg.vector_norm(r, dim=-1) / b_norm.clamp_min(torch.finfo(out_dtype).tiny)
    residual = torch.where(b_norm > 0, residual, torch.zeros_like(residual))
    finite = torch.isfinite(x).all(dim=-1)
    converged = finite & ~singular
    status = torch.where(
        converged,
        torch.full(batch, int(SolverStatus.CONVERGED), dtype=torch.int64, device=b.device),
        torch.full(batch, int(SolverStatus.SINGULAR), dtype=torch.int64, device=b.device),
    )
    return SolveResult(
        x=x,
        converged=converged,
        iterations=torch.ones(batch, dtype=torch.int64, device=b.device),
        residual=residual,
        status=status,
    )


_METHODS = ("auto", "cg", "gmres", "direct", "sparse_direct")
_ON_FAILURE = ("raise", "return")

# `preconditioner`'s DEFAULT differs by backend: pcg's is `"jacobi"`, gmres's is `None`. One
# shared literal default could not represent both, so the public default is this private
# sentinel instead -- meaning "the caller did not mention `preconditioner` at all", resolved
# per backend just below. An explicitly passed value (including the literal string
# `"jacobi"` passed to a gmres-routed call) is always honoured verbatim; only the UNSET case
# is backend-dependent.
_PRECONDITIONER_UNSET = object()


def solve(
    op,
    b: Tensor,
    *,
    method: str = "auto",
    on_failure: str = "raise",
    where: str = "solve",
    rtol: float = 1e-10,
    atol: float = 0.0,
    max_iter: int | None = None,
    x0: Tensor | None = None,
    preconditioner: str | None = _PRECONDITIONER_UNSET,
    restart: int = 30,
    backend_out: dict | None = None,
) -> SolveResult:
    """Resolve `method="auto"` per the eligibility table (see the module docstring), or honour
    an explicit method, then apply the raise/return boundary on the NUMERICAL outcome.

    Accepts the explicit union of backend keyword arguments -- `rtol`, `atol`, `max_iter`,
    `x0` (both pcg and gmres), `preconditioner` (pcg AND gmres), `restart`
    (gmres only) -- and forwards to the chosen backend only the ones it accepts, silently
    dropping the rest (no `**kw`, so `solve(op_nonsym, b, preconditioner="jacobi")` cannot
    raise `TypeError` from a backend). `method="direct"` and `method="sparse_direct"` accept and
    ignore all of them.

    `preconditioner` left UNSPECIFIED resolves to `"jacobi"` for pcg and to
    `None` for gmres (`method="auto"`/`"gmres"` run plain gmres by default). An EXPLICIT
    `preconditioner` -- including the literal string `"jacobi"` -- is honoured for whichever backend
    actually runs, gmres included: this is what makes `TransportLayer`'s
    `"gmres_jacobi"`/`"gmres_ilu"` possible at all. `preconditioner="ilu"` on a gmres-routed solve
    requires `op.assemble_sparse()` and SciPy, exactly like `method="sparse_direct"` does, and
    raises `ValueError` by name for either missing piece -- it was asked for explicitly, so this is
    a refusal, never a fall-back (that check lives in `gmres`'s own `"ilu"` preconditioner builder,
    which this function does not duplicate).

    `method="sparse_direct"` is the sparse-direct reference: SciPy SuperLU
    of `op.assemble_sparse()`, per instance. It is a DIRECT method, so it makes no SPD or
    symmetry assumption and never consults the certificate; it requires the optional
    `assemble_sparse` member (`ValueError` otherwise) and SciPy (`ImportError` otherwise);
    and it is not differentiable (see `_sparse_direct`).

    `backend_out`, when a dict is passed, is filled with `{"backend": name}` naming the
    backend that actually RAN -- one of "sparse_direct", "pcg", "gmres", "direct" -- as
    distinct from the `method` that was requested. Since the `"auto"` default is conditional
    on runtime predicates (SciPy's presence, the batch size, grad-safety) the two genuinely
    differ, and nothing else exposes which way a given solve went: `linear_iterations` is an
    indirect signal (1 vs ~170) and there is no other. It is an out-parameter rather than a
    field on `SolveResult` so that the result type -- which every backend constructs and
    every caller unpacks -- is unchanged. It is written only once a backend has been chosen,
    so an ELIGIBILITY REFUSAL leaves it untouched: there is no backend behind a refusal.
    """
    if method not in _METHODS:
        raise ValueError(f"{where}: unknown method {method!r}; expected one of {_METHODS}")
    if on_failure not in _ON_FAILURE:
        raise ValueError(
            f"{where}: unknown on_failure {on_failure!r}; expected one of {_ON_FAILURE}"
        )

    # Resolve the shared `preconditioner` kwarg to each backend's OWN default when the
    # caller left it unspecified -- see `_PRECONDITIONER_UNSET`'s own comment. An explicit
    # value (any value other than the sentinel, `None` included) is passed through verbatim
    # to whichever backend runs.
    pcg_preconditioner = "jacobi" if preconditioner is _PRECONDITIONER_UNSET else preconditioner
    gmres_preconditioner = None if preconditioner is _PRECONDITIONER_UNSET else preconditioner

    if method == "cg":
        cert = op.spd_certificate()
        if cert is None:
            raise RuntimeError(
                f"{where}: method='cg' requested explicitly but this operator's "
                f"spd_certificate() is None (it cannot certify SPD at all); refusing "
                f"rather than returning a plausible wrong answer."
            )
        if not bool(torch.all(cert)):
            raise RuntimeError(
                f"{where}: method='cg' requested explicitly but "
                f"{_describe_uncertified(op, cert, where)}; refusing rather than returning a "
                f"plausible wrong answer."
            )
        backend = "pcg"
        result = pcg(
            op,
            b,
            rtol=rtol,
            atol=atol,
            max_iter=max_iter,
            preconditioner=pcg_preconditioner,
            x0=x0,
        )
    elif method == "gmres":
        backend = "gmres"
        result = gmres(
            op,
            b,
            rtol=rtol,
            atol=atol,
            max_iter=max_iter,
            restart=restart,
            x0=x0,
            preconditioner=gmres_preconditioner,
        )
    elif method == "direct":
        A = op.assemble()
        if A is None:
            raise ValueError(f"{where}: method='direct' requires op.assemble() to return a matrix")
        backend = "direct"
        result = _direct(A, b)
    elif method == "sparse_direct":
        backend = "sparse_direct"
        result = _sparse_direct(op, b, where)
    else:  # method == "auto"
        cert = op.spd_certificate()
        all_ok = cert is not None and bool(torch.all(cert))
        if cert is not None and not all_ok and bool(torch.any(cert)):
            raise RuntimeError(
                f"{where}: method='auto' refuses to split the batch; "
                f"{_describe_uncertified(op, cert, where)} while other instances certify. "
                f"Certify all instances, or pass an explicit method."
            )
        if all_ok:
            # Decided on the measurement in this module's docstring: a certified-SPD operator that
            # can hand over a sparse form is factorised rather than iterated, up to
            # `_SPARSE_DIRECT_MAX_BATCH` instances. `_auto_sparse_triplet` returns None -- and never
            # raises -- whenever that is not applicable, which is what keeps every other
            # certified-SPD operator, every SciPy-less installation, and every larger ensemble on
            # PCG.
            triplet = _auto_sparse_triplet(op, b)
            if triplet is not None:
                backend = "sparse_direct"
                result = _sparse_direct(op, b, where, triplet, spd=True)
            else:
                backend = "pcg"
                result = pcg(
                    op,
                    b,
                    rtol=rtol,
                    atol=atol,
                    max_iter=max_iter,
                    preconditioner=pcg_preconditioner,
                    x0=x0,
                )
        else:
            # cert is None (cannot certify at all) or cert is uniformly False (no instance
            # is eligible for cg, so there is nothing to split off): both route to gmres,
            # which makes no symmetry or SPD assumption to violate. rmatvec, if this
            # operator declares one, is reserved for the adjoint and is never called here.
            backend = "gmres"
            result = gmres(
                op,
                b,
                rtol=rtol,
                atol=atol,
                max_iter=max_iter,
                restart=restart,
                x0=x0,
                preconditioner=gmres_preconditioner,
            )

    # After the branches, so every path that reaches here has actually chosen and run a
    # backend; the raises above (unknown method, eligibility refusal, no assembled matrix)
    # leave `backend_out` untouched.
    if backend_out is not None:
        backend_out["backend"] = backend

    if on_failure == "raise":
        return result.raise_on_failure(where)
    return result
