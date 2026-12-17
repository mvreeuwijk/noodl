"""Implicit differentiation of a converged fixed point.

A fixed-point iteration z_{k+1} = G(z_k, theta) that is differentiated by UNROLLING returns
the derivative of the truncated iteration, whose error is O(rho^passes) counted from the
START state and is tied to nothing the caller controls: a primal that starts at (or near) the
fixed point stops after one (or two) passes and returns one pass's derivative. This module
differentiates the converged interface equations instead. With `new = S(z*, theta)` the pass
at the fixed point and `G = F o S` (F reads the next iterate from `new`),

    d new / d theta = S_theta + S_z (I - G_z)^{-1} G_theta,

so for a cotangent g on `new` the parameter gradient is S_theta^T g + G_theta^T v with
(I - G_z^T) v = S_z^T g. `differentiate_fixed_point` runs ONE differentiable pass at z*,
wraps its outputs in an identity `autograd.Function` whose backward solves that small system
by GMRES (`solvers.iterative.gmres`, on the flattened interface, with its own residual
check) and hands autograd the cotangent g on the outputs AND the cotangent v on `z_next`,
which the ordinary backward pass through the retained single-pass graph turns into exactly
those two terms. Memory is one pass, independent of the pass count.

The `pass_fn` contract, in full, because two of its rules are traps:

* `pass_fn(z)` returns `(outputs, z_next)`. `outputs` is EVERY tensor the caller will hand on
  that depends on `z`, flattened in a fixed order; `z_next` is the next iterate as read from
  those outputs, the same length and the same SHAPES as `z`. An entry of `z_next` may be an
  entry of `outputs` itself (the identity read), a slice or reshape of one, or any other
  function of them.
* **Every entry of `z_next` must be RECOMPUTED by the pass.** Handing back the leaf `z[j]`
  unchanged -- the obvious way to express "this interface entry is prescribed, the pass never
  updates it" -- puts a unit row in `G_z`, which makes `I - G_z` singular and the adjoint
  solve fail with the non-convergence error below. A prescribed entry is not an unknown of
  the interface equations at all: `z_j = z_j` determines nothing. Keep it OUT of `z_star`, or
  hand it back detached from `z` (the original graph-free tensor), which leaves a zero row
  where the identity would have been and is exactly right.
* The returned outputs are VIEWS of the pass's own tensors (an identity `autograd.Function`).
  A caller reassembling state dicts from them must not write into them in place: that would
  mutate the pass's graph under autograd and trip its version counter at backward time, or
  silently alias a tensor the caller still owns. Copy first if a buffer must be written.

`batch_shape` lets the adjoint solve one independent GMRES system per batch instance
instead of one system flattened over the whole interface, which is only correct when instances
do NOT couple through the pass -- see `differentiate_fixed_point`'s own docstring for the
precondition this places on the CALLER, not something this utility can verify from shapes alone.

The derivation in full. Let z*(theta) solve z = G(z, theta) and write the
pass's whole output as new = S(z*(theta), theta), with z_next = G(z, theta) whatever part of
the pass produced it. Then

    d new/d theta = S_theta + S_z dz*/d theta,   dz*/d theta = (I - G_z)^{-1} G_theta,

so for a cotangent g,

    g^T d new/d theta = g^T S_theta + [(I - G_z^T)^{-1} S_z^T g]^T G_theta
                      = g^T S_theta + v^T G_theta,   (I - G_z^T) v = S_z^T g.

`backward` therefore needs three VJPs of the retained pass graph: `S_z^T g` (the outputs
against the interface leaves) for the right-hand side, `G_z^T w` (z_next against the leaves)
for the GMRES operator, and then `g^T S_theta + v^T G_theta`, which it does NOT compute
itself -- it returns g as the cotangent on the `outputs` inputs and v as the cotangent on the
`z_next` inputs of the Function, and autograd's own backward pass accumulates both through
the one graph to every parameter. The graph's only other terminals, the interface leaves z,
are detached from theta by construction, so nothing else escapes.

That last step is why `z_next` is an input of the Function rather than something `backward`
projects onto the outputs. It is tempting to write the second term as (F^T v)^T S_theta with
F the read of the next iterate out of `new`, and to evaluate F^T v as one more VJP of z_next
against outputs. That is WRONG in general, and wrong in precisely the case this module
exists for: when one output was computed FROM another (a Gauss-Seidel sweep, where the
second subsystem is solved with the first's new value), `torch.autograd.grad(z_next, outputs,
v)` propagates v along that inter-output edge as well, so the read picks up a term that
autograd then applies S_theta^T to a second time. Measured on x = (y + a)/2 followed by
y = (x + b)/2 at its fixed point, that construction returns dx*/da = 5/6 against a true 2/3.
Returning v on `z_next` has no such failure mode: where z_next IS an outputs entry, autograd
sums the two cotangents at the shared node (a selection, which is what F really is), and
where z_next was read out of the outputs by some other computation, that read's own VJP is
part of the same backward pass.
"""

from __future__ import annotations

from collections.abc import Callable, MutableMapping, Sequence

import torch
from torch import Tensor

from noodl.solvers.implicit import refuse_second_order
from noodl.solvers.iterative import gmres

__all__ = ["differentiate_fixed_point"]


def _flatten(tensors: Sequence[Tensor], n_batch: int = 0) -> Tensor:
    """Concatenate every tensor's trailing dims into one axis, keeping the leading `n_batch`
    dims (assumed identical across `tensors` -- the batch shape) untouched. `n_batch=0`, the
    default and the only case before batched adjoints existed, flattens each tensor to a 1-D
    vector and concatenates those exactly as it always did.
    """
    return torch.cat([t.reshape(*t.shape[:n_batch], -1) for t in tensors], dim=-1)


def _unflatten(flat: Tensor, like: Sequence[Tensor], n_batch: int = 0) -> list[Tensor]:
    """Inverse of `_flatten`: split `flat`'s last axis back into `like`'s per-tensor sizes
    (each tensor's element count beyond its first `n_batch` dims) and reshape each piece to
    that tensor's own shape."""
    out, offset = [], 0
    for t in like:
        n = 1
        for d in t.shape[n_batch:]:
            n *= d
        out.append(flat[..., offset : offset + n].reshape(t.shape))
        offset += n
    return out


def _or_zeros(grads: Sequence[Tensor | None], like: Sequence[Tensor]) -> list[Tensor]:
    return [torch.zeros_like(t) if g is None else g for g, t in zip(grads, like, strict=True)]


def _vjp(
    outputs: Sequence[Tensor], cotangents: Sequence[Tensor], inputs: Sequence[Tensor]
) -> list[Tensor]:
    """`(d outputs / d inputs)^T @ cotangents`, as a list of dense tensors the length and
    shapes of `inputs`, zero where nothing reached an input.

    Entries on either side that carry no graph are dropped before the call: a pass is free to
    hand on a tensor that nothing differentiable reached (a constant boundary value, say), and
    `torch.autograd.grad` refuses such a tensor outright -- "does not require grad and does
    not have a grad_fn" for an output, "One of the differentiated Tensors does not require
    grad" for an input -- rather than returning `None` for it. Their contribution is exactly
    zero, so dropping them is not an approximation.
    """
    zeros = [torch.zeros_like(t) for t in inputs]
    live_out = [(o, c) for o, c in zip(outputs, cotangents, strict=True) if o.requires_grad]
    live_in = [(i, t) for i, t in enumerate(inputs) if t.requires_grad]
    if not live_out or not live_in:
        return zeros
    grads = torch.autograd.grad(
        [o for o, _ in live_out],
        [t for _, t in live_in],
        grad_outputs=[c for _, c in live_out],
        retain_graph=True,
        allow_unused=True,
    )
    for (i, _), g in zip(live_in, grads, strict=True):
        if g is not None:
            zeros[i] = g
    return zeros


def _leaves_read(tensors: Sequence[Tensor], leaves: Sequence[Tensor]) -> set[int]:
    """The indices of `leaves` that the graph of `tensors` reaches (a tensor that IS a leaf
    counts): one walk over the autograd nodes, each visited once."""
    index = {id(leaf): i for i, leaf in enumerate(leaves)}
    found: set[int] = set()
    stack = []
    for t in tensors:
        if id(t) in index:
            found.add(index[id(t)])
        elif t.grad_fn is not None:
            stack.append(t.grad_fn)
    seen: dict[int, object] = {}  # holds each node, so no id is reused mid-walk
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen[id(node)] = node
        variable = getattr(node, "variable", None)
        if variable is not None and id(variable) in index:
            found.add(index[id(variable)])
        stack.extend(n for n, _ in node.next_functions if n is not None)
    return found


class _AdjointOperator:
    """(I - J^T), either on the fully flattened interface or split into one block per batch
    instance. J^T w is one VJP of the read z_next = G(z); when `batch_shape` is given, that
    VJP is taken ONCE for the WHOLE batch and reshaped per instance -- correct ONLY because the
    pass graph is ASSUMED to have no cross-instance edges (every interface tensor carries
    `batch_shape` as its leading dims is a necessary but not sufficient check for that; see
    `differentiate_fixed_point`'s docstring for the precondition this places on the caller),
    so autograd's batched VJP is then already exactly the per-instance one, and gluing every
    instance's block into a single flattened system (as the `batch_shape=None` path still
    does) computes the identical numbers, just without letting `gmres` exploit the
    block-diagonal structure. `batch_shape=()` (a "batch" of one, scalar-shaped instance)
    takes the same code path as `batch_shape=None` and is bit-identical to it: `n_batch=0`
    either way.
    """

    def __init__(
        self,
        z: Sequence[Tensor],
        z_next: Sequence[Tensor],
        batch_shape: tuple[int, ...] | None = None,
    ) -> None:
        self.z, self.z_next = list(z), list(z_next)
        self.n_batch = 0 if batch_shape is None else len(batch_shape)
        if batch_shape is None:
            m = sum(t.numel() for t in self.z)
            self.shape = (m, m)
        else:
            m_inst = 0
            for t in self.z:
                n = 1
                for d in t.shape[self.n_batch :]:
                    n *= d
                m_inst += n
            self.shape = (*batch_shape, m_inst, m_inst)
        self.dtype, self.device = self.z[0].dtype, self.z[0].device

    def matvec(self, v: Tensor) -> Tensor:
        w = _unflatten(v, self.z, self.n_batch)
        return v - _flatten(_vjp(self.z_next, w, self.z), self.n_batch)


class _FixedPointAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, n_z, rtol, atol, max_iter, restart, where, batch_shape, *tensors):
        ctx.n_z, ctx.rtol, ctx.atol = n_z, rtol, atol
        ctx.max_iter, ctx.restart, ctx.where = max_iter, restart, where
        ctx.batch_shape = batch_shape
        outputs = tensors[2 * n_z :]
        ctx.save_for_backward(*tensors)
        # Identity on the outputs: a view of each, so autograd routes their cotangents
        # through `backward` below and then on into the pass's own graph.
        wrapped = tuple(o.view_as(o) for o in outputs)
        # A pass may hand on a tensor nothing differentiable reached. Without this, the
        # Function's own output would come back `requires_grad=True` with a `grad_fn`,
        # because ANY input requiring grad makes EVERY output of a Function require it --
        # and this repo branches on `requires_grad`: `solvers/select.py` drops the SuperLU
        # fast path for an input that requires grad and turns an explicit
        # `method="sparse_direct"` into a RuntimeError. A boundary constant carried through a
        # Model pass would silently cost the fast path, or crash, for no real dependence.
        dead = [w for w, o in zip(wrapped, outputs, strict=True) if not o.requires_grad]
        if dead:
            ctx.mark_non_differentiable(*dead)
        return wrapped

    @staticmethod
    def backward(ctx, *g_out):
        refuse_second_order(ctx.where, through="through the fixed-point adjoint ")
        n_z = ctx.n_z
        saved = ctx.saved_tensors
        z, z_next, outputs = saved[:n_z], saved[n_z : 2 * n_z], saved[2 * n_z :]
        # An output nobody's loss touched arrives as a materialised zero under PyTorch's
        # default `materialize_grads`; `_or_zeros` keeps the `None` of the opposite setting
        # from reaching the VJPs below either way.
        g = _or_zeros(g_out, outputs)
        batch_shape = ctx.batch_shape
        n_batch = 0 if batch_shape is None else len(batch_shape)
        rhs = _flatten(_vjp(outputs, g, z), n_batch)
        op = _AdjointOperator(z, z_next, batch_shape)
        # `op.shape[-1]` is `m_inst` on the batched path and the flattened `m` on the
        # `batch_shape=None` one (see `_AdjointOperator`): the same expression gives each
        # path its own right default without branching here.
        result = gmres(
            op,
            rhs,
            rtol=ctx.rtol,
            atol=ctx.atol,
            max_iter=ctx.max_iter,
            restart=min(op.shape[-1], 100) if ctx.restart is None else ctx.restart,
        )
        if not bool(result.converged.all()):
            # `not batch_shape`, not `batch_shape is None`: `batch_shape=()` (every unbatched
            # caller's `tuple(converged.shape)`) takes the SAME flattened code path as `None`
            # everywhere else in this class (`n_batch = 0` either way, see above), and the
            # message must match -- a bare `is None` check here fired the per-instance
            # branch for `()` too, and since a 0-d `converged` has no `.nonzero()` indices to
            # report, that branch's own fallback produced a spurious "for instances all" on
            # the single most common (unbatched) case.
            if not batch_shape:
                locus = ""
            else:
                # Per-instance convergence, named like the callers' own non-convergence
                # errors (`CoupledModel._iterate`, `Model._iterate`) name their failing
                # instances: `couple.py`/`model.py`, `(~converged).nonzero()...`.
                failing = (
                    (~result.converged).nonzero().flatten().tolist()
                    if result.converged.dim()
                    else "all"
                )
                locus = f" for instances {failing}"
            raise RuntimeError(
                f"{ctx.where}: the fixed-point adjoint solve did not converge{locus} "
                f"(residual {float(result.residual.max()):.3e} after "
                f"{int(result.iterations.max())} GMRES iterations, rtol={ctx.rtol}, "
                f"atol={ctx.atol}); I - G_z is singular or badly conditioned at this point -- "
                f"an interface entry the pass hands back unchanged puts a unit row in G_z and "
                f"does exactly that -- or max_iter is too small. Note that a contraction is "
                f"NOT required: implicit differentiation needs only a nonsingular I - G_z"
            )
        # g on the `outputs` inputs and v on the `z_next` inputs: autograd's own backward
        # pass then accumulates g^T S_theta + v^T G_theta through the one retained graph.
        # See the module docstring for why v is NOT projected onto the outputs here.
        v = _unflatten(result.x, z, n_batch)
        return (None, None, None, None, None, None, None, *([None] * ctx.n_z), *v, *g)


def differentiate_fixed_point(
    z_star: Sequence[Tensor],
    pass_fn: Callable[[list[Tensor]], tuple[list[Tensor], list[Tensor]]],
    *,
    rtol: float = 1e-10,
    atol: float = 0.0,
    max_iter: int | None = None,
    restart: int | None = None,
    where: str = "fixed point",
    batch_shape: tuple[int, ...] | None = None,
    report: MutableMapping[str, object] | None = None,
    optional: Sequence[bool] | None = None,
) -> list[Tensor]:
    """One differentiable pass at the converged interface `z_star`, with the implicit adjoint
    attached to its outputs. `pass_fn(z)` returns `(outputs, z_next)`; the module docstring
    has the contract in full, including the two rules that bite: every entry of `z_next` must
    be RECOMPUTED (handing the leaf `z[j]` straight back for a prescribed entry makes
    `I - G_z` singular), and the returned outputs are VIEWS that must not be written into in
    place.

    `rtol`, `atol`, `max_iter` and `restart` go to `solvers.iterative.gmres` for the adjoint
    solve; `restart` defaults to `min(m, 100)` on the flattened interface of size `m`. Each
    GMRES matvec is one full VJP through the pass graph, so a large interface may want a
    smaller `restart` (less basis memory, more matvecs) or a larger `max_iter`.

    `batch_shape`, when given, is tried as every interface tensor's leading dims. A batch of
    instances never couples across the interface (each instance's next iterate depends only
    on its own slice), so the true interface Jacobian is block-diagonal, and the flattened
    single system of today's default is that block-diagonal matrix glued into one -- solvable,
    but at up to `prod(batch_shape)` times the GMRES work, since one shared Krylov basis has
    to represent every instance's (possibly quite different) spectrum at once. When EVERY
    entry of `z_star` carries `batch_shape` as its leading dims (checked by shape, entry by
    entry), the adjoint instead solves `prod(batch_shape)` independent systems of size
    `m_inst` (the per-instance element count): the same numbers, `gmres`'s own per-instance
    convergence applies, and `restart`/`max_iter` default from `m_inst` rather than the
    flattened `m`. `batch_shape=None`, or any entry whose leading dims do not match it (a
    value SHARED across instances -- a driver-derived constant, say -- genuinely couples
    them, so the block-diagonal structure does not hold for it), falls back to the flattened
    solve of today, unconditionally correct either way. `report`, when given, is updated with
    `{"batched": bool}`: False whenever the adjoint does not attach at all (nothing ran, so
    there is nothing to report) or the flattened solve ran; True when the batched one did.

    `optional`, when given, says per entry of `z_star` whether it may leave the interface
    when the pass does not read it: an entry whose leaf no output and no `z_next` reaches
    (found by walking the pass graph) has a zero column in `G_z`, so it determines nothing
    the others need, and it is dropped before the adjoint solve. Its `z_next` stays an
    ordinary output. The gradient is the same; the solve is smaller, and a caller that
    offers every candidate key gets the interface it would have chosen by hand. `report`
    then also carries `"unread"`, the indices dropped.

    **`batch_shape` is a precondition on the CALLER, not something this function can verify.**
    Passing it asserts that instances do NOT couple through `pass_fn` -- that instance i's
    `outputs`/`z_next` depend only on `z`'s instance-i slice, never on another instance's. The
    shape check above (every entry carries `batch_shape` as leading dims) is necessary but not
    sufficient: a pass that mixes instances (a mean reduced across the batch axis, a term that
    reads one instance's slice while computing another's, ...) can still hand back tensors
    shaped exactly like a block-diagonal interface, and the batched adjoint would then solve
    the WRONG system and return a silently wrong gradient -- nothing about the shapes says
    otherwise. Pass `batch_shape=None` for a pass that does not honour this, or that you are
    not sure honours it.

    Under `no_grad`, when nothing in the pass requires grad, or when the interface is empty,
    the plain outputs come back. Raises `ValueError` here for a `z_next` that does not match
    `z` in length or shape and for an out-of-range `max_iter`/`restart`; raises `RuntimeError`
    by name from `backward` when the adjoint GMRES does not converge (per instance, on the
    batched path).
    """
    if report is not None:
        report["batched"] = False
    if max_iter is not None and max_iter < 1:
        raise ValueError(f"{where}: max_iter must be >= 1 when given, got {max_iter!r}")
    if restart is not None and restart < 1:
        raise ValueError(f"{where}: restart must be >= 1 when given, got {restart!r}")
    z = [t.detach().requires_grad_(torch.is_grad_enabled()) for t in z_star]
    outputs, z_next = pass_fn(z)
    outputs, z_next = list(outputs), list(z_next)
    if len(z_next) != len(z):
        raise ValueError(
            f"{where}: pass_fn returned {len(z_next)} next-iterate tensors for "
            f"{len(z)} interface tensors"
        )
    for i, (t, n) in enumerate(zip(z, z_next, strict=True)):
        if n.shape != t.shape:
            # Checked here, where `where` and the entry index are in hand: a same-numel
            # mismatch would otherwise surface from inside `backward` as a bare autograd
            # shape error with nothing to locate it by.
            raise ValueError(
                f"{where}: pass_fn returned next-iterate tensor {i} of shape "
                f"{tuple(n.shape)} for an interface tensor of shape {tuple(t.shape)}"
            )
    # An empty interface has no implicit term at all -- d new/d theta is just S_theta, which
    # the pass graph already carries. Short-circuit, or `backward` would die in `torch.cat`
    # on an empty list with no `where` to locate it by.
    if not z:
        return list(outputs)
    if not torch.is_grad_enabled() or not any(o.requires_grad for o in outputs):
        # `any(o.requires_grad for o in outputs)` is False on this branch whenever grad is
        # enabled, so no `o` here has `requires_grad=True` and no `.detach()` is needed.
        return list(outputs)
    if optional is not None:
        if len(optional) != len(z):
            raise ValueError(
                f"{where}: optional has {len(optional)} entries for {len(z)} interface tensors"
            )
        read = _leaves_read([*outputs, *z_next], z)
        keep = [i for i in range(len(z)) if not optional[i] or i in read]
        if report is not None:
            report["unread"] = [i for i in range(len(z)) if i not in keep]
        z = [z[i] for i in keep]
        z_next = [z_next[i] for i in keep]
        if not z:
            return list(outputs)
    effective_batch_shape: tuple[int, ...] | None = None
    if batch_shape is not None:
        bs = tuple(batch_shape)
        n_batch = len(bs)
        if all(tuple(t.shape[:n_batch]) == bs for t in z):
            effective_batch_shape = bs
    if report is not None:
        report["batched"] = effective_batch_shape is not None
    wrapped = _FixedPointAdjoint.apply(
        len(z),
        rtol,
        atol,
        max_iter,
        restart,
        where,
        effective_batch_shape,
        *z,
        *z_next,
        *outputs,
    )
    return list(wrapped)
