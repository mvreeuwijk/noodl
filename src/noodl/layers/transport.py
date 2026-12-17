"""Multi-species transport on nodal scalars advected by signed branch flows.

The interior capacity ``V`` is fixed at construction, and ``step``/``steady``/``rate``
accept an optional per-call ``capacity=`` that replaces it; ``Model`` supplies
it from the driver ``"<layer>.capacity"`` when a closure writes one.

For interior capacity ``V`` (volume, or heat capacity), signed branch flow ``q``
on the edges of ``flow_kind`` (one edge kind, or several: ``q`` then carries the
kinds' flows concatenated in ``flow_kinds`` order, which is what
``KirchhoffLayer.flows_of_kind(q, layer.flow_kinds)`` returns; or none, ``flow_kind=()``,
for a conduction-only layer whose ``q`` is empty), a carrier factor and a transmission
fraction per edge:

    V dx/dt = (In(q) - Out(q)) x + N x_b + sources

``Out`` is the total weighted outflow leaving the upstream node of every edge and
``In`` is the transmitted weighted inflow arriving at the downstream node; the
full-node generator ``In - Out`` is split into an interior/interior block ``M``
and an interior/boundary block ``N``, both already divided by capacity. Species
are stacked species-major: for ``K`` species the stacked row/column index is
``k * n_i + i`` for interior node ``i`` (see the module docstring of
``TransportLayer.operator`` for why the stacked shape is used even when species
do not interact).

``sources`` is given in FULL node order (trailing shape ``(n, K)``, or ``(n,)``
for ``n_species == 1``), covering every node of the network, not just this layer's
interior ones -- the same full-node order every other layer's inputs use, so a caller
(``Model``) can hand every layer the same per-node source tensor without slicing it per
layer. Boundary rows must be zero (refused by name, not silently dropped); ``step``,
``steady`` and ``rate`` all pull out the interior rows internally via
``_sources_interior``.
"""

from __future__ import annotations

import bisect
import dataclasses
import functools
import math
from collections.abc import Mapping, Sequence
from typing import Literal, NamedTuple

import torch

from noodl._broadcast import broadcast_shapes
from noodl.elements.base import SCHEMES
from noodl.layers._folding import (
    Folded,
    FoldPlan,
    fold_conductance,
    fold_sources,
    plan_folding,
    recover,
    zero_touching_folded,
)
from noodl.layers._topology import TopologyGuard
from noodl.layout import as_stacked, is_stacked
from noodl.operators.advection import AdvectionOperator
from noodl.operators.base import SolveResult, SolverStatus
from noodl.operators.shifted import ShiftedOperator
from noodl.operators.stencil import laplacian_coo
from noodl.solvers.implicit import TransposeOperator as _TransposeView
from noodl.solvers.implicit import refuse_second_order, residual_vjp
from noodl.solvers.select import solve as _solve_operator
from noodl.solvers.select import transport_solver_kwargs
from noodl.topology import Network, Node

#: The schemes a transport layer steps with: every layer scheme but `"forward_euler"`, which
#: steps a Kirchhoff layer's boundary storage only.
_TRANSPORT_SCHEMES = tuple(s for s in SCHEMES if s != "forward_euler")

# `_TransposeView` is `solvers.implicit.TransposeOperator`. Both this layer's operators
# (`AdvectionOperator`, and `ShiftedOperator` wrapping it, the implicit step's system) are
# `symmetric = False`, so `TransposeOperator.spd_certificate()` returns None for them.


def active_interior(
    net: Network, kinds: Sequence[str], boundary: Sequence[Node]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split the non-boundary nodes of `net` into the ones `kinds` touch and the ones it does
    not: `(interior_idx, inactive_idx)`, both in NODE order, both excluding `boundary`.

    A node that no edge of a layer's kinds touches is INACTIVE for that layer
    -- not an unknown, and not a singular row. A wall-mass node in a building network is the
    motivating case: it carries conduction edges and no airpath edges, so it belongs to the
    thermal layer's interior but not to a species layer's. The same holds a scale up: in the
    composed reference model the street and sewer nodes carry no `airpath` edge at all, so
    the `co2` layer over that network has 960 unknowns, 68 fewer than its 1028 non-boundary
    nodes.

    This is the ONE place the rule is decided. `TransportLayer` sizes its interior with it,
    and a caller building a layer's capacity vector (`benchmarks.composed_model`, the
    building application's thermal builder, a downstream species model) must size
    that vector with it too rather than re-deriving
    "every node that is not a boundary node" -- which is what the layer's capacity check
    compares against, and what it names in its error when the two disagree.

    Raises `KeyError` (via `Network.endpoints`) naming any kind that carries no edge at all,
    and via `Network.interior_index` any unknown boundary node. Construction-time only: the
    Python loop is over KINDS (a handful), never over nodes or edges.
    """
    touched = torch.zeros(net.n, dtype=torch.bool, device=net.device)
    for kind in kinds:
        src, tgt = net.endpoints(kind)
        touched[src] = True
        touched[tgt] = True
    all_interior = net.interior_index(boundary)
    active = touched[all_interior]
    return all_interior[active], all_interior[~active]


# Inner linear solvers a TransportLayer may be configured with; resolved PER SOLVE (never
# fixed for the layer's whole lifetime the way `KirchhoffLayer._LINEAR_SOLVERS` is used)
# by `TransportLayer._resolve_solver` (the rule is
# `select.transport_solver_kwargs`) into the kwargs `solvers.select.solve` actually reads.
# "gmres" resolves to `method="gmres"` with no preconditioner.
# "gmres_jacobi"/"gmres_ilu" resolve to `method="gmres"` with a real preconditioner.
# "sparse_direct" (SuperLU, on the operators' COO forms) and "direct" (the dense LU reference)
# pass straight through. `select.solve`'s OWN "auto" policy (the certified-SPD potential path)
# is a different policy -- this is a SEPARATE "auto", scoped to this layer: it resolves to
# `sparse_direct` at or under `select._SPARSE_DIRECT_MAX_BATCH` instances and to plain `gmres` above
# it (sparse_direct is not applicable there, and the gmres family's own ordering is not clean
# enough to prefer a preconditioner over plain gmres); `gmres_jacobi`/`gmres_ilu` are never
# chosen by `auto`. The choice rests on an interleaved benchmark, see
# docs/project/design/solvers.md#transport-solver-choice. See `select.transport_solver_kwargs` for
# the
# two hazards
# this default must handle: SciPy absent,
# and a grad-requiring `on_failure="return"` solve (which runs outside `_LinearSolve`'s
# `no_grad`, unlike the differentiable forward/backward path).
_TRANSPORT_SOLVERS = ("auto", "gmres", "gmres_jacobi", "gmres_ilu", "sparse_direct", "direct")


def _reached_from(start: torch.Tensor, row: torch.Tensor, col: torch.Tensor,
                  linked: torch.Tensor) -> torch.Tensor:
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
            for j in targets[bounds[i]:bounds[i + 1]]:
                if not seen[j]:
                    seen[j] = True
                    stack.append(j)
        out[p] = torch.tensor(seen, dtype=torch.bool)
    return out[inverse].to(start.device)


class UndefinedSteadyState(ValueError):
    """A steady transport solve has no answer: a stored node keeps everything that enters
    it (nothing leaves it, or it belongs to a closed group whose contents never reach a
    boundary outflow, a removal or a filter loss). A `ValueError`, raised before the solve
    and naming the nodes; `layer` is the layer's name and `nodes` the nodes refused."""

    def __init__(self, message: str, *, layer: str, nodes: Sequence[Node]) -> None:
        super().__init__(message)
        self.layer = layer
        self.nodes = list(nodes)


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
                {} if resolve_solver is None
                else resolve_solver(rhs.shape[:-1].numel(), op=op, rhs=rhs)
            )
            full_kwargs = {**resolved, **solver_kwargs}
            kwargs = dict(full_kwargs)
            method = kwargs.pop("method", "auto")
            backend_out: dict = {}
            result = _solve_operator(
                op, rhs, method=method, on_failure="raise", where=where,
                backend_out=backend_out, **kwargs,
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
            op = (
                ctx.build_system(*params)[0]
                if ctx.build_op is None
                else ctx.build_op(*params)
            )
            kwargs = dict(ctx.solver_kwargs)
            method = kwargs.pop("method", "auto")
            return _solve_operator(
                _TransposeView(op), grad_x, method=method, on_failure="raise",
                where=f"{ctx.where} backward (adjoint)", **kwargs,
            ).x

        def residual(p):
            op_p, rhs_p = ctx.build_system(*p)
            return op_p.matvec(x.detach()) - rhs_p

        return (None, None, None, None, None, None, *residual_vjp(params, residual, adjoint_vector))


def _linear_solve(
    build_system, where: str, *params,
    build_op=None, resolve_solver=None, diagnostics: dict | None = None, **solver_kwargs,
) -> torch.Tensor:
    return _LinearSolve.apply(
        build_system, build_op, where, resolve_solver, solver_kwargs, diagnostics, *params
    )


class TransportLayer(TopologyGuard):
    """dx/dt = M x + N x_b + sources / capacity on this layer's ACTIVE interior nodes.

    The interior is the non-boundary nodes an edge of ``flow_kind`` (or of
    ``conduction_kind``) touches; the rest are ``inactive_idx`` and have no row here at all
    (see ``active_interior``). ``capacity`` is indexed by that active interior,
    NOT by every non-boundary node -- a caller sizing it must use ``active_interior`` too.

    ``quantity``/``unit`` are metadata a ``Model`` reports ("temperature"/"K",
    "concentration"/"ppm"); nothing in the numerics reads them. ``source_unit``,
    ``capacity_unit``, ``flow_unit`` and ``conductance_unit`` (W/K for heat) are metadata
    ``model.refs`` reports and nothing numerical reads.

    ``linear_solver`` names one of ``_TRANSPORT_SOLVERS``, refused by name at
    construction otherwise, and is resolved PER SOLVE by ``_resolve_solver`` into the kwargs
    every linear solve of this layer runs with (``steady``'s and the two implicit schemes'
    forward, backward adjoint and ``on_failure="return"`` paths alike). ``"auto"`` (the
    default, see docs/project/design/solvers.md#transport-solver-choice) resolves to
    ``method="sparse_direct"`` at or under ``_SPARSE_DIRECT_MAX_BATCH`` instances and to plain
    ``method="gmres"`` above it, falling back to ``gmres`` (never raising) when SciPy is
    absent or when a grad-requiring ``on_failure="return"`` solve would otherwise refuse; see
    ``_resolve_solver`` for the full rule and both hazards.

    STORAGE-FREE NODES (``storage_free``): interior nodes that hold no amount, e.g. a
    zero-volume air-handler plenum. Their balance is algebraic in every step (inflow equals
    outflow, so their value is the flow-weighted mix of what enters), and a storage-free
    node with nothing passing through it (no flow, no conduction) keeps its value, and a
    source there is dropped for that step (it has nowhere to go); `step`'s `diagnostics`
    then carries ``"held_sources_dropped"``, the number of nonzero entries dropped. Their
    capacity may be 0; removal and kinetics do not act on them. A storage-free node that a
    flow edge touches, or that has a removal or kinetics term at construction, needs
    ``scheme="backward_euler"`` (``steady`` holds it too); a ``steady`` with nothing passing
    through a storage-free node is refused by name (it has no value there).
    ``storage_free_mask`` is ``(n_i,)`` bool, True at those nodes.

    FOLDED NODES: a storage-free node joined to the rest only by conduction edges (a wall's
    surface node, a zone's radiant star node), with no removal or kinetics term, is FOLDED
    into its neighbours. Its value is the conductance-weighted mean of its neighbours' plus
    its own source over its total conductance, so the step replaces it by equivalent
    conductances between its neighbours and hands its source on to them: the star-delta
    transform, or the "combined surface coefficient" of a surface film in series with the
    wall behind it. Storage-free nodes joined to each other (the surfaces of a zone and its
    star node) are folded together as one group (mathematically the Schur complement, or
    Kron reduction, of their block). The folded network is again one of positive
    conductances, so every scheme, ``exact`` included, steps it with its maximum principle,
    and the folded nodes' values are recovered after the step from the kept nodes' new
    values, the boundary values at the end of the step and the sources; the state returns
    them like any other node's. The boundary transfer counts what leaves through them. The
    folding is computed once from the construction-time conductance (again after an
    in-place edit of it, and on every call while it requires grad), and on every call that
    passes ``conductance=`` (the ``"<layer>.conductance"`` driver, a radiative coefficient
    re-evaluated each pass); gradients reach the conductances and the sources
    through it. A folded node whose every conductance is zero in a call is held at its
    value as above; a group of them joined only to each other in a call has no value and
    is refused by name, and one joined only to each other at construction is refused
    there. That check (a search over the group's edges on the host) runs on every call in
    which some conductance touching a folded group of two or more nodes is zero, such as
    a radiative coefficient that vanishes at night; with all of them positive it costs
    nothing. A per-call ``removal`` nonzero at a folded node is refused by name (a folded
    node has no removal term). ``folded_mask`` is ``(n_i,)`` bool, True at the folded
    nodes; ``rate`` and the dense ``operator`` describe the whole network, folded nodes as
    algebraic rows.

    DILUTION (``dilution``, ``None`` by default): adds ``dilution * net(q) / capacity`` to
    the removal, ``net(q)`` the signed net inflow of the flow edges into each node (see
    ``__init__`` for the changing-volume balance it is). ``dilution_mode="withdrawal"`` adds
    only ``dilution * max(net(q), 0) / capacity``: a fixed volume whose flow imbalance is a
    nodal sink (a withdrawal at the node's own value) or a nodal injection of carrier with
    no content (whose content, if any, is the caller's ``sources``). The default
    ``"signed"`` is unchanged.
    """

    #: The differentiable operator coefficients a layer owns, in the fixed order the
    #: custom autograd boundary flattens them. Absent optional ones are skipped by name.
    _COEFFICIENT_NAMES = (
        "carrier", "transmission", "kinetics", "removal", "conductance", "dilution",
    )

    def _coefficients(
        self, *, removal: torch.Tensor | None = None,
        transmission: torch.Tensor | None = None,
        conductance: torch.Tensor | None = None,
    ) -> tuple[tuple[str, ...], list[torch.Tensor]]:
        """`(names, tensors)`: every coefficient tensor that must cross `_LinearSolve`'s
        boundary explicitly. `_LinearSolve.backward` only sees what `apply` was given, so a
        coefficient read from `self` inside `build_system` silently gets no gradient.
        Topology and index tensors are not coefficients and stay on `self`. `removal`, when
        given, is a per-call rate that replaces the layer's own (see `_removal_arg`);
        `transmission` and `conductance` likewise (see `_transmission_arg`,
        `_conductance_arg`)."""
        values = {
            "carrier": self.carrier,
            "transmission": self.transmission if transmission is None else transmission,
            "kinetics": self.kinetics,
            "removal": self.removal if removal is None else removal,
            "conductance": (
                None if self._conduction_edges is None
                else self._conduction_edges[2] if conductance is None else conductance
            ),
            "dilution": self.dilution,
        }
        names = tuple(n for n in self._COEFFICIENT_NAMES if values[n] is not None)
        return names, [values[n] for n in names]

    def _coefficient_map(
        self, removal: torch.Tensor | None = None, transmission: torch.Tensor | None = None,
        conductance: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """`_coefficients` as a name -> tensor map, for `_advection_operator`."""
        names, values = self._coefficients(
            removal=removal, transmission=transmission, conductance=conductance)
        return dict(zip(names, values, strict=True))

    def _removal_arg(self, removal: torch.Tensor | None) -> torch.Tensor | None:
        """Validate an optional PER-STEP first-order removal rate (1/s), else the layer's.

        A closure that owns a sink (a deposition, a scheduled removal) hands the layer a
        fresh rate every step through the driver `"<layer>.removal"`, passed in by
        `Model._pass` the way `"<layer>.capacity"` is. Trailing shape `(n_i, K)` in active
        interior order, or `(n_i,)` for a one-species layer; leading batch dimensions are
        allowed. It REPLACES the construction-time `removal` for this call, it is not added
        to it, and like it it acts on the state itself (it is not divided by capacity). The
        trapezoidal step uses this one per-step rate at both the old and the new time level.
        """
        if removal is None:
            return self.removal
        r = torch.as_tensor(removal, dtype=self.net.dtype, device=self.net.device)
        K = self.n_species
        try:
            r, _ = as_stacked(r, self.n_i, K, name="removal", where="removal")
        except ValueError:
            raise ValueError(
                f"TransportLayer '{self.name}': removal must have trailing shape "
                f"({self.n_i}, {K}) (active interior order, 1/s), got {tuple(r.shape)}"
            ) from None
        return r

    def _transmission_arg(self, transmission: torch.Tensor | None) -> torch.Tensor:
        """Validate an optional PER-STEP transmission, else the layer's.

        A closure whose filters depend on the flows or the conditions of the step (a UVGI
        filter, `apps.building_physics.FilterTransmission`) hands the layer a fresh pass
        fraction every step through the driver `"<layer>.transmission"`, passed in by
        `Model._pass` the way `"<layer>.removal"` is. Shape `(..., b_flow)` or
        `(..., b_flow, K)` in the layer's flow order, as the construction-time
        `transmission`; leading batch dimensions are allowed. It REPLACES the
        construction-time transmission for this call.
        """
        if transmission is None:
            return self.transmission
        t = torch.as_tensor(transmission, dtype=self.net.dtype, device=self.net.device)
        K, b_flow = self.n_species, self._flow_src.numel()
        if is_stacked(t, b_flow, K):
            return t.transpose(-1, -2)
        # Not the K == 1 reduced form: a per-edge `(b_flow,)` is BROADCAST over all K species
        # (a pass fraction common to the species), so `as_stacked` does not apply.
        if t.dim() >= 1 and t.shape[-1] == b_flow:
            return t.unsqueeze(-2).expand(*t.shape[:-1], K, b_flow)
        raise ValueError(
            f"TransportLayer '{self.name}': transmission must have trailing shape "
            f"({b_flow},) or ({b_flow}, {K}) (the layer's flow order), got {tuple(t.shape)}"
        )

    def _conductance_arg(self, conductance: torch.Tensor | None, *,
                         check_sign: bool = True) -> torch.Tensor | None:
        """Validate an optional PER-STEP conduction conductance (W/K for heat), else `None`
        (the layer's own stands; see `_coefficients`).

        A closure that owns a conductance which depends on the state (a radiative
        coefficient recomputed from the previous pass's temperatures, a film coefficient
        that follows the air speed) hands the layer a fresh value every step through the
        driver `"<layer>.conductance"`, passed in by `Model._pass` the way
        `"<layer>.removal"` is. Shape `(..., b_c)`, one entry per conduction edge in the
        order of `conduction_edges` (the kinds in `conduction_kind` order, each kind's edges
        in network order); leading batch dimensions are allowed. It REPLACES the
        construction-time conductance for this call, and it carries the gradient back to
        whatever computed it.

        Entries must be zero or positive: a negative one is refused, naming the edge. Zero is
        allowed because a radiative or film coefficient can vanish. A stored node left with
        no conducting edge this call and no flow is isolated for the call: a transient step
        keeps it exactly as it was plus its own source, a steady solve refuses it as
        undefined (`UndefinedSteadyState`, or, for a storage-free node, "nothing passes
        through"), as it would a node that never had an edge.

        `check_sign=False` leaves the sign to the caller (`_folded_conductance_arg`, which
        reads it together with the folding's own check).
        """
        if conductance is None:
            return None
        if self._conduction_edges is None:
            raise ValueError(
                f"TransportLayer '{self.name}': a per-step conductance was given but the "
                f"layer has no conduction_kind"
            )
        g = torch.as_tensor(conductance, dtype=self.net.dtype, device=self.net.device)
        b_c = self._conduction_edges[0].numel()
        if g.dim() == 0 or g.shape[-1] != b_c:
            raise ValueError(
                f"TransportLayer '{self.name}': conductance must have trailing shape "
                f"({b_c},) (one per conduction edge, in the order of `conduction_edges`), "
                f"got {tuple(g.shape)}"
            )
        if check_sign:
            self._refuse_negative_conductance(g, self._conduction_edges[0],
                                              self._conduction_edges[1])
        return g

    def _refuse_negative_conductance(
        self, g: torch.Tensor, src: torch.Tensor, tgt: torch.Tensor
    ) -> None:
        """Raise `ValueError` naming the conduction edges (by end nodes) where `g` is
        negative on any batch instance. A conductance is zero or positive."""
        negative = (g.detach() < 0).reshape(-1, g.shape[-1]).any(0)
        if bool(negative.any()):
            edges = [(self.net.nodes[int(src[e])], self.net.nodes[int(tgt[e])])
                     for e in negative.nonzero().flatten().tolist()]
            raise ValueError(
                f"TransportLayer '{self.name}': conductance must be zero or positive; "
                f"negative on conduction edge(s) {edges}"
            )

    @property
    def conduction_edges(self) -> tuple[tuple[str, torch.Tensor, torch.Tensor], ...]:
        """The conduction edges, one `(kind, source_nodes, target_nodes)` block per kind of
        `conduction_kind`, in that order (empty for a layer with no conduction).

        `conductance` (construction-time or the per-step driver `"<layer>.conductance"`) is
        one tensor over these blocks CONCATENATED: the first kind's edges in network order,
        then the second kind's, and so on. The node tensors are positions in the full node
        order of the network. A closure that writes a per-edge value reads the order here.
        """
        if self._conduction_edges is None:
            return ()
        out, start = [], 0
        for kind, n_edges in zip(self.conduction_kinds, self._conduction_sizes, strict=True):
            sl = slice(start, start + n_edges)
            out.append((kind, self._conduction_edges[0][sl], self._conduction_edges[1][sl]))
            start += n_edges
        return tuple(out)

    @property
    def conductance(self) -> torch.Tensor | None:
        """The construction-time conduction conductance `(..., b_c)` (W/K for heat), one
        entry per edge in the order of `conduction_edges`; `None` for a layer with no
        conduction. Read-only: a per-step value is the driver `"<layer>.conductance"`."""
        return None if self._conduction_edges is None else self._conduction_edges[2]

    def __init__(
        self,
        net: Network,
        name: str,
        *,
        capacity: torch.Tensor,
        flow_kind: str | Sequence[str],
        boundary: Sequence[Node],
        n_species: int = 1,
        carrier: torch.Tensor | float = 1.0,
        transmission: torch.Tensor | None = None,
        kinetics: torch.Tensor | None = None,
        removal: torch.Tensor | None = None,
        conduction_kind: str | Sequence[str] | None = None,
        conductance: torch.Tensor | None = None,
        dilution: torch.Tensor | float | None = None,
        dilution_mode: Literal["signed", "withdrawal"] = "signed",
        storage_free: Sequence[Node] = (),
        scheme: Literal["exact", "backward_euler", "trapezoidal"] = "exact",
        linear_solver: str = "auto",
        quantity: str = "scalar",
        unit: str = "",
        species_names: Sequence[str] | None = None,
        source_unit: str = "",
        capacity_unit: str = "",
        flow_unit: str = "",
        conductance_unit: str = "",
    ) -> None:
        if linear_solver not in _TRANSPORT_SOLVERS:
            raise ValueError(
                f"TransportLayer '{name}': unknown linear_solver {linear_solver!r}; "
                f"expected one of {_TRANSPORT_SOLVERS}"
            )
        self.linear_solver = linear_solver
        self.net = net
        self._record_topology(net)
        self.name = name
        self.flow_kind = flow_kind
        # One or several advecting edge kinds. `flow_kinds` is the tuple form every internal
        # site uses; `flow_kind` keeps the caller's own spelling. `q` is then the kinds'
        # flows CONCATENATED in this order (`_flow_slices` holds the block boundaries), which
        # is exactly what `KirchhoffLayer.flows_of_kind(q, layer.flow_kinds)` produces:
        # a thermal layer advected by both "airpath" and "door" edges needs no new operator,
        # only both kinds' endpoints in one array.
        self.flow_kinds = (flow_kind,) if isinstance(flow_kind, str) else tuple(flow_kind)
        # Metadata only: what this layer's state IS and what it is measured in.
        self.quantity, self.unit = quantity, unit
        # Metadata only: the units of this layer's nodal sources (W for heat, kg/s for
        # species), of its capacity (J/K, kg, m3), of the flows it advects on and of its
        # conduction conductances (W/K).
        self.source_unit, self.capacity_unit, self.flow_unit = source_unit, capacity_unit, flow_unit
        self.conductance_unit = conductance_unit
        self.boundary = net.canonical(boundary)
        self.n_species = n_species
        # Metadata only, like `quantity`/`unit`: the names of the species columns, which
        # `noodl.refs` uses to build and read multi-species tensors by name.
        self.species_names = None if species_names is None else tuple(species_names)
        if self.species_names is not None and len(self.species_names) != n_species:
            raise ValueError(
                f"TransportLayer '{name}': species_names has {len(self.species_names)} "
                f"entries for n_species={n_species}"
            )
        if self.species_names is not None and len(set(self.species_names)) != n_species:
            raise ValueError(
                f"TransportLayer '{name}': species_names {list(self.species_names)} repeat a "
                f"name; each species must have its own"
            )
        if scheme not in _TRANSPORT_SCHEMES:
            raise ValueError(
                f"TransportLayer '{name}': unknown scheme {scheme!r}; expected one of "
                f"{_TRANSPORT_SCHEMES}"
            )
        self.scheme = scheme
        # Nodes no edge of this layer's kinds touches are INACTIVE -- excluded
        # from the interior rather than left as an all-zero (singular) row. Conduction counts
        # as a touch: a wall-mass node with conduction edges and no airpath edge IS an
        # unknown of a thermal layer, and is not one of a species layer over the same
        # network. See `active_interior`, which is also what a caller must size `capacity`
        # with.
        # One or several conduction kinds (wall conduction, a surface film, a radiative
        # coefficient), as `flow_kind`: `conduction_kind` keeps the caller's spelling,
        # `conduction_kinds` is the tuple, empty when the layer has no conduction.
        self.conduction_kind = conduction_kind
        self.conduction_kinds = (
            () if conduction_kind is None
            else (conduction_kind,) if isinstance(conduction_kind, str)
            else tuple(conduction_kind)
        )
        kinds = (*self.flow_kinds, *self.conduction_kinds)
        self.interior_idx, self.inactive_idx = active_interior(net, kinds, self.boundary)
        self.boundary_idx = net.boundary_index(self.boundary)
        self.n_i = int(self.interior_idx.shape[0])
        self.n_b = int(self.boundary_idx.shape[0])
        self._inactive_names = [net.nodes[i] for i in self.inactive_idx.tolist()]
        self.storage_free_mask = self._storage_free_mask(net, name, storage_free)
        # Fixed at construction; read on every step, so kept as a Python bool rather than a
        # device-synchronising `.any()` each time.
        self._has_storage_free = bool(self.storage_free_mask.any())

        capacity = torch.as_tensor(capacity, dtype=net.dtype, device=net.device)
        if capacity.dim() == 0 or capacity.shape[-1] != self.n_i:
            cap_len = capacity.shape[-1] if capacity.dim() >= 1 else 0
            raise ValueError(
                f"TransportLayer '{name}': capacity has {cap_len} entries, "
                f"expected {self.n_i} active interior nodes"
            )
        negative = capacity < 0
        if bool(negative.any()):
            flat = negative.reshape(-1, self.n_i).any(0)
            names = [net.nodes[int(self.interior_idx[i])]
                     for i in flat.nonzero().flatten().tolist()]
            raise ValueError(
                f"TransportLayer '{name}': capacity must not be negative; negative at {names}"
            )
        free = self.storage_free_mask.to(capacity.device)
        invalid = (~(capacity > 0) & ~free) | torch.isnan(capacity)
        if bool(invalid.any()):
            flat = invalid.reshape(-1, self.n_i).any(0)
            names = [net.nodes[int(self.interior_idx[i])]
                     for i in flat.nonzero().flatten().tolist()]
            raise ValueError(
                f"TransportLayer '{name}': capacity must be strictly positive on every "
                f"non-storage-free active interior node (and not NaN); invalid at {names}"
            )
        self.capacity = self._effective(capacity)
        self.carrier = torch.as_tensor(carrier, dtype=net.dtype, device=net.device)

        b_flow = 0
        self._flow_slices: list[tuple[int, int]] = []
        for kind in self.flow_kinds:
            n_kind = int(net.edge_index(kind).numel())
            self._flow_slices.append((b_flow, b_flow + n_kind))
            b_flow += n_kind
        # The flow edges' endpoints, concatenated once here in `flow_kinds` order so that
        # every `_advection_operator` call is a plain attribute read (and so that a
        # multi-kind layer is one AdvectionOperator over all its flow edges, not several).
        # No flow kind at all (`flow_kind=()`) is a conduction-only layer: a heat network of
        # conductances and capacities with nothing advecting, whose `q` is empty.
        ends = [net.endpoints(kind) for kind in self.flow_kinds]
        empty = torch.zeros(0, dtype=torch.long, device=net.device)
        self._flow_src = torch.cat([e[0] for e in ends]) if ends else empty
        self._flow_tgt = torch.cat([e[1] for e in ends]) if ends else empty
        K = n_species
        if transmission is None:
            transmission = torch.ones(b_flow, dtype=net.dtype, device=net.device)
        transmission = torch.as_tensor(transmission, dtype=net.dtype, device=net.device)
        if is_stacked(transmission, b_flow, K):
            transmission = transmission.transpose(-1, -2)
        elif transmission.shape[-1] == b_flow:      # broadcast over the K species, any K
            transmission = transmission.unsqueeze(-2).expand(*transmission.shape[:-1], K, b_flow)
        else:
            raise ValueError(
                f"TransportLayer '{name}': transmission must have shape ({b_flow},) or "
                f"({b_flow}, {K}), got {tuple(transmission.shape)}"
            )
        self.transmission = transmission  # (..., K, b_flow)

        if kinetics is not None:
            kinetics = torch.as_tensor(kinetics, dtype=net.dtype, device=net.device)
            if kinetics.shape[-2:] != (K, K):
                raise ValueError(
                    f"TransportLayer '{name}': kinetics must have trailing shape "
                    f"({K}, {K}), got {tuple(kinetics.shape)}"
                )
            if kinetics.dim() == 2:
                kinetics = kinetics.unsqueeze(0).expand(self.n_i, K, K)
            elif kinetics.shape[-3] != self.n_i:
                raise ValueError(
                    f"TransportLayer '{name}': kinetics must have {self.n_i} node rows, "
                    f"got {kinetics.shape[-3]}"
                )
        self.kinetics = kinetics

        if removal is not None:
            removal = torch.as_tensor(removal, dtype=net.dtype, device=net.device)
            if removal.dim() == 1:
                if removal.shape[-1] != K:
                    raise ValueError(
                        f"TransportLayer '{name}': removal must have shape ({K},) or "
                        f"({self.n_i}, {K}), got {tuple(removal.shape)}"
                    )
                removal = removal.unsqueeze(0).expand(self.n_i, K)
            elif removal.shape[-1] != K or removal.shape[-2] != self.n_i:
                raise ValueError(
                    f"TransportLayer '{name}': removal must have shape ({K},) or "
                    f"({self.n_i}, {K}), got {tuple(removal.shape)}"
                )
        self.removal = removal

        # DILUTION (per species, in the carrier's units; `None` by default, so every
        # existing layer is unchanged): the balance
        #     V dx/dt = (In(q) - Out(q)) x - dilution * net(q) x + N x_b + sources,
        # `net(q)_i` the signed net inflow of the layer's flow edges into interior node `i`.
        # With balanced flows (`net = 0` wherever there is no source) it is the plain flux
        # form. Where the flows do NOT balance -- a compressible volume whose stored mass
        # changes, so that `net` is the rate of change of that mass -- `dilution = 0` is the
        # conservative flux form for a fixed `V` and `dilution = carrier` the ADVECTIVE form
        # `V dx/dt = sum_in carrier q (x_in - x)`, the balance of a quantity whose amount is
        # `V x` with `V` growing by `net`. Any value in between (an ideal gas's energy, whose
        # storage coefficient `cv` is not its carrier `cp`) is the balance of an amount whose
        # own capacity grows by `dilution * net`. With `dilution` set the capacity is a rate
        # COEFFICIENT, evaluated at the end of the step: `capacity_prev` is not used.
        if dilution is not None:
            dilution = torch.as_tensor(dilution, dtype=net.dtype, device=net.device)
            if dilution.dim() == 0:
                dilution = dilution.expand(K)
            if dilution.shape != (K,):
                raise ValueError(
                    f"TransportLayer '{name}': dilution must be a scalar or have shape "
                    f"({K},), got {tuple(dilution.shape)}"
                )
        self.dilution = dilution
        # `dilution_mode="withdrawal"` reads only the POSITIVE part of `net(q)`: the balance
        #     V dx/dt = (In(q) - Out(q)) x - dilution * max(net(q), 0) x + N x_b + sources
        # of a fixed volume whose flows are balanced by nodal sources and sinks of the
        # CARRIER. Where the flow edges deliver more than they take away (`net > 0`) the
        # surplus is a withdrawal that leaves at the node's own value; where they take away
        # more (`net < 0`) the deficit is an injection of carrier with no content of its own,
        # which the outflow carries away and so dilutes the node: whatever content it brings
        # is the caller's `sources`, never a negative removal. The default "signed" mode is
        # the changing-volume balance above, unchanged.
        if dilution_mode not in ("signed", "withdrawal"):
            raise ValueError(
                f"TransportLayer '{name}': unknown dilution_mode {dilution_mode!r}; "
                f"expected 'signed' or 'withdrawal'"
            )
        if dilution_mode != "signed" and dilution is None:
            raise ValueError(
                f"TransportLayer '{name}': dilution_mode={dilution_mode!r} needs a dilution"
            )
        self.dilution_mode = dilution_mode

        if self.conduction_kinds:
            if conductance is None:
                raise ValueError(
                    f"TransportLayer '{name}': conductance is required when "
                    f"conduction_kind is given"
                )
            # The conduction edges' ENDPOINTS, never the (n, b_c) incidence matrix and never
            # the (n, n) Laplacian, are this layer's whole representation of its conduction
            # topology; `operator()`, the dense reference, forms its (n, n) `L` from it on
            # demand (`_conduction_matrix`).
            ends = [net.endpoints(kind) for kind in self.conduction_kinds]
            self._conduction_sizes = tuple(len(e[0]) for e in ends)
            csrc = torch.cat([e[0] for e in ends]) if len(ends) > 1 else ends[0][0]
            ctgt = torch.cat([e[1] for e in ends]) if len(ends) > 1 else ends[0][1]
            b_c = len(csrc)
            g = torch.as_tensor(conductance, dtype=net.dtype, device=net.device)
            # Validate explicitly rather than let a mismatched length reach the assembly:
            # with a single conduction_kind edge (b_c == 1), an einsum over the repeated "e"
            # subscript would broadcast a wrongly-shaped g (e.g. length 2) and sum it in,
            # giving a silently wrong conductance matrix rather than a ValueError.
            if g.dim() == 0 or g.shape[-1] != b_c:
                raise ValueError(
                    f"TransportLayer '{name}': conductance must have shape ({b_c},), "
                    f"got {tuple(g.shape)}"
                )
            self._refuse_negative_conductance(g, csrc, ctgt)
            self._conduction_edges: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = (
                csrc,
                ctgt,
                g,
            )
        else:
            self._conduction_edges = None
            self._conduction_sizes = ()

        if not torch.all(self.carrier > 0):
            raise ValueError(
                f"TransportLayer '{name}': carrier must be strictly positive everywhere "
                f"(AdvectionOperator folds carrier into flow as flow = carrier * q, which "
                f"only preserves sign(q) and |carrier * q| == carrier * |q| when carrier > "
                f"0); got minimum value {self.carrier.min().item()}"
            )
        self._interior_of_node = torch.full((net.n,), -1, dtype=torch.long, device=net.device)
        self._interior_of_node[self.interior_idx] = torch.arange(
            self.n_i, dtype=torch.long, device=net.device
        )
        self._plan_folding(scheme)

    def _storage_free_mask(self, net: Network, name: str,
                           storage_free: Sequence[Node]) -> torch.Tensor:
        """`(n_i,)` bool: True at the interior nodes that hold no amount."""
        mask = torch.zeros(self.n_i, dtype=torch.bool, device=self.interior_idx.device)
        nodes = net.canonical(list(storage_free)) if storage_free else []
        if not nodes:
            return mask
        position = {int(i): k for k, i in enumerate(self.interior_idx.tolist())}
        outside = [n for n in nodes if net.node_index(n) not in position]
        if outside:
            raise ValueError(
                f"TransportLayer '{name}': storage_free nodes {outside} are not active "
                f"interior nodes of this layer"
            )
        for n in nodes:
            mask[position[net.node_index(n)]] = True
        return mask

    # ------------------------------------------------------------ folded nodes
    def _plan_folding(self, scheme: str) -> None:
        """Decide which storage-free nodes are folded into their neighbours (see the class
        docstring) and prepare the layer over the remaining nodes that steps them.

        A storage-free node is folded when no flow edge touches it and the construction-time
        `removal` and `kinetics` are zero there. The others (a plenum with throughflow) keep
        their algebraic row, which needs `scheme="backward_euler"`."""
        n_i, K = self.n_i, self.n_species
        self.folded_mask = torch.zeros(n_i, dtype=torch.bool, device=self.interior_idx.device)
        self._fold_plan: FoldPlan | None = None
        self._kept: _KeptNodes | None = None
        self._fold_cache = None
        if not self._has_storage_free:
            return
        net = self.net
        touched = torch.zeros(net.n, dtype=torch.bool, device=self.interior_idx.device)
        touched[self._flow_src] = True
        touched[self._flow_tgt] = True
        acting = torch.zeros_like(self.folded_mask)
        if self.removal is not None:
            acting |= (self.removal != 0).reshape(-1, n_i, K).any(0).any(-1).to(acting.device)
        if self.kinetics is not None:
            acting |= (self.kinetics != 0).reshape(-1, n_i, K * K).any(0).any(-1).to(
                acting.device)
        folded = self.storage_free_mask & ~touched[self.interior_idx] & ~acting
        algebraic = self.storage_free_mask & ~folded
        if scheme != "backward_euler" and bool(algebraic.any()):
            names = [net.nodes[int(self.interior_idx[i])]
                     for i in algebraic.nonzero().flatten().tolist()]
            raise ValueError(
                f"TransportLayer '{self.name}': storage-free nodes {names} hold no amount and "
                f"carry flow (or a removal or reaction term), so their balance is algebraic "
                f"in every step; that needs scheme='backward_euler', got {scheme!r} (storage-free "
                f"nodes joined only by conduction are folded into their neighbours and take "
                f"any scheme)"
            )
        if not bool(folded.any()):
            return
        # Every interior node folded (a heat network with no heat capacity at all) leaves no
        # stored node: a step is then the recovery alone, from the boundary values and the
        # sources at the end of the step (`_step_folded`, `_steady_folded`).
        csrc, ctgt, _ = self._conduction_edges
        plan = plan_folding(
            name=self.name, nodes=net.nodes, interior_idx=self.interior_idx,
            folded_mask=folded, src=csrc, tgt=ctgt, boundary_idx=self.boundary_idx, n=net.n,
        )
        self.folded_mask = folded
        self._fold_plan = plan

        # The layer over the kept nodes: the folded nodes taken out of the interior (no
        # edge of the folded network touches them, so they are like inactive nodes) and the
        # folded network's conduction edges in place of this layer's own. Only that
        # STRUCTURE is fixed here; everything else (capacity, removal, kinetics, carrier,
        # ...) is read from this layer when the kept-node step uses it (`_KeptNodes`), so an
        # attribute reassigned after construction reaches the folded step too.
        kept_nodes = self.interior_idx.index_select(0, plan.kept)
        folded_nodes = self.interior_idx.index_select(0, plan.folded)
        kept_free = self.storage_free_mask.index_select(0, plan.kept)
        of_node = torch.full((net.n,), -1, dtype=torch.long, device=net.device)
        of_node[kept_nodes] = torch.arange(
            int(kept_nodes.numel()), dtype=torch.long, device=net.device
        )
        b_r = int(plan.src.numel())
        structure = {
            "interior_idx": kept_nodes,
            "n_i": int(kept_nodes.numel()),
            "inactive_idx": torch.cat([self.inactive_idx, folded_nodes]),
            "_inactive_names": self._inactive_names + [net.nodes[i]
                                                       for i in folded_nodes.tolist()],
            "storage_free_mask": kept_free,
            "_has_storage_free": bool(kept_free.any()),
            "folded_mask": torch.zeros_like(kept_free),
            "_interior_of_node": of_node,
            # Its conductance is always handed in per call (`Folded.conductance`); the
            # stored value is never read.
            "_conduction_edges": (
                (plan.src, plan.tgt,
                 torch.zeros(b_r, dtype=self._conduction_edges[2].dtype, device=net.device))
                if b_r else None),
            "conduction_kinds": ("folded",) if b_r else (),
            "_conduction_sizes": (b_r,) if b_r else (),
            "_fold_plan": None, "_kept": None, "_fold_cache": None,
        }
        self._kept = _KeptNodes(self, plan.kept, structure)

    def _call_scheme(self, scheme: str | None) -> str:
        """This call's scheme: `scheme`, or the layer's own when it is `None`. A scheme
        other than the layer's is checked as the constructor checks it: by name, and only
        `"backward_euler"` on a layer whose storage-free nodes keep an algebraic row."""
        if scheme is None or scheme == self.scheme:
            return self.scheme
        if scheme not in _TRANSPORT_SCHEMES:
            raise ValueError(
                f"TransportLayer '{self.name}': unknown scheme {scheme!r}; expected one of "
                f"{_TRANSPORT_SCHEMES}"
            )
        if scheme != "backward_euler" and bool((self.storage_free_mask & ~self.folded_mask).any()):
            raise ValueError(
                f"TransportLayer '{self.name}': its storage-free nodes with throughflow (or a "
                f"removal or reaction term) keep an algebraic row, which needs "
                f"scheme='backward_euler', got {scheme!r}"
            )
        return scheme

    def _move_with(self, mover) -> None:
        """Move as every layer does, then drop the cached folding: it is recomputed at the
        new device and precision on the next call."""
        super()._move_with(mover)
        if getattr(self, "_fold_cache", None) is not None:
            self._fold_cache = None

    def _folded_conductance_arg(
        self, conductance: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, bool | None]:
        """`_conductance_arg` for a folded layer: `(g, some_zero)`, `some_zero` whether a
        conductance touching a folded node is zero (`None` without a per-call conductance),
        for `_fold_conductance`. The sign check and that zero check read the device once."""
        g = self._conductance_arg(conductance, check_sign=False)
        if g is None:
            return None, None
        negative, some_zero = torch.stack(
            [(g.detach() < 0).any(), zero_touching_folded(self._fold_plan, g)]).tolist()
        if negative:
            self._refuse_negative_conductance(g, self._conduction_edges[0],
                                              self._conduction_edges[1])
        return g, some_zero

    def _fold_conductance(self, conductance: torch.Tensor | None,
                          some_zero: bool | None = None) -> Folded:
        """This call's folding, from the per-call conductance (validated) or else the
        layer's own; the latter is computed once and kept, unless it requires grad. The
        kept folding belongs to the conductance tensor and its version counter, so a new
        tensor or an in-place edit of it refolds. `some_zero` is
        `_folded_conductance_arg`'s, for a per-call conductance."""
        g = self._conduction_edges[2] if conductance is None else conductance
        if conductance is None and not g.requires_grad:
            cache = self._fold_cache
            if cache is not None and cache[0] is g and cache[1] == g._version:
                return cache[2]
            folded = fold_conductance(self._fold_plan, g.to(torch.float64),
                                      self._refuse_closed_folded)
            self._fold_cache = (g, g._version, folded)
            return folded
        return fold_conductance(self._fold_plan, g.to(torch.float64),
                                self._refuse_closed_folded, some_zero)

    def _refuse_closed_folded(self, bucket, start: torch.Tensor, linked: torch.Tensor) -> None:
        """Raise `ValueError` naming the groups of folded nodes in which some node reaches
        no stored node or boundary through positive conductances this call (on any batch
        instance) and is not held (a held node has no positive conductance at all)."""
        reach = _reached_from(start, bucket.inner_row, bucket.inner_col, linked)
        cut = (~reach).any(0)
        if not bool(cut.any()):
            return
        groups = cut.reshape(bucket.groups, bucket.size).any(-1)
        rows = groups.repeat_interleave(bucket.size)
        names = [self.net.nodes[int(self.interior_idx[p])]
                 for p in bucket.folded[rows].tolist()]
        raise ValueError(
            f"TransportLayer '{self.name}': storage-free nodes {names} are joined by "
            f"conduction this call only to each other (every conductance from them to a "
            f"stored node or a boundary is zero); nothing sets their value"
        )

    def _node_major(self, stacked: torch.Tensor, n_nodes: int) -> torch.Tensor:
        """Stacked `(..., K * n_nodes)` -> node-major `(..., n_nodes, K)`."""
        return stacked.reshape(*stacked.shape[:-1], self.n_species, n_nodes).transpose(-1, -2)

    def _stacked_of(self, node_major: torch.Tensor) -> torch.Tensor:
        """Node-major `(..., n_nodes, K)` -> stacked `(..., K * n_nodes)`."""
        return node_major.transpose(-1, -2).reshape(*node_major.shape[:-2], -1)

    def _node_major_f64(self, x: torch.Tensor, n_nodes: int,
                        arg_name: str) -> tuple[torch.Tensor, bool]:
        """`x` in the caller's layout (`(..., n_nodes, K)`, or `(..., n_nodes)` for one
        species) as float64 node-major `(..., n_nodes, K)`, and whether it came reduced."""
        stacked, reduced = self._to_stacked(x.to(torch.float64), n_nodes, arg_name)
        return self._node_major(stacked, n_nodes), reduced

    def _interior_sources(self, sources: torch.Tensor) -> tuple[torch.Tensor, bool]:
        """Full-node `sources`, checked once (`_sources_interior`), as the interior rows in
        float64 node-major `(..., n_i, K)`, and whether they came reduced."""
        return self._node_major_f64(
            self._sources_interior(sources.to(torch.float64)), self.n_i, "sources")

    def _kept_capacity(self, capacity: torch.Tensor | None) -> torch.Tensor | None:
        """A per-call capacity, checked, at the kept nodes; `None` stays `None` (the kept
        layer then reads this layer's own)."""
        if capacity is None:
            return None
        return self._capacity_arg(capacity).index_select(-1, self._fold_plan.kept)

    def _kept_removal(self, removal: torch.Tensor | None) -> torch.Tensor | None:
        """A per-call removal rate, checked, at the kept nodes; `None` stays `None`.

        A folded node has no removal term (one nonzero at construction keeps the node
        unfolded), so a per-call removal that is nonzero there is refused by name rather
        than dropped."""
        if removal is None:
            return None
        r = self._removal_arg(removal)
        at_folded = (r.detach().index_select(-2, self._fold_plan.folded) != 0)
        at_folded = at_folded.reshape(-1, *at_folded.shape[-2:]).any(0).any(-1)
        if bool(at_folded.any()):
            names = [self.net.nodes[int(self.interior_idx[self._fold_plan.folded[p]])]
                     for p in at_folded.nonzero().flatten().tolist()]
            raise ValueError(
                f"TransportLayer '{self.name}': a per-call removal is nonzero at folded "
                f"storage-free nodes {names}; a folded node has no removal term (give the "
                f"removal there at construction, which keeps the node as an algebraic row "
                f"under scheme='backward_euler')"
            )
        return r.index_select(-2, self._fold_plan.kept)

    def _fold_sources(self, folded: Folded, src_n: torch.Tensor):
        """`(sources_kept, ys)`: the interior sources `src_n` (from `_interior_sources`)
        with the folded nodes' handed on to their neighbours, in full node order with the
        folded rows zero, and the folded nodes' own source terms their recovery reads."""
        src_k, ys = fold_sources(self._fold_plan, folded, src_n)
        sources_kept = src_k.new_zeros(src_k.shape[:-2] + (self.net.n, self.n_species))
        sources_kept = sources_kept.index_copy(-2, self._kept.interior_idx, src_k)
        return sources_kept, ys

    def _recover(self, folded, ys, x_kept, x_boundary, x_held, y_scale=1.0) -> torch.Tensor:
        """The interior values, node-major, from the kept nodes' (see `_folding.recover`)."""
        return recover(
            self._fold_plan, folded, ys, x_kept, x_boundary,
            kept_nodes=self._kept.interior_idx, boundary_idx=self.boundary_idx,
            n=self.net.n,
            x_held=x_held, y_scale=y_scale,
        )

    def _folded_held_sources_dropped(self, folded: Folded, q: torch.Tensor,
                                     sources: torch.Tensor,
                                     conductance: torch.Tensor | None) -> int:
        """`_held_sources_dropped` for a folded layer, skipped when no node can be held.

        A folded node is held only when every conductance touching it is zero this call,
        and the folding then reports that some conductance there is zero (its `idle` is not
        `None`). The other storage-free nodes (with throughflow) are the kept layer's.
        Without either, the count is 0 and costs nothing."""
        if not self._kept._has_storage_free and all(
                idle is None for *_, idle in folded.blocks):
            return 0
        return self._held_sources_dropped(
            q, sources, self._conduction_edges[2] if conductance is None else conductance)

    def _step_folded(
        self, x, q, sources, x_boundary, dt, *, on_failure, capacity, capacity_prev, removal,
        transmission, conductance, want_transfer, diagnostics, x_boundary_end,
        x_boundary_rates, scheme, sources_prev,
    ):
        """`_step` for a layer with folded nodes: step the kept nodes on the folded network,
        then recover the folded nodes from the kept nodes' end-of-step values, the boundary
        values at the end of the step and the sources. The boundary transfer is computed on
        the whole network from the time integrals, recovered the same way (the recovery is
        linear), so heat leaving through a folded node is counted where it arrives. With
        `sources_prev` (trapezoidal) the kept nodes see both ends' folded sources, and the
        folded nodes' time integrals read the mean of both ends' source terms."""
        dtype = torch.float64
        n_i = self.n_i
        x_n, reduced = self._node_major_f64(x, n_i, "x")
        g, some_zero = self._folded_conductance_arg(conductance)
        folded = self._fold_conductance(g, some_zero)
        src_n = self._interior_sources(sources)[0]
        prev_kept = None
        if sources_prev is None:
            sources_kept, ys = self._fold_sources(folded, src_n)
        else:
            # Both ends' sources folded in one batched pass, stacked on a leading axis; the
            # recovery reads the end-of-step source terms only.
            both = torch.stack(torch.broadcast_tensors(
                src_n, self._interior_sources(sources_prev)[0]))
            both_kept, both_ys = self._fold_sources(folded, both)
            sources_kept, prev_kept = both_kept[0], both_kept[1]
            ys = None if both_ys is None else [y[0] for y in both_ys]
        kept = self._kept
        kept_removal = self._kept_removal(removal)    # refused at a folded node, kept or not
        if kept.n_i == 0:           # every node folded: no stored node, nothing to step
            result = x_n.new_zeros(x_n.shape[:-2] + (0, self.n_species))
            integral = x_n.new_zeros(x_n.shape[:-2] + (0,))
        else:
            result, integral = kept._step(
                x_n.index_select(-2, self._fold_plan.kept), q, sources_kept, x_boundary, dt,
                on_failure=on_failure, capacity=self._kept_capacity(capacity),
                capacity_prev=self._kept_capacity(capacity_prev),
                removal=kept_removal, transmission=transmission,
                conductance=folded.conductance,
                want_transfer=want_transfer, diagnostics=diagnostics,
                x_boundary_end=x_boundary_end, x_boundary_rates=x_boundary_rates,
                return_integral=True, scheme=scheme, sources_prev=prev_kept,
            )
        if diagnostics is not None:
            diagnostics["held_sources_dropped"] = self._folded_held_sources_dropped(
                folded, q, sources, g)
        xb_n, _ = self._node_major_f64(
            x_boundary if x_boundary_end is None else x_boundary_end, self.n_b, "x_boundary")
        if isinstance(result, SolveResult):
            full = self._recover(folded, ys, self._node_major(result.x, kept.n_i), xb_n, x_n)
            return dataclasses.replace(result, x=self._stacked_of(full)), None
        x_new = self._recover(folded, ys, result.to(dtype), xb_n, x_n)
        if on_failure == "return":  # every node folded: the recovery alone, no solve
            return _recovered_only(self._stacked_of(x_new)), None
        x_new = self._from_stacked(self._stacked_of(x_new).to(x.dtype), n_i, reduced)
        if not want_transfer:
            return x_new, None
        xb_s, _ = self._to_stacked(x_boundary.to(dtype), self.n_b, "x_boundary")
        if sources_prev is not None:     # the folded nodes' source terms, both ends' mean
            _, ys = self._fold_sources(
                folded, self._interior_sources(0.5 * (sources_prev + sources))[0])
        x_int = self._recover(folded, ys, self._node_major(integral, kept.n_i),
                              dt * self._node_major(xb_s, self.n_b), dt * x_n, y_scale=dt)
        op = self._advection_operator(
            q.to(dtype), self._capacity_arg(capacity),
            self._coefficient_map(self._removal_arg(removal),
                                  self._transmission_arg(transmission), g),
        )
        transfer = op.boundary_net_inflow(self._stacked_of(x_int), dt * xb_s)
        return x_new, self._from_stacked(transfer.to(x.dtype), self.n_b, reduced)

    def _steady_folded(self, q, sources, x_boundary, *, on_failure, capacity, removal,
                       transmission, conductance, diagnostics):
        """`steady` for a layer with folded nodes: the kept nodes' steady state on the
        folded network, then the folded nodes recovered from it. A folded node nothing
        passes through is refused first, as every storage-free node is."""
        out_dtype = torch.promote_types(torch.promote_types(q.dtype, sources.dtype),
                                        x_boundary.dtype)
        dtype = torch.float64
        g, some_zero = self._folded_conductance_arg(conductance)
        self._refuse_idle_storage_free(q.to(dtype),
                                       self._conduction_edges[2] if g is None else g)
        folded = self._fold_conductance(g, some_zero)
        src_n, reduced = self._interior_sources(sources)
        sources_kept, ys = self._fold_sources(folded, src_n)
        xb_n, _ = self._node_major_f64(x_boundary, self.n_b, "x_boundary")
        kept = self._kept
        kept_removal = self._kept_removal(removal)    # refused at a folded node, kept or not
        if kept.n_i == 0:           # every node folded: the recovery alone
            batch = broadcast_shapes(sources_kept.shape[:-2], xb_n.shape[:-2])
            result = sources_kept.new_zeros(batch + (0, self.n_species))
        else:
            result = kept.steady(
                q, sources_kept, x_boundary, on_failure=on_failure,
                capacity=self._kept_capacity(capacity), removal=kept_removal,
                transmission=transmission, conductance=folded.conductance,
                diagnostics=diagnostics,
            )
        if isinstance(result, SolveResult):
            full = self._recover(folded, ys, self._node_major(result.x.to(dtype), kept.n_i),
                                 xb_n, None)
            return dataclasses.replace(result, x=self._stacked_of(full).to(out_dtype))
        x = self._recover(folded, ys, result.to(dtype), xb_n, None)
        if on_failure == "return":  # every node folded: the recovery alone, no solve
            return _recovered_only(self._stacked_of(x).to(out_dtype))
        return self._from_stacked(self._stacked_of(x).to(out_dtype), self.n_i, reduced)

    def _held_steady(
        self, sources, x_boundary, hold, conductance, *, on_failure: str = "raise"
    ) -> torch.Tensor | SolveResult:
        """`steady(..., hold=...)`: the stored nodes held at `hold`, the folded nodes
        recovered from them, the boundary values and the sources."""
        if bool((self.storage_free_mask & ~self.folded_mask).any()):
            raise NotImplementedError(
                f"TransportLayer '{self.name}': a steady solve holding the stored nodes "
                f"(hold=) is not implemented for storage-free nodes with throughflow"
            )
        if getattr(self, "_fold_plan", None) is None:
            if on_failure == "return":
                x_s, _ = self._to_stacked(hold, self.n_i, "hold")
                return _recovered_only(x_s)
            return hold
        x_n, reduced = self._node_major_f64(hold, self.n_i, "hold")
        folded = self._fold_conductance(*self._folded_conductance_arg(conductance))
        _, ys = self._fold_sources(folded, self._interior_sources(sources)[0])
        xb_n, _ = self._node_major_f64(x_boundary, self.n_b, "x_boundary")
        x = self._recover(folded, ys, x_n.index_select(-2, self._fold_plan.kept), xb_n, x_n)
        x_s = self._stacked_of(x).to(hold.dtype)
        if on_failure == "return":
            return _recovered_only(x_s)
        return self._from_stacked(x_s, self.n_i, reduced)

    def _effective(self, cap: torch.Tensor) -> torch.Tensor:
        """`cap` with 1 at the storage-free nodes: their rows are balances of amount rates,
        which a unit capacity leaves unchanged."""
        if not self._has_storage_free:
            return cap
        free = self.storage_free_mask.to(cap.device)
        return torch.where(free, torch.ones_like(cap), cap)

    def _stored_only(self, rates: torch.Tensor | None, trailing: int) -> torch.Tensor | None:
        """`rates` (node rows, then `trailing` species axes) with the storage-free rows set
        to 0: removal and reactions act on a stored amount, and these nodes hold none.
        Replaced with `torch.where`, not multiplied by a mask, so that a rate a caller
        computed as 0 / 0 at a zero capacity never reaches the solve as NaN."""
        if rates is None or not self._has_storage_free:
            return rates
        free = self.storage_free_mask.to(rates.device).reshape((-1,) + (1,) * trailing)
        return torch.where(free, torch.zeros_like(rates), rates)

    def _storage_stacked(
        self, q: torch.Tensor, dtype: torch.dtype, conductance: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """`(..., K * n_i)`, stacked like the state: 0 on the row of a storage-free node
        that flow or conduction passes through this step (its algebraic balance), 1
        elsewhere. A storage-free node with nothing passing through it keeps its value: its
        row is `x_new = x_old`. `None` when the layer has no storage-free nodes. A 0/1
        switch on the flows, so it carries no gradient."""
        if not self._has_storage_free:
            return None
        with torch.no_grad():
            a = q.abs().to(dtype)
            full = torch.zeros(a.shape[:-1] + (self.net.n,), dtype=dtype, device=a.device)
            full = full.index_add(-1, self._flow_tgt, a).index_add(-1, self._flow_src, a)
            if conductance is not None:
                csrc, ctgt, _ = self._conduction_edges
                g = conductance.abs().to(dtype)
                cond = torch.zeros(g.shape[:-1] + (self.net.n,), dtype=dtype, device=g.device)
                full = full + cond.index_add(-1, ctgt, g).index_add(-1, csrc, g)
            through = full.index_select(-1, self.interior_idx)
            algebraic = self.storage_free_mask.to(through.device) & (through > 0)
            s = torch.where(algebraic, torch.zeros_like(through), torch.ones_like(through))
        s = s.unsqueeze(-2).expand(*s.shape[:-1], self.n_species, self.n_i)
        return s.reshape(*s.shape[:-2], self.n_species * self.n_i)

    def _storage_free_stacked(self, device: torch.device) -> torch.Tensor:
        """`storage_free_mask` stacked like the state, `(K * n_i,)`."""
        return self.storage_free_mask.to(device).repeat(self.n_species)

    def _refuse_idle_storage_free(self, q: torch.Tensor,
                                  conductance: torch.Tensor | None) -> None:
        """A steady solve has no value for a storage-free node that nothing passes through
        (its row is empty): refuse it, naming the nodes, instead of a singular solve."""
        storage = self._storage_stacked(q, torch.float64, conductance)
        idle = self._storage_free_stacked(storage.device) & (storage > 0)
        if not bool(idle.any()):
            return
        rows = idle.reshape(-1, idle.shape[-1]).any(0).reshape(self.n_species, self.n_i).any(0)
        names = [self.net.nodes[int(self.interior_idx[i])]
                 for i in rows.nonzero().flatten().tolist()]
        raise ValueError(
            f"TransportLayer '{self.name}' steady: nothing passes through storage-free "
            f"node(s) {names} (no flow, no conduction); they hold no amount, so a steady "
            f"solve has no value for them"
        )

    def _refuse_undefined_steady(self, q: torch.Tensor, cap: torch.Tensor,
                                 coefficients: Mapping[str, torch.Tensor]) -> AdvectionOperator:
        """Refuse a steady solve whose operator is singular because a stored row has no way
        out. The operator's entries, times the row's capacity, are amount rates: entry
        (i, j) off the diagonal moves amount from row j into row i, and a column that does
        not sum to zero gains or loses amount (a boundary outflow, a removal, a filter loss,
        a reaction). A stored row that cannot reach such a column through the off-diagonal
        entries keeps everything that enters it: its steady state is undefined without a
        source and unbounded with one. A row nothing leaves at all (a zero diagonal: no
        outflow, no conduction, no removal) is the one-row case, named separately.
        Checked on every batch instance; a 0/1 decision on the flows, so no gradient."""
        with torch.no_grad():
            op = self._advection_operator(
                q.detach(), cap.detach(), {k: v.detach() for k, v in coefficients.items()})
            row, col, values = op.assemble_sparse()
            m = self.n_species * self.n_i
            amount = values * cap.detach().to(values.dtype).index_select(-1, row % self.n_i)
            batch = broadcast_shapes(amount.shape[:-1], op.diagonal().shape[:-1])
            # `numel()` rather than -1: a network with no off-diagonal entry at all (a lone
            # stored node) has no entries to infer the batch size from
            amount = amount.expand(batch + amount.shape[-1:]).reshape(
                torch.Size(batch).numel(), amount.shape[-1])
            diag = op.diagonal().expand(batch + (m,)).reshape(-1, m)
            zeros = amount.new_zeros(amount.shape[0], m)
            column = zeros.index_add(-1, col, amount)
            scale = zeros.index_add(-1, col, amount.abs())
            # Exact conservation cancels to rounding, a loss or a gain does not.
            exits = column.abs() > 1e-12 * scale
            linked = (row != col) & (amount != 0)
            reach = _reached_from(exits, row, col, linked)
            stored = ~self._storage_free_stacked(reach.device)
            closed = (~reach & stored).any(0)
            if not bool(closed.any()):
                return op
            idle = (diag == 0).any(0) & closed

        def nodes(rows: torch.Tensor) -> list[Node]:
            hit = rows.reshape(self.n_species, self.n_i).any(0)
            return [self.net.nodes[int(self.interior_idx[i])]
                    for i in hit.nonzero().flatten().tolist()]

        parts = []
        if bool(idle.any()):
            parts.append(f"nothing leaves stored node(s) {nodes(idle)} (no outflow, no "
                         f"conduction, no removal)")
        if bool((closed & ~idle).any()):
            parts.append(f"stored node(s) {nodes(closed & ~idle)} form a closed group: what "
                         f"enters them never reaches a boundary outflow, a removal or a "
                         f"filter loss")
        raise UndefinedSteadyState(
            f"TransportLayer '{self.name}' steady: {'; '.join(parts)}. The steady state "
            f"there is undefined without a source and unbounded with one; solve it with "
            f"transient steps instead, or give the node(s) an exchange (a flow or "
            f"conduction to a boundary, or a removal)",
            layer=self.name, nodes=nodes(closed),
        )

    def _held_sources_dropped(self, q: torch.Tensor, sources: torch.Tensor,
                              conductance: torch.Tensor | None) -> int:
        """The number of nonzero source entries (instance, species, node) at storage-free
        nodes that nothing passes through this step. Such a node holds no amount and keeps
        its value, so the step drops the source there (no airflow through a plenum: its coil
        delivers nothing)."""
        storage = self._storage_stacked(q, torch.float64, conductance)
        held = self._storage_free_stacked(storage.device) & (storage > 0)
        src, _ = self._to_stacked(self._sources_interior(sources), self.n_i, "sources")
        return int((held & (src.detach() != 0)).sum())

    def _resolve_solver(
        self, batch_size: int, *, op=None, rhs: torch.Tensor | None = None,
    ) -> dict:
        """The kwargs `solvers.select.solve` should see for THIS layer's `linear_solver`,
        resolved PER SOLVE: `select.transport_solver_kwargs` holds the rule (the "auto"
        policy and its two hazards). Every linear solve this layer runs goes through here,
        the backward adjoint via the kwargs `_LinearSolve` saves.
        """
        return transport_solver_kwargs(
            self.linear_solver, batch_size, op=op, rhs=rhs, layer_name=self.name
        )

    def _conduction_matrix(self, dtype: torch.dtype) -> torch.Tensor | None:
        """The (..., n, n) conduction Laplacian `A_c diag(g) A_c^T`, or None if no conduction.

        Built HERE, on demand, from the endpoint tuple rather than held as `self.L`: only
        `operator()` -- the dense reference, which is (..., K, n, n) anyway -- wants a matrix,
        and every other path goes through `AdvectionOperator`'s own sparse conduction term.
        When there is no conduction this returns None rather than an (n, n) block of zeros,
        so the reference skips a subtraction instead of allocating n^2 doubles to subtract
        nothing.

        One `index_add` of the shared stencil's COO triplets on a flattened (n*n,) view, out of
        place and broadcasting over any leading batch dims `g` carries.
        """
        if self._conduction_edges is None:
            return None
        csrc, ctgt, g = self._conduction_edges
        g = g.to(dtype)
        n = self.net.n
        row, col, values = laplacian_coo(csrc, ctgt, g)
        flat = torch.zeros(g.shape[:-1] + (n * n,), dtype=dtype, device=g.device)
        flat = flat.index_add(-1, row * n + col, values)
        return flat.reshape(g.shape[:-1] + (n, n))

    def _capacity_arg(self, capacity: torch.Tensor | None) -> torch.Tensor:
        """Validate an optional PER-STEP capacity, else `self.capacity`.

        The construction-time capacity is the default and nothing changes for a layer whose
        storage is fixed. A layer whose capacity is a function of the state -- a sewer
        conduit's wetted volume, a headspace volume above a moving water surface -- is
        handed a fresh tensor per step, computed by the closure that owns the hydraulics and
        passed in by `Model._pass` from the driver `"<layer>.capacity"`. It must be strictly
        POSITIVE on every active interior node: a node with zero capacity cannot hold a
        concentration at all (its `dx/dt = .../V` is infinite), which is a modelling error
        to name, not a division to let through. The one exception is a storage-free node
        (`storage_free`), which holds nothing and may have zero capacity; it is given the
        unit stand-in capacity its algebraic row is written with. A negative capacity is
        refused everywhere.
        """
        if capacity is None:
            return self.capacity
        cap = torch.as_tensor(capacity, device=self.net.device)
        if cap.dim() == 0 or cap.shape[-1] != self.n_i:
            got = cap.shape[-1] if cap.dim() >= 1 else 0
            raise ValueError(
                f"TransportLayer '{self.name}': capacity has {got} entries "
                f"(shape {tuple(cap.shape)}), expected {self.n_i} active interior nodes"
            )
        free = self.storage_free_mask.to(cap.device)
        nonpositive = ~(cap >= 0) | (~(cap > 0) & ~free)
        if bool(nonpositive.any()):
            flat = nonpositive.reshape(-1, nonpositive.shape[-1]).any(0)
            names = [
                self.net.nodes[int(self.interior_idx[i])]
                for i in flat.nonzero().flatten().tolist()
            ]
            raise ValueError(
                f"TransportLayer '{self.name}': capacity must be strictly positive on "
                f"every active interior node; non-positive at {names}"
            )
        return self._effective(cap)

    def _advection_operator(
        self,
        q: torch.Tensor,
        capacity: torch.Tensor | None = None,
        coefficients: Mapping[str, torch.Tensor] | None = None,
    ) -> AdvectionOperator:
        """The operator at flows `q`, capacity `capacity` (default the layer's) and the given
        coefficient tensors (default the layer's own). Inside a `build_system` the
        coefficients MUST be the explicit ones handed in, never `self`'s: a coefficient read
        from `self` inside `build_system` gets no gradient."""
        if coefficients is None:
            names, values = self._coefficients()
            coefficients = dict(zip(names, values, strict=True))
        dtype = q.dtype
        src, tgt = self._flow_src, self._flow_tgt
        conduction = None
        if self._conduction_edges is not None:
            csrc, ctgt, _ = self._conduction_edges
            conduction = (csrc, ctgt, coefficients["conductance"].to(dtype))
        cap = self.capacity if capacity is None else capacity
        # Removal, kinetics and the dilution rate act on a stored amount; a storage-free
        # node holds none, so its rows carry none of them.
        kinetics = self._stored_only(coefficients.get("kinetics"), 2)
        removal = self._stored_only(
            self._with_dilution(
                coefficients.get("removal"), coefficients.get("dilution"), q, cap.to(dtype)
            ),
            1,
        )
        return AdvectionOperator(
            src, tgt,
            flow=coefficients["carrier"].to(dtype) * q,
            transmission=coefficients["transmission"].to(dtype),
            capacity=cap.to(dtype),
            n_interior=self.n_i,
            interior_of_node=self._interior_of_node,
            kinetics=None if kinetics is None else kinetics.to(dtype),
            removal=None if removal is None else removal.to(dtype),
            conduction=conduction,
            # This layer's PRESCRIBED nodes, in the caller's own `boundary` order. Passed
            # explicitly because "not interior" is no longer the same set: an inactive node
            # is not interior and is not a boundary value either, and the operator would
            # otherwise expect an `x_boundary` entry for it.
            boundary_idx=self.boundary_idx,
        )

    def net_inflow(self, q: torch.Tensor) -> torch.Tensor:
        """`(..., n_i)`: the signed net inflow of the layer's flow edges into each ACTIVE
        interior node (`sum` over edges INTO the node of `q` minus `sum` over edges OUT of
        it; `q` positive from an edge's source to its target), un-weighted by the carrier."""
        self._require_current_topology()
        full = torch.zeros(q.shape[:-1] + (self.net.n,), dtype=q.dtype, device=q.device)
        full = full.index_add(-1, self._flow_tgt, q).index_add(-1, self._flow_src, -q)
        return full.index_select(-1, self.interior_idx)

    def _with_dilution(
        self, removal: torch.Tensor | None, dilution: torch.Tensor | None,
        q: torch.Tensor, cap: torch.Tensor,
    ) -> torch.Tensor | None:
        """`removal` plus the dilution rate `dilution * net_inflow(q) / capacity`
        (`(..., n_i, K)`), or `removal` itself when the layer has no dilution. Under
        `dilution_mode="withdrawal"` only the withdrawal part `max(net_inflow, 0)` enters,
        through `torch.where` so that the derivative at `net_inflow = 0` is the withdrawal
        side's (1), as in the signed form, rather than a clamp's."""
        if dilution is None:
            return None if removal is None else removal.to(q.dtype)
        net = self.net_inflow(q)
        if self.dilution_mode == "withdrawal":
            net = torch.where(net >= 0, net, torch.zeros_like(net))
        rate = (net / cap).unsqueeze(-1) * dilution.to(q.dtype)
        return rate if removal is None else removal.to(q.dtype) + rate

    # ------------------------------------------------------------ assembly
    def _capacity_stacked(
        self, dtype: torch.dtype, capacity: torch.Tensor | None = None
    ) -> torch.Tensor:
        K, n_i = self.n_species, self.n_i
        c = (self.capacity if capacity is None else capacity).to(dtype)
        c = c.unsqueeze(-2).expand(*c.shape[:-1], K, n_i)
        return c.reshape(*c.shape[:-2], K * n_i)

    def _selectors(self, selector, q: torch.Tensor) -> torch.Tensor:
        """`net.upwind`/`net.downwind` over every flow kind, concatenated along the EDGE
        dimension in `flow_kinds` order -- the order `q`'s blocks are in (`_flow_slices`).
        """
        if len(self.flow_kinds) == 1:
            return selector(q, self.flow_kinds[0])
        if not self.flow_kinds:
            return q.new_zeros(q.shape[:-1] + (0, self.net.n))
        return torch.cat(
            [
                selector(q[..., lo:hi], kind)
                for kind, (lo, hi) in zip(self.flow_kinds, self._flow_slices, strict=True)
            ],
            dim=-2,
        )

    def operator(
        self, q: torch.Tensor, capacity: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The dense generator `(M, N)` of the layer at flows `q` (and optionally a per-call
        `capacity`): the interior block and the boundary coupling. It carries the layer's
        own construction-time `removal` (plus its dilution) and transmission; a per-step
        removal rate or transmission (the `"<layer>.removal"` and `"<layer>.transmission"`
        drivers) is not part of it, because `step`, `steady`, `rate` and the other entry
        points that take `removal=` and `transmission=` apply those themselves."""
        self._require_current_topology()
        net, K, n_i, n_b = self.net, self.n_species, self.n_i, self.n_b
        dtype = q.dtype
        # `cap_t` names the resolved per-step capacity, as in `rate`, `step`, `steady`,
        # `_implicit_step_sparse` and `_trapezoidal_step_sparse`.
        cap_t = self._effective(self.capacity if capacity is None else capacity)
        Up = self._selectors(net.upwind, q).to(dtype)    # (..., b_flow, n)
        Dn = self._selectors(net.downwind, q).to(dtype)  # (..., b_flow, n)
        w = self.carrier.to(dtype) * q.abs()            # (..., b_flow)
        Out = torch.einsum("...ei,...e,...ej->...ij", Up, w, Up)          # (..., n, n)
        weight = self.transmission.to(dtype) * w.unsqueeze(-2)           # (..., K, b_flow)
        In = torch.einsum("...ei,...ke,...ej->...kij", Dn, weight, Up)   # (..., K, n, n)
        G = In - Out.unsqueeze(-3)                                       # (..., K, n, n)
        L = self._conduction_matrix(dtype)
        if L is not None:
            G = G - L.unsqueeze(-3)

        idx_i, idx_b = self.interior_idx, self.boundary_idx
        Gii = G.index_select(-2, idx_i).index_select(-1, idx_i)   # (..., K, n_i, n_i)
        Gib = G.index_select(-2, idx_i).index_select(-1, idx_b)   # (..., K, n_i, n_b)

        # Divide the transport (advection + conduction) block by interior capacity here,
        # before removal/kinetics are added: those are caller-supplied per-second rate
        # constants (e.g. a deposition rate, a reaction rate constant) that already act
        # directly on the intensive state x, unlike the advective/conductive terms in Gii,
        # Gib, which are extensive flow rates that must be divided by capacity to become a
        # concentration/temperature rate. Dividing the *whole* stacked M (as a literal
        # reading of "finally, every row is divided by capacity" would do) instead
        # rescales removal/kinetics by 1/capacity too, which is wrong: e.g. the decay-chain
        # kinetics test below expects rate constants l1, l2 unchanged by capacity=1000, and
        # the removal test expects exp(-rate * t) with capacity=500 not entering at all.
        cap = cap_t.to(dtype).unsqueeze(-2).unsqueeze(-1)  # (..., 1, n_i, 1)
        Gii = Gii / cap
        Gib = Gib / cap

        removal = self._stored_only(
            self._with_dilution(self.removal, self.dilution, q, cap_t.to(dtype)), 1
        )
        if removal is not None:
            Gii = Gii - torch.diag_embed(removal.transpose(-1, -2))

        eyeK = torch.eye(K, dtype=dtype, device=q.device)
        M_block = torch.einsum("kl,...kij->...kilj", eyeK, Gii)   # (..., K, n_i, K, n_i)
        N_block = torch.einsum("kl,...kij->...kilj", eyeK, Gib)   # (..., K, n_i, K, n_b)

        kinetics = self._stored_only(self.kinetics, 2)
        if kinetics is not None:
            eye_i = torch.eye(n_i, dtype=dtype, device=q.device)
            M_block = M_block + torch.einsum("...ikl,ij->...kilj", kinetics.to(dtype), eye_i)

        batch = M_block.shape[:-4]
        M = M_block.reshape(*batch, K * n_i, K * n_i)
        N = N_block.reshape(*N_block.shape[:-4], K * n_i, K * n_b)
        return M, N

    # ------------------------------------------------------------ stacking
    def _to_stacked(
        self, x: torch.Tensor, n_nodes: int, arg_name: str
    ) -> tuple[torch.Tensor, bool]:
        """`x` as the flat species-major `(..., K * n_nodes)` the solver uses, and whether it
        came in reduced `(..., n_nodes)`. The layout rule is `noodl.layout.as_stacked`."""
        K = self.n_species
        try:
            s, reduced = as_stacked(x, n_nodes, K, name=arg_name, where="to_stacked")
        except ValueError:
            raise ValueError(
                f"TransportLayer '{self.name}': {arg_name} must have trailing shape "
                f"({n_nodes}, {K}) or, for n_species=1, ({n_nodes},); got {tuple(x.shape)}"
            ) from None
        if reduced:
            return x, True
        return s.transpose(-1, -2).reshape(*s.shape[:-2], K * n_nodes), False

    def _from_stacked(self, x: torch.Tensor, n_nodes: int, reduced: bool) -> torch.Tensor:
        if reduced:
            return x
        K = self.n_species
        x = x.reshape(*x.shape[:-1], K, n_nodes)
        return x.transpose(-1, -2)

    def _sources_interior(self, sources: torch.Tensor) -> torch.Tensor:
        """Full-node `sources` -> interior rows. Boundary rows must be zero.

        Accepts trailing shape `(n, K)` or, for `n_species == 1`, `(n,)`, in NODE order. A
        nonzero entry on a boundary node is refused by name rather than dropped: a source on
        a node whose value is prescribed is a modelling error, not a value to ignore. The
        same holds for an INACTIVE node: it has no row in this layer at all,
        so a source there could not be balanced by anything -- a CO2 source placed on a
        wall-mass node is a wiring mistake, and is named rather than silently discarded.
        """
        n, K = self.net.n, self.n_species
        try:
            _, reduced = as_stacked(sources, n, K, name="sources", where="sources")
        except ValueError:
            raise ValueError(
                f"TransportLayer '{self.name}': sources must be in FULL node order with "
                f"trailing shape ({n}, {K}) or, for n_species=1, ({n},); got "
                f"{tuple(sources.shape)}. Boundary rows must be zero."
            ) from None
        node_dim = sources.dim() - (1 if reduced else 2)
        # One check (one wait for the device) over the boundary and inactive rows together;
        # only when it fails are they told apart, to name the nodes.
        outside = (self.inactive_idx if not self.boundary_idx.numel()
                   else self.boundary_idx if not self.inactive_idx.numel()
                   else torch.cat((self.boundary_idx, self.inactive_idx)))
        if outside.numel() and bool((sources.index_select(node_dim, outside) != 0).any()):
            self._refuse_nonzero_rows(sources, node_dim, self.boundary_idx, self.boundary,
                                      "boundary")
            self._refuse_nonzero_rows(
                sources, node_dim, self.inactive_idx, self._inactive_names, "inactive"
            )
        return sources.index_select(node_dim, self.interior_idx)

    def _refuse_nonzero_rows(self, sources, node_dim, idx, names, role) -> None:
        if idx.numel() == 0:
            return
        rows = sources.index_select(node_dim, idx)
        nonzero = rows != 0
        if node_dim == sources.dim() - 2:
            nonzero = nonzero.any(-1)
        nonzero = nonzero.reshape(-1, nonzero.shape[-1]).any(0)
        if bool(nonzero.any()):
            bad = [names[i] for i in nonzero.nonzero().flatten().tolist()]
            raise ValueError(
                f"TransportLayer '{self.name}': sources must be zero on {role} nodes; "
                f"nonzero at {bad}"
            )

    def rate(self, x, q, sources, x_boundary, *, capacity=None, removal=None,
             transmission=None, conductance=None) -> torch.Tensor:
        """dx/dt = M x + N x_b + sources / capacity at (x, q); x's layout and dtype.

        The balance `Model.residuals` reports for a transport layer, and the reference the
        energy-balance tests check against. Zero at the fixed point of `steady`.
        `capacity` (keyword-only) overrides the construction-time capacity for
        this call only; see `_capacity_arg`. `removal` (keyword-only) is a per-call
        first-order removal rate (1/s) replacing the construction-time one; see
        `_removal_arg`. `transmission` (keyword-only) is a per-call transmission replacing
        the construction-time one; see `_transmission_arg`. `conductance` (keyword-only) is
        a per-call conduction conductance replacing the construction-time one; see
        `_conductance_arg`.
        """
        self._require_current_topology()
        dtype = torch.float64
        cap = self._capacity_arg(capacity)
        x_s, reduced = self._to_stacked(x.to(dtype), self.n_i, "x")
        op = self._advection_operator(
            q.to(dtype), cap, self._coefficient_map(self._removal_arg(removal),
                                                    self._transmission_arg(transmission),
                                                    self._conductance_arg(conductance))
        )
        xb_s, _ = self._to_stacked(x_boundary.to(dtype), self.n_b, "x_boundary")
        src_s, _ = self._to_stacked(
            self._sources_interior(sources).to(dtype), self.n_i, "sources"
        )
        r = (
            op.matvec(x_s)
            + op.boundary_forcing(xb_s)
            + src_s / self._capacity_stacked(dtype, cap)
        )
        return self._from_stacked(r.to(x.dtype), self.n_i, reduced)

    # ------------------------------------------------------------ stepping
    def step(
        self,
        x: torch.Tensor,
        q: torch.Tensor,
        sources: torch.Tensor,
        x_boundary: torch.Tensor,
        dt: float,
        *,
        on_failure: str = "raise",
        capacity: torch.Tensor | None = None,
        capacity_prev: torch.Tensor | None = None,
        removal: torch.Tensor | None = None,
        transmission: torch.Tensor | None = None,
        conductance: torch.Tensor | None = None,
        diagnostics: dict | None = None,
        x_boundary_end: torch.Tensor | None = None,
        x_boundary_rates: tuple[torch.Tensor, torch.Tensor] | None = None,
        scheme: str | None = None,
        sources_prev: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Advance one timestep under `self.scheme` (or this call's `scheme`).

        `sources` is in FULL node order, not just this layer's interior nodes;
        see the module docstring and `_sources_interior`. `on_failure` (keyword-only,
        default `"raise"`) is threaded to the `"backward_euler"` and
        `"trapezoidal"` schemes' underlying linear solve; on `"return"` those two schemes
        return the raw, stacked `SolveResult` instead of a plain `Tensor` (return type
        `torch.Tensor | SolveResult`). `"exact"` has no linear solve at all
        (its augmented matrix exponential controls its own error via sub-stepping, and
        raises `RuntimeError` directly on failure, as it always has), so it does not accept
        `on_failure="return"`: there is no `SolveResult` for it to produce, and silently
        falling back to `"raise"` behaviour would make the argument look like it had an
        effect it does not have. `on_failure="return"` with `scheme="exact"` therefore
        raises `ValueError` naming the layer. `capacity` (keyword-only) overrides
        the construction-time capacity for this call only.

        `capacity_prev` (keyword-only) is the storage at the START of the step, when it
        differs from `capacity` (the storage at the end of it): the AMOUNT form
        `V_new x_new - V_old x_old = dt F(x_new)` (implicit) / `= dt/2 (F(x_new) + F(x_old))`
        (trapezoidal), so that a step across a changing capacity conserves the stored amount
        `V x` rather than treating the old concentration as the initial condition of a step
        that also silently rescales it. Defaults to `capacity` (fixed storage over the
        step), so a layer with no `capacity` driver takes exactly the old code path.
        `scheme="exact"` has no changing-volume form (the exponential step assumes a fixed
        storage over the whole step) and raises `ValueError` naming the layer when
        `capacity_prev` differs from `capacity`.

        Delegates to `_step` with `want_transfer=False`, which never requests the exact
        scheme's integral accumulator -- the diagonal shift that makes a sealed pure-decay
        zone cost one Taylor term stays available on this path (see `_expm_action`).

        `diagnostics` (keyword-only), when a dict is passed, is filled with this
        step's `"linear"` entry (`{"backend", "iterations", "residual"}`) for `"backward_euler"`
        and `"trapezoidal"` -- see `_LinearSolve`'s docstring for exactly what it holds and
        when. `scheme="exact"` has no linear solve, so it leaves `diagnostics` untouched.
        A layer with storage-free nodes also gets `"held_sources_dropped"`: the number of
        nonzero source entries at storage-free nodes nothing passes through, which the step
        drops (see the class docstring); under every scheme when the layer folds some of
        them, and from the implicit scheme otherwise.

        `removal` (keyword-only) is a per-call first-order removal rate (1/s) replacing the
        construction-time one; see `_removal_arg`. `transmission` (keyword-only) is a
        per-call transmission replacing the construction-time one; see `_transmission_arg`.
        `conductance` (keyword-only) is a per-call conduction conductance replacing the
        construction-time one, `(..., b_c)` in the order of `conduction_edges`; see
        `_conductance_arg`.

        `x_boundary_end` (keyword-only, `scheme="exact"` only, default `None`): the boundary
        values at the END of the step. Given, `x_boundary` is their value at the start and
        the boundary values are linear in time over the step (a first-order hold,
        `_expm_action`'s `forcing_poly`), so the step is exact for a boundary ramping linearly on
        frozen flows. Without it the boundary values are held constant over the step, and
        a zone whose flushing time is much shorter than the step relaxes to that constant:
        given the step mean of a ramp, it lags the boundary by about half the step instead
        of by its flushing time. Any other scheme refuses it (`ValueError`).

        `x_boundary_rates` (keyword-only, with `x_boundary_end` only): the boundary values'
        rates of change `(at the start, at the end)` of the step. Given, the boundary values
        are the cubic Hermite through both ends' values and rates instead of the straight
        line: a zone flushing much faster than the step lags its boundary by its flushing
        time times the boundary's rate at the step's END, which the straight line's chord
        misses by about `h/2` times its curvature.

        `scheme` (keyword-only, default `None`: the layer's own) is this call's scheme,
        `"exact"`, `"backward_euler"` or `"trapezoidal"`: a caller that integrates the rest of a
        coupled model with one rule per step (backward Euler on a restart, trapezoidal
        otherwise, as a circuit does) steps this layer with the same rule. A layer with
        storage-free nodes that keep an algebraic row (`storage_free` with throughflow)
        refuses any scheme but `"backward_euler"`, as at construction.

        `sources_prev` (keyword-only, `"trapezoidal"` only, default `None`): the sources at
        the START of the step, laid out as `sources`. Given, the trapezoidal rule integrates
        them as it integrates the state, `dt/2 (sources_prev + sources)`, instead of holding
        `sources` over the step: the Crank-Nicolson step of a source that changes over the
        step (the Joule heat of a device whose current changes). Folded nodes are recovered
        from `sources`, the values at the end of the step. Any other scheme refuses it
        (`ValueError`).
        """
        self._require_current_topology()
        return self._step(
            x, q, sources, x_boundary, dt,
            on_failure=on_failure, capacity=capacity, capacity_prev=capacity_prev,
            removal=removal, transmission=transmission, conductance=conductance,
            want_transfer=False, diagnostics=diagnostics,
            x_boundary_end=x_boundary_end, x_boundary_rates=x_boundary_rates,
            scheme=scheme, sources_prev=sources_prev,
        )[0]

    def step_with_transfer(
        self,
        x: torch.Tensor,
        q: torch.Tensor,
        sources: torch.Tensor,
        x_boundary: torch.Tensor,
        dt: float,
        *,
        on_failure: str = "raise",
        capacity: torch.Tensor | None = None,
        capacity_prev: torch.Tensor | None = None,
        removal: torch.Tensor | None = None,
        transmission: torch.Tensor | None = None,
        conductance: torch.Tensor | None = None,
        diagnostics: dict | None = None,
        scheme: str | None = None,
        sources_prev: torch.Tensor | None = None,
    ) -> TransportStep:
        """Advance one timestep under `self.scheme` (or this call's `scheme`), like `step`,
        and also report the time-integrated amount that crossed each boundary node during
        the step.

        Returns `TransportStep(x, boundary_transfer)`. `boundary_transfer` has this layer's
        boundary layout: `(..., n_b)` for one species, or `(..., n_b, K)` stacked, matching
        how `x` was given.

        Sign and unit convention: `boundary_transfer[b]` is the amount (state unit times
        capacity unit -- e.g. concentration times volume) that entered boundary node `b`
        from this layer's interior during the step, positive when the interior lost it. It
        includes carrier, transmission and conduction exactly as the interior amount balance
        does: with transmission below one, the transfer reports what ARRIVES at the boundary
        while the interior lost more, the difference being a transit loss (not double-counted
        anywhere else). Each scheme integrates the state consistently with how it advanced
        `x` itself: `backward_euler` uses `dt * x_new` (backward Euler holds the rate at the new
        state over the whole step), `trapezoidal` uses `dt/2 (x_old + x_new)` (its own
        quadrature), and `exact` uses the Taylor accumulator `int_0^dt x(tau) dtau` from
        `_expm_action(..., integrate=True)`; in every case the boundary's own prescribed
        value contributes `dt * x_b` (constant over the step). `out.x` from this method
        agrees with `layer.step(...)` only up to the exponential action's own tolerance
        (about 1e-12), not bitwise: in the homogeneous exact case `step` takes a diagonal
        shift that `step_with_transfer` cannot take when the accumulator is requested. The
        state update itself is untouched -- only the exact scheme's diagonal shift is
        unavailable here, and an extra functional of the same trajectory is reported
        alongside it.

        `on_failure="return"` is refused (`ValueError` naming the layer): no `SolveResult`
        carries a boundary transfer, so there is nothing sensible to return the raw solver
        status alongside. `capacity`/`capacity_prev` behave exactly as in `step`.
        `diagnostics` (keyword-only) behaves exactly as in `step`. `removal` (keyword-only)
        is a per-call first-order removal rate (1/s) replacing the construction-time one;
        see `_removal_arg`. `transmission` and `conductance` (keyword-only) likewise replace
        the construction-time transmission and conduction conductance; see
        `_transmission_arg`, `_conductance_arg`. `scheme` and `sources_prev` are `step`'s.
        """
        self._require_current_topology()
        if on_failure == "return":
            raise ValueError(
                f"TransportLayer '{self.name}': on_failure='return' has no effect for "
                f"step_with_transfer (no SolveResult carries a boundary transfer); use "
                f"the default on_failure='raise'."
            )
        result, transfer = self._step(
            x, q, sources, x_boundary, dt,
            on_failure=on_failure, capacity=capacity, capacity_prev=capacity_prev,
            removal=removal, transmission=transmission, conductance=conductance,
            want_transfer=True, diagnostics=diagnostics, scheme=scheme,
            sources_prev=sources_prev,
        )
        return TransportStep(result, transfer)

    def _step(
        self,
        x: torch.Tensor,
        q: torch.Tensor,
        sources: torch.Tensor,
        x_boundary: torch.Tensor,
        dt: float,
        *,
        on_failure: str = "raise",
        capacity: torch.Tensor | None = None,
        capacity_prev: torch.Tensor | None = None,
        removal: torch.Tensor | None = None,
        transmission: torch.Tensor | None = None,
        conductance: torch.Tensor | None = None,
        want_transfer: bool = False,
        diagnostics: dict | None = None,
        x_boundary_end: torch.Tensor | None = None,
        x_boundary_rates: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_integral: bool = False,
        scheme: str | None = None,
        sources_prev: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Shared body of `step` and `step_with_transfer`; see both for the public contract.

        Returns `(x_new, boundary_transfer)`, `boundary_transfer` `None` unless
        `want_transfer` (and always `None` on the `on_failure="return"` early-return path,
        which only `step` can reach -- `step_with_transfer` refuses that combination before
        calling here). With `return_integral` (the folded layer's own use, see
        `_step_folded`) the second entry is instead the state's time integral over the
        step, stacked, in float64, when `want_transfer`.
        """
        dt_f = float(dt)
        if not (math.isfinite(dt_f) and dt_f > 0.0):
            raise ValueError(
                f"TransportLayer '{self.name}': dt must be finite and positive, got {dt!r}"
            )
        if on_failure not in ("raise", "return"):
            raise ValueError(
                f"TransportLayer '{self.name}': unknown on_failure {on_failure!r}; "
                f"expected 'raise' or 'return'"
            )
        scheme = self._call_scheme(scheme)
        if sources_prev is not None and scheme != "trapezoidal":
            raise ValueError(
                f"TransportLayer '{self.name}': sources_prev (the sources at the start of the "
                f"step) is integrated by scheme='trapezoidal' only, not by scheme={scheme!r}"
            )
        if on_failure == "return" and scheme == "exact":
            # Both `on_failure` checks are ARGUMENT VALIDITY and both belong here, before any
            # work. `on_failure='return'` is wrong for this scheme whatever the shapes.
            raise ValueError(
                f"TransportLayer '{self.name}': on_failure='return' has no effect for "
                f"scheme='exact' (there is no linear solve to return the status of; "
                f"a sub-stepping failure raises RuntimeError directly). Use the default "
                f"on_failure='raise', or a scheme with a linear solve ('backward_euler', "
                f"'trapezoidal')."
            )
        if x_boundary_end is not None and (scheme != "exact" or want_transfer):
            raise ValueError(
                f"TransportLayer '{self.name}': x_boundary_end (a boundary linear in time "
                f"over the step) is supported by step() with scheme='exact' only, not by "
                f"scheme={scheme!r}" + (" with the boundary transfer" if want_transfer
                                        else "")
            )
        if x_boundary_rates is not None and x_boundary_end is None:
            raise ValueError(
                f"TransportLayer '{self.name}': x_boundary_rates needs x_boundary_end (the "
                f"boundary's values at both ends of the step)"
            )
        if getattr(self, "_fold_plan", None) is not None:  # absent from an older pickle
            return self._step_folded(
                x, q, sources, x_boundary, dt, on_failure=on_failure, capacity=capacity,
                capacity_prev=capacity_prev, removal=removal, transmission=transmission,
                conductance=conductance, want_transfer=want_transfer, diagnostics=diagnostics,
                x_boundary_end=x_boundary_end, x_boundary_rates=x_boundary_rates,
                scheme=scheme, sources_prev=sources_prev,
            )
        if sources_prev is not None:
            # The trapezoidal rule's two source terms, dt/2 (sources_prev + sources): the
            # step's right-hand side reads the sources once, as dt times their mean.
            sources = 0.5 * (sources_prev + sources)
        out_dtype = x.dtype
        dtype = torch.float64
        if self.dilution is not None:
            # The rate form (`dilution` in `__init__`): the capacity is a coefficient at the
            # END of the step, and the change of storage is the dilution term itself.
            capacity_prev = None
        cap_t = self._capacity_arg(capacity)
        cap_prev_t = cap_t if capacity_prev is None else self._capacity_arg(capacity_prev)
        rem = self._removal_arg(removal)
        trans = self._transmission_arg(transmission)
        cond = self._conductance_arg(conductance)
        coef_map = self._coefficient_map(rem, trans, cond)
        if scheme == "exact" and not torch.equal(cap_prev_t, cap_t):
            raise ValueError(
                f"TransportLayer '{self.name}': scheme='exact' has no changing-capacity "
                f"form (the exponential step assumes a fixed storage over the step); use "
                f"scheme='backward_euler' or 'trapezoidal' for a layer whose capacity changes"
            )
        x_s, reduced = self._to_stacked(x, self.n_i, "x")
        x_s = x_s.to(dtype)
        if scheme == "exact":
            op = self._advection_operator(q.to(dtype), cap_t, coef_map)
            xb_s, _ = self._to_stacked(x_boundary.to(dtype), self.n_b, "x_boundary")
            src_s, _ = self._to_stacked(
                self._sources_interior(sources.to(dtype)), self.n_i, "sources"
            )
            cap = self._capacity_stacked(dtype, cap_t)
            b0 = op.boundary_forcing(xb_s) + src_s / cap
            # Structural verdict for `_expm_action`'s diagonal shift, computed from
            # `x_boundary`/`sources` THEMSELVES rather than from `b0`: `b0.requires_grad`
            # would be True whenever `q` or `capacity` requires grad, even with `x_boundary`
            # and `sources` constant zero, since `b0 = boundary_forcing(x_boundary) +
            # sources / capacity` differentiates through the operator's flow/capacity
            # regardless. With `x_boundary` and `sources` identically zero and not themselves
            # grad-tracked, `b0` is identically zero as a function of `q` and `capacity`, so
            # the shift (and its tangent) stays exact whether or not `q`/`capacity` require
            # grad -- this is what lets a sealed pure-decay zone cost one Taylor term under
            # training instead of `_expm_action`'s conservative (value-only) default.
            homogeneous = (
                (not x_boundary.requires_grad)
                and (not sources.requires_grad)
                and bool((x_boundary == 0).all())
                and bool((sources == 0).all())
            )
            poly: list[torch.Tensor] = []
            if x_boundary_end is not None:
                xb_end_s, _ = self._to_stacked(x_boundary_end.to(dtype), self.n_b,
                                               "x_boundary_end")
                if x_boundary_rates is None:  # linear in time
                    poly = [op.boundary_forcing(xb_end_s - xb_s) / dt]
                else:  # the cubic Hermite through both ends' values and rates
                    r0, r1 = (self._to_stacked(r.to(dtype), self.n_b, "x_boundary_rates")[0]
                              for r in x_boundary_rates)
                    chord = (xb_end_s - xb_s) / dt
                    poly = [op.boundary_forcing(r0),
                            op.boundary_forcing((3 * chord - 2 * r0 - r1) / dt),
                            op.boundary_forcing((r0 + r1 - 2 * chord) / dt ** 2)]
                homogeneous = False
            expm = _expm_action(
                op, x_s, b0, dt, where=f"TransportLayer '{self.name}' exact step",
                # `step` never requests the integral, so the shift stays whatever
                # `homogeneous` says; `step_with_transfer` needs the accumulator, which
                # `_expm_action` never combines with a shift (its own rule already turns
                # `shift` off whenever `integrate=True` -- passed explicitly here so that
                # stays true by construction, not by relying on the inferred default).
                shift=False if want_transfer else homogeneous,
                integrate=want_transfer,
                forcing_poly=poly,
            )
            result = expm.x
        elif scheme == "backward_euler":
            result, reduced = self._implicit_step_sparse(
                x, q, sources, x_boundary, dt, on_failure, cap_t, cap_prev_t,
                diagnostics=diagnostics, removal=rem, transmission=trans, conductance=cond,
            )
            if on_failure == "return":
                return result, None
        elif scheme == "trapezoidal":
            result, reduced = self._trapezoidal_step_sparse(
                x, q, sources, x_boundary, dt, on_failure, cap_t, cap_prev_t,
                diagnostics=diagnostics, removal=rem, transmission=trans, conductance=cond,
            )
            if on_failure == "return":
                return result, None
        else:
            raise ValueError(
                f"TransportLayer '{self.name}': unknown scheme {scheme!r}; "
                f"expected one of {_TRANSPORT_SCHEMES}"
            )

        transfer_s = None
        if want_transfer:
            xb_s_full, _ = self._to_stacked(x_boundary.to(dtype), self.n_b, "x_boundary")
            op_t = (
                op if scheme == "exact"
                else self._advection_operator(q.to(dtype), cap_t, coef_map)
            )
            if scheme == "backward_euler":
                x_int = dt * result
            elif scheme == "trapezoidal":
                x_int = 0.5 * dt * (x_s + result)
            else:                       # exact: the accumulator, computed with integrate=True
                x_int = expm.integral
            if return_integral:
                return self._from_stacked(result.to(out_dtype), self.n_i, reduced), x_int
            transfer_s = op_t.boundary_net_inflow(x_int, dt * xb_s_full)

        return (
            self._from_stacked(result.to(out_dtype), self.n_i, reduced),
            None if transfer_s is None
            else self._from_stacked(transfer_s.to(out_dtype), self.n_b, reduced),
        )

    def steady(
        self, q: torch.Tensor, sources: torch.Tensor, x_boundary: torch.Tensor,
        *, on_failure: str = "raise", capacity: torch.Tensor | None = None,
        removal: torch.Tensor | None = None, transmission: torch.Tensor | None = None,
        conductance: torch.Tensor | None = None,
        diagnostics: dict | None = None,
        hold: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Solve `0 = M x + N x_b + sources / capacity` for the steady-state `x` (computed in
        float64 and returned in the inputs' dtype, matching `step` and `rate`).

        `hold` (keyword-only, default `None`): the values at which the nodes that store an
        amount are HELD, laid out as `x`. Given, only the nodes that store none are solved
        for (the folded nodes, from their algebraic balance at those values): the
        consistent initial point of a layer whose stored nodes start at given values, as a
        circuit's capacitor holds its start voltage there (`Model.steady(..., mode=
        "initial")`). A layer with no storage-free node returns `hold` itself. A
        storage-free node with throughflow (an algebraic row a linear solve would need) is
        refused with it (`NotImplementedError`).

        `sources` is in FULL node order, not just this layer's interior nodes;
        see the module docstring and `_sources_interior`. `on_failure="raise"` (the
        default) returns a plain `torch.Tensor`, matching every
        existing call site's expectation. `on_failure="return"` bypasses the differentiable
        `_linear_solve` path entirely and returns the raw, STACKED `SolveResult` from
        `solvers.select.solve` directly (not reshaped by `_from_stacked`): a `SolveResult`
        is not a plain `Tensor`, so it cannot be a single `torch.autograd.Function`'s output
        the way the default `Tensor` return is. Return type on that path is therefore
        `torch.Tensor | SolveResult`. `on_failure` governs only a linear solve that does not
        converge: a steady state that is undefined (a stored node or a closed group of them
        that nothing leaves, `UndefinedSteadyState`) or a storage-free node nothing passes
        through is refused before any solve, and raises whichever `on_failure` is given.
        `capacity` (keyword-only)
        overrides the construction-time capacity for this call only. `diagnostics`
        (keyword-only), when a dict is passed, is filled with this solve's
        `"linear"` entry on the `on_failure="raise"` path only -- see `_LinearSolve`'s
        docstring; the `on_failure="return"` path already gives the caller the full
        `SolveResult` directly and leaves `diagnostics` untouched. `removal` (keyword-only)
        is a per-call first-order removal rate (1/s) replacing the construction-time one;
        see `_removal_arg`. `transmission` and `conductance` (keyword-only) likewise replace
        the construction-time transmission and conduction conductance; see
        `_transmission_arg`, `_conductance_arg`.
        """
        self._require_current_topology()
        if on_failure not in ("raise", "return"):
            raise ValueError(
                f"TransportLayer '{self.name}': unknown on_failure {on_failure!r}; "
                f"expected 'raise' or 'return'"
            )
        if hold is not None:
            return self._held_steady(
                sources, x_boundary, hold, conductance, on_failure=on_failure
            )
        if getattr(self, "_fold_plan", None) is not None:  # absent from an older pickle
            return self._steady_folded(
                q, sources, x_boundary, on_failure=on_failure, capacity=capacity,
                removal=removal, transmission=transmission, conductance=conductance,
                diagnostics=diagnostics,
            )
        out_dtype = torch.promote_types(torch.promote_types(q.dtype, sources.dtype),
                                        x_boundary.dtype)
        dtype = torch.float64
        cap_t = self._capacity_arg(capacity).to(dtype)
        q = q.to(dtype)
        sources = sources.to(dtype)
        x_boundary = x_boundary.to(dtype)
        _, reduced = self._to_stacked(self._sources_interior(sources), self.n_i, "sources")
        names, coef = self._coefficients(removal=self._removal_arg(removal),
                                         transmission=self._transmission_arg(transmission),
                                         conductance=self._conductance_arg(conductance))
        coef_map = dict(zip(names, coef, strict=True))
        if self._has_storage_free:
            self._refuse_idle_storage_free(q, coef_map.get("conductance"))
        checked_op = self._refuse_undefined_steady(q, cap_t, coef_map)
        checked_box = [checked_op]

        def build_op(q_, sources_, xb_, cap_, *coef_):
            return self._advection_operator(q_, cap_, dict(zip(names, coef_, strict=True)))

        def build_system(q_, sources_, xb_, cap_, *coef_):
            if checked_box and not torch.is_grad_enabled() and q_ is q and cap_ is cap_t:
                op = checked_box.pop()
            else:
                op = self._advection_operator(q_, cap_, dict(zip(names, coef_, strict=True)))
            xb_s, _ = self._to_stacked(xb_, self.n_b, "x_boundary")
            src_s, _ = self._to_stacked(self._sources_interior(sources_), self.n_i, "sources")
            cap = self._capacity_stacked(dtype, cap_)
            b0 = op.boundary_forcing(xb_s) + src_s / cap
            return op, -b0

        if on_failure == "return":
            if (
                checked_box
                and not q.requires_grad
                and not cap_t.requires_grad
                and not any(c.requires_grad for c in coef)
            ):
                op = checked_box.pop()
                xb_s, _ = self._to_stacked(x_boundary, self.n_b, "x_boundary")
                src_s, _ = self._to_stacked(
                    self._sources_interior(sources), self.n_i, "sources"
                )
                cap = self._capacity_stacked(dtype, cap_t)
                rhs = -(op.boundary_forcing(xb_s) + src_s / cap)
            else:
                checked_box.clear()
                op, rhs = build_system(q, sources, x_boundary, cap_t, *coef)
            solver_kwargs = self._resolve_solver(rhs.shape[:-1].numel(), op=op, rhs=rhs)
            method = solver_kwargs.pop("method")
            result = _solve_operator(
                op, rhs, method=method, on_failure="return",
                where=f"TransportLayer '{self.name}' steady", **solver_kwargs,
            )
            return dataclasses.replace(result, x=result.x.to(out_dtype))
        try:
            x_s = _linear_solve(
                build_system, f"TransportLayer '{self.name}' steady",
                q, sources, x_boundary, cap_t, *coef,
                build_op=build_op, resolve_solver=self._resolve_solver, diagnostics=diagnostics,
            )
        finally:
            checked_box.clear()
        return self._from_stacked(x_s.to(out_dtype), self.n_i, reduced)

    def _implicit_step_sparse(
        self, x: torch.Tensor, q: torch.Tensor, sources: torch.Tensor,
        x_boundary: torch.Tensor, dt: float, on_failure: str,
        capacity: torch.Tensor | None = None,
        capacity_prev: torch.Tensor | None = None,
        diagnostics: dict | None = None,
        removal: torch.Tensor | None = None,
        transmission: torch.Tensor | None = None,
        conductance: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Backward Euler on the AMOUNT `V x`: `V_new x_{n+1} - V_old x_n = dt F(x_{n+1})`,
        with `F(x) = G x + N_raw x_b + s` the capacity-FREE amount rate (`G`, `N_raw` the
        un-divided-by-capacity advection/conduction blocks). Dividing through by `V_new`:

            x_{n+1} - (V_old / V_new) x_n = dt (M_new x_{n+1} + N_new x_b + s / V_new)

        i.e. `(I - dt M_new) x_{n+1} = (V_old / V_new) x_n + dt b0`, `b0` and `M_new` at the
        NEW capacity exactly as the fixed-capacity form already computed them (`operator()`
        divides by capacity once, up front). Only the `x_n` term is rescaled by the ratio,
        because `F(x_n) / V_new = M_new x_n + N_new x_b + s / V_new` already IS `b0` plus the
        capacity-divided `M_new x_n` -- there is no separate old-capacity operator to build.
        `capacity_prev` defaults to `capacity` (fixed storage), which recovers the classic
        `x_{n+1} - x_n = dt b0` step bit for bit (ratio == 1).

        Storage-free nodes weight the identity and the old state by `S`
        (`_storage_stacked`): `(S - dt M_new) x_{n+1} = S (V_old / V_new) x_n + dt b0`, so a
        row that flow passes through is the algebraic balance `0 = M x + b0`, and a row
        nothing passes through stays `x_{n+1} = x_n`. Without such nodes `S` is `None` and
        the code path is the one above."""
        dtype = torch.float64
        x = x.to(dtype)
        q = q.to(dtype)
        sources = sources.to(dtype)
        x_boundary = x_boundary.to(dtype)
        cap_t = self._capacity_arg(capacity).to(dtype)
        cap_prev_t = cap_t if capacity_prev is None else self._capacity_arg(capacity_prev).to(dtype)
        _, reduced = self._to_stacked(x, self.n_i, "x")
        names, coef = self._coefficients(
            removal=removal, transmission=transmission, conductance=conductance)
        if self._has_storage_free and diagnostics is not None:
            diagnostics["held_sources_dropped"] = self._held_sources_dropped(
                q, sources, dict(zip(names, coef, strict=True)).get("conductance"))

        def build_op(x_, q_, sources_, xb_, cap_, cap_prev_, *coef_):
            coef_map = dict(zip(names, coef_, strict=True))
            op = self._advection_operator(q_, cap_, coef_map)
            storage = self._storage_stacked(q_, dtype, coef_map.get("conductance"))
            return ShiftedOperator.implicit_step(op, dt, storage=storage)

        def build_system(x_, q_, sources_, xb_, cap_, cap_prev_, *coef_):
            coef_map = dict(zip(names, coef_, strict=True))
            op = self._advection_operator(q_, cap_, coef_map)
            xb_s, _ = self._to_stacked(xb_, self.n_b, "x_boundary")
            src_s, _ = self._to_stacked(self._sources_interior(sources_), self.n_i, "sources")
            x_s, _ = self._to_stacked(x_, self.n_i, "x")
            cap = self._capacity_stacked(dtype, cap_)
            b0 = op.boundary_forcing(xb_s) + src_s / cap
            ratio = self._capacity_stacked(dtype, cap_prev_) / cap        # V_old / V_new
            storage = self._storage_stacked(q_, dtype, coef_map.get("conductance"))
            if storage is None:
                rhs = ratio * x_s + dt * b0
            else:
                # A storage-free row nothing passes through is `x_new = x_old` exactly: its
                # operator row is empty, and a source there is dropped (counted above).
                held = self._storage_free_stacked(storage.device) & (storage > 0)
                rhs = torch.where(held, x_s, storage * ratio * x_s + dt * b0)
            system = ShiftedOperator.implicit_step(op, dt, storage=storage)
            return system, rhs

        if on_failure == "return":
            system, rhs = build_system(x, q, sources, x_boundary, cap_t, cap_prev_t, *coef)
            solver_kwargs = self._resolve_solver(rhs.shape[:-1].numel(), op=system, rhs=rhs)
            method = solver_kwargs.pop("method")
            result = _solve_operator(
                system, rhs, method=method, on_failure="return",
                where=f"TransportLayer '{self.name}' implicit step", **solver_kwargs,
            )
            return result, reduced
        x_s = _linear_solve(
            build_system, f"TransportLayer '{self.name}' implicit step",
            x, q, sources, x_boundary, cap_t, cap_prev_t, *coef,
            build_op=build_op, resolve_solver=self._resolve_solver, diagnostics=diagnostics,
        )
        return x_s, reduced

    def _trapezoidal_step_sparse(
        self, x: torch.Tensor, q: torch.Tensor, sources: torch.Tensor,
        x_boundary: torch.Tensor, dt: float, on_failure: str,
        capacity: torch.Tensor | None = None,
        capacity_prev: torch.Tensor | None = None,
        diagnostics: dict | None = None,
        removal: torch.Tensor | None = None,
        transmission: torch.Tensor | None = None,
        conductance: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Crank-Nicolson on the AMOUNT `V x`: `V_new x_{n+1} - V_old x_n =
        dt/2 (F(x_{n+1}) + F(x_n))`, with `F(x) = G x + N_raw x_b + s` the capacity-FREE
        amount rate. Dividing through by `V_new` and using `F(x_n) / V_new = M_new x_n +
        N_new x_b + s / V_new = op.matvec(x_n) + b0` (the operator's own capacity-divided
        blocks at the NEW capacity) for x_{n+1}'s coefficient, but `F(x_n) / V_new =
        (V_old / V_new) * (F(x_n) / V_old) = (V_old / V_new) * op_old.matvec(x_n)` for the
        OLD-time term: advection and conduction are capacity-free amount rates, so op_old
        agrees with op there, but removal and kinetics act on the amount `V x` and so must
        carry V_old at the old time, not V_new:

            (I - dt/2 M_new) x_{n+1} = (V_old / V_new) (x_n + dt/2 op_old.matvec(x_n)) + dt b0

        `capacity_prev` defaults to `capacity` (fixed storage), in which case op_old is op
        itself and this recovers the classic `(I - dt/2 M) x_{n+1} = (I + dt/2 M) x_n + dt b0`
        step bit for bit (ratio == 1)."""
        dtype = torch.float64
        x = x.to(dtype)
        q = q.to(dtype)
        sources = sources.to(dtype)
        x_boundary = x_boundary.to(dtype)
        cap_t = self._capacity_arg(capacity).to(dtype)
        cap_prev_t = cap_t if capacity_prev is None else self._capacity_arg(capacity_prev).to(dtype)
        _, reduced = self._to_stacked(x, self.n_i, "x")
        names, coef = self._coefficients(
            removal=removal, transmission=transmission, conductance=conductance)

        def build_op(x_, q_, sources_, xb_, cap_, cap_prev_, *coef_):
            coef_map = dict(zip(names, coef_, strict=True))
            op = self._advection_operator(q_, cap_, coef_map)
            return ShiftedOperator.implicit_step(op, 0.5 * dt)

        def build_system(x_, q_, sources_, xb_, cap_, cap_prev_, *coef_):
            coef_map = dict(zip(names, coef_, strict=True))
            op = self._advection_operator(q_, cap_, coef_map)
            xb_s, _ = self._to_stacked(xb_, self.n_b, "x_boundary")
            src_s, _ = self._to_stacked(self._sources_interior(sources_), self.n_i, "sources")
            x_s, _ = self._to_stacked(x_, self.n_i, "x")
            cap = self._capacity_stacked(dtype, cap_)
            b0 = op.boundary_forcing(xb_s) + src_s / cap
            # The old-time term is F(x_n) / V_new with F the AMOUNT rate. Advection and
            # conduction are capacity-free amount rates, but removal and kinetics act on the
            # amount V x, so at t_n they carry V_old, not V_new. Since
            # op_old.matvec(x) == F_old(x) / V_old, the whole old-time term is
            # (V_old / V_new) * op_old.matvec(x_n): one operator at the OLD capacity, and
            # the ratio in front of both x_n and its rate. With a fixed capacity op_old is
            # op itself and the result is bit-identical to the classic Crank-Nicolson step.
            ratio = self._capacity_stacked(dtype, cap_prev_) / cap
            op_old = (
                op if cap_prev_ is cap_
                else self._advection_operator(q_, cap_prev_, coef_map)
            )
            rhs = ratio * (x_s + 0.5 * dt * op_old.matvec(x_s)) + dt * b0
            system = ShiftedOperator.implicit_step(op, 0.5 * dt)
            return system, rhs

        if on_failure == "return":
            system, rhs = build_system(x, q, sources, x_boundary, cap_t, cap_prev_t, *coef)
            solver_kwargs = self._resolve_solver(rhs.shape[:-1].numel(), op=system, rhs=rhs)
            method = solver_kwargs.pop("method")
            result = _solve_operator(
                system, rhs, method=method, on_failure="return",
                where=f"TransportLayer '{self.name}' trapezoidal step", **solver_kwargs,
            )
            return result, reduced
        x_s = _linear_solve(
            build_system, f"TransportLayer '{self.name}' trapezoidal step",
            x, q, sources, x_boundary, cap_t, cap_prev_t, *coef,
            build_op=build_op, resolve_solver=self._resolve_solver, diagnostics=diagnostics,
        )
        return x_s, reduced


class _KeptNodes(TransportLayer):
    """A folded layer's own stepping view: the layer over its kept nodes, on the folded
    network (see `TransportLayer._plan_folding`).

    Built once, it holds the full layer (`_layer`) and the fixed structure of the kept
    nodes: their interior, the folded nodes as inactive ones, the folded network's
    conduction edges. Every other attribute is the full layer's, read when it is used
    (`__getattr__`), and the per-node coefficients `capacity`, `removal` and `kinetics`
    are the full layer's current values sliced to the kept nodes. So an attribute
    reassigned on the full layer after construction reaches the folded step, and a call
    writes nothing here.

    Its conductance is computed by the folding from an already checked one and is
    non-negative by construction, and its sources are built by the folding with zero rows
    off its interior, so neither is checked again."""

    def __init__(self, layer: TransportLayer, kept: torch.Tensor, structure: dict) -> None:
        # Not `TransportLayer.__init__`: the full layer has built everything there is.
        self.__dict__.update(structure)
        self._layer = layer
        self._kept_pos = kept

    def __getattr__(self, name: str):
        # Called only for a name this view does not hold itself. Python's own protocol
        # names (`__setstate__` while unpickling, before `_layer` is restored) are not the
        # full layer's to answer.
        layer = self.__dict__.get("_layer")
        if layer is None or name.startswith("__"):
            raise AttributeError(name)
        return getattr(layer, name)

    @property
    def capacity(self) -> torch.Tensor:
        return self._layer.capacity.index_select(-1, self._kept_pos)

    @property
    def removal(self) -> torch.Tensor | None:
        removal = self._layer.removal
        return None if removal is None else removal.index_select(-2, self._kept_pos)

    @property
    def kinetics(self) -> torch.Tensor | None:
        kinetics = self._layer.kinetics
        return None if kinetics is None else kinetics.index_select(-3, self._kept_pos)

    def _conductance_arg(self, conductance: torch.Tensor | None, *,
                         check_sign: bool = True) -> torch.Tensor | None:
        return conductance

    def _sources_interior(self, sources: torch.Tensor) -> torch.Tensor:
        # Node-major `(..., n, K)`, built by `TransportLayer._fold_sources`.
        return sources.index_select(-2, self.interior_idx)


def _recovered_only(x: torch.Tensor) -> SolveResult:
    """The `SolveResult` of a folded layer whose every node is folded, under
    `on_failure="return"`: its state `x` (stacked) is the recovery alone, with no linear
    solve, so every instance has converged in zero iterations with zero residual."""
    batch = x.shape[:-1]
    return SolveResult(
        x=x, converged=torch.ones(batch, dtype=torch.bool, device=x.device),
        iterations=torch.zeros(batch, dtype=torch.int64, device=x.device),
        residual=torch.zeros(batch, dtype=x.dtype, device=x.device),
        status=torch.full(batch, int(SolverStatus.CONVERGED), dtype=torch.int64,
                          device=x.device),
    )


_TAYLOR_M_MAX = 55


class TransportStep(NamedTuple):
    """`TransportLayer.step_with_transfer`'s return: the new state and the time-integrated
    amount that crossed each boundary node during the step. See that method's docstring for
    the sign/unit convention and the per-scheme integration formula."""

    x: torch.Tensor
    boundary_transfer: torch.Tensor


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


