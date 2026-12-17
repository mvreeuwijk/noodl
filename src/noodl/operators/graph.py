"""GraphLaplacianOperator: A_I diag(g) A_I^T, represented WITHOUT ever forming an n x n
matrix in the hot (matvec) path.

`src`/`tgt` are shared endpoint index arrays over one node-index space of size
`n = n_interior + n_boundary`; `interior_of_node`/`boundary_mask` split that space into the
operator's own compact interior domain (size `n_interior`, what `matvec`/`rmatvec` actually
operate on) and the boundary nodes, which this operator always treats as held at potential 0
(a nonzero boundary potential is folded into the right-hand side by the caller, exactly as
`KirchhoffLayer.residual` folds `phi_boundary` into `lhs - s_I` today).

Every method below is built from two primitives, both O(edges) and loop-free: a GATHER at the
edge endpoints (`torch.gather`) and a SCATTER-ADD back to nodes (`Tensor.scatter_add_`), which
correctly accumulates multiple edges landing on the same node (unlike plain fancy-index
assignment, which would overwrite rather than sum). This mirrors `Network.difference_ep`/
`accumulate` but is reimplemented here directly over the operator's own
`src`/`tgt`/`interior_of_node`, since the operator holds no `Network` reference.

The hot path (`_apply`, `diagonal`) runs those two primitives over a PADDED COMPACT domain of
width `n_interior + 1` rather than over the full n-node space: `_src_compact`/`_tgt_compact`
carry the endpoints in the operator's own interior indexing, with every boundary node folded
into one shared pad slot whose value is written but never read. See the comment on their
construction for why that is bit-identical to the full-space form.
"""

from __future__ import annotations

import torch

from noodl._broadcast import broadcast_shapes
from noodl.operators.stencil import (
    laplacian_apply,
    laplacian_coo_indices,
    laplacian_coo_values,
    laplacian_diagonal,
)
from noodl.solvers.grounding import spd_certificate as _spd_certificate
from noodl.solvers.grounding import spd_diagnosis as _spd_diagnosis

Tensor = torch.Tensor


class _LaplacianTopology:
    """Static graph topology shared across `GraphLaplacianOperator` instances on the same
    network/layer: validated endpoints, compact pad-slot indices, inverse interior map,
    lazily built COO stencil indices, and structural grounding flag."""

    def __init__(
        self,
        src: Tensor,
        tgt: Tensor,
        n_interior: int,
        interior_of_node: Tensor,
        boundary_mask: Tensor,
    ) -> None:
        if src.shape != tgt.shape:
            raise ValueError(
                f"GraphLaplacianOperator: src and tgt must have the same shape, got "
                f"src {tuple(src.shape)} and tgt {tuple(tgt.shape)}"
            )
        if interior_of_node.shape != boundary_mask.shape:
            raise ValueError(
                f"GraphLaplacianOperator: interior_of_node and boundary_mask must have the "
                f"same shape, got interior_of_node {tuple(interior_of_node.shape)} and "
                f"boundary_mask {tuple(boundary_mask.shape)}"
            )
        interior_mask = (~boundary_mask) & (interior_of_node >= 0)
        n_marked = int(interior_mask.sum())
        if n_interior != n_marked:
            raise ValueError(
                f"GraphLaplacianOperator: n_interior is {n_interior} but boundary_mask and "
                f"interior_of_node (shape {tuple(interior_of_node.shape)}) mark {n_marked} "
                f"nodes as interior"
            )
        self.src = src
        self.tgt = tgt
        self.n_interior = n_interior
        self.interior_of_node = interior_of_node
        self.boundary_mask = boundary_mask

        n = boundary_mask.shape[-1]
        node_ids = torch.arange(n, device=boundary_mask.device)
        interior_positions = node_ids[interior_mask]
        compact = interior_of_node[interior_mask]
        interior_nodes = torch.empty(n_interior, dtype=torch.long, device=boundary_mask.device)
        interior_nodes[compact] = interior_positions
        self.interior_nodes = interior_nodes
        self.n = n

        compact_of_node = torch.where(
            interior_mask, interior_of_node, torch.full_like(interior_of_node, n_interior)
        )
        self.src_compact = compact_of_node[src]
        self.tgt_compact = compact_of_node[tgt]
        self._coo_indices: tuple[Tensor, Tensor, Tensor] | None = None
        self._structurally_grounded: bool | None = None

    @property
    def structurally_grounded(self) -> bool:
        """Whether every interior node reaches a boundary node through the static edge set
        (assuming all edges have positive slope). Computed lazily once per topology."""
        if self._structurally_grounded is None:
            if self.n_interior == 0:
                self._structurally_grounded = True
            elif not bool(self.boundary_mask.any()):
                self._structurally_grounded = False
            else:
                parent = list(range(self.n))

                def find(i: int) -> int:
                    while parent[i] != i:
                        parent[i] = parent[parent[i]]
                        i = parent[i]
                    return i

                for u, v in zip(self.src.tolist(), self.tgt.tolist(), strict=True):
                    ru, rv = find(u), find(v)
                    if ru != rv:
                        parent[rv] = ru
                grounded_roots = {
                    find(i)
                    for i in torch.nonzero(self.boundary_mask, as_tuple=False).flatten().tolist()
                }
                self._structurally_grounded = all(
                    find(i) in grounded_roots for i in self.interior_nodes.tolist()
                )
        return self._structurally_grounded

    def coo_indices(self) -> tuple[Tensor, Tensor, Tensor]:
        cached = self._coo_indices
        if cached is None:
            n_i = self.n_interior
            row, col = laplacian_coo_indices(self.src_compact, self.tgt_compact)
            row, col = row.to(torch.int64), col.to(torch.int64)
            keep = torch.nonzero((row < n_i) & (col < n_i), as_tuple=False).flatten()
            cached = (row[keep], col[keep], keep)
            self._coo_indices = cached
        return cached


class GraphLaplacianOperator:
    """A_I diag(g) A_I^T as a matvec-free LinearOperator. Always symmetric."""

    symmetric = True

    def __init__(
        self,
        src: Tensor,
        tgt: Tensor,
        slopes: Tensor,
        n_interior: int,
        interior_of_node: Tensor,
        *,
        boundary_mask: Tensor,
        _topology: _LaplacianTopology | None = None,
    ) -> None:
        if _topology is None:
            if src.shape != tgt.shape:
                raise ValueError(
                    f"GraphLaplacianOperator: src and tgt must have the same shape, got "
                    f"src {tuple(src.shape)} and tgt {tuple(tgt.shape)}"
                )
            if slopes.shape[-1] != src.shape[-1]:
                raise ValueError(
                    f"GraphLaplacianOperator: slopes has {slopes.shape[-1]} edges in its last "
                    f"dimension (shape {tuple(slopes.shape)}) but src/tgt have "
                    f"{src.shape[-1]} (shape {tuple(src.shape)})"
                )
            _topology = _LaplacianTopology(src, tgt, n_interior, interior_of_node, boundary_mask)
        elif slopes.shape[-1] != _topology.src.shape[-1]:
            raise ValueError(
                f"GraphLaplacianOperator: slopes has {slopes.shape[-1]} edges in its last "
                f"dimension (shape {tuple(slopes.shape)}) but src/tgt have "
                f"{_topology.src.shape[-1]} (shape {tuple(_topology.src.shape)})"
            )

        self._topology = _topology
        self.src = _topology.src
        self.tgt = _topology.tgt
        self.slopes = slopes
        self.n_interior = _topology.n_interior
        self.interior_of_node = _topology.interior_of_node
        self.boundary_mask = _topology.boundary_mask
        self._interior_nodes = _topology.interior_nodes
        self._n = _topology.n
        self._src_compact = _topology.src_compact
        self._tgt_compact = _topology.tgt_compact

        self._index_cache: dict[tuple, tuple[torch.Size, Tensor, Tensor]] = {}

        self.shape = slopes.shape[:-1] + (_topology.n_interior, _topology.n_interior)
        self.dtype = slopes.dtype
        self.device = slopes.device

    def _endpoints_for(self, x_batch: torch.Size, device) -> tuple[torch.Size, Tensor, Tensor]:
        """`(batch_shape, src, tgt)` for an input with leading shape `x_batch`, memoised.

        `batch_shape` is the broadcast of `x_batch` against this operator's own slope batch;
        `src`/`tgt` are the COMPACT (pad-slot) endpoint arrays expanded to
        `batch_shape + (edges,)`, which is the form `torch.gather`/`Tensor.scatter_add_`
        need (both want an index of the same rank as the data). Everything here depends only
        on the key and on construction-time state, so a dict cache on the instance turns a
        per-matvec cost into a per-shape one. The expansions are VIEWS (stride 0 on every
        batch dim), so the cache holds no memory beyond the two (edges,) arrays it views.
        """
        key = (tuple(x_batch), device)
        cached = self._index_cache.get(key)
        if cached is None:
            batch_shape = broadcast_shapes(x_batch, self.slopes.shape[:-1])
            edges = self.src.shape[-1]
            cached = (
                batch_shape,
                self._src_compact.expand(batch_shape + (edges,)),
                self._tgt_compact.expand(batch_shape + (edges,)),
            )
            self._index_cache[key] = cached
        return cached

    def _apply(self, x: Tensor) -> Tensor:
        """Shared body of matvec/rmatvec: A_I diag(g) A_I^T is symmetric, so the transpose
        action is the SAME formula as the forward one -- this is that one formula, called
        from two distinct methods. `test_rmatvec_is_a_distinct_method_from_matvec` checks
        `matvec.__func__ is not rmatvec.__func__` (never `rmatvec = matvec`), which this
        satisfies: both remain their own method objects, each merely delegating here.

        The body is deliberately flat: this runs once per PCG iteration, thousands of times
        per solve, so a Python frame removed from it is a real saving.

        The two `scatter_add_` calls are NOT fused into one `index_add` over
        `cat([src, tgt])` with `cat([w, -w])`. That fusion is bit-identical (same `x` to the
        last bit, since each output node still accumulates its incident edges in the same
        order), but it is slower here: building `cat([w, -w])` costs a negate and a copy of a
        (batch, 2 * edges) tensor, which is more than the one `scatter_add_` dispatch it
        saves. The accumulator zeros tensor is already shared by both scatters, so there was
        never a second one to save.
        """
        n_i = self.n_interior
        batch_shape, src, tgt = self._endpoints_for(x.shape[:-1], x.device)
        x = x.expand(batch_shape + (n_i,))
        slopes = self.slopes.expand(batch_shape + (self.slopes.shape[-1],))
        pad = torch.zeros(batch_shape + (1,), dtype=x.dtype, device=x.device)
        phi = torch.cat([x, pad], dim=-1)
        out = laplacian_apply(phi, src, tgt, slopes)
        # A VIEW of the accumulator, not a copy: the pad slot is simply not part of it.
        return out[..., :n_i]

    def matvec(self, x: Tensor) -> Tensor:
        return self._apply(x)

    def rmatvec(self, x: Tensor) -> Tensor:
        return self._apply(x)

    def diagonal(self) -> Tensor:
        # Diagonal entry at interior node i is the sum of slopes over every edge incident to
        # i (from either end) -- scatter-add the SAME slopes tensor at both src and tgt, in
        # the same padded compact domain `_apply` uses (every edge incident to a boundary
        # node contributes to the pad slot, which is dropped).
        n_i = self.n_interior
        _, src, tgt = self._endpoints_for(self.slopes.shape[:-1], self.device)
        return laplacian_diagonal(src, tgt, self.slopes, n_i + 1)[..., :n_i]

    def assemble(self) -> Tensor:
        """Dense (..., n_interior, n_interior), the reference path for small problems only."""
        b = self.src.shape[-1]
        A_full = torch.zeros(self._n, b, dtype=self.dtype, device=self.device)
        ones = torch.ones(b, dtype=self.dtype, device=self.device)
        idx = torch.arange(b, device=self.device)
        # index_put_ with accumulate=True (not plain fancy-index assignment) is required here:
        # a multi-edge graph can have two edges sharing a source node, and assignment would
        # silently drop all but the last such edge's contribution.
        A_full.index_put_((self.src, idx), ones, accumulate=True)
        A_full.index_put_((self.tgt, idx), -ones, accumulate=True)
        A_I = A_full[self._interior_nodes]
        return torch.einsum("ie,...e,je->...ij", A_I, self.slopes, A_I)

    def assemble_sparse(self) -> tuple[Tensor, Tensor, Tensor]:
        """COO `(row, col, values)` for A_I diag(g) A_I^T, in O(edges) and with no n x n form.

        The optional `operators.base.SparseAssembling` member. One edge between interior
        nodes i, j with slope g contributes the four-entry stencil (i,i)+=g, (j,j)+=g,
        (i,j)-=g, (j,i)-=g -- which is literally the outer product of that edge's incidence
        column with itself, weighted by g, i.e. the e-th term of A_I diag(g) A_I^T. An edge
        between an interior node i and a BOUNDARY node contributes only (i,i)+=g, because
        the boundary row and column are not part of this operator's domain at all.

        Both cases fall out of ONE vectorised expression, with no branch on which endpoints
        are interior, by reusing `_src_compact`/`_tgt_compact` -- the endpoints in this
        operator's own compact interior indexing, with every boundary node folded into the
        single pad slot at index `n_interior` (see the module docstring). The four blocks
        are emitted for every edge and then filtered by `row < n_interior & col < n_interior`,
        which drops exactly the pad entries: for an interior-boundary edge that leaves the
        (i,i) diagonal entry and nothing else, and for a boundary-boundary edge it leaves
        nothing. The filter reads only INDICES, never slopes, so `row`/`col` are shared
        across the batch as the contract requires, and they are cached: a Newton step builds
        a fresh operator at new slopes but on the same topology, and only the values move.

        DUPLICATES are emitted deliberately and left uncoalesced (a multigraph's parallel
        edges land on the same (i,j) pair, as do the four blocks' own diagonals): the COO
        consumer sums them, and coalescing here would cost a sort for nothing.
        """
        row, col, keep = self._topology.coo_indices()
        g = self.slopes
        values = laplacian_coo_values(g).index_select(-1, keep)
        return row, col, values

    def spd_certificate(self) -> Tensor:
        return _spd_certificate(
            self.src,
            self.tgt,
            self.slopes,
            self.interior_of_node,
            self.boundary_mask,
            structurally_grounded=self._topology.structurally_grounded,
        )

    def _extra_grounded(self, shift: Tensor) -> Tensor:
        idx = self.interior_of_node
        interior = idx >= 0
        positive = shift > 0
        extra = torch.zeros(
            positive.shape[:-1] + idx.shape, dtype=torch.bool, device=positive.device
        )
        extra[..., interior] = positive[..., idx[interior]]
        return extra

    def spd_certificate_with_shift(self, shift: Tensor) -> Tensor:
        """SPD certificate of this Laplacian plus `diag(shift)`, for a NON-NEGATIVE `shift`
        of shape `(..., n_interior)`.

        A strictly positive shift grounds its node (`KirchhoffLayer._extra_grounded`, the
        rule the layer's own grounding check applies): a network with no boundary path held
        only by its withdrawals (a closed building of compressible volumes) is SPD.
        """
        return _spd_certificate(
            self.src,
            self.tgt,
            self.slopes,
            self.interior_of_node,
            self.boundary_mask,
            extra_grounded=self._extra_grounded(shift),
            structurally_grounded=self._topology.structurally_grounded,
        )

    def spd_diagnosis_with_shift(self, shift: Tensor) -> list[dict]:
        """Delegate to solvers.grounding.spd_diagnosis, crediting positive `shift` entries
        with grounding their node to match `spd_certificate_with_shift`."""
        return _spd_diagnosis(
            self.src,
            self.tgt,
            self.slopes,
            self.interior_of_node,
            self.boundary_mask,
            extra_grounded=self._extra_grounded(shift),
        )

    def spd_diagnosis(self) -> list[dict]:
        """Delegate to solvers.grounding.spd_diagnosis with the operator's parameters."""
        return _spd_diagnosis(
            self.src, self.tgt, self.slopes, self.interior_of_node, self.boundary_mask
        )
