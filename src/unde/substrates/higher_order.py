"""Higher-order substrate: a hypergraph, for interactions among groups of nodes.

A hyperedge is a set of any number of distinct nodes that interact together
(a gathering, a team, a household).  An ordinary graph is the special case in
which every hyperedge has two members.

The structure is stored twice, both in the compressed layout used for static
graphs: hyperedge -> members and node -> hyperedges.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from .generators import GENERATORS
from .static import GraphSpec, StaticGraph


@dataclass(frozen=True, eq=False)
class Hypergraph:
    """Nodes and hyperedges of arbitrary size.

    The members of hyperedge ``e`` are ``edge_nodes[edge_ptr[e]:edge_ptr[e + 1]]``
    (sorted); the hyperedges containing node ``v`` are
    ``node_edges[node_ptr[v]:node_ptr[v + 1]]`` (sorted).  Hyperedges keep the
    order in which they were given, and that order is part of the fingerprint.
    The same set of nodes may appear as more than one hyperedge.
    """

    n_nodes: int
    edge_ptr: NDArray[np.int64]
    edge_nodes: NDArray[np.int32]
    node_ptr: NDArray[np.int64]
    node_edges: NDArray[np.int32]
    spec: GraphSpec | None = None

    kind: ClassVar[str] = "higher-order"
    directed: ClassVar[bool] = False

    # -- construction -----------------------------------------------------
    @classmethod
    def from_arrays(cls, n_nodes: int, edge_ptr: Any, edge_nodes: Any,
                    spec: GraphSpec | None = None) -> Hypergraph:
        """Build from the hyperedge -> members layout.

        Every hyperedge needs at least one member, members must be distinct
        nodes in ``[0, n_nodes)``.
        """
        ptr = np.asarray(edge_ptr, dtype=np.int64).ravel()
        flat = np.asarray(edge_nodes, dtype=np.int64).ravel()
        if n_nodes < 0:
            raise ValueError("n_nodes must not be negative")
        if ptr.size == 0 or ptr[0] != 0 or ptr[-1] != flat.size:
            raise ValueError("edge_ptr must start at 0 and end at the number of memberships")
        sizes = np.diff(ptr)
        if np.any(sizes < 1):
            raise ValueError("a hyperedge needs at least one member")
        if flat.size and (flat.min() < 0 or flat.max() >= n_nodes):
            raise ValueError("hyperedge member outside [0, n_nodes)")
        m = sizes.size
        edge_id = np.repeat(np.arange(m, dtype=np.int64), sizes)
        order = np.lexsort((flat, edge_id))
        members = flat[order]
        if np.any((members[1:] == members[:-1]) & (edge_id[1:] == edge_id[:-1])):
            raise ValueError("a node may appear only once in a hyperedge")
        by_node = np.argsort(members, kind="stable")
        node_ptr = np.zeros(n_nodes + 1, np.int64)
        np.cumsum(np.bincount(members, minlength=n_nodes), out=node_ptr[1:])
        return cls(int(n_nodes), ptr, members.astype(np.int32), node_ptr,
                   edge_id[by_node].astype(np.int32), spec)

    @classmethod
    def from_groups(cls, n_nodes: int, groups: Iterable[Iterable[int]],
                    spec: GraphSpec | None = None) -> Hypergraph:
        """Build from a list of groups, each a list of node numbers."""
        rows = [np.asarray(list(g), dtype=np.int64) for g in groups]
        sizes = np.asarray([r.size for r in rows], np.int64)
        ptr = np.zeros(sizes.size + 1, np.int64)
        np.cumsum(sizes, out=ptr[1:])
        flat = np.concatenate(rows) if rows else np.empty(0, np.int64)
        return cls.from_arrays(n_nodes, ptr, flat, spec)

    # -- basic quantities ---------------------------------------------------
    @property
    def n_edges(self) -> int:
        """Number of hyperedges."""
        return int(self.edge_ptr.size - 1)

    @property
    def sizes(self) -> NDArray[np.int64]:
        """Number of members of each hyperedge."""
        return np.diff(self.edge_ptr)

    @property
    def degrees(self) -> NDArray[np.int64]:
        """Number of hyperedges each node belongs to."""
        return np.diff(self.node_ptr)

    def members(self, edge: int) -> NDArray[np.int32]:
        return self.edge_nodes[self.edge_ptr[edge]:self.edge_ptr[edge + 1]]

    def edges_of(self, node: int) -> NDArray[np.int32]:
        return self.node_edges[self.node_ptr[node]:self.node_ptr[node + 1]]

    def groups(self) -> list[list[int]]:
        """The hyperedges as lists of node numbers."""
        return [self.members(e).tolist() for e in range(self.n_edges)]

    def is_partition(self) -> bool:
        """True when every node belongs to exactly one hyperedge."""
        return bool(np.all(self.degrees == 1))

    def size_shares(self) -> NDArray[np.float64]:
        """Entry ``k - 1`` is the fraction of memberships that are in hyperedges
        of size ``k``.  In a partition that is the fraction of nodes sitting in
        a group of size ``k``."""
        s = self.sizes
        if not s.size:
            return np.zeros(0, np.float64)
        seats = np.bincount(s, weights=s.astype(np.float64), minlength=int(s.max()) + 1)[1:]
        return np.asarray(seats / seats.sum(), np.float64)

    # -- views ------------------------------------------------------------
    def incidence(self) -> sp.csr_array:
        """Incidence matrix B with B[v, e] = 1 when node v is in hyperedge e."""
        data = np.ones(self.node_edges.size)
        return sp.csr_array((data, self.node_edges, self.node_ptr),
                            shape=(self.n_nodes, self.n_edges))

    def projection(self) -> StaticGraph:
        """The ordinary graph that links two nodes when they share a hyperedge.

        Which groups the links came from is lost; use it for drawing and for
        pairwise statistics only.
        """
        s = self.sizes
        src: list[NDArray[np.int64]] = []
        dst: list[NDArray[np.int64]] = []
        for k in np.unique(s[s > 1]):
            rows = np.flatnonzero(s == k)
            block = self.edge_nodes[self.edge_ptr[rows][:, None] + np.arange(k)].astype(np.int64)
            i, j = np.triu_indices(int(k), 1)
            src.append(block[:, i].ravel())
            dst.append(block[:, j].ravel())
        if not src:
            return StaticGraph.from_edges(self.n_nodes, [], [])
        return StaticGraph.from_edges(self.n_nodes, np.concatenate(src), np.concatenate(dst))

    def fingerprint(self) -> str:
        """Content hash of the structure."""
        h = hashlib.sha256()
        h.update(str(("higher-order", self.n_nodes)).encode())
        h.update(np.ascontiguousarray(self.edge_ptr).tobytes())
        h.update(np.ascontiguousarray(self.edge_nodes).tobytes())
        return h.hexdigest()[:16]

    def __repr__(self) -> str:
        s = self.sizes
        span = "" if not s.size else (f", size {s.min()}" if s.min() == s.max()
                                      else f", sizes {s.min()} to {s.max()}")
        return f"Hypergraph({self.n_nodes} nodes, {self.n_edges} hyperedges{span})"


# ------------------------------------------------------------- generators
def _partition(n: int, sizes: NDArray[np.int64], seed: int | None, spec: GraphSpec) -> Hypergraph:
    """Deal the nodes, in random order, into groups of the given sizes."""
    ptr = np.zeros(sizes.size + 1, np.int64)
    np.cumsum(sizes, out=ptr[1:])
    return Hypergraph.from_arrays(n, ptr, np.random.default_rng(seed).permutation(n), spec)


def equal_groups(n: int, size: int, seed: int | None = None) -> Hypergraph:
    """Every node in exactly one group, all groups of the same ``size``.

    ``n`` must be a multiple of ``size``.  Which nodes share a group is random.
    """
    if size < 1 or n < size or n % size:
        raise ValueError("the number of nodes must be a positive multiple of the group size")
    sizes = np.full(n // size, size, np.int64)
    return _partition(n, sizes, seed, GraphSpec("equal_groups", {"n": n, "size": size}, seed))


def gathering_sizes(n: int, shares: Sequence[float]) -> NDArray[np.int64]:
    """Group sizes for ``n`` nodes such that a fraction ``shares[k - 1]`` of
    the nodes sits in groups of size ``k``, as nearly as whole groups allow.

    Size ``k`` first gets ``floor(n * shares[k - 1] / k)`` groups.  The nodes
    left over (fewer than the sum of the sizes in use) are placed one group at
    a time, each time in the size that is furthest below its share among those
    that still fit; if no size in use fits, the last few nodes form one group
    of their own.  The result is sorted by size and involves no randomness.
    """
    a = np.asarray(shares, np.float64)
    if a.ndim != 1 or a.size == 0 or np.any(a < 0) or abs(a.sum() - 1.0) > 1e-9:
        raise ValueError("shares must be non-negative and sum to 1")
    if n < 1:
        raise ValueError("need at least one node")
    k = np.arange(1, a.size + 1)
    used = a > 0
    count = np.where(used, np.floor(n * a / k + 1e-9), 0).astype(np.int64)
    left = n - int(count @ k)
    while left < 0:  # only through rounding of shares that sum to 1 within tolerance
        drop = int(np.flatnonzero(count > 0)[-1])
        count[drop] -= 1
        left += int(k[drop])
    extra = 0
    while left > 0:
        fits = used & (k <= left)
        if not fits.any():
            extra, left = left, 0
            break
        deficit = np.where(fits, n * a - count * k, -np.inf)
        pick = int(np.argmax(deficit))
        count[pick] += 1
        left -= int(k[pick])
    sizes = np.repeat(k, count)
    if extra:
        sizes = np.sort(np.append(sizes, extra))
    return sizes.astype(np.int64)


def gatherings(n: int, shares: Sequence[float], seed: int | None = None) -> Hypergraph:
    """Every node in exactly one group; group sizes follow ``shares``.

    ``shares[k - 1]`` is the fraction of nodes that sit in a group of size
    ``k`` (so the list starts with groups of one).  See :func:`gathering_sizes`
    for how whole groups are fitted to the shares; :meth:`Hypergraph.size_shares`
    gives the shares actually realised.  Which nodes share a group is random.
    """
    a = [float(x) for x in shares]
    return _partition(n, gathering_sizes(n, a), seed, GraphSpec("gatherings", {"n": n, "shares": a}, seed))


def random_groups(n: int, n_groups: int, size: int, seed: int | None = None) -> Hypergraph:
    """``n_groups`` hyperedges, each ``size`` distinct nodes chosen uniformly at
    random, independently of the other hyperedges.

    A node may be in several hyperedges or in none, and the same set of nodes
    can be drawn more than once.
    """
    if not 1 <= size <= n:
        raise ValueError("group size must be between 1 and the number of nodes")
    if n_groups < 0:
        raise ValueError("the number of groups must not be negative")
    rng = np.random.default_rng(seed)
    if size * size > n:  # repeats within a row are likely: draw each row without replacement
        rows = np.empty((n_groups, size), np.int64)
        for e in range(n_groups):
            rows[e] = rng.choice(n, size=size, replace=False)
    else:  # draw with replacement and redraw the rows that contain a repeat
        rows = rng.integers(0, n, size=(n_groups, size))
        while True:
            srt = np.sort(rows, axis=1)
            bad = np.flatnonzero(np.any(srt[:, 1:] == srt[:, :-1], axis=1))
            if not bad.size:
                break
            rows[bad] = rng.integers(0, n, size=(bad.size, size))
    ptr = np.arange(n_groups + 1, dtype=np.int64) * size
    spec = GraphSpec("random_groups", {"n": n, "n_groups": n_groups, "size": size}, seed)
    return Hypergraph.from_arrays(n, ptr, rows.ravel(), spec)


for _fn in (equal_groups, gatherings, random_groups):
    GENERATORS[_fn.__name__] = _fn  # type: ignore[assignment]
