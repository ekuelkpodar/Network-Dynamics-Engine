"""Static graph substrate: CSR adjacency in plain NumPy arrays."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray


@dataclass(frozen=True)
class GraphSpec:
    """How a graph was produced, so a run can be reproduced from its config."""

    generator: str
    args: dict[str, Any] = field(default_factory=dict)
    seed: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"generator": self.generator, "args": dict(self.args), "seed": self.seed}


@dataclass(frozen=True, eq=False)
class StaticGraph:
    """A static, optionally directed and weighted, simple graph.

    ``indptr``/``indices`` is the out-adjacency in CSR form: the out-neighbours
    of node ``u`` are ``indices[indptr[u]:indptr[u + 1]]``.  ``in_indptr`` /
    ``in_indices`` is the in-adjacency.  For undirected graphs both refer to the
    same arrays and each edge appears once in each direction.
    """

    n_nodes: int
    indptr: NDArray[np.int64]
    indices: NDArray[np.int32]
    weights: NDArray[np.float64] | None
    in_indptr: NDArray[np.int64]
    in_indices: NDArray[np.int32]
    in_weights: NDArray[np.float64] | None
    directed: bool
    spec: GraphSpec | None = None

    kind = "static"

    # -- construction -----------------------------------------------------
    @classmethod
    def from_edges(
        cls,
        n_nodes: int,
        src: Any,
        dst: Any,
        weights: Any = None,
        *,
        directed: bool = False,
        spec: GraphSpec | None = None,
    ) -> StaticGraph:
        """Build from an edge list.

        Self-loops are dropped and parallel edges are merged (weights summed;
        unweighted duplicates collapse to one edge).
        """
        s = np.asarray(src, dtype=np.int64).ravel()
        d = np.asarray(dst, dtype=np.int64).ravel()
        if s.shape != d.shape:
            raise ValueError("src and dst must have the same length")
        if s.size and (min(s.min(), d.min()) < 0 or max(s.max(), d.max()) >= n_nodes):
            raise ValueError("edge endpoint outside [0, n_nodes)")
        w = None if weights is None else np.asarray(weights, dtype=np.float64).ravel()
        if w is not None and w.shape != s.shape:
            raise ValueError("weights must match the number of edges")
        keep = s != d
        s, d = s[keep], d[keep]
        if w is not None:
            w = w[keep]
        if not directed:
            s, d = np.concatenate([s, d]), np.concatenate([d, s])
            if w is not None:
                w = np.concatenate([w, w])
        data = np.ones(s.size) if w is None else w
        mat = sp.coo_array((data, (s, d)), shape=(n_nodes, n_nodes)).tocsr()
        mat.sum_duplicates()
        if w is None:
            mat.data[:] = 1.0
        elif not directed:
            # each undirected input edge was mirrored once, so duplicates of the
            # same undirected edge sum symmetrically; nothing to correct.
            pass
        return cls.from_scipy(mat, directed=directed, weighted=w is not None, spec=spec)

    @classmethod
    def from_scipy(
        cls,
        matrix: Any,
        *,
        directed: bool | None = None,
        weighted: bool | None = None,
        spec: GraphSpec | None = None,
    ) -> StaticGraph:
        """Build from a square SciPy sparse matrix; entry (i, j) is edge i -> j."""
        a = sp.csr_array(matrix, dtype=np.float64)
        if a.shape[0] != a.shape[1]:
            raise ValueError("adjacency matrix must be square")
        a.setdiag(0.0)
        a.eliminate_zeros()
        a.sort_indices()
        if directed is None:
            directed = (abs(a - a.T) > 0).nnz > 0
        if weighted is None:
            weighted = bool(a.nnz) and not np.all(a.data == 1.0)
        n = a.shape[0]
        indptr = a.indptr.astype(np.int64)
        indices = a.indices.astype(np.int32)
        wts = a.data.astype(np.float64) if weighted else None
        if directed:
            at = sp.csr_array(a.T)
            at.sort_indices()
            in_indptr = at.indptr.astype(np.int64)
            in_indices = at.indices.astype(np.int32)
            in_w = at.data.astype(np.float64) if weighted else None
        else:
            in_indptr, in_indices, in_w = indptr, indices, wts
        return cls(n, indptr, indices, wts, in_indptr, in_indices, in_w, bool(directed), spec)

    # -- views ------------------------------------------------------------
    def views(self) -> frozenset[str]:
        return frozenset({"csr", "csr_in", "scipy"})

    def view(self, name: str) -> Any:
        if name == "csr":
            return self.indptr, self.indices, self.weights
        if name == "csr_in":
            return self.in_indptr, self.in_indices, self.in_weights
        if name == "scipy":
            return self.to_scipy()
        raise KeyError(f"static graph has no view {name!r}")

    def to_scipy(self) -> sp.csr_array:
        """Adjacency matrix A with A[i, j] the weight of edge i -> j."""
        data = np.ones(self.indices.size) if self.weights is None else self.weights
        return sp.csr_array((data, self.indices, self.indptr), shape=(self.n_nodes, self.n_nodes))

    # -- basic quantities ---------------------------------------------------
    @property
    def n_edges(self) -> int:
        """Number of edges (undirected edges counted once)."""
        return int(self.indices.size if self.directed else self.indices.size // 2)

    @property
    def out_degree(self) -> NDArray[np.int64]:
        return np.diff(self.indptr)

    @property
    def in_degree(self) -> NDArray[np.int64]:
        return np.diff(self.in_indptr)

    @property
    def out_strength(self) -> NDArray[np.float64]:
        if self.weights is None:
            return self.out_degree.astype(np.float64)
        return np.asarray(self.to_scipy().sum(axis=1)).ravel()

    def fingerprint(self) -> str:
        """Content hash of the structure (and weights)."""
        h = hashlib.sha256()
        h.update(str((self.n_nodes, self.directed, self.weights is not None)).encode())
        h.update(np.ascontiguousarray(self.indptr).tobytes())
        h.update(np.ascontiguousarray(self.indices).tobytes())
        if self.weights is not None:
            h.update(np.ascontiguousarray(self.weights).tobytes())
        return h.hexdigest()[:16]

    def __repr__(self) -> str:
        kind = "directed" if self.directed else "undirected"
        w = ", weighted" if self.weights is not None else ""
        return f"StaticGraph({self.n_nodes} nodes, {self.n_edges} edges, {kind}{w})"
