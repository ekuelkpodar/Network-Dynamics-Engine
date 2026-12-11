"""Graph input and output: edge lists, GraphML, NetworkX and igraph objects."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from .static import GraphSpec, StaticGraph


def from_networkx(g: Any, weight: str | None = None) -> StaticGraph:
    """Convert a NetworkX graph.  Nodes are relabelled 0..n-1 in iteration order."""
    nodes = list(g.nodes())
    index = {u: i for i, u in enumerate(nodes)}
    src, dst, w = [], [], []
    for u, v, data in g.edges(data=True):
        src.append(index[u])
        dst.append(index[v])
        if weight is not None:
            w.append(float(data.get(weight, 1.0)))
    return StaticGraph.from_edges(
        len(nodes), src, dst, w if weight is not None else None, directed=g.is_directed()
    )


def to_networkx(g: StaticGraph) -> Any:
    """Convert to a NetworkX Graph or DiGraph (edge attribute ``weight`` if weighted)."""
    out = nx.DiGraph() if g.directed else nx.Graph()
    out.add_nodes_from(range(g.n_nodes))
    a = g.to_scipy().tocoo()
    for i, j, w in zip(a.row.tolist(), a.col.tolist(), a.data.tolist(), strict=True):
        if g.directed or i < j:
            if g.weights is None:
                out.add_edge(i, j)
            else:
                out.add_edge(i, j, weight=w)
    return out


def read_edgelist(
    path: str | Path, *, directed: bool = False, weighted: bool = False, comments: str = "#"
) -> StaticGraph:
    """Read a whitespace- or comma-separated edge list of integer node ids.

    Node ids are compacted to 0..n-1 in sorted order.
    """
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.split(comments, 1)[0].strip()
        if line:
            rows.append(line.replace(",", " ").split())
    if not rows:
        raise ValueError("edge list is empty")
    arr = np.asarray(rows)
    ends = arr[:, :2].astype(np.int64)
    ids, inv = np.unique(ends, return_inverse=True)
    inv = inv.reshape(ends.shape)
    w = arr[:, 2].astype(np.float64) if weighted else None
    spec = GraphSpec("file", {"path": str(path), "directed": directed, "weighted": weighted})
    return StaticGraph.from_edges(ids.size, inv[:, 0], inv[:, 1], w, directed=directed, spec=spec)


def read_graphml(path: str | Path, weight: str | None = None) -> StaticGraph:
    """Read a GraphML file (via NetworkX)."""
    return from_networkx(nx.read_graphml(str(path)), weight=weight)
