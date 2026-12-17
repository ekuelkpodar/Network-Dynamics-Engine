"""Shared graph conversions and seeded igraph randomness for usde.structure and profiling."""

from __future__ import annotations

import random
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
from numpy.typing import NDArray

from unde.substrates import StaticGraph

# igraph has one global random number generator; this lock keeps two seeded uses from
# interleaving (the same pattern as unde.substrates.generators._seeded).
_LOCK = threading.RLock()


@contextmanager
def seeded_igraph(seed: int) -> Iterator[None]:
    """Make igraph draw from ``random.Random(seed)`` inside the block, then restore the default."""
    import igraph as ig

    with _LOCK:
        ig.set_random_number_generator(random.Random(seed))
        try:
            yield
        finally:
            ig.set_random_number_generator(random)



def edge_arrays(g: StaticGraph) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
    """Edges of ``g`` (each undirected edge once, ``src < dst``) and their weights."""
    a = g.to_scipy().tocoo()
    src, dst = a.row.astype(np.int64), a.col.astype(np.int64)
    w = a.data.astype(np.float64)
    if not g.directed:
        keep = src < dst
        src, dst, w = src[keep], dst[keep], w[keep]
    order = np.lexsort((dst, src))
    return src[order], dst[order], w[order]


def to_igraph(g: StaticGraph, *, weights: bool = True) -> Any:
    """``g`` as an igraph Graph with the same node numbering (and weights in ``"weight"``)."""
    import igraph as ig

    src, dst, w = edge_arrays(g)
    graph = ig.Graph(n=g.n_nodes, edges=np.column_stack([src, dst]).tolist(), directed=g.directed)
    if weights and g.weights is not None:
        graph.es["weight"] = w.tolist()
    return graph


def undirected_view(graph: Any, weighted: bool) -> Any:
    """An undirected copy of an igraph Graph (reciprocal arcs collapsed into one edge)."""
    und = graph.copy()
    if graph.is_directed():
        und.to_undirected(mode="collapse", combine_edges="sum" if weighted else "first")
    return und
