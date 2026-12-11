"""Substrates: the structures dynamics run on.  Phase 1 provides static graphs."""

from . import generators, io, metrics
from .generators import (
    GENERATORS,
    barabasi_albert,
    complete,
    erdos_renyi,
    from_spec,
    lattice,
    path,
    random_regular,
    ring,
    star,
    stochastic_block_model,
    watts_strogatz,
)
from .io import from_networkx, read_edgelist, read_graphml, to_networkx
from .static import GraphSpec, StaticGraph

__all__ = [
    "GENERATORS",
    "GraphSpec",
    "StaticGraph",
    "barabasi_albert",
    "complete",
    "erdos_renyi",
    "from_networkx",
    "from_spec",
    "generators",
    "io",
    "lattice",
    "metrics",
    "path",
    "random_regular",
    "read_edgelist",
    "read_graphml",
    "ring",
    "star",
    "stochastic_block_model",
    "to_networkx",
    "watts_strogatz",
]
