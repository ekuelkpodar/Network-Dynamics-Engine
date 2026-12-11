"""Substrates: the structures dynamics run on: static, multilayer, temporal and
adaptive graphs, and the empty substrate for models without a network."""

from . import generators, io, metrics
from .adaptive import ActivityDrivenGraph, activity_driven
from .generators import (
    GENERATORS,
    barabasi_albert,
    complete,
    erdos_renyi,
    from_spec,
    interdependent,
    lattice,
    path,
    power_law_configuration,
    random_regular,
    ring,
    star,
    stochastic_block_model,
    watts_strogatz,
)
from .io import from_networkx, read_edgelist, read_graphml, to_networkx
from .multilayer import MultilayerGraph, multilayer
from .static import GraphSpec, StaticGraph
from .temporal import TemporalGraph
from .wellmixed import NoGraph

__all__ = [
    "GENERATORS",
    "ActivityDrivenGraph",
    "GraphSpec",
    "MultilayerGraph",
    "NoGraph",
    "StaticGraph",
    "TemporalGraph",
    "activity_driven",
    "barabasi_albert",
    "complete",
    "erdos_renyi",
    "from_networkx",
    "from_spec",
    "generators",
    "interdependent",
    "io",
    "lattice",
    "metrics",
    "multilayer",
    "path",
    "power_law_configuration",
    "random_regular",
    "read_edgelist",
    "read_graphml",
    "ring",
    "star",
    "stochastic_block_model",
    "to_networkx",
    "watts_strogatz",
]
