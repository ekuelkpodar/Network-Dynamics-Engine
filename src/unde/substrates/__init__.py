"""Substrates: the structures dynamics run on: static, multilayer, temporal and
adaptive graphs, hypergraphs, and the empty substrate for models without a network."""

from . import generators, io, metrics
from .adaptive import ActivityDrivenGraph, activity_driven
from .generators import (
    GENERATORS,
    bank_asset_random,
    barabasi_albert,
    complete,
    directed_lattice,
    directed_random,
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
from .higher_order import Hypergraph, equal_groups, gatherings, random_groups
from .io import from_networkx, read_edgelist, read_graphml, to_networkx
from .multilayer import MultilayerGraph, multilayer
from .static import GraphSpec, StaticGraph
from .temporal import TemporalGraph
from .wellmixed import NoGraph

__all__ = [
    "GENERATORS",
    "ActivityDrivenGraph",
    "GraphSpec",
    "Hypergraph",
    "MultilayerGraph",
    "NoGraph",
    "StaticGraph",
    "TemporalGraph",
    "activity_driven",
    "bank_asset_random",
    "barabasi_albert",
    "complete",
    "directed_lattice",
    "directed_random",
    "equal_groups",
    "erdos_renyi",
    "from_networkx",
    "from_spec",
    "gatherings",
    "generators",
    "interdependent",
    "io",
    "lattice",
    "metrics",
    "multilayer",
    "path",
    "power_law_configuration",
    "random_groups",
    "random_regular",
    "read_edgelist",
    "read_graphml",
    "ring",
    "star",
    "stochastic_block_model",
    "to_networkx",
    "watts_strogatz",
]
