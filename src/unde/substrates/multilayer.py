"""Multilayer substrate: several graphs on one node set.

Node ``i`` is the same entity in every layer.  For interdependent networks
(Buldyrev et al. 2010) this is the one-to-one dependency: node ``i`` of layer A
depends on node ``i`` of layer B and the reverse.  Because the layers are
supplied independently, pairing by index is a random pairing whenever the
layers are independent random graphs.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, ClassVar

from .static import GraphSpec, StaticGraph


@dataclass(frozen=True, eq=False)
class MultilayerGraph:
    """Layers that share a node set."""

    layers: tuple[StaticGraph, ...]
    names: tuple[str, ...]
    spec: GraphSpec | None = None

    kind: ClassVar[str] = "multilayer"

    def __post_init__(self) -> None:
        if len(self.layers) < 2:
            raise ValueError("a multilayer graph needs at least two layers")
        if len({g.n_nodes for g in self.layers}) != 1:
            raise ValueError("all layers must have the same number of nodes")
        if len(self.names) != len(self.layers):
            raise ValueError("one name per layer")

    @property
    def n_nodes(self) -> int:
        return self.layers[0].n_nodes

    @property
    def n_edges(self) -> int:
        return sum(g.n_edges for g in self.layers)

    @property
    def directed(self) -> bool:
        return any(g.directed for g in self.layers)

    def layer(self, which: int | str) -> StaticGraph:
        return self.layers[self.names.index(which) if isinstance(which, str) else which]

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        for name, g in zip(self.names, self.layers, strict=True):
            h.update(name.encode())
            h.update(g.fingerprint().encode())
        return h.hexdigest()[:16]

    def __repr__(self) -> str:
        parts = ", ".join(f"{n}: {g.n_edges} edges" for n, g in zip(self.names, self.layers, strict=True))
        return f"MultilayerGraph({self.n_nodes} nodes; {parts})"


def multilayer(layers: Any, names: Any = None, spec: GraphSpec | None = None) -> MultilayerGraph:
    """Stack graphs on the same node set into a multilayer graph."""
    ls = tuple(layers)
    ns = tuple(names) if names is not None else tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[i] for i in range(len(ls)))
    return MultilayerGraph(ls, ns, spec)
