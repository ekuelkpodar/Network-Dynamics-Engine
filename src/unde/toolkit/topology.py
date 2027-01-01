"""A2 topology fixtures: labelled graphs from adjacency or component structure.

:class:`StaticGraph` numbers nodes 0..n-1 and drops labels. A :class:`LabelledGraph` keeps
the node labels, their order, isolates, direction and weights through JSON serialisation, so
a fixture written by one package is read identically by another. Domain data preparation
(borders, molecules, ingredients) stays outside: this module only takes labels and edges.

Conventions, fixed once for every toolkit package:

* **Node order** is the order of ``labels`` as given; it is never sorted implicitly.
* **Isolates** are nodes listed in ``labels`` with no edge; they are kept.
* **Self-loops** are rejected (``StaticGraph`` would drop them silently).
* **Multiedges** are rejected by default; ``multiedges="sum"`` merges them, summing weights
  (an unweighted duplicate then gets weight 2), and the merge is recorded in ``warnings``.
* **Direction**: an undirected edge (u, v) is stored once with u before v in label order.
* **Components**: undirected graphs have connected components; directed graphs have weak
  and strong components. Components are listed by their first node in label order.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import scipy.sparse as sp
from scipy.sparse import csgraph

from ..substrates.static import GraphSpec, StaticGraph
from .result import digest

FIXTURE_FORMAT = "unde-labelled-graph/1"


@dataclass(frozen=True)
class LabelledGraph:
    """An ordered, labelled simple graph; ``edges`` refer to positions in ``labels``."""

    labels: tuple[str, ...]
    edges: tuple[tuple[int, int], ...]
    weights: tuple[float, ...] | None = None
    directed: bool = False
    name: str = ""
    warnings: tuple[str, ...] = field(default=(), compare=False)

    # ------------------------------------------------------------- construction
    @classmethod
    def from_edges(cls, labels: Sequence[Hashable], edges: Sequence[tuple[Hashable, Hashable]],
                   weights: Sequence[float] | None = None, *, directed: bool = False, name: str = "",
                   multiedges: Literal["reject", "sum"] = "reject") -> LabelledGraph:
        labs = [str(x) for x in labels]
        if len(set(labs)) != len(labs):
            raise ValueError("node labels must be unique")
        index = {lab: i for i, lab in enumerate(labs)}
        if weights is not None and len(weights) != len(edges):
            raise ValueError("weights must match the number of edges")
        merged: dict[tuple[int, int], float] = {}
        warns: list[str] = []
        for k, (u, v) in enumerate(edges):
            su, sv = str(u), str(v)
            if su not in index or sv not in index:
                missing = su if su not in index else sv
                raise ValueError(f"edge endpoint {missing!r} is not a listed node")
            i, j = index[su], index[sv]
            if i == j:
                raise ValueError(f"self-loop at {su!r} is not allowed")
            key = (i, j) if directed or i < j else (j, i)
            w = 1.0 if weights is None else float(weights[k])
            if not np.isfinite(w):
                raise ValueError(f"edge {su!r}-{sv!r} has a non-finite weight")
            if key in merged:
                if multiedges == "reject":
                    raise ValueError(f"duplicate edge {su!r}-{sv!r} (pass multiedges='sum' to merge)")
                merged[key] += w
                warns.append(f"merged duplicate edge {su!r}-{sv!r}")
            else:
                merged[key] = w
        keys = sorted(merged)
        weighted = weights is not None or any(merged[k] != 1.0 for k in keys)
        return cls(tuple(labs), tuple(keys), tuple(merged[k] for k in keys) if weighted else None,
                   directed, name, tuple(warns))

    @classmethod
    def from_adjacency(cls, labels: Sequence[Hashable], matrix: Any, *, directed: bool | None = None,
                       name: str = "") -> LabelledGraph:
        """Entry (i, j) != 0 is an edge i -> j. A symmetric matrix is undirected unless ``directed``."""
        dense: Any = matrix.toarray() if sp.issparse(matrix) else matrix
        a = np.asarray(dense, dtype=np.float64)
        n = len(labels)
        if a.shape != (n, n):
            raise ValueError(f"adjacency must be {n}x{n}, got {a.shape}")
        if np.any(~np.isfinite(a)):
            raise ValueError("adjacency has missing or non-finite entries")
        if np.any(np.diag(a) != 0):
            raise ValueError("adjacency has self-loops on the diagonal")
        sym = bool(np.array_equal(a, a.T))
        if directed is None:
            directed = not sym
        if not directed and not sym:
            raise ValueError("an undirected graph needs a symmetric adjacency matrix")
        ii, jj = np.nonzero(a if directed else np.triu(a))
        w = a[ii, jj]
        weighted = not np.all(w == 1.0)
        labs = list(labels)
        return cls.from_edges(labs, [(labs[i], labs[j]) for i, j in zip(ii, jj, strict=True)],
                              w.tolist() if weighted else None, directed=directed, name=name)

    @classmethod
    def from_components(cls, components: Sequence[Sequence[Hashable]], *, name: str = "") -> LabelledGraph:
        """A graph whose connected components are the given groups, each a path in listed order
        (a singleton group is an isolate). Used when only component structure is known."""
        labels: list[Hashable] = []
        edges: list[tuple[Hashable, Hashable]] = []
        for comp in components:
            if not comp:
                raise ValueError("empty component")
            labels.extend(comp)
            edges.extend(itertools.pairwise(comp))
        return cls.from_edges(labels, edges, name=name)

    # ------------------------------------------------------------- views
    @property
    def n_nodes(self) -> int:
        return len(self.labels)

    @property
    def n_edges(self) -> int:
        return len(self.edges)

    def index(self, label: Hashable) -> int:
        return self.labels.index(str(label))

    def to_static(self) -> StaticGraph:
        src = [e[0] for e in self.edges]
        dst = [e[1] for e in self.edges]
        spec = GraphSpec("labelled-fixture", {"name": self.name, "digest": self.digest()})
        return StaticGraph.from_edges(self.n_nodes, src, dst, self.weights, directed=self.directed, spec=spec)

    def adjacency(self) -> sp.csr_array:
        return self.to_static().to_scipy()

    def degree(self) -> dict[str, int]:
        g = self.to_static()
        deg = g.out_degree + (g.in_degree if self.directed else 0)
        return {lab: int(d) for lab, d in zip(self.labels, deg, strict=True)}

    def isolates(self) -> list[str]:
        return [lab for lab, d in self.degree().items() if d == 0]

    def components(self, kind: Literal["weak", "strong"] = "weak") -> list[list[str]]:
        """Components as label lists, each in label order, ordered by their first node."""
        if kind == "strong" and not self.directed:
            kind = "weak"
        n, lab = csgraph.connected_components(self.adjacency(), directed=self.directed, connection=kind)
        groups: dict[int, list[str]] = {}
        for i, c in enumerate(lab.tolist()):
            groups.setdefault(c, []).append(self.labels[i])
        assert len(groups) == n
        return sorted(groups.values(), key=lambda g: self.labels.index(g[0]))

    # ------------------------------------------------------------- serialisation
    def to_dict(self) -> dict[str, Any]:
        return {"format": FIXTURE_FORMAT, "name": self.name, "directed": self.directed,
                "labels": list(self.labels),
                "edges": [[self.labels[i], self.labels[j]] for i, j in self.edges],
                "weights": None if self.weights is None else list(self.weights)}

    def digest(self) -> str:
        d = self.to_dict()
        d.pop("name")
        return digest(d)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LabelledGraph:
        if d.get("format") != FIXTURE_FORMAT:
            raise ValueError(f"not a {FIXTURE_FORMAT} fixture")
        return cls.from_edges(d["labels"], [tuple(e) for e in d["edges"]], d.get("weights"),
                              directed=bool(d["directed"]), name=str(d.get("name", "")))

    @classmethod
    def from_json(cls, text: str) -> LabelledGraph:
        return cls.from_dict(json.loads(text))

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.write_text(self.to_json())
        return p

    @classmethod
    def load(cls, path: str | Path) -> LabelledGraph:
        return cls.from_json(Path(path).read_text())


def same_structure(a: LabelledGraph, b: LabelledGraph) -> bool:
    """Equal labels in the same order, equal edges, weights and direction."""
    return (a.labels, a.edges, a.weights, a.directed) == (b.labels, b.edges, b.weights, b.directed)


# ----------------------------------------------------------------- bundled fixtures
def two_hubs() -> LabelledGraph:
    """The two connected freight hubs of the integration experiment."""
    return LabelledGraph.from_edges(["hub1", "hub2"], [("hub1", "hub2")], directed=True, name="two-hubs")


def undirected_with_isolate() -> LabelledGraph:
    """A triangle, a pendant edge and an isolate: components {a,b,c}, {d,e}, {f}."""
    return LabelledGraph.from_edges(list("abcdef"), [("a", "b"), ("b", "c"), ("c", "a"), ("d", "e")],
                                    name="triangle-pendant-isolate")


def directed_weak_strong() -> LabelledGraph:
    """A 3-cycle feeding a sink, plus an isolate: one strong 3-component, weak {a,b,c,d}, {e}."""
    return LabelledGraph.from_edges(list("abcde"), [("a", "b"), ("b", "c"), ("c", "a"), ("c", "d")],
                                    directed=True, name="cycle-into-sink")


def same_edge_count_pair() -> tuple[LabelledGraph, LabelledGraph]:
    """Two graphs on six nodes with six edges each: a connected hexagon and two triangles."""
    hexagon = LabelledGraph.from_edges(list("abcdef"), [(x, y) for x, y in zip("abcdef", "bcdefa", strict=True)],
                                       name="hexagon")
    triangles = LabelledGraph.from_edges(list("abcdef"), [("a", "b"), ("b", "c"), ("c", "a"),
                                                          ("d", "e"), ("e", "f"), ("f", "d")], name="two-triangles")
    return hexagon, triangles


FIXTURES = {"two-hubs": two_hubs, "triangle-pendant-isolate": undirected_with_isolate,
            "cycle-into-sink": directed_weak_strong}
