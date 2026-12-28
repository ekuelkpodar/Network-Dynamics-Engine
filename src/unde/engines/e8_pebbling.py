"""Engine E8, graph pebbling (F. R. K. Chung, 'Pebbling in hypercubes',
SIAM J. Discrete Math. 2 (1989) 467-472).

Executes :class:`~unde.spec.GraphPebblingRule`.  Pebbles lie on the nodes
of a graph.  A pebbling step removes ``cost`` pebbles (two in the paper's
main game) from one node and puts one pebble on a neighbour.  The question
is whether ``request`` pebbles (one or two) can be brought to a target node
by repeated steps.

The run first lays out ``pebbles`` pebbles (``distribution`` "random":
each pebble on a node drawn evenly, the target excluded unless
``allow_target``; "farthest": all on one node farthest from the target, the
distribution that shows 2^n is needed on the n-cube), then plans the
steps with ``solver``:

* "chung": the constructive proof of Theorem 2, which the paper notes is an
  efficient pebbling algorithm whose steps all move pebbles towards the
  target.  It needs the graph to be an n-cube (any labelling: the cube's
  coordinates are recovered by breadth-first search) and cost 2.  Part (i)
  moves one pebble to v from any 2^n pebbles, part (ii) two pebbles from
  more than 2^(n+1) - q, where q counts the nodes holding an odd number;
* "search": exhaustive depth-first search over pebble distributions on any
  small graph, for any cost, optionally only with steps towards the target
  (``toward_only``, the admissible steps of Theorem 3).  It is exact: when
  it finds no way, there is none.

and then plays the plan, one pebbling step per engine step.  The run ends
when the plan is played out; ``success`` says whether ``request`` pebbles
reached the target.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import GraphPebblingRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

#: most distributions the exhaustive search may visit before giving up
SEARCH_LIMIT = 2_000_000

Move = tuple[int, int]


def neighbours(graph: Any) -> list[list[int]]:
    return [graph.indices[graph.indptr[u]:graph.indptr[u + 1]].tolist() for u in range(graph.n_nodes)]


def distances(adj: list[list[int]], root: int) -> list[int]:
    """Breadth-first distance of every node to ``root`` (-1 if unreachable)."""
    dist = [-1] * len(adj)
    dist[root] = 0
    q = deque([root])
    while q:
        u = q.popleft()
        for w in adj[u]:
            if dist[w] < 0:
                dist[w] = dist[u] + 1
                q.append(w)
    return dist


def cube_coordinates(adj: list[list[int]], root: int) -> tuple[int, list[int]] | None:
    """(dimension, bit label of every node, root labelled 0) if the graph is an n-cube, else None."""
    n = len(adj)
    dim = n.bit_length() - 1
    if n < 1 or 1 << dim != n or any(len(a) != dim for a in adj):
        return None
    dist = distances(adj, root)
    if min(dist) < 0:
        return None
    label = [-1] * n
    label[root] = 0
    for i, w in enumerate(adj[root]):
        label[w] = 1 << i
    for u in sorted(range(n), key=lambda x: dist[x]):
        if dist[u] >= 2:
            down = [label[w] for w in adj[u] if dist[w] == dist[u] - 1]
            x = 0
            for y in down:
                x |= y
            label[u] = x
    if sorted(label) != list(range(n)):
        return None
    for u in range(n):
        for w in adj[u]:
            diff = label[u] ^ label[w]
            if diff == 0 or diff & (diff - 1):
                return None
    return dim, label


class ChungPlanner:
    """The induction of Theorem 2 as an algorithm, on cube labels (target v = 0)."""

    def __init__(self, counts: list[int], dim: int) -> None:
        self.c = counts           # pebbles by cube label, changed as moves are planned
        self.dim = dim
        self.moves: list[Move] = []   # (from label, to label)

    def step(self, u: int, w: int) -> None:
        assert self.c[u] >= 2
        self.c[u] -= 2
        self.c[w] += 1
        self.moves.append((u, w))

    def vertices(self, base: int, dims: list[int]) -> list[int]:
        out = [base]
        for i in dims:
            out += [x | (1 << i) for x in out]
        return out

    def stats(self, base: int, dims: list[int]) -> tuple[int, int]:
        vs = self.vertices(base, dims)
        return sum(self.c[x] for x in vs), sum(self.c[x] % 2 for x in vs)

    def get(self, v: int, dims: list[int], want: int) -> None:
        """Bring ``want`` (1 or 2) pebbles to v inside the subcube v + span(dims); the caller
        guarantees the hypothesis of Theorem 2 (i) or (ii) there."""
        d = len(dims)
        if d == 0:
            assert self.c[v] >= want
            return
        i, rest = dims[0], dims[1:]
        bit = 1 << i
        v2 = v ^ bit                                   # the neighbour of v in M2
        p1, q1 = self.stats(v, rest)
        _p2, q2 = self.stats(v2, rest)
        half = 1 << (d - 1)
        if want == 1:
            if p1 >= half:
                self.get(v, rest, 1)
            elif q2 > p1:                              # case (a1)
                self.get(v2, rest, 2)
                self.step(v2, v)
            else:                                      # case (a2): move everything across
                for x in self.vertices(v2, rest):
                    while self.c[x] >= 2:
                        self.step(x, x ^ bit)
                self.get(v, rest, 1)
            return
        if p1 > 2 * half - q1:                         # case (b1)
            self.get(v, rest, 2)
        elif p1 >= half:                               # case (b2)
            self.get(v, rest, 1)
            self.get(v2, rest, 2)
            self.step(v2, v)
        else:                                          # case (b3)
            t = half - (q1 + p1) // 2
            for x in self.vertices(v2, rest):
                while t > 0 and self.c[x] >= 2:
                    self.step(x, x ^ bit)
                    t -= 1
            self.get(v, rest, 1)
            self.get(v2, rest, 2)
            self.step(v2, v)


def search(adj: list[list[int]], counts: list[int], target: int, want: int, cost: int,
           toward_only: bool) -> tuple[list[Move] | None, int]:
    """Exhaustive search for steps bringing ``want`` pebbles to ``target``.

    Returns (moves or None, distributions visited).  Prunes with the weight
    sum_u c_u cost^-d(u, target), which no step increases and which must be at least
    ``want`` at the end.
    """
    dist = distances(adj, target)
    n = len(adj)
    arcs = [[w for w in adj[u] if not toward_only or dist[w] == dist[u] - 1] for u in range(n)]
    scale = cost ** max(max(dist), 0)
    unit = [0 if d < 0 else scale // cost ** d for d in dist]  # weight times cost^max_dist
    need = want * scale
    seen: set[tuple[int, ...]] = set()
    path: list[Move] = []

    def go(c: list[int], weight: int) -> bool:
        if c[target] >= want:
            return True
        if weight < need:
            return False
        key = tuple(c)
        if key in seen or len(seen) >= SEARCH_LIMIT:
            return False
        seen.add(key)
        for u in range(n):
            if c[u] >= cost:
                for w in arcs[u]:
                    c[u] -= cost
                    c[w] += 1
                    path.append((u, w))
                    if go(c, weight - cost * unit[u] + unit[w]):
                        return True
                    path.pop()
                    c[u] += cost
                    c[w] -= 1
        return False

    c = list(counts)
    ok = go(c, sum(x * y for x, y in zip(c, unit, strict=True)))
    if not ok and len(seen) >= SEARCH_LIMIT:
        raise RuntimeError("pebbling search gave up: the graph or the number of pebbles is too large")
    return (list(path) if ok else None), len(seen)


def layout(n: int, pebbles: int, target: int, mode: str, allow_target: bool,
           dist: list[int], seed: int) -> list[int]:
    counts = [0] * n
    if mode == "farthest":
        far = max(range(n), key=lambda u: (dist[u], -u))
        counts[far] = pebbles
        return counts
    rng = generator(seed)
    choices = np.array([u for u in range(n) if allow_target or u != target or n == 1])
    for u in rng.choice(choices, size=pebbles).tolist():
        counts[u] += 1
    return counts


class GraphPebblingEngine(SteppedEngine):
    """Engine E8 for graph pebbling (see the module docstring)."""

    code = "E8"
    default_max_steps = 10_000_000
    time_label = "Pebbling steps"
    substrate_kinds = ("static",)

    NAMES = ("pebbles", "target", "request", "cost")

    def _values(self, params: dict[str, Any], rule: GraphPebblingRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in self.NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, GraphPebblingRule)
        v = self._values(params, rule)
        for name in self.NAMES:
            if v[name] != int(v[name]):
                raise ValueError(f"{spec.id}: {name} must be a whole number")
        if v["request"] not in (1, 2):
            raise ValueError(f"{spec.id}: one or two pebbles can be requested at the target")
        if v["cost"] < 2:
            raise ValueError(f"{spec.id}: a pebbling step removes at least two pebbles")
        if rule.solver == "chung" and v["cost"] != 2:
            raise ValueError(f"{spec.id}: the algorithm of Theorem 2 is for steps of cost 2; "
                             "use the exhaustive search for other costs")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        v = self._values(params, rule)
        n = graph.n_nodes
        target = int(v["target"])
        target = n - 1 if target < 0 else target
        if not 0 <= target < n:
            raise ValueError(f"{spec.id}: the target must be a node of the graph (0..{n - 1})")
        adj = neighbours(graph)
        dist = distances(adj, target)
        cube = None
        if rule.solver == "chung":
            cube = cube_coordinates(adj, target)
            if cube is None:
                raise ValueError(f"{spec.id}: the algorithm of Theorem 2 needs an n-cube "
                                 "(e.g. a 2 x 2 x ... x 2 lattice without wrap-around)")
        pebbles = int(v["pebbles"])
        if pebbles < 0:  # -1: the cube's pebbling number 2^n, or one pebble per node
            pebbles = (1 << cube[0]) if cube is not None else n
        return {"n": n, "target": target, "adj": adj, "dist": dist, "cube": cube,
                "pebbles": pebbles, "request": int(v["request"]), "cost": int(v["cost"])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("pebbles on the graph", "pebbles at the target", "occupied nodes")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c, rule = state.compiled.data, state.compiled.rule
        counts = layout(c["n"], c["pebbles"], c["target"], rule.distribution, rule.allow_target,
                        c["dist"], state.seed)
        visited = 0
        if rule.solver == "chung":
            dim, label = c["cube"]
            node_of = [0] * c["n"]
            for u, x in enumerate(label):
                node_of[x] = u
            by_label = [counts[node_of[x]] for x in range(c["n"])]
            p = sum(by_label)
            q = sum(x % 2 for x in by_label)
            want = c["request"]
            feasible = p >= (1 << dim) if want == 1 else p > (2 << dim) - q
            moves: list[Move] | None = None
            if feasible:
                planner = ChungPlanner(by_label, dim)
                planner.get(0, list(range(dim)), want)
                moves = [(node_of[a], node_of[b]) for a, b in planner.moves]
            hypothesis = feasible
        else:
            moves, visited = search(c["adj"], counts, c["target"], c["request"], c["cost"],
                                    rule.toward_only)
            hypothesis = None
        state.data.update(counts=counts, start=list(counts), plan=moves or [], found=moves is not None,
                          hypothesis=hypothesis, played=0, toward=True, visited=visited)

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        counts = d["counts"]
        return [float(sum(counts)), float(counts[c["target"]]), float(sum(1 for x in counts if x))]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        if d["played"] >= len(d["plan"]):
            return "absorbed"
        u, w = d["plan"][d["played"]]
        counts = d["counts"]
        if counts[u] < c["cost"] or w not in c["adj"][u]:
            raise RuntimeError("pebbling plan made an illegal step")
        counts[u] -= c["cost"]
        counts[w] += 1
        d["toward"] = d["toward"] and c["dist"][w] == c["dist"][u] - 1
        d["played"] += 1
        state.time = float(d["played"])
        return "absorbed" if d["played"] >= len(d["plan"]) else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        start = d["start"]
        out: dict[str, Any] = {
            "pebbles": c["pebbles"], "nodes": c["n"], "request": c["request"], "cost": c["cost"],
            "at_target": d["counts"][c["target"]],
            "success": bool(d["counts"][c["target"]] >= c["request"]),
            "solvable": bool(d["found"]), "steps": d["played"],
            "all_steps_toward_target": bool(d["toward"]),
            "odd_nodes": sum(x % 2 for x in start), "occupied_nodes": sum(1 for x in start if x),
            "pebbles_left": sum(d["counts"]), "distributions_searched": d["visited"],
        }
        if c["cube"] is not None:
            out["dimension"] = c["cube"][0]
        if d["hypothesis"] is not None:
            out["theorem_2_hypothesis"] = bool(d["hypothesis"])
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"pebbles": np.array(d["counts"], dtype=np.float64),
                "start": np.array(d["start"], dtype=np.float64),
                "distance": np.array(state.compiled.data["dist"], dtype=np.float64)}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        plan = state.data["plan"]
        arr = np.array(plan, dtype=np.int64).reshape(-1, 2)
        return {"from": arr[:, 0], "to": arr[:, 1]}
