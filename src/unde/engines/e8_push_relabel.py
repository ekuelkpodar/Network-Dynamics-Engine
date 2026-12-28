"""Engine E8, the push-relabel maximum-flow algorithm (A. V. Goldberg and
R. E. Tarjan, 'A new approach to the maximum-flow problem', J. ACM 35
(1988) 921-940).

Executes :class:`~unde.spec.PushRelabelRule`.  The network is the graph:
every edge (v, w) has a capacity c(v, w) > 0, its weight, or on an
unweighted graph a whole number drawn uniformly from 1..``max_capacity``
(all ones when that is 0), drawn with ``capacity_seed`` so that every run on
the same graph sees the same network.  An undirected edge has the same capacity both
ways.  Following Section 4, each unordered pair {v, w} joined by an edge in
either direction is one "undirected edge" carrying c(v, w), c(w, v) and the
antisymmetric flow f(v, w) = -f(w, v).

The algorithm (Figure 2) starts from the preflow that saturates every edge
out of the source s and from the simple labeling d(s) = n, d(v) = 0
(``labels`` "simple"), or the exact one d(v) = min(d_Gf(v, t), d_Gf(v, s) + n)
computed by backward breadth-first searches (``labels`` "exact").  It then
applies the two basic operations of Figure 1 until no vertex is active:

    Push(v, w):  v active, r_f(v, w) > 0, d(v) = d(w) + 1;
                 send min(e(v), r_f(v, w)) from v to w.
    Relabel(v):  v active and d(v) <= d(w) for every residual edge (v, w);
                 d(v) <- min{d(w) + 1 : (v, w) residual}.

A vertex v other than s, t is active when e(v) > 0 and d(v) is finite (or,
for the minimum-cut variant at the end of Section 3, d(v) < n).  Push and
relabel are applied through the push/relabel operation of Figure 3 (each
vertex walks its edge list with a current edge and relabels when it falls
off the end).  ``selection`` picks the order:

* "fifo":    the first-in, first-out algorithm of Section 4: a queue of
             active vertices, each removed vertex discharged (Figure 4) until
             its excess is zero or its label increases (``until_inactive``
             keeps going until it is inactive, the other extreme the text
             allows), newly active vertices joining the rear;
* "highest": the maximum-distance method: always discharge an active vertex
             of largest label;
* "generic": the generic algorithm: one push/relabel operation on an active
             vertex picked at random.

One engine step is one discharge ("fifo", "highest") or one push/relabel
operation ("generic").  Counts of relabelings, saturating and
non-saturating pushes and (FIFO) passes over the queue are kept for the
bounds of Lemmas 3.8-3.10, 4.3 and Corollary 4.4; with ``audit`` the
labeling is checked for validity (Lemma 3.1) and monotonicity (Lemma 3.6)
after every step.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, PushRelabelRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

INF = 1 << 60


def network(graph: Any, max_capacity: int, seed: int) -> dict[str, Any]:
    """Pairs, capacities and per-vertex edge lists of the flow network of ``graph``.

    Returns ``a``, ``b`` (endpoints of each undirected edge, a < b), ``cap_ab``, ``cap_ba``
    (capacities both ways), ``adj`` (for every vertex the list of (pair, sign): sign +1 when
    the vertex is ``a``), and ``m`` (number of directed edges with positive capacity).
    """
    n = graph.n_nodes
    src = np.repeat(np.arange(n), np.diff(graph.indptr))
    dst = graph.indices.astype(np.int64)
    if graph.weights is not None:
        cap = graph.weights.astype(np.float64)
    elif max_capacity > 0:
        rng = generator(seed)
        if graph.directed:
            cap = rng.integers(1, max_capacity + 1, size=src.size).astype(np.float64)
        else:  # one draw per undirected edge, used both ways
            lo = np.minimum(src, dst) * n + np.maximum(src, dst)
            keys, inv = np.unique(lo, return_inverse=True)
            cap = rng.integers(1, max_capacity + 1, size=keys.size).astype(np.float64)[inv]
    else:
        cap = np.ones(src.size)
    pairs: dict[tuple[int, int], int] = {}
    a: list[int] = []
    b: list[int] = []
    cab: list[float] = []
    cba: list[float] = []
    for v, w, c in zip(src.tolist(), dst.tolist(), cap.tolist(), strict=True):
        if v == w or c <= 0:
            continue
        key = (min(v, w), max(v, w))
        k = pairs.get(key)
        if k is None:
            k = pairs[key] = len(a)
            a.append(key[0])
            b.append(key[1])
            cab.append(0.0)
            cba.append(0.0)
        if v == key[0]:
            cab[k] = c
        else:
            cba[k] = c
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for k, (x, y) in enumerate(zip(a, b, strict=True)):
        adj[x].append((k, 1))
        adj[y].append((k, -1))
    m = sum(1 for x in cab if x > 0) + sum(1 for x in cba if x > 0)
    return {"a": a, "b": b, "cap_ab": cab, "cap_ba": cba, "adj": adj, "m": m}


class Flow:
    """Preflow, labels and excesses of a run, with the operations of Figures 1, 3 and 4."""

    def __init__(self, net: dict[str, Any], n: int, s: int, t: int, cut_only: bool) -> None:
        self.n, self.s, self.t, self.cut_only = n, s, t, cut_only
        self.a, self.b = net["a"], net["b"]
        self.cab, self.cba = net["cap_ab"], net["cap_ba"]
        self.adj = net["adj"]
        self.f = [0.0] * len(self.a)          # f(a, b) = -f(b, a)
        self.e = [0.0] * n
        self.d = [0] * n
        self.cur = [0] * n
        self.relabels = self.sat = self.nonsat = 0

    # residual capacity of the pair seen from vertex v (sign +1: v = a)
    def resid(self, k: int, sign: int) -> float:
        return self.cab[k] - self.f[k] if sign > 0 else self.cba[k] + self.f[k]

    def other(self, k: int, sign: int) -> int:
        return self.b[k] if sign > 0 else self.a[k]

    def active(self, v: int) -> bool:
        if v in (self.s, self.t) or self.e[v] <= 0:
            return False
        return self.d[v] < (self.n if self.cut_only else INF)

    def start(self, exact: bool) -> list[int]:
        """Initial preflow (saturate the source's edges) and labeling; returns the vertices
        given excess, in edge-list order."""
        s = self.s
        first: list[int] = []
        for k, sign in self.adj[s]:
            c = self.cab[k] if sign > 0 else self.cba[k]
            if c > 0:
                self.f[k] += c if sign > 0 else -c
                w = self.other(k, sign)
                self.e[w] += c
                self.e[s] -= c
                if w != self.t and w not in first:
                    first.append(w)
        self.d = [0] * self.n
        self.d[s] = self.n
        if exact:
            self.d = self.exact_labels()
        return first

    def distances_to(self, root: int) -> list[int]:
        """Residual distance d_Gf(v, root) of every v (INF if root is unreachable)."""
        dist = [INF] * self.n
        dist[root] = 0
        q = deque([root])
        while q:
            w = q.popleft()
            for k, sign in self.adj[w]:
                v = self.other(k, sign)
                # residual edge (v, w): seen from v the sign flips
                if dist[v] == INF and self.resid(k, -sign) > 0:
                    dist[v] = dist[w] + 1
                    q.append(v)
        return dist

    def exact_labels(self) -> list[int]:
        """d(v) = min(d_Gf(v, t), d_Gf(v, s) + n) (Section 2), with d(s) = n, d(t) = 0."""
        dt, ds = self.distances_to(self.t), self.distances_to(self.s)
        d = [min(x, y + self.n if y < INF else INF) for x, y in zip(dt, ds, strict=True)]
        d[self.s], d[self.t] = self.n, 0
        return d

    def push_relabel(self, v: int) -> tuple[str, int]:
        """Figure 3 on active v.  Returns ("push", w), ("advance", -1) or ("relabel", -1)."""
        edges = self.adj[v]
        k, sign = edges[self.cur[v]]
        w = self.other(k, sign)
        r = self.resid(k, sign)
        if r > 0 and self.d[v] == self.d[w] + 1:
            delta = min(self.e[v], r)
            self.f[k] += delta if sign > 0 else -delta
            self.e[v] -= delta
            self.e[w] += delta
            if delta == r:
                self.sat += 1
            else:
                self.nonsat += 1
            return "push", w
        if self.cur[v] + 1 < len(edges):
            self.cur[v] += 1
            return "advance", -1
        self.cur[v] = 0
        self.relabel(v)
        return "relabel", -1

    def relabel(self, v: int) -> None:
        best = INF
        for k, sign in self.adj[v]:
            if self.resid(k, sign) > 0:
                best = min(best, self.d[self.other(k, sign)] + 1)
        self.d[v] = best
        self.relabels += 1

    def valid(self) -> bool:
        """d(s) = n, d(t) = 0 and d(v) <= d(w) + 1 on every residual edge (Lemma 3.1)."""
        if self.d[self.s] != self.n or self.d[self.t] != 0:
            return False
        for k in range(len(self.a)):
            x, y = self.a[k], self.b[k]
            if self.resid(k, 1) > 0 and self.d[x] > self.d[y] + 1:
                return False
            if self.resid(k, -1) > 0 and self.d[y] > self.d[x] + 1:
                return False
        return True

    def source_side(self) -> list[bool]:
        """Vertices from which t is NOT reachable in the residual graph (the cut side S of s)."""
        dt = self.distances_to(self.t)
        return [x == INF for x in dt]

    def cut_capacity(self, side: list[bool]) -> float:
        total = 0.0
        for k in range(len(self.a)):
            x, y = self.a[k], self.b[k]
            if side[x] and not side[y]:
                total += self.cab[k]
            elif side[y] and not side[x]:
                total += self.cba[k]
        return total

    def conservation_error(self) -> float:
        """Largest |excess| over vertices other than s and t (zero for a flow)."""
        return max((abs(self.e[v]) for v in range(self.n) if v not in (self.s, self.t)), default=0.0)

    def capacity_ok(self) -> bool:
        return all(-self.cba[k] - 1e-9 <= self.f[k] <= self.cab[k] + 1e-9 for k in range(len(self.f)))


class PushRelabelEngine(SteppedEngine):
    """Engine E8 for the push-relabel maximum-flow algorithm (see the module docstring)."""

    code = "E8"
    default_max_steps = 10_000_000
    time_label = "Operations"
    substrate_kinds = ("static",)
    allow_directed = True

    def _values(self, params: dict[str, Any], rule: PushRelabelRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")])
                for k in ("source", "sink", "max_capacity", "capacity_seed")}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, PushRelabelRule)
        v = self._values(params, rule)
        for name in ("source", "sink", "max_capacity", "capacity_seed"):
            if v[name] != int(v[name]):
                raise ValueError(f"{spec.id}: {name} must be a whole number")
        if v["max_capacity"] < 0:
            raise ValueError(f"{spec.id}: the largest capacity must be non-negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        v = self._values(params, rule)
        n = graph.n_nodes
        s, t = int(v["source"]), int(v["sink"])
        t = n - 1 if t < 0 else t
        if not (0 <= s < n and 0 <= t < n) or s == t:
            raise ValueError(f"{spec.id}: source and sink must be two different nodes (0..{n - 1})")
        return {"n": n, "s": s, "t": t, "max_capacity": int(v["max_capacity"]),
                "capacity_seed": int(v["capacity_seed"]), "graph": graph}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("excess at the sink", "active vertices", "largest label", "relabelings",
                "non-saturating pushes")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c, rule = state.compiled.data, state.compiled.rule
        net = network(c["graph"], c["max_capacity"], c["capacity_seed"])
        fl = Flow(net, c["n"], c["s"], c["t"], rule.min_cut_only)
        first = fl.start(rule.labels == "exact")
        # queue entries carry the pass that will discharge them (Section 4)
        queue: deque[tuple[int, int]] = deque((v, 1) for v in first if fl.active(v))
        state.data.update(fl=fl, net=net, queue=queue, inq=set(v for v, _ in queue),
                          passes=0, ops=0, valid=fl.valid(), monotone=True,
                          max_label=max(fl.d[v] for v in range(c["n"]) if v != c["s"]) if c["n"] > 1 else 0,
                          rng=generator(state.seed + 1))

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        fl: Flow = d["fl"]
        act = sum(1 for v in range(c["n"]) if fl.active(v))
        return [fl.e[c["t"]], float(act), float(d["max_label"]), float(fl.relabels), float(fl.nonsat)]

    def _note(self, state: SteppedState, before: list[int] | None) -> None:
        d = state.data
        fl: Flow = d["fl"]
        c = state.compiled.data
        for v in range(c["n"]):
            if v != c["s"] and fl.d[v] < INF:
                d["max_label"] = max(d["max_label"], fl.d[v])
        if before is not None:
            d["valid"] = d["valid"] and fl.valid()
            d["monotone"] = d["monotone"] and all(x >= y for x, y in zip(fl.d, before, strict=True))

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        rule, d = state.compiled.rule, state.data
        fl: Flow = d["fl"]
        before = list(fl.d) if rule.audit else None
        if rule.selection == "generic":
            act = [v for v in range(fl.n) if fl.active(v)]
            if not act:
                return "absorbed"
            v = act[int(d["rng"].integers(len(act)))]
            fl.push_relabel(v)
            d["ops"] += 1
        else:
            if rule.selection == "highest":
                act = [v for v in range(fl.n) if fl.active(v)]
                if not act:
                    return "absorbed"
                top = max(fl.d[v] for v in act)
                v = min(u for u in act if fl.d[u] == top)
                self._discharge(state, v, 0, None)
            else:
                queue = d["queue"]
                while queue and not fl.active(queue[0][0]):
                    d["inq"].discard(queue.popleft()[0])
                if not queue:
                    return "absorbed"
                v, p = queue.popleft()
                d["inq"].discard(v)
                d["passes"] = max(d["passes"], p)
                self._discharge(state, v, p, queue)
        self._note(state, before)
        state.time = float(d["ops"])
        return None if any(fl.active(v) for v in range(fl.n)) else "absorbed"

    def _discharge(self, state: SteppedState, v: int, p: int,
                   queue: deque[tuple[int, int]] | None) -> None:
        """Figure 4: push/relabel v until its excess is zero or its label increases (or until
        it is inactive), queueing vertices that become active at the rear."""
        d, rule = state.data, state.compiled.rule
        fl: Flow = d["fl"]
        while True:
            what, w = fl.push_relabel(v)
            d["ops"] += 1
            if queue is not None and what == "push" and w not in d["inq"] and fl.active(w):
                queue.append((w, p + 1))
                d["inq"].add(w)
            if fl.e[v] <= 0 or not fl.active(v):
                break
            if what == "relabel" and rule.discharge == "until_relabel":
                break
        if queue is not None and fl.active(v) and v not in d["inq"]:
            queue.append((v, p + 1))
            d["inq"].add(v)

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        fl: Flow = d["fl"]
        side = fl.source_side()
        return {"flow_value": fl.e[c["t"]], "cut_capacity": fl.cut_capacity(side),
                "cut_size": int(sum(side)), "n": c["n"], "m": d["net"]["m"],
                "relabelings": fl.relabels, "saturating_pushes": fl.sat,
                "nonsaturating_pushes": fl.nonsat, "operations": d["ops"],
                "passes": d["passes"], "largest_label": d["max_label"],
                "labeling_valid": bool(d["valid"]), "labels_never_decrease": bool(d["monotone"]),
                "conservation_error": fl.conservation_error(), "capacity_ok": fl.capacity_ok(),
                "active_left": sum(1 for v in range(c["n"]) if fl.active(v))}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        fl: Flow = state.data["fl"]
        lab = np.array([x if x < INF else -1 for x in fl.d], dtype=np.float64)
        return {"label": lab, "excess": np.array(fl.e, dtype=np.float64),
                "source side": np.array(fl.source_side(), dtype=np.float64)}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        fl: Flow = state.data["fl"]
        return {"tail": np.array(fl.a, dtype=np.int64), "head": np.array(fl.b, dtype=np.int64),
                "flow": np.array(fl.f, dtype=np.float64),
                "capacity": np.array(fl.cab, dtype=np.float64),
                "reverse_capacity": np.array(fl.cba, dtype=np.float64)}
