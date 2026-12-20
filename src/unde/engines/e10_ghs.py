"""Engine E10, the distributed minimum spanning tree algorithm of Gallager,
Humblet and Spira (ACM Trans. Program. Lang. Syst. 5 (1983) 66-77).

Executes :class:`~unde.spec.DistributedMstRule`.  Every node runs the
responses (1)-(12) of the source's appendix, word for word.  Messages
(Connect, Initiate, Test, Accept, Reject, Report, Change-root) travel with
independent uniform delays in (0, max_delay]; arrivals on one directed
link keep their sending order.  Each node keeps a first-come first-served
queue: a message whose response is 'place received message on end of
queue' waits there and is tried again after the node next handles another
message.  The algorithm stops when a core node receives Report(inf) with
its own best weight infinite ('halt').
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import DistributedMstRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

SLEEPING, FIND, FOUND = 0, 1, 2
BASIC, BRANCH, REJECTED = 0, 1, 2
KINDS = ("connect", "initiate", "test", "accept", "reject", "report", "change-root")
INF = math.inf


def random_connected_graph(n: int, mean_degree: float, rng: np.random.Generator
                           ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Edges (u, v) and distinct weights: a random recursive tree plus random extra links
    up to the mean degree, without repeats."""
    edges = {(int(rng.integers(v)), v) for v in range(1, n)}
    target = max(n - 1, round(mean_degree * n / 2))
    target = min(target, n * (n - 1) // 2)
    while len(edges) < target:
        a, b = (int(x) for x in rng.integers(n, size=2))
        if a != b:
            edges.add((min(a, b), max(a, b)))
    e = np.array(sorted(edges), np.int64)
    return e, rng.permutation(len(e)).astype(np.float64) + rng.random(len(e)) * 0.5 + 1.0


@dataclass
class Network:
    """The state of every node, edge and message in flight."""

    edges: NDArray[np.int64]
    weight: NDArray[np.float64]
    adj: list[list[int]]
    rng: np.random.Generator
    max_delay: float
    sn: list[int] = field(default_factory=list)
    se: list[dict[int, int]] = field(default_factory=list)
    fn: list[float] = field(default_factory=list)
    ln: list[int] = field(default_factory=list)
    best_edge: list[int | None] = field(default_factory=list)
    best_wt: list[float] = field(default_factory=list)
    test_edge: list[int | None] = field(default_factory=list)
    in_branch: list[int | None] = field(default_factory=list)
    find_count: list[int] = field(default_factory=list)
    queue: list[deque[tuple[str, tuple[Any, ...], int]]] = field(default_factory=list)
    events: list[tuple[float, int, int, str, tuple[Any, ...], int]] = field(default_factory=list)
    last: dict[tuple[int, int], float] = field(default_factory=dict)
    now: float = 0.0
    seq: int = 0
    sent: dict[str, int] = field(default_factory=dict)
    halted: bool = False
    halt_time: float = math.nan

    def __post_init__(self) -> None:
        n = len(self.adj)
        self.sn = [SLEEPING] * n
        self.se = [dict.fromkeys(self.adj[v], BASIC) for v in range(n)]
        self.fn = [0.0] * n
        self.ln = [0] * n
        self.best_edge = [None] * n
        self.best_wt = [INF] * n
        self.test_edge = [None] * n
        self.in_branch = [None] * n
        self.find_count = [0] * n
        self.queue = [deque() for _ in range(n)]
        self.sent = dict.fromkeys(KINDS, 0)

    def other(self, e: int, v: int) -> int:
        a, b = self.edges[e]
        return int(b if a == v else a)

    def send(self, v: int, e: int, kind: str, *args: Any) -> None:
        to = self.other(e, v)
        at = self.now + self.max_delay * (1.0 - self.rng.random())
        at = max(at, self.last.get((v, to), 0.0) + 1e-9)
        self.last[(v, to)] = at
        self.seq += 1
        heapq.heappush(self.events, (at, self.seq, to, kind, args, e))
        self.sent[kind] += 1

    # ---- the appendix, responses (1)-(12)
    def wakeup(self, v: int) -> None:
        m = min(self.adj[v], key=lambda e: self.weight[e])
        self.se[v][m] = BRANCH
        self.ln[v] = 0
        self.sn[v] = FOUND
        self.find_count[v] = 0
        self.send(v, m, "connect", 0)

    def test(self, v: int) -> None:
        basic = [e for e in self.adj[v] if self.se[v][e] == BASIC]
        if basic:
            edge = min(basic, key=lambda e: self.weight[e])
            self.test_edge[v] = edge
            self.send(v, edge, "test", self.ln[v], self.fn[v])
        else:
            self.test_edge[v] = None
            self.report(v)

    def report(self, v: int) -> None:
        if self.find_count[v] == 0 and self.test_edge[v] is None:
            self.sn[v] = FOUND
            branch = self.in_branch[v]
            assert branch is not None
            self.send(v, branch, "report", self.best_wt[v])

    def change_root(self, v: int) -> None:
        b = self.best_edge[v]
        assert b is not None
        if self.se[v][b] == BRANCH:
            self.send(v, b, "change-root")
        else:
            self.send(v, b, "connect", self.ln[v])
            self.se[v][b] = BRANCH

    def respond(self, v: int, kind: str, args: tuple[Any, ...], j: int) -> bool:
        """Handle one message; False means 'place received message on end of queue'."""
        if kind == "connect":
            (level,) = args
            if self.sn[v] == SLEEPING:
                self.wakeup(v)
            if level < self.ln[v]:
                self.se[v][j] = BRANCH
                self.send(v, j, "initiate", self.ln[v], self.fn[v], self.sn[v])
                if self.sn[v] == FIND:
                    self.find_count[v] += 1
            elif self.se[v][j] == BASIC:
                return False
            else:
                self.send(v, j, "initiate", self.ln[v] + 1, float(self.weight[j]), FIND)
        elif kind == "initiate":
            level, frag, state = args
            self.ln[v], self.fn[v], self.sn[v], self.in_branch[v] = level, frag, state, j
            self.best_edge[v], self.best_wt[v] = None, INF
            for i in self.adj[v]:
                if i != j and self.se[v][i] == BRANCH:
                    self.send(v, i, "initiate", level, frag, state)
                    if state == FIND:
                        self.find_count[v] += 1
            if state == FIND:
                self.test(v)
        elif kind == "test":
            level, frag = args
            if self.sn[v] == SLEEPING:
                self.wakeup(v)
            if level > self.ln[v]:
                return False
            if frag != self.fn[v]:
                self.send(v, j, "accept")
            else:
                if self.se[v][j] == BASIC:
                    self.se[v][j] = REJECTED
                if self.test_edge[v] != j:
                    self.send(v, j, "reject")
                else:
                    self.test(v)
        elif kind == "accept":
            self.test_edge[v] = None
            if self.weight[j] < self.best_wt[v]:
                self.best_edge[v], self.best_wt[v] = j, float(self.weight[j])
            self.report(v)
        elif kind == "reject":
            if self.se[v][j] == BASIC:
                self.se[v][j] = REJECTED
            self.test(v)
        elif kind == "report":
            (w,) = args
            if j != self.in_branch[v]:
                self.find_count[v] -= 1
                if w < self.best_wt[v]:
                    self.best_wt[v], self.best_edge[v] = w, j
                self.report(v)
            elif self.sn[v] == FIND:
                return False
            elif w > self.best_wt[v]:
                self.change_root(v)
            elif w == self.best_wt[v] == INF:
                self.halted = True
                self.halt_time = self.now
        else:  # change-root
            self.change_root(v)
        return True

    def serve(self, v: int) -> None:
        """Work through v's queue until a full pass handles nothing."""
        q = self.queue[v]
        progress = True
        while progress and q and not self.halted:
            progress = False
            for _ in range(len(q)):
                msg = q.popleft()
                if self.respond(v, *msg):
                    progress = True
                else:
                    q.append(msg)

    def run_until(self, t: float) -> None:
        while self.events and self.events[0][0] <= t and not self.halted:
            at, _, v, kind, args, e = heapq.heappop(self.events)
            self.now = at
            self.queue[v].append((kind, args, e))
            self.serve(v)
        if not self.halted:
            self.now = t

    def branch_edges(self) -> set[int]:
        return {e for v in range(len(self.adj)) for e, s in self.se[v].items() if s == BRANCH}


class DistributedMstEngine(SteppedEngine):
    """Engine E10 for the Gallager-Humblet-Spira algorithm (see the module docstring)."""

    code = "E10"
    default_max_steps = 10_000_000
    time_label = "Time"
    substrate_kinds = ("none",)
    threaded = True

    def _values(self, params: dict[str, Any], rule: DistributedMstRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")])
                for k in ("nodes", "mean_degree", "max_delay")}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, DistributedMstRule)
        v = self._values(params, rule)
        if v["nodes"] != int(v["nodes"]) or v["nodes"] < 2:
            raise ValueError(f"{spec.id}: nodes must be a whole number of at least 2")
        if v["max_delay"] <= 0:
            raise ValueError(f"{spec.id}: the largest delay must be positive")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        return {**self._values(params, rule), "single_start": rule.single_start}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("fragments", "highest level", "messages", "awake nodes")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        n = int(c["nodes"])
        edges, weight = random_connected_graph(n, c["mean_degree"], rng)
        adj: list[list[int]] = [[] for _ in range(n)]
        for e, (a, b) in enumerate(edges):
            adj[int(a)].append(e)
            adj[int(b)].append(e)
        net = Network(edges, weight, adj, rng, c["max_delay"])
        for v in ([0] if c["single_start"] else range(n)):
            net.wakeup(v)
        state.data.update(net=net, n=n, row=[float(n), 0.0, float(sum(net.sent.values())),
                                             0.0])

    def _row(self, state: SteppedState) -> list[float]:
        return list(state.data["row"])

    def _fragments(self, net: Network, n: int) -> int:
        g = nx.Graph()
        g.add_nodes_from(range(n))
        g.add_edges_from(tuple(int(x) for x in net.edges[e]) for e in net.branch_edges())
        return int(nx.number_connected_components(g))

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        d = state.data
        net: Network = d["net"]
        net.run_until(float(state.step + 1))
        n = d["n"]
        d["row"] = [float(self._fragments(net, n)), float(max(net.ln)),
                    float(sum(net.sent.values())), float(np.mean([s != SLEEPING
                                                                  for s in net.sn]))]
        state.time = net.halt_time if net.halted else float(state.step + 1)
        if net.halted or not net.events:
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        from ..analytic_ghs import ghs_message_bound, ghs_time_bound

        d = state.data
        net: Network = d["net"]
        n = d["n"]
        g = nx.Graph()
        for e, (a, b) in enumerate(net.edges):
            g.add_edge(int(a), int(b), weight=float(net.weight[e]), id=e)
        mst = {g.edges[u, v]["id"] for u, v in nx.minimum_spanning_edges(g, data=False)}
        found = net.branch_edges()
        return {"nodes": n, "edges": len(net.edges), "halted": net.halted,
                "completion_time": net.halt_time, "messages": sum(net.sent.values()),
                **{f"messages_{k.replace('-', '_')}": c for k, c in net.sent.items()},
                "message_bound": ghs_message_bound(n, len(net.edges)),
                "time_bound": ghs_time_bound(n), "highest_level": max(net.ln),
                "tree_edges": len(found), "is_minimum_spanning_tree": found == mst,
                "branch_marks_agree": all(net.se[int(a)][e] == net.se[int(b)][e] == BRANCH
                                          for e in found for a, b in [net.edges[e]]),
                "tree_weight": float(sum(net.weight[e] for e in found)),
                "minimum_weight": float(sum(net.weight[e] for e in mst))}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        net: Network = state.data["net"]
        return {"level": np.asarray(net.ln, np.float64),
                "fragment": np.asarray(net.fn, np.float64)}
