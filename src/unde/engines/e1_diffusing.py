"""Engine E1, termination detection for diffusing computations (Dijkstra,
Scholten, Inf. Process. Lett. 11, 1 (1980)).

Executes :class:`~unde.spec.DiffusingComputationRule` on a static network,
directed or not (an undirected link is an edge each way).  One node is the environment;
edges into it are dropped, so it has no predecessors.  Each edge's deficit
is the number of messages sent along it minus the number of signals sent
back.  For a node, C is the sum of the deficits of its incoming edges and D
that of its outgoing edges.

The computation proper (the source allows any): the environment sends one
message to each successor, once.  Every message received gives its
receiver a Poisson(mu) number of further messages to send, each to a
random successor, until ``cap`` messages have been sent in all.  A node
sends only while C > 0 (invariant P3: C > 0 or D = 0).

Signals: an internal node may send a signal when G holds, C > 1 or
(C = 1 and D = 0), and it keeps C > 0 while it still has messages to send.
With the 'cornet' each node remembers the predecessor of its oldest
unanswered message and signals it last (the engagement edges then form a
tree, invariant P4); with the 'bag' any unanswered predecessor may be
signalled.

At every step one enabled action (a node's message or a node's signal) is
chosen uniformly at random; delivery is immediate.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import DiffusingComputationRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState


class DiffusingSystem:
    """The state of the computation and of the signalling (plain Python)."""

    def __init__(self, n: int, ptr: NDArray[np.int64], idx: NDArray[np.int64], env: int, mu: float,
                 cap: int, cornet: bool, rng: np.random.Generator) -> None:
        self.n, self.env, self.mu, self.cap, self.cornet, self.rng = n, env, mu, cap, cornet, rng
        self.succ = [[int(w) for w in idx[ptr[v]:ptr[v + 1]] if w != env and w != v] for v in range(n)]
        self.deficit: dict[tuple[int, int], int] = {}
        self.c = np.zeros(n, np.int64)
        self.d = np.zeros(n, np.int64)
        self.work = np.zeros(n, np.int64)
        self.pending: list[list[int]] = [[] for _ in range(n)]  # predecessors, oldest first
        self.messages = 0
        self.signals = 0
        for w in self.succ[env]:
            self._send(env, w)

    def _send(self, v: int, w: int) -> None:
        self.deficit[v, w] = self.deficit.get((v, w), 0) + 1
        self.d[v] += 1
        self.c[w] += 1
        self.pending[w].append(v)
        self.messages += 1
        if self.succ[w]:
            self.work[w] += self.rng.poisson(self.mu)

    def can_send(self, v: int) -> bool:
        return (v != self.env and self.work[v] > 0 and self.c[v] > 0 and bool(self.succ[v])
                and self.messages < self.cap)

    def can_signal(self, v: int) -> bool:
        c, d = self.c[v], self.d[v]
        if v == self.env or c == 0 or not (c > 1 or (c == 1 and d == 0)):
            return False
        return not (c == 1 and self.can_send(v))

    def computing(self) -> bool:
        """True while the computation proper can still send a message."""
        return any(self.can_send(v) for v in range(self.n))

    def step(self) -> str | None:
        """Make one random enabled action; returns 'message', 'signal' or None."""
        acts = [(0, v) for v in range(self.n) if self.can_send(v)]
        acts += [(1, v) for v in range(self.n) if self.can_signal(v)]
        if not acts:
            return None
        what, v = acts[int(self.rng.integers(len(acts)))]
        if what == 0:
            self.work[v] -= 1
            self._send(v, self.succ[v][int(self.rng.integers(len(self.succ[v])))])
            return "message"
        bag = self.pending[v]
        if self.cornet:
            j = 0 if len(bag) == 1 else 1 + int(self.rng.integers(len(bag) - 1))
        else:
            j = int(self.rng.integers(len(bag)))
        u = bag.pop(j)
        self.deficit[u, v] -= 1
        self.d[u] -= 1
        self.c[v] -= 1
        self.signals += 1
        return "signal"

    def engaged(self) -> NDArray[np.bool_]:
        return (self.c > 0) | (self.d > 0)

    def engagement_tree_ok(self) -> bool:
        """P4 via the cornets: every engaged internal node's oldest predecessor
        is engaged, and following oldest predecessors leads to the environment."""
        eng = self.engaged()
        for v in range(self.n):
            if v == self.env or not eng[v]:
                continue
            seen, u = set(), v
            while u != self.env:
                if u in seen or not self.pending[u]:
                    return False
                seen.add(u)
                u = self.pending[u][0]
        return True


class DiffusingComputationEngine(SteppedEngine):
    """Engine E1 for termination detection of diffusing computations (see the module docstring)."""

    code = "E1"
    default_max_steps = 100_000
    substrate_kinds = ("static",)
    time_label = "Action"
    needs_max_time = False
    allow_directed = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, DiffusingComputationRule)
        if not float(params[rule.offspring_param]) >= 0.0:
            raise ValueError(f"{spec.id}: {rule.offspring_param} must not be negative")
        for name in (rule.environment_param, rule.cap_param):
            x = float(params[name])
            if x != int(x) or x < 0:
                raise ValueError(f"{spec.id}: {name} must be a whole number, at least 0")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, DiffusingComputationRule)
        env = int(float(params[rule.environment_param]))
        if env >= graph.n_nodes:
            raise ValueError(f"{spec.id}: the environment node {env} is not in the network")
        return {"ptr": np.asarray(graph.indptr, np.int64), "idx": np.asarray(graph.indices, np.int64),
                "env": env, "mu": float(params[rule.offspring_param]),
                "cap": int(float(params[rule.cap_param])), "cornet": rule.bookkeeping == "cornet"}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("engaged nodes", "messages", "signals", "environment D")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 372])))
        sysm = DiffusingSystem(state.compiled.graph.n_nodes, c["ptr"], c["idx"], c["env"], c["mu"], c["cap"],
                               c["cornet"], rng)
        state.data.update(sys=sysm, ended_at=-1, neutral_at=-1, early=0, tree_breaks=0)
        self._note(state, 0)

    def _note(self, state: SteppedState, t: int) -> None:
        d = state.data
        s: DiffusingSystem = d["sys"]
        busy = s.computing()
        if not busy and d["ended_at"] < 0:
            d["ended_at"] = t
        if s.d[s.env] == 0 and d["neutral_at"] < 0:
            d["neutral_at"] = t
        if s.d[s.env] == 0 and (busy or s.engaged().any()):
            d["early"] += 1  # the environment is neutral while the computation goes on (Theorem 2 fails)
        if s.cornet and not s.engagement_tree_ok():
            d["tree_breaks"] += 1

    def _row(self, state: SteppedState) -> list[float]:
        s: DiffusingSystem = state.data["sys"]
        return [float(s.engaged().sum()), float(s.messages), float(s.signals), float(s.d[s.env])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        s: DiffusingSystem = state.data["sys"]
        if s.step() is None:
            return "absorbed"
        state.time = float(state.step + 1)
        self._note(state, state.step + 1)
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        s: DiffusingSystem = d["sys"]
        return {"messages": s.messages, "signals": s.signals,
                "computation_ended_at": d["ended_at"], "environment_neutral_at": d["neutral_at"],
                "environment_neutral": bool(s.d[s.env] == 0), "all_neutral": bool(not s.engaged().any()),
                "balanced_edges": all(v == 0 for v in s.deficit.values()),
                "neutral_while_running": d["early"], "tree_breaks": d["tree_breaks"],
                "min_deficit": min(s.deficit.values(), default=0)}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        s: DiffusingSystem = state.data["sys"]
        return {"C": s.c.copy(), "D": s.d.copy(), "engaged": s.engaged().astype(np.int64)}
