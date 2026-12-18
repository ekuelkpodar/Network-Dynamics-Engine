"""Engine E1, link reversal (E. M. Gafni, D. P. Bertsekas, 'Distributed
algorithms for generating loop-free routes in networks with frequently
changing topology', IEEE Trans. Commun. 29(1), 11-18 (1981)).

Executes :class:`~unde.spec.LinkReversalRule` on a static undirected
network that must be connected.  Each node i carries a number, (a_i, i) for
the full reversal method or (a_i, b_i, i) for the partial reversal method,
ordered lexicographically; a link points from the higher to the lower
number, and every link at the destination points into it.  So the directed
network is acyclic at all times.

A node other than the destination that is not next to it and has no
outgoing link (the set S(u) of Section IV) acts:

* full: a_i = max{a_j : j a neighbour} + 1, reversing all its links;
* partial: a_i = min{a_j} + 1, and if some neighbour has a_j equal to the
  new a_i, b_i = min{b_j : such j} - 1 (b_i is kept otherwise).

``synchronous``: every node of S acts in one iteration (they are never
neighbours, Lemma 2); ``asynchronous``: one random node of S per step.
The run stops when S is empty, i.e. the network is destination oriented.

Start: the given initial values (heights: a for full, b for partial with
a = 0), else for ``failure`` the hop distances to the destination (a
destination-oriented start) after which ``failures`` random links fail,
keeping the network connected; for ``random`` a random order.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import LinkReversalRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState


def _connected(n: int, adj: list[set[int]]) -> bool:
    seen = {0}
    q = deque([0])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                q.append(v)
    return len(seen) == n


class LinkReversalEngine(SteppedEngine):
    """Engine E1 for full and partial link reversal (see the module docstring)."""

    code = "E1"
    default_max_steps = 100_000
    substrate_kinds = ("static",)
    time_label = "Iteration"
    needs_max_time = False
    init_modes = ("random", "values")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, LinkReversalRule)
        for name in (rule.destination_param, rule.failures_param):
            x = float(params[name])
            if x != int(x) or x < 0:
                raise ValueError(f"{spec.id}: {name} must be a whole number, at least 0")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, LinkReversalRule)
        n = graph.n_nodes
        ptr, idx = np.asarray(graph.indptr, np.int64), np.asarray(graph.indices, np.int64)
        adj = [{int(v) for v in idx[ptr[u]:ptr[u + 1]] if int(v) != u} for u in range(n)]
        for u in range(n):
            for v in adj[u]:
                adj[v].add(u)
        dest = int(float(params[rule.destination_param]))
        if dest >= n:
            raise ValueError(f"{spec.id}: the destination must be a node of the network")
        if not _connected(n, adj):
            raise ValueError(f"{spec.id}: the network must be connected (the source's assumption)")
        return {"n": n, "adj": adj, "dest": dest, "failures": int(float(params[rule.failures_param])),
                "method": rule.method, "start": rule.start, "order": rule.order}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("nodes without a route", "nodes with no outgoing link")

    # ---- numbers and directions -------------------------------------------------------------------
    def _key(self, d: dict[str, Any], i: int) -> tuple[int, int, int]:
        return (int(d["a"][i]), int(d["b"][i]), i)

    def _routed(self, state: SteppedState) -> NDArray[np.bool_]:
        """Nodes with a directed path to the destination."""
        c, d = state.compiled.data, state.data
        ok = np.zeros(c["n"], np.bool_)
        ok[c["dest"]] = True
        q = deque([c["dest"]])
        while q:
            v = q.popleft()
            for u in d["adj"][v]:  # u -> v when v is lower
                if not ok[u] and (v == c["dest"] or self._key(d, v) < self._key(d, u)):
                    ok[u] = True
                    q.append(u)
        return ok

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c, d = state.compiled.data, state.data
        n, dest = c["n"], c["dest"]
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 555])))
        adj = [set(s) for s in c["adj"]]
        if init.mode == "values":
            if init.values is None or len(init.values) != n:
                raise ValueError("PM-555: give one initial height per node")
            h = np.rint(np.asarray(init.values, np.float64)).astype(np.int64)
        elif c["start"] == "random":
            h = rng.permutation(n).astype(np.int64)
        else:
            h = np.full(n, -1, np.int64)
            h[dest] = 0
            q = deque([dest])
            while q:
                v = q.popleft()
                for u in adj[v]:
                    if h[u] < 0:
                        h[u] = h[v] + 1
                        q.append(u)
            edges = sorted((u, v) for u in range(n) for v in adj[u] if u < v)
            failed = 0
            for k in rng.permutation(len(edges)):
                if failed >= c["failures"]:
                    break
                u, v = edges[int(k)]
                adj[u].discard(v)
                adj[v].discard(u)
                if _connected(n, adj):
                    failed += 1
                else:
                    adj[u].add(v)
                    adj[v].add(u)
        if c["method"] == "full":
            a, b = h.copy(), np.zeros(n, np.int64)
        else:
            a, b = np.zeros(n, np.int64), h.copy()
        d.update(rng=rng, adj=adj, a=a, b=b, a0=a.copy(), b0=b.copy(), acted=np.zeros(n, np.int64),
                 link_flips=0, sinks=self._sinks_raw(c, adj, a, b))
        d["routed0"] = self._routed(state)
        d["initial_sinks"] = len(d["sinks"])

    def _sinks_raw(self, c: dict[str, Any], adj: list[set[int]], a: NDArray[np.int64],
                   b: NDArray[np.int64]) -> list[int]:
        dest = c["dest"]
        out = []
        for i in range(c["n"]):
            if i == dest or dest in adj[i]:
                continue
            k = (int(a[i]), int(b[i]), i)
            if all((int(a[j]), int(b[j]), j) > k for j in adj[i]):
                out.append(i)
        return out

    def _row(self, state: SteppedState) -> list[float]:
        return [float((~self._routed(state)).sum()), float(len(state.data["sinks"]))]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        a, b, adj = d["a"], d["b"], d["adj"]
        sinks = d["sinks"]
        if c["order"] == "asynchronous" and sinks:
            sinks = [sinks[int(d["rng"].integers(len(sinks)))]]
        new = {}
        for i in sinks:
            nb = sorted(adj[i])
            if c["method"] == "full":
                new[i] = (max(int(a[j]) for j in nb) + 1, int(b[i]))
            else:
                ai = min(int(a[j]) for j in nb) + 1
                same = [int(b[j]) for j in nb if int(a[j]) == ai]
                new[i] = (ai, min(same) - 1 if same else int(b[i]))
        for i, (ai, bi) in new.items():
            before = self._key(d, i)
            a[i], b[i] = ai, bi
            after = self._key(d, i)
            d["link_flips"] += sum(1 for j in adj[i] if j != c["dest"]
                                   and (self._key(d, j) < before) != (self._key(d, j) < after))
            d["acted"][i] += 1
        d["sinks"] = self._sinks_raw(c, adj, a, b)
        state.time = float(state.step + 1)
        return "absorbed" if not d["sinks"] else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        acted = d["acted"]
        return {"iterations": int(state.step), "node_reversals": int(acted.sum()),
                "link_reversals": int(d["link_flips"]), "reversing_nodes": int((acted > 0).sum()),
                "initial_sinks": int(d["initial_sinks"]), "oriented": bool(self._routed(state).all()),
                "routed_nodes_that_reversed": int((acted[d["routed0"]] > 0).sum())}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        links = sorted((u, v) for u in range(len(d["adj"])) for v in d["adj"][u] if u < v)
        return {"link_u": np.asarray([u for u, _ in links], np.int64),
                "link_v": np.asarray([v for _, v in links], np.int64)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"a": d["a"].copy(), "b": d["b"].copy(), "reversals": d["acted"].copy(),
                "initially_routed": d["routed0"].astype(np.int64), "routed": self._routed(state).astype(np.int64)}
