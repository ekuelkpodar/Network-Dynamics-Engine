"""Engine E1, search by a walk in a power-law network (Adamic, Lukose,
Puniyani, Huberman, Phys. Rev. E 64, 046135 (2001)).

Executes :class:`~unde.spec.SearchWalkRule` on a static undirected network.
A single walker starts at the start node.  At every node it stands on, it
scans its first neighbours, and with ``scan='second'`` also their
neighbours (the source scans both); every scanned node counts as found.
Then it moves on:

* ``random``: to a random neighbour, but not back to the node it has just
  come from unless that is its only neighbour (the source's random walk,
  "only retracing the last step is disallowed");
* ``degree``: to its highest-degree neighbour that it has not visited yet
  (ties broken at random), the source's self-avoiding walk that prefers
  high-degree nodes; when every neighbour has been visited it falls back
  to the random move (the source does not say what then; it notes that the
  walk "still cannot avoid retracing its steps").

Each visit is coloured as in the source: white if the node had not been
visited before, gray if it had been but some neighbour had not, black if
it and all its neighbours had been.  The run stops when every node of the
start node's connected component has been found.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, SearchWalkRule
from .base import Compiled
from .rng import randint, seed_state
from .stepped import SteppedEngine, SteppedState

WHITE, GRAY, BLACK = 0, 1, 2


@njit(cache=True)
def scan(ptr, idx, v, depth, t, found):  # type: ignore[no-untyped-def]
    """Mark v's neighbourhood found at step t; returns the number newly found."""
    new = 0
    if found[v] < 0:
        found[v] = t
        new += 1
    for a in range(ptr[v], ptr[v + 1]):
        u = idx[a]
        if found[u] < 0:
            found[u] = t
            new += 1
        if depth == 2:
            for b in range(ptr[u], ptr[u + 1]):
                w = idx[b]
                if found[w] < 0:
                    found[w] = t
                    new += 1
    return new


@njit(cache=True)
def random_move(ptr, idx, cur, prev, rng):  # type: ignore[no-untyped-def]
    k = ptr[cur + 1] - ptr[cur]
    if k == 1:
        return idx[ptr[cur]]
    while True:
        u = idx[ptr[cur] + randint(rng, k)]
        if u != prev:
            return u


@njit(cache=True)
def walk(ptr, idx, degree_first, depth, pos, visits, unvisited_nb, found,  # type: ignore[no-untyped-def]
         t0, nsteps, target, nfound, colours, rng):
    """Make up to nsteps steps; pos = [current, previous].  Returns (steps made, nfound)."""
    for s in range(nsteps):
        if nfound >= target:
            return s, nfound
        cur, prev = pos[0], pos[1]
        nxt = -1
        if degree_first:
            best, ties = -1, 0
            for a in range(ptr[cur], ptr[cur + 1]):
                u = idx[a]
                if visits[u] == 0:
                    k = ptr[u + 1] - ptr[u]
                    if k > best:
                        best, ties, nxt = k, 1, u
                    elif k == best:
                        ties += 1
                        if randint(rng, ties) == 0:
                            nxt = u
        if nxt < 0:
            nxt = random_move(ptr, idx, cur, prev, rng)
        t = t0 + s + 1
        if visits[nxt] == 0:
            colours[WHITE] += 1
            for a in range(ptr[nxt], ptr[nxt + 1]):
                unvisited_nb[idx[a]] -= 1
        elif unvisited_nb[nxt] > 0:
            colours[GRAY] += 1
        else:
            colours[BLACK] += 1
        visits[nxt] += 1
        pos[0], pos[1] = nxt, cur
        nfound += scan(ptr, idx, nxt, depth, t, found)
    return nsteps, nfound


class SearchWalkEngine(SteppedEngine):
    """Engine E1 for search by a walk in a power-law network (see the module docstring)."""

    code = "E1"
    default_max_steps = 1_000_000
    substrate_kinds = ("static",)
    time_label = "Step"
    needs_max_time = False

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, SearchWalkRule)
        x = float(params[rule.start_param])
        if x != int(x) or x < 0:
            raise ValueError(f"{spec.id}: {rule.start_param} must be a whole number, at least 0")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, SearchWalkRule)
        n = graph.n_nodes
        start = int(float(params[rule.start_param]))
        if start >= n:
            raise ValueError(f"{spec.id}: the start node {start} is not in the network")
        ptr = np.asarray(graph.indptr, np.int64)
        idx = np.asarray(graph.indices, np.int64)
        if ptr[start + 1] == ptr[start]:
            raise ValueError(f"{spec.id}: the start node {start} has no neighbours")
        seen = np.zeros(n, np.bool_)
        seen[start] = True
        stack = [start]
        while stack:
            v = stack.pop()
            for u in idx[ptr[v]:ptr[v + 1]]:
                if not seen[u]:
                    seen[u] = True
                    stack.append(int(u))
        return {"ptr": ptr, "idx": idx, "start": start, "target": int(seen.sum()),
                "degree_first": rule.strategy == "degree", "depth": 2 if rule.scan == "second" else 1}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("found nodes", "visited nodes")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = state.compiled.graph.n_nodes
        ptr = c["ptr"]
        found = np.full(n, -1, np.int64)
        visits = np.zeros(n, np.int64)
        unvisited_nb = np.diff(ptr).astype(np.int64)
        start = c["start"]
        visits[start] = 1
        for u in c["idx"][ptr[start]:ptr[start + 1]]:
            unvisited_nb[u] -= 1
        nfound = int(scan(ptr, c["idx"], start, c["depth"], 0, found))
        state.data.update(rng=seed_state(np.uint64(state.seed)), found=found, visits=visits,
                          unvisited_nb=unvisited_nb, pos=np.array([start, -1], np.int64), nfound=nfound,
                          colours=np.zeros(3, np.int64), log=[], half_at=0 if 2 * nfound >= c["target"] else -1,
                          cover_at=0 if nfound >= c["target"] else -1)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [float(d["nfound"]), float(d["colours"][WHITE] + 1)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        if d["nfound"] >= c["target"]:
            return "absorbed"
        before = d["colours"].copy()
        _, nfound = walk(c["ptr"], c["idx"], c["degree_first"], c["depth"], d["pos"], d["visits"],
                            d["unvisited_nb"], d["found"], state.step, 1, c["target"], d["nfound"],
                            d["colours"], d["rng"])
        d["nfound"] = int(nfound)
        d["log"].append(int(np.argmax(d["colours"] - before)))
        t = state.step + 1
        if d["half_at"] < 0 and 2 * d["nfound"] >= c["target"]:
            d["half_at"] = t
        if d["cover_at"] < 0 and d["nfound"] >= c["target"]:
            d["cover_at"] = t
        state.time = float(t)
        return "absorbed" if d["nfound"] >= c["target"] else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        f = d["found"]
        others = np.delete(f, c["start"])
        hit = others[others >= 0]
        return {"found": d["nfound"], "component": c["target"],
                "mean_search_time": float(hit.mean()) if hit.size else float("nan"),
                "half_cover_step": d["half_at"], "cover_step": d["cover_at"],
                "visited": int((d["visits"] > 0).sum()),
                "white_visits": int(d["colours"][WHITE]), "gray_visits": int(d["colours"][GRAY]),
                "black_visits": int(d["colours"][BLACK])}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        """colour: the colour of the node visited at each step (0 white, 1 gray, 2 black)."""
        return {"colour": np.asarray(state.data["log"], np.int64)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"found_step": d["found"].copy(), "visits": d["visits"].copy()}
