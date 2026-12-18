"""Engine E1, gossip-based peer sampling (Jelasity, Voulgaris, Guerraoui,
Kermarrec, van Steen, ACM Trans. Comput. Syst. 25, 8 (2007)).

Executes :class:`~unde.spec.PeerSamplingRule` with no fixed network: the
overlay is the directed graph in which a node points to the nodes in its
partial view.  Each view holds at most c descriptors (address, age).

One step is one cycle.  In a cycle every live node, in random order (the
source's protocol is asynchronous), runs the active thread of Fig. 1 once:

* it selects a peer from its view: a random live entry (``rand``) or the
  oldest live entry (``tail``);
* with push, it permutes its view, moves the H oldest entries to the end,
  and sends its own descriptor (age 0) with the first c/2 - 1 entries;
* the peer receives the buffer; with pushpull it builds its own buffer the
  same way and sends it back; then it runs select(c, H, S, buffer): append,
  keep the freshest entry per address, remove min(H, size - c) oldest, then
  min(S, size - c) from the head (the entries it sent), then random ones
  down to c;
* with pushpull the active node runs select on the reply; both increase the
  ages of their entries.

A node's own descriptor is never kept in its view (chosen; the source's
pseudocode does not say).  Start: random views, a ring lattice, or growing
(N/20 nodes join per cycle for 20 cycles, each knowing only node 0).  At
cycle ``failure_cycle`` a fraction ``failure`` of the nodes fails; links to
them are dead links until views drop them.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, PeerSamplingRule
from .base import Compiled
from .rng import randint, seed_state
from .stepped import SteppedEngine, SteppedState


@njit(cache=True)
def _buffer(addr, age, size, me, half, hh, rng, out_a, out_g):  # type: ignore[no-untyped-def]
    """Permute me's view, move the hh oldest to the end, fill the buffer;
    returns the buffer length."""
    k = size[me]
    for i in range(k - 1, 0, -1):
        j = randint(rng, i + 1)
        addr[me, i], addr[me, j] = addr[me, j], addr[me, i]
        age[me, i], age[me, j] = age[me, j], age[me, i]
    h = min(hh, k)
    if h > 0:
        order = np.argsort(-age[me, :k], kind="mergesort")
        old = np.zeros(k, np.bool_)
        for i in range(h):
            old[order[i]] = True
        ta = np.empty(k, np.int64)
        tg = np.empty(k, np.int64)
        m = 0
        for i in range(k):
            if not old[i]:
                ta[m], tg[m] = addr[me, i], age[me, i]
                m += 1
        for i in range(k):
            if old[i]:
                ta[m], tg[m] = addr[me, i], age[me, i]
                m += 1
        addr[me, :k] = ta
        age[me, :k] = tg
    out_a[0], out_g[0] = me, 0
    n = 1
    for i in range(min(half - 1, k)):
        out_a[n], out_g[n] = addr[me, i], age[me, i]
        n += 1
    return n


@njit(cache=True)
def _select(addr, age, size, me, c, hh, ss, buf_a, buf_g, nb, rng):  # type: ignore[no-untyped-def]
    k = size[me]
    ta = np.empty(k + nb, np.int64)
    tg = np.empty(k + nb, np.int64)
    m = 0
    for i in range(k):
        ta[m], tg[m] = addr[me, i], age[me, i]
        m += 1
    for i in range(nb):
        if buf_a[i] == me:
            continue
        dup = -1
        for j in range(m):
            if ta[j] == buf_a[i]:
                dup = j
                break
        if dup < 0:
            ta[m], tg[m] = buf_a[i], buf_g[i]
            m += 1
        elif buf_g[i] < tg[dup]:
            tg[dup] = buf_g[i]
    keep = np.ones(m, np.bool_)
    live = m
    # the oldest
    r = min(hh, live - c)
    while r > 0:
        best, bi = -1, -1
        for j in range(m):
            if keep[j] and tg[j] > best:
                best, bi = tg[j], j
        keep[bi] = False
        live -= 1
        r -= 1
    # the head
    r = min(ss, live - c)
    j = 0
    while r > 0 and j < m:
        if keep[j]:
            keep[j] = False
            live -= 1
            r -= 1
        j += 1
    # at random
    while live > c:
        x = randint(rng, live)
        for j in range(m):
            if keep[j]:
                if x == 0:
                    keep[j] = False
                    break
                x -= 1
        live -= 1
    n = 0
    for j in range(m):
        if keep[j]:
            addr[me, n], age[me, n] = ta[j], tg[j]
            n += 1
    size[me] = n


@njit(cache=True)
def cycle(addr, age, size, alive, active, c, hh, ss, tail, pushpull, rng):  # type: ignore[no-untyped-def]
    """One cycle: every node in ``active`` (in that order) initiates once."""
    half = c // 2
    ba = np.empty(half + 1, np.int64)
    bg = np.empty(half + 1, np.int64)
    ra = np.empty(half + 1, np.int64)
    rg = np.empty(half + 1, np.int64)
    for p in active:
        if not alive[p] or size[p] == 0:
            continue
        q, best, cnt = -1, -1, 0
        for i in range(size[p]):
            a = addr[p, i]
            if alive[a]:
                if tail:
                    if age[p, i] > best:
                        best, q = age[p, i], a
                else:
                    cnt += 1
                    if randint(rng, cnt) == 0:
                        q = a
        if q < 0:
            continue
        nb = _buffer(addr, age, size, p, half, hh, rng, ba, bg)
        if pushpull:
            nr = _buffer(addr, age, size, q, half, hh, rng, ra, rg)
            _select(addr, age, size, q, c, hh, ss, ba, bg, nb, rng)
            _select(addr, age, size, p, c, hh, ss, ra, rg, nr, rng)
        else:
            _select(addr, age, size, q, c, hh, ss, ba, bg, nb, rng)
        for i in range(size[p]):
            age[p, i] += 1
        for i in range(size[q]):
            age[q, i] += 1


class PeerSamplingEngine(SteppedEngine):
    """Engine E1 for gossip-based peer sampling (see the module docstring)."""

    code = "E1"
    default_max_steps = 300
    substrate_kinds = ("none",)
    time_label = "Cycle"
    needs_max_time = False

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, PeerSamplingRule)
        for name in (rule.nodes_param, rule.view_param, rule.healer_param, rule.swapper_param,
                     rule.failure_cycle_param):
            x = float(params[name])
            if x != int(x) or x < 0:
                raise ValueError(f"{spec.id}: {name} must be a whole number, at least 0")
        n, c = int(float(params[rule.nodes_param])), int(float(params[rule.view_param]))
        if c < 2 or c % 2 or c >= n:
            raise ValueError(f"{spec.id}: {rule.view_param} must be even, at least 2 and below the node count")
        if not 0.0 <= float(params[rule.failure_param]) < 1.0:
            raise ValueError(f"{spec.id}: {rule.failure_param} must be in [0, 1)")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, PeerSamplingRule)
        n, c = int(float(params[rule.nodes_param])), int(float(params[rule.view_param]))
        hh, ss = int(float(params[rule.healer_param])), int(float(params[rule.swapper_param]))
        return {"n": n, "c": c, "H": min(hh, c // 2), "S": min(ss, max(c // 2 - hh, 0)),
                "tail": rule.selection == "tail", "pushpull": rule.propagation == "pushpull",
                "start": rule.start, "failure": float(params[rule.failure_param]),
                "failure_cycle": int(float(params[rule.failure_cycle_param]))}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("indegree std", "max indegree", "dead links (%)", "live nodes")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n, k = c["n"], c["c"]
        setup = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 492])))
        addr = np.zeros((n, k), np.int64)
        age = np.zeros((n, k), np.int64)
        size = np.zeros(n, np.int64)
        alive = np.ones(n, np.bool_)
        if c["start"] == "random":
            for v in range(n):
                others = setup.choice(n - 1, k, replace=False)
                addr[v] = others + (others >= v)
            size[:] = k
        elif c["start"] == "lattice":
            offs = [d for j in range(1, k // 2 + 1) for d in (j, -j)]
            for v in range(n):
                addr[v] = [(v + d) % n for d in offs]
            size[:] = k
        else:
            alive[1:] = False  # nodes not yet joined
        state.data.update(rng=seed_state(np.uint64(state.seed)), setup=setup, addr=addr, age=age, size=size,
                          alive=alive, joined=1 if c["start"] == "growing" else n, failed=False)

    def indegree(self, state: SteppedState) -> NDArray[np.int64]:
        d = state.data
        n = state.compiled.data["n"]
        deg = np.zeros(n, np.int64)
        for v in np.flatnonzero(d["alive"]):
            for a in d["addr"][v, :d["size"][v]]:
                if d["alive"][a]:
                    deg[a] += 1
        return deg

    def _dead_share(self, state: SteppedState) -> float:
        d = state.data
        tot = dead = 0
        for v in np.flatnonzero(d["alive"]):
            entries = d["addr"][v, :d["size"][v]]
            tot += entries.size
            dead += int((~d["alive"][entries]).sum())
        return 100.0 * dead / tot if tot else 0.0

    def _row(self, state: SteppedState) -> list[float]:
        live = state.data["alive"]
        deg = self.indegree(state)[live]
        return [float(deg.std()), float(deg.max()), self._dead_share(state), float(live.sum())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        n = c["n"]
        if c["start"] == "growing" and d["joined"] < n:
            new = np.arange(d["joined"], min(n, d["joined"] + max(n // 20, 1)))
            d["alive"][new] = True
            d["addr"][new, 0] = 0
            d["age"][new, 0] = 0
            d["size"][new] = 1
            d["joined"] = int(new[-1]) + 1
        if c["failure"] > 0 and not d["failed"] and state.step == c["failure_cycle"]:
            live = np.flatnonzero(d["alive"])
            kill = d["setup"].choice(live, int(c["failure"] * live.size), replace=False)
            d["alive"][kill] = False
            d["failed"] = True
        order = d["setup"].permutation(n).astype(np.int64)
        cycle(d["addr"], d["age"], d["size"], d["alive"], order, c["c"], c["H"], c["S"], c["tail"],
              c["pushpull"], d["rng"])
        state.time = float(state.step + 1)
        return None

    def _undirected(self, state: SteppedState) -> list[set[int]]:
        d = state.data
        n = state.compiled.data["n"]
        nb: list[set[int]] = [set() for _ in range(n)]
        for v in np.flatnonzero(d["alive"]):
            for a in d["addr"][v, :d["size"][v]]:
                if d["alive"][a] and a != v:
                    nb[v].add(int(a))
                    nb[int(a)].add(int(v))
        return nb

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        live = np.flatnonzero(d["alive"])
        nb = self._undirected(state)
        rng = np.random.default_rng(0)
        sample = rng.choice(live, min(200, live.size), replace=False)
        cc = []
        for v in sample:
            ns = list(nb[v])
            k = len(ns)
            if k < 2:
                cc.append(0.0)
                continue
            links = sum(1 for i in range(k) for j in range(i + 1, k) if ns[j] in nb[ns[i]])
            cc.append(2.0 * links / (k * (k - 1)))
        dist_sum, pairs = 0, 0
        for s in sample[:50]:
            dist = {int(s): 0}
            q = deque([int(s)])
            while q:
                v = q.popleft()
                for u in nb[v]:
                    if u not in dist:
                        dist[u] = dist[v] + 1
                        q.append(u)
            dist_sum += sum(dist.values())
            pairs += len(dist) - 1
        # largest connected cluster of live nodes
        seen: set[int] = set()
        largest = 0
        for s in live:
            if int(s) in seen:
                continue
            comp = 0
            q = deque([int(s)])
            seen.add(int(s))
            while q:
                v = q.popleft()
                comp += 1
                for u in nb[v]:
                    if u not in seen:
                        seen.add(u)
                        q.append(u)
            largest = max(largest, comp)
        deg = self.indegree(state)[live]
        return {"cycles": int(state.step), "live_nodes": int(live.size),
                "indegree_std": float(deg.std()), "max_indegree": int(deg.max()),
                "clustering": float(np.mean(cc)), "path_length": dist_sum / pairs if pairs else float("nan"),
                "outside_largest_cluster": int(live.size - largest), "dead_links_pct": self._dead_share(state)}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
